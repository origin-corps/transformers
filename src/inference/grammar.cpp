// Change notice: ported from the pinned reference implementation (4f96610e), GBNF-style grammar parser, stacks, candidate rejection, apply/accept.
// Identifiers renamed to the quant namespace; behavior preserved except where noted.
#include "quant/grammar.h"

#include "quant/text_utf8.h"
#include "quant/vocab.h"

#define GRAMMAR_LOG_ERROR(...) \
    do {                       \
    } while (0)
#define GRAMMAR_LOG_WARN(...) \
    do {                      \
    } while (0)
#define GRAMMAR_LOG_INFO(...) \
    do {                      \
    } while (0)
#define GRAMMAR_LOG_DEBUG(...) \
    do {                       \
    } while (0)

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>

namespace quant {

#define MAX_REPETITION_THRESHOLD 2000
#define GRAMMAR_RECURSIVE_LIMIT 256

// Memory budgets for the grammar engine (see
// docs/grammar-integration-memory-method.md). Every bound below fails
// loudly (throw / nullptr init) instead of materializing unbounded
// stacks, rules, or candidate decodings:
// - kGrammarMaxStacks: deduped parallel-stack frontier. Ambiguous
//   grammars can otherwise grow the frontier multiplicatively
//   (grammar_advance_stack expands every alternate of every nested
//   rule reference), e.g. 2^depth stacks from a depth-sized grammar.
// - kGrammarMaxStacksTransient: undeduped accumulation across the
//   multiple advance calls that share one output vector; call sites
//   dedupe with grammar_dedupe_stacks() and then enforce kGrammarMaxStacks.
// - kGrammarMaxAdvanceSeen / todo work in a single advance call.
// - kGrammarMaxRules / kGrammarMaxTotalElements: retained grammar size.
//   GrammarElement is 8 bytes, so the element cap bounds the rule
//   vectors to ~8 MiB (plus per-rule vector overhead).
// - kGrammarMaxRepetitionElements: elements copied by one repetition
//   expansion, prev_rule.size() * repetitions. The historical rule-count
//   check alone misses this: a 100k-char literal with {2000} copies
//   200M elements (1.6 GiB) while passing the rule-count check.
// - kGrammarMaxLeftFactorPasses: passes of grammar_left_factor(), whose
//   work is O(passes * rules * elements) if it ever failed to converge.
// - kGrammarMaxTriggerBufferBytes: lazy-grammar trigger_buffer, which
//   otherwise grows by one piece per accepted token, forever.
// - kGrammarMaxCandidateCodepoints: total code points decoded by one
//   grammar_apply() call (flat arena, see grammar_apply).
// - kGrammarMaxRejectDepth / retained stacks: levels of
//   grammar_reject_candidates() each retain a full stack frontier.
// 2048: real grammars (GBNF toolchains, JSON-schema output) keep a few
// hundred live stacks; the old 16384 let an ambiguous empty-derivable rule
// (the nullable, ambiguous whitespace rule that schema-generated grammars used)
// fan the frontier into millions of per-token operations, i.e. a hang that
// looked like a timeout in CI. Exceeding this is a loud throw, never a
// silent reject; the test suite's largest legitimate frontier is reported
// below in debug builds.
static constexpr size_t kGrammarMaxStacks = 2048;
static constexpr size_t kGrammarMaxStacksTransient = kGrammarMaxStacks * 4;
// 8192 (was 65536): one advance call walking >8k distinct intermediate
// stacks is already a pathological grammar; the old bound let an
// ambiguous empty-derivable rule hold ~65k heap stack copies per token,
// which is what OOM-killed CI runners inside the grammar integration
// suite. Exceeding this is a loud throw, never a silent reject.
static constexpr size_t kGrammarMaxAdvanceSeen = 4096;
// 8192 (was 65536): retained rule count per grammar. Real toolchain
// grammars (JSON-schema output, GBNF fixtures) stay in the hundreds; 65k
// rules x element vectors is GB-scale and was a CI OOM contributor.
static constexpr size_t kGrammarMaxRules = 8192;
// 1<<18 (was 1<<20): retained element total per grammar. 1M elements ~
// 8 MiB of GrammarElement data plus per-rule vector overhead was still
// fine on paper but OOM-real on 7GB CI runners combined with the live
// stack frontiers; 256k elements is 30x the largest shipped grammar.
static constexpr size_t kGrammarMaxTotalElements = 1u << 18;
static constexpr size_t kGrammarMaxRepetitionElements = 1u << 20;
static constexpr size_t kGrammarMaxLeftFactorPasses = 256;
static constexpr size_t kGrammarMaxTriggerBufferBytes = 16384;
static constexpr uint64_t kGrammarMaxCandidateCodepoints = 1u << 24;
static constexpr size_t kGrammarMaxRejectDepth = 1024;
// 16384 (was 131072): retained reject-frontier stacks across one
// grammar_apply() call. 131k stack copies x per-token work is a
// multi-GB footprint; 16k is two orders of magnitude above every
// legitimate grammar in the tree and still a loud throw when passed.
static constexpr size_t kGrammarMaxRejectRetainedStacks = 4096;

// True iff the rule set fits the retained-size budgets. Prints to stderr
// (the GRAMMAR_LOG_* macros above are compiled out) so failures are loud.
static bool grammar_rules_within_budget(const GrammarRules & rules, const char * where) {
    if (rules.size() > kGrammarMaxRules) {
        fprintf(stderr, "grammar %s: %zu rules exceeds budget %zu\n", where, rules.size(), kGrammarMaxRules);
        return false;
    }
    size_t total = 0;
    for (const auto & rule : rules) {
        total += rule.size();
        if (total > kGrammarMaxTotalElements) {
            fprintf(stderr, "grammar %s: %zu elements exceeds budget %zu\n", where, total, kGrammarMaxTotalElements);
            return false;
        }
    }
    return true;
}

// Sort + unique: replaces the former O(n^2) linear dedup scans against
// the accumulated stack vector. Stack order is not observable (masking
// and accepting are set operations over stacks), so ordering by the
// lexicographic pointer sequence is safe.
static void grammar_dedupe_stacks(GrammarStacks & stacks) {
    if (stacks.size() < 2) {
        return;
    }
    std::sort(stacks.begin(), stacks.end());
    stacks.erase(std::unique(stacks.begin(), stacks.end()), stacks.end());
}

static void grammar_check_stack_budget(const GrammarStacks & stacks, const char * where) {
    if (stacks.size() > kGrammarMaxStacks) {
        throw std::runtime_error(std::string("grammar stack frontier budget exceeded in ") + where + ": " +
                                 std::to_string(stacks.size()) + " stacks > " + std::to_string(kGrammarMaxStacks));
    }
}
//
// helpers
//

// NOTE: assumes valid utf8 (but checks for overrun)
static std::pair<uint32_t, const char *> decode_utf8(const char * src) {
    static const int lookup[] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4 };
    uint8_t first_byte = static_cast<uint8_t>(*src);
    uint8_t highbits = first_byte >> 4;
    int len = lookup[highbits];
    uint8_t mask = (1 << (8 - len)) - 1;
    uint32_t value = first_byte & mask;
    const char * end = src + len;  // may overrun!
    const char * pos = src + 1;
    for (; pos < end && *pos; pos++) {
        value = (value << 6) + (static_cast<uint8_t>(*pos) & 0x3F);
    }
    return std::make_pair(value, pos);
}

std::pair<std::vector<uint32_t>, PartialUtf8> grammar_decode_utf8(const std::string & src, PartialUtf8 partial_start) {
    static const int lookup[] = { 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 3, 4 };
    const char * pos = src.c_str();
    std::vector<uint32_t> code_points;

    // common english strings have the same number of codepoints and bytes. `+ 1` for the terminating 0.
    code_points.reserve(src.size() + 1);
    uint32_t value = partial_start.value;
    int n_remain = partial_start.n_remain;

    // continue previous decode, if applicable
    while (*pos != 0 && n_remain > 0) {
        uint8_t next_byte = static_cast<uint8_t>(*pos);
        if ((next_byte >> 6) != 2) {
            // invalid sequence, abort
            code_points.push_back(0);
            return std::make_pair(std::move(code_points), PartialUtf8{ 0, -1 });
        }
        value = (value << 6) + (next_byte & 0x3F);
        ++pos;
        --n_remain;
    }

    if (partial_start.n_remain > 0 && n_remain == 0) {
        code_points.push_back(value);
    }

    // decode any subsequent utf-8 sequences, which may end in an incomplete one
    while (*pos != 0) {
        uint8_t first_byte = static_cast<uint8_t>(*pos);
        uint8_t highbits = first_byte >> 4;
        n_remain = lookup[highbits] - 1;

        if (n_remain < 0) {
            // invalid sequence, abort
            code_points.clear();
            code_points.push_back(0);
            return std::make_pair(std::move(code_points), PartialUtf8{ 0, n_remain });
        }

        uint8_t mask = (1 << (7 - n_remain)) - 1;
        value = first_byte & mask;

        ++pos;
        while (*pos != 0 && n_remain > 0) {
            value = (value << 6) + (static_cast<uint8_t>(*pos) & 0x3F);
            ++pos;
            --n_remain;
        }
        if (n_remain == 0) {
            code_points.push_back(value);
        }
    }
    code_points.push_back(0);

    return std::make_pair(std::move(code_points), PartialUtf8{ value, n_remain });
}

static bool is_digit_char(char c) {
    return '0' <= c && c <= '9';
}

static bool is_word_char(char c) {
    return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') || c == '-' || is_digit_char(c);
}

static std::pair<uint32_t, const char *> parse_hex(const char * src, int size) {
    const char * pos = src;
    const char * end = src + size;
    uint32_t value = 0;
    for (; pos < end && *pos; pos++) {
        value <<= 4;
        char c = *pos;
        if ('a' <= c && c <= 'f') {
            value += c - 'a' + 10;
        } else if ('A' <= c && c <= 'F') {
            value += c - 'A' + 10;
        } else if ('0' <= c && c <= '9') {
            value += c - '0';
        } else {
            break;
        }
    }
    if (pos != end) {
        throw std::runtime_error("expecting " + std::to_string(size) + " hex chars at " + src);
    }
    return std::make_pair(value, pos);
}

static const char * parse_space(const char * src, bool newline_ok) {
    const char * pos = src;
    while (*pos == ' ' || *pos == '\t' || *pos == '#' || (newline_ok && (*pos == '\r' || *pos == '\n'))) {
        if (*pos == '#') {
            while (*pos && *pos != '\r' && *pos != '\n') {
                pos++;
            }
        } else {
            pos++;
        }
    }
    return pos;
}

static const char * parse_name(const char * src) {
    const char * pos = src;
    while (is_word_char(*pos)) {
        pos++;
    }
    if (pos == src) {
        throw std::runtime_error(std::string("expecting name at ") + src);
    }
    return pos;
}

static const char * parse_int(const char * src) {
    const char * pos = src;
    while (is_digit_char(*pos)) {
        pos++;
    }
    if (pos == src) {
        throw std::runtime_error(std::string("expecting integer at ") + src);
    }
    return pos;
}

static std::pair<uint32_t, const char *> parse_char(const char * src) {
    if (*src == '\\') {
        switch (src[1]) {
            case 'x':
                return parse_hex(src + 2, 2);
            case 'u':
                return parse_hex(src + 2, 4);
            case 'U':
                return parse_hex(src + 2, 8);
            case 't':
                return std::make_pair('\t', src + 2);
            case 'r':
                return std::make_pair('\r', src + 2);
            case 'n':
                return std::make_pair('\n', src + 2);
            case '\\':
            case '"':
            case '[':
            case ']':
            case '-':
                return std::make_pair(src[1], src + 2);
            default:
                throw std::runtime_error(std::string("unknown escape at ") + src);
        }
    } else if (*src) {
        return decode_utf8(src);
    }
    throw std::runtime_error("unexpected end of input");
}

static std::pair<uint32_t, const char *> parse_token_id(const char * src) {
    const char * int_end = parse_int(src);
    unsigned long id = std::stoul(std::string(src, int_end - src));
    if (id > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error(std::string("parsed token id is too big at ") + src);
    }
    return std::make_pair(static_cast<uint32_t>(id), int_end);
}

static const char * parse_token(const Vocab * vocab, const char * src, GreType type, GrammarRule & rule) {
    const char * pos = src;
    if (*pos != '<') {
        throw std::runtime_error(std::string("expecting '<' at ") + pos);
    }
    pos++;

    // Parse <[id,id-id,...]>
    if (*pos == '[') {
        pos++;
        const size_t start = rule.size();
        while (true) {
            auto id_pair = parse_token_id(pos);
            uint32_t token_id = id_pair.first;
            pos = id_pair.second;
            rule.push_back({ rule.size() == start ? type : GreType::kTokenAlt, token_id });
            if (*pos == '-') {
                pos++;
                auto end_pair = parse_token_id(pos);
                if (end_pair.first < token_id) {
                    throw std::runtime_error(std::string("invalid token range at ") + pos);
                }
                pos = end_pair.second;
                rule.push_back({ GreType::kTokenRngUpper, end_pair.first });
            }
            if (*pos != ',') {
                break;
            }
            pos++;
        }
        if (*pos != ']') {
            throw std::runtime_error(std::string("expecting ']' at ") + pos);
        }
        pos++;
        if (*pos != '>') {
            throw std::runtime_error(std::string("expecting '>' at ") + pos);
        }
        pos++;
        return pos;
    }

    if (vocab == nullptr) {
        throw std::runtime_error(std::string("no vocab to parse token at ") + src);
    }

    // Parse <token> and tokenize to obtain the token id
    while (*pos != 0 && *pos != '>') {
        pos++;
    }
    if (*pos != '>') {
        throw std::runtime_error(std::string("expecting '>' at ") + pos);
    }
    pos++;

    TokenId tokens[2];
    int32_t n_tokens = vocab->tokenize(src, static_cast<int32_t>(pos - src), tokens, 2, false, true);
    if (n_tokens != 1) {
        // must tokenize to exactly 1 token
        throw std::runtime_error("invalid token '" + std::string(src, pos - src) + "'");
    }
    rule.push_back({ type, static_cast<uint32_t>(tokens[0]) });
    return pos;
}

static void print_grammar_char(FILE * file, uint32_t c) {
    if (0x20 <= c && c <= 0x7f) {
        fprintf(file, "%c", static_cast<char>(c));
    } else {
        // cop out of encoding UTF-8
        fprintf(file, "<U+%04X>", c);
    }
}

static bool is_token_element(GrammarElement elem) {
    switch (elem.type) {
        case GreType::kToken:
            return true;
        case GreType::kTokenNot:
            return true;
        case GreType::kTokenAlt:
            return true;
        case GreType::kTokenRngUpper:
            return true;
        default:
            return false;
    }
}

static bool is_char_element(GrammarElement elem) {
    switch (elem.type) {
        case GreType::kChar:
            return true;
        case GreType::kCharNot:
            return true;
        case GreType::kCharAlt:
            return true;
        case GreType::kCharRngUpper:
            return true;
        case GreType::kCharAny:
            return true;
        default:
            return false;
    }
}

static void print_rule_binary(FILE * file, const GrammarRule & rule) {
    for (auto elem : rule) {
        switch (elem.type) {
            case GreType::kEnd:
                fprintf(file, "END");
                break;
            case GreType::kAlt:
                fprintf(file, "ALT");
                break;
            case GreType::kRuleRef:
                fprintf(file, "RULE_REF");
                break;
            case GreType::kChar:
                fprintf(file, "CHAR");
                break;
            case GreType::kCharNot:
                fprintf(file, "CHAR_NOT");
                break;
            case GreType::kCharRngUpper:
                fprintf(file, "CHAR_RNG_UPPER");
                break;
            case GreType::kCharAlt:
                fprintf(file, "CHAR_ALT");
                break;
            case GreType::kCharAny:
                fprintf(file, "CHAR_ANY");
                break;
            case GreType::kToken:
                fprintf(file, "TOKEN");
                break;
            case GreType::kTokenNot:
                fprintf(file, "TOKEN_NOT");
                break;
            case GreType::kTokenRngUpper:
                fprintf(file, "TOKEN_RNG_UPPER");
                break;
            case GreType::kTokenAlt:
                fprintf(file, "TOKEN_ALT");
                break;
        }
        switch (elem.type) {
            case GreType::kEnd:
            case GreType::kAlt:
            case GreType::kRuleRef:
                fprintf(file, "(%u) ", elem.value);
                break;
            case GreType::kChar:
            case GreType::kCharNot:
            case GreType::kCharRngUpper:
            case GreType::kCharAlt:
            case GreType::kCharAny:
                fprintf(file, "(\"");
                print_grammar_char(file, elem.value);
                fprintf(file, "\") ");
                break;
            case GreType::kToken:
                fprintf(file, "<[");
                fprintf(file, "%u", elem.value);
                fprintf(file, "]> ");
                break;
            case GreType::kTokenNot:
                fprintf(file, "!");
                fprintf(file, "<[");
                fprintf(file, "%u", elem.value);
                fprintf(file, "]> ");
                break;
            case GreType::kTokenRngUpper:
            case GreType::kTokenAlt:
                fprintf(file, "(%u) ", elem.value);
                break;
        }
    }
    fprintf(file, "\n");
}

static void print_rule(FILE * file,
                       uint32_t rule_id,
                       const GrammarRule & rule,
                       const std::map<uint32_t, std::string> & symbol_id_names) {
    if (rule.empty() || rule.back().type != GreType::kEnd) {
        throw std::runtime_error("malformed rule, does not end with GreType::kEnd: " + std::to_string(rule_id));
    }
    fprintf(file, "%s ::= ", symbol_id_names.at(rule_id).c_str());
    for (size_t i = 0, end = rule.size() - 1; i < end; i++) {
        GrammarElement elem = rule[i];
        switch (elem.type) {
            case GreType::kEnd:
                throw std::runtime_error("unexpected end of rule: " + std::to_string(rule_id) + "," +
                                         std::to_string(i));
            case GreType::kAlt:
                fprintf(file, "| ");
                break;
            case GreType::kRuleRef:
                fprintf(file, "%s ", symbol_id_names.at(elem.value).c_str());
                break;
            case GreType::kChar:
                fprintf(file, "[");
                print_grammar_char(file, elem.value);
                break;
            case GreType::kCharNot:
                fprintf(file, "[^");
                print_grammar_char(file, elem.value);
                break;
            case GreType::kCharRngUpper:
                if (i == 0 || !is_char_element(rule[i - 1])) {
                    throw std::runtime_error("GreType::kCharRngUpper without preceding char: " +
                                             std::to_string(rule_id) + "," + std::to_string(i));
                }
                fprintf(file, "-");
                print_grammar_char(file, elem.value);
                break;
            case GreType::kCharAlt:
                if (i == 0 || !is_char_element(rule[i - 1])) {
                    throw std::runtime_error("GreType::kCharAlt without preceding char: " + std::to_string(rule_id) +
                                             "," + std::to_string(i));
                }
                print_grammar_char(file, elem.value);
                break;
            case GreType::kCharAny:
                fprintf(file, ".");
                break;
            case GreType::kToken:
                fprintf(file, "<[");
                fprintf(file, "%u", elem.value);
                break;
            case GreType::kTokenNot:
                fprintf(file, "!");
                fprintf(file, "<[");
                fprintf(file, "%u", elem.value);
                break;
            case GreType::kTokenRngUpper:
                if (i == 0 || !is_token_element(rule[i - 1])) {
                    throw std::runtime_error("GreType::kTokenRngUpper without preceding token: " +
                                             std::to_string(rule_id) + "," + std::to_string(i));
                }
                fprintf(file, "-%u", elem.value);
                break;
            case GreType::kTokenAlt:
                if (i == 0 || !is_token_element(rule[i - 1])) {
                    throw std::runtime_error("GreType::kTokenAlt without preceding token: " + std::to_string(rule_id) +
                                             "," + std::to_string(i));
                }
                fprintf(file, ",%u", elem.value);
                break;
        }
        if (is_token_element(elem) && rule[i + 1].type != GreType::kTokenAlt &&
            rule[i + 1].type != GreType::kTokenRngUpper) {
            fprintf(file, "]> ");
        }
        if (is_char_element(elem)) {
            switch (rule[i + 1].type) {
                case GreType::kCharAlt:
                case GreType::kCharRngUpper:
                case GreType::kCharAny:
                    break;
                default:
                    fprintf(file, "] ");
            }
        }
    }
    fprintf(file, "\n");
}

//
// Regex utilities
//

size_t GrammarTriggerPattern::find(const std::string & input) const {
    auto find_start_pos = [](const std::smatch & match) {
        // get from the first matched capturing group to the end of the string
        size_t start = std::string::npos;
        for (auto i = 1u; i < match.size(); i++) {
            if (match.length(i) > 0) {
                start = match.position(i);
                break;
            }
        }
        if (start == std::string::npos) {
            start = match.position(0);
        }
        return start;
    };

    if (!pattern.empty() && pattern.front() == '^' && pattern.back() == '$') {
        // match against the entire input
        std::smatch match;
        if (std::regex_match(input, match, regex)) {
            return find_start_pos(match);
        }
        // some regex implementations match ^/$ at line breaks
        return std::string::npos;
    }

    // search anywhere
    std::smatch match;
    if (std::regex_search(input, match, regex)) {
        return find_start_pos(match);
    }

    return std::string::npos;
}

//
// implementation
//

uint32_t GrammarParser::get_symbol_id(const char * src, size_t len) {
    uint32_t next_id = static_cast<uint32_t>(symbol_ids.size());
    auto result = symbol_ids.emplace(std::string(src, len), next_id);
    return result.first->second;
}

uint32_t GrammarParser::generate_symbol_id(const std::string & base_name) {
    uint32_t next_id = static_cast<uint32_t>(symbol_ids.size());
    symbol_ids[base_name + '_' + std::to_string(next_id)] = next_id;
    return next_id;
}

void GrammarParser::add_rule(uint32_t rule_id, const GrammarRule & rule) {
    if (rules.size() <= rule_id) {
        rules.resize(rule_id + 1);
    }
    rules[rule_id] = rule;
}

const char * GrammarParser::parse_alternates(
    const char * src, const std::string & rule_name, uint32_t rule_id, bool is_nested, uint32_t depth) {
    GrammarRule rule;
    const char * pos = parse_sequence(src, rule_name, rule, is_nested, depth);
    while (*pos == '|') {
        rule.push_back({ GreType::kAlt, 0 });
        pos = parse_space(pos + 1, true);
        pos = parse_sequence(pos, rule_name, rule, is_nested, depth);
    }
    rule.push_back({ GreType::kEnd, 0 });
    add_rule(rule_id, rule);
    return pos;
}

const char * GrammarParser::parse_sequence(
    const char * src, const std::string & rule_name, GrammarRule & rule, bool is_nested, uint32_t depth) {
    size_t last_sym_start = rule.size();
    const char * pos = src;
    uint64_t n_prev_rules = 1;

    // use UINT64_MAX as the empty value because we aligned to the proper uint64_t type so -1 can't be used
    // (though it's technically the same as -1 now)
    auto handle_repetitions = [&](uint64_t min_times, uint64_t max_times) {
        if (min_times > max_times) {
            throw std::runtime_error("min_times cannot be greater than max_times");
        }
        bool no_max = max_times == UINT64_MAX;
        if (last_sym_start == rule.size()) {
            throw std::runtime_error(std::string("expecting preceding item to */+/?/{ at ") + pos);
        }

        // apply transformation to previous symbol (last_sym_start to end) according to
        // the following rewrite rules:
        // S{m,n} --> S S S (m times) S'(n-m)
        //            S'(x)   ::= S S'(x-1) |
        //            (... n-m definitions of these S' rules ...)
        //            S'(1)   ::= S |
        // S{m,} -->  S S S (m times) S'
        //            S'     ::= S S' |
        // S*     --> S{0,}
        //        --> S'     ::= S S' |
        // S+     --> S{1,}
        //        --> S S'
        //            S'     ::= S S' |
        // S?     --> S{0,1}
        //        --> S'
        //            S'     ::= S |

        GrammarRule prev_rule(rule.begin() + last_sym_start, rule.end());
        // Calculate the total number of rules that will be generated by this repetition
        uint64_t total_rules = 1;  // Start with 1 for the original rule
        if (!no_max && max_times > 0) {
            total_rules = max_times;
        } else if (min_times > 0) {
            total_rules = min_times;
        }

        // Overflow-checked form of n_prev_rules * total_rules > threshold:
        // the unchecked product could wrap past the cap on crafted input.
        if (total_rules > 0 && n_prev_rules > (uint64_t) MAX_REPETITION_THRESHOLD / total_rules) {
            throw std::runtime_error(
                "number of rules that are going to be repeated multiplied by the new repetition exceeds sane defaults, "
                "please reduce the number of repetitions or rule complexity");
        }
        // Element-weighted budget: the copies below materialize
        // prev_rule.size() elements per repetition (inline copies for the
        // minimum, one generated rule of that size per optional step), so
        // bound prev_rule.size() * total_rules before copying anything.
        if (total_rules > 0 && (uint64_t) prev_rule.size() > kGrammarMaxRepetitionElements / total_rules) {
            throw std::runtime_error(
                "expanded repetition exceeds element budget, please reduce the number of repetitions or the size of "
                "the repeated item");
        }

        if (min_times == 0) {
            rule.resize(last_sym_start);
        } else {
            // Repeat the previous elements (min_times - 1) times
            for (uint64_t i = 1; i < min_times; i++) {
                rule.insert(rule.end(), prev_rule.begin(), prev_rule.end());
            }
        }

        uint32_t last_rec_rule_id = 0;
        auto n_opt = no_max ? 1 : max_times - min_times;

        GrammarRule rec_rule(prev_rule);
        for (uint64_t i = 0; i < n_opt; i++) {
            rec_rule.resize(prev_rule.size());
            uint32_t rec_rule_id = generate_symbol_id(rule_name);
            if (i > 0 || no_max) {
                rec_rule.push_back({ GreType::kRuleRef, no_max ? rec_rule_id : last_rec_rule_id });
            }
            rec_rule.push_back({ GreType::kAlt, 0 });
            rec_rule.push_back({ GreType::kEnd, 0 });
            add_rule(rec_rule_id, rec_rule);
            last_rec_rule_id = rec_rule_id;
        }
        if (n_opt > 0) {
            rule.push_back({ GreType::kRuleRef, last_rec_rule_id });
        }
        n_prev_rules *= total_rules;
        assert(n_prev_rules >= 1);
    };

    while (*pos) {
        if (*pos == '"') {  // literal string
            pos++;
            last_sym_start = rule.size();
            n_prev_rules = 1;
            while (*pos != '"') {
                if (!*pos) {
                    throw std::runtime_error("unexpected end of input");
                }
                auto char_pair = parse_char(pos);
                pos = char_pair.second;
                rule.push_back({ GreType::kChar, char_pair.first });
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '[') {  // char range(s)
            pos++;
            GreType start_type = GreType::kChar;
            if (*pos == '^') {
                pos++;
                start_type = GreType::kCharNot;
            }
            last_sym_start = rule.size();
            n_prev_rules = 1;
            while (*pos != ']') {
                if (!*pos) {
                    throw std::runtime_error("unexpected end of input");
                }
                auto char_pair = parse_char(pos);
                pos = char_pair.second;
                enum GreType type = last_sym_start < rule.size() ? GreType::kCharAlt : start_type;

                rule.push_back({ type, char_pair.first });
                if (pos[0] == '-' && pos[1] != ']') {
                    if (!pos[1]) {
                        throw std::runtime_error("unexpected end of input");
                    }
                    auto endchar_pair = parse_char(pos + 1);
                    pos = endchar_pair.second;
                    rule.push_back({ GreType::kCharRngUpper, endchar_pair.first });
                }
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '<' || *pos == '!') {  // token
            auto type = GreType::kToken;
            if (*pos == '!') {  // token inverse
                type = GreType::kTokenNot;
                pos++;
            }
            last_sym_start = rule.size();
            n_prev_rules = 1;
            const char * token_end = parse_token(vocab, pos, type, rule);
            pos = parse_space(token_end, is_nested);
        } else if (is_word_char(*pos)) {  // rule reference
            const char * name_end = parse_name(pos);
            uint32_t ref_rule_id = get_symbol_id(pos, name_end - pos);
            pos = parse_space(name_end, is_nested);
            last_sym_start = rule.size();
            n_prev_rules = 1;
            rule.push_back({ GreType::kRuleRef, ref_rule_id });
        } else if (*pos == '(') {  // grouping
            if (depth >= GRAMMAR_RECURSIVE_LIMIT) {
                throw std::runtime_error("grammar recursion depth limit exceeded (max " +
                                         std::to_string(GRAMMAR_RECURSIVE_LIMIT) + "), please reduce nesting depth");
            }
            // parse nested alternates into synthesized rule
            pos = parse_space(pos + 1, true);
            uint32_t n_rules_before = symbol_ids.size();
            uint32_t sub_rule_id = generate_symbol_id(rule_name);
            pos = parse_alternates(pos, rule_name, sub_rule_id, true, depth + 1);
            n_prev_rules = std::max(1u, (uint32_t) symbol_ids.size() - n_rules_before);
            last_sym_start = rule.size();
            // output reference to synthesized rule
            rule.push_back({ GreType::kRuleRef, sub_rule_id });
            if (*pos != ')') {
                throw std::runtime_error(std::string("expecting ')' at ") + pos);
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '.') {  // any char
            last_sym_start = rule.size();
            n_prev_rules = 1;
            rule.push_back({ GreType::kCharAny, 0 });
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '*') {
            pos = parse_space(pos + 1, is_nested);
            handle_repetitions(0, -1);
        } else if (*pos == '+') {
            pos = parse_space(pos + 1, is_nested);
            handle_repetitions(1, -1);
        } else if (*pos == '?') {
            pos = parse_space(pos + 1, is_nested);
            handle_repetitions(0, 1);
        } else if (*pos == '{') {
            pos = parse_space(pos + 1, is_nested);

            if (!is_digit_char(*pos)) {
                throw std::runtime_error(std::string("expecting an int at ") + pos);
            }
            const char * int_end = parse_int(pos);
            uint64_t min_times = std::stoull(std::string(pos, int_end - pos));
            pos = parse_space(int_end, is_nested);

            uint64_t max_times = UINT64_MAX;  // default: no max limit

            if (*pos == '}') {
                max_times = min_times;
                pos = parse_space(pos + 1, is_nested);
            } else if (*pos == ',') {
                pos = parse_space(pos + 1, is_nested);

                if (is_digit_char(*pos)) {
                    const char * int_end = parse_int(pos);
                    max_times = std::stoull(std::string(pos, int_end - pos));
                    pos = parse_space(int_end, is_nested);
                }

                if (*pos != '}') {
                    throw std::runtime_error(std::string("expecting '}' at ") + pos);
                }
                pos = parse_space(pos + 1, is_nested);
            } else {
                throw std::runtime_error(std::string("expecting ',' at ") + pos);
            }
            if (min_times > MAX_REPETITION_THRESHOLD) {
                throw std::runtime_error(std::string(
                    "number of repetitions exceeds sane defaults, please reduce the number of repetitions"));
            }
            if (max_times != UINT64_MAX && max_times > MAX_REPETITION_THRESHOLD) {
                // Clamp to unbounded (existing semantics, relied on by
                // test_grammar_parser for {0,5000} / {3,5000}), but say so
                // loudly: the resulting grammar accepts more than the
                // stated maximum. This is a semantic looseness, not a
                // memory risk: the unbounded form generates one
                // recursive rule instead of max_times optional rules.
                fprintf(stderr, "grammar: repetition max %llu exceeds %d; treating as unbounded\n",
                        (unsigned long long) max_times, MAX_REPETITION_THRESHOLD);
                max_times = UINT64_MAX;
            }
            if (max_times < min_times) {
                throw std::runtime_error(std::string("incorrect number of repetitions"));
            }
            handle_repetitions(min_times, max_times);
        } else {
            break;
        }
    }
    return pos;
}

const char * GrammarParser::parse_rule(const char * src) {
    const char * name_end = parse_name(src);
    const char * pos = parse_space(name_end, false);
    size_t name_len = name_end - src;
    uint32_t rule_id = get_symbol_id(src, name_len);
    const std::string name(src, name_len);

    if (!(pos[0] == ':' && pos[1] == ':' && pos[2] == '=')) {
        throw std::runtime_error(std::string("expecting ::= at ") + pos);
    }
    pos = parse_space(pos + 3, true);

    pos = parse_alternates(pos, name, rule_id, false);

    if (*pos == '\r') {
        pos += pos[1] == '\n' ? 2 : 1;
    } else if (*pos == '\n') {
        pos++;
    } else if (*pos) {
        throw std::runtime_error(std::string("expecting newline or end at ") + pos);
    }
    return parse_space(pos, true);
}

bool GrammarParser::parse(const char * src) {
    try {
        const char * pos = parse_space(src, true);
        while (*pos) {
            pos = parse_rule(pos);
        }
        // Validate the state to ensure that all rules are defined
        for (const auto & rule : rules) {
            if (rule.empty()) {
                throw std::runtime_error("Undefined rule");
            }
            for (const auto & elem : rule) {
                if (elem.type == GreType::kRuleRef) {
                    // Ensure that the rule at that location exists
                    if (elem.value >= rules.size() || rules[elem.value].empty()) {
                        // Get the name of the rule that is missing
                        for (const auto & kv : symbol_ids) {
                            if (kv.second == elem.value) {
                                throw std::runtime_error("Undefined rule identifier '" + kv.first + "'");
                            }
                        }
                    }
                }
            }
        }
        // Retained-size budget, checked after parsing so a grammar whose
        // expansions (repetitions, synthesized group rules) retained more
        // elements than the budgets allow fails here instead of in init.
        if (!grammar_rules_within_budget(rules, "GrammarParser::parse")) {
            throw std::runtime_error("grammar exceeds rule/element budget");
        }
    } catch (const std::exception & err) {
        fprintf(stderr, "%s: error parsing grammar: %s\n\n%s\n", __func__, err.what(), src);
        rules.clear();
        return false;
    }

    return true;
}

void GrammarParser::print(FILE * file) {
    try {
        std::map<uint32_t, std::string> symbol_id_names;
        for (const auto & kv : symbol_ids) {
            symbol_id_names[kv.second] = kv.first;
        }
        for (size_t i = 0, end = rules.size(); i < end; i++) {
            // fprintf(file, "%zu: ", i);
            // print_rule_binary(file, rules[i]);
            print_rule(file, uint32_t(i), rules[i], symbol_id_names);
            // fprintf(file, "\n");
        }
    } catch (const std::exception & err) {
        fprintf(stderr, "\n%s: error printing grammar: %s\n", __func__, err.what());
    }
}

GrammarStack GrammarParser::c_rules() const {
    GrammarStack ret;
    ret.reserve(rules.size());
    for (const auto & rule : rules) {
        ret.push_back(rule.data());
    }
    return ret;
}

// returns true iff pos points to the end of one of the definitions of a rule
static bool grammar_is_end_of_sequence(const GrammarElement * pos) {
    switch (pos->type) {
        case GreType::kEnd:
            return true;  // NOLINT
        case GreType::kAlt:
            return true;  // NOLINT
        default:
            return false;
    }
}

// returns true iff chr satisfies the char range at pos (regular or inverse range)
// asserts that pos is pointing to a char range element
static std::pair<bool, const GrammarElement *> grammar_match_char(const GrammarElement * pos, const uint32_t chr) {
    bool found = false;
    bool is_positive_char = pos->type == GreType::kChar || pos->type == GreType::kCharAny;

    assert(is_positive_char || pos->type == GreType::kCharNot);  // NOLINT

    do {
        if (pos[1].type == GreType::kCharRngUpper) {
            // inclusive range, e.g. [a-z]
            found = found || (pos->value <= chr && chr <= pos[1].value);
            pos += 2;
        } else if (pos->type == GreType::kCharAny) {
            // Any character matches "."
            found = true;
            pos += 1;
        } else {
            // exact char match, e.g. [a] or "a"
            found = found || pos->value == chr;
            pos += 1;
        }
    } while (pos->type == GreType::kCharAlt);

    return std::make_pair(found == is_positive_char, pos);
}

// returns true iff some continuation of the given partial UTF-8 sequence could satisfy the char
// range at pos (regular or inverse range)
// asserts that pos is pointing to a char range element
static bool grammar_match_partial_char(const GrammarElement * pos, const PartialUtf8 partial_utf8) {
    bool is_positive_char = pos->type == GreType::kChar || pos->type == GreType::kCharAny;
    assert(is_positive_char || pos->type == GreType::kCharNot);

    uint32_t partial_value = partial_utf8.value;
    int n_remain = partial_utf8.n_remain;

    // invalid sequence or 7-bit char split across 2 bytes (overlong)
    if (n_remain < 0 || (n_remain == 1 && partial_value < 2)) {
        return false;
    }

    // range of possible code points this partial UTF-8 sequence could complete to
    uint32_t low = partial_value << (n_remain * 6);
    uint32_t high = low | ((1 << (n_remain * 6)) - 1);

    if (low == 0) {
        if (n_remain == 2) {
            low = 1 << 11;
        } else if (n_remain == 3) {
            low = 1 << 16;
        }
    }

    do {
        if (pos[1].type == GreType::kCharRngUpper) {
            // inclusive range, e.g. [a-z]
            if (pos->value <= high && low <= pos[1].value) {
                return is_positive_char;
            }
            pos += 2;
        } else if (pos->type == GreType::kCharAny) {
            // Any character matches "."
            return true;
        } else {
            // exact char match, e.g. [a] or "a"
            if (low <= pos->value && pos->value <= high) {
                return is_positive_char;
            }
            pos += 1;
        }
    } while (pos->type == GreType::kCharAlt);

    return !is_positive_char;
}

// returns true iff token matches the rule at pos (regular or inverse)
// asserts that pos is pointing to a token element
static std::pair<bool, const GrammarElement *> grammar_match_token(const GrammarElement * pos, const TokenId token) {
    bool is_positive_token = pos->type == GreType::kToken;

    assert(is_positive_token || pos->type == GreType::kTokenNot);

    const uint32_t id = static_cast<uint32_t>(token);

    bool found = false;
    do {
        if (pos[1].type == GreType::kTokenRngUpper) {
            // inclusive range, e.g. <[1-5]>
            found = found || (pos->value <= id && id <= pos[1].value);
            pos += 2;
        } else {
            found = found || pos->value == id;
            pos += 1;
        }
    } while (pos->type == GreType::kTokenAlt);

    return std::make_pair(found == is_positive_token, pos);
}

// every token id a token rule names, merged into sorted inclusive ranges
static std::vector<std::pair<uint32_t, uint32_t>> grammar_opaque_tokens(const GrammarRules & rules) {
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    for (const auto & rule : rules) {
        for (size_t i = 0; i < rule.size(); i++) {
            const auto type = rule[i].type;
            if (type == GreType::kToken || type == GreType::kTokenNot || type == GreType::kTokenAlt) {
                const bool is_range = i + 1 < rule.size() && rule[i + 1].type == GreType::kTokenRngUpper;
                ranges.emplace_back(rule[i].value, is_range ? rule[i + 1].value : rule[i].value);
            }
        }
    }
    std::sort(ranges.begin(), ranges.end());
    std::vector<std::pair<uint32_t, uint32_t>> merged;
    for (const auto & r : ranges) {
        if (!merged.empty() && r.first <= (uint64_t) merged.back().second + 1) {
            merged.back().second = std::max(merged.back().second, r.second);
        } else {
            merged.push_back(r);
        }
    }
    return merged;
}

bool grammar_is_opaque(const Grammar & grammar, TokenId token) {
    const auto id = static_cast<uint32_t>(token);
    auto it =
        std::upper_bound(grammar.opaque_tokens.begin(), grammar.opaque_tokens.end(), std::make_pair(id, UINT32_MAX));
    return it != grammar.opaque_tokens.begin() && std::prev(it)->second >= id;
}

// transforms a grammar pushdown stack into N possible stacks, all ending
// at a character range (terminal element)
static void grammar_advance_stack(const GrammarRules & rules, const GrammarStack & stack, GrammarStacks & new_stacks) {
    std::vector<GrammarStack> todo;
    todo.push_back(stack);

    auto stack_cmp = [](const GrammarStack & a, const GrammarStack & b) {
        return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end(),
                                            [](const GrammarElement * pa, const GrammarElement * pb) {
                                                return pa < pb;  // Compare pointer addresses
                                            });
    };

    std::set<GrammarStack, decltype(stack_cmp)> seen(stack_cmp);

    while (!todo.empty()) {
        GrammarStack curr_stack_candidate = std::move(todo.back());
        todo.pop_back();

        auto [curr_stack_it, inserted] = seen.insert(std::move(curr_stack_candidate));
        if (!inserted) {
            continue;
        }
        // Work budget: `seen` holds one heap-allocated stack copy per
        // distinct intermediate stack; without a cap an ambiguous grammar
        // grows it (and `todo`) without bound.
        if (seen.size() > kGrammarMaxAdvanceSeen) {
            throw std::runtime_error("grammar stack advance budget exceeded (seen stacks > " +
                                     std::to_string(kGrammarMaxAdvanceSeen) + ")");
        }
        const GrammarStack & curr_stack = *curr_stack_it;

        if (curr_stack.empty()) {
            // No linear find against new_stacks: `seen` already guarantees
            // this stack is popped at most once per advance call. Call
            // sites that accumulate across several advance calls dedupe
            // once with grammar_dedupe_stacks() (sort+unique) instead of
            // the former O(n) scan per insertion here.
            new_stacks.emplace_back(curr_stack);
            if (new_stacks.size() > kGrammarMaxStacksTransient) {
                throw std::runtime_error("grammar stack frontier budget exceeded (transient stacks > " +
                                         std::to_string(kGrammarMaxStacksTransient) + ")");
            }
            continue;
        }

        const GrammarElement * pos = curr_stack.back();

        switch (pos->type) {
            case GreType::kRuleRef:
                {
                    const size_t rule_id = static_cast<size_t>(pos->value);
                    const GrammarElement * subpos = rules[rule_id].data();
                    do {
                        // init new stack without the top (pos)
                        GrammarStack next_stack(curr_stack.begin(), curr_stack.end() - 1);
                        if (!grammar_is_end_of_sequence(pos + 1)) {
                            // if this rule ref is followed by another element, add that to stack
                            next_stack.push_back(pos + 1);
                        }
                        if (!grammar_is_end_of_sequence(subpos)) {
                            // if alternate is nonempty, add to stack
                            next_stack.push_back(subpos);
                        }
                        if (todo.size() > kGrammarMaxAdvanceSeen) {
                            throw std::runtime_error("grammar stack advance budget exceeded (pending stacks > " +
                                                     std::to_string(kGrammarMaxAdvanceSeen) + ")");
                        }
                        todo.push_back(std::move(next_stack));
                        while (!grammar_is_end_of_sequence(subpos)) {
                            // scan to end of alternate def
                            subpos++;
                        }
                        if (subpos->type == GreType::kAlt) {
                            // there's another alternate def of this rule to process
                            subpos++;
                        } else {
                            break;
                        }
                    } while (true);
                    break;
                }
            case GreType::kChar:
            case GreType::kCharNot:
            case GreType::kCharAny:
            case GreType::kToken:
            case GreType::kTokenNot:
                // Unique within this call by the `seen` guard above (see the
                // empty-stack case); cross-call duplicates are deduped by
                // call sites via grammar_dedupe_stacks().
                new_stacks.emplace_back(curr_stack);
                if (new_stacks.size() > kGrammarMaxStacksTransient) {
                    throw std::runtime_error("grammar stack frontier budget exceeded (transient stacks > " +
                                             std::to_string(kGrammarMaxStacksTransient) + ")");
                }
                break;
            default:
                // end of alternate (GreType::kEnd, GreType::kAlt) or middle of char range
                // (GreType::kCharAlt, GreType::kCharRngUpper) or token set (GreType::kTokenAlt, GreType::kTokenRngUpper); stack should never be left on those
                throw std::runtime_error("fatal error");
        }
    }
}

// Left-factor grammar rules to reduce redundant parallel stacks.
//
// When a rule has many alternates (e.g. tool-choice ::= tc0 | tc1 | ... | tc119)
// and the referenced rules share a common element-content prefix, extract that
// prefix so the parser processes it once instead of N times.
//
// Handles two cases:
// 1. Inline common prefix: rule = "ab1" | "ab2" -> rule = "ab" rule', rule' = "1" | "2"
// 2. Cross-rule prefix: rule = A | B | C where A,B,C start with same elements
//    -> rule = shared-prefix rule', rule' = A_suffix | B_suffix | C_suffix
static void grammar_left_factor(GrammarRules & rules) {
    auto elem_eq = [](const GrammarElement & a, const GrammarElement & b) {
        return a.type == b.type && a.value == b.value;
    };

    // Keep the prefix boundary outside character classes.
    auto trim_prefix = [](const GrammarRule & rule, size_t start, size_t length) {
        while (length > 0) {
            const auto type = rule[start + length].type;
            if (type != GreType::kCharAlt && type != GreType::kCharRngUpper) {
                break;
            }
            length--;
        }
        return length;
    };

    struct alt_info {
        size_t rule_idx;
        size_t start;
        size_t end;
    };

    const size_t n_rules_original = rules.size();
    // Original rules factor at most once; generated rules do not resolve references.
    // Each new suffix removes a non-empty prefix.
    bool changed = true;
    uint32_t factor_passes = 0;
    while (changed) {
        // Each factoring strictly reduces total elements, so this loop
        // converges; the pass/rule caps are a loud backstop against a
        // pathological rule set making it quadratic-to-unbounded before
        // the post-factoring budget check in grammar_init ever runs.
        if (++factor_passes > kGrammarMaxLeftFactorPasses || rules.size() > kGrammarMaxRules) {
            throw std::runtime_error(
                "grammar left-factoring budget exceeded (passes/rules), please simplify the grammar");
        }
        changed = false;
        const size_t n_rules = rules.size();

        for (size_t ri = 0; ri < n_rules; ri++) {
            const auto & rule = rules[ri];

            // Split rule into alternates
            std::vector<std::pair<size_t, size_t>> alt_ranges;
            size_t alt_start = 0;
            for (size_t j = 0; j < rule.size(); j++) {
                if (rule[j].type == GreType::kAlt || rule[j].type == GreType::kEnd) {
                    alt_ranges.push_back({ alt_start, j });
                    alt_start = j + 1;
                }
            }

            if (alt_ranges.size() < 4) {
                continue;
            }

            // Resolve each alternate: if it's a single RULE_REF, follow it to get the
            // actual element sequence from the referenced rule.
            std::vector<alt_info> resolved;
            resolved.reserve(alt_ranges.size());
            bool all_single_refs = true;

            for (const auto & [astart, aend] : alt_ranges) {
                size_t len = aend - astart;
                // Resolving references in generated suffixes can expand recursive rules forever.
                if (ri < n_rules_original && len == 1 && rule[astart].type == GreType::kRuleRef) {
                    size_t ref_id = static_cast<size_t>(rule[astart].value);
                    if (ref_id < rules.size()) {
                        size_t ref_end = 0;
                        for (size_t k = 0; k < rules[ref_id].size(); k++) {
                            if (rules[ref_id][k].type == GreType::kAlt || rules[ref_id][k].type == GreType::kEnd) {
                                ref_end = k;
                                break;
                            }
                        }
                        bool single_alt = (rules[ref_id][ref_end].type == GreType::kEnd);
                        if (single_alt) {
                            resolved.push_back({ ref_id, 0, ref_end });
                            continue;
                        }
                    }
                }
                all_single_refs = false;
                resolved.push_back({ ri, astart, aend });
            }

            if (!all_single_refs) {
                resolved.clear();
                for (const auto & [astart, aend] : alt_ranges) {
                    resolved.push_back({ ri, astart, aend });
                }
            }

            size_t prefix_len = 0;
            bool prefix_match = true;
            while (prefix_match) {
                const auto & first = resolved[0];
                if (first.start + prefix_len >= first.end) {
                    break;
                }
                const auto & ref_elem = rules[first.rule_idx][first.start + prefix_len];

                for (size_t ai = 1; ai < resolved.size(); ai++) {
                    const auto & alt = resolved[ai];
                    if (alt.start + prefix_len >= alt.end ||
                        !elem_eq(rules[alt.rule_idx][alt.start + prefix_len], ref_elem)) {
                        prefix_match = false;
                        break;
                    }
                }
                if (prefix_match) {
                    prefix_len++;
                }
            }

            for (const auto & alt : resolved) {
                prefix_len = trim_prefix(rules[alt.rule_idx], alt.start, prefix_len);
            }
            if (prefix_len == 0) {
                continue;
            }

            uint32_t suffix_choice_id = static_cast<uint32_t>(rules.size());
            GrammarRule suffix_choice;

            for (size_t ai = 0; ai < resolved.size(); ai++) {
                if (ai > 0) {
                    suffix_choice.push_back({ GreType::kAlt, 0 });
                }
                const auto & alt = resolved[ai];
                for (size_t j = alt.start + prefix_len; j < alt.end; j++) {
                    suffix_choice.push_back(rules[alt.rule_idx][j]);
                }
            }
            suffix_choice.push_back({ GreType::kEnd, 0 });

            GrammarRule new_rule;
            const auto & first = resolved[0];
            for (size_t j = 0; j < prefix_len; j++) {
                new_rule.push_back(rules[first.rule_idx][first.start + j]);
            }
            new_rule.push_back({ GreType::kRuleRef, suffix_choice_id });
            new_rule.push_back({ GreType::kEnd, 0 });

            rules.push_back(std::move(suffix_choice));
            if (rules.size() > kGrammarMaxRules) {
                throw std::runtime_error("grammar left-factoring budget exceeded (rules), please simplify the grammar");
            }
            rules[ri] = std::move(new_rule);
            changed = true;
        }
    }
}

static bool grammar_detect_left_recursion(const GrammarRules & rules,
                                          size_t rule_index,
                                          std::vector<bool> * rules_visited,
                                          std::vector<bool> * rules_in_progress,
                                          std::vector<bool> * rules_may_be_empty,
                                          uint32_t depth = 0) {
    if ((*rules_in_progress)[rule_index]) {
        return true;
    }
    if (depth > GRAMMAR_RECURSIVE_LIMIT) {
        throw std::runtime_error("grammar rules are chained more than " + std::to_string(GRAMMAR_RECURSIVE_LIMIT) +
                                 " levels deep");
    }

    (*rules_in_progress)[rule_index] = true;

    const GrammarRule & rule = rules[rule_index];

    // First check if the rule might produce the empty string. This could be done combined with the second
    // step but it's more readable as two steps.
    bool at_rule_start = true;
    for (size_t i = 0; i < rule.size(); i++) {
        if (grammar_is_end_of_sequence(&rule[i])) {
            if (at_rule_start) {
                (*rules_may_be_empty)[rule_index] = true;
                break;
            }
            at_rule_start = true;
        } else {
            at_rule_start = false;
        }
    }

    // Second, recurse into leftmost nonterminals (or next-leftmost as long as the previous nonterminal may
    // be empty)
    bool recurse_into_nonterminal = true;
    for (size_t i = 0; i < rule.size(); i++) {
        if (rule[i].type == GreType::kRuleRef && recurse_into_nonterminal) {
            if (grammar_detect_left_recursion(rules, (size_t) rule[i].value, rules_visited, rules_in_progress,
                                              rules_may_be_empty, depth + 1)) {
                return true;
            }
            if (!((*rules_may_be_empty)[(size_t) rule[i].value])) {
                recurse_into_nonterminal = false;
            }
        } else if (grammar_is_end_of_sequence(&rule[i])) {
            recurse_into_nonterminal = true;
        } else {
            recurse_into_nonterminal = false;
        }
    }

    (*rules_in_progress)[rule_index] = false;
    (*rules_visited)[rule_index] = true;

    return false;
}

const GrammarRules & grammar_get_rules(const struct Grammar * grammar) {
    return *grammar->rules;
}

GrammarStacks & grammar_get_stacks(struct Grammar * grammar) {
    return grammar->stacks;
}

static void
grammar_accept_chr(struct Grammar & grammar, const GrammarStack & stack, uint32_t chr, GrammarStacks & new_stacks) {
    if (stack.empty()) {
        return;
    }

    const GrammarElement * pos = stack.back();

    // ignore if this turns into a token
    if (pos->type == GreType::kToken || pos->type == GreType::kTokenNot) {
        return;
    }

    auto match = grammar_match_char(pos, chr);
    if (match.first) {
        GrammarStack new_stack(stack.begin(), stack.end() - 1);
        if (!grammar_is_end_of_sequence(match.second)) {
            new_stack.push_back(match.second);
        }
        grammar_advance_stack(*grammar.rules, new_stack, new_stacks);
    }
}

void grammar_accept_char(struct Grammar * grammar, uint32_t chr) {
    GrammarStacks stacks_new;
    stacks_new.reserve(grammar->stacks.size());

    for (const auto & stack : grammar->stacks) {
        grammar_accept_chr(*grammar, stack, chr, stacks_new);
    }

    // grammar_accept_chr accumulates into one vector across source stacks;
    // dedupe once here (sort+unique) and enforce the frontier budget.
    grammar_dedupe_stacks(stacks_new);
    grammar_check_stack_budget(stacks_new, "grammar_accept_char");
    grammar->stacks = std::move(stacks_new);
}

// checks the code point at depth of each candidate (an index into the input) against the stack
// returns true when some match: they go to next, and the stacks that follow to next_stacks
static bool grammar_reject_step(const GrammarRules & rules,
                                const GrammarStack & stack,
                                const GrammarCandidates & candidates,
                                size_t depth,
                                const std::vector<uint32_t> & cur,
                                std::vector<uint32_t> & rejects,
                                std::vector<uint32_t> & next,
                                GrammarStacks & next_stacks) {
    rejects.reserve(cur.size());

    if (stack.empty()) {
        for (const uint32_t i : cur) {
            const auto & tok = candidates[i];
            if (tok.code_points[depth] != 0 || tok.partial_utf8.n_remain != 0) {
                rejects.push_back(i);
            }
        }
        return false;
    }

    const GrammarElement * stack_pos = stack.back();

    // if the top of the stack is a token rule, then we only need to check the token id
    if (stack_pos->type == GreType::kToken || stack_pos->type == GreType::kTokenNot) {
        for (const uint32_t i : cur) {
            const auto & tok = candidates[i];
            if (depth > 0) {
                // char rules already consumed part of this token, so it cannot match by id.
                // accept it only if they consumed all of it and did not end in a partial sequence.
                if (tok.code_points[depth] != 0 || tok.partial_utf8.n_remain != 0) {
                    rejects.push_back(i);
                }
            } else if (tok.partial_utf8.n_remain < 0 || !grammar_match_token(stack_pos, tok.id).first) {
                rejects.push_back(i);
            }
        }
        return false;
    }

    next.reserve(cur.size());

    for (const uint32_t i : cur) {
        const auto & tok = candidates[i];
        if (tok.opaque) {
            // a token named by a token rule only matches token rules
            rejects.push_back(i);
        } else if (tok.code_points[depth] == 0) {
            // reached end of full codepoints in token, reject iff it ended in a partial sequence
            // that cannot satisfy this position in grammar
            if (tok.partial_utf8.n_remain != 0 && !grammar_match_partial_char(stack_pos, tok.partial_utf8)) {
                rejects.push_back(i);
            }
        } else if (grammar_match_char(stack_pos, tok.code_points[depth]).first) {
            next.push_back(i);
        } else {
            rejects.push_back(i);
        }
    }

    const auto * stack_pos_after = grammar_match_char(stack_pos, 0).second;

    // update top of stack to next element, if any
    GrammarStack stack_after(stack.begin(), stack.end() - 1);
    if (!grammar_is_end_of_sequence(stack_pos_after)) {
        stack_after.push_back(stack_pos_after);
    }
    grammar_advance_stack(rules, stack_after, next_stacks);

    return true;
}

// the candidates that no stack accepts, each stack narrows the rejects of the previous one
// no recursion: a level per code point, a token from the GGUF can be long
static GrammarCandidates
grammar_reject_candidates(const GrammarRules & rules, GrammarStacks stacks, const GrammarCandidates & candidates) {
    assert(!stacks.empty());  // REVIEW

    // a level checks the candidates that reach its code point against its stacks in turn
    struct level {
        GrammarStacks stacks;
        size_t i;                       // the stack in progress
        std::vector<uint32_t> cur;      // the candidates rejected by stacks[0, i)
        std::vector<uint32_t> rejects;  // the rejects of stacks[i] at this code point
    };

    std::vector<uint32_t> all(candidates.size());
    std::iota(all.begin(), all.end(), 0u);

    std::vector<level> levels;
    levels.push_back({ std::move(stacks), 0, std::move(all), {} });
    // Every level retains its full frontier while deeper levels run, so
    // bound the retained total (depth cap below bounds the level count).
    size_t retained_stacks = levels.back().stacks.size();

    while (true) {
        level & lv = levels.back();

        if (lv.i == lv.stacks.size() || lv.cur.empty()) {
            if (levels.size() == 1) {
                break;
            }
            // the rejects at the next code point belong to stacks[i] of the parent level
            level & parent = levels[levels.size() - 2];
            parent.rejects.insert(parent.rejects.end(), lv.cur.begin(), lv.cur.end());
            retained_stacks -= levels.back().stacks.size();
            levels.pop_back();
            parent.cur = std::move(parent.rejects);
            parent.rejects = {};
            parent.i++;
            continue;
        }

        std::vector<uint32_t> rejects;
        std::vector<uint32_t> next;
        GrammarStacks next_stacks;

        if (!grammar_reject_step(rules, lv.stacks[lv.i], candidates, levels.size() - 1, lv.cur, rejects, next,
                                 next_stacks)) {
            lv.cur = std::move(rejects);
            lv.i++;
            continue;
        }

        assert(!next_stacks.empty());
        if (levels.size() > kGrammarMaxRejectDepth) {
            throw std::runtime_error("grammar candidate rejection depth budget exceeded (>" +
                                     std::to_string(kGrammarMaxRejectDepth) + " code points)");
        }
        retained_stacks += next_stacks.size();
        if (retained_stacks > kGrammarMaxRejectRetainedStacks) {
            throw std::runtime_error("grammar candidate rejection stack budget exceeded (retained stacks > " +
                                     std::to_string(kGrammarMaxRejectRetainedStacks) + ")");
        }
        lv.rejects = std::move(rejects);
        levels.push_back({ std::move(next_stacks), 0, std::move(next), {} });
    }

    GrammarCandidates rejects;
    rejects.reserve(levels[0].cur.size());
    for (const uint32_t i : levels[0].cur) {
        rejects.push_back(candidates[i]);
    }
    return rejects;
}

GrammarCandidates grammar_reject_candidates_for_stack(const GrammarRules & rules,
                                                      const GrammarStack & stack,
                                                      const GrammarCandidates & candidates) {
    return grammar_reject_candidates(rules, GrammarStacks{ stack }, candidates);
}

////////////////////

std::unique_ptr<Grammar>
grammar_init(const class Vocab * vocab, const GrammarElement ** rules, size_t n_rules, size_t start_rule_index) {
    const GrammarElement * pos;

    // copy rule definitions into vectors
    GrammarRules vec_rules(n_rules);
    for (size_t i = 0; i < n_rules; i++) {
        for (pos = rules[i]; pos->type != GreType::kEnd; pos++) {
            vec_rules[i].push_back(*pos);
        }
        vec_rules[i].push_back({ GreType::kEnd, 0 });
    }

    // Validate that all rule references point to valid rules
    for (size_t i = 0; i < n_rules; i++) {
        for (const auto & elem : vec_rules[i]) {
            if (elem.type == GreType::kRuleRef) {
                if (elem.value >= n_rules || vec_rules[elem.value].empty()) {
                    GRAMMAR_LOG_ERROR("invalid grammar: rule %zu references undefined rule %u\n", i, elem.value);
                    return nullptr;
                }
            }
        }
    }

    if (!grammar_rules_within_budget(vec_rules, "grammar_init")) {
        return nullptr;
    }

    // Left-factor rules to reduce redundant parallel stacks
    try {
        grammar_left_factor(vec_rules);
    } catch (const std::exception & err) {
        fprintf(stderr, "grammar_init: left-factoring failed: %s\n", err.what());
        return nullptr;
    }
    if (!grammar_rules_within_budget(vec_rules, "grammar_init after left-factoring")) {
        return nullptr;
    }

    // Check for left recursion (use post-factoring rule count)
    const size_t n_rules_total = vec_rules.size();
    std::vector<bool> rules_visited(n_rules_total);
    std::vector<bool> rules_in_progress(n_rules_total);
    std::vector<bool> rules_may_be_empty(n_rules_total);
    try {
        for (size_t i = 0; i < n_rules_total; i++) {
            if (rules_visited[i]) {
                continue;
            }
            if (grammar_detect_left_recursion(vec_rules, i, &rules_visited, &rules_in_progress, &rules_may_be_empty)) {
                GRAMMAR_LOG_ERROR("unsupported grammar, left recursion detected for nonterminal at index %zu", i);
                return nullptr;
            }
        }
    } catch (const std::exception & err) {
        GRAMMAR_LOG_ERROR("unsupported grammar: %s\n", err.what());
        return nullptr;
    }

    if (start_rule_index >= vec_rules.size()) {
        fprintf(stderr, "grammar_init: start rule index %zu out of range (%zu rules)\n", start_rule_index,
                vec_rules.size());
        return nullptr;
    }

    // loop over alternates of start rule to build initial stacks
    GrammarStacks stacks;
    try {
        pos = vec_rules[start_rule_index].data();
        do {
            GrammarStack stack;
            if (!grammar_is_end_of_sequence(pos)) {
                // if alternate is nonempty, add to stack
                stack.push_back(pos);
            }
            grammar_advance_stack(vec_rules, stack, stacks);
            while (!grammar_is_end_of_sequence(pos)) {
                // scan to end of alternate def
                pos++;
            }
            if (pos->type == GreType::kAlt) {
                // there's another alternate def of this rule to process
                pos++;
            } else {
                break;
            }
        } while (true);
        // Advance calls for distinct start alternates can converge on the
        // same stack; dedupe once here, then enforce the frontier budget.
        // Budget failures are loud init failures (nullptr), never a
        // silently truncated stack set.
        grammar_dedupe_stacks(stacks);
        grammar_check_stack_budget(stacks, "grammar_init initial stacks");
    } catch (const std::exception & err) {
        fprintf(stderr, "grammar_init: initial stack construction failed: %s\n", err.what());
        return nullptr;
    }

    auto opaque_tokens = grammar_opaque_tokens(vec_rules);

    // Important: vec_rules has to be moved here, not copied, because stacks contains
    // pointers to elements of vec_rules. If vec_rules were copied into Grammar
    // then the pointers would be invalidated when the local vec_rules goes out of scope.
    return std::unique_ptr<Grammar>(new Grammar{ vocab, std::make_shared<const GrammarRules>(std::move(vec_rules)),
                                                 std::move(stacks),
                                                 /* .partial_utf8 = */ {},
                                                 /* .lazy = */ false,
                                                 /* .awaiting_trigger = */ false,
                                                 /* .trigger_buffer = */ "",
                                                 /* .trigger_buffer_positions = */ {},
                                                 /* .trigger_tokens = */ {},
                                                 /* .trigger_patterns = */ {},
                                                 /* .opaque_tokens = */ std::move(opaque_tokens) });
}

std::unique_ptr<Grammar> grammar_init(const class Vocab * vocab,
                                      const char * grammar_str,
                                      const char * grammar_root,
                                      bool lazy,
                                      const char ** trigger_patterns,
                                      size_t num_trigger_patterns,
                                      const TokenId * trigger_tokens,
                                      size_t num_trigger_tokens) {
    GrammarParser parser(vocab);

    // if there is a grammar, parse it
    // rules will be empty (default) if there are parse errors
    if (!parser.parse(grammar_str) || parser.rules.empty()) {
        GRAMMAR_LOG_ERROR("failed to parse grammar\n");
        return nullptr;
    }

    // Ensure that the grammar contains the start symbol
    if (parser.symbol_ids.find(grammar_root) == parser.symbol_ids.end()) {
        GRAMMAR_LOG_ERROR("grammar does not contain a '%s' symbol\n", grammar_root);
        return nullptr;
    }

    std::vector<const GrammarElement *> grammar_rules(parser.c_rules());

    const size_t n_rules = grammar_rules.size();
    const size_t start_rule_index = parser.symbol_ids.at(grammar_root);

    const GrammarElement * pos;

    // copy rule definitions into vectors
    GrammarRules vec_rules(n_rules);
    for (size_t i = 0; i < n_rules; i++) {
        for (pos = grammar_rules[i]; pos->type != GreType::kEnd; pos++) {
            vec_rules[i].push_back(*pos);
        }
        vec_rules[i].push_back({ GreType::kEnd, 0 });
    }

    if (!grammar_rules_within_budget(vec_rules, "grammar_init")) {
        return nullptr;
    }

    // Left-factor rules to reduce redundant parallel stacks
    try {
        grammar_left_factor(vec_rules);
    } catch (const std::exception & err) {
        fprintf(stderr, "grammar_init: left-factoring failed: %s\n", err.what());
        return nullptr;
    }
    if (!grammar_rules_within_budget(vec_rules, "grammar_init after left-factoring")) {
        return nullptr;
    }

    // Check for left recursion (use post-factoring rule count)
    const size_t n_rules_total = vec_rules.size();
    std::vector<bool> rules_visited(n_rules_total);
    std::vector<bool> rules_in_progress(n_rules_total);
    std::vector<bool> rules_may_be_empty(n_rules_total);
    try {
        for (size_t i = 0; i < n_rules_total; i++) {
            if (rules_visited[i]) {
                continue;
            }
            if (grammar_detect_left_recursion(vec_rules, i, &rules_visited, &rules_in_progress, &rules_may_be_empty)) {
                GRAMMAR_LOG_ERROR("unsupported grammar, left recursion detected for nonterminal at index %zu\n", i);
                return nullptr;
            }
        }
    } catch (const std::exception & err) {
        GRAMMAR_LOG_ERROR("unsupported grammar: %s\n", err.what());
        return nullptr;
    }

    // loop over alternates of start rule to build initial stacks
    GrammarStacks stacks;
    try {
        pos = vec_rules[start_rule_index].data();
        do {
            GrammarStack stack;
            if (!grammar_is_end_of_sequence(pos)) {
                // if alternate is nonempty, add to stack
                stack.push_back(pos);
            }
            grammar_advance_stack(vec_rules, stack, stacks);
            while (!grammar_is_end_of_sequence(pos)) {
                // scan to end of alternate def
                pos++;
            }
            if (pos->type == GreType::kAlt) {
                // there's another alternate def of this rule to process
                pos++;
            } else {
                break;
            }
        } while (true);
        // Advance calls for distinct start alternates can converge on the
        // same stack; dedupe once here, then enforce the frontier budget.
        // Budget failures are loud init failures (nullptr), never a
        // silently truncated stack set.
        grammar_dedupe_stacks(stacks);
        grammar_check_stack_budget(stacks, "grammar_init initial stacks");
    } catch (const std::exception & err) {
        fprintf(stderr, "grammar_init: initial stack construction failed: %s\n", err.what());
        return nullptr;
    }

    std::vector<TokenId> vec_trigger_tokens;
    std::vector<GrammarTriggerPattern> vec_trigger_patterns;
    for (size_t i = 0; i < num_trigger_tokens; i++) {
        assert(trigger_tokens != nullptr);
        vec_trigger_tokens.push_back(trigger_tokens[i]);
    }
    for (size_t i = 0; i < num_trigger_patterns; i++) {
        assert(trigger_patterns != nullptr);
        auto & trigger = vec_trigger_patterns.emplace_back();
        trigger.pattern = trigger_patterns[i];
        trigger.regex = std::regex(trigger.pattern);
    }

    auto opaque_tokens = grammar_opaque_tokens(vec_rules);

    // Important: vec_rules has to be moved here, not copied, because stacks contains
    // pointers to elements of vec_rules. If vec_rules were copied into Grammar
    // then the pointers would be invalidated when the local vec_rules goes out of scope.
    return std::unique_ptr<Grammar>(new Grammar{ vocab, std::make_shared<const GrammarRules>(std::move(vec_rules)),
                                                 std::move(stacks),
                                                 /* .partial_utf8 = */ {},
                                                 /* .lazy = */ lazy,
                                                 /* .awaiting_trigger = */ lazy,
                                                 /* .trigger_buffer = */ "",
                                                 /* .trigger_buffer_positions = */ {}, std::move(vec_trigger_tokens),
                                                 std::move(vec_trigger_patterns), std::move(opaque_tokens) });
}

std::unique_ptr<Grammar> grammar_clone(const struct Grammar & grammar) {
    return std::unique_ptr<Grammar>(new Grammar(grammar));
}

void grammar_apply(const struct Grammar & grammar, CandidateArray * cur_p) {
    assert(grammar.vocab != nullptr);

    if (grammar.awaiting_trigger) {
        return;
    }

    bool allow_eog = false;
    for (const auto & stack : grammar.stacks) {
        if (stack.empty()) {
            allow_eog = true;
            break;
        }
    }

    // Bounded flat-arena decoding. The previous form kept one heap
    // vector<uint32_t> per candidate alive for the whole call (vocab-wide:
    // ~256k allocations retained at once, plus the GrammarCandidates
    // array). Now all code points live in one arena reserved up front to
    // an exact upper bound -- sum(piece.size()+1), since decoding yields
    // at most one code point per input byte plus the terminating 0 -- so
    // the pointers stored in candidates_grammar stay valid (no arena
    // reallocation), and the per-token decode temporary is freed each
    // iteration. The total is budget-checked before anything is
    // materialized; exceeding it is a loud failure, not an OOM.
    uint64_t total_codepoints = 0;
    for (size_t i = 0; i < cur_p->size; ++i) {
        const TokenId id = cur_p->data[i].id;
        const std::string & piece = grammar.vocab->token_to_piece(id);
        if (grammar.vocab->is_eog(id) || piece.empty() || piece[0] == 0) {
            continue;
        }
        total_codepoints += (uint64_t) piece.size() + 1;
        if (total_codepoints > kGrammarMaxCandidateCodepoints) {
            throw std::runtime_error("grammar candidate decode budget exceeded (code points > " +
                                     std::to_string(kGrammarMaxCandidateCodepoints) + ")");
        }
    }

    std::vector<uint32_t> arena;
    arena.reserve((size_t) total_codepoints);

    GrammarCandidates candidates_grammar;
    candidates_grammar.reserve(cur_p->size);

    for (size_t i = 0; i < cur_p->size; ++i) {
        const TokenId id = cur_p->data[i].id;
        const std::string & piece = grammar.vocab->token_to_piece(id);

        if (grammar.vocab->is_eog(id)) {
            if (!allow_eog) {
                cur_p->data[i].logit = -INFINITY;
            }
        } else if (piece.empty() || piece[0] == 0) {
            cur_p->data[i].logit = -INFINITY;
        } else {
            const auto decoded = grammar_decode_utf8(piece, grammar.partial_utf8);
            const size_t offset = arena.size();
            arena.insert(arena.end(), decoded.first.begin(), decoded.first.end());
            candidates_grammar.push_back(
                { i, arena.data() + offset, decoded.second, id, grammar_is_opaque(grammar, id) });
        }
    }

    const auto rejects = grammar_reject_candidates(*grammar.rules, grammar.stacks, candidates_grammar);
    for (const auto & reject : rejects) {
        cur_p->data[reject.index].logit = -INFINITY;
    }
}

void grammar_accept(struct Grammar & grammar, TokenId token) {
    assert(grammar.vocab != nullptr);

    const auto & piece = grammar.vocab->token_to_piece(token);

    if (grammar.awaiting_trigger) {
        if (std::find(grammar.trigger_tokens.begin(), grammar.trigger_tokens.end(), token) !=
            grammar.trigger_tokens.end()) {
            grammar.awaiting_trigger = false;
            grammar.trigger_buffer.clear();
            grammar_accept_token(grammar, token, piece);
            GRAMMAR_LOG_DEBUG("Grammar triggered on token %u (`%s`)", token, piece.c_str());
            return;
        } else {
            if (grammar.trigger_buffer.size() + piece.size() > kGrammarMaxTriggerBufferBytes) {
                throw std::runtime_error("grammar trigger buffer budget exceeded (bytes > " +
                                         std::to_string(kGrammarMaxTriggerBufferBytes) + ")");
            }
            auto position = std::make_pair(grammar.trigger_buffer.size(), grammar.trigger_buffer.size() + piece.size());
            grammar.trigger_buffer_positions.push_back(std::make_pair(token, position));
            grammar.trigger_buffer += piece;

            for (const auto & trigger_pattern : grammar.trigger_patterns) {
                auto start = trigger_pattern.find(grammar.trigger_buffer);
                if (start != std::string::npos) {
                    grammar.awaiting_trigger = false;

                    // replay tokens that overlap with [start, end)
                    for (const auto & [tok, tok_pos] : grammar.trigger_buffer_positions) {
                        auto [tok_start, tok_end] = tok_pos;
                        if (tok_end <= start) {
                            continue;
                        }

                        size_t piece_start = (tok_start < start) ? start : tok_start;  // allow for partial token pieces
                        size_t piece_len = tok_end - piece_start;
                        auto tok_piece = grammar.trigger_buffer.substr(piece_start, piece_len);
                        grammar_accept_token(grammar, tok, tok_piece);
                    }

                    auto constrained_str = grammar.trigger_buffer.substr(start);
                    grammar.trigger_buffer.clear();
                    grammar.trigger_buffer_positions.clear();
                    GRAMMAR_LOG_DEBUG("Grammar triggered on regex: '%s'\n", constrained_str.c_str());
                    return;
                }
            }
            GRAMMAR_LOG_DEBUG("Grammar still awaiting trigger after token %d (`%s`)\n", token, piece.c_str());
            return;
        }
    }

    if (grammar.vocab->is_eog(token)) {
        for (const auto & stack : grammar.stacks) {
            if (stack.empty()) {
                return;
            }
        }
        throw std::runtime_error("fatal error");
    }

    grammar_accept_token(grammar, token, piece);
}

void grammar_accept_str(struct Grammar & grammar, const std::string & piece) {
    // Note terminating 0 in decoded string
    const auto decoded = grammar_decode_utf8(piece, grammar.partial_utf8);
    const auto & code_points = decoded.first;

    for (auto it = code_points.begin(), end = code_points.end() - 1; it != end; ++it) {
        grammar_accept_char(&grammar, *it);
    }

    grammar.partial_utf8 = decoded.second;
    if (grammar.stacks.empty()) {
        throw std::runtime_error("Unexpected empty grammar stack after accepting piece: " + piece);
    }
}

void grammar_accept_token(struct Grammar & grammar, TokenId token, const std::string & piece) {
    // Note terminating 0 in decoded string
    const auto decoded = grammar_decode_utf8(piece, grammar.partial_utf8);
    const auto & code_points = decoded.first;

    // the mask rejects a piece that does not continue a partial character, so accepting one has to fail too
    if (decoded.second.n_remain < 0) {
        throw std::runtime_error("Invalid UTF-8 continuation in piece: " + piece + " (" + std::to_string(token) + ")");
    }

    const bool opaque = grammar_is_opaque(grammar, token);

    GrammarStacks stacks_new;
    stacks_new.reserve(grammar.stacks.size());

    for (const auto & stack : grammar.stacks) {
        if (stack.empty()) {
            continue;
        }

        const GrammarElement * pos = stack.back();

        if (pos->type == GreType::kToken || pos->type == GreType::kTokenNot) {
            auto match = grammar_match_token(pos, token);
            if (match.first) {
                GrammarStack new_stack(stack.begin(), stack.end() - 1);
                if (!grammar_is_end_of_sequence(match.second)) {
                    new_stack.push_back(match.second);
                }
                grammar_advance_stack(*grammar.rules, new_stack, stacks_new);
            }
        } else if (!opaque) {
            GrammarStacks current_stacks = { stack };

            for (auto it = code_points.begin(), end = code_points.end() - 1; it != end; ++it) {
                GrammarStacks next_stacks;

                for (const auto & cur_stack : current_stacks) {
                    grammar_accept_chr(grammar, cur_stack, *it, next_stacks);
                }

                current_stacks = std::move(next_stacks);
                // Dedupe between code points (streaming over the piece):
                // converging sources must not multiply the frontier for
                // the remaining code points of this token.
                grammar_dedupe_stacks(current_stacks);
                grammar_check_stack_budget(current_stacks, "grammar_accept_token");
                if (current_stacks.empty()) {
                    break;
                }
            }

            for (auto & surviving_stack : current_stacks) {
                // Deduped once after the loop (sort+unique below) instead
                // of a linear scan per surviving stack.
                stacks_new.emplace_back(std::move(surviving_stack));
            }
        }
    }

    grammar_dedupe_stacks(stacks_new);
    grammar_check_stack_budget(stacks_new, "grammar_accept_token");
    grammar.stacks = std::move(stacks_new);
    grammar.partial_utf8 = decoded.second;

    if (grammar.stacks.empty()) {
        throw std::runtime_error("Unexpected empty grammar stack after accepting piece: " + piece + " (" +
                                 std::to_string(token) + ")");
    }
}

}  // namespace quant
