#pragma once

// Change notice: ported from the pinned reference implementation (4f96610e),
// GBNF-style grammar engine. Identifiers renamed to the quant namespace;
// init/clone return std::unique_ptr<Grammar> instead of raw owning pointers.

#include "quant/sampler.h"

#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <regex>
#include <string>
#include <utility>
#include <vector>

namespace quant {

class Vocab;

// Grammar element type.
enum class GreType : uint32_t {
    kEnd = 0,            // end of rule definition
    kAlt = 1,            // start of alternate definition for rule
    kRuleRef = 2,        // non-terminal element: reference to rule
    kChar = 3,           // terminal element: character (code point)
    kCharNot = 4,        // inverse char(s) ([^a], [^a-b] [^abc])
    kCharRngUpper = 5,   // inclusive range upper bound ([a-z])
    kCharAlt = 6,        // alternate char in a set ([ab], [a-zA])
    kCharAny = 7,        // any character (.)
    kToken = 8,          // terminal element: token (<[token-id]>, ...)
    kTokenNot = 9,       // inverse token (!<[token-id]>, ...)
    kTokenRngUpper = 10, // inclusive token range upper bound (<[1-5]>)
    kTokenAlt = 11,      // alternate token in a set (<[1,5]>, <[1-5,9]>)
};

struct GrammarElement {
    GreType type;
    uint32_t value; // Unicode code point, rule ID, or token ID
};

// Partially consumed multi-byte UTF-8 sequence (streaming grammar state).
struct PartialUtf8 {
    uint32_t value = 0; // bit value so far (unshifted)
    int n_remain = 0;   // bytes remaining; -1 indicates invalid sequence
};

struct GrammarCandidate {
    size_t index;
    const uint32_t * code_points;
    PartialUtf8 partial_utf8;
    TokenId id;
    bool opaque;
};

using GrammarRule = std::vector<GrammarElement>;
using GrammarStack = std::vector<const GrammarElement *>;
using GrammarRules = std::vector<GrammarRule>;
using GrammarStacks = std::vector<GrammarStack>;
using GrammarCandidates = std::vector<GrammarCandidate>;

// Needed for tests.
const GrammarRules & grammar_get_rules(const Grammar * grammar);
GrammarStacks & grammar_get_stacks(Grammar * grammar);

// Takes stacks positioned at a character range and produces the stacks if
// the given char is accepted at those positions.
void grammar_accept_char(Grammar * grammar, uint32_t chr);

GrammarCandidates grammar_reject_candidates_for_stack(
        const GrammarRules & rules,
        const GrammarStack & stack,
        const GrammarCandidates & candidates);

std::pair<std::vector<uint32_t>, PartialUtf8> grammar_decode_utf8(
        const std::string & src,
        PartialUtf8 partial_start);

struct GrammarParser {
    const Vocab * vocab = nullptr;
    std::map<std::string, uint32_t> symbol_ids;

    GrammarRules rules;

    GrammarParser(const Vocab * vocab = nullptr) : vocab(vocab) {}

    GrammarStack c_rules() const;

    uint32_t get_symbol_id(const char * src, size_t len);
    uint32_t generate_symbol_id(const std::string & base_name);

    void add_rule(uint32_t rule_id, const GrammarRule & rule);

    const char * parse_alternates(
            const char * src,
            const std::string & rule_name,
            uint32_t rule_id,
            bool is_nested,
            uint32_t depth = 0);

    const char * parse_sequence(
            const char * src,
            const std::string & rule_name,
            GrammarRule & rule,
            bool is_nested,
            uint32_t depth = 0);

    const char * parse_rule(const char * src);

    bool parse(const char * src);
    void print(std::FILE * file);
};

struct GrammarTriggerPattern {
    std::string pattern;
    std::regex regex;


    size_t find(const std::string & input) const;
};

struct Grammar {
    const Vocab * vocab;

    const std::shared_ptr<const GrammarRules> rules;
    GrammarStacks stacks;

    // Buffer for partially generated UTF-8 sequence from accepted tokens.
    PartialUtf8 partial_utf8;

    // Lazy grammars wait for trigger words/tokens before constraining
    // sampling; trigger_tokens on non-lazy grammars force-print specials.
    bool lazy = false;
    bool awaiting_trigger = false;
    std::string trigger_buffer;
    std::vector<std::pair<TokenId, std::pair<size_t, size_t>>> trigger_buffer_positions;
    std::vector<TokenId> trigger_tokens;
    std::vector<GrammarTriggerPattern> trigger_patterns;

    // Token ids named by token rules, as sorted inclusive ranges. Char
    // rules never match these tokens.
    std::vector<std::pair<uint32_t, uint32_t>> opaque_tokens;

};

// Internal API.
std::unique_ptr<Grammar> grammar_init(
        const Vocab * vocab,
        const GrammarElement ** rules,
        size_t n_rules,
        size_t start_rule_index);

std::unique_ptr<Grammar> grammar_init(
        const Vocab * vocab,
        const char * grammar_str,
        const char * grammar_root,
        bool lazy,
        const char ** trigger_patterns,
        size_t num_trigger_patterns,
        const TokenId * trigger_tokens,
        size_t num_trigger_tokens);


std::unique_ptr<Grammar> grammar_clone(const Grammar & grammar);

// Apply grammar constraints to a sampling candidate array (rejected
// candidates get logit = -inf). Grammar must be applied first, before
// temperature/top-k/top-p filtering (see sampler.h).
void grammar_apply(const Grammar & grammar, CandidateArray * cur_p);

void grammar_accept(Grammar & grammar, TokenId token);
void grammar_accept_str(Grammar & grammar, const std::string & piece);
void grammar_accept_token(Grammar & grammar, TokenId token, const std::string & piece);

// True if a token rule names the token; char rules do not match it.
bool grammar_is_opaque(const Grammar & grammar, TokenId token);

} // namespace quant
