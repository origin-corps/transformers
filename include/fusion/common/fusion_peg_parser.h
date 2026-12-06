// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/peg-parser.h @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// Special-token table construction takes the vocab ops table from the seam (vocab owned by the vocab slice).
#pragma once

#include "fusion/common/fusion_json_schema.h"
#include "fusion/common/fusion_json.h"
#include "fusion/common/fusion_core_seam.h"
#include "fusion/common/fusion_trie.h"

#include <memory>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <string>
#include <string_view>
#include <functional>
#include <vector>
#include <variant>

struct fusion_grammar_builder;

class fusion_peg_parser_builder;

using fusion_peg_parser_id = size_t;
constexpr fusion_peg_parser_id FUSION_PEG_INVALID_PARSER_ID = static_cast<fusion_peg_parser_id>(-1);

using fusion_peg_ast_id = size_t;
constexpr fusion_peg_ast_id FUSION_PEG_INVALID_AST_ID = static_cast<fusion_peg_ast_id>(-1);

// Lightweight wrapper around fusion_peg_parser_id for convenience
class fusion_peg_parser {
    fusion_peg_parser_id id_;
    fusion_peg_parser_builder & builder_;

  public:
    fusion_peg_parser(const fusion_peg_parser & other) : id_(other.id_), builder_(other.builder_) {}
    fusion_peg_parser(fusion_peg_parser_id id, fusion_peg_parser_builder & builder) : id_(id), builder_(builder) {}

    fusion_peg_parser & operator=(const fusion_peg_parser & other);
    fusion_peg_parser & operator+=(const fusion_peg_parser & other);
    fusion_peg_parser & operator|=(const fusion_peg_parser & other);

    operator fusion_peg_parser_id() const { return id_; }
    fusion_peg_parser_id id() const { return id_; }

    fusion_peg_parser_builder & builder() const { return builder_; }

    // Creates a sequence
    fusion_peg_parser operator+(const fusion_peg_parser & other) const;

    // Creates a sequence separated by spaces.
    fusion_peg_parser operator<<(const fusion_peg_parser & other) const;

    // Creates a choice
    fusion_peg_parser operator|(const fusion_peg_parser & other) const;

    fusion_peg_parser operator+(const char * str) const;
    fusion_peg_parser operator+(const std::string & str) const;
    fusion_peg_parser operator<<(const char * str) const;
    fusion_peg_parser operator<<(const std::string & str) const;
    fusion_peg_parser operator|(const char * str) const;
    fusion_peg_parser operator|(const std::string & str) const;
};

fusion_peg_parser operator+(const char * str, const fusion_peg_parser & p);
fusion_peg_parser operator+(const std::string & str, const fusion_peg_parser & p);
fusion_peg_parser operator<<(const char * str, const fusion_peg_parser & p);
fusion_peg_parser operator<<(const std::string & str, const fusion_peg_parser & p);
fusion_peg_parser operator|(const char * str, const fusion_peg_parser & p);
fusion_peg_parser operator|(const std::string & str, const fusion_peg_parser & p);

enum fusion_peg_parse_result_type {
    FUSION_PEG_PARSE_RESULT_FAIL            = 0,
    FUSION_PEG_PARSE_RESULT_SUCCESS         = 1,
    FUSION_PEG_PARSE_RESULT_NEED_MORE_INPUT = 2,
};

const char * fusion_peg_parse_result_type_name(fusion_peg_parse_result_type type);

// A run of input bytes that does not decode as UTF-8
struct fusion_peg_invalid_utf8 {
    size_t pos;
    size_t len;
};

struct fusion_peg_ast_node {
    fusion_peg_ast_id id;
    std::string rule;
    std::string tag;
    size_t start;
    size_t end;
    std::string_view text;
    std::vector<fusion_peg_ast_id> children;

    bool is_partial = false;

    // Invalid UTF-8 inside the node, in ascending order
    std::vector<fusion_peg_invalid_utf8> invalid_utf8;

    // Returns the text with every invalid run replaced by U+FFFD
    std::string sanitized_text() const;
};

struct fusion_peg_parse_result;

using fusion_peg_ast_visitor = std::function<void(const fusion_peg_ast_node & node)>;

class fusion_peg_ast_arena {
    std::vector<fusion_peg_ast_node> nodes_;
  public:
    fusion_peg_ast_id add_node(
        const std::string & rule,
        const std::string & tag,
        size_t start,
        size_t end,
        std::string_view text,
        std::vector<fusion_peg_ast_id> children,
        bool is_partial = false,
        std::vector<fusion_peg_invalid_utf8> invalid_utf8 = {}
    ) {
        fusion_peg_ast_id id = nodes_.size();
        nodes_.push_back({id, rule, tag, start, end, text, std::move(children), is_partial, std::move(invalid_utf8)});
        return id;
    }

    const fusion_peg_ast_node & get(fusion_peg_ast_id id) const { return nodes_.at(id); }

    fusion_peg_ast_id find_by_tag(const fusion_peg_ast_node & parent, const std::string & tag, int max_depth = 3) const;
    fusion_peg_ast_id find_by_rule(const fusion_peg_ast_node & parent, const std::string & tag, int max_depth = 3) const;

    size_t size() const { return nodes_.size(); }

    void clear() { nodes_.clear(); }

    void visit(fusion_peg_ast_id id, const fusion_peg_ast_visitor & visitor) const;
    void visit(const fusion_peg_parse_result & result, const fusion_peg_ast_visitor & visitor) const;

    std::string dump();
};

struct fusion_peg_parse_result {
    fusion_peg_parse_result_type type = FUSION_PEG_PARSE_RESULT_FAIL;
    size_t start = 0;
    size_t end = 0;

    std::vector<fusion_peg_ast_id> nodes;

    // Invalid UTF-8 consumed by this result, carried up to the enclosing AST nodes
    std::vector<fusion_peg_invalid_utf8> invalid_utf8;

    fusion_peg_parse_result() = default;

    fusion_peg_parse_result(fusion_peg_parse_result_type type, size_t start)
        : type(type), start(start), end(start) {}

    fusion_peg_parse_result(fusion_peg_parse_result_type type, size_t start, size_t end)
        : type(type), start(start), end(end) {}

    fusion_peg_parse_result(fusion_peg_parse_result_type type, size_t start, size_t end, std::vector<fusion_peg_ast_id> nodes, std::vector<fusion_peg_invalid_utf8> invalid_utf8 = {})
        : type(type), start(start), end(end), nodes(std::move(nodes)), invalid_utf8(std::move(invalid_utf8)) {}

    bool fail() const { return type == FUSION_PEG_PARSE_RESULT_FAIL; }
    bool need_more_input() const { return type == FUSION_PEG_PARSE_RESULT_NEED_MORE_INPUT; }
    bool success() const { return type == FUSION_PEG_PARSE_RESULT_SUCCESS; }
};

enum fusion_peg_parse_flags {
    FUSION_PEG_PARSE_FLAG_NONE     = 0,
    FUSION_PEG_PARSE_FLAG_LENIENT  = 1 << 0,
    FUSION_PEG_PARSE_FLAG_DEBUG    = 1 << 1,
    FUSION_PEG_PARSE_FLAG_COMPLETE = 1 << 2,
};

inline fusion_peg_parse_flags operator|(fusion_peg_parse_flags a, fusion_peg_parse_flags b) {
    return static_cast<fusion_peg_parse_flags>(int(a) | int(b));
}

inline fusion_peg_parse_flags & operator|=(fusion_peg_parse_flags & a, fusion_peg_parse_flags b) {
    return a = a | b;
}

inline fusion_peg_parse_flags operator&(fusion_peg_parse_flags a, fusion_peg_parse_flags b) {
    return static_cast<fusion_peg_parse_flags>(int(a) & int(b));
}

inline fusion_peg_parse_flags operator~(fusion_peg_parse_flags a) {
    return static_cast<fusion_peg_parse_flags>(~int(a));
}

struct fusion_peg_recursion_error : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

struct fusion_peg_token {
    std::string      text;
    fusion_token_attr attr;
};

struct fusion_peg_tokens {
    std::unordered_map<fusion_token, fusion_peg_token> tokens;
    std::unordered_map<std::string, fusion_token>      ids;

    fusion_peg_tokens() = default;
    explicit fusion_peg_tokens(const fusion_vocab * vocab, const fusion_vocab_ops * ops = nullptr);

    // FUSION_TOKEN_NULL if text is not a special token
    fusion_token token_id(const std::string & text) const;
};

struct fusion_peg_parse_context {
    std::string input;               // [h,   e,  l,  l,  o,  _,  w,  o,  r,  l,  d]
    std::vector<fusion_token> tokens; // [id, -1, -1, -1, -1, id, -1, -1, -1, -1, -1]
    fusion_peg_parse_flags flags;
    fusion_peg_ast_arena ast;

    int parse_depth;
    std::vector<int> rule_depth; // index: rule child id

    fusion_peg_parse_context(fusion_peg_parse_flags flags = FUSION_PEG_PARSE_FLAG_NONE)
        : flags(flags), parse_depth(0) {}

    fusion_peg_parse_context(const std::string & input, fusion_peg_parse_flags flags = FUSION_PEG_PARSE_FLAG_NONE)
        : input(input), flags(flags), parse_depth(0) {}

    fusion_peg_parse_context(std::string input, std::vector<fusion_token> tokens, fusion_peg_parse_flags flags = FUSION_PEG_PARSE_FLAG_NONE)
        : input(std::move(input)), tokens(std::move(tokens)), flags(flags), parse_depth(0) {
        FUSION_ASSERT(this->tokens.empty() || this->tokens.size() == this->input.size());
    }

    bool is_lenient() const { return flags & FUSION_PEG_PARSE_FLAG_LENIENT; }
    bool is_debug() const { return flags & FUSION_PEG_PARSE_FLAG_DEBUG; }
    bool is_complete() const { return flags & FUSION_PEG_PARSE_FLAG_COMPLETE; }
};

class fusion_peg_arena;

// Parser variants
struct fusion_peg_epsilon_parser {};

struct fusion_peg_start_parser {};

struct fusion_peg_end_parser {};

struct fusion_peg_literal_parser {
    std::string literal;
};

struct fusion_peg_token_parser {
    fusion_token token;
    std::string piece;
};

// Matches one token that is not one of the tokens
struct fusion_peg_token_not_parser {
    std::vector<fusion_token> tokens;
};

struct fusion_peg_sequence_parser {
    std::vector<fusion_peg_parser_id> children;
};

struct fusion_peg_choice_parser {
    std::vector<fusion_peg_parser_id> children;
};

struct fusion_peg_repetition_parser {
    fusion_peg_parser_id child;
    int min_count;
    int max_count;  // -1 for unbounded
};

struct fusion_peg_and_parser {
    fusion_peg_parser_id child;
};

struct fusion_peg_not_parser {
    fusion_peg_parser_id child;
};

struct fusion_peg_any_parser {};

struct fusion_peg_space_parser {};

struct fusion_peg_chars_parser {
    struct char_range {
        uint32_t start;
        uint32_t end;
        bool contains(uint32_t codepoint) const { return codepoint >= start && codepoint <= end; }
    };

    std::string pattern;
    std::vector<char_range> ranges;
    bool negated;
    int min_count;
    int max_count;  // -1 for unbounded
};

struct fusion_peg_string_parser {
    char delimiter;
};

// A delimiter an until parser stops at, and the parser that follows it when the delimiter is consumed
struct fusion_peg_until_branch {
    fusion_peg_parser_id delimiter;
    fusion_peg_parser_id rest = FUSION_PEG_INVALID_PARSER_ID;
};

struct fusion_peg_until_parser {
    std::vector<fusion_peg_until_branch> branches;
    bool                                 include  = false; // consume the first delimiter and parse the rest of its branch
    bool                                 optional = false; // with include, the input may end before any delimiter
    fusion_peg_parser_id                 content  = FUSION_PEG_INVALID_PARSER_ID; // with include, parsed up to the delimiter
    fusion_trie                          matcher;          // each pattern valued by its branch
};

struct fusion_peg_schema_parser {
    fusion_peg_parser_id child;
    std::string name;
    fusion_chat_schema_document_ptr doc;  // owns node
    const fusion_chat_schema * node = nullptr;

    // Indicates if the GBNF should accept a raw string that matches the schema.
    bool raw;
};

struct fusion_peg_rule_parser {
    std::string name;
    fusion_peg_parser_id child;
    bool trigger;
    // set when the rule has a start and rest, the lazy grammar scans for the start
    fusion_peg_parser_id start = FUSION_PEG_INVALID_PARSER_ID;
    fusion_peg_parser_id rest  = FUSION_PEG_INVALID_PARSER_ID;
};

struct fusion_peg_ref_parser {
    std::string name;
};

struct fusion_peg_atomic_parser {
    fusion_peg_parser_id child;
};

struct fusion_peg_tag_parser {
    fusion_peg_parser_id child;
    std::string tag;
};

struct fusion_peg_gbnf_parser {
    fusion_peg_parser_id child;
    std::string grammar;
};

// Variant holding all parser types
using fusion_peg_parser_variant = std::variant<
    fusion_peg_epsilon_parser,
    fusion_peg_start_parser,
    fusion_peg_end_parser,
    fusion_peg_literal_parser,
    fusion_peg_token_parser,
    fusion_peg_token_not_parser,
    fusion_peg_sequence_parser,
    fusion_peg_choice_parser,
    fusion_peg_repetition_parser,
    fusion_peg_and_parser,
    fusion_peg_not_parser,
    fusion_peg_any_parser,
    fusion_peg_space_parser,
    fusion_peg_chars_parser,
    fusion_peg_string_parser,
    fusion_peg_until_parser,
    fusion_peg_schema_parser,
    fusion_peg_rule_parser,
    fusion_peg_ref_parser,
    fusion_peg_atomic_parser,
    fusion_peg_tag_parser,
    fusion_peg_gbnf_parser
>;

class fusion_peg_arena {
    std::vector<fusion_peg_parser_variant> parsers_;
    std::unordered_map<std::string, fusion_peg_parser_id> rules_;
    fusion_peg_parser_id root_ = FUSION_PEG_INVALID_PARSER_ID;
    fusion_peg_tokens tokens_;

  public:
    const fusion_peg_parser_variant & get(fusion_peg_parser_id id) const { return parsers_.at(id); }
    fusion_peg_parser_variant & get(fusion_peg_parser_id id) { return parsers_.at(id); }

    size_t size() const { return parsers_.size(); }
    bool empty() const { return parsers_.empty(); }

    fusion_peg_parser_id get_rule(const std::string & name) const;
    bool has_rule(const std::string & name) const { return rules_.find(name) != rules_.end(); }

    fusion_peg_parser_id root() const { return root_; }
    void set_root(fusion_peg_parser_id id) { root_ = id; }

    const fusion_peg_tokens & tokens() const { return tokens_; }

    fusion_peg_parse_result parse(fusion_peg_parse_context & ctx, size_t start = 0) const;
    fusion_peg_parse_result parse(fusion_peg_parser_id id, fusion_peg_parse_context & ctx, size_t start) const;

    void resolve_refs();

    void build_grammar(const fusion_grammar_builder & builder, bool lazy = false) const;

    std::string dump(fusion_peg_parser_id id) const;

    friend class fusion_peg_parser_builder;

  private:
    std::string dump_impl(fusion_peg_parser_id id, std::set<fusion_peg_parser_id> & visited) const;

    fusion_peg_parser_id add_parser(fusion_peg_parser_variant parser);
    void add_rule(const std::string & name, fusion_peg_parser_id id);

    fusion_peg_parser_id resolve_ref(fusion_peg_parser_id id);
};

class fusion_peg_parser_builder {
    fusion_peg_arena arena_;

    fusion_peg_parser wrap(fusion_peg_parser_id id) { return fusion_peg_parser(id, *this); }
    fusion_peg_parser add(const fusion_peg_parser_variant & p) { return wrap(arena_.add_parser(p)); }

  public:
    fusion_peg_parser_builder();
    explicit fusion_peg_parser_builder(fusion_peg_tokens tokens);

    // Match nothing, always succeed.
    //   S -> ε
    fusion_peg_parser eps() { return add(fusion_peg_epsilon_parser{}); }

    // Matches the start of the input.
    //   S -> ^
    fusion_peg_parser start() { return add(fusion_peg_start_parser{}); }

    // Matches the end of the input.
    //   S -> $
    fusion_peg_parser end() { return add(fusion_peg_end_parser{}); }

    // Matches an exact literal string.
    //   S -> "hello"
    fusion_peg_parser literal(const std::string & literal) { return add(fusion_peg_literal_parser{literal}); }

    // Matches a token. Falls back to a literal if the token is not registered with the builder.
    //   S -> <[token-id]>
    fusion_peg_parser token(const std::string & piece);

    // Matches one of the tokens. With negate, matches one token that is not in the set.
    // A negated set may only name tokens registered with the builder.
    //   S -> <[id1]> | <[id2]> | ...  or  !<[id1,id2,...]>
    fusion_peg_parser token(const std::vector<std::string> & pieces, bool negate = false);
    fusion_peg_parser token(std::initializer_list<std::string> pieces, bool negate = false) { return token(std::vector<std::string>(pieces), negate); }

    // Matches a sequence of parsers in order, all must succeed.
    //   S -> A B C
    fusion_peg_parser sequence() { return add(fusion_peg_sequence_parser{}); }
    fusion_peg_parser sequence(const std::vector<fusion_peg_parser_id> & parsers);
    fusion_peg_parser sequence(const std::vector<fusion_peg_parser> & parsers);
    fusion_peg_parser sequence(std::initializer_list<fusion_peg_parser> parsers);

    // Matches the first parser that succeeds from a list of alternatives.
    //   S -> A | B | C
    fusion_peg_parser choice() { return add(fusion_peg_choice_parser{}); }
    fusion_peg_parser choice(const std::vector<fusion_peg_parser_id> & parsers);
    fusion_peg_parser choice(const std::vector<fusion_peg_parser> & parsers);
    fusion_peg_parser choice(std::initializer_list<fusion_peg_parser> parsers);

    // Matches one or more repetitions of a parser.
    //   S -> A+
    fusion_peg_parser one_or_more(const fusion_peg_parser & p) { return repeat(p, 1, -1); }

    // Matches zero or more repetitions of a parser, always succeeds.
    //   S -> A*
    fusion_peg_parser zero_or_more(const fusion_peg_parser & p) { return repeat(p, 0, -1); }

    // Matches zero or one occurrence of a parser, always succeeds.
    //   S -> A?
    fusion_peg_parser optional(const fusion_peg_parser & p) { return repeat(p, 0, 1); }

    // Positive lookahead: succeeds if child parser succeeds, consumes no input.
    //   S -> &A
    fusion_peg_parser peek(const fusion_peg_parser & p) { return add(fusion_peg_and_parser{p}); }

    // Negative lookahead: succeeds if child parser fails, consumes no input.
    //   S -> !A
    fusion_peg_parser negate(const fusion_peg_parser & p) { return add(fusion_peg_not_parser{p}); }

    // Matches any single character.
    //   S -> .
    fusion_peg_parser any() { return add(fusion_peg_any_parser{}); }

    // Matches between min and max repetitions of characters from a character class.
    //   S -> [a-z]{m,n}
    //
    // Use -1 for max to represent unbounded repetition (equivalent to {m,})
    fusion_peg_parser chars(const std::string & classes, int min = 1, int max = -1);

    // Creates a lightweight reference to a named rule (resolved during build()).
    // Use this for forward references in recursive grammars.
    //   expr_ref -> expr
    fusion_peg_parser ref(const std::string & name) { return add(fusion_peg_ref_parser{name}); }

    // Matches zero or more whitespace characters (space, tab, newline).
    //   S -> [ \t\n]*
    fusion_peg_parser space() { return add(fusion_peg_space_parser{}); }

    // Matches all characters until a delimiter is found (delimiter not consumed).
    // Invalid UTF-8 is consumed and recorded on the AST nodes.
    //   S -> (!delim .)*
    fusion_peg_parser until(const std::string & delimiter) { return until_one_of({delimiter}); }

    // Matches all characters until one of the delimiters in the list is found (delimiter not consumed).
    //   S -> (!delim .)*
    fusion_peg_parser until_one_of(const std::vector<std::string> & delimiters);

    // Matches all characters until the delimiter is found (delimiter not consumed).
    // The delimiter may only be a sequence of literals, tokens, and choices of them. Tags and atomics may wrap them.
    //   S -> (!delim .)*
    fusion_peg_parser until(const fusion_peg_parser & delimiter);

    // Matches everything
    //   S -> .*
    fusion_peg_parser rest() { return until_one_of({}); }

    // Matches content, then the first delimiter, then the rest of the branch of that delimiter.
    // Branches must not share a delimiter. With optional, the input may end before any delimiter.
    //   S -> C (D1 R1 | D2 R2 | ...)
    fusion_peg_parser through(const fusion_peg_parser & content, const std::vector<fusion_peg_until_branch> & branches, bool optional = false);
    fusion_peg_parser through(const fusion_peg_parser & content, std::initializer_list<fusion_peg_until_branch> branches, bool optional = false) { return through(content, std::vector<fusion_peg_until_branch>(branches), optional); }
    fusion_peg_parser through(const fusion_peg_parser & content, const fusion_peg_parser & delimiter) { return through(content, { { delimiter } }); }
    fusion_peg_parser through(const fusion_peg_parser & content, const std::string & delimiter) { return through(content, literal(delimiter)); }

    // Matches between min and max repetitions of a parser (inclusive).
    //   S -> A{m,n}
    // Use -1 for max to represent unbounded repetition (equivalent to {m,})
    fusion_peg_parser repeat(const fusion_peg_parser & p, int min, int max) { return add(fusion_peg_repetition_parser{p, min,max}); }

    // Matches exactly n repetitions of a parser.
    //   S -> A{n}
    fusion_peg_parser repeat(const fusion_peg_parser & p, int n) { return repeat(p, n, n); }

    // Matches a double-quoted string: '"' content '"' space
    fusion_peg_parser double_quoted_string();

    // Matches a single-quoted string: "'" content "'" space
    fusion_peg_parser single_quoted_string();

    // Matches a string that accepts both double-quoted and single-quoted styles.
    fusion_peg_parser quoted_string();

    // Matches string content without the surrounding delimiter.
    fusion_peg_parser string_content(char delimiter);

    // Creates a complete JSON parser supporting objects, arrays, strings, numbers, booleans, and null.
    //   value -> object | array | string | number | true | false | null
    fusion_peg_parser json();
    fusion_peg_parser json_object();
    fusion_peg_parser json_string();
    fusion_peg_parser json_array();
    fusion_peg_parser json_number();
    fusion_peg_parser json_bool();
    fusion_peg_parser json_null();

    // Matches a JSON object member with a key and associated parser as the
    // value.
    fusion_peg_parser json_member(const std::string & key, const fusion_peg_parser & p);

    // Creates a complete Python format parser supporting dicts, arrays, strings, numbers, booleans, and None.
    // Differs from JSON: uses True/False/None, accepts both single and double-quoted strings.
    //   value -> dict | array | string | number | True | False | None
    fusion_peg_parser python_value();
    fusion_peg_parser python_dict();
    fusion_peg_parser python_string();
    fusion_peg_parser python_array();
    fusion_peg_parser python_number();
    fusion_peg_parser python_bool();
    fusion_peg_parser python_null();

    // A marker, i.e. text delimited by a pair of <> or []
    fusion_peg_parser marker();

    // Wraps a parser with the schema its GBNF is generated from, a node of the document that owns it
    fusion_peg_parser schema(const fusion_peg_parser & p, const std::string & name, fusion_chat_schema_document_ptr doc, const fusion_chat_schema & node, bool raw = false);

    // Parses the JSON schema into a document of its own
    fusion_peg_parser schema(const fusion_peg_parser & p, const std::string & name, const fusion_json & schema, bool raw = false);

    // Creates a named rule, stores it in the grammar, and returns a ref.
    // If trigger=true, marks this rule as an entry point for lazy grammar generation.
    //   auto json = p.rule("json", json_obj | json_arr | ...)
    fusion_peg_parser rule(const std::string & name, const fusion_peg_parser & p, bool trigger = false);

    // Creates a named rule using a builder function, and returns a ref.
    // If trigger=true, marks this rule as an entry point for lazy grammar generation.
    //   auto json = p.rule("json", [&]() { return json_object() | json_array() | ... })
    fusion_peg_parser rule(const std::string & name, const std::function<fusion_peg_parser()> & builder, bool trigger = false);

    // Creates a trigger rule. When generating a lazy grammar from the parser,
    // only trigger rules and descendents are emitted.
    fusion_peg_parser trigger_rule(const std::string & name, const fusion_peg_parser & p) { return rule(name, p, true); }
    fusion_peg_parser trigger_rule(const std::string & name, const std::function<fusion_peg_parser()> & builder) { return rule(name, builder, true); }

    // Creates a trigger rule that matches start followed by rest. A lazy grammar scans for the start of any such rule, then only allows its rest.
    // The start has the same limits as an until() delimiter.
    fusion_peg_parser trigger_rule(const std::string & name, const fusion_peg_parser & start, const fusion_peg_parser & rest);

    // Creates an atomic parser. Atomic parsers do not create an AST node if
    // the child results in a partial parse, i.e. NEEDS_MORE_INPUT. This is
    // intended for situations where partial output is undesirable.
    fusion_peg_parser atomic(const fusion_peg_parser & p) { return add(fusion_peg_atomic_parser{p}); }

    // Tags create nodes in the generated AST for semantic purposes.
    // Unlike rules, you can tag multiple nodes with the same tag.
    fusion_peg_parser tag(const std::string & tag, const fusion_peg_parser & p) { return add(fusion_peg_tag_parser{p.id(), tag}); }

    // Wraps a child parser but emits a custom GBNF grammar string instead of
    // the child's grammar. Parsing delegates entirely to the child.
    fusion_peg_parser gbnf(const fusion_peg_parser & p, const std::string & grammar) { return add(fusion_peg_gbnf_parser{p, grammar}); }

    void set_root(const fusion_peg_parser & p);

    fusion_peg_arena build();
};

// Helper function for building parsers
fusion_peg_arena fusion_build_peg_parser(const std::function<fusion_peg_parser(fusion_peg_parser_builder & builder)> & fn);
