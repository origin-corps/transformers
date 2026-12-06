// Change notice: ported from the pinned reference test suite (4f96610e), grammar parser.
// Identifiers renamed to the quant namespace; assertions unchanged.
#ifdef NDEBUG
#undef NDEBUG
#endif

#include "quant/grammar.h"
#include "quant/vocab.h"
using namespace quant;

// TODO: grammar parser test

#include <cassert>

static const char * type_str(GreType type) {
    switch (type) {
        case GreType::kChar: return "GreType::kChar";
        case GreType::kCharNot: return "GreType::kCharNot";
        case GreType::kCharAlt: return "GreType::kCharAlt";
        case GreType::kCharRngUpper: return "GreType::kCharRngUpper";
        case GreType::kRuleRef: return "GreType::kRuleRef";
        case GreType::kAlt: return "GreType::kAlt";
        case GreType::kEnd: return "GreType::kEnd";
        default: return "?";
    }
}

static void verify_parsing(const char *grammar_bytes, const std::vector<std::pair<std::string, uint32_t>> expected, const std::vector<GrammarElement> &expected_rules) {
    uint32_t index = 0;
    GrammarParser parsed_grammar;
    parsed_grammar.parse(grammar_bytes);

    std::map<uint32_t, std::string> symbol_names;
    for (auto it = parsed_grammar.symbol_ids.begin(); it != parsed_grammar.symbol_ids.end(); ++it) {
        symbol_names[it->second] = it->first;
    }

    auto print_all = [&]() {
        fprintf(stderr, "    verify_parsing(R\"\"\"(%s)\"\"\", {\n", grammar_bytes);
        for (auto it = parsed_grammar.symbol_ids.begin(); it != parsed_grammar.symbol_ids.end(); ++it) {
            fprintf(stderr, "        {\"%s\", %u},\n", it->first.c_str(), it->second);
        }
        fprintf(stderr, "    }, {\n");
        for (size_t i_rule = 0; i_rule < parsed_grammar.rules.size(); i_rule++) {
            fprintf(stderr, "        // %s (index %zu)\n", symbol_names[i_rule].c_str(), i_rule);
            auto & rule = parsed_grammar.rules[i_rule];
            for (uint32_t i = 0; i < rule.size(); i++) {
                std::string rule_str;
                fprintf(stderr, "        {%s, ", type_str(rule[i].type));
                if (rule[i].type == GreType::kChar || rule[i].type == GreType::kCharAlt ||
                    rule[i].type == GreType::kCharNot || rule[i].type == GreType::kCharRngUpper) {
                    char c = rule[i].value;
                    if (c == '\n') {
                        fprintf(stderr, "'\\n'");
                    } else if (c == '\t') {
                        fprintf(stderr, "'\\t'");
                    } else if (c == '\r') {
                        fprintf(stderr, "'\\r'");
                    } else if (c == '\0') {
                        fprintf(stderr, "'\\0'");
                    } else {
                        fprintf(stderr, "'%c'", c);
                    }
                } else if (rule[i].type == GreType::kRuleRef) {
                    fprintf(stderr, "/* %s */ %u", symbol_names[rule[i].value].c_str(), rule[i].value);
                } else {
                    fprintf(stderr, "%u", rule[i].value);
                }
                fprintf(stderr, "},\n");
            }
        }
        fprintf(stderr, "    });\n");
    };

    if (getenv("TEST_GRAMMAR_PARSER_PRINT_ALL")) {
        print_all();
        fprintf(stderr, "\n");
        return;
    }

    fprintf(stderr, "Testing grammar:%s\n", grammar_bytes);

    if (parsed_grammar.symbol_ids.size() != expected.size()) {
        fprintf(stderr, "Code to update expectation (set TEST_GRAMMAR_PARSER_PRINT_ALL=1 to print all):\n");
        print_all();
        assert(parsed_grammar.symbol_ids.size() == expected.size());
    }

    for (auto it = parsed_grammar.symbol_ids.begin(); it != parsed_grammar.symbol_ids.end(); ++it)
    {
        std::string key = it->first;
        uint32_t value = it->second;
        std::pair<std::string, uint32_t> expected_pair = expected[index];

        // pretty print error message before asserting
        if (expected_pair.first != key || expected_pair.second != value)
        {
            fprintf(stderr, "index: %u\n", index);
            fprintf(stderr, "expected_pair: %s, %u\n", expected_pair.first.c_str(), expected_pair.second);
            fprintf(stderr, "actual_pair: %s, %u\n", key.c_str(), value);
            fprintf(stderr, "expected_pair != actual_pair\n");
            fprintf(stderr, "Code to update expectation (set TEST_GRAMMAR_PARSER_PRINT_ALL=1 to print all):\n");
            print_all();
        }

        assert(expected_pair.first == key && expected_pair.second == value);

        index++;
    }

    index = 0;
    for (auto rule : parsed_grammar.rules)
    {
        // compare rule to expected rule
        for (uint32_t i = 0; i < rule.size(); i++)
        {
            GrammarElement element = rule[i];
            GrammarElement expected_element = expected_rules[index];

            // pretty print error message before asserting
            if (expected_element.type != element.type || expected_element.value != element.value)
            {
                fprintf(stderr, "index: %u\n", index);
                fprintf(stderr, "expected_element: %s, %u\n", type_str(expected_element.type), expected_element.value);
                fprintf(stderr, "actual_element: %s, %u\n", type_str(element.type), element.value);
                fprintf(stderr, "expected_element != actual_element\n");
                fprintf(stderr, "all elements:\n");
                fprintf(stderr, "Code to update expectation (set TEST_GRAMMAR_PARSER_PRINT_ALL=1 to print all):\n");
                print_all();
            }

            assert(expected_element.type == element.type && expected_element.value == element.value);
            index++;
        }
    }
}

static void verify_failure(const char * grammar_bytes) {
    fprintf(stderr, "Testing expected failure:%s\n", grammar_bytes);
    GrammarParser result;
    result.parse(grammar_bytes);
    assert(result.rules.empty() && "should have failed");
}

int main()
{
    verify_failure(R"""(
        root ::= "a"{,}"
    )""");

    verify_failure(R"""(
        root ::= (((((([^x]*){0,99}){0,99}){0,99}){0,99}){0,99}){0,99}
    )""");

    verify_failure(R"""(
        root ::= "a"{,10}"
    )""");

    verify_failure(R"""(
        root ::= "a"{5000}
    )""");

    verify_failure(R"""(
        root ::= "a"{5000,}
    )""");

    verify_failure(R"""(
        root ::= "a"{5000,6000}
    )""");

    // Recursion depth limit exceeded (Issue #29495)
    {
        std::string deep_grammar = "root ::= ";
        int n_depth = 300;
        for (int i = 0; i < n_depth; ++i) {
            deep_grammar += "(";
        }
        deep_grammar += "\"x\"";
        for (int i = 0; i < n_depth; ++i) {
            deep_grammar += ")";
        }
        verify_failure(deep_grammar.c_str());
    }

    verify_failure(R"""(
        root ::= <[9-5]>
    )""");

    verify_failure(R"""(
        root ::= <[4294967296]>
    )""");

    verify_parsing(R"""(
        root ::= "a"{0,5000}
    )""", {
        {"root", 0},
        {"root_1", 1},
    }, {
        // root (index 0)
        {GreType::kRuleRef, /* root_1 */ 1},
        {GreType::kEnd, 0},
        // root_1 (index 1)
        {GreType::kChar, 'a'},
        {GreType::kRuleRef, /* root_1 */ 1},
        {GreType::kAlt, 0},
        {GreType::kEnd, 0},
    });

    verify_parsing(R"""(
        root ::= "a"{3,5000}
    )""", {
        {"root", 0},
        {"root_1", 1},
    }, {
        // root (index 0)
        {GreType::kChar, 'a'},
        {GreType::kChar, 'a'},
        {GreType::kChar, 'a'},
        {GreType::kRuleRef, /* root_1 */ 1},
        {GreType::kEnd, 0},
        // root_1 (index 1)
        {GreType::kChar, 'a'},
        {GreType::kRuleRef, /* root_1 */ 1},
        {GreType::kAlt, 0},
        {GreType::kEnd, 0},
    });

    verify_parsing(R"""(
        root  ::= "a"
    )""", {
        {"root", 0},
    }, {
        // root (index 0)
        {GreType::kChar, 'a'},
        {GreType::kEnd, 0},
    });

    verify_parsing(R"""(
        root  ::= "a" | [bdx-z] | [^1-3]
    )""", {
        {"root", 0},
    }, {
        // root (index 0)
        {GreType::kChar, 'a'},
        {GreType::kAlt, 0},
        {GreType::kChar, 'b'},
        {GreType::kCharAlt, 'd'},
        {GreType::kCharAlt, 'x'},
        {GreType::kCharRngUpper, 'z'},
        {GreType::kAlt, 0},
        {GreType::kCharNot, '1'},
        {GreType::kCharRngUpper, '3'},
        {GreType::kEnd, 0},
    });

    verify_parsing(R"""(
        root  ::= a+
        a     ::= "a"
    )""", {
        {"a", 1},
        {"root", 0},
        {"root_2", 2},
    }, {
        // root (index 0)
        {GreType::kRuleRef, /* a */ 1},
        {GreType::kRuleRef, /* root_2 */ 2},
        {GreType::kEnd, 0},
        // a (index 1)
        {GreType::kChar, 'a'},
        {GreType::kEnd, 0},
        // root_2 (index 2)
        {GreType::kRuleRef, /* a */ 1},
        {GreType::kRuleRef, /* root_2 */ 2},
        {GreType::kAlt, 0},
        {GreType::kEnd, 0},
    });

    verify_parsing(R"""(
        root  ::= "a"+
    )""", {
        {"root", 0},
        {"root_1", 1},
    }, {
        // root (index 0)
        {GreType::kChar, 'a'},
        {GreType::kRuleRef, /* root_1 */ 1},
        {GreType::kEnd, 0},
        // root_1 (index 1)
        {GreType::kChar, 'a'},
        {GreType::kRuleRef, /* root_1 */ 1},
        {GreType::kAlt, 0},
        {GreType::kEnd, 0},
    });

    verify_parsing(R"""(
        root  ::= a?
        a     ::= "a"
    )""", {
        {"a", 1},
        {"root", 0},
        {"root_2", 2},
    }, {
        // root (index 0)
        {GreType::kRuleRef, /* root_2 */ 2},
        {GreType::kEnd, 0},
        // a (index 1)
        {GreType::kChar, 'a'},
        {GreType::kEnd, 0},
        // root_2 (index 2)
        {GreType::kRuleRef, /* a */ 1},
        {GreType::kAlt, 0},
        {GreType::kEnd, 0},
    });

    verify_parsing(R"""(
        root  ::= "a"?
    )""", {
        {"root", 0},
        {"root_1", 1},
    }, {
        // root (index 0)
        {GreType::kRuleRef, /* root_1 */ 1},
        {GreType::kEnd, 0},
        // root_1 (index 1)
        {GreType::kChar, 'a'},
        {GreType::kAlt, 0},
        {GreType::kEnd, 0},
    });

    verify_parsing(R"""(
        root  ::= a*
        a     ::= "a"
    )""", {
        {"a", 1},
        {"root", 0},
        {"root_2", 2},
    }, {
        // root (index 0)
        {GreType::kRuleRef, /* root_2 */ 2},
        {GreType::kEnd, 0},
        // a (index 1)
        {GreType::kChar, 'a'},
        {GreType::kEnd, 0},
        // root_2 (index 2)
        {GreType::kRuleRef, /* a */ 1},
        {GreType::kRuleRef, /* root_2 */ 2},
        {GreType::kAlt, 0},
        {GreType::kEnd, 0},
    });

    verify_parsing(R"""(
        root  ::= "a"*
    )""", {
        {"root", 0},
        {"root_1", 1},
    }, {
        // root (index 0)
        {GreType::kRuleRef, /* root_1 */ 1},
        {GreType::kEnd, 0},
        // root_1 (index 1)
        {GreType::kChar, 'a'},
        {GreType::kRuleRef, /* root_1 */ 1},
        {GreType::kAlt, 0},
        {GreType::kEnd, 0},
    });

    verify_parsing(R"""(
        root  ::= "a"{2}
    )""", {
        {"root", 0},
    }, {
        // root (index 0)
        {GreType::kChar, 'a'},
        {GreType::kChar, 'a'},
        {GreType::kEnd, 0},
    });

    verify_parsing(R"""(
        root  ::= "a"{2,}
    )""", {
        {"root", 0},
        {"root_1", 1},
    }, {
        // root (index 0)
        {GreType::kChar, 'a'},
        {GreType::kChar, 'a'},
        {GreType::kRuleRef, /* root_1 */ 1},
        {GreType::kEnd, 0},
        // root_1 (index 1)
        {GreType::kChar, 'a'},
        {GreType::kRuleRef, /* root_1 */ 1},
        {GreType::kAlt, 0},
        {GreType::kEnd, 0},
    });

    verify_parsing(R"""(
        root  ::= "a"{ 4}
    )""", {
        {"root", 0},
    }, {
        // root (index 0)
        {GreType::kChar, 'a'},
        {GreType::kChar, 'a'},
        {GreType::kChar, 'a'},
        {GreType::kChar, 'a'},
        {GreType::kEnd, 0},
    });

    verify_parsing(R"""(
        root  ::= "a"{2,4}
    )""", {
        {"root", 0},
        {"root_1", 1},
        {"root_2", 2},
    }, {
        // root (index 0)
        {GreType::kChar, 'a'},
        {GreType::kChar, 'a'},
        {GreType::kRuleRef, /* root_2 */ 2},
        {GreType::kEnd, 0},
        // root_1 (index 1)
        {GreType::kChar, 'a'},
        {GreType::kAlt, 0},
        {GreType::kEnd, 0},
        // root_2 (index 2)
        {GreType::kChar, 'a'},
        {GreType::kRuleRef, /* root_1 */ 1},
        {GreType::kAlt, 0},
        {GreType::kEnd, 0},
    });

    verify_parsing(R"""(
        root  ::= (expr "=" term "\n")+
        expr  ::= term ([-+*/] term)*
        term  ::= [0-9]+
    )""", {
        {"expr", 2},
        {"expr_5", 5},
        {"expr_6", 6},
        {"root", 0},
        {"root_1", 1},
        {"root_4", 4},
        {"term", 3},
        {"term_7", 7},
    }, {
        // root (index 0)
        {GreType::kRuleRef, /* root_1 */ 1},
        {GreType::kRuleRef, /* root_4 */ 4},
        {GreType::kEnd, 0},
        // root_1 (index 1)
        {GreType::kRuleRef, /* expr */ 2},
        {GreType::kChar, '='},
        {GreType::kRuleRef, /* term */ 3},
        {GreType::kChar, '\n'},
        {GreType::kEnd, 0},
        // expr (index 2)
        {GreType::kRuleRef, /* term */ 3},
        {GreType::kRuleRef, /* expr_6 */ 6},
        {GreType::kEnd, 0},
        // term (index 3)
        {GreType::kChar, '0'},
        {GreType::kCharRngUpper, '9'},
        {GreType::kRuleRef, /* term_7 */ 7},
        {GreType::kEnd, 0},
        // root_4 (index 4)
        {GreType::kRuleRef, /* root_1 */ 1},
        {GreType::kRuleRef, /* root_4 */ 4},
        {GreType::kAlt, 0},
        {GreType::kEnd, 0},
        // expr_5 (index 5)
        {GreType::kChar, '-'},
        {GreType::kCharAlt, '+'},
        {GreType::kCharAlt, '*'},
        {GreType::kCharAlt, '/'},
        {GreType::kRuleRef, /* term */ 3},
        {GreType::kEnd, 0},
        // expr_6 (index 6)
        {GreType::kRuleRef, /* expr_5 */ 5},
        {GreType::kRuleRef, /* expr_6 */ 6},
        {GreType::kAlt, 0},
        {GreType::kEnd, 0},
        // term_7 (index 7)
        {GreType::kChar, '0'},
        {GreType::kCharRngUpper, '9'},
        {GreType::kRuleRef, /* term_7 */ 7},
        {GreType::kAlt, 0},
        {GreType::kEnd, 0},
    });

    verify_parsing(R"""(
        root  ::= (expr "=" ws term "\n")+
        expr  ::= term ([-+*/] term)*
        term  ::= ident | num | "(" ws expr ")" ws
        ident ::= [a-z] [a-z0-9_]* ws
        num   ::= [0-9]+ ws
        ws    ::= [ \t\n]*
    )""", {
        {"expr", 2},
        {"expr_6", 6},
        {"expr_7", 7},
        {"ident", 8},
        {"ident_10", 10},
        {"num", 9},
        {"num_11", 11},
        {"root", 0},
        {"root_1", 1},
        {"root_5", 5},
        {"term", 4},
        {"ws", 3},
        {"ws_12", 12},
    }, {
        // root (index 0)
        {GreType::kRuleRef, /* root_1 */ 1},
        {GreType::kRuleRef, /* root_5 */ 5},
        {GreType::kEnd, 0},
        // root_1 (index 1)
        {GreType::kRuleRef, /* expr */ 2},
        {GreType::kChar, '='},
        {GreType::kRuleRef, /* ws */ 3},
        {GreType::kRuleRef, /* term */ 4},
        {GreType::kChar, '\n'},
        {GreType::kEnd, 0},
        // expr (index 2)
        {GreType::kRuleRef, /* term */ 4},
        {GreType::kRuleRef, /* expr_7 */ 7},
        {GreType::kEnd, 0},
        // ws (index 3)
        {GreType::kRuleRef, /* ws_12 */ 12},
        {GreType::kEnd, 0},
        // term (index 4)
        {GreType::kRuleRef, /* ident */ 8},
        {GreType::kAlt, 0},
        {GreType::kRuleRef, /* num */ 9},
        {GreType::kAlt, 0},
        {GreType::kChar, '('},
        {GreType::kRuleRef, /* ws */ 3},
        {GreType::kRuleRef, /* expr */ 2},
        {GreType::kChar, ')'},
        {GreType::kRuleRef, /* ws */ 3},
        {GreType::kEnd, 0},
        // root_5 (index 5)
        {GreType::kRuleRef, /* root_1 */ 1},
        {GreType::kRuleRef, /* root_5 */ 5},
        {GreType::kAlt, 0},
        {GreType::kEnd, 0},
        // expr_6 (index 6)
        {GreType::kChar, '-'},
        {GreType::kCharAlt, '+'},
        {GreType::kCharAlt, '*'},
        {GreType::kCharAlt, '/'},
        {GreType::kRuleRef, /* term */ 4},
        {GreType::kEnd, 0},
        // expr_7 (index 7)
        {GreType::kRuleRef, /* expr_6 */ 6},
        {GreType::kRuleRef, /* expr_7 */ 7},
        {GreType::kAlt, 0},
        {GreType::kEnd, 0},
        // ident (index 8)
        {GreType::kChar, 'a'},
        {GreType::kCharRngUpper, 'z'},
        {GreType::kRuleRef, /* ident_10 */ 10},
        {GreType::kRuleRef, /* ws */ 3},
        {GreType::kEnd, 0},
        // num (index 9)
        {GreType::kChar, '0'},
        {GreType::kCharRngUpper, '9'},
        {GreType::kRuleRef, /* num_11 */ 11},
        {GreType::kRuleRef, /* ws */ 3},
        {GreType::kEnd, 0},
        // ident_10 (index 10)
        {GreType::kChar, 'a'},
        {GreType::kCharRngUpper, 'z'},
        {GreType::kCharAlt, '0'},
        {GreType::kCharRngUpper, '9'},
        {GreType::kCharAlt, '_'},
        {GreType::kRuleRef, /* ident_10 */ 10},
        {GreType::kAlt, 0},
        {GreType::kEnd, 0},
        // num_11 (index 11)
        {GreType::kChar, '0'},
        {GreType::kCharRngUpper, '9'},
        {GreType::kRuleRef, /* num_11 */ 11},
        {GreType::kAlt, 0},
        {GreType::kEnd, 0},
        // ws_12 (index 12)
        {GreType::kChar, ' '},
        {GreType::kCharAlt, '\t'},
        {GreType::kCharAlt, '\n'},
        {GreType::kRuleRef, /* ws_12 */ 12},
        {GreType::kAlt, 0},
        {GreType::kEnd, 0},
    });

    // <[1000]> = "<think>"
    // <[1001]> = "</think>"
    verify_parsing(R"""(
        root  ::= <[1000]> !<[1001]> <[1001]>
    )""", {
        {"root", 0}
    }, {
        // root (index 0)
        {GreType::kToken, 1000},
        {GreType::kTokenNot, 1001},
        {GreType::kToken, 1001},
        {GreType::kEnd, 0},
    });

    verify_parsing(R"""(
        root  ::= <[1,5-9,12]> !<[11,20-29]>
    )""", {
        {"root", 0}
    }, {
        // root (index 0)
        {GreType::kToken, 1},
        {GreType::kTokenAlt, 5},
        {GreType::kTokenRngUpper, 9},
        {GreType::kTokenAlt, 12},
        {GreType::kTokenNot, 11},
        {GreType::kTokenAlt, 20},
        {GreType::kTokenRngUpper, 29},
        {GreType::kEnd, 0},
    });

    return 0;
}
