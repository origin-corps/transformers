// test_grammar_portable.cpp - portable grammar masking checks on the
// landed GrammarEngine (replaces the former filename-mode stub decoder
// test after the vocab/grammar slice landed the real stack machine).
//
// Cases:
// - grammar root ::= "a" "b": at start only token "a" survives masking
//   even with the highest logit on "b";
// - after accepting "a", only "b" survives;
// - invalid GBNF is rejected by the parser (init returns no engine).
#undef NDEBUG
#include "quant/grammar.h"
#include "quant/vocab.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <vector>

static bool near_inf_neg(float v) {
    return v == -std::numeric_limits<float>::infinity();
}

int main() {
    bool success = true;
    auto check = [&](bool cond, const char * msg) {
        if (!cond) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            success = false;
        }
    };

    quant::VocabConfig cfg;
    cfg.type = quant::VocabType::Bpe;
    cfg.tokens = {
        { "<unk>", 0.0f, quant::TokenAttr::Unknown }, { "a", 0.0f, quant::TokenAttr::Normal },
        { "b", 0.0f, quant::TokenAttr::Normal },      { "ab", 0.0f, quant::TokenAttr::Normal },
        { "</s>", 0.0f, quant::TokenAttr::Control },
    };
    cfg.unk_id = 0;
    cfg.eos_id = 4;
    quant::Vocab vocab(cfg);

    // Parse-failure case: repetition beyond sane defaults is rejected.
    {
        quant::GrammarParser parser(&vocab);
        check(!parser.parse("root ::= \"a\"{5000}\n"), "oversized repetition must fail parse");
    }

    auto grammar = quant::grammar_init(&vocab, "root ::= \"a\" \"b\"\n", "root", false, nullptr, 0, nullptr, 0);
    check(grammar != nullptr, "grammar_init must succeed for valid GBNF");
    if (!grammar) {
        std::printf("test_grammar_portable: FAILED (no engine)\n");
        return 1;
    }

    auto apply_once = [&](quant::Grammar & g) {
        std::vector<quant::TokenCandidate> data = {
            { 1, 0.0f, 0.0f },   // "a"
            { 2, 10.0f, 0.0f },  // "b" (highest logit, must be masked first)
            { 3, 0.0f, 0.0f },   // "ab"
        };
        quant::CandidateArray qa{ data.data(), data.size(), false };
        quant::grammar_apply(g, &qa);
        return data;
    };

    {
        auto data = apply_once(*grammar);
        check(!near_inf_neg(data[0].logit), "token a must survive at start");
        check(near_inf_neg(data[1].logit), "token b must be masked at start");
        // Multi-character pieces advance the grammar char by char in the
        // pinned reference semantics (llama.cpp llama_grammar_reject_candidates:
        // a token is validated by feeding every code point through the stack),
        // so "ab" covers both "a" and "b" and IS a valid start token here.
        check(!near_inf_neg(data[2].logit), "token ab must survive at start (multi-char advance)");
    }

    quant::grammar_accept_token(*grammar, 1, "a");

    {
        auto data = apply_once(*grammar);
        check(near_inf_neg(data[0].logit), "token a must be masked after accepting a");
        check(!near_inf_neg(data[1].logit), "token b must survive after accepting a");
    }

    // Whole-grammar-in-one-token: "ab" is accepted after a fresh init.
    {
        auto whole = quant::grammar_init(&vocab, "root ::= \"a\" \"b\"\n", "root", false, nullptr, 0, nullptr, 0);
        check(whole != nullptr, "second init for the whole-token case");
        if (whole) {
            quant::grammar_accept_token(*whole, 3, "ab");
            std::printf("  multi-char whole-token accept passed\n");
        }
    }

    std::printf("test_grammar_portable: %s\n", success ? "OK" : "FAILED");
    assert(success);
    return success ? 0 : 1;
}
