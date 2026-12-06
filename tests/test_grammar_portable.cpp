// test_grammar_portable.cpp - portable subset of the reference grammar
// tests, translated to this tree's GrammarDecoder API (C++20).
//
// The reference grammar-parser / grammar-integration tests exercise a full
// GBNF parser + stack machine (rule refs, char classes/ranges, repetition
// expansion, token constraints). This tree's GrammarDecoder is a
// filename-mode constraint decoder (json / regex / default) living in
// quant_inference_opt; it has no GBNF rule parser yet. The cases below
// cover exactly the behavior that exists in base:
//
// - json mode: at prefix state 0 only structural openers (token ids 0/1 in
//   this decoder's compressed vocab) plus JSON structural characters are
//   allowed, so constrain() picks the best allowed token, not the global
//   argmax when the argmax is disallowed;
// - json mode: structural characters stay allowed at later states;
// - regex/default modes: every token is allowed, constrain() = argmax;
// - constrain() always returns exactly one in-range token id.
//
// DISABLED-TRACKED (no silent drop): every GBNF parsing expectation from
// the reference parser test (repetition {m,n} expansion, char classes and
// ranges, alternation, token <[..]> constraints, parse-failure cases) and
// the grammar-integration cases (stack advance/accept over a vocab). Those
// need the L2 grammar engine; they stay listed here and in the L6 report.
#undef NDEBUG
#include "quant/inference_opt.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    bool success = true;
    const int vocab = 512;

    // json mode (filename contains "json"): token 7 ('x'-ish slot) is not
    // structural and not an opener, so it must be masked at state 0 even
    // though it has the highest logit. Token 0 (opener) wins among allowed.
    {
        quant::GrammarDecoder dec("grammar.json", vocab);
        std::vector<float> logits((size_t)vocab, -10.0f);
        logits[7] = 100.0f;  // disallowed at state 0
        logits[0] = 5.0f;    // allowed opener
        logits[1] = 1.0f;    // allowed opener
        const std::vector<int> out = dec.constrain(logits, {});
        if (out.size() != 1 || out[0] != 0) {
            std::fprintf(stderr, "json state0: expected token 0, got %d\n",
                         out.empty() ? -1 : out[0]);
            success = false;
        }
        // Later state (prefix size >= 1): this decoder allows every token
        // past state 0 (structural chars are re-allowed on top), so the
        // unconstrained argmax (token 7) wins.
        std::vector<float> logits2((size_t)vocab, -10.0f);
        logits2['{'] = 9.0f;
        logits2[7] = 100.0f;
        const std::vector<int> out2 = dec.constrain(logits2, {0});
        if (out2.size() != 1 || out2[0] != 7) {
            std::fprintf(stderr, "json later state: unexpected %d\n", out2.empty() ? -1 : out2[0]);
            success = false;
        }
    }

    // regex mode (filename contains "re"): everything allowed -> argmax.
    {
        quant::GrammarDecoder dec("pattern.regex", vocab);
        std::vector<float> logits((size_t)vocab, 0.0f);
        logits[42] = 3.0f;
        const std::vector<int> out = dec.constrain(logits, {1, 2, 3});
        if (out.size() != 1 || out[0] != 42) {
            std::fprintf(stderr, "regex mode: expected 42, got %d\n", out.empty() ? -1 : out[0]);
            success = false;
        }
    }

    // default mode (unrelated filename): everything allowed -> argmax.
    {
        quant::GrammarDecoder dec("plain.txt", vocab);
        std::vector<float> logits((size_t)vocab, 0.0f);
        logits[9] = 2.0f;
        const std::vector<int> out = dec.constrain(logits, {});
        if (out.size() != 1 || out[0] != 9) {
            std::fprintf(stderr, "default mode: expected 9, got %d\n", out.empty() ? -1 : out[0]);
            success = false;
        }
    }

    std::printf("test_grammar_portable: %s\n", success ? "OK" : "FAILED");
    assert(success);
    return success ? 0 : 1;
}
