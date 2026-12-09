#undef NDEBUG   // Release defines NDEBUG (/O2 /Ob2 /DNDEBUG), which compiles every
                // assert() below out of the binary. Tests that rely on assert()
                // were passing vacuously; this keeps them live in Release too.
#include "quant/sampler.h"
#include "quant/generator.h"
#include "quant/model.h"
#include "quant/qwen35_tokenizer.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <cassert>
#include <cmath>
#include <vector>

void test_greedy() {
    quant::Sampler s(42);
    float logits[4] = {0.1f, 2.5f, 1.0f, -0.5f};
    assert(s.greedy(logits, 4) == 1);
    float peaked[4] = {-1.0f, -2.0f, 5.0f, 0.0f};
    assert(s.greedy(peaked, 4) == 2);
}

void test_temperature() {
    quant::Sampler s(42);
    float logits[3] = {1.0f, 2.0f, 4.0f};
    s.apply_temperature(logits, 3, 2.0f);
    assert(std::abs(logits[0] - 0.5f) < 1e-6f);
    assert(std::abs(logits[1] - 1.0f) < 1e-6f);
    assert(std::abs(logits[2] - 2.0f) < 1e-6f);
    // Near-zero temp must clamp, not crash or produce non-finite.
    float tiny[2] = {1.0f, -1.0f};
    s.apply_temperature(tiny, 2, 0.0f);
    assert(std::isfinite(tiny[0]));
    assert(std::isfinite(tiny[1]));
}

void test_repetition_penalty() {
    quant::Sampler s(42);
    // penalty <= 1 is a no-op.
    float logits[3] = {1.0f, -2.0f, 0.5f};
    s.apply_repetition_penalty(logits, 3, {0, 1}, 1.0f);
    assert(std::abs(logits[0] - 1.0f) < 1e-6f);
    assert(std::abs(logits[1] + 2.0f) < 1e-6f);
    // Positive logit is divided, negative logit is multiplied.
    float pen[3] = {2.0f, -2.0f, 1.0f};
    s.apply_repetition_penalty(pen, 3, {0, 1}, 2.0f);
    assert(std::abs(pen[0] - 1.0f) < 1e-6f);
    assert(std::abs(pen[1] + 4.0f) < 1e-6f);
    assert(std::abs(pen[2] - 1.0f) < 1e-6f);
    // Out-of-range prev tokens are ignored.
    float oor[2] = {0.5f, 0.5f};
    s.apply_repetition_penalty(oor, 2, {-1, 99}, 2.0f);
    assert(std::abs(oor[0] - 0.5f) < 1e-6f);
    assert(std::abs(oor[1] - 0.5f) < 1e-6f);
}

void test_top_k_basic() {
    quant::Sampler s(42);
    float logits[4] = {0.1f, 2.5f, 1.0f, -0.5f};
    // k=1 always returns the argmax.
    for (int i = 0; i < 5; i++) {
        assert(s.sample_top_k(logits, 4, 1, 1.0f) == 1);
    }
    // Near-zero temp falls back to greedy.
    assert(s.sample_top_k(logits, 4, 2, 0.0f) == 1);
    // k=2 over a peaked distribution only returns the top-2 ids.
    float peaked[8] = {5.0f, 4.0f, 3.0f, 2.0f, 1.0f, 0.0f, -1.0f, -2.0f};
    for (int i = 0; i < 20; i++) {
        int id = s.sample_top_k(peaked, 8, 2, 1.0f);
        assert(id == 0 || id == 1);
    }
}

void test_top_p_basic() {
    quant::Sampler s(42);
    float logits[4] = {0.1f, 2.5f, 1.0f, -0.5f};
    // Near-zero temp falls back to greedy.
    assert(s.sample_top_p(logits, 4, 0.9f, 0.0f) == 1);
    // Sharply peaked distribution with small p collapses to the argmax.
    float peaked[4] = {10.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < 5; i++) {
        assert(s.sample_top_p(peaked, 4, 0.5f, 1.0f) == 0);
    }
    // General case stays in range.
    for (int i = 0; i < 20; i++) {
        int id = s.sample_top_p(logits, 4, 0.9f, 1.0f);
        assert(id >= 0 && id < 4);
    }
}

void test_sample_dispatch() {
    quant::Sampler s(42);
    float logits[4] = {0.1f, 2.5f, 1.0f, -0.5f};
    // top_p < 1 takes the top-p path; top_p == 1 takes the top-k path.
    quant::SamplerConfig cfg_p;
    cfg_p.temperature = 1.0f;
    cfg_p.top_k = 2;
    cfg_p.top_p = 0.9f;
    for (int i = 0; i < 10; i++) {
        int id = s.sample(logits, 4, cfg_p, {});
        assert(id >= 0 && id < 4);
    }
    quant::SamplerConfig cfg_k;
    cfg_k.temperature = 1.0f;
    cfg_k.top_k = 1;
    cfg_k.top_p = 1.0f;
    for (int i = 0; i < 5; i++) {
        assert(s.sample(logits, 4, cfg_k, {}) == 1);
    }
    // Repetition penalty path stays in range.
    quant::SamplerConfig cfg_r;
    cfg_r.temperature = 1.0f;
    cfg_r.top_k = 4;
    cfg_r.top_p = 1.0f;
    cfg_r.repetition_penalty = 1.5f;
    for (int i = 0; i < 10; i++) {
        int id = s.sample(logits, 4, cfg_r, {1});
        assert(id >= 0 && id < 4);
    }
}

// Native-.quant CLI path on a tiny model: tokenizer.json with NO BPE
// merges must load (per-byte fallback ids), and generation must stop
// cleanly at max_seq_len instead of throwing past the KV cache.
void test_generator_context_bound() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "quant_first_ctx_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    {
        std::ofstream f(dir / "tokenizer.json");
        f << "{\"added_tokens\":[{\"id\":0,\"content\":\"<unk>\",\"special\":true}],"
             "\"model\":{\"vocab\":{\"<unk>\":0,\"b\":1,\"c\":2,\"a\":3,\"d\":4,"
             "\"e\":5,\"f\":6,\"g\":7,\"h\":8,\"i\":9,\"j\":10,\"aa\":11},"
             "\"merges\":[]}}";
        assert(f.good());
    }
    quant::Qwen35Tokenizer tok;
    assert(tok.load_from_dir(dir.string()));
    assert(tok.vocab_size() == 12);
    // No merges: each byte char maps through byte_chars_ ('a' -> id 3).
    assert((tok.encode("aa") == std::vector<int>{3, 3}));

    quant::TransformerConfig cfg;
    cfg.vocab_size = 12;
    cfg.hidden_size = 8;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 1;
    cfg.head_dim = 4;
    cfg.ffn_hidden_size = 16;
    cfg.max_seq_len = 16;
    quant::DenseModel model(cfg);
    model.init_weights(42);

    quant::Generator gen(&model, &tok);
    quant::SamplerConfig scfg;
    scfg.temperature = 0.0f; // greedy: deterministic
    scfg.top_p = 0.9f;
    scfg.top_k = 40;
    scfg.max_tokens = 512;
    scfg.reasoning_budget = quant::ReasoningBudget::Max;
    scfg.reasoning_max_tokens = 512;

    // Requested 512 >> remaining context (16 - 2 + 1 = 15 generated):
    // must return cleanly, capped, flagged truncated.
    auto res = gen.generate_full("aa", scfg);
    assert(!res.token_ids.empty());
    assert((int64_t)res.token_ids.size() <= cfg.max_seq_len + 1);
    assert(res.truncated);
    for (int id : res.token_ids) assert(id >= 0 && id < 12);

    // Deterministic: greedy temp=0 repeats the same output.
    auto res2 = gen.generate_full("aa", scfg);
    // NOTE: Generator KV cache is reused across calls (init() resets it
    // per generate_tokens), so the second run starts clean.
    assert(res2.token_ids == res.token_ids);
    assert(res2.text == res.text);

    // Prompt alone longer than the context: clean empty, no throw.
    auto res3 = gen.generate_full("aaaaaaaaaaaaaaaaaaaaaaaa", scfg);
    assert(res3.token_ids.empty());

    fs::remove_all(dir, ec);
}

int main() {
    std::cout << "[Test] Running Sampler test..." << std::endl;
    test_greedy();
    test_temperature();
    test_repetition_penalty();
    test_top_k_basic();
    test_top_p_basic();
    test_sample_dispatch();
    test_generator_context_bound();
    std::cout << "Sampler test passed!" << std::endl;
    return 0;
}
