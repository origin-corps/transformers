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

// save_quantized round-trip at a codebook format (the format the
// `--bpw` native convert path selects): Q_4 file loads through the
// native DenseModel::load and forwards finite logits.
void test_save_quantized_roundtrip() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "quant_first_bpw_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    quant::TransformerConfig cfg;
    cfg.vocab_size = 12;
    cfg.hidden_size = 8;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 1;
    cfg.head_dim = 4;
    cfg.ffn_hidden_size = 16;
    cfg.max_seq_len = 64;
    quant::DenseModel model(cfg);
    model.init_weights(42);
    const std::string q4_path = (dir / "tiny_q4.quant").string();
    const std::string f32_path = (dir / "tiny_f32.quant").string();
    model.save_quantized(q4_path, quant::Format::Q_4);
    model.save(f32_path);
    const auto q4_size = fs::file_size(q4_path, ec);
    const auto f32_size = fs::file_size(f32_path, ec);
    assert(!ec && q4_size > 0 && q4_size < f32_size);
    quant::DenseModel loaded;
    loaded.load(q4_path);
    assert(loaded.config.vocab_size == 12);
    quant::Tensor ids(quant::Shape{1, 2}, quant::DType::F32);
    ids.data<float>()[0] = 3.0f;
    ids.data<float>()[1] = 4.0f;
    quant::Tensor pos(quant::Shape{1, 2}, quant::DType::F32);
    pos.data<float>()[0] = 0.0f;
    pos.data<float>()[1] = 1.0f;
    quant::Tensor logits = loaded.forward(ids, pos, nullptr);
    assert(logits.shape() == quant::Shape({1, 2, 12}));
    for (int64_t i = 0; i < logits.numel(); ++i) assert(std::isfinite(logits.data<float>()[i]));
    fs::remove_all(dir, ec);
}

// Per-tensor BPW policy (save_quantized_bpw): at target 3.0 the
// embedding/lm_head tier up to Q_4, matrices take Q_2, norms/biases
// stay Q_32; formats are asserted from the written file. Below the
// Q_2 floor the writer throws by name.
void test_save_quantized_bpw() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "quant_first_bpw_policy_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    quant::TransformerConfig cfg;
    cfg.vocab_size = 12;
    cfg.hidden_size = 8;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 1;
    cfg.head_dim = 4;
    cfg.ffn_hidden_size = 16;
    cfg.max_seq_len = 64;
    quant::DenseModel model(cfg);
    model.init_weights(42);
    const std::string path = (dir / "tiny_bpw3.quant").string();
    const float achieved = model.save_quantized_bpw(path, 3.0f);
    assert(achieved > 0.0f);
    quant::QuantReader reader(path);
    assert(reader.valid());
    auto only_fmt = [&](const char* name) {
        auto fmts = reader.tensor_formats(name);
        assert(!fmts.empty());
        for (auto f : fmts) assert(f == fmts[0]);
        return fmts[0];
    };
    assert(only_fmt("tok_embeddings.weight") == quant::Format::Q_4);
    assert(only_fmt("lm_head.weight") == quant::Format::Q_4);
    assert(only_fmt("layers.0.attention.q_proj.weight") == quant::Format::Q_2);
    assert(only_fmt("layers.0.ffn.gate_proj.weight") == quant::Format::Q_2);
    assert(only_fmt("layers.0.attention_norm.weight") == quant::Format::Q_32);
    assert(only_fmt("norm.weight") == quant::Format::Q_32);
    // Round-trip loads and forwards finite.
    quant::DenseModel loaded;
    loaded.load(path);
    quant::Tensor ids(quant::Shape{1, 2}, quant::DType::F32);
    ids.data<float>()[0] = 3.0f;
    ids.data<float>()[1] = 4.0f;
    quant::Tensor pos(quant::Shape{1, 2}, quant::DType::F32);
    pos.data<float>()[0] = 0.0f;
    pos.data<float>()[1] = 1.0f;
    quant::Tensor logits = loaded.forward(ids, pos, nullptr);
    assert(logits.shape() == quant::Shape({1, 2, 12}));
    for (int64_t i = 0; i < logits.numel(); ++i) assert(std::isfinite(logits.data<float>()[i]));
    // Below the native floor: loud invalid_argument naming the writer.
    bool threw = false;
    try {
        (void)model.save_quantized_bpw((dir / "too_low.quant").string(), 1.5f);
    } catch (const std::invalid_argument& e) {
        threw = std::string(e.what()).find("save_quantized_bpw") != std::string::npos;
    }
    assert(threw);
    fs::remove_all(dir, ec);
}

// Error paths behind the CLI proofs (library level; CLI exit codes are
// proven by the executed transcripts): missing tokenizer file fails
// cleanly, truncated/bad-magic `.quant` throws by name, GGUF paths are
// refused by DenseModel::load, and temp>0 generation replays exactly
// across fresh Generator instances under the same QUANT_SEED.
void test_quant_error_paths() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "quant_first_err_test";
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
    quant::TransformerConfig cfg;
    cfg.vocab_size = 12;
    cfg.hidden_size = 8;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.num_kv_heads = 1;
    cfg.head_dim = 4;
    cfg.ffn_hidden_size = 16;
    cfg.max_seq_len = 64;
    quant::DenseModel model(cfg);
    model.init_weights(42);
    const std::string good = (dir / "tiny.quant").string();
    model.save(good);

    auto load_throws = [&](const std::string& path) {
        std::string msg;
        try {
            quant::DenseModel m;
            m.load(path);
        } catch (const std::exception& e) {
            msg = e.what();
        }
        return msg;
    };
    // Round-trip first: the unmodified file loads.
    {
        quant::DenseModel m;
        m.load(good);
        assert(m.config.vocab_size == 12);
    }
    // Truncated (60%): loud throw naming the file, never silent garbage.
    {
        std::ifstream in(good, std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        assert(bytes.size() > 100);
        const std::string trunc = (dir / "trunc.quant").string();
        std::ofstream out(trunc, std::ios::binary);
        out.write(bytes.data(), (std::streamsize)(bytes.size() * 3 / 5));
        out.close();
        const std::string msg = load_throws(trunc);
        assert(!msg.empty());
        assert(msg.find("trunc.quant") != std::string::npos);
        assert(msg.find("corrupt") != std::string::npos || msg.find("incomplete") != std::string::npos);
    }
    // Bad magic: same loud refusal.
    {
        std::ifstream in(good, std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        bytes[0] = 'X';
        const std::string bad = (dir / "badmagic.quant").string();
        std::ofstream out(bad, std::ios::binary);
        out.write(bytes.data(), (std::streamsize)bytes.size());
        out.close();
        const std::string msg = load_throws(bad);
        assert(!msg.empty());
        assert(msg.find("badmagic.quant") != std::string::npos);
    }
    // GGUF path: DenseModel refuses by extension (CLI refuses earlier
    // by magic; library contract is the same native-only rule).
    {
        const std::string gg = (dir / "tiny.gguf").string();
        std::ofstream out(gg, std::ios::binary);
        out << "GGUF-not-a-quant";
        out.close();
        const std::string msg = load_throws(gg);
        assert(msg.find(".quant files only") != std::string::npos);
    }
    // Missing sibling tokenizer.json: load_from_dir fails cleanly.
    {
        const fs::path bare = dir / "bare";
        fs::create_directories(bare, ec);
        quant::Qwen35Tokenizer tok;
        assert(!tok.load_from_dir(bare.string()));
    }
    // temp>0 seeded determinism across fresh Generators (processes in
    // the CLI proof; instances here): same QUANT_SEED, same output.
    {
        quant::Qwen35Tokenizer tok;
        assert(tok.load_from_dir(dir.string()));
        quant::SamplerConfig scfg;
        scfg.temperature = 0.7f;
        scfg.top_p = 0.9f;
        scfg.top_k = 40;
        scfg.max_tokens = 32;
        scfg.reasoning_budget = quant::ReasoningBudget::Max;
        scfg.reasoning_max_tokens = 32;
        const char* prev = std::getenv("QUANT_SEED");
        const std::string prev_s = prev ? prev : "";
#ifdef _WIN32
        _putenv_s("QUANT_SEED", "42");
#else
        setenv("QUANT_SEED", "42", 1);
#endif
        quant::Generator g1(&model, &tok);
        auto r1 = g1.generate_full("aa", scfg);
        quant::Generator g2(&model, &tok);
        auto r2 = g2.generate_full("aa", scfg);
#ifdef _WIN32
        _putenv_s("QUANT_SEED", prev_s.c_str());
#else
        setenv("QUANT_SEED", prev_s.c_str(), 1);
#endif
        assert(r1.token_ids == r2.token_ids);
        assert(r1.text == r2.text);
        assert(r1.token_ids.size() > 2);
    }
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
    test_save_quantized_roundtrip();
    test_save_quantized_bpw();
    test_quant_error_paths();
    std::cout << "Sampler test passed!" << std::endl;
    return 0;
}
