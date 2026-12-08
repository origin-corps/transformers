// test_attention_variants.cpp - regression tests for the E2-E5 attention
// variants (MultiQueryAttention, GroupedQueryAttention,
// SlidingWindowAttention, ALiBi) declared in quant/inference_opt.h.
//
// These classes were declaration-only ghosts (zero definitions, zero
// callers) until inference_attention.cpp landed real bodies - see
// DEFECTS.md section I-1. This file lives apart from
// test_inference_opt.cpp because inference_opt.h and
// speculative_decoder.h define two different quant::SpeculativeDecoder
// classes and cannot be included together.
#undef NDEBUG   // keep assert() live in Release
#include "quant/inference_opt.h"
#include "quant/qwen35_tokenizer.h"
#include "inference.h"

#include <cassert>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <cstdio>
#include <stdexcept>

static bool close_f(float a, float b) { return std::fabs(a - b) < 1e-5f; }

static void test_mqa_shared_kv_and_validation() {
    quant::MultiQueryAttention mqa(8, 2);  // head_dim 4, single KV head
    quant::Tensor Q(quant::Shape{3, 8}), K(quant::Shape{3, 4}), V(quant::Shape{3, 4});
    float* qd = Q.data<float>();
    float* kd = K.data<float>();
    float* vd = V.data<float>();
    for (int64_t s = 0; s < 3; ++s) {
        for (int64_t d = 0; d < 8; ++d) qd[s * 8 + d] = 0.1f * (float)(s + 1) + 0.01f * (float)(d % 4);
        for (int64_t d = 0; d < 4; ++d) {
            kd[s * 4 + d] = 0.05f * (float)(s - d);
            vd[s * 4 + d] = (float)(s * 10 + d);
        }
    }
    quant::Tensor out = mqa.forward(Q, K, V);
    assert(out.rank() == 2 && out.dim(0) == 3 && out.dim(1) == 8);
    const float* od = out.data<float>();
    for (int64_t i = 0; i < out.numel(); ++i) assert(std::isfinite(od[i]));
    // Both query heads saw identical Q rows and share the one KV head, so
    // their output slices must be identical.
    for (int64_t s = 0; s < 3; ++s)
        for (int64_t d = 0; d < 4; ++d)
            assert(close_f(od[s * 8 + d], od[s * 8 + 4 + d]));

    bool threw = false;
    try { quant::MultiQueryAttention bad(7, 2); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
}

static void test_gqa_expansion_and_validation() {
    quant::GroupedQueryAttention gqa(16, 4, 2);  // head_dim 4, 2 KV heads
    quant::Tensor Q(quant::Shape{2, 16}), K(quant::Shape{2, 8}), V(quant::Shape{2, 8});
    // Zero Q/K -> uniform attention over the 2 positions; V distinguishes
    // KV heads (dims 0..3 = head0, 4..7 = head1) and positions.
    std::memset(Q.data<float>(), 0, (size_t)Q.numel() * sizeof(float));
    std::memset(K.data<float>(), 0, (size_t)K.numel() * sizeof(float));
    float* vd = V.data<float>();
    for (int64_t s = 0; s < 2; ++s)
        for (int64_t d = 0; d < 8; ++d)
            vd[s * 8 + d] = (d < 4 ? 1.0f : 2.0f) + (float)s;
    quant::Tensor out = gqa.forward(Q, K, V);
    assert(out.rank() == 2 && out.dim(0) == 2 && out.dim(1) == 16);
    const float* od = out.data<float>();
    // Query heads 0,1 read KV head 0 (mean 1.5); heads 2,3 read KV head 1 (2.5).
    for (int64_t s = 0; s < 2; ++s) {
        for (int64_t d = 0; d < 8; ++d) assert(close_f(od[s * 16 + d], 1.5f));
        for (int64_t d = 8; d < 16; ++d) assert(close_f(od[s * 16 + d], 2.5f));
    }

    bool threw = false;
    try { quant::GroupedQueryAttention bad(16, 3, 2); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    threw = false;
    try { quant::GroupedQueryAttention bad(16, 4, 3); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
}

static void test_swa_window() {
    quant::SlidingWindowAttention swa(8, 2, 2);  // window 2, head_dim 4
    quant::Tensor Q(quant::Shape{4, 8}), K(quant::Shape{4, 8}), V(quant::Shape{4, 8});
    std::memset(Q.data<float>(), 0, (size_t)Q.numel() * sizeof(float));
    std::memset(K.data<float>(), 0, (size_t)K.numel() * sizeof(float));
    float* vd = V.data<float>();
    for (int64_t s = 0; s < 4; ++s)
        for (int64_t d = 0; d < 8; ++d) vd[s * 8 + d] = (float)s;
    quant::Tensor out = swa.forward(Q, K, V);
    const float* od = out.data<float>();
    const float expected[4] = {0.0f, 0.5f, 1.5f, 2.5f};
    for (int64_t s = 0; s < 4; ++s)
        for (int64_t d = 0; d < 8; ++d)
            assert(close_f(od[s * 8 + d], expected[s]));
}

static void test_alibi_bias_and_forward() {
    quant::ALiBi alibi(4);
    quant::Tensor bias = alibi.build_alibi_bias(3, 3);
    assert(bias.rank() == 3 && bias.dim(0) == 4 && bias.dim(1) == 3 && bias.dim(2) == 3);
    const float* bd = bias.data<float>();
    // Head 0 slope = 2^-2 = 0.25.
    assert(close_f(bd[((0 * 3) + 0) * 3 + 0], 0.0f));
    assert(close_f(bd[((0 * 3) + 2) * 3 + 0], -0.5f));
    assert(close_f(bd[((0 * 3) + 0) * 3 + 2], -0.5f));
    // Head 3 slope = 2^-8.
    assert(close_f(bd[((3 * 3) + 2) * 3 + 0], -2.0f * 0.00390625f));

    quant::ALiBi alibi3(3);  // non-power-of-2 heads: every slope distinct/nonzero
    quant::Tensor bias3 = alibi3.build_alibi_bias(1, 3);
    const float* b3 = bias3.data<float>();
    assert(close_f(b3[(2 * 1 + 0) * 3 + 0], -2.0f * 0.00390625f));
    assert(std::fabs(b3[(0 * 1 + 0) * 3 + 0]) > 0.1f);

    quant::Tensor Q(quant::Shape{2, 16}), K(quant::Shape{2, 16}), V(quant::Shape{2, 16});
    for (int64_t i = 0; i < Q.numel(); ++i) {
        Q.data<float>()[i] = 0.01f * (float)i;
        K.data<float>()[i] = 0.02f * (float)(i % 7);
        V.data<float>()[i] = 0.03f * (float)(i % 5);
    }
    quant::Tensor out = alibi.forward(Q, K, V);
    assert(out.rank() == 2 && out.dim(0) == 2 && out.dim(1) == 16);
    for (int64_t i = 0; i < out.numel(); ++i) assert(std::isfinite(out.data<float>()[i]));
}

static void test_mqa_cache_equivalence() {
    quant::MultiQueryAttention mqa(8, 2);
    auto causal = [](int64_t S) {
        quant::Tensor m(quant::Shape{S, S});
        float* md = m.data<float>();
        for (int64_t i = 0; i < S; ++i)
            for (int64_t j = 0; j < S; ++j)
                md[i * S + j] = (j <= i) ? 0.0f : -1.0e30f;
        return m;
    };
    auto fill = [](quant::Tensor& t, float base, float step) {
        float* d = t.data<float>();
        for (int64_t i = 0; i < t.numel(); ++i) d[i] = base + step * (float)(i % 9);
    };
    quant::Tensor Q1(quant::Shape{2, 8}), K1(quant::Shape{2, 4}), V1(quant::Shape{2, 4});
    quant::Tensor Q2(quant::Shape{1, 8}), K2(quant::Shape{1, 4}), V2(quant::Shape{1, 4});
    fill(Q1, 0.10f, 0.01f); fill(K1, 0.20f, -0.02f); fill(V1, 0.30f, 0.03f);
    fill(Q2, -0.15f, 0.02f); fill(K2, 0.05f, 0.04f); fill(V2, -0.10f, 0.05f);

    quant::KVCache cache;
    cache.init(1, 16, 1, 4);  // 1 layer, 1 KV head, head_dim 4
    quant::Tensor out1 = mqa.forward(Q1, K1, V1, causal(2), &cache, 0);
    quant::Tensor out2 = mqa.forward(Q2, K2, V2, quant::Tensor(), &cache, 0);

    quant::Tensor Q(quant::Shape{3, 8}), K(quant::Shape{3, 4}), V(quant::Shape{3, 4});
    std::memcpy(Q.data<float>(), Q1.data<float>(), (size_t)Q1.numel() * sizeof(float));
    std::memcpy(Q.data<float>() + Q1.numel(), Q2.data<float>(), (size_t)Q2.numel() * sizeof(float));
    std::memcpy(K.data<float>(), K1.data<float>(), (size_t)K1.numel() * sizeof(float));
    std::memcpy(K.data<float>() + K1.numel(), K2.data<float>(), (size_t)K2.numel() * sizeof(float));
    std::memcpy(V.data<float>(), V1.data<float>(), (size_t)V1.numel() * sizeof(float));
    std::memcpy(V.data<float>() + V1.numel(), V2.data<float>(), (size_t)V2.numel() * sizeof(float));
    quant::Tensor outF = mqa.forward(Q, K, V, causal(3));

    const float* o1 = out1.data<float>();
    const float* o2 = out2.data<float>();
    const float* of = outF.data<float>();
    for (int64_t i = 0; i < out1.numel(); ++i) assert(close_f(o1[i], of[i]));
    for (int64_t i = 0; i < out2.numel(); ++i) assert(close_f(o2[i], of[2 * 8 + i]));
}

// DEFECTS I-3: DynamicBatcher/EmbeddingEndpoint/Reranker must encode
// through a wired real tokenizer (byte ids only as documented fallback),
// and extract_hidden_state must size its KV cache by KV heads.
class FakeTokenizer final : public quant::Tokenizer {
public:
    std::vector<int> encode(const std::string& text) override {
        std::vector<int> ids;
        for (char c : text) ids.push_back(100 + (int)(unsigned char)c);
        return ids;
    }
    std::string decode(const std::vector<int>& ids) override {
        std::string out;
        for (int id : ids) out += (id >= 100 && id < 356) ? (char)(id - 100) : '?';
        return out;
    }
    int vocab_size() const override { return 1000; }
    int bos_id() const override { return 0; }
    int eos_id() const override { return 1; }
};

static void configure_small_gqa_model(quant::DenseModel& m) {
    // NOTE: DenseModel(cfg) builds layers from cfg in the ctor; mutating
    // m.config after default construction would NOT rebuild them.
    quant::TransformerConfig cfg;
    cfg.vocab_size = 1000;
    cfg.hidden_size = 32;
    cfg.num_layers = 1;
    cfg.num_heads = 4;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 8;
    cfg.ffn_hidden_size = 64;
    cfg.max_seq_len = 64;
    m = quant::DenseModel(cfg);
    m.init_weights();
}

static void test_embedding_tokenizer_wiring() {
    quant::DenseModel model;
    configure_small_gqa_model(model);
    FakeTokenizer fake;
    quant::EmbeddingEndpoint ep_tok(&model);
    ep_tok.set_tokenizer(&fake);
    quant::Tensor emb_tok = ep_tok.embed("ab");
    assert(emb_tok.numel() == 32);
    for (int64_t i = 0; i < emb_tok.numel(); ++i)
        assert(std::isfinite(emb_tok.data<float>()[i]));

    quant::EmbeddingEndpoint ep_byte(&model);
    quant::Tensor emb_byte = ep_byte.embed("ab");
    bool differs = false;
    for (int64_t i = 0; i < 32; ++i)
        if (!close_f(emb_tok.data<float>()[i], emb_byte.data<float>()[i])) differs = true;
    assert(differs);
}

static void test_dynamic_batcher_and_reranker_tokenizer() {
    quant::DenseModel model;
    configure_small_gqa_model(model);
    FakeTokenizer fake;

    quant::DynamicBatcher db(&model);
    db.set_tokenizer(&fake);
    auto results = db.batch_generate({"ab"}, 2);
    assert(results.size() == 1);
    assert(results[0].rfind("ab", 0) == 0);

    quant::Reranker rr(&model);
    rr.set_tokenizer(&fake);
    const float s = rr.score("ab", "cd");
    assert(std::isfinite(s));
}

// DEFECTS I-2: InferenceEngine::load resolves tokenizer.json (model dir)
// first, then the legacy <model>.vocab, and fails naming both when absent.
static void test_inference_engine_tokenizer_resolution() {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "quant_engine_tok_test";
    std::error_code ec;
    fs::remove_all(root, ec);

    quant::TransformerConfig cfg;
    cfg.vocab_size = 1000;
    cfg.hidden_size = 32;
    cfg.num_layers = 1;
    cfg.num_heads = 4;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 8;
    cfg.ffn_hidden_size = 64;
    cfg.max_seq_len = 64;
    quant::DenseModel model(cfg);
    model.init_weights();

    auto write_model = [&](const fs::path& dir) {
        fs::create_directories(dir, ec);
        const std::string path = (dir / "model.quant").string();
        model.save(path);
        return path;
    };

    // 1) tokenizer.json present -> loads via Qwen35Tokenizer path.
    {
        const fs::path dir = root / "json";
        const std::string path = write_model(dir);
        {
            std::ofstream f(dir / "tokenizer.json");
            f << "{\"added_tokens\":[{\"id\":0,\"content\":\"<unk>\",\"special\":true},"
                 "{\"id\":1,\"content\":\"<eos>\",\"special\":true}],"
                 "\"model\":{\"type\":\"BPE\",\"vocab\":{\"<unk>\":0,\"<eos>\":1,"
                 "\"a\":2,\"b\":3,\"ab\":4},\"merges\":[\"a b\"]}}";
        }
        quant::engine::InferenceEngine engine;
        quant::Status st = engine.load(path);
        if (!st) std::fprintf(stderr, "engine load (json) failed: %s\n", st.msg.c_str());
        assert(st);
    }

    // 2) No tokenizer.json, legacy <model>.vocab present -> BPETokenizer path.
    {
        const fs::path dir = root / "vocab";
        const std::string path = write_model(dir);
        quant::BPETokenizer tok;
        tok.train({"hello world", "hello quant world"}, 128);
        tok.save((dir / "model.vocab").string());
        quant::engine::InferenceEngine engine;
        quant::Status st = engine.load(path);
        assert(st);
    }

    // 3) Neither present -> fails, naming both candidate locations.
    {
        const fs::path dir = root / "bare";
        const std::string path = write_model(dir);
        quant::engine::InferenceEngine engine;
        quant::Status st = engine.load(path);
        assert(!st);
        assert(st.msg.find("tokenizer.json") != std::string::npos);
    }

    fs::remove_all(root, ec);
}

int main() {
    try {
        test_mqa_shared_kv_and_validation();
        test_gqa_expansion_and_validation();
        test_swa_window();
        test_alibi_bias_and_forward();
        test_mqa_cache_equivalence();
        test_embedding_tokenizer_wiring();
        test_dynamic_batcher_and_reranker_tokenizer();
        test_inference_engine_tokenizer_resolution();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 2;
    } catch (...) {
        std::fprintf(stderr, "EXCEPTION: unknown\n");
        return 3;
    }
    std::cout << "[attention variants] all checks passed" << std::endl;
    return 0;
}
