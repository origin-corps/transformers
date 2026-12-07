// SPDX-License-Identifier: Apache-2.0
// Fusion change notice: new Fusion-authored test for the GAP-L4-TEXT-01
// text glue (src/fusion_mtmd/fusion_mtmd_text_glue.cpp).
//
// Builds a synthetic tiny text GGUF in-test (qwen3 arch, 1 layer, F32
// payloads written by a hand-rolled v3 writer below), then proves through
// the public fusion_mtmd_text_* contract:
//   load (file + init_from_user) -> vocab queries -> tokenize (incl. the
//   buffer-sizing protocol) -> token_to_piece protocol -> process token and
//   embedding batches -> finite logits/embeddings, bitwise determinism,
//   incremental-decode == batched-decode (replay path), perturbation
//   propagation (output weight x2 => logits x2; changed input row moves
//   logits), sequence memory + state round-trip, and clean-failure edges.
// Never constructs a grammar sampler; no grammar tests involved.
#include "quant/fusion_mtmd_text.h"

#include "quant_gguf.h"
#include "quant_tensor.h"
#include "quant_tensor_backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

static int failures = 0;
static int checks = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        ++checks;                                                       \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                 \
        }                                                               \
    } while (0)

namespace {

// ---- tiny GGUF v3 writer (wire format; tensor-core reader consumes it) ----
void put_u32(std::vector<uint8_t> & out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back((uint8_t) ((v >> (8 * i)) & 0xff));
}
void put_u64(std::vector<uint8_t> & out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back((uint8_t) ((v >> (8 * i)) & 0xff));
}
void put_i32(std::vector<uint8_t> & out, int32_t v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    put_u32(out, u);
}
void put_f32(std::vector<uint8_t> & out, float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    put_u32(out, u);
}
void put_str(std::vector<uint8_t> & out, const std::string & s) {
    put_u64(out, s.size());
    out.insert(out.end(), s.begin(), s.end());
}
void put_bool(std::vector<uint8_t> & out, bool v) { out.push_back(v ? 1 : 0); }

enum : uint32_t { WT_U32 = 4, WT_I32 = 5, WT_F32 = 6, WT_BOOL = 7, WT_STR = 8, WT_ARR = 9 };

void kv_u32(std::vector<uint8_t> & out, const std::string & k, uint32_t v) {
    put_str(out, k); put_u32(out, WT_U32); put_u32(out, v);
}
void kv_i32(std::vector<uint8_t> & out, const std::string & k, int32_t v) {
    put_str(out, k); put_u32(out, WT_I32); put_i32(out, v);
}
void kv_f32(std::vector<uint8_t> & out, const std::string & k, float v) {
    put_str(out, k); put_u32(out, WT_F32); put_f32(out, v);
}
void kv_bool(std::vector<uint8_t> & out, const std::string & k, bool v) {
    put_str(out, k); put_u32(out, WT_BOOL); put_bool(out, v);
}
void kv_str(std::vector<uint8_t> & out, const std::string & k, const std::string & v) {
    put_str(out, k); put_u32(out, WT_STR); put_str(out, v);
}
void kv_str_arr(std::vector<uint8_t> & out, const std::string & k, const std::vector<std::string> & v) {
    put_str(out, k); put_u32(out, WT_ARR); put_u32(out, WT_STR); put_u64(out, v.size());
    for (const auto & s : v) put_str(out, s);
}
void kv_f32_arr(std::vector<uint8_t> & out, const std::string & k, const std::vector<float> & v) {
    put_str(out, k); put_u32(out, WT_ARR); put_u32(out, WT_F32); put_u64(out, v.size());
    for (float f : v) put_f32(out, f);
}
void kv_i32_arr(std::vector<uint8_t> & out, const std::string & k, const std::vector<int32_t> & v) {
    put_str(out, k); put_u32(out, WT_ARR); put_u32(out, WT_I32); put_u64(out, v.size());
    for (int32_t f : v) put_i32(out, f);
}

struct XorShift {
    uint64_t s;
    float next(float scale) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        const double u = (double) (s % 2000001ull) / 1000000.0 - 1.0;
        return (float) (u * scale);
    }
};

struct TinySpec {
    static constexpr int64_t n_embd = 16;
    static constexpr int64_t n_head = 4;
    static constexpr int64_t n_head_kv = 2;
    static constexpr int64_t head_dim = 4;
    static constexpr int64_t n_ff = 32;
    // 8 named tokens + 256 byte-fallback tokens (SPM re-segmentation needs
    // byte tokens to encode characters that have no whole-piece token).
    static constexpr int64_t n_vocab = 264;
};

struct TinyFile {
    std::vector<uint8_t> bytes;
    std::map<std::string, std::vector<float>> tensors; // by wire name
};

TinyFile build_tiny_gguf(bool x2_output) {
    TinyFile tf;
    const int64_t E = TinySpec::n_embd, V = TinySpec::n_vocab, FF = TinySpec::n_ff;
    const int64_t HD = TinySpec::head_dim, NH = TinySpec::n_head, NHKV = TinySpec::n_head_kv;
    const int64_t GQA = HD * NHKV;
    auto fill = [&](const std::string & name, int64_t n, float scale, float base, uint64_t seed) -> std::vector<float> & {
        XorShift rng{seed};
        auto & v = tf.tensors[name];
        v.resize((size_t) n);
        for (int64_t i = 0; i < n; ++i) v[(size_t) i] = base + rng.next(scale);
        return v;
    };
    fill("token_embd.weight", E * V, 0.10f, 0.0f, 0x1111);
    fill("output_norm.weight", E, 0.01f, 1.0f, 0x2222);
    auto & out_w = fill("output.weight", E * V, 0.10f, 0.0f, 0x3333);
    if (x2_output) {
        for (float & f : out_w) f *= 2.0f;
    }
    const std::string p = "blk.0.";
    fill(p + "attn_norm.weight", E, 0.01f, 1.0f, 0x4444);
    fill(p + "attn_q.weight", E * HD * NH, 0.05f, 0.0f, 0x5555);
    fill(p + "attn_k.weight", E * GQA, 0.05f, 0.0f, 0x6666);
    fill(p + "attn_v.weight", E * GQA, 0.05f, 0.0f, 0x7777);
    fill(p + "attn_output.weight", HD * NH * E, 0.05f, 0.0f, 0x8888);
    fill(p + "attn_k_norm.weight", HD, 0.01f, 1.0f, 0x9999);
    fill(p + "attn_q_norm.weight", HD, 0.01f, 1.0f, 0xaaaa);
    fill(p + "ffn_norm.weight", E, 0.01f, 1.0f, 0xbbbb);
    fill(p + "ffn_gate.weight", E * FF, 0.05f, 0.0f, 0xcccc);
    fill(p + "ffn_down.weight", FF * E, 0.05f, 0.0f, 0xdddd);
    fill(p + "ffn_up.weight", E * FF, 0.05f, 0.0f, 0xeeee);

    // Dims per tensor in GGUF wire order (ne[0] first, as the tensor-core
    // reader exposes them; this is the real publisher layout).
    std::vector<std::pair<std::string, std::vector<int64_t>>> tensors;
    tensors.push_back({"token_embd.weight", {E, V}});
    tensors.push_back({"output_norm.weight", {E}});
    tensors.push_back({"output.weight", {E, V}});
    tensors.push_back({p + "attn_norm.weight", {E}});
    tensors.push_back({p + "attn_q.weight", {E, HD * NH}});
    tensors.push_back({p + "attn_k.weight", {E, GQA}});
    tensors.push_back({p + "attn_v.weight", {E, GQA}});
    tensors.push_back({p + "attn_output.weight", {HD * NH, E}});
    tensors.push_back({p + "attn_k_norm.weight", {HD}});
    tensors.push_back({p + "attn_q_norm.weight", {HD}});
    tensors.push_back({p + "ffn_norm.weight", {E}});
    tensors.push_back({p + "ffn_gate.weight", {E, FF}});
    tensors.push_back({p + "ffn_down.weight", {FF, E}});
    tensors.push_back({p + "ffn_up.weight", {E, FF}});

    std::vector<uint8_t> & out = tf.bytes;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    put_u32(out, 3);
    put_u64(out, tensors.size());

    std::vector<uint8_t> kv;
    kv_u32(kv, "qwen3.context_length", 128);
    kv_u32(kv, "qwen3.embedding_length", (uint32_t) E);
    kv_u32(kv, "qwen3.block_count", 1);
    kv_u32(kv, "qwen3.feed_forward_length", (uint32_t) FF);
    kv_u32(kv, "qwen3.attention.head_count", (uint32_t) NH);
    kv_u32(kv, "qwen3.attention.head_count_kv", (uint32_t) NHKV);
    kv_u32(kv, "qwen3.attention.key_length", (uint32_t) HD);
    kv_u32(kv, "qwen3.attention.value_length", (uint32_t) HD);
    kv_u32(kv, "qwen3.rope.dimension_count", (uint32_t) HD);
    kv_f32(kv, "qwen3.rope.freq_base", 10000.0f);
    kv_f32(kv, "qwen3.attention.layer_norm_rms_epsilon", 1e-5f);
    kv_u32(kv, "qwen3.vocab_size", (uint32_t) V);
    kv_str(kv, "general.architecture", "qwen3");
    kv_str(kv, "tokenizer.ggml.model", "llama"); // SPM session selector (wire value)
    const std::string sp = "\xE2\x96\x81"; // metaspace marker used by SPM pieces
    std::vector<std::string> tok_texts = {"<unk>", "<s>", "</s>", sp + "hello", sp + "world",
                                          "hello", "!", sp + "foo"};
    std::vector<float> tok_scores = {0.0f, -1.0f, -1.0f, -2.0f, -2.1f, -3.0f, -3.0f, -2.5f};
    std::vector<int32_t> tok_types = {1, 4, 4, 3, 3, 3, 3, 3};
    {
        const char * hex = "0123456789ABCDEF";
        for (int b = 0; b < 256; ++b) {
            std::string t = "<0x";
            t += hex[(b >> 4) & 0xf];
            t += hex[b & 0xf];
            t += ">";
            tok_texts.push_back(t);
            tok_scores.push_back(-20.0f);
            tok_types.push_back(6); // byte
        }
    }
    kv_str_arr(kv, "tokenizer.ggml.tokens", tok_texts);
    kv_f32_arr(kv, "tokenizer.ggml.scores", tok_scores);
    kv_i32_arr(kv, "tokenizer.ggml.token_type", tok_types);
    kv_i32(kv, "tokenizer.ggml.bos_token_id", 1);
    kv_i32(kv, "tokenizer.ggml.eos_token_id", 2);
    kv_i32(kv, "tokenizer.ggml.unknown_token_id", 0);
    kv_bool(kv, "tokenizer.ggml.add_bos_token", true);
    kv_bool(kv, "tokenizer.ggml.add_eos_token", false);
    kv_bool(kv, "tokenizer.ggml.add_space_prefix", true);
    const uint64_t n_kv = 23; // entries written above (12 arch + 11 tokenizer/general)
    put_u64(out, n_kv);
    out.insert(out.end(), kv.begin(), kv.end());

    // Tensor offsets must be 32-byte aligned (the reader enforces it).
    auto align32 = [](uint64_t v) { return (v + 31) / 32 * 32; };
    std::vector<uint64_t> offsets;
    uint64_t offset = 0;
    for (const auto & [name, dims] : tensors) {
        (void) name;
        offset = align32(offset);
        offsets.push_back(offset);
        int64_t elems = 1;
        for (int64_t d : dims) elems *= d;
        offset += (uint64_t) elems * 4;
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto & [name, dims] = tensors[i];
        put_str(out, name);
        int nd = (int) dims.size();
        put_u32(out, (uint32_t) nd);
        for (int d = 0; d < nd; ++d) put_u64(out, (uint64_t) dims[(size_t) d]);
        put_u32(out, 0); // F32
        put_u64(out, offsets[i]);
    }
    while (out.size() % 32 != 0) out.push_back(0);
    uint64_t payload_at = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        while (payload_at < offsets[i]) {
            out.push_back(0);
            ++payload_at;
        }
        for (float f : tf.tensors[tensors[i].first]) {
            put_f32(out, f);
            payload_at += 4;
        }
    }
    return tf;
}

bool write_file(const std::filesystem::path & path, const std::vector<uint8_t> & bytes) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char *>(bytes.data()), (std::streamsize) bytes.size());
    return (bool) f;
}

bool all_finite(const float * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return n > 0;
}

bool bitwise_equal(const float * a, const float * b, size_t n) {
    return std::memcmp(a, b, n * sizeof(float)) == 0;
}

} // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path();
    const auto path_a = dir / "fusion_mtmd_text_glue_tiny_a.gguf";
    const auto path_b = dir / "fusion_mtmd_text_glue_tiny_b.gguf";
    const auto path_bad = dir / "fusion_mtmd_text_glue_garbage.gguf";
    const TinyFile tiny_a = build_tiny_gguf(false);
    const TinyFile tiny_b = build_tiny_gguf(true); // output.weight x2
    CHECK(write_file(path_a, tiny_a.bytes));
    CHECK(write_file(path_b, tiny_b.bytes));
    CHECK(write_file(path_bad, {'n', 'o', 'p', 'e', 1, 2, 3}));

    // ---- load + model/vocab queries ----
    CHECK(fusion_mtmd_text_model_load_from_file(nullptr, fusion_mtmd_text_model_default_params()) == nullptr);
    CHECK(fusion_mtmd_text_model_load_from_file("does-not-exist.gguf", fusion_mtmd_text_model_default_params()) == nullptr);
    CHECK(fusion_mtmd_text_model_load_from_file(path_bad.string().c_str(), fusion_mtmd_text_model_default_params()) == nullptr);

    fusion_mtmd_text_model_ptr model(fusion_mtmd_text_model_load_from_file(path_a.string().c_str(),
                                                                           fusion_mtmd_text_model_default_params()));
    CHECK(model != nullptr);
    if (!model) {
        std::printf("test_fusion_mtmd_text_glue: model load failed, aborting\n");
        return 1;
    }
    CHECK(fusion_mtmd_text_model_n_embd(model.get()) == 16);
    CHECK(fusion_mtmd_text_model_n_embd_inp(model.get()) == 16);
    CHECK(fusion_mtmd_text_model_n_ctx_train(model.get()) == 128);
    const auto * vocab = fusion_mtmd_text_model_get_vocab(model.get());
    CHECK(vocab != nullptr);
    CHECK(fusion_mtmd_text_vocab_n_tokens(vocab) == 264);
    CHECK(fusion_mtmd_text_vocab_bos(vocab) == 1);
    CHECK(fusion_mtmd_text_vocab_eos(vocab) == 2);
    CHECK(fusion_mtmd_text_vocab_get_add_bos(vocab));
    CHECK(!fusion_mtmd_text_vocab_get_add_eos(vocab));
    CHECK(std::string(fusion_mtmd_text_vocab_get_text(vocab, 3)).find("hello") != std::string::npos);
    CHECK(fusion_mtmd_text_vocab_is_eog(vocab, 2));
    CHECK(fusion_mtmd_text_vocab_is_control(vocab, 1));
    CHECK(!fusion_mtmd_text_vocab_is_control(vocab, 3));
    CHECK(fusion_mtmd_text_vocab_get_attr(vocab, 3) == FUSION_MTMD_TEXT_TOKEN_ATTR_NORMAL);
    CHECK(fusion_mtmd_text_vocab_get_attr(vocab, 9999) == FUSION_MTMD_TEXT_TOKEN_ATTR_UNDEFINED);
    CHECK(fusion_mtmd_text_model_chat_template(model.get(), nullptr) == nullptr);

    // tok_embd rows round-trip
    {
        std::vector<float> rows(16);
        CHECK(fusion_mtmd_text_model_get_tok_embd_rows(model.get(), nullptr, 0, rows.data()) == 0);
        const fusion_mtmd_text_token t3 = 3;
        CHECK(fusion_mtmd_text_model_get_tok_embd_rows(model.get(), &t3, 1, rows.data()) == 16);
        const auto & expect = tiny_a.tensors.at("token_embd.weight");
        CHECK(std::memcmp(rows.data(), expect.data() + 3 * 16, 16 * sizeof(float)) == 0);
        CHECK(fusion_mtmd_text_model_get_tok_embd(model.get(), nullptr) == 16 * 264);
    }

    // ---- tokenize ----
    CHECK(fusion_mtmd_text_tokenize(nullptr, "hi", 2, nullptr, 0, false, false) ==
          std::numeric_limits<int32_t>::min());
    const int32_t need = fusion_mtmd_text_tokenize(vocab, "hello world", 11, nullptr, 0, true, false);
    CHECK(need < 0 && need != std::numeric_limits<int32_t>::min());
    std::vector<fusion_mtmd_text_token> toks((size_t) -need);
    const int32_t ntok = fusion_mtmd_text_tokenize(vocab, "hello world", 11, toks.data(), (int32_t) toks.size(), true, false);
    if (ntok != -need || ntok < 2) {
        std::printf("tokenize diag: need=%d ntok=%d buf=%zu first=%d\n", need, ntok, toks.size(),
                    toks.empty() ? -99 : toks[0]);
    }
    CHECK(ntok == -need && ntok >= 2);
    CHECK(toks[0] == fusion_mtmd_text_vocab_bos(vocab)); // add_special prepends BOS
    std::vector<fusion_mtmd_text_token> toks2((size_t) -need);
    CHECK(fusion_mtmd_text_tokenize(vocab, "hello world", 11, toks2.data(), (int32_t) toks2.size(), true, false) == ntok);
    CHECK(toks == toks2); // deterministic

    // ---- token_to_piece protocol ----
    {
        char small[2] = {};
        const int32_t r1 = fusion_mtmd_text_token_to_piece(vocab, 3, small, 2, 0, false);
        CHECK(r1 < 0);
        std::vector<char> buf((size_t) -r1);
        const int32_t r2 = fusion_mtmd_text_token_to_piece(vocab, 3, buf.data(), (int32_t) buf.size(), 0, false);
        CHECK(r2 == -r1);
        const std::string piece(buf.data(), (size_t) r2);
        CHECK(piece.find("hello") != std::string::npos);
        // control tokens: hidden without special, text with special
        char cbuf[16] = {};
        CHECK(fusion_mtmd_text_token_to_piece(vocab, 1, cbuf, sizeof(cbuf), 0, false) == 0);
        const int32_t cs = fusion_mtmd_text_token_to_piece(vocab, 1, cbuf, sizeof(cbuf), 0, true);
        CHECK(cs == 3 && std::memcmp(cbuf, "<s>", 3) == 0);
        CHECK(fusion_mtmd_text_token_to_piece(vocab, 9999, cbuf, sizeof(cbuf), 0, true) == -1);
        CHECK(fusion_mtmd_text_token_to_piece(nullptr, 3, cbuf, sizeof(cbuf), 0, true) == -1);
    }

    // ---- context + process (tokens) ----
    fusion_mtmd_text_context_params cparams = fusion_mtmd_text_context_default_params();
    cparams.embeddings = true;
    cparams.n_ctx = 128;
    fusion_mtmd_text_context_ptr ctx(fusion_mtmd_text_init_from_model(model.get(), cparams));
    CHECK(ctx != nullptr);
    CHECK(fusion_mtmd_text_n_ctx_seq(ctx.get()) == 128);
    CHECK(fusion_mtmd_text_n_batch(ctx.get()) == 2048);
    CHECK(fusion_mtmd_text_get_model(ctx.get()) == model.get());
    CHECK(fusion_mtmd_text_get_memory(ctx.get()) != nullptr);
    CHECK(fusion_mtmd_text_get_embeddings_ith(ctx.get(), -1) == nullptr); // nothing processed yet
    CHECK(fusion_mtmd_text_process(nullptr, FUSION_MTMD_TEXT_PROCESS_TYPE_DECODE, nullptr) == -1);

    auto run_tokens = [&](fusion_mtmd_text_context * c, const std::vector<fusion_mtmd_text_token> & ids,
                          bool logits_last) {
        fusion_mtmd_text_batch_ext_ptr batch(fusion_mtmd_text_batch_ext_init(c));
        for (size_t i = 0; i < ids.size(); ++i) {
            const int32_t idx = fusion_mtmd_text_batch_ext_add_token(batch.get(), 0, ids[i]);
            const fusion_mtmd_text_pos pos[4] = {(fusion_mtmd_text_pos) i, (fusion_mtmd_text_pos) i,
                                                 (fusion_mtmd_text_pos) i, (fusion_mtmd_text_pos) i};
            fusion_mtmd_text_batch_ext_set_pos(batch.get(), idx, pos);
            fusion_mtmd_text_batch_ext_set_output_embd(batch.get(), idx, true);
        }
        if (logits_last && !ids.empty()) {
            fusion_mtmd_text_batch_ext_set_output_logits(batch.get(), (int32_t) ids.size() - 1, true);
        }
        return fusion_mtmd_text_process(c, FUSION_MTMD_TEXT_PROCESS_TYPE_DECODE, batch.get());
    };

    const int32_t NV = fusion_mtmd_text_vocab_n_tokens(vocab);
    CHECK(run_tokens(ctx.get(), toks, true) == 0);
    const float * logits = fusion_mtmd_text_get_logits_ith(ctx.get(), -1);
    CHECK(logits != nullptr && all_finite(logits, NV));
    const float * embd_last = fusion_mtmd_text_get_embeddings_ith(ctx.get(), -1);
    const float * embd_0 = fusion_mtmd_text_get_embeddings_ith(ctx.get(), 0);
    CHECK(embd_last != nullptr && all_finite(embd_last, 16));
    CHECK(embd_0 != nullptr && all_finite(embd_0, 16));
    CHECK(fusion_mtmd_text_get_embeddings(ctx.get()) == embd_last);
    CHECK(fusion_mtmd_text_get_embeddings_ith(ctx.get(), 999) == nullptr);
    CHECK(fusion_mtmd_text_get_logits_ith(ctx.get(), 999) == nullptr);
    std::vector<float> logits_first(logits, logits + NV);
    std::vector<float> embd_first(embd_last, embd_last + 16);
    CHECK(fusion_mtmd_text_memory_seq_pos_max(fusion_mtmd_text_get_memory(ctx.get()), 0) == ntok - 1);

    // determinism: reset and rerun -> bitwise identical
    CHECK(fusion_mtmd_text_memory_seq_rm(fusion_mtmd_text_get_memory(ctx.get()), 0, 0, -1));
    CHECK(fusion_mtmd_text_memory_seq_pos_max(fusion_mtmd_text_get_memory(ctx.get()), 0) == -1);
    CHECK(run_tokens(ctx.get(), toks, true) == 0);
    logits = fusion_mtmd_text_get_logits_ith(ctx.get(), -1);
    CHECK(logits != nullptr && bitwise_equal(logits, logits_first.data(), NV));
    embd_last = fusion_mtmd_text_get_embeddings_ith(ctx.get(), -1);
    CHECK(embd_last != nullptr && bitwise_equal(embd_last, embd_first.data(), 16));

    // incremental decode == batched decode (replay path): decode tokens one
    // by one (positions continue), last-step logits must match the batched run.
    CHECK(fusion_mtmd_text_memory_seq_rm(fusion_mtmd_text_get_memory(ctx.get()), 0, 0, -1));
    for (int32_t i = 0; i < ntok; ++i) {
        fusion_mtmd_text_batch_ext_ptr batch(fusion_mtmd_text_batch_ext_init(ctx.get()));
        const int32_t idx = fusion_mtmd_text_batch_ext_add_token(batch.get(), 0, toks[(size_t) i]);
        const fusion_mtmd_text_pos pos[4] = {i, i, i, i};
        fusion_mtmd_text_batch_ext_set_pos(batch.get(), idx, pos);
        fusion_mtmd_text_batch_ext_set_output_embd(batch.get(), idx, true);
        if (i == ntok - 1) {
            fusion_mtmd_text_batch_ext_set_output_logits(batch.get(), idx, true);
        }
        CHECK(fusion_mtmd_text_process(ctx.get(), FUSION_MTMD_TEXT_PROCESS_TYPE_DECODE, batch.get()) == 0);
    }
    logits = fusion_mtmd_text_get_logits_ith(ctx.get(), -1);
    CHECK(logits != nullptr && bitwise_equal(logits, logits_first.data(), NV));

    // ---- sequence state round-trip ----
    {
        auto * mem = fusion_mtmd_text_get_memory(ctx.get());
        const size_t sz = fusion_mtmd_text_state_seq_get_size(ctx.get(), 0);
        CHECK(sz > 8);
        std::vector<uint8_t> state(sz);
        CHECK(fusion_mtmd_text_state_seq_get_data(ctx.get(), state.data(), state.size(), 0) == sz);
        fusion_mtmd_text_context_ptr ctx2(fusion_mtmd_text_init_from_model(model.get(), cparams));
        CHECK(ctx2 != nullptr);
        CHECK(fusion_mtmd_text_state_seq_set_data(ctx2.get(), state.data(), state.size(), 0) == sz);
        CHECK(fusion_mtmd_text_memory_seq_pos_max(fusion_mtmd_text_get_memory(ctx2.get()), 0) == ntok - 1);
        CHECK(fusion_mtmd_text_state_seq_set_data(ctx2.get(), state.data(), 4, 0) == 0); // truncated -> clean fail
        // partial remove
        CHECK(fusion_mtmd_text_memory_seq_rm(mem, 0, 1, -1));
        CHECK(fusion_mtmd_text_memory_seq_pos_max(mem, 0) == 0);
        CHECK(fusion_mtmd_text_memory_seq_rm(mem, 0, 0, -1));
    }
    CHECK(fusion_mtmd_text_memory_seq_rm(fusion_mtmd_text_get_memory(ctx.get()), 0, 0, -1));

    // ---- embedding batches + mixed batch ----
    auto run_embd = [&](fusion_mtmd_text_context * c, const std::vector<float> & rows, int32_t n_rows,
                        bool perturb_first) {
        fusion_mtmd_text_batch_ext_ptr batch(fusion_mtmd_text_batch_ext_init(c));
        for (int32_t i = 0; i < n_rows; ++i) {
            fusion_mtmd_text_embd e{rows.data() + (size_t) i * 16, 1, 16};
            if (perturb_first && i == 0) {
                // use a perturbed copy row
                static thread_local std::vector<float> prow;
                prow.assign(rows.begin(), rows.begin() + 16);
                prow[0] += 1.0f;
                e.data = prow.data();
            }
            const int32_t idx = fusion_mtmd_text_batch_ext_add_embd(batch.get(), 0, e);
            const fusion_mtmd_text_pos pos[4] = {i, i, i, i};
            fusion_mtmd_text_batch_ext_set_pos(batch.get(), idx, pos);
            fusion_mtmd_text_batch_ext_set_output_embd(batch.get(), idx, true);
            if (i == n_rows - 1) {
                fusion_mtmd_text_batch_ext_set_output_logits(batch.get(), idx, true);
            }
        }
        return fusion_mtmd_text_process(c, FUSION_MTMD_TEXT_PROCESS_TYPE_DECODE, batch.get());
    };
    XorShift erng{0x1234};
    std::vector<float> erows(2 * 16);
    for (auto & f : erows) f = erng.next(0.5f);
    CHECK(run_embd(ctx.get(), erows, 2, false) == 0);
    logits = fusion_mtmd_text_get_logits_ith(ctx.get(), -1);
    CHECK(logits != nullptr && all_finite(logits, NV));
    std::vector<float> elogits_base(logits, logits + NV);
    CHECK(fusion_mtmd_text_memory_seq_rm(fusion_mtmd_text_get_memory(ctx.get()), 0, 0, -1));
    CHECK(run_embd(ctx.get(), erows, 2, true) == 0);
    logits = fusion_mtmd_text_get_logits_ith(ctx.get(), -1);
    CHECK(logits != nullptr && all_finite(logits, NV));
    CHECK(!bitwise_equal(logits, elogits_base.data(), NV)); // perturbation propagates
    CHECK(fusion_mtmd_text_memory_seq_rm(fusion_mtmd_text_get_memory(ctx.get()), 0, 0, -1));

    // mixed token + embedding batch in one call
    {
        fusion_mtmd_text_batch_ext_ptr batch(fusion_mtmd_text_batch_ext_init(ctx.get()));
        const int32_t i0 = fusion_mtmd_text_batch_ext_add_token(batch.get(), 0, toks[0]);
        const fusion_mtmd_text_pos p0[4] = {0, 0, 0, 0};
        fusion_mtmd_text_batch_ext_set_pos(batch.get(), i0, p0);
        fusion_mtmd_text_embd e{erows.data(), 1, 16};
        const int32_t i1 = fusion_mtmd_text_batch_ext_add_embd(batch.get(), 0, e);
        const fusion_mtmd_text_pos p1[4] = {1, 1, 1, 1};
        fusion_mtmd_text_batch_ext_set_pos(batch.get(), i1, p1);
        fusion_mtmd_text_batch_ext_set_output_logits(batch.get(), i1, true);
        CHECK(fusion_mtmd_text_process(ctx.get(), FUSION_MTMD_TEXT_PROCESS_TYPE_DECODE, batch.get()) == 0);
        logits = fusion_mtmd_text_get_logits_ith(ctx.get(), -1);
        CHECK(logits != nullptr && all_finite(logits, NV));
        CHECK(fusion_mtmd_text_memory_seq_rm(fusion_mtmd_text_get_memory(ctx.get()), 0, 0, -1));
    }

    // ---- perturbation through weights: output.weight x2 => logits x2 ----
    fusion_mtmd_text_model_ptr model_b(fusion_mtmd_text_model_load_from_file(path_b.string().c_str(),
                                                                             fusion_mtmd_text_model_default_params()));
    CHECK(model_b != nullptr);
    if (model_b) {
        fusion_mtmd_text_context_ptr ctxb(fusion_mtmd_text_init_from_model(model_b.get(), cparams));
        CHECK(ctxb != nullptr);
        CHECK(run_tokens(ctxb.get(), toks, true) == 0);
        const float * lb = fusion_mtmd_text_get_logits_ith(ctxb.get(), -1);
        CHECK(lb != nullptr && all_finite(lb, NV));
        bool scaled = lb != nullptr;
        for (int32_t i = 0; i < NV && lb; ++i) {
            const double expect = 2.0 * (double) logits_first[(size_t) i];
            if (std::abs((double) lb[i] - expect) > 1e-4 + 1e-4 * std::abs(expect)) {
                scaled = false;
            }
        }
        CHECK(scaled);
    }

    // ---- embeddings-disabled context: logits served, embeddings null ----
    {
        fusion_mtmd_text_context_params cp2 = fusion_mtmd_text_context_default_params();
        cp2.n_ctx = 128;
        fusion_mtmd_text_context_ptr ctx3(fusion_mtmd_text_init_from_model(model.get(), cp2));
        CHECK(ctx3 != nullptr);
        CHECK(run_tokens(ctx3.get(), toks, true) == 0);
        CHECK(fusion_mtmd_text_get_embeddings_ith(ctx3.get(), -1) == nullptr);
        CHECK(fusion_mtmd_text_get_logits_ith(ctx3.get(), -1) != nullptr);
    }

    // ---- init_from_user over the same GGUF ----
    {
        quant_tensor_context * meta = nullptr;
        gguf_init_params gp{true, &meta};
        gguf_context * g = gguf_init_from_file(path_a.string().c_str(), gp);
        CHECK(g != nullptr);
        if (g) {
            auto cb = [](quant_tensor_tensor * t, void * ud) {
                auto * tensors = static_cast<const std::map<std::string, std::vector<float>> *>(ud);
                const std::string name = t->name;
                auto it = tensors->find(name);
                if (it == tensors->end()) {
                    throw std::runtime_error("test callback: unknown tensor");
                }
                quant_tensor_backend_tensor_set(t, it->second.data(), 0, quant_tensor_nbytes(t));
            };
            fusion_mtmd_text_model_ptr umodel(fusion_mtmd_text_model_init_from_user(
                g, cb, const_cast<std::map<std::string, std::vector<float>> *>(&tiny_a.tensors),
                fusion_mtmd_text_model_default_params()));
            CHECK(umodel != nullptr);
            if (umodel) {
                fusion_mtmd_text_context_ptr uctx(fusion_mtmd_text_init_from_model(umodel.get(), cparams));
                CHECK(uctx != nullptr);
                CHECK(run_tokens(uctx.get(), toks, true) == 0);
                const float * ul = fusion_mtmd_text_get_logits_ith(uctx.get(), -1);
                CHECK(ul != nullptr && all_finite(ul, NV));
                bool same = ul != nullptr;
                for (int32_t i = 0; i < NV && ul; ++i) {
                    if (std::abs((double) ul[i] - (double) logits_first[(size_t) i]) > 1e-5) {
                        same = false;
                    }
                }
                CHECK(same); // user path computes the same math as the file path
            }
        }
        gguf_free(g);
        if (meta) quant_tensor_free(meta);
    }
    CHECK(fusion_mtmd_text_model_init_from_user(nullptr, nullptr, nullptr,
                                                fusion_mtmd_text_model_default_params()) == nullptr);

    if (std::getenv("FUSION_MTMD_TEXT_GLUE_KEEP_FILES")) {
        std::printf("kept tiny GGUF fixtures at %s and %s\n", path_a.string().c_str(), path_b.string().c_str());
    } else {
        std::error_code ec;
        std::filesystem::remove(path_a, ec);
        std::filesystem::remove(path_b, ec);
        std::filesystem::remove(path_bad, ec);
    }

    std::printf("fusion_mtmd_text_glue: %d checks, %d failures\n", checks, failures);
    if (failures == 0) {
        std::printf("FUSION_MTMD_TEXT_GLUE_OK\n");
        return 0;
    }
    std::printf("FUSION_MTMD_TEXT_GLUE_FAIL\n");
    return 1;
}
