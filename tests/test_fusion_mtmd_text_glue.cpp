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

#include "quant/wire_dequant.h"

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

// Pinned tensor-core reference dequantizers (third_party/tensor-core
// src/quant_tensor_quants.c), declared directly for the shared-decoder
// cross-check in check_shared_vs_tensor_core() below. Block pointers
// are passed through as bytes; layouts are the pinned wire layouts.
extern "C" {
void dequantize_row_q1_0(const void *, float *, int64_t);
void dequantize_row_q2_0(const void *, float *, int64_t);
void dequantize_row_q4_0(const void *, float *, int64_t);
void dequantize_row_q4_1(const void *, float *, int64_t);
void dequantize_row_q5_0(const void *, float *, int64_t);
void dequantize_row_q5_1(const void *, float *, int64_t);
void dequantize_row_q8_0(const void *, float *, int64_t);
void dequantize_row_mxfp4(const void *, float *, int64_t);
void dequantize_row_nvfp4(const void *, float *, int64_t);
void dequantize_row_f8_e4m3(const void *, float *, int64_t);
void dequantize_row_q2_K(const void *, float *, int64_t);
void dequantize_row_q3_K(const void *, float *, int64_t);
void dequantize_row_q4_K(const void *, float *, int64_t);
void dequantize_row_q5_K(const void *, float *, int64_t);
void dequantize_row_q6_K(const void *, float *, int64_t);
void dequantize_row_q8_K(const void *, float *, int64_t);
void dequantize_row_iq2_xxs(const void *, float *, int64_t);
void dequantize_row_iq2_xs(const void *, float *, int64_t);
void dequantize_row_iq3_xxs(const void *, float *, int64_t);
void dequantize_row_iq3_s(const void *, float *, int64_t);
void dequantize_row_iq1_s(const void *, float *, int64_t);
void dequantize_row_iq2_s(const void *, float *, int64_t);
void dequantize_row_iq4_nl(const void *, float *, int64_t);
void dequantize_row_iq4_xs(const void *, float *, int64_t);
void dequantize_row_iq1_m(const void *, float *, int64_t);
void dequantize_row_tq1_0(const void *, float *, int64_t);
void dequantize_row_tq2_0(const void *, float *, int64_t);
void quant_tensor_fp16_to_fp32_row(const uint16_t *, float *, int64_t);
// quant_tensor_bf16_to_fp32_row is declared by quant_tensor.h above
// (its argument is the bf16 wrapper struct; same object layout).
}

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

// ---- shared wire dequantizer cross-check vs pinned tensor-core ----
// Random-code payloads decoded by quant::dequantize_wire_tensor must
// match the pinned dequantize_row_* kernels element for element
// (NaN-tolerant: NaN payloads may differ in NaN bit pattern only).

bool same_float(float a, float b) {
    if (std::memcmp(&a, &b, sizeof(float)) == 0) return true;
    return std::isnan(a) && std::isnan(b);
}

uint32_t rng_u32(uint64_t & s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return (uint32_t) (s >> 32);
}

void check_shared_vs_tensor_core() {
    struct Entry {
        uint32_t code;
        int64_t elems;
        void (*ref)(const void *, float *, int64_t);
    };
    const Entry entries[] = {
        {41, 128, dequantize_row_q1_0}, {42, 64, dequantize_row_q2_0},
        {2, 32, dequantize_row_q4_0},   {3, 32, dequantize_row_q4_1},
        {6, 32, dequantize_row_q5_0},   {7, 32, dequantize_row_q5_1},
        {8, 32, dequantize_row_q8_0},   {39, 32, dequantize_row_mxfp4},
        {40, 64, dequantize_row_nvfp4}, {43, 256, dequantize_row_f8_e4m3},
        {10, 256, dequantize_row_q2_K}, {11, 256, dequantize_row_q3_K},
        {12, 256, dequantize_row_q4_K}, {13, 256, dequantize_row_q5_K},
        {14, 256, dequantize_row_q6_K}, {15, 256, dequantize_row_q8_K},
        {16, 256, dequantize_row_iq2_xxs}, {17, 256, dequantize_row_iq2_xs},
        {18, 256, dequantize_row_iq3_xxs}, {19, 256, dequantize_row_iq1_s},
        {20, 32, dequantize_row_iq4_nl},   {21, 256, dequantize_row_iq3_s},
        {22, 256, dequantize_row_iq2_s},   {23, 256, dequantize_row_iq4_xs},
        {29, 256, dequantize_row_iq1_m},   {34, 256, dequantize_row_tq1_0},
        {35, 256, dequantize_row_tq2_0},
    };
    for (const Entry & e : entries) {
        uint64_t expect = 0;
        CHECK(quant::wire_tensor_expected_bytes(e.code, (uint64_t) e.elems, expect));
        std::vector<uint8_t> payload((size_t) expect);
        uint64_t seed = 0x9e3779b97f4a7c15ull + e.code * 0x100000001b3ull;
        for (size_t i = 0; i < payload.size(); ++i) {
            payload[i] = (uint8_t) (rng_u32(seed) & 0xff);
        }
        std::vector<float> got, exp((size_t) e.elems);
        std::vector<int32_t> got_i;
        bool is_i32 = false;
        std::string err;
        const bool ok = quant::dequantize_wire_tensor(e.code, (uint64_t) e.elems, payload.data(), expect,
                                                      got, got_i, is_i32, err);
        if (!ok) {
            std::printf("cross-check code %u (%s): shared decode failed: %s\n", e.code,
                        quant::wire_tensor_type_name(e.code), err.c_str());
        }
        CHECK(ok && !is_i32 && got.size() == (size_t) e.elems);
        e.ref(payload.data(), exp.data(), e.elems);
        bool match = got.size() == exp.size();
        for (size_t i = 0; match && i < exp.size(); ++i) {
            match = same_float(got[i], exp[i]);
            if (!match) {
                std::printf("cross-check code %u (%s) elem %zu: got %.9g exp %.9g\n", e.code,
                            quant::wire_tensor_type_name(e.code), i, (double) got[i], (double) exp[i]);
            }
        }
        CHECK(match);
    }
    // F16 / BF16 scalar rows vs the pinned row converters.
    {
        uint64_t seed = 0x1234567ull;
        std::vector<uint16_t> halfs(64);
        for (auto & h : halfs) h = (uint16_t) (rng_u32(seed) & 0xffff);
        std::vector<float> got, got_i_f, exp(64);
        std::vector<int32_t> got_i;
        bool is_i32 = false;
        std::string err;
        CHECK(quant::dequantize_wire_tensor(1, 64, (const uint8_t *) halfs.data(), 128, got, got_i, is_i32, err));
        quant_tensor_fp16_to_fp32_row(halfs.data(), exp.data(), 64);
        bool match = got.size() == 64;
        for (int i = 0; match && i < 64; ++i) match = same_float(got[(size_t) i], exp[(size_t) i]);
        CHECK(match);
        CHECK(quant::dequantize_wire_tensor(30, 64, (const uint8_t *) halfs.data(), 128, got, got_i, is_i32, err));
        quant_tensor_bf16_to_fp32_row(reinterpret_cast<const quant_tensor_bf16_t *>(halfs.data()), exp.data(), 64);
        match = got.size() == 64;
        for (int i = 0; match && i < 64; ++i) match = same_float(got[(size_t) i], exp[(size_t) i]);
        CHECK(match);
    }
    // I8/I16/F32 pass-through values (hand-computed expectations).
    {
        const int8_t i8in[4] = {-5, 0, 7, 127};
        std::vector<float> got;
        std::vector<int32_t> got_i;
        bool is_i32 = false;
        std::string err;
        CHECK(quant::dequantize_wire_tensor(24, 4, (const uint8_t *) i8in, 4, got, got_i, is_i32, err));
        CHECK(got == std::vector<float>({-5.0f, 0.0f, 7.0f, 127.0f}));
        const int16_t i16in[3] = {-300, 0, 12345};
        CHECK(quant::dequantize_wire_tensor(25, 3, (const uint8_t *) i16in, 6, got, got_i, is_i32, err));
        CHECK(got == std::vector<float>({-300.0f, 0.0f, 12345.0f}));
        const int32_t i32in[2] = {-42, 1000000};
        CHECK(quant::dequantize_wire_tensor(26, 2, (const uint8_t *) i32in, 8, got, got_i, is_i32, err));
        CHECK(is_i32 && got_i == std::vector<int32_t>({-42, 1000000}));
        const double f64in[2] = {0.5, -2.25};
        CHECK(quant::dequantize_wire_tensor(28, 2, (const uint8_t *) f64in, 16, got, got_i, is_i32, err));
        CHECK(got == std::vector<float>({0.5f, -2.25f}));
    }
    // Removed codes (block size 0 in the pinned type table) and
    // out-of-range codes fail by name; no layout exists for them.
    for (uint32_t code : {4u, 5u, 31u, 32u, 33u, 36u, 37u, 38u, 44u, 1000u}) {
        uint64_t a = 0, b = 0;
        CHECK(!quant::wire_tensor_layout(code, a, b));
        std::vector<float> got;
        std::vector<int32_t> got_i;
        bool is_i32 = false;
        std::string err;
        CHECK(!quant::dequantize_wire_tensor(code, 256, nullptr, 0, got, got_i, is_i32, err));
        CHECK(err.find(std::to_string(code)) != std::string::npos);
    }
    CHECK(std::string(quant::wire_tensor_type_name(4)) == "REMOVED");
    CHECK(std::string(quant::wire_tensor_type_name(999)) == "UNKNOWN");
}

// ---- spec encoders for the quantized tiny model (K-block types) ----
// Each encoder picks codes/scales directly and also computes the exact
// dequantized reference floats from the wire-layout formulas, so the
// F32-reference file can carry bit-identical weights.

uint16_t f16_bits_exact(float v) {
    // Exact for the dyadic scale values used below (0, 0.125, 0.25,
    // 0.5, 1, 2): normal-range only, mantissa fits in 10 bits.
    if (v == 0.0f) return 0;
    const uint32_t sign = v < 0.0f ? 0x8000u : 0u;
    const float av = v < 0.0f ? -v : v;
    int e = 0;
    const float f = std::frexp(av, &e); // av = f * 2^e, f in [0.5, 1)
    const float nf = f * 2.0f - 1.0f;   // mantissa fraction
    const int exp_field = e - 1 + 15;
    const int mant = (int) (nf * 1024.0f + 0.5f);
    if (mant >= 1024) {
        return (uint16_t) (sign | ((uint32_t) (exp_field + 1) << 10));
    }
    return (uint16_t) (sign | ((uint32_t) exp_field << 10) | (uint32_t) mant);
}

void put_u16_bytes(std::vector<uint8_t> & out, uint16_t v) {
    out.push_back((uint8_t) (v & 0xff));
    out.push_back((uint8_t) ((v >> 8) & 0xff));
}

float pick_scale(uint64_t & s, const float * vals, int n) {
    return vals[rng_u32(s) % (uint32_t) n];
}

void pack_scales_k4(const uint8_t sc[8], const uint8_t m[8], uint8_t out[12]) {
    for (int i = 0; i < 12; ++i) out[i] = 0;
    for (int j = 0; j < 8; ++j) {
        if (j < 4) {
            out[j] = sc[j];
            out[j + 4] = m[j];
        } else {
            out[j + 4] = (uint8_t) ((sc[j] & 0xF) | ((m[j] & 0xF) << 4));
            out[j - 4] = (uint8_t) (out[j - 4] | ((sc[j] >> 4) << 6));
            out[j] = (uint8_t) (out[j] | ((m[j] >> 4) << 6));
        }
    }
}

std::vector<uint8_t> encode_q4k(int64_t elems, uint64_t seed, std::vector<float> & ref) {
    std::vector<uint8_t> out;
    ref.assign((size_t) elems, 0.0f);
    const float ds[] = {0.25f, 0.5f, 1.0f};
    const float mns[] = {0.0f, 0.125f, 0.25f};
    for (int64_t base = 0; base < elems; base += 256) {
        const float d = pick_scale(seed, ds, 3);
        const float dmin = pick_scale(seed, mns, 3);
        uint8_t sc[8] = {}, mm[8] = {};
        for (int j = 0; j < 8; ++j) {
            sc[j] = (uint8_t) (rng_u32(seed) % 64);
            mm[j] = (uint8_t) (rng_u32(seed) % 64);
        }
        uint8_t q[256] = {};
        for (int i = 0; i < 256; ++i) q[i] = (uint8_t) (rng_u32(seed) % 16);
        put_u16_bytes(out, f16_bits_exact(d));
        put_u16_bytes(out, f16_bits_exact(dmin));
        uint8_t scales[12] = {};
        pack_scales_k4(sc, mm, scales);
        out.insert(out.end(), scales, scales + 12);
        for (int g = 0; g < 4; ++g) {
            for (int l = 0; l < 32; ++l) {
                out.push_back((uint8_t) (q[g * 64 + l] | (q[g * 64 + l + 32] << 4)));
            }
        }
        float * r = ref.data() + base;
        // Reference floats recomputed from the packed bytes below
        // (unambiguous: mirrors the wire dequant formula directly):
        const uint8_t * qs = out.data() + (size_t) (base / 256) * 144 + 16;
        for (int is = 0; is < 8; is += 2) {
            const float d1 = d * sc[is];
            const float m1 = dmin * mm[is];
            const float d2 = d * sc[is + 1];
            const float m2 = dmin * mm[is + 1];
            const uint8_t * qb = qs + (is / 2) * 32;
            for (int l = 0; l < 32; ++l) r[(is / 2) * 64 + l] = d1 * (float) (qb[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) r[(is / 2) * 64 + 32 + l] = d2 * (float) (qb[l] >> 4) - m2;
        }
    }
    return out;
}

std::vector<uint8_t> encode_q5k(int64_t elems, uint64_t seed, std::vector<float> & ref) {
    std::vector<uint8_t> out;
    ref.assign((size_t) elems, 0.0f);
    const float ds[] = {0.25f, 0.5f, 1.0f};
    const float mns[] = {0.0f, 0.125f, 0.25f};
    for (int64_t base = 0; base < elems; base += 256) {
        const float d = pick_scale(seed, ds, 3);
        const float dmin = pick_scale(seed, mns, 3);
        uint8_t sc[8] = {}, mm[8] = {};
        for (int j = 0; j < 8; ++j) {
            sc[j] = (uint8_t) (rng_u32(seed) % 64);
            mm[j] = (uint8_t) (rng_u32(seed) % 64);
        }
        uint8_t v[256] = {};
        for (int i = 0; i < 256; ++i) v[i] = (uint8_t) (rng_u32(seed) % 32);
        uint8_t qh[32] = {};
        uint8_t qs[128] = {};
        uint8_t u1 = 1, u2 = 2;
        int qi = 0;
        for (int g = 0; g < 4; ++g) {
            for (int l = 0; l < 32; ++l) {
                int l1 = v[g * 64 + l];
                if (l1 > 15) {
                    l1 -= 16;
                    qh[l] = (uint8_t) (qh[l] | u1);
                }
                int l2 = v[g * 64 + l + 32];
                if (l2 > 15) {
                    l2 -= 16;
                    qh[l] = (uint8_t) (qh[l] | u2);
                }
                qs[qi++] = (uint8_t) (l1 | (l2 << 4));
            }
            u1 = (uint8_t) (u1 << 2);
            u2 = (uint8_t) (u2 << 2);
        }
        put_u16_bytes(out, f16_bits_exact(d));
        put_u16_bytes(out, f16_bits_exact(dmin));
        uint8_t scales[12] = {};
        pack_scales_k4(sc, mm, scales);
        out.insert(out.end(), scales, scales + 12);
        out.insert(out.end(), qh, qh + 32);
        out.insert(out.end(), qs, qs + 128);
        float * r = ref.data() + base;
        uint8_t uu1 = 1, uu2 = 2;
        for (int is = 0; is < 8; is += 2) {
            const float d1 = d * sc[is];
            const float m1 = dmin * mm[is];
            const float d2 = d * sc[is + 1];
            const float m2 = dmin * mm[is + 1];
            const uint8_t * qb = qs + (is / 2) * 32;
            for (int l = 0; l < 32; ++l) {
                r[(is / 2) * 64 + l] = d1 * (float) ((qb[l] & 0xF) + (qh[l] & uu1 ? 16 : 0)) - m1;
            }
            for (int l = 0; l < 32; ++l) {
                r[(is / 2) * 64 + 32 + l] = d2 * (float) ((qb[l] >> 4) + (qh[l] & uu2 ? 16 : 0)) - m2;
            }
            uu1 = (uint8_t) (uu1 << 2);
            uu2 = (uint8_t) (uu2 << 2);
        }
    }
    return out;
}

std::vector<uint8_t> encode_q3k(int64_t elems, uint64_t seed, std::vector<float> & ref) {
    std::vector<uint8_t> out;
    ref.assign((size_t) elems, 0.0f);
    const float ds[] = {0.25f, 0.5f};
    for (int64_t base = 0; base < elems; base += 256) {
        const float d = pick_scale(seed, ds, 2);
        int s[16] = {};
        for (int j = 0; j < 16; ++j) s[j] = 20 + (int) (rng_u32(seed) % 25);
        int v[256] = {};
        for (int i = 0; i < 256; ++i) v[i] = -4 + (int) (rng_u32(seed) % 8);
        uint8_t hmask[32] = {};
        uint8_t qs[64] = {};
        for (int p = 0; p < 256; ++p) {
            const int n = p / 128;
            const int r = p % 128;
            const int byte_idx = n * 32 + (r % 32);
            const int shift = 2 * (r / 32);
            qs[byte_idx] = (uint8_t) (qs[byte_idx] | ((uint8_t) (v[p] & 3) << shift));
            if (v[p] >= 0) {
                hmask[p % 32] = (uint8_t) (hmask[p % 32] | (1u << (n * 4 + r / 32)));
            }
        }
        uint8_t scales[12] = {};
        for (int i = 0; i < 4; ++i) {
            scales[i] = (uint8_t) ((s[i] & 0xF) | ((s[8 + i] & 0xF) << 4));
            scales[4 + i] = (uint8_t) ((s[4 + i] & 0xF) | ((s[12 + i] & 0xF) << 4));
            scales[8 + i] = (uint8_t) (((s[i] >> 4) & 3) | (((s[4 + i] >> 4) & 3) << 2) |
                                      (((s[8 + i] >> 4) & 3) << 4) | (((s[12 + i] >> 4) & 3) << 6));
        }
        out.insert(out.end(), hmask, hmask + 32);
        out.insert(out.end(), qs, qs + 64);
        out.insert(out.end(), scales, scales + 12);
        put_u16_bytes(out, f16_bits_exact(d));
        float * r = ref.data() + base;
        for (int p = 0; p < 256; ++p) {
            r[p] = d * (float) (s[p / 16] - 32) * (float) v[p];
        }
        // NOTE: dequant form is dl * v with dl = d*(s-32); the product
        // above associates as (d*(s-32))*v in C++ left-to-right order.
    }
    return out;
}

std::vector<uint8_t> encode_q6k(int64_t elems, uint64_t seed, std::vector<float> & ref) {
    std::vector<uint8_t> out;
    ref.assign((size_t) elems, 0.0f);
    const float ds[] = {0.25f, 0.5f};
    for (int64_t base = 0; base < elems; base += 256) {
        const float d = pick_scale(seed, ds, 2);
        int8_t sc[16] = {};
        for (int j = 0; j < 16; ++j) sc[j] = (int8_t) ((int) (rng_u32(seed) % 33) - 16);
        int c[256] = {};
        for (int i = 0; i < 256; ++i) c[i] = -32 + (int) (rng_u32(seed) % 64);
        uint8_t ql[128] = {};
        uint8_t qh[64] = {};
        for (int g = 0; g < 2; ++g) {
            for (int l = 0; l < 32; ++l) {
                const int u1 = c[g * 128 + l] + 32;
                const int u2 = c[g * 128 + l + 32] + 32;
                const int u3 = c[g * 128 + l + 64] + 32;
                const int u4 = c[g * 128 + l + 96] + 32;
                ql[g * 64 + l] = (uint8_t) ((u1 & 0xF) | ((u3 & 0xF) << 4));
                ql[g * 64 + l + 32] = (uint8_t) ((u2 & 0xF) | ((u4 & 0xF) << 4));
                qh[g * 32 + l] = (uint8_t) (((u1 >> 4) & 3) | (((u2 >> 4) & 3) << 2) |
                                           (((u3 >> 4) & 3) << 4) | (((u4 >> 4) & 3) << 6));
            }
        }
        out.insert(out.end(), ql, ql + 128);
        out.insert(out.end(), qh, qh + 64);
        out.insert(out.end(), (const uint8_t *) sc, (const uint8_t *) sc + 16);
        put_u16_bytes(out, f16_bits_exact(d));
        float * r = ref.data() + base;
        for (int p = 0; p < 256; ++p) {
            const int g = p / 128;
            const int seg = ((p % 128) / 32);
            const int l = (p % 128) % 32;
            const int is = l / 16;
            r[p] = d * (float) sc[g * 8 + is + seg * 2] * (float) c[p];
        }
    }
    return out;
}

std::vector<uint8_t> encode_q8k(int64_t elems, uint64_t seed, std::vector<float> & ref) {
    std::vector<uint8_t> out;
    ref.assign((size_t) elems, 0.0f);
    for (int64_t base = 0; base < elems; base += 256) {
        const float d = 0.25f;
        int8_t q[256] = {};
        for (int i = 0; i < 256; ++i) q[i] = (int8_t) ((int) (rng_u32(seed) % 255) - 127);
        uint32_t dbits = 0;
        std::memcpy(&dbits, &d, 4);
        for (int i = 0; i < 4; ++i) out.push_back((uint8_t) ((dbits >> (8 * i)) & 0xff));
        out.insert(out.end(), (const uint8_t *) q, (const uint8_t *) q + 256);
        for (int g = 0; g < 16; ++g) {
            int sum = 0;
            for (int i = 0; i < 16; ++i) sum += q[g * 16 + i];
            const uint16_t su = (uint16_t) (int16_t) sum;
            out.push_back((uint8_t) (su & 0xff));
            out.push_back((uint8_t) ((su >> 8) & 0xff));
        }
        float * r = ref.data() + base;
        for (int i = 0; i < 256; ++i) r[i] = d * (float) q[i];
    }
    return out;
}

std::vector<uint8_t> encode_block(uint32_t code, int64_t elems, uint64_t seed, std::vector<float> & ref) {
    switch (code) {
        case 11: return encode_q3k(elems, seed, ref);
        case 12: return encode_q4k(elems, seed, ref);
        case 13: return encode_q5k(elems, seed, ref);
        case 14: return encode_q6k(elems, seed, ref);
        case 15: return encode_q8k(elems, seed, ref);
        default: return {};
    }
}

struct TypedTiny {
    std::vector<uint8_t> bytes;
    std::map<std::string, std::vector<float>> ref;      // dequantized reference weights
    std::map<std::string, std::vector<uint8_t>> payload; // exact wire payload per tensor
    std::map<std::string, uint32_t> codes;               // wire code per tensor
};

// Tiny qwen3 with n_embd=256 so every 2D tensor ne0 is a K-block
// multiple. The 2D tensors are always spec-encoded at encode_code
// (which fixes the reference floats); as_f32 writes those reference
// floats as an F32 file, otherwise the packed wire payloads are
// written. 1D norms stay F32 in both, as in publisher files.
TypedTiny build_typed_gguf(uint32_t encode_code, bool as_f32) {
    TypedTiny tf;
    const int64_t E = 256, V = TinySpec::n_vocab, FF = 256;
    const int64_t HD = 64, NH = 4, NHKV = 2;
    const int64_t GQA = HD * NHKV;
    struct TSpec {
        const char * name;
        std::vector<int64_t> dims;
        bool quantized;
    };
    const std::vector<TSpec> specs = {
        {"token_embd.weight", {E, V}, true},
        {"output_norm.weight", {E}, false},
        {"output.weight", {E, V}, true},
        {"blk.0.attn_norm.weight", {E}, false},
        {"blk.0.attn_q.weight", {E, HD * NH}, true},
        {"blk.0.attn_k.weight", {E, GQA}, true},
        {"blk.0.attn_v.weight", {E, GQA}, true},
        {"blk.0.attn_output.weight", {HD * NH, E}, true},
        {"blk.0.attn_k_norm.weight", {HD}, false},
        {"blk.0.attn_q_norm.weight", {HD}, false},
        {"blk.0.ffn_norm.weight", {E}, false},
        {"blk.0.ffn_gate.weight", {E, FF}, true},
        {"blk.0.ffn_down.weight", {FF, E}, true},
        {"blk.0.ffn_up.weight", {E, FF}, true},
    };
    auto hash_name = [](const std::string & n) {
        uint64_t h = 1469598103934665603ull;
        for (char c : n) h = (h ^ (uint8_t) c) * 1099511628211ull;
        return h;
    };
    for (const TSpec & sp : specs) {
        int64_t elems = 1;
        for (int64_t d : sp.dims) elems *= d;
        const std::string name = sp.name;
        if (sp.quantized) {
            std::vector<float> ref;
            std::vector<uint8_t> enc = encode_block(encode_code, elems,
                                                    hash_name(name) + 0x51ab, ref);
            tf.ref[name] = ref;
            if (as_f32) {
                tf.codes[name] = 0;
                tf.payload[name].reserve((size_t) elems * 4);
                for (float f : ref) put_f32(tf.payload[name], f);
            } else {
                tf.codes[name] = encode_code;
                tf.payload[name] = std::move(enc);
            }
        } else {
            float base = 1.0f;
            if (std::string(name).find("norm") == std::string::npos) base = 0.0f;
            XorShift rng{hash_name(name) + 0xabcd};
            auto & v = tf.ref[name];
            v.resize((size_t) elems);
            for (int64_t i = 0; i < elems; ++i) v[(size_t) i] = base + rng.next(0.01f);
            tf.codes[name] = 0;
            tf.payload[name].reserve((size_t) elems * 4);
            for (float f : v) put_f32(tf.payload[name], f);
        }
    }

    std::vector<uint8_t> & out = tf.bytes;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    put_u32(out, 3);
    put_u64(out, specs.size());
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
    kv_str(kv, "tokenizer.ggml.model", "llama");
    const std::string sp = "\xE2\x96\x81";
    std::vector<std::string> tok_texts = {"<unk>", "<s>", "</s>", sp + "hello", sp + "world",
                                          "hello", "!", sp + "foo"};
    std::vector<float> tok_scores = {0.0f, -1.0f, -1.0f, -2.0f, -2.1f, -3.0f, -3.0f, -2.5f};
    std::vector<int32_t> tok_types = {1, 4, 4, 3, 3, 3, 3, 3};
    {
        const char * hex = "0123456789ABCDEF";
        for (int b = 0; b < 256; ++b) {
            std::string tt = "<0x";
            tt += hex[(b >> 4) & 0xf];
            tt += hex[b & 0xf];
            tt += ">";
            tok_texts.push_back(tt);
            tok_scores.push_back(-20.0f);
            tok_types.push_back(6);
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
    put_u64(out, 23);
    out.insert(out.end(), kv.begin(), kv.end());

    auto align32 = [](uint64_t v) { return (v + 31) / 32 * 32; };
    std::vector<uint64_t> offsets;
    uint64_t offset = 0;
    for (const TSpec & sp : specs) {
        offset = align32(offset);
        offsets.push_back(offset);
        offset += tf.payload[sp.name].size();
    }
    for (size_t i = 0; i < specs.size(); ++i) {
        const TSpec & sp = specs[i];
        put_str(out, sp.name);
        put_u32(out, (uint32_t) sp.dims.size());
        for (int64_t d : sp.dims) put_u64(out, (uint64_t) d);
        put_u32(out, tf.codes[sp.name]);
        put_u64(out, offsets[i]);
    }
    while (out.size() % 32 != 0) out.push_back(0);
    uint64_t payload_at = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        while (payload_at < offsets[i]) {
            out.push_back(0);
            ++payload_at;
        }
        const auto & pl = tf.payload[specs[i].name];
        out.insert(out.end(), pl.begin(), pl.end());
        payload_at += pl.size();
    }
    return tf;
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

    // ---- KV completion: position-seam validation + RoPE-absolute replay ----
    // (KV slice: graphs carry no KV-cache inputs, so replay from position 0
    // is the decode mechanism; these cases pin its position semantics.)
    {
        auto * mem = fusion_mtmd_text_get_memory(ctx.get());
        auto run_at_offset = [&](int32_t off, bool incremental) {
            if (!incremental) {
                fusion_mtmd_text_batch_ext_ptr batch(fusion_mtmd_text_batch_ext_init(ctx.get()));
                for (size_t i = 0; i < toks.size(); ++i) {
                    const int32_t idx = fusion_mtmd_text_batch_ext_add_token(batch.get(), 0, toks[i]);
                    const fusion_mtmd_text_pos p = (fusion_mtmd_text_pos)(off + (int32_t)i);
                    const fusion_mtmd_text_pos pos[4] = {p, p, p, p};
                    fusion_mtmd_text_batch_ext_set_pos(batch.get(), idx, pos);
                    if (i + 1 == toks.size()) {
                        fusion_mtmd_text_batch_ext_set_output_logits(batch.get(), idx, true);
                    }
                }
                return fusion_mtmd_text_process(ctx.get(), FUSION_MTMD_TEXT_PROCESS_TYPE_DECODE, batch.get());
            }
            for (size_t i = 0; i < toks.size(); ++i) {
                fusion_mtmd_text_batch_ext_ptr batch(fusion_mtmd_text_batch_ext_init(ctx.get()));
                const int32_t idx = fusion_mtmd_text_batch_ext_add_token(batch.get(), 0, toks[i]);
                const fusion_mtmd_text_pos p = (fusion_mtmd_text_pos)(off + (int32_t)i);
                const fusion_mtmd_text_pos pos[4] = {p, p, p, p};
                fusion_mtmd_text_batch_ext_set_pos(batch.get(), idx, pos);
                if (i + 1 == toks.size()) {
                    fusion_mtmd_text_batch_ext_set_output_logits(batch.get(), idx, true);
                }
                if (fusion_mtmd_text_process(ctx.get(), FUSION_MTMD_TEXT_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                    return -1;
                }
            }
            return 0;
        };
        // Batched run at absolute offset 5 (RoPE must see positions 5..).
        CHECK(run_at_offset(5, false) == 0);
        const float * lg = fusion_mtmd_text_get_logits_ith(ctx.get(), -1);
        CHECK(lg != nullptr && all_finite(lg, NV));
        const std::vector<float> offset_logits(lg, lg + NV);
        // RoPE sensitivity: offset positions change the logits.
        CHECK(!bitwise_equal(offset_logits.data(), logits_first.data(), (size_t) NV));
        // Seam validation: re-processing the tail position without seq_rm
        // duplicates history silently in a replay cache -> must fail clean.
        {
            fusion_mtmd_text_batch_ext_ptr batch(fusion_mtmd_text_batch_ext_init(ctx.get()));
            const int32_t idx = fusion_mtmd_text_batch_ext_add_token(batch.get(), 0, toks[0]);
            const fusion_mtmd_text_pos p = (fusion_mtmd_text_pos)(5 + ntok - 1);
            const fusion_mtmd_text_pos pos[4] = {p, p, p, p};
            fusion_mtmd_text_batch_ext_set_pos(batch.get(), idx, pos);
            CHECK(fusion_mtmd_text_process(ctx.get(), FUSION_MTMD_TEXT_PROCESS_TYPE_DECODE, batch.get()) == -1);
            CHECK(fusion_mtmd_text_memory_seq_pos_max(mem, 0) == 5 + ntok - 1); // unchanged
        }
        // Incremental replay at the same absolute offset == batched, bitwise.
        CHECK(fusion_mtmd_text_memory_seq_rm(mem, 0, 0, -1));
        CHECK(run_at_offset(5, true) == 0);
        lg = fusion_mtmd_text_get_logits_ith(ctx.get(), -1);
        CHECK(lg != nullptr && bitwise_equal(lg, offset_logits.data(), (size_t) NV));

        // Multi-seq isolation: interleave seq 0 (toks) and seq 1 (reversed)
        // single-token steps; seq 0 result must match its solo replay.
        CHECK(fusion_mtmd_text_memory_seq_rm(mem, 0, 0, -1));
        CHECK(fusion_mtmd_text_memory_seq_rm(mem, 1, 0, -1));
        const std::vector<fusion_mtmd_text_token> toks_rev(toks.rbegin(), toks.rend());
        std::vector<float> iso_logits;
        for (size_t i = 0; i < toks.size(); ++i) {
            for (int s = 0; s < 2; ++s) {
                fusion_mtmd_text_batch_ext_ptr batch(fusion_mtmd_text_batch_ext_init(ctx.get()));
                const fusion_mtmd_text_token tk = s == 0 ? toks[i] : toks_rev[i];
                const int32_t idx = fusion_mtmd_text_batch_ext_add_token(batch.get(), s, tk);
                const fusion_mtmd_text_pos p = (fusion_mtmd_text_pos)i;
                const fusion_mtmd_text_pos pos[4] = {p, p, p, p};
                fusion_mtmd_text_batch_ext_set_pos(batch.get(), idx, pos);
                if (s == 0 && i + 1 == toks.size()) {
                    fusion_mtmd_text_batch_ext_set_output_logits(batch.get(), idx, true);
                }
                CHECK(fusion_mtmd_text_process(ctx.get(), FUSION_MTMD_TEXT_PROCESS_TYPE_DECODE, batch.get()) == 0);
                if (s == 0 && i + 1 == toks.size()) {
                    // Capture seq 0's row now: later seq-1 steps overwrite
                    // the context's last-batch outputs by design.
                    const float * l0 = fusion_mtmd_text_get_logits_ith(ctx.get(), -1);
                    CHECK(l0 != nullptr);
                    if (l0) iso_logits.assign(l0, l0 + NV);
                }
            }
        }
        CHECK(iso_logits.size() == (size_t) NV &&
              bitwise_equal(iso_logits.data(), logits_first.data(), (size_t) NV)); // no cross-talk from seq 1
        CHECK(fusion_mtmd_text_memory_seq_rm(mem, 0, 0, -1));
        CHECK(fusion_mtmd_text_memory_seq_rm(mem, 1, 0, -1));
    }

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

    // ---- dequantize-on-load: quantized tiny models (K-block types) ----
    // Shared decoder vs pinned tensor-core kernels (all block types),
    // then end-to-end: quantized GGUF logits must be BITWISE identical
    // to the F32-reference GGUF carrying the exact dequantized floats.
    check_shared_vs_tensor_core();
    for (uint32_t code : {12u, 13u, 11u, 14u, 15u}) {
        const TypedTiny qtf = build_typed_gguf(code, false);
        const TypedTiny rtf = build_typed_gguf(code, true);
        CHECK(qtf.ref == rtf.ref);
        const auto qpath = dir / ("fusion_mtmd_text_glue_tiny_q" + std::to_string(code) + ".gguf");
        const auto rpath = dir / ("fusion_mtmd_text_glue_tiny_r" + std::to_string(code) + ".gguf");
        CHECK(write_file(qpath, qtf.bytes));
        CHECK(write_file(rpath, rtf.bytes));
        fusion_mtmd_text_model_ptr qmodel(fusion_mtmd_text_model_load_from_file(qpath.string().c_str(),
                                                                                fusion_mtmd_text_model_default_params()));
        fusion_mtmd_text_model_ptr rmodel(fusion_mtmd_text_model_load_from_file(rpath.string().c_str(),
                                                                                fusion_mtmd_text_model_default_params()));
        CHECK(qmodel != nullptr);
        CHECK(rmodel != nullptr);
        if (qmodel && rmodel) {
            // token embedding rows are the exact dequantized values
            std::vector<float> qrows(256);
            const fusion_mtmd_text_token t3 = 3;
            CHECK(fusion_mtmd_text_model_get_tok_embd_rows(qmodel.get(), &t3, 1, qrows.data()) == 256);
            const auto & expect_rows = qtf.ref.at("token_embd.weight");
            CHECK(std::memcmp(qrows.data(), expect_rows.data() + 3 * 256, 256 * sizeof(float)) == 0);
            fusion_mtmd_text_context_ptr qctx(fusion_mtmd_text_init_from_model(qmodel.get(), cparams));
            fusion_mtmd_text_context_ptr rctx(fusion_mtmd_text_init_from_model(rmodel.get(), cparams));
            CHECK(qctx != nullptr && rctx != nullptr);
            CHECK(run_tokens(qctx.get(), toks, true) == 0);
            CHECK(run_tokens(rctx.get(), toks, true) == 0);
            const float * ql = fusion_mtmd_text_get_logits_ith(qctx.get(), -1);
            const float * rl = fusion_mtmd_text_get_logits_ith(rctx.get(), -1);
            CHECK(ql != nullptr && rl != nullptr);
            if (ql && rl) {
                const bool same = bitwise_equal(ql, rl, NV);
                if (!same) {
                    std::printf("wire code %u (%s): quantized logits differ from F32 reference\n", code,
                                quant::wire_tensor_type_name(code));
                }
                CHECK(same); // exact dequant arithmetic, bitwise
            }
            const float * qe = fusion_mtmd_text_get_embeddings_ith(qctx.get(), -1);
            const float * re = fusion_mtmd_text_get_embeddings_ith(rctx.get(), -1);
            CHECK(qe != nullptr && re != nullptr && bitwise_equal(qe, re, 256));
            // init_from_user over the quantized GGUF (Q4_K): callback
            // fills packed wire bytes; glue dequantizes on load.
            if (code == 12) {
                quant_tensor_context * qmeta = nullptr;
                gguf_init_params qgp{true, &qmeta};
                gguf_context * qg = gguf_init_from_file(qpath.string().c_str(), qgp);
                CHECK(qg != nullptr);
                if (qg) {
                    auto qcb = [](quant_tensor_tensor * t, void * ud) {
                        auto * holder = static_cast<const TypedTiny *>(ud);
                        const std::string tname = t->name;
                        auto it = holder->payload.find(tname);
                        if (it == holder->payload.end()) {
                            throw std::runtime_error("test callback: unknown quantized tensor");
                        }
                        if (it->second.size() != (size_t) quant_tensor_nbytes(t)) {
                            throw std::runtime_error("test callback: payload size mismatch");
                        }
                        if (!it->second.empty()) {
                            quant_tensor_backend_tensor_set(t, it->second.data(), 0, quant_tensor_nbytes(t));
                        }
                    };
                    fusion_mtmd_text_model_ptr umodel(fusion_mtmd_text_model_init_from_user(
                        qg, qcb, const_cast<TypedTiny *>(&qtf), fusion_mtmd_text_model_default_params()));
                    CHECK(umodel != nullptr);
                    if (umodel) {
                        fusion_mtmd_text_context_ptr uctx(fusion_mtmd_text_init_from_model(umodel.get(), cparams));
                        CHECK(uctx != nullptr);
                        CHECK(run_tokens(uctx.get(), toks, true) == 0);
                        const float * ul = fusion_mtmd_text_get_logits_ith(uctx.get(), -1);
                        CHECK(ul != nullptr && ql != nullptr && bitwise_equal(ul, ql, NV));
                    }
                }
                gguf_free(qg);
                if (qmeta) quant_tensor_free(qmeta);
            }
        }
        std::printf("quantized tiny wire code %u (%s): checked\n", code, quant::wire_tensor_type_name(code));
        {
            std::error_code ec;
            std::filesystem::remove(qpath, ec);
            std::filesystem::remove(rpath, ec);
        }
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
