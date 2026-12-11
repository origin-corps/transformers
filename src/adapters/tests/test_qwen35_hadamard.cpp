// ============================================================================
// test_qwen35_hadamard.cpp - Hadamard fold/unfold round-trip + Qwen35Engine
// streaming un-rotate equivalence on a synthetic tiny qwen35 blk.* model.
//
// Two independent checks (no shared implementation with the code under test
// where it matters):
//   1. Bridge: load_gguf(hadamard_unrotate=true) on a folded synthetic GGUF
//      recovers the primal weights; unrotate=false does not.
//   2. Engine: Qwen35Engine on the folded GGUF (prism.hadamard.* present)
//      produces the SAME logits/hidden as on the primal GGUF (no metadata),
//      proving the in-stream FWHT+signs+GDN-perm un-rotation in gemm/embed.
//
// The fold reference here is an independent dense Sylvester-matrix
// implementation (bridge/engine use FWHT + explicit permutations).
// Fold contract (inverse of the bridge unfold: v = perm(s . H v')):
//   v' = H ( s . perm^{-1}(v) )   per row, per B-block; H symmetric orthogonal.
// ============================================================================
#include "adapters/gguf_bridge.h"
#include "quant/qwen35_engine.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include <fstream>

static int g_fail = 0;
#define CHECK(cond, msg) do { if(!(cond)){ std::printf("FAIL: %s\n", msg); g_fail++; } else { std::printf("PASS: %s\n", msg); } } while(0)

// ---------------- tiny GGUF v3 writer (F32 tensors + KV) -------------------
static void put_u32(std::ofstream& o, uint32_t v) { o.write((const char*)&v, 4); }
static void put_u64(std::ofstream& o, uint64_t v) { o.write((const char*)&v, 8); }
static void put_i32(std::ofstream& o, int32_t v) { o.write((const char*)&v, 4); }
static void put_str(std::ofstream& o, const std::string& s) {
    put_u64(o, (uint64_t)s.size()); o.write(s.data(), (std::streamsize)s.size());
}
static void kv_str(std::ofstream& o, const std::string& k, const std::string& v) {
    put_str(o, k); put_u32(o, 8); put_str(o, v);
}
static void kv_u32(std::ofstream& o, const std::string& k, uint32_t v) {
    put_str(o, k); put_u32(o, 4); put_u32(o, v);
}
static void kv_f32(std::ofstream& o, const std::string& k, float v) {
    put_str(o, k); put_u32(o, 6); o.write((const char*)&v, 4);
}
static void kv_bool(std::ofstream& o, const std::string& k, bool v) {
    put_str(o, k); put_u32(o, 7); uint8_t b = v ? 1 : 0; o.write((const char*)&b, 1);
}
static void kv_arr_str(std::ofstream& o, const std::string& k, const std::vector<std::string>& vs) {
    put_str(o, k); put_u32(o, 9); put_u32(o, 8); put_u64(o, (uint64_t)vs.size());
    for (auto& s : vs) put_str(o, s);
}
static void kv_arr_i32(std::ofstream& o, const std::string& k, const std::vector<int32_t>& vs) {
    put_str(o, k); put_u32(o, 9); put_u32(o, 5); put_u64(o, (uint64_t)vs.size());
    for (int32_t v : vs) put_i32(o, v);
}

struct TInfo { std::string name; std::vector<uint64_t> dims; std::vector<float> data; };

// ---------------- independent fold reference -------------------------------
static const uint32_t kB = 32;
static float dense_H(uint32_t r, uint32_t c, uint32_t n) {
    uint32_t p = r & c;
    p ^= p >> 16; p ^= p >> 8; p ^= p >> 4; p ^= p >> 2; p ^= p >> 1;
    return (p & 1u) ? -(1.0f / std::sqrt((float)n)) : (1.0f / std::sqrt((float)n));
}
// tiled [hd,nk,rep] -> grouped [hd,rep,nk] (writes out; in may alias via tmp)
static void perm_tiled_to_grouped(const float* in, float* out, int64_t n, int64_t hd, int64_t nk, int64_t rep) {
    std::vector<float> tmp(in, in + n);
    for (int64_t a = 0; a < hd; ++a)
        for (int64_t b = 0; b < nk; ++b)
            for (int64_t c = 0; c < rep; ++c)
                out[(size_t)(a * rep * nk + c * nk + b)] = tmp[(size_t)(a * nk * rep + b * rep + c)];
}
// fold one row: v' = H_blocks( signs . perm^{-1}(v) ); perm only for ssm_out
static void fold_row_ref(const float* v, float* out, int64_t in_dim,
                         const std::vector<int32_t>& signs, bool ssm_out) {
    std::vector<float> w((size_t)in_dim);
    if (ssm_out) {
        // tiny-model geometry: n_v=4, n_k=2, in=32 -> hd=8, rep=2
        perm_tiled_to_grouped(v, w.data(), in_dim, in_dim / 4, 2, 2);
    } else {
        std::memcpy(w.data(), v, (size_t)in_dim * sizeof(float));
    }
    for (int64_t i = 0; i < in_dim; ++i) w[(size_t)i] *= (float)signs[(size_t)i];
    for (int64_t base = 0; base < in_dim; base += kB) {
        for (uint32_t r = 0; r < kB; ++r) {
            float acc = 0.0f;
            for (uint32_t c = 0; c < kB; ++c) acc += dense_H(r, c, kB) * w[(size_t)(base + c)];
            out[(size_t)(base + r)] = acc;
        }
    }
}

int main() {
    std::printf("=== test_qwen35_hadamard ===\n");
    // ---------------- tiny qwen35 geometry ----------------
    const int64_t HID = 256, FFN = 512, VOCAB = 32;
    const int64_t NH = 4, NKV = 1, HD = 64, RD = 32;          // full attn (L3)
    const int64_t NK = 2, NV = 4, HK = 8, HV = 8;              // GDN
    const int64_t INNER = NV * HV, CONVDIM = 2 * NK * HK + INNER;  // 32, 64
    auto signs_for = [](int64_t width) {
        std::vector<int32_t> s; s.reserve((size_t)width);
        for (int64_t i = 0; i < width; ++i) s.push_back(((i * 7 + width) % 3 == 0) ? -1 : 1);
        return s;
    };
    std::unordered_map<int64_t, std::vector<int32_t>> sign_map{
        {32, signs_for(32)}, {256, signs_for(256)}, {512, signs_for(512)}};

    std::vector<TInfo> ts;
    uint32_t lcg = 0x1234567u;
    auto rnd = [&]() { lcg = lcg * 1664525u + 1013904223u; return ((lcg >> 8) & 0xFFFFFF) / 16777216.0f * 0.8f - 0.4f; };
    auto add = [&](const std::string& n, std::vector<uint64_t> dims, bool ones = false, float fill = 0.0f) {
        uint64_t numel = 1; for (auto d : dims) numel *= d;
        TInfo t; t.name = n; t.dims = std::move(dims); t.data.resize((size_t)numel);
        for (uint64_t i = 0; i < numel; ++i) t.data[(size_t)i] = ones ? 1.0f : (fill != 0.0f ? fill : rnd());
        ts.push_back(std::move(t));
    };
    add("token_embd.weight", {(uint64_t)HID, (uint64_t)VOCAB});
    add("output.weight", {(uint64_t)HID, (uint64_t)VOCAB});
    add("output_norm.weight", {(uint64_t)HID}, true);
    for (int L = 0; L < 4; ++L) {
        std::string p = "blk." + std::to_string(L) + ".";
        add(p + "attn_norm.weight", {(uint64_t)HID}, true);
        add(p + "post_attention_norm.weight", {(uint64_t)HID}, true);
        add(p + "ffn_gate.weight", {(uint64_t)HID, (uint64_t)FFN});
        add(p + "ffn_up.weight", {(uint64_t)HID, (uint64_t)FFN});
        add(p + "ffn_down.weight", {(uint64_t)FFN, (uint64_t)HID});
        if (L == 3) {
            add(p + "attn_q.weight", {(uint64_t)HID, (uint64_t)(2 * NH * HD)});
            add(p + "attn_k.weight", {(uint64_t)HID, (uint64_t)(NKV * HD)});
            add(p + "attn_v.weight", {(uint64_t)HID, (uint64_t)(NKV * HD)});
            add(p + "attn_output.weight", {(uint64_t)(NH * HD), (uint64_t)HID});
            add(p + "attn_q_norm.weight", {(uint64_t)HD}, true);
            add(p + "attn_k_norm.weight", {(uint64_t)HD}, true);
        } else {
            add(p + "attn_qkv.weight", {(uint64_t)HID, (uint64_t)CONVDIM});
            add(p + "attn_gate.weight", {(uint64_t)HID, (uint64_t)INNER});
            add(p + "ssm_alpha.weight", {(uint64_t)HID, (uint64_t)NV});
            add(p + "ssm_beta.weight", {(uint64_t)HID, (uint64_t)NV});
            add(p + "ssm_out.weight", {(uint64_t)INNER, (uint64_t)HID});
            add(p + "ssm_a", {(uint64_t)NV}, false, -0.3f);
            add(p + "ssm_dt.bias", {(uint64_t)NV}, false, 0.01f);
            add(p + "ssm_norm.weight", {(uint64_t)HV}, true);
            add(p + "ssm_conv1d.weight", {4, (uint64_t)CONVDIM});
        }
    }
    // fold / inverse name sets (in-dims 256/512/32 all divisible by B=32)
    std::vector<std::string> fold_names;
    for (auto& t : ts) {
        const std::string& n = t.name;
        if (n == "token_embd.weight" || t.dims.size() != 2) continue;
        // mirror the real model: Q2_0 matmul weights only (ssm_alpha/beta,
        // norms, conv1d stay F32 unfolded).
        const bool fold = n == "output.weight" ||
            n.find(".ffn_gate.") != std::string::npos || n.find(".ffn_up.") != std::string::npos ||
            n.find(".ffn_down.") != std::string::npos || n.find(".attn_qkv.") != std::string::npos ||
            n.find(".attn_gate.") != std::string::npos || n.find(".ssm_out.") != std::string::npos ||
            n.find(".attn_q.") != std::string::npos || n.find(".attn_k.") != std::string::npos ||
            n.find(".attn_v.") != std::string::npos || n.find(".attn_output.") != std::string::npos;
        if (fold) fold_names.push_back(n);
    }
    // folded copies
    std::vector<TInfo> folded = ts;
    for (auto& t : folded) {
        bool is_fold = false, is_ssm = false;
        for (auto& fn : fold_names) if (fn == t.name) { is_fold = true; break; }
        bool is_inv = (t.name == "token_embd.weight");
        is_ssm = t.name.find(".ssm_out.") != std::string::npos;
        if (!is_fold && !is_inv) continue;
        const int64_t in_dim = (int64_t)t.dims[0];
        const int64_t rows = (int64_t)(t.data.size() / (size_t)in_dim);
        std::vector<float> out = t.data;
        for (int64_t r = 0; r < rows; ++r)
            fold_row_ref(&t.data[(size_t)r * in_dim], &out[(size_t)r * in_dim], in_dim,
                         sign_map[in_dim], is_fold && is_ssm);
        t.data = std::move(out);
    }

    auto write_gguf2 = [&](const std::string& path, const std::vector<TInfo>& tensors, bool with_prism) {
        const int kv_count = 18 + (with_prism ? 11 : 0);
        std::ofstream o(path, std::ios::binary);
        if (!o) return false;
        o.write("GGUF", 4); put_u32(o, 3); put_u64(o, (uint64_t)tensors.size()); put_u64(o, (uint64_t)kv_count);
        kv_str(o, "general.architecture", "qwen35");
        kv_u32(o, "qwen35.embedding_length", (uint32_t)HID);
        kv_u32(o, "qwen35.feed_forward_length", (uint32_t)FFN);
        kv_u32(o, "qwen35.block_count", 4);
        kv_u32(o, "qwen35.full_attention_interval", 4);
        kv_u32(o, "qwen35.attention.head_count", (uint32_t)NH);
        kv_u32(o, "qwen35.attention.head_count_kv", (uint32_t)NKV);
        kv_u32(o, "qwen35.attention.key_length", (uint32_t)HD);
        kv_u32(o, "qwen35.attention.value_length", (uint32_t)HD);
        kv_u32(o, "qwen35.rope.dimension_count", (uint32_t)RD);
        kv_f32(o, "qwen35.rope.freq_base", 1e7f);
        kv_f32(o, "qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
        kv_u32(o, "qwen35.ssm.conv_kernel", 4);
        kv_u32(o, "qwen35.ssm.state_size", (uint32_t)HK);
        kv_u32(o, "qwen35.ssm.group_count", (uint32_t)NK);
        kv_u32(o, "qwen35.ssm.time_step_rank", (uint32_t)NV);
        kv_u32(o, "qwen35.ssm.inner_size", (uint32_t)INNER);
        kv_u32(o, "general.alignment", 32);
        if (with_prism) {
            kv_u32(o, "prism.hadamard.version", 1);
            kv_u32(o, "prism.hadamard.block_size", kB);
            kv_str(o, "prism.hadamard.transform", "normalized-sylvester-walsh-hadamard");
            kv_str(o, "prism.hadamard.axis", "input-last-dimension");
            kv_str(o, "prism.hadamard.sign_mode", "explicit");
            kv_bool(o, "prism.hadamard.tied_output", false);
            kv_bool(o, "prism.hadamard.gdn_v_grouped", true);
            kv_arr_str(o, "prism.hadamard.weight_names", fold_names);
            kv_arr_str(o, "prism.hadamard.inverse_weight_names", {"token_embd.weight"});
            kv_arr_i32(o, "prism.hadamard.sign_widths", {32, 256, 512});
            std::vector<int32_t> values;
            for (int64_t w : {32, 256, 512}) for (int32_t s : sign_map[w]) values.push_back(s);
            kv_arr_i32(o, "prism.hadamard.sign_values", values);
        }
        std::vector<uint64_t> offs; uint64_t off = 0;
        for (auto& t : tensors) {
            put_str(o, t.name); put_u32(o, (uint32_t)t.dims.size());
            for (auto d : t.dims) put_u64(o, d);
            put_u32(o, 0); put_u64(o, off);
            offs.push_back(off);
            off += (uint64_t)t.data.size() * 4;
        }
        std::streamoff pos = o.tellp();
        uint64_t pad = (32 - ((uint64_t)pos % 32)) % 32;
        for (uint64_t i = 0; i < pad; ++i) o.put(0);
        for (size_t i = 0; i < tensors.size(); ++i) {
            o.write((const char*)tensors[i].data.data(), (std::streamsize)(tensors[i].data.size() * 4));
        }
        o.flush();
        return (bool)o;
    };

    const std::string path_primal = "test_had_primal.gguf";
    const std::string path_folded = "test_had_folded.gguf";
    CHECK(write_gguf2(path_primal, ts, false), "write primal tiny GGUF");
    CHECK(write_gguf2(path_folded, folded, true), "write folded tiny GGUF (prism meta)");

    // ---- 1. bridge round-trip ----
    {
        auto hi = quant::adapters::read_gguf_hadamard_info(path_folded);
        CHECK(hi.present && hi.block_size == kB && hi.weight_names.size() == fold_names.size() &&
              hi.inverse_weight_names.size() == 1 && hi.sign_values.size() == 32 + 256 + 512,
              "bridge reads prism.hadamard metadata");
        auto un = quant::adapters::load_gguf(path_folded, false, true);
        auto raw = quant::adapters::load_gguf(path_folded, false, false);
        auto find_t = [](const std::vector<quant::adapters::AdapterTensor>& v, const std::string& n) ->
            const quant::adapters::AdapterTensor* {
            for (auto& t : v) if (t.name == n) return &t; return nullptr;
        };
        const quant::adapters::AdapterTensor* pu = find_t(un, "blk.0.ssm_out.weight");
        const quant::adapters::AdapterTensor* pr = find_t(raw, "blk.0.ssm_out.weight");
        const quant::adapters::AdapterTensor* pe = find_t(un, "token_embd.weight");
        bool ok_u = pu && pr && pe;
        float md_u = 1e30f, md_r = 0.0f, md_e = 1e30f;
        if (ok_u) {
            // primal ssm_out from ts
            const TInfo* pt = nullptr; for (auto& t : ts) if (t.name == "blk.0.ssm_out.weight") pt = &t;
            const TInfo* et = nullptr; for (auto& t : ts) if (t.name == "token_embd.weight") et = &t;
            md_u = 0; for (size_t i = 0; i < pt->data.size(); ++i) md_u = std::max(md_u, std::fabs(pu->data[i] - pt->data[i]));
            md_r = 0; for (size_t i = 0; i < pt->data.size(); ++i) md_r = std::max(md_r, std::fabs(pr->data[i] - pt->data[i]));
            md_e = 0; for (size_t i = 0; i < et->data.size(); ++i) md_e = std::max(md_e, std::fabs(pe->data[i] - et->data[i]));
        }
        std::printf("  bridge ssm_out maxdiff unrot=%.2e raw=%.2e emb_unrot=%.2e\n", md_u, md_r, md_e);
        CHECK(ok_u && md_u < 1e-5f, "bridge un-rotate recovers primal ssm_out (FWHT+signs+perm)");
        CHECK(ok_u && md_e < 1e-5f, "bridge un-rotate recovers primal token_embd (inverse kind)");
        CHECK(ok_u && md_r > 1e-3f, "bridge without un-rotate differs (fold is real)");
    }

    // ---- 2. engine equivalence ----
    {
        quant::Qwen35Engine ea, eb;
        bool la = ea.load(path_folded);
        bool lb = eb.load(path_primal);
        CHECK(la, "engine loads folded GGUF");
        CHECK(lb, "engine loads primal GGUF");
        if (la && lb) {
            std::vector<int> ids{3, 17, 5};
            eb.prefill(ids);
            ea.prefill(ids);
            float md_log = 0, md_h = 0;
            for (int i = 0; i < eb.vocab(); ++i) md_log = std::max(md_log, std::fabs(ea.logits()[i] - eb.logits()[i]));
            for (int i = 0; i < eb.hid(); ++i) md_h = std::max(md_h, std::fabs(ea.last_h()[i] - eb.last_h()[i]));
            std::printf("  engine folded-vs-primal max|dlogits|=%.3e max|dh|=%.3e vocab=%d hid=%d\n",
                        md_log, md_h, eb.vocab(), eb.hid());
            CHECK(md_h < 1e-4f, "engine hidden state: folded == primal (streaming un-rotate)");
            CHECK(md_log < 1e-4f, "engine logits: folded == primal (streaming un-rotate)");
            int sa = ea.sample(0.0f, 1), sb = eb.sample(0.0f, 1);
            CHECK(sa == sb, "engine argmax: folded == primal");
        }
    }

    std::remove(path_primal.c_str());
    std::remove(path_folded.c_str());
    std::printf(g_fail == 0 ? "ALL TESTS PASSED\n" : "FAILURES: %d\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
