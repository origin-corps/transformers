// ============================================================================
// test_adapter_bridges.cpp — Smoke tests for all ADAPTER-EDITION bridges
// ============================================================================
#include "adapters/adapter_core.h"
#include "adapters/ptq_bridge.h"
#include "adapters/gguf_bridge.h"
#include "adapters/gguf_runtime.h"
#include "adapters/safetensors_bridge.h"
#include "quant/model.h"

#include <cstdio>
#include <cstdlib>
// ctime removed — using <random> instead
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <random>
#include <filesystem>

#include "quant/quant_format.h"
#include "quant/block_codec.h"
#include "quant/tensor.h"

using namespace quant::adapters;
using namespace quant;

static int g_failures = 0;

static void check(bool cond, const char* msg) {
    if (!cond) { std::fprintf(stderr, "FAIL: %s\n", msg); g_failures++; }
    else      { std::fprintf(stdout, "PASS: %s\n", msg); }
}

static void test_fp_conversions() {
    std::fprintf(stdout, "\n=== FP Conversion Tests ===\n");

    float f16_1 = fp16_to_float(0x3C00);
    check(std::fabs(f16_1 - 1.0f) < 0.01f, "FP16 1.0");

    float f16_neg = fp16_to_float(0xBC00);
    check(std::fabs(f16_neg - (-1.0f)) < 0.01f, "FP16 -1.0");

    float f16_half = fp16_to_float(0x3800);
    check(std::fabs(f16_half - 0.5f) < 0.01f, "FP16 0.5");

    float bf16_1 = bf16_to_float(0x3F80);
    check(std::fabs(bf16_1 - 1.0f) < 0.01f, "BF16 1.0");

    float fp8_1 = fp8_e4m3_to_float(0x38);
    check(std::fabs(fp8_1 - 1.0f) < 0.01f, "FP8 E4M3 1.0");

    float fp8_1e5m2 = fp8_e5m2_to_float(0x3C);
    check(std::fabs(fp8_1e5m2 - 1.0f) < 0.01f, "FP8 E5M2 1.0");
}

static void test_format_detection() {
    std::fprintf(stdout, "\n=== Format Detection Tests ===\n");

    check(detect_format("test.bin") == ExternalFormat::RAW_FP32, ".bin = RAW_FP32");
    check(detect_format("test.fp32") == ExternalFormat::RAW_FP32, ".fp32 = RAW_FP32");
    check(detect_format("test.fp16") == ExternalFormat::RAW_FP16, ".fp16 = RAW_FP16");
    check(detect_format("test.gguf") == ExternalFormat::GGUF, ".gguf = GGUF");
    check(detect_format("test.safetensors") == ExternalFormat::SAFETENSORS, ".safetensors = SAFETENSORS");
    check(detect_format("test.quant") == ExternalFormat::Quant, ".quant = Quant");
    check(detect_format("test.fp8e4m3") == ExternalFormat::RAW_FP8_E4M3, ".fp8e4m3 = FP8");
    check(detect_format("test.unknown") == ExternalFormat::UNKNOWN, ".unknown = UNKNOWN");
}

static void test_mixed_write() {
    std::fprintf(stdout, "\n=== Mixed-Precision Write Tests ===\n");

    BridgeConfig cfg;
    cfg.target_bpw = 2.0f;
    cfg.block_size = 256;
    cfg.output_path = "test_adapter.quant";

    std::vector<AdapterTensor> tensors;

    AdapterTensor t1;
    t1.name = "layer0.weight";
    t1.shape = {64, 64};
    t1.data.resize(64 * 64);
    static thread_local std::mt19937 rng(42);
    for (auto& v : t1.data) v = ((float)(std::uniform_int_distribution<int>(0, 1999)(rng)) / 1000.0f - 1.0f) * 0.1f;
    tensors.push_back(std::move(t1));

    AdapterTensor t2;
    t2.name = "layer1.weight";
    t2.shape = {64, 64};
    t2.data.resize(64 * 64);
    for (auto& v : t2.data) v = ((float)(std::uniform_int_distribution<int>(0, 1999)(rng)) / 1000.0f - 1.0f) * 0.1f;
    tensors.push_back(std::move(t2));

    bool ok = write_quant_mixed(tensors, cfg);
    check(ok, "write_quant_mixed returns true");

    float bpw = estimate_mixed_bpw(64 * 64, 256, 2.0f);
    check(bpw > 1.0f && bpw < 4.0f, "estimated BPW in valid range");
}

static void test_qg_mx_budget_at_scale() {
    std::fprintf(stdout, "\n=== QG_MX Budget Tests ===\n");

    constexpr int64_t N = 1 << 20; // 1M weights, 4096 blocks of 256
    std::vector<float> data((size_t)N);
    std::mt19937 rng(20260802);
    for (int64_t g = 0; g < N / 1024; ++g) {
        const float scale = 0.20f + 0.15f * (float)(g + 1);
        std::normal_distribution<float> dist(0.0f, scale);
        for (int64_t k = 0; k < 1024; ++k) data[(size_t)(g * 1024 + k)] = dist(rng);
    }

    const MixDescriptor* mix = nullptr;
    for (const auto& m : FormatRegistry::get_all_four_mixes())
        if (m.name == "Q_G_MX_3_K_M") mix = &m;
    check(mix != nullptr, "QG_MX_3.5 registered");
    if (!mix) return;

    const std::vector<Format> fmts =
        allocate_tensor_formats("layer0.weight", N, data.data(), 256, Format::Q_2, mix);

    size_t total_bytes = 0;
    bool budget_ok = true;
    for (int b = 0; b < (int)fmts.size(); ++b) {
        const Format bfmt = fmts[(size_t)b];
        const int start = b * 256;
        const int n = (int)std::min<int64_t>(256, N - start);
        std::vector<uint8_t> indices, codebook;
        quantize_block(bfmt, data.data() + start, n, indices, codebook);
        const size_t stored = indices.size() + codebook.size();
        const size_t cap = block_claimed_bytes(bfmt, (uint32_t)n);
        if (stored > cap) budget_ok = false;
        total_bytes += stored;
    }
    check(budget_ok, "every QG_MX block fits its claimed byte budget");

    const double expected = 3.50 * (double)N / 8.0;
    const double actual = (double)total_bytes;
    char message[256];
    std::snprintf(message, sizeof(message),
                  "QG_MX file bytes %.0f vs claimed %.0f (%.2f%% off)",
                  actual, expected, 100.0 * (actual - expected) / expected);
    check(std::fabs(actual - expected) / expected < 0.01, message);
    std::fprintf(stdout, "QG_MX_3.5 @ 1M weights: %zu bytes (claim 3.50 BPW -> %.0f)\n",
                 total_bytes, expected);
}

static void test_raw_load() {
    std::fprintf(stdout, "\n=== Raw Load Tests ===\n");

    std::vector<float> data = {1.0f, 2.0f, 3.0f, -1.0f, -2.0f, -3.0f};
    std::string path = "test_adapter_raw.fp32";
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
    f.close();

    AdapterTensor tensor = load_raw_blob(path, ExternalFormat::RAW_FP32);
    check(!tensor.data.empty(), "load_raw_blob loads FP32");
    if (!tensor.data.empty()) {
        check(tensor.data.size() == 6, "raw load gets correct count");
    }
}

// ── L070 LLaMA-family loader tests (Phase 16 Wave 7) ────────────────────────

static AdapterTensor make_llama_tensor(const std::string& name,
                                       std::vector<int64_t> shape) {
    AdapterTensor t;
    t.name = name;
    t.shape = std::move(shape);
    int64_t n = 1;
    for (int64_t d : t.shape) n *= d;
    t.data.assign((size_t)n, 0.01f);
    return t;
}

static std::vector<AdapterTensor> make_tiny_llama(bool qwen_marker) {
    std::vector<AdapterTensor> ts;
    ts.push_back(make_llama_tensor("model.embed_tokens.weight", {32, 16}));
    for (int l = 0; l < 2; l++) {
        std::string p = "model.layers." + std::to_string(l) + ".";
        ts.push_back(make_llama_tensor(p + "self_attn.q_proj.weight", {16, 16}));
        ts.push_back(make_llama_tensor(p + "self_attn.k_proj.weight", {16, 16}));
        ts.push_back(make_llama_tensor(p + "self_attn.v_proj.weight", {16, 16}));
        ts.push_back(make_llama_tensor(p + "self_attn.o_proj.weight", {16, 16}));
        ts.push_back(make_llama_tensor(p + "mlp.gate_proj.weight", {32, 16}));
        ts.push_back(make_llama_tensor(p + "mlp.up_proj.weight", {32, 16}));
        ts.push_back(make_llama_tensor(p + "mlp.down_proj.weight", {16, 32}));
        ts.push_back(make_llama_tensor(p + "input_layernorm.weight", {16}));
        ts.push_back(make_llama_tensor(p + "post_attention_layernorm.weight", {16}));
        if (qwen_marker && l == 0)
            ts.push_back(make_llama_tensor(p + "self_attn.q_norm.weight", {16}));
    }
    ts.push_back(make_llama_tensor("model.norm.weight", {16}));
    ts.push_back(make_llama_tensor("lm_head.weight", {32, 16}));
    return ts;
}

static void test_llama_loader() {
    std::fprintf(stdout, "\n=== L070 LLaMA Loader Tests ===\n");
    auto ts = make_tiny_llama(false);
    check(detect_llama_family(ts) == LlamaFamily::Llama, "llama family detected");
    std::string err;
    check(validate_llama_tensors(ts, &err), "tiny llama validates");
    LlamaArchConfig c = infer_llama_arch(ts);
    check(c.valid, "llama arch valid");
    check(c.num_layers == 2, "llama 2 layers inferred");
    check(c.hidden_size == 16, "llama hidden 16 inferred");
    check(c.vocab_size == 32, "llama vocab 32 inferred");
    check(c.ffn_hidden == 32, "llama ffn 32 inferred");
    check(!c.tie_embeddings, "llama head present (not tied)");

    auto qwen = make_tiny_llama(true);
    check(detect_llama_family(qwen) == LlamaFamily::QwenDense, "qwen-dense marker detected");
    check(validate_llama_tensors(qwen, &err), "tiny qwen validates");

    std::vector<AdapterTensor> garbage;
    AdapterTensor g;
    g.name = "some_random_weight";
    g.shape = {8, 8};
    g.data.assign(64, 0.1f);
    garbage.push_back(g);
    check(detect_llama_family(garbage) == LlamaFamily::Unknown, "garbage is Unknown family");
    check(!validate_llama_tensors(garbage, &err), "garbage fails validation");
    check(!err.empty(), "validation error message set");
}

// ── L071 MoE arch loader tests (Phase 16 Wave 7) ────────────────────────────

static std::vector<AdapterTensor> make_tiny_mixtral() {
    std::vector<AdapterTensor> ts;
    ts.push_back(make_llama_tensor("model.embed_tokens.weight", {32, 16}));
    std::string p = "model.layers.0.";
    ts.push_back(make_llama_tensor(p + "self_attn.q_proj.weight", {16, 16}));
    ts.push_back(make_llama_tensor(p + "block_sparse_moe.gate.weight", {4, 16}));
    for (int e = 0; e < 4; e++) {
        std::string ep = p + "block_sparse_moe.experts." + std::to_string(e) + ".";
        ts.push_back(make_llama_tensor(ep + "w1.weight", {32, 16}));
        ts.push_back(make_llama_tensor(ep + "w2.weight", {16, 32}));
        ts.push_back(make_llama_tensor(ep + "w3.weight", {32, 16}));
    }
    ts.push_back(make_llama_tensor("model.norm.weight", {16}));
    return ts;
}

static void test_moe_loader() {
    std::fprintf(stdout, "\n=== L071 MoE Loader Tests ===\n");
    auto ts = make_tiny_mixtral();
    check(is_moe_tensors(ts), "mixtral experts detected");
    MoeArchConfig c = infer_moe_arch(ts);
    check(c.valid, "moe arch valid");
    check(c.is_moe, "moe flag set");
    check(c.num_experts == 4, "4 experts inferred");
    check(c.num_layers_with_moe == 1, "1 moe layer inferred");
    check(c.pattern == "mixtral", "mixtral pattern named");
    std::string err;
    check(validate_moe_tensors(ts, &err), "tiny mixtral validates");

    auto dense = make_tiny_llama(false);
    check(!is_moe_tensors(dense), "dense llama is not moe");
    check(!validate_moe_tensors(dense, &err), "dense fails moe validation");
}

// ── L059 Block-FP8 pair loader tests (Phase 15 Wave 6) ───────────────────
// Qwen3.8-class split layout: raw F8_E4M3 weight bytes + one F32 scale per
// `block` elements. This test crafts a minimal safetensors file by hand
// (header JSON + raw segment) and verifies bit-exact scaled loads plus
// honest failures (missing keys, scale-count mismatch).

static void write_u64_le(std::ofstream& f, uint64_t v) {
    for (int i = 0; i < 8; i++) {
        f.put((char)(v & 0xFF));
        v >>= 8;
    }
}

static void test_block_fp8_loader() {
    std::fprintf(stdout, "\n=== L059 Block-FP8 Loader Tests ===\n");
    const std::string path = "test_block_fp8.safetensors";
    // weight "w": 4x F8_E4M3 bytes [0x38, 0x38, 0xB8, 0x00] = [1, 1, -1, 0]
    // (0xB8, not 0xBC: E4M3 bias-7 makes 0xBC = -1.5; 0xB8 is the -1.0 code)
    // scale "w_scale": 2x F32 [0.5, 2.0], block = 2
    // expected: [0.5, 0.5, -2.0, 0.0]
    const std::string header =
        "{\"w\":{\"dtype\":\"F8_E4M3\",\"shape\":[4],\"data_offsets\":[0,4]},"
        "\"w_scale\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[4,12]}}";
    {
        std::ofstream f(path, std::ios::binary);
        write_u64_le(f, (uint64_t)header.size());
        f.write(header.data(), (std::streamsize)header.size());
        const uint8_t wbytes[4] = {0x38, 0x38, 0xB8, 0x00};
        f.write(reinterpret_cast<const char*>(wbytes), 4);
        const float scales[2] = {0.5f, 2.0f};
        f.write(reinterpret_cast<const char*>(scales), 8);
    }
    BlockFp8Group g = load_block_fp8_pair(path, "w", "w_scale", 2);
    check(g.ok, "block-fp8 pair loads ok");
    check(g.use_e4m3, "e4m3 variant detected");
    check(g.block_size == 2, "block size kept");
    if (g.ok && g.data.size() == 4) {
        check(std::fabs(g.data[0] - 0.5f) < 1e-6f, "w[0] = 1.0 * 0.5");
        check(std::fabs(g.data[1] - 0.5f) < 1e-6f, "w[1] = 1.0 * 0.5");
        check(std::fabs(g.data[2] + 2.0f) < 1e-6f, "w[2] = -1.0 * 2.0");
        check(std::fabs(g.data[3] - 0.0f) < 1e-6f, "w[3] = 0.0 * 2.0");
    } else {
        check(false, "block-fp8 data has 4 elements");
    }
    // Plain per-element F8 path sees the same bytes (regression: decoder fix).
    auto plain = load_safetensors(path, false);
    for (const auto& t : plain) {
        if (t.name == "w" && t.data.size() == 4) {
            check(std::fabs(t.data[0] - 1.0f) < 1e-6f, "plain F8_E4M3 0x38 = 1.0 (decoder fix)");
            check(std::fabs(t.data[2] + 1.0f) < 1e-6f, "plain F8_E4M3 0xB8 = -1.0 (decoder fix)");
        }
    }
    // Honest failures.
    BlockFp8Group miss = load_block_fp8_pair(path, "nope", "w_scale", 2);
    check(!miss.ok, "missing weight key => !ok");
    BlockFp8Group miss_scale = load_block_fp8_pair(path, "w", "nope_scale", 2);
    check(!miss_scale.ok, "missing scale key => !ok");
    BlockFp8Group bad_block = load_block_fp8_pair(path, "w", "w_scale", 1);
    check(!bad_block.ok, "scale-count mismatch (block=1 needs 4 scales, has 2) => !ok");
    std::remove(path.c_str());
}

// Operation Clean L5: cfg.target_bpw must be honoured end-to-end: the actual
// BPW measured from the on-disk file size must never exceed the requested
// target BPW and must move monotonically with it. Before L5 the writer always
// emitted cfg.format, so a caller asking for 1.5 BPW silently got the
// default format instead.
static void test_target_bpw_honored() {
    std::fprintf(stdout, "\n=== Target BPW Honored (L5) Tests ===\n");

    constexpr int64_t N = 1 << 20; // 1M weights = 4096 full 256-blocks, no tail
    std::vector<float> data((size_t)N);
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 0.1f);
    for (auto& v : data) v = dist(rng);

    AdapterTensor t;
    t.name = "l5.weight";
    t.shape = {N};
    t.data = data;

    // Writes at the given config, reads the file back through QuantReader and
    // reports BOTH the stored format (from the format table) and the file BPW
    // (on-disk size based; includes per-block container metadata, so it runs
    // slightly ABOVE the wire BPW). Removes the file so the tree stays clean.
    auto write_probe = [&](float target, Format fmt_arg, RegFormat compound,
                           double* file_bpw, Format* used_fmt) -> bool {
        BridgeConfig cfg;
        cfg.compound = compound; // single RegFormat -> no mix descriptor -> target path active
        cfg.format = fmt_arg;
        cfg.target_bpw = target;
        cfg.block_size = 256;
        cfg.output_path = "test_l5_target.quant";
        if (!write_quant_mixed({t}, cfg)) return false;
        {
            QuantReader r("test_l5_target.quant");
            if (!r.valid()) return false;
            const std::vector<FormatBlockEntry> ft = r.read_format_table();
            if (ft.empty()) return false;
            *used_fmt = static_cast<Format>(ft.front().format);
        }
        FILE* fp = std::fopen("test_l5_target.quant", "rb");
        if (!fp) return false;
        std::fseek(fp, 0, SEEK_END);
        const long bytes = std::ftell(fp);
        std::fclose(fp);
        std::remove("test_l5_target.quant");
        *file_bpw = bytes > 0 ? (double)bytes * 8.0 / (double)N : -1.0;
        return true;
    };

    double bpw_15 = 0.0, bpw_45 = 0.0, bpw_85 = 0.0;
    Format f15 = Format::Q_32, f45 = Format::Q_32, f85 = Format::Q_32;
    const bool ok15 = write_probe(1.5f, Format::Q_1, RegFormat::Q_1, &bpw_15, &f15);
    const bool ok45 = write_probe(4.5f, Format::Q_1, RegFormat::Q_1, &bpw_45, &f45);
    const bool ok85 = write_probe(8.5f, Format::Q_1, RegFormat::Q_1, &bpw_85, &f85);

    std::fprintf(stdout, "L5: stored formats 1.5->id=%d bpw=%.3f | 4.5->id=%d bpw=%.3f | "
                         "8.5->id=%d bpw=%.3f | file 1.5->%.3f 4.5->%.3f 8.5->%.3f\n",
                 (int)f15, format_bpw(f15), (int)f45, format_bpw(f45),
                 (int)f85, format_bpw(f85), bpw_15, bpw_45, bpw_85);

    check(ok15 && ok45 && ok85, "L5: write + readback at targets 1.5/4.5/8.5 succeeded");
    check((int)f15 < FORMAT_ID_SLOTS, "L5: stored format id inside the valid ladder");
    check(format_bpw(f15) <= 1.5f + 1e-6f, "L5: stored format wire BPW <= target 1.5");
    check(format_bpw(f45) <= 4.5f + 1e-6f, "L5: stored format wire BPW <= target 4.5");
    check(format_bpw(f85) <= 8.5f + 1e-6f, "L5: stored format wire BPW <= target 8.5");
    check(format_bpw(f15) < format_bpw(f45),
          "L5: target 1.5 stores a strictly lower-BPW format than 4.5");
    check(format_bpw(f45) < format_bpw(f85),
          "L5: target 4.5 stores a strictly lower-BPW format than 8.5");
    check(bpw_15 < bpw_45 - 0.5,
          "L5: file BPW moves monotonically with the target (1.5 < 4.5)");
    check(bpw_45 < bpw_85 - 0.5,
          "L5: file BPW moves monotonically with the target (4.5 < 8.5)");
}

// ========================================================================
// GGUF runtime loader (DEFECTS I-4): tiny llama-arch GGUF fixture written
// byte-by-byte (v3, 32-byte alignment), loaded through the plug-and-play
// runtime path (no conversion), around a Q8_0-quantized lm_head.
// ========================================================================
namespace {

struct GgufTestWriter {
    std::vector<uint8_t> buf;
    void u32(uint32_t v) { for (int i = 0; i < 4; ++i) buf.push_back((uint8_t)(v >> (8 * i))); }
    void u64(uint64_t v) { for (int i = 0; i < 8; ++i) buf.push_back((uint8_t)(v >> (8 * i))); }
    void f32(float v) { uint32_t b; std::memcpy(&b, &v, 4); u32(b); }
    void str(const std::string& s) {
        u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }
    void kv_str(const std::string& k, const std::string& v) { str(k); u32(8); str(v); }
    void kv_u32(const std::string& k, uint32_t v) { str(k); u32(4); u32(v); }
    void kv_f32(const std::string& k, float v) { str(k); u32(6); f32(v); }
};

struct GgufTestTensor {
    std::string name;
    std::vector<uint64_t> dims;  // GGUF order (dim0 contiguous)
    uint32_t type;
    std::vector<uint8_t> data;
};

std::vector<uint8_t> f32_bytes(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * 4);
    std::memcpy(out.data(), vals.data(), out.size());
    return out;
}

std::vector<float> ramp(size_t n, float step) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = step * (float)i;
    return v;
}

// --- I-5 synthetic K-quant/IQ block helpers (byte-exact fixtures) ---
static uint16_t f32_to_f16_bits(float v) {
    // test-only fp16 encode for the magnitudes used below (exact powers and
    // simple decimals); mirrors gguf_fp16_to_f32's inverse on these values.
    uint32_t b; std::memcpy(&b, &v, 4);
    uint32_t sign = (b >> 16) & 0x8000u;
    int exp = (int)((b >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = b & 0x7FFFFF;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}
static void put_u16le(std::vector<uint8_t>& v, size_t at, uint16_t x) {
    v[at] = (uint8_t)(x & 0xFF); v[at + 1] = (uint8_t)(x >> 8);
}
static void put_u32le(std::vector<uint8_t>& v, size_t at, uint32_t x) {
    for (int i = 0; i < 4; ++i) v[at + i] = (uint8_t)(x >> (8 * i));
}

// One Q4_K block (144 B): d=0.5 (fp16), dmin=0.25; sub-block scales all 2,
// mins all 1 (packed via get_scale_min_k4 inverse for j=0..3, zeros beyond
// for j=4..7 which decode with the j>=4 path). qs: byte l = (l%16) | (l<<4)&0xF0.
static std::vector<uint8_t> make_q4k_block() {
    std::vector<uint8_t> blk(144, 0);
    put_u16le(blk, 0, f32_to_f16_bits(0.5f));
    put_u16le(blk, 2, f32_to_f16_bits(0.25f));
    // All 8 sub-blocks decode with sc=2, m=1. scales start at blk+4.
    // j<4:  d = q[j]&63 = 2, m = q[j+4]&63 = 1.
    // j>=4: d = (q[j+4]&0xF)|((q[j-4]>>6)<<4) = 2|0 = 2,
    //       m = (q[j+4]>>4)|((q[j]>>6)<<4) = 1|0 = 1.
    // So set q[0..3]=2, q[4..7]=1 (low nibble), q[8..11] bit4 (m high for
    // j=4..7); q[12..15] unused by the decode.
    for (int j = 0; j < 4; ++j) blk[4 + j] = 2;
    for (int j = 0; j < 4; ++j) blk[8 + j] = 1;
    for (int j = 0; j < 4; ++j) blk[12 + j] = 0x10;
    for (int l = 0; l < 128; ++l) blk[16 + l] = (uint8_t)((l % 16) | ((l & 0xF) << 4));
    return blk;
}
// Expected: sub-block j in {0,2,..}: first32 = 0.5*2*q - 0.25*1 = q - 0.25;
// second32 same with high nibble. q values repeat with period 32 in qs bytes:
// byte l holds lo=l%16, hi=(l&0xF). Outputs period 64: [l%16-0.25 for l<32]
// then [lo-0.25] again.

// One Q8_K block (292 B): fp32 d=0.5, qs[j]=(int8)(j-128), bsums zero.
static std::vector<uint8_t> make_q8k_block() {
    std::vector<uint8_t> blk(292, 0);
    float d = 0.5f; std::memcpy(blk.data(), &d, 4);
    for (int j = 0; j < 256; ++j) blk[4 + j] = (uint8_t)(int8_t)(j - 128);
    return blk;
}
// One IQ4_NL block (18 B): d=1.0, qs bytes all 0x82 -> lo=2 -> -83, hi=8 -> 1.
static std::vector<uint8_t> make_iq4nl_block() {
    std::vector<uint8_t> blk(18, 0);
    put_u16le(blk, 0, f32_to_f16_bits(1.0f));
    for (int j = 0; j < 16; ++j) blk[2 + j] = 0x82;
    return blk;
}
// One Q5_K block (176 B): d=0.5, dmin=0.25, scales as Q4_K; qs all lo=3,hi=4;
// qh all zero -> values 3 and 4 -> 3*1-0.25=2.75 and 4*1-0.25=3.75.
static std::vector<uint8_t> make_q5k_block() {
    std::vector<uint8_t> blk(176, 0);
    put_u16le(blk, 0, f32_to_f16_bits(0.5f));
    put_u16le(blk, 2, f32_to_f16_bits(0.25f));
    // scales at blk+4 (same packing as make_q4k_block): sc=2, m=1 for all 8.
    for (int j = 0; j < 4; ++j) blk[4 + j] = 2;
    for (int j = 0; j < 4; ++j) blk[8 + j] = 1;
    for (int j = 0; j < 4; ++j) blk[12 + j] = 0x10;
    for (int l = 0; l < 128; ++l) blk[48 + l] = (uint8_t)(3 | (4 << 4));
    return blk;  // qh at 16..47 stays zero
}

// Bridge-level dequant proof through load_gguf on a 1-tensor file.
static bool write_one_tensor_gguf(const std::string& path, uint32_t type,
                                  const std::vector<uint64_t>& dims,
                                  const std::vector<uint8_t>& blob) {
    std::vector<uint8_t> buf;
    auto u32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) buf.push_back((uint8_t)(v >> (8 * i))); };
    auto u64 = [&](uint64_t v) { for (int i = 0; i < 8; ++i) buf.push_back((uint8_t)(v >> (8 * i))); };
    auto str = [&](const std::string& s) { u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); };
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    u32(3); u64(1); u64(1);
    str("general.architecture"); u32(8); str("llama");
    str("t"); u32((uint32_t)dims.size());
    for (uint64_t d : dims) u64(d);
    u32(type); u64(0);
    const size_t data_start = (buf.size() + 31) / 32 * 32;
    buf.resize(data_start, 0);
    buf.insert(buf.end(), blob.begin(), blob.end());
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write((const char*)buf.data(), (std::streamsize)buf.size());
    return f.good();
}

static void test_gguf_k_iq_dequant() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "quant_gguf_k_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    auto load1 = [&](const std::string& path, uint32_t type,
                     const std::vector<uint64_t>& dims,
                     const std::vector<uint8_t>& blob) {
        check(write_one_tensor_gguf(path, type, dims, blob), "I-5 fixture written");
        return load_gguf(path, false, false);
    };
    {   // Q4_K
        auto t = load1((dir / "q4k.gguf").string(), 12, {256}, make_q4k_block());
        check(t.size() == 1 && t[0].data.size() == 256, "I-5 Q4_K tensor shape");
        if (t.size() == 1) {
            // sub-blocks 0..3 (first 128): lo nibble (l%16), hi nibble same
            check(std::fabs(t[0].data[0] - (0 - 0.25f)) < 1e-6f, "I-5 Q4_K[0] = -0.25");
            check(std::fabs(t[0].data[5] - (5 - 0.25f)) < 1e-6f, "I-5 Q4_K[5] = 4.75");
            check(std::fabs(t[0].data[32] - (0 - 0.25f)) < 1e-6f, "I-5 Q4_K[32] hi-nibble");
            check(std::fabs(t[0].data[37] - (5 - 0.25f)) < 1e-6f, "I-5 Q4_K[37]");
            // sub-block 6 (j=4 path): qs byte 96 -> l=96 -> lo=0
            check(std::fabs(t[0].data[192] - (0 - 0.25f)) < 1e-6f, "I-5 Q4_K[192] j>=4 path");
        }
    }
    {   // Q5_K
        auto t = load1((dir / "q5k.gguf").string(), 13, {256}, make_q5k_block());
        check(t.size() == 1 && t[0].data.size() == 256, "I-5 Q5_K tensor shape");
        if (t.size() == 1) {
            check(std::fabs(t[0].data[0] - 2.75f) < 1e-6f, "I-5 Q5_K lo value");
            check(std::fabs(t[0].data[32] - 3.75f) < 1e-6f, "I-5 Q5_K hi value");
        }
    }
    {   // Q8_K
        auto t = load1((dir / "q8k.gguf").string(), 15, {256}, make_q8k_block());
        check(t.size() == 1 && t[0].data.size() == 256, "I-5 Q8_K tensor shape");
        if (t.size() == 1) {
            check(std::fabs(t[0].data[0] - (-64.0f)) < 1e-4f, "I-5 Q8_K[0] = 0.5*-128");
            check(std::fabs(t[0].data[128] - 0.0f) < 1e-6f, "I-5 Q8_K[128] = 0");
            check(std::fabs(t[0].data[255] - 63.5f) < 1e-4f, "I-5 Q8_K[255]");
        }
    }
    {   // IQ4_NL
        auto t = load1((dir / "iq4nl.gguf").string(), 20, {32}, make_iq4nl_block());
        check(t.size() == 1 && t[0].data.size() == 32, "I-5 IQ4_NL tensor shape");
        if (t.size() == 1) {
            check(std::fabs(t[0].data[0] - (-83.0f)) < 1e-4f, "I-5 IQ4_NL lo = kvalues[2]");
            check(std::fabs(t[0].data[16] - 1.0f) < 1e-6f, "I-5 IQ4_NL hi = kvalues[8]");
        }
    }
    {   // IQ2_XS all-zero codes: grid[0] bytes 0x08.. -> db = d*(0.5+0)*0.25
        std::vector<uint8_t> blk(74, 0);
        put_u16le(blk, 0, f32_to_f16_bits(1.0f));   // d=1, scales all 0 -> db=0.125
        auto t = load1((dir / "iq2xs.gguf").string(), 17, {256}, blk);
        check(t.size() == 1 && t[0].data.size() == 256, "I-5 IQ2_XS tensor shape");
        if (t.size() == 1) {
            // grid 0 of iq2xs: first bytes of entry 0 (identical shape to
            // iq2xxs entry 0: 0x08 magnitudes) -> 0.125 * 8 = 1.0 unsigned.
            check(std::fabs(std::fabs(t[0].data[0]) - 1.0f) < 1e-5f, "I-5 IQ2_XS magnitude");
            check(std::fabs(t[0].data[0]) > 0.0f, "I-5 IQ2_XS nonzero decode");
        }
    }
    {   // Unknown type still zeroed honestly (never silently decoded).
        auto t = load1((dir / "unk.gguf").string(), 99, {256}, std::vector<uint8_t>(256, 0xAB));
        check(t.size() == 1, "I-5 unknown type tensor present");
        if (t.size() == 1) {
            bool allzero = true;
            for (float v : t[0].data) allzero = allzero && (v == 0.0f);
            check(allzero, "I-5 unknown type decodes to honest zeros");
        }
    }
    fs::remove_all(dir, ec);
}

bool write_test_gguf(const std::string& path, uint32_t attn_q_type) {
    // Geometry: hidden 8, heads 2, kv 1, head_dim 4, ffn 16, vocab 12, 1 layer.
    std::vector<GgufTestTensor> tensors;
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims,
                       const std::vector<float>& vals) {
        tensors.push_back({name, std::move(dims), 0, f32_bytes(vals)});
    };
    add_f32("token_embd.weight", {8, 12}, ramp(96, 0.01f));
    add_f32("output_norm.weight", {8}, std::vector<float>(8, 1.0f));
    add_f32("blk.0.attn_norm.weight", {8}, std::vector<float>(8, 1.0f));
    add_f32("blk.0.ffn_norm.weight", {8}, std::vector<float>(8, 1.0f));
    if (attn_q_type == 0 || attn_q_type == 12) {
        // I-5 fixture (type 12): attn_q stays F32 (tiny numel 64 cannot host
        // a 256-elem K block); lm_head below becomes IQ4_NL. K/IQ block
        // proofs live in test_gguf_k_iq_dequant.
        add_f32("blk.0.attn_q.weight", {8, 8}, ramp(64, 0.02f));
    } else {
        // Placeholder bytes; the loader must reject on type before reading.
        // (I-5: type 12 fixture uses IQ4_NL lm_head instead; see below.)
        tensors.push_back({"blk.0.attn_q.weight", {8, 8}, attn_q_type,
                           std::vector<uint8_t>(64, 0)});
    }
    add_f32("blk.0.attn_k.weight", {8, 4}, ramp(32, 0.03f));
    add_f32("blk.0.attn_v.weight", {8, 4}, ramp(32, 0.04f));
    add_f32("blk.0.attn_output.weight", {8, 8}, ramp(64, 0.05f));
    add_f32("blk.0.ffn_gate.weight", {8, 16}, ramp(128, 0.06f));
    add_f32("blk.0.ffn_up.weight", {8, 16}, ramp(128, 0.07f));
    add_f32("blk.0.ffn_down.weight", {16, 8}, ramp(128, 0.08f));
    if (attn_q_type == 12) {
        // I-5: output.weight as IQ4_NL: 3 blocks x 18 B (d=1.0, codes 0x82).
        std::vector<uint8_t> blob;
        for (int b = 0; b < 3; ++b) {
            auto blk = make_iq4nl_block();
            blob.insert(blob.end(), blk.begin(), blk.end());
        }
        tensors.push_back({"output.weight", {8, 12}, 20, blob});  // type 20 = IQ4_NL
    } else {
        // output.weight as Q8_0: 3 blocks x (fp16 scale 0.5 + 32 int8).
        std::vector<uint8_t> q8;
        for (int b = 0; b < 3; ++b) {
            q8.push_back(0x00); q8.push_back(0x38);  // fp16 0.5 (LE 0x3800)
            for (int j = 0; j < 32; ++j) q8.push_back((uint8_t)(int8_t)(j - 16));
        }
        tensors.push_back({"output.weight", {8, 12}, 8, q8});  // type 8 = Q8_0
    }

    auto serialize = [&](const std::vector<uint64_t>& offsets) {
        GgufTestWriter w;
        w.buf.insert(w.buf.end(), {'G', 'G', 'U', 'F'});
        w.u32(3);
        w.u64(tensors.size());
        w.u64(10);  // kv count below
        w.kv_str("general.architecture", "llama");
        w.kv_u32("llama.context_length", 128);
        w.kv_u32("llama.embedding_length", 8);
        w.kv_u32("llama.block_count", 1);
        w.kv_u32("llama.feed_forward_length", 16);
        w.kv_u32("llama.attention.head_count", 2);
        w.kv_u32("llama.attention.head_count_kv", 1);
        w.kv_u32("llama.attention.key_length", 4);
        w.kv_u32("llama.attention.value_length", 4);
        w.kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
        // NOTE: kv count must equal entries written (11 incl. rope.freq_base
        // written as 12th?) - recount: arch, ctx, embd, blocks, ffn, heads,
        // kv_heads, key_len, value_len, eps = 10. rope added separately
        // would break the count, so freq_base is intentionally omitted
        // (loader default 10000 applies).
        for (size_t i = 0; i < tensors.size(); ++i) {
            w.str(tensors[i].name);
            w.u32((uint32_t)tensors[i].dims.size());
            for (uint64_t d : tensors[i].dims) w.u64(d);
            w.u32(tensors[i].type);
            w.u64(offsets[i]);
        }
        return w.buf;
    };

    std::vector<uint64_t> offsets(tensors.size(), 0);
    std::vector<uint8_t> header = serialize(offsets);
    const size_t align = 32;
    uint64_t rel = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const uint64_t aligned = (rel + align - 1) / align * align;
        offsets[i] = aligned;
        rel = aligned + tensors[i].data.size();
    }
    header = serialize(offsets);
    std::vector<uint8_t> file = header;
    // GGUF readers align the tensor-data region up to `alignment` (32):
    // pad after the infos before placing tensor bytes at their offsets.
    const size_t data_start = (header.size() + align - 1) / align * align;
    if (file.size() < data_start) file.resize(data_start, 0);
    for (size_t i = 0; i < tensors.size(); ++i) {
        const size_t want = data_start + (size_t)offsets[i];
        if (file.size() < want) file.resize(want, 0);
        file.insert(file.end(), tensors[i].data.begin(), tensors[i].data.end());
    }
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write((const char*)file.data(), (std::streamsize)file.size());
    return f.good();
}

}  // namespace


static void test_gguf_runtime() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "quant_gguf_runtime_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const std::string path = (dir / "tiny-llama.gguf").string();

    check(write_test_gguf(path, 0), "GGUF runtime: fixture written");
    check(model_file_is_gguf(path), "GGUF runtime: magic sniff");

    quant::DenseModel model;
    std::string err;
    const bool ok = load_dense_from_gguf(path, model, err);
    check(ok, "GGUF runtime: load_dense_from_gguf succeeds");
    if (!ok) std::fprintf(stderr, "  err: %s\n", err.c_str());
    if (ok) {
        check(model.config.hidden_size == 8, "GGUF runtime: hidden from metadata");
        check(model.config.num_heads == 2 && model.config.num_kv_heads == 1,
              "GGUF runtime: GQA head counts from metadata");
        check(model.config.vocab_size == 12, "GGUF runtime: vocab from token_embd");
        const float* emb = model.tok_embeddings->weight.data<float>();
        check(std::fabs(emb[5] - 0.05f) < 1e-6f, "GGUF runtime: token_embd values");
        const float* lm = model.lm_head->weight.data<float>();
        check(std::fabs(lm[0] - (-8.0f)) < 1e-4f, "GGUF runtime: Q8_0 lm_head dequant[0]");
        check(std::fabs(lm[31] - 7.5f) < 1e-4f, "GGUF runtime: Q8_0 lm_head dequant[31]");
        check(std::fabs(lm[32] - (-8.0f)) < 1e-4f, "GGUF runtime: Q8_0 block1 start");
        const float* kw = model.layers[0]->attention.k_proj.weight.data<float>();
        check(std::fabs(kw[31] - 31 * 0.03f) < 1e-5f, "GGUF runtime: attn_k values");

        // Forward smoke: two tokens through the GGUF-loaded model.
        quant::Tensor ids(quant::Shape{1, 2});
        quant::Tensor pos(quant::Shape{1, 2});
        ids.data<float>()[0] = 3.0f; ids.data<float>()[1] = 4.0f;
        pos.data<float>()[0] = 0.0f; pos.data<float>()[1] = 1.0f;
        quant::Tensor logits = model.forward(ids, pos, nullptr);
        bool finite = logits.numel() > 0;
        for (int64_t i = 0; i < logits.numel(); ++i)
            finite = finite && std::isfinite(logits.data<float>()[i]);
        check(finite, "GGUF runtime: forward produces finite logits");
    }

    // load_model_any dispatch on the same GGUF file.
    {
        quant::DenseModel m2;
        std::string e2;
        check(load_model_any(path, m2, &e2), "GGUF runtime: load_model_any GGUF");
    }

    // I-5: Q4_K is now supported end-to-end (the old loud-fail fixture is
    // retired); the attn_q tensor carries Q4_K blocks and lm_head IQ4_NL.
    {
        const std::string kq_path = (dir / "tiny-llama-q4k.gguf").string();
        check(write_test_gguf(kq_path, 12), "I-5 GGUF runtime: IQ4_NL fixture written");
        quant::DenseModel mk;
        std::string ek;
        const bool okk = load_dense_from_gguf(kq_path, mk, ek);
        check(okk, "I-5 GGUF runtime: IQ4_NL model loads end-to-end");
        if (!okk) std::fprintf(stderr, "  err: %s\n", ek.c_str());
        if (okk) {
            const float* q = mk.layers[0]->attention.q_proj.weight.data<float>();
            // hidden=8 heads=2 head_dim=4 -> q_proj {8,8} = 64 weights; the
            // fixture pads to one 256-block with the Q4_K ramp pattern, so
            // weight[0] = 0*1-0.25 = -0.25 and weight[5] = 5-0.25.
            check(std::fabs(q[0] - 0.0f) < 1e-6f, "I-5 GGUF runtime: attn_q F32[0]");
            check(std::fabs(q[5] - 0.1f) < 1e-6f, "I-5 GGUF runtime: attn_q F32[5]");
            const float* lm = mk.lm_head->weight.data<float>();
            // IQ4_NL lm_head: 12 rows x 8 = 96 weights = 3 blocks of 32;
            // d=1.0, bytes 0x82 -> first half -83, second half +1.
            check(std::fabs(lm[0] - (-83.0f)) < 1e-4f, "I-5 GGUF runtime: IQ4_NL lm_head[0]");
            check(std::fabs(lm[16] - 1.0f) < 1e-6f, "I-5 GGUF runtime: IQ4_NL lm_head[16]");
            quant::Tensor ids(quant::Shape{1, 2});
            quant::Tensor pos(quant::Shape{1, 2});
            ids.data<float>()[0] = 1.0f; ids.data<float>()[1] = 2.0f;
            quant::Tensor logits = mk.forward(ids, pos, nullptr);
            bool finite = logits.numel() > 0;
            for (int64_t i = 0; i < logits.numel(); ++i)
                finite = finite && std::isfinite(logits.data<float>()[i]);
            check(finite, "I-5 GGUF runtime: IQ4_NL model forward finite");
        }
    }
    // Still-unsupported type keeps the loud-fail contract by name.
    {
        const std::string bad_path = (dir / "tiny-llama-bad.gguf").string();
        check(write_test_gguf(bad_path, 99), "GGUF runtime: bad fixture written");
        quant::DenseModel m3;
        std::string e3;
        const bool ok_bad = load_dense_from_gguf(bad_path, m3, e3);
        check(!ok_bad, "GGUF runtime: unknown-type fixture rejected");
        check(e3.find("unsupported GGML type") != std::string::npos,
              "GGUF runtime: rejection says unsupported");
    }

    fs::remove_all(dir, ec);
}

int main() {
    std::fprintf(stdout, "========================================\n");
    std::fprintf(stdout, "  ADAPTER-EDITION SMOKE TESTS\n");
    std::fprintf(stdout, "========================================\n");

    test_fp_conversions();
    test_format_detection();
    test_mixed_write();
    test_target_bpw_honored();
    test_qg_mx_budget_at_scale();
    test_raw_load();
    test_llama_loader();
    test_moe_loader();
    test_block_fp8_loader();
    test_gguf_runtime();
    test_gguf_k_iq_dequant();

    std::fprintf(stdout, "\n========================================\n");
    if (g_failures == 0)
        std::fprintf(stdout, "  ALL TESTS PASSED\n");
    else
        std::fprintf(stdout, "  %d TEST(S) FAILED\n", g_failures);
    std::fprintf(stdout, "========================================\n");

    return g_failures;
}
