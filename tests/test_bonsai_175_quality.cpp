// ============================================================================
// test_bonsai_175_quality.cpp — measured quality of the exact-1.75 BPW
// formats on REAL Ternary-Bonsai-2.5-27B weights (subset) + synthetic check.
//
// What this proves (and does not):
//   * Roundtrip reconstruction error (PSNR dB / NMSE% / quality% =
//     100 - NMSE%) of Q_1_K_H, Q_G_1_K_H, Q_MX_1_K_H, Q_G_MX_1_K_H on
//     dequantized Bonsai GGUF weights (Q2_0 tensors, first/mid/last layers,
//     capped elements per tensor). This is the number to quote for an HF
//     upload; synthetic-only numbers are in test_wire_budgets.cpp.
//   * The same four formats on a deterministic Gaussian corpus, as a
//     harness cross-check against the registered PSNR floors there.
//   * NOT a model-quality (PPL) claim: weight reconstruction NMSE is not
//     perplexity, and the Hadamard-fold basis is measured as stored
//     (un-rotation happens in the convert pipeline, not here).
//   * Primal-basis section: the converted output .quant (Q_1_K_H) is
//     decoded for the same tensors and compared against GGUF weights
//     AFTER Hadamard un-rotation (the basis the converter writes). That
//     is the honest end-to-end requantize quality of the shipped file.
//
// Honest skip: if no Bonsai GGUF is found, the real-weight section prints
// SKIP and only the synthetic cross-check runs. Set BONSAI_TEST_MODEL to
// point at the file explicitly. No training, no inference claim.
// ============================================================================

#include "quant/block_codec.h"
#include "quant/quant_format.h"
#include "quant/types.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

// The four exact-1.75 BPW formats, plus Q_G_MX_1_K_M (1.50 BPW) for context.
const char * kFormats[] = { "Q_1_K_H", "Q_G_1_K_H", "Q_MX_1_K_H", "Q_G_MX_1_K_H", "Q_G_MX_1_K_M" };
constexpr int64_t kMaxElemsPerTensor = 1 << 20;
constexpr size_t kMaxTensors = 48;

float half_to_float(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    float v;
    if (exp == 0) {
        v = std::ldexp(static_cast<float>(mant), -24); // subnormal / zero
    } else if (exp == 31) {
        v = mant != 0 ? std::nanf("") : std::numeric_limits<float>::infinity();
    } else {
        v = std::ldexp(1.0f + static_cast<float>(mant) / 1024.0f, static_cast<int>(exp) - 15);
    }
    return sign ? -v : v;
}

struct gguf_tensor_info {
    std::string name;
    uint32_t type = 0;
    uint64_t offset = 0;
    int64_t numel = 0;
    int64_t dims[4] = { 1, 1, 1, 1 }; // GGUF order (dims[0] innermost)
    int n_dims = 0;
};

bool read_u64(std::ifstream & in, uint64_t & v) {
    return static_cast<bool>(in.read(reinterpret_cast<char *>(&v), sizeof(v)));
}
bool read_u32(std::ifstream & in, uint32_t & v) {
    return static_cast<bool>(in.read(reinterpret_cast<char *>(&v), sizeof(v)));
}
bool read_str(std::ifstream & in, std::string & out) {
    uint64_t len = 0;
    if (!read_u64(in, len)) {
        return false;
    }
    out.assign(static_cast<size_t>(len), '\0');
    return len == 0 || static_cast<bool>(in.read(out.data(), static_cast<std::streamsize>(len)));
}

bool skip_value(std::ifstream & in, uint32_t type);

bool skip_array(std::ifstream & in, uint32_t elem_type, uint64_t count) {
    if (elem_type == 8) { // string
        std::string s;
        for (uint64_t i = 0; i < count; ++i) {
            if (!read_str(in, s)) {
                return false;
            }
        }
        return true;
    }
    size_t elem_size = 0;
    switch (elem_type) {
        case 0: case 1: case 7: elem_size = 1; break;
        case 2: case 3: elem_size = 2; break;
        case 4: case 5: case 6: elem_size = 4; break;
        case 10: case 11: case 12: elem_size = 8; break;
        default: return false;
    }
    in.seekg(static_cast<std::streamoff>(count * elem_size), std::ios::cur);
    return static_cast<bool>(in);
}

bool skip_value(std::ifstream & in, uint32_t type) {
    switch (type) {
        case 0: case 1: case 7: in.seekg(1, std::ios::cur); break;
        case 2: case 3: in.seekg(2, std::ios::cur); break;
        case 4: case 5: case 6: in.seekg(4, std::ios::cur); break;
        case 10: case 11: case 12: in.seekg(8, std::ios::cur); break;
        case 8: { std::string s; return read_str(in, s); }
        case 9: {
            uint32_t et = 0;
            uint64_t n = 0;
            return read_u32(in, et) && read_u64(in, n) && skip_array(in, et, n);
        }
        default: return false;
    }
    return static_cast<bool>(in);
}

// PrismML Hadamard metadata captured from GGUF KV (mirrors the fields of
// adapters::GgufHadamardInfo that the convert pipeline's un-rotation uses).
struct HadamardMeta {
    bool present = false;
    uint32_t block_size = 1024;
    std::string transform;
    std::string axis;
    std::string sign_mode;
    std::vector<uint32_t> sign_widths;
    std::vector<int32_t> sign_values;
    std::vector<std::string> weight_names;
    std::vector<std::string> inverse_weight_names;
    bool gdn_v_grouped = false;
    int64_t ssm_nv = 0;
    int64_t ssm_nk = 0;
    std::unordered_set<std::string> fold_set;
    std::unordered_set<std::string> inv_set;
    std::unordered_map<uint32_t, std::vector<int32_t>> sign_map;
};

bool is_hadamard_key(const std::string & key) {
    return key.rfind("prism.hadamard.", 0) == 0 || key == "qwen35.ssm.time_step_rank" ||
           key == "qwen35.ssm.group_count";
}

// Read one integer metadata value at its GGUF-declared width (writers use
// different widths per key; assuming one width desyncs the whole stream).
bool read_int_meta(std::ifstream & in, uint32_t type, uint64_t & out) {
    switch (type) {
        case 0: case 1: case 7: { uint8_t v = 0; if (!in.read(reinterpret_cast<char *>(&v), 1)) return false; out = v; return true; }
        case 2: case 3: { uint16_t v = 0; if (!in.read(reinterpret_cast<char *>(&v), 2)) return false; out = v; return true; }
        case 4: case 5: { uint32_t v = 0; if (!read_u32(in, v)) return false; out = v; return true; }
        case 10: case 11: { uint64_t v = 0; if (!read_u64(in, v)) return false; out = v; return true; }
        default: return false;
    }
}

bool capture_hadamard_value(std::ifstream & in, uint32_t type, const std::string & key, HadamardMeta & m) {
    if (type == 9) { // array: elem_type u32 + count u64 + elements
        uint32_t et = 0;
        uint64_t n = 0;
        if (!read_u32(in, et) || !read_u64(in, n)) {
            return false;
        }
        if (key == "prism.hadamard.sign_values") {
            m.sign_values.clear();
            for (uint64_t i = 0; i < n; ++i) {
                uint64_t bits = 0;
                if (!read_int_meta(in, et, bits)) {
                    return false;
                }
                m.sign_values.push_back(static_cast<int32_t>(bits));
            }
            return true;
        }
        if (key == "prism.hadamard.sign_widths") {
            m.sign_widths.clear();
            for (uint64_t i = 0; i < n; ++i) {
                uint64_t bits = 0;
                if (!read_int_meta(in, et, bits)) {
                    return false;
                }
                m.sign_widths.push_back(static_cast<uint32_t>(bits));
            }
            return true;
        }
        if (key == "prism.hadamard.weight_names" || key == "prism.hadamard.inverse_weight_names") {
            std::vector<std::string> names;
            for (uint64_t i = 0; i < n; ++i) {
                std::string s;
                if (!read_str(in, s)) {
                    return false;
                }
                names.push_back(std::move(s));
            }
            if (key == "prism.hadamard.weight_names") {
                m.weight_names = std::move(names);
            } else {
                m.inverse_weight_names = std::move(names);
            }
            return true;
        }
        return skip_array(in, et, n);
    }
    if (key == "prism.hadamard.block_size") {
        uint64_t v = 0;
        if (!read_int_meta(in, type, v)) {
            return false;
        }
        m.block_size = static_cast<uint32_t>(v);
        return true;
    }
    if (key == "prism.hadamard.transform" || key == "prism.hadamard.axis" || key == "prism.hadamard.sign_mode") {
        std::string s;
        if (!read_str(in, s)) {
            return false;
        }
        if (key == "prism.hadamard.transform") {
            m.transform = s;
        } else if (key == "prism.hadamard.axis") {
            m.axis = s;
        } else {
            m.sign_mode = s;
        }
        return true;
    }
    if (key == "prism.hadamard.gdn_v_grouped") {
        uint8_t b = 0;
        if (!in.read(reinterpret_cast<char *>(&b), 1)) {
            return false;
        }
        m.gdn_v_grouped = b != 0;
        return true;
    }
    if (key == "qwen35.ssm.time_step_rank" || key == "qwen35.ssm.group_count") {
        uint64_t v = 0;
        if (!read_int_meta(in, type, v)) {
            return false;
        }
        if (key == "qwen35.ssm.time_step_rank") {
            m.ssm_nv = static_cast<int64_t>(v);
        } else {
            m.ssm_nk = static_cast<int64_t>(v);
        }
        return true;
    }
    return skip_value(in, type);
}

// Minimal GGUF reader: tensor infos + alignment (+ optional Hadamard
// metadata capture). Returns false on any parse problem (caller reports
// FAIL, never guesses).
bool gguf_list_tensors(const std::string & path, std::vector<gguf_tensor_info> & tensors, uint64_t & data_start,
                       HadamardMeta * meta_out = nullptr) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    uint32_t magic = 0, version = 0;
    if (!read_u32(in, magic) || !read_u32(in, version) || magic != 0x46554747u /*"GGUF"*/) {
        return false;
    }
    uint64_t n_tensors = 0, n_kv = 0;
    if (version >= 3) {
        if (!read_u64(in, n_tensors) || !read_u64(in, n_kv)) {
            return false;
        }
    } else {
        uint32_t t32 = 0, kv32 = 0;
        if (!read_u32(in, t32) || !read_u32(in, kv32)) {
            return false;
        }
        n_tensors = t32;
        n_kv = kv32;
    }
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t type = 0;
        if (!read_str(in, key) || !read_u32(in, type)) {
            return false;
        }
        if (key == "general.alignment" && type == 4) {
            uint32_t v = 0;
            if (!read_u32(in, v)) {
                return false;
            }
            alignment = v;
        } else if (meta_out != nullptr && is_hadamard_key(key)) {
            if (!capture_hadamard_value(in, type, key, *meta_out)) {
                return false;
            }
        } else if (!skip_value(in, type)) {
            return false;
        }
    }
    if (meta_out != nullptr) {
        meta_out->present = !meta_out->transform.empty() || !meta_out->weight_names.empty() ||
                            !meta_out->inverse_weight_names.empty();
        for (const std::string & n : meta_out->weight_names) {
            meta_out->fold_set.insert(n);
        }
        for (const std::string & n : meta_out->inverse_weight_names) {
            meta_out->inv_set.insert(n);
        }
        size_t cursor = 0;
        for (uint32_t w : meta_out->sign_widths) {
            std::vector<int32_t> signs;
            signs.reserve(w);
            for (uint32_t i = 0; i < w; ++i) {
                signs.push_back(cursor < meta_out->sign_values.size() ? meta_out->sign_values[cursor] : 1);
                ++cursor;
            }
            meta_out->sign_map[w] = std::move(signs);
        }
    }
    tensors.clear();
    for (uint64_t i = 0; i < n_tensors; ++i) {
        gguf_tensor_info t;
        uint32_t n_dims = 0;
        if (!read_str(in, t.name) || !read_u32(in, n_dims)) {
            return false;
        }
        t.numel = 1;
        t.n_dims = static_cast<int>(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim = 0;
            if (!read_u64(in, dim)) {
                return false;
            }
            if (d < 4) {
                t.dims[d] = static_cast<int64_t>(dim);
            }
            t.numel *= static_cast<int64_t>(dim);
        }
        if (!read_u32(in, t.type) || !read_u64(in, t.offset)) {
            return false;
        }
        tensors.push_back(std::move(t));
    }
    const uint64_t pos = static_cast<uint64_t>(in.tellg());
    data_start = (pos + alignment - 1) / alignment * alignment;
    return true;
}

// Dequantize the first `max_elems` elements of a Q2_0 (type 42) tensor:
// block = 64 elems / 18 bytes (fp16 scale + 16 packed bytes), y=(code-1)*d.
bool gguf_read_q2_0_prefix(const std::string & path, uint64_t data_start, const gguf_tensor_info & t,
                           int64_t max_elems, std::vector<float> & out) {
    constexpr uint32_t kQ2_0 = 42;
    if (t.type != kQ2_0) {
        return false;
    }
    const int64_t n = std::min<int64_t>(t.numel, max_elems);
    const int64_t n_blocks = (n + 63) / 64;
    std::vector<uint8_t> raw(static_cast<size_t>(n_blocks) * 18);
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    in.seekg(static_cast<std::streamoff>(data_start + t.offset));
    if (!in.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(raw.size()))) {
        return false;
    }
    out.assign(static_cast<size_t>(n), 0.0f);
    for (int64_t i = 0; i < n; ++i) {
        const uint8_t * blk = raw.data() + (i / 64) * 18;
        uint16_t h = static_cast<uint16_t>(blk[0] | (blk[1] << 8));
        const float d = half_to_float(h);
        const int j = static_cast<int>(i % 64);
        const uint8_t byte = blk[2 + (j / 4)];
        const int code = (byte >> ((j % 4) * 2)) & 3;
        out[static_cast<size_t>(i)] = static_cast<float>(code - 1) * d;
    }
    return true;
}

// Range reader for the GGUF types present in Bonsai (F32=0, F16=1,
// Q4_0=2, Q2_0=42): reads elements [elem_start, elem_end) dequantized.
bool gguf_type_supported_full(uint32_t type) {
    return type == 0 || type == 1 || type == 2 || type == 42;
}

bool gguf_read_range(const std::string & path, uint64_t data_start, const gguf_tensor_info & t,
                     int64_t elem_start, int64_t elem_end, std::vector<float> & out) {
    if (elem_start < 0 || elem_end < elem_start || elem_end > t.numel) {
        return false;
    }
    const int64_t n = elem_end - elem_start;
    out.assign(static_cast<size_t>(n), 0.0f);
    if (n == 0) {
        return true;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    const uint64_t base_off = data_start + t.offset;
    auto seek_to = [&](uint64_t off) {
        in.clear();
        in.seekg(static_cast<std::streamoff>(off));
        return static_cast<bool>(in);
    };
    if (t.type == 0) { // F32
        return seek_to(base_off + static_cast<uint64_t>(elem_start) * 4) &&
               static_cast<bool>(in.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(n * 4)));
    }
    if (t.type == 1) { // F16
        if (!seek_to(base_off + static_cast<uint64_t>(elem_start) * 2)) {
            return false;
        }
        for (int64_t i = 0; i < n; ++i) {
            uint16_t h = 0;
            if (!in.read(reinterpret_cast<char *>(&h), 2)) {
                return false;
            }
            out[static_cast<size_t>(i)] = half_to_float(h);
        }
        return true;
    }
    if (t.type == 42) { // Q2_0: block 64 / 18 B
        const int64_t fb = elem_start / 64, lb = (elem_end + 63) / 64;
        std::vector<uint8_t> raw(static_cast<size_t>(lb - fb) * 18);
        if (!seek_to(base_off + static_cast<uint64_t>(fb) * 18) ||
            !in.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(raw.size()))) {
            return false;
        }
        for (int64_t i = elem_start; i < elem_end; ++i) {
            const uint8_t * blk = raw.data() + static_cast<size_t>((i / 64) - fb) * 18;
            const float d = half_to_float(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
            const int j = static_cast<int>(i % 64);
            const int code = (blk[2 + (j / 4)] >> ((j % 4) * 2)) & 3;
            out[static_cast<size_t>(i - elem_start)] = static_cast<float>(code - 1) * d;
        }
        return true;
    }
    if (t.type == 2) { // Q4_0: block 32 / 18 B (fp16 scale + nibbles -8)
        const int64_t fb = elem_start / 32, lb = (elem_end + 31) / 32;
        std::vector<uint8_t> raw(static_cast<size_t>(lb - fb) * 18);
        if (!seek_to(base_off + static_cast<uint64_t>(fb) * 18) ||
            !in.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(raw.size()))) {
            return false;
        }
        for (int64_t i = elem_start; i < elem_end; ++i) {
            const uint8_t * blk = raw.data() + static_cast<size_t>((i / 32) - fb) * 18;
            const float d = half_to_float(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
            const int j = static_cast<int>(i % 32);
            const uint8_t byte = blk[2 + (j % 16)];
            const int code = ((j < 16) ? (byte & 0x0F) : (byte >> 4)) - 8;
            out[static_cast<size_t>(i - elem_start)] = static_cast<float>(code) * d;
        }
        return true;
    }
    return false;
}

struct accum {
    double sig = 0.0;
    double se = 0.0;
    long blocks_ok = 0;
    long blocks_fail = 0;
};

void measure_roundtrip(quant::Format fmt, const std::vector<float> & w, accum & acc) {
    constexpr int kBlock = 256;
    const size_t n_full = (w.size() / kBlock) * kBlock;
    std::vector<uint8_t> idx, cb;
    std::vector<float> out(kBlock);
    for (size_t base = 0; base < n_full; base += kBlock) {
        if (!quant::quantize_block_all(fmt, w.data() + base, kBlock, idx, cb)) {
            ++acc.blocks_fail;
            continue;
        }
        quant::dequantize_block_all(fmt, idx.data(), idx.size(), cb.data(), cb.size(), kBlock, out.data());
        ++acc.blocks_ok;
        for (int i = 0; i < kBlock; ++i) {
            const double r = w[base + static_cast<size_t>(i)];
            const double d = r - out[static_cast<size_t>(i)];
            acc.sig += r * r;
            acc.se += d * d;
        }
    }
}

void print_row(const char * fmt_name, const accum & acc) {
    if (acc.blocks_ok == 0 || acc.sig <= 0.0) {
        std::printf("  %-14s  FAILED (ok=%ld fail=%ld)\n", fmt_name, acc.blocks_ok, acc.blocks_fail);
        return;
    }
    const double psnr = 10.0 * std::log10(acc.sig / acc.se);
    const double nmse_pct = 100.0 * acc.se / acc.sig;
    std::printf("  %-14s  PSNR %7.2f dB   NMSE %6.3f%%   quality %6.2f%%   (blocks ok=%ld fail=%ld)\n",
                fmt_name, psnr, nmse_pct, 100.0 - nmse_pct, acc.blocks_ok, acc.blocks_fail);
}

bool find_format_by_name(const char * name, quant::Format & out) {
    for (int id = 0; id < quant::FORMAT_ID_SLOTS; ++id) {
        const quant::Format f = static_cast<quant::Format>(id);
        if (quant::format_is_valid(f) && std::strcmp(quant::format_name(f), name) == 0) {
            out = f;
            return true;
        }
    }
    return false;
}

// In-place FWHT over contiguous B-blocks (same transform as the convert
// pipeline's apply_hadamard_blocks: normalized Sylvester-Walsh-Hadamard).
void fwht_blocks_inplace(float * data, int64_t n, uint32_t B) {
    if (B == 0 || (n % static_cast<int64_t>(B)) != 0 || (B & (B - 1)) != 0) {
        return;
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(B));
    for (int64_t base = 0; base < n; base += B) {
        float * blk = data + base;
        for (uint32_t h = 1; h < B; h <<= 1) {
            for (uint32_t i = 0; i < B; i += h * 2) {
                for (uint32_t j = i; j < i + h; ++j) {
                    const float x = blk[j], y = blk[j + h];
                    blk[j] = x + y;
                    blk[j + h] = x - y;
                }
            }
        }
        for (uint32_t i = 0; i < B; ++i) {
            blk[i] *= scale;
        }
    }
}

// GDN grouped -> tiled permutation on one row (bridge gdn_perm inverse).
void gdn_row_grouped_to_tiled(float * row, int64_t n_in, int64_t hd, int64_t nk, int64_t rep) {
    std::vector<float> out(static_cast<size_t>(n_in));
    for (int64_t a = 0; a < hd; ++a) {
        for (int64_t b = 0; b < nk; ++b) {
            for (int64_t c = 0; c < rep; ++c) {
                out[static_cast<size_t>(a * nk * rep + b * rep + c)] =
                    row[static_cast<size_t>(a * rep * nk + c * nk + b)];
            }
        }
    }
    std::memcpy(row, out.data(), static_cast<size_t>(n_in) * sizeof(float));
}

// Hadamard un-rotate in place (bridge hadamard_unfold_weight /
// hadamard_restore_embedding contract): per row over in_dim, FWHT blocks
// first, then per-element signs; fold-listed .ssm_out. tensors also get
// the GDN grouped->tiled permutation afterwards. Tensors in neither
// list are left untouched, exactly as in the convert pipeline.
void unrotate_inplace(std::vector<float> & data, const std::string & name, int64_t in_dim, const HadamardMeta & meta) {
    if (!meta.present || meta.transform != "normalized-sylvester-walsh-hadamard") {
        return;
    }
    if (!meta.axis.empty() && meta.axis != "input-last-dimension") {
        return;
    }
    if (!(meta.sign_mode.empty() || meta.sign_mode == "identity" || meta.sign_mode == "none" ||
          meta.sign_mode == "explicit")) {
        return;
    }
    const uint32_t B = meta.block_size != 0 ? meta.block_size : 1024;
    if (B == 0 || (B & (B - 1)) != 0 || in_dim <= 0 || (in_dim % static_cast<int64_t>(B)) != 0) {
        return;
    }
    const bool is_fold = meta.fold_set.count(name) != 0;
    const bool is_inv = meta.inv_set.count(name) != 0;
    if (!is_fold && !is_inv) {
        return;
    }
    const std::vector<int32_t> * signs = nullptr;
    const auto sit = meta.sign_map.find(static_cast<uint32_t>(in_dim));
    if (sit != meta.sign_map.end()) {
        signs = &sit->second;
    }
    const int64_t rows = static_cast<int64_t>(data.size()) / in_dim;
    const bool ssm_out = is_fold && meta.gdn_v_grouped && name.find(".ssm_out.") != std::string::npos;
    const int64_t hd = (ssm_out && meta.ssm_nv > 0) ? in_dim / meta.ssm_nv : 0;
    const int64_t rep = (ssm_out && meta.ssm_nk > 0) ? meta.ssm_nv / meta.ssm_nk : 0;
    for (int64_t r = 0; r < rows; ++r) {
        float * row = data.data() + r * in_dim;
        fwht_blocks_inplace(row, in_dim, B);
        if (signs != nullptr && static_cast<int64_t>(signs->size()) >= in_dim) {
            for (int64_t i = 0; i < in_dim; ++i) {
                row[i] *= static_cast<float>((*signs)[static_cast<size_t>(i)]);
            }
        }
        if (ssm_out && hd > 0 && meta.ssm_nk > 0 && rep > 1) {
            gdn_row_grouped_to_tiled(row, in_dim, hd, meta.ssm_nk, rep);
        }
    }
}

std::string find_quant_file() {
    if (const char * env = std::getenv("QUANT_TEST_FILE")) {
        std::ifstream f(env, std::ios::binary);
        if (f) {
            return env;
        }
    }
    const char * cands[] = {
        "models/Bonsai-2.5-27B-Q_1_K_H-1.75.quant",
        "../models/Bonsai-2.5-27B-Q_1_K_H-1.75.quant",
        "transformers/models/Bonsai-2.5-27B-Q_1_K_H-1.75.quant",
        "../../transformers/models/Bonsai-2.5-27B-Q_1_K_H-1.75.quant",
    };
    for (const char * c : cands) {
        std::ifstream f(c, std::ios::binary);
        if (f) {
            return c;
        }
    }
    return "";
}

std::string find_bonsai() {
    if (const char * env = std::getenv("BONSAI_TEST_MODEL")) {
        std::ifstream f(env, std::ios::binary);
        if (f) {
            return env;
        }
    }
    const char * cands[] = {
        "models/Bonsai-2.5-27B.gguf",
        "models/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf",
        "../models/Bonsai-2.5-27B.gguf",
        "../models/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf",
        "transformers/models/Bonsai-2.5-27B.gguf",
        "../../transformers/models/Bonsai-2.5-27B.gguf",
    };
    for (const char * c : cands) {
        std::ifstream f(c, std::ios::binary);
        if (f) {
            return c;
        }
    }
    return "";
}

bool wanted_tensor(const std::string & name) {
    return name.rfind("blk.0.", 0) == 0 || name.rfind("blk.1.", 0) == 0 || name.rfind("blk.32.", 0) == 0 ||
           name.rfind("blk.63.", 0) == 0 || name == "token_embd.weight";
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0); // progress visible even on crash
    int failures = 0;
    // BONSAI_PRIMAL_ONLY=1: skip encode-side sections (synthetic + as-stored
    // roundtrip), measure only the shipped file vs GGUF un-rotated.
    // BONSAI_FULL=1: primal section covers ALL supported GGUF tensors with
    // no per-tensor element cap (chunked, bounded RAM) instead of the
    // blk.0/1/32/63+embed subset.
    const bool primal_only = std::getenv("BONSAI_PRIMAL_ONLY") != nullptr;
    const bool full_mode = std::getenv("BONSAI_FULL") != nullptr;

    if (!primal_only) {
    std::printf("=== exact-1.75 BPW formats: synthetic Gaussian cross-check (n=256 blocks) ===\n");
    {
        std::mt19937 rng(0x175175u);
        std::normal_distribution<float> gauss(0.0f, 1.0f);
        constexpr size_t kSynthElems = 256 * 2000;
        std::vector<float> w(kSynthElems);
        for (float & v : w) {
            v = gauss(rng);
        }
        for (const char * fname : kFormats) {
            quant::Format fmt;
            if (!find_format_by_name(fname, fmt)) {
                std::printf("  %-14s  UNKNOWN FORMAT NAME\n", fname);
                ++failures;
                continue;
            }
            accum acc;
            measure_roundtrip(fmt, w, acc);
            print_row(fname, acc);
            if (acc.blocks_ok == 0) {
                ++failures;
            }
        }
    }

    } // !primal_only (synthetic)

    const std::string path = find_bonsai();
    if (path.empty()) {
        std::printf("SKIP real-Bonsai section: no Bonsai GGUF found (set BONSAI_TEST_MODEL)\n");
        std::printf("%s\n", failures == 0 ? "PASS (synthetic only)" : "FAIL");
        return failures == 0 ? 0 : 1;
    }
    std::printf("=== exact-1.75 BPW formats on REAL Bonsai weights: %s ===\n", path.c_str());

    std::vector<gguf_tensor_info> tensors;
    uint64_t data_start = 0;
    HadamardMeta meta;
    if (!gguf_list_tensors(path, tensors, data_start, &meta)) {
        std::printf("FAIL: could not parse GGUF tensor infos from %s\n", path.c_str());
        return 1;
    }
    if (!primal_only) {
    std::vector<accum> accs(std::size(kFormats));
    size_t used_tensors = 0;
    int64_t total_elems = 0;
    for (const gguf_tensor_info & t : tensors) {
        if (used_tensors >= kMaxTensors || !wanted_tensor(t.name) || t.type != 42 /* Q2_0 */) {
            continue;
        }
        std::vector<float> w;
        if (!gguf_read_q2_0_prefix(path, data_start, t, kMaxElemsPerTensor, w)) {
            std::printf("FAIL: could not read tensor %s\n", t.name.c_str());
            ++failures;
            continue;
        }
        ++used_tensors;
        total_elems += static_cast<int64_t>(w.size());
        for (int f = 0; f < static_cast<int>(std::size(kFormats)); ++f) {
            quant::Format fmt;
            if (!find_format_by_name(kFormats[f], fmt)) {
                ++failures;
                continue;
            }
            measure_roundtrip(fmt, w, accs[static_cast<size_t>(f)]);
        }
    }
    std::printf("measured subset: %zu Q2_0 tensors (blk.0/1/32/63 + embed), %lld elements cap %lld/tensor\n",
                used_tensors, static_cast<long long>(total_elems), static_cast<long long>(kMaxElemsPerTensor));
    if (used_tensors == 0) {
        std::printf("FAIL: no matching Q2_0 tensors measured\n");
        return 1;
    }
    for (int f = 0; f < static_cast<int>(std::size(kFormats)); ++f) {
        print_row(kFormats[f], accs[static_cast<size_t>(f)]);
        if (accs[static_cast<size_t>(f)].blocks_ok == 0) {
            ++failures;
        }
    }
    } // !primal_only (as-stored encode sections)

    // ---- primal-basis section: output .quant vs GGUF un-rotated ----
    // BONSAI_PRIMAL_ONLY skips as-stored encode sections; BONSAI_FULL
    // covers every supported GGUF tensor chunked (no subset cap).
    {
        const std::string qpath = find_quant_file();
        if (qpath.empty()) {
            std::printf("SKIP primal-basis section: no output .quant found (set QUANT_TEST_FILE)\n");
        } else if (!meta.present) {
            std::printf("SKIP primal-basis section: no prism.hadamard metadata in GGUF\n");
        } else {
            quant::QuantReader reader(qpath);
            if (!reader.valid()) {
                std::printf("FAIL primal-basis: QuantReader could not validate %s\n", qpath.c_str());
                ++failures;
            } else {
                double sig = 0.0, se = 0.0;
                int64_t compared = 0;
                size_t used = 0;
                int64_t excluded_elems = 0;
                size_t excluded_tensors = 0;
                // Folded-basis output files store pre-rotation weights:
                // un-rotate the decoded side into the same primal basis as
                // the reference before comparing (orthogonal, so the NMSE
                // is the folded roundtrip NMSE preserved exactly).
                const bool folded_file =
                    (reader.header().flags & quant::QUANT_FLAG_HADAMARD_FOLDED) != 0;
                int64_t planned_elems = 0;
                for (const gguf_tensor_info & t : tensors) {
                    const bool type_ok = gguf_type_supported_full(t.type);
                    const bool wanted = full_mode ? type_ok : (wanted_tensor(t.name) && t.type == 42);
                    if (!wanted) {
                        if (full_mode && !type_ok) {
                            excluded_elems += t.numel;
                            ++excluded_tensors;
                        }
                        continue;
                    }
                    const int64_t in_dim0 = t.dims[0] > 0 ? t.dims[0] : 1;
                    const int64_t rows_total0 = t.numel / in_dim0;
                    const int64_t rows_cap0 =
                        full_mode ? rows_total0 : std::max<int64_t>(1, kMaxElemsPerTensor / in_dim0);
                    planned_elems += std::min(rows_total0, rows_cap0) * in_dim0;
                }
                int64_t next_progress = 500000000LL;
                for (const gguf_tensor_info & t : tensors) {
                    const bool type_ok = gguf_type_supported_full(t.type);
                    const bool wanted = full_mode ? type_ok : (wanted_tensor(t.name) && t.type == 42);
                    if (!wanted) {
                        continue;
                    }
                    const int64_t in_dim = t.dims[0] > 0 ? t.dims[0] : 1;
                    if (in_dim <= 0 || t.numel % in_dim != 0) {
                        std::printf("FAIL primal: tensor %s numel not divisible by in_dim\n", t.name.c_str());
                        ++failures;
                        continue;
                    }
                    const int64_t rows_total = t.numel / in_dim;
                    const int64_t rows_cap =
                        full_mode ? rows_total : std::max<int64_t>(1, kMaxElemsPerTensor / in_dim);
                    const int64_t rows_use = std::min(rows_total, rows_cap);
                    // Block-wise decode (not read_tensor): QuantReader caps
                    // whole-tensor reads at 256M weights, which token_embd
                    // (1.27B) exceeds by design.
                    uint32_t blk_start = 0, blk_count = 0;
                    if (!reader.tensor_blocks(t.name, blk_start, blk_count)) {
                        std::printf("FAIL primal: output tensor %s missing/unreadable\n", t.name.c_str());
                        ++failures;
                        continue;
                    }
                    const int64_t rows_per_chunk = std::max<int64_t>(1, (64ll << 20) / in_dim);
                    bool tensor_ok = true;
                    std::vector<float> blkout(256);
                    for (int64_t r0 = 0; r0 < rows_use && tensor_ok; r0 += rows_per_chunk) {
                        const int64_t r1 = std::min(rows_use, r0 + rows_per_chunk);
                        const int64_t e0 = r0 * in_dim, e1 = r1 * in_dim;
                        std::vector<float> ref;
                        if (!gguf_read_range(path, data_start, t, e0, e1, ref)) {
                            std::printf("FAIL primal: could not read tensor %s range\n", t.name.c_str());
                            ++failures;
                            tensor_ok = false;
                            break;
                        }
                        unrotate_inplace(ref, t.name, in_dim, meta);
                        std::vector<float> gotv(static_cast<size_t>(e1 - e0), 0.0f);
                        const uint32_t fb = static_cast<uint32_t>(e0 / 256);
                        const uint32_t lb = static_cast<uint32_t>((e1 + 255) / 256);
                        for (uint32_t b = fb; b < lb && b < blk_count; ++b) {
                            const quant::BlockData bd = reader.read_block(blk_start + b);
                            if (bd.num_weights == 0) {
                                continue;
                            }
                            quant::dequantize_block_all(bd.format, bd.indices.data(), bd.indices.size(),
                                                         bd.codebook.data(), bd.codebook.size(),
                                                         bd.num_weights, blkout.data());
                            const int64_t boff = static_cast<int64_t>(b) * 256;
                            const int64_t s0 = std::max<int64_t>(e0, boff);
                            const int64_t s1 = std::min<int64_t>(e1, boff + static_cast<int64_t>(bd.num_weights));
                            if (s1 > s0) {
                                std::memcpy(gotv.data() + (s0 - e0), blkout.data() + (s0 - boff),
                                            static_cast<size_t>(s1 - s0) * sizeof(float));
                            }
                        }
                        if (folded_file) {
                            unrotate_inplace(gotv, t.name, in_dim, meta);
                        }
                        for (int64_t i = 0; i < e1 - e0; ++i) {
                            const double r = ref[static_cast<size_t>(i)];
                            const double d = r - static_cast<double>(gotv[static_cast<size_t>(i)]);
                            sig += r * r;
                            se += d * d;
                        }
                        compared += (e1 - e0);
                        if (compared >= next_progress) {
                            std::fprintf(stderr, "[primal] %lld elems compared (%.2f%% of %lld)\n",
                                         static_cast<long long>(compared),
                                         100.0 * static_cast<double>(compared) /
                                             static_cast<double>(std::max<int64_t>(planned_elems, 1)),
                                         static_cast<long long>(planned_elems));
                            next_progress += 500000000LL;
                        }
                    }
                    if (tensor_ok) {
                        ++used;
                    }
                }
                if (full_mode && excluded_tensors > 0) {
                    std::printf("  excluded (unsupported GGUF types): %zu tensors, %lld elems\n",
                                excluded_tensors, static_cast<long long>(excluded_elems));
                }
                if (full_mode) {
                    std::printf("  coverage: %lld/%lld elems (%.4f%%)\n",
                                static_cast<long long>(compared), static_cast<long long>(planned_elems),
                                100.0 * static_cast<double>(compared) / static_cast<double>(std::max<int64_t>(planned_elems, 1)));
                }
                if (used == 0 || sig <= 0.0) {
                    std::printf("FAIL primal-basis: no tensors compared\n");
                    ++failures;
                } else {
                    const double psnr = 10.0 * std::log10(sig / se);
                    const double nmse_pct = 100.0 * se / sig;
                    std::printf("=== primal-basis quality: %s vs GGUF un-rotated (%zu tensors, %lld elems) ===\n",
                                qpath.c_str(), used, static_cast<long long>(compared));
                    std::printf("  Q_1_K_H (output file)  PSNR %7.2f dB   NMSE %6.3f%%   quality %6.2f%%\n",
                                psnr, nmse_pct, 100.0 - nmse_pct);
                }
            }
        }
    }
    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
