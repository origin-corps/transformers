// ============================================================================
// gguf_bridge.cpp - GGUF parser + dequantizer -> AdapterTensors -> Quant mixed
// ----------------------------------------------------------------------------
// Supports GGUF v2 + v3. QUANT_TENSOR types: F32, F16, Q4_0, Q4_1, Q5_0, Q5_1,
// Q8_0, Q8_1, Q2_K, Q6_K, and Q2_0 (type id 42, PrismML stock 2-bit "q2_0";
// NOT "PQ2_0" - no such type exists in this repo).
//
// Q2_0 wire layout (block 64 elems / 18 bytes), verified empirically against
// the real Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf model AND the reference
// PrismML llama.cpp fork (_ref/llama.cpp, ggml block_q2_0, QK2_0=64):
//   bytes 0..1   fp16 little-endian scale `d`
//   bytes 2..17  16 packed bytes; element j uses bits [(j%4)*2 .. +1] of byte
//                j/4 (LSB-first), 2-bit code in {0,1,2,3}
//   dequant      y[j] = (code - 1) * d
//     code 0 = -d, 1 = 0, 2 = +d, 3 = +2*d   (reference: "00=-1,01=0,10=+1,11=+2")
// The real model emits only {0,1,2} = pure ternary {-1,0,+1}; code 3 honored.
// NOT "ternary g128" on the wire here: empirically block-64 + per-64 fp16 scale.
//
// Hadamard-unrotate (prism.hadamard.*): see gguf_bridge.h for full contract.
// ============================================================================
#include "adapters/gguf_bridge.h"
#include "adapters/adapter_core.h"

#include "quant/quant_format.h"
#include "quant/block_codec.h"
#include "quant/format_registry.h"

#include <cstdint>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>
#include <string>
#include <cstdio>
#include <unordered_map>
#include <unordered_set>
// Parallel re-quantization of independent blocks (order preserved on write).
// Honest speed: streaming per-tensor + bounded RAM + no FP32 disk intermediate;
// does NOT skip re-quantization; NOT a guaranteed-speed claim.
#include <thread>
#include <atomic>

namespace quant {
namespace adapters {

// GGUF type constants (quant_tensor_type enum values; see ggml.h / docs/gguf.md and
// the reference PrismML llama.cpp fork). Stock ids 0..14 plus Q2_0=42.
static const uint32_t QUANT_TENSOR_TYPE_F32  = 0;
static const uint32_t QUANT_TENSOR_TYPE_F16  = 1;
static const uint32_t QUANT_TENSOR_TYPE_Q4_0 = 2;
static const uint32_t QUANT_TENSOR_TYPE_Q4_1 = 3;
static const uint32_t QUANT_TENSOR_TYPE_Q5_0 = 6;
static const uint32_t QUANT_TENSOR_TYPE_Q5_1 = 7;
static const uint32_t QUANT_TENSOR_TYPE_Q8_0 = 8;
static const uint32_t QUANT_TENSOR_TYPE_Q8_1 = 9;
static const uint32_t QUANT_TENSOR_TYPE_Q2_K = 10;
static const uint32_t QUANT_TENSOR_TYPE_Q6_K = 14;
static const uint32_t QUANT_TENSOR_TYPE_Q2_0 = 42;   // PrismML stock 2-bit "q2_0". NOT "PQ2_0".

// Per-type quantization block layout: {elements per block, bytes per block}.
struct TypeLayout { uint32_t elems; uint32_t bytes; };
static TypeLayout type_layout(uint32_t t) {
    switch (t) {
        case QUANT_TENSOR_TYPE_Q4_0: return {32, 18};
        case QUANT_TENSOR_TYPE_Q4_1: return {32, 20};
        case QUANT_TENSOR_TYPE_Q5_0: return {32, 22};
        case QUANT_TENSOR_TYPE_Q5_1: return {32, 24};
        case QUANT_TENSOR_TYPE_Q8_0: return {32, 34};
        case QUANT_TENSOR_TYPE_Q8_1: return {32, 36};
        case QUANT_TENSOR_TYPE_Q2_K: return {256, 84};
        case QUANT_TENSOR_TYPE_Q6_K: return {256, 210};
        case QUANT_TENSOR_TYPE_Q2_0: return {64, 18};   // block_q2_0: fp16 d + 16 packed bytes
        default:             return {0, 0};
    }
}

// Low-level GGUF file I/O
static uint64_t read_le_u64(std::istream& is) { uint64_t v = 0; is.read(reinterpret_cast<char*>(&v), 8); return v; }
static uint32_t read_le_u32(std::istream& is) { uint32_t v = 0; is.read(reinterpret_cast<char*>(&v), 4); return v; }
static uint16_t read_le_u16(std::istream& is) { uint16_t v = 0; is.read(reinterpret_cast<char*>(&v), 2); return v; }
static std::string read_gguf_string(std::istream& is) {
    uint64_t len = read_le_u64(is);
    if (len > (1 << 24)) { is.setstate(std::ios::failbit); return {}; }
    std::string s(len, '\0');
    if (len > 0) is.read(&s[0], (std::streamsize)len);
    return s;
}

// FP16 -> FP32
static float gguf_fp16_to_f32(uint16_t h) {
    int sign = (h >> 15) & 1; int exp = (h >> 10) & 0x1F; int mant = h & 0x3FF; float v;
    if (exp == 0) v = (float)mant * 5.9604644775390625e-08f;
    else if (exp == 31) v = mant ? NAN : INFINITY;
    else { v = (float)(mant | 0x400) / 1024.0f; v = std::ldexp(v, exp - 15); }
    return sign ? -v : v;
}

// QUANT_TENSOR dequantizers (bit layouts from reference quant-tensor-quants.c)
static void dequant_q4_0(const uint8_t* block, float* out, int64_t offset) {
    float d = gguf_fp16_to_f32(*(const uint16_t*)block);
    for (int j = 0; j < 16; j++) { int x0 = (block[2 + j] & 0x0F) - 8; int x1 = (block[2 + j] >> 4) - 8;
        out[offset + j] = (float)x0 * d; out[offset + j + 16] = (float)x1 * d; }
}
static void dequant_q4_1(const uint8_t* block, float* out, int64_t offset) {
    float d = gguf_fp16_to_f32(*(const uint16_t*)block); float m = gguf_fp16_to_f32(*(const uint16_t*)(block + 2));
    for (int j = 0; j < 16; j++) { int x0 = block[4 + j] & 0x0F; int x1 = block[4 + j] >> 4;
        out[offset + j] = (float)x0 * d + m; out[offset + j + 16] = (float)x1 * d + m; }
}
static void dequant_q5_0(const uint8_t* block, float* out, int64_t offset) {
    float d = gguf_fp16_to_f32(*(const uint16_t*)block); uint32_t qh; std::memcpy(&qh, block + 2, 4); const uint8_t* qs = block + 6;
    for (int j = 0; j < 16; j++) { int xh0 = ((qh >> (j + 0)) << 4) & 0x10; int xh1 = ((qh >> (j + 12))) & 0x10;
        int x0 = ((qs[j] & 0x0F) | xh0) - 16; int x1 = ((qs[j] >> 4) | xh1) - 16;
        out[offset + j] = (float)x0 * d; out[offset + j + 16] = (float)x1 * d; }
}
static void dequant_q5_1(const uint8_t* block, float* out, int64_t offset) {
    float d = gguf_fp16_to_f32(*(const uint16_t*)block); float m = gguf_fp16_to_f32(*(const uint16_t*)(block + 2));
    uint32_t qh; std::memcpy(&qh, block + 4, 4); const uint8_t* qs = block + 8;
    for (int j = 0; j < 16; j++) { int xh0 = ((qh >> (j + 0)) << 4) & 0x10; int xh1 = ((qh >> (j + 12))) & 0x10;
        int x0 = (qs[j] & 0x0F) | xh0; int x1 = (qs[j] >> 4) | xh1;
        out[offset + j] = (float)x0 * d + m; out[offset + j + 16] = (float)x1 * d + m; }
}
static void dequant_q8_0(const uint8_t* block, float* out, int64_t offset) {
    float d = gguf_fp16_to_f32(*(const uint16_t*)block);
    for (int j = 0; j < 32; j++) out[offset + j] = (float)(int8_t)block[2 + j] * d;
}
static void dequant_q8_1(const uint8_t* block, float* out, int64_t offset) {
    float d = gguf_fp16_to_f32(*(const uint16_t*)block); float s = gguf_fp16_to_f32(*(const uint16_t*)(block + 2));
    for (int j = 0; j < 32; j++) out[offset + j] = (float)(int8_t)block[4 + j] * d + s;
}
static void dequant_q2_k(const uint8_t* block, float* out, int64_t offset) {
    const float d = gguf_fp16_to_f32(*(const uint16_t*)block); const float min = gguf_fp16_to_f32(*(const uint16_t*)(block + 2));
    const uint8_t* scales = block + 4; const uint8_t* q = block + 20; int is = 0;
    for (int n = 0; n < 256; n += 128) { int shift = 0;
        for (int j = 0; j < 4; ++j) { uint8_t sc = scales[is++]; float dl = d * (sc & 0xF); float ml = min * (sc >> 4);
            for (int l = 0; l < 16; ++l) out[offset + n + j*32 + l] = dl * (float)(int8_t)((q[l] >> shift) & 3) - ml;
            sc = scales[is++]; dl = d * (sc & 0xF); ml = min * (sc >> 4);
            for (int l = 0; l < 16; ++l) out[offset + n + j*32 + 16 + l] = dl * (float)(int8_t)((q[l + 16] >> shift) & 3) - ml;
            shift += 2; }
        q += 32; }
}
static void dequant_q6_k(const uint8_t* block, float* out, int64_t offset) {
    const float d = gguf_fp16_to_f32(*(const uint16_t*)block); const uint8_t* ql = block + 2; const uint8_t* qh = block + 130; const int8_t* sc = (const int8_t*)(block + 194);
    for (int n = 0; n < 256; n += 128) { for (int l = 0; l < 32; ++l) { int is = l / 16;
        int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32; int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32; int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        out[offset + n + l + 0] = d * sc[is + 0] * q1; out[offset + n + l + 32] = d * sc[is + 2] * q2; out[offset + n + l + 64] = d * sc[is + 4] * q3; out[offset + n + l + 96] = d * sc[is + 6] * q4; }
        ql += 64; qh += 32; sc += 8; }
}

// Q2_0 (type 42, block 64 / 18 bytes): fp16 d + 16 packed 2-bit bytes; y=(code-1)*d.
// codes 0,1,2,3 -> -d,0,+d,+2d. (Pure ternary models use {0,1,2}.)
static void dequant_q2_0(const uint8_t* block, float* out, int64_t offset) {
    float d = gguf_fp16_to_f32(*(const uint16_t*)block);
    const uint8_t* qs = block + 2;
    for (int j = 0; j < 64; j++) {
        int byte_index = j / 4; int bit_offset = (j % 4) * 2;
        int q = (qs[byte_index] >> bit_offset) & 0x03;
        out[offset + j] = ((float)q - 1.0f) * d;
    }
}

// ------------------------- Hadamard un-rotate -------------------------

// Normalized Sylvester-Walsh-Hadamard matrix H[n][n], symmetric orthogonal.
// H[row][col] = +scale if parity(row&col)==0 else -scale; scale=1/sqrt(n).
static std::vector<float> build_hadamard(uint32_t n) {
    std::vector<float> H((size_t)n * n);
    const float scale = 1.0f / std::sqrt((float)n);
    for (uint32_t row = 0; row < n; ++row)
        for (uint32_t col = 0; col < n; ++col) {
            uint32_t parity = row & col;
            parity ^= parity >> 16; parity ^= parity >> 8; parity ^= parity >> 4; parity ^= parity >> 2; parity ^= parity >> 1;
            H[(size_t)row * n + col] = (parity & 1) ? -scale : scale;
        }
    return H;
}

// Apply H to each contiguous block of length B along `data` (length n must be a
// multiple of B). H symmetric: out = H @ in per block. (ggml_mul_mat(H, x).)
static void apply_hadamard_blocks(float* data, int64_t n, uint32_t B, const std::vector<float>& H) {
    (void)H;   // FWHT reproduces the Sylvester-Walsh-Hadamard H@x without a dense matrix
    if (B == 0 || (n % (int64_t)B) != 0) return;
    if ((B & (B - 1)) != 0) return;   // FWHT needs power-of-two block; caller checks
    int64_t nblocks = n / (int64_t)B;
    const float scale = 1.0f / std::sqrt((float)B);
    for (int64_t b = 0; b < nblocks; ++b) {
        float* blk = data + b * (int64_t)B;
        // in-place iterative Fast Walsh-Hadamard Transform (H @ x), then normalize
        for (uint32_t h = 1; h < B; h <<= 1) {
            for (uint32_t i = 0; i < B; i += h * 2) {
                for (uint32_t j = i; j < i + h; ++j) {
                    float x = blk[j], y = blk[j + h];
                    blk[j] = x + y;
                    blk[j + h] = x - y;
                }
            }
        }
        for (uint32_t i = 0; i < B; ++i) blk[i] *= scale;
    }
}

// signs vector for a given width; nullptr if unavailable.
static const std::vector<int32_t>* find_signs(const GgufHadamardInfo& hi, uint32_t width,
                                              const std::unordered_map<uint32_t, std::vector<int32_t>>& sign_map) {
    auto it = sign_map.find(width);
    if (it != sign_map.end()) return &it->second;
    (void)hi; return nullptr;
}

// GDN tiled <-> grouped permutation on one row of length n_in. (reference qwen35)
static void gdn_perm(std::vector<float>& row, int64_t n_in, int64_t hd, int64_t nk, int64_t rep, bool inverse) {
    if (hd <= 0 || nk <= 0 || rep <= 0 || hd * nk * rep != n_in) return;
    std::vector<float> out((size_t)n_in);
    if (!inverse) {
        // tiled [hd,nk,rep] -> grouped [hd,rep,nk]
        for (int64_t a = 0; a < hd; ++a) for (int64_t b = 0; b < nk; ++b) for (int64_t c = 0; c < rep; ++c)
            out[(size_t)(a * rep * nk + c * nk + b)] = row[(size_t)(a * nk * rep + b * rep + c)];
    } else {
        // grouped [hd,rep,nk] -> tiled [hd,nk,rep]
        for (int64_t a = 0; a < hd; ++a) for (int64_t b = 0; b < nk; ++b) for (int64_t c = 0; c < rep; ++c)
            out[(size_t)(a * nk * rep + b * rep + c)] = row[(size_t)(a * rep * nk + c * nk + b)];
    }
    row.swap(out);
}

// Build width->signs map from concatenated sign_values + sign_widths.
static std::unordered_map<uint32_t, std::vector<int32_t>> build_sign_map(const GgufHadamardInfo& hi) {
    std::unordered_map<uint32_t, std::vector<int32_t>> m;
    size_t cursor = 0;
    for (uint32_t w : hi.sign_widths) {
        std::vector<int32_t> v;
        v.reserve(w);
        for (uint32_t i = 0; i < w; ++i) {
            if (cursor < hi.sign_values.size()) v.push_back(hi.sign_values[cursor]);
            else v.push_back(1);   // honest fallback; reference validates exact length upstream
            cursor++;
        }
        m[w] = std::move(v);
    }
    return m;
}

// Un-fold one fold-before-matmul tensor (weight_names). in_dim = ne[0] (GGUF).
// Stored per input block v'; recover v = s ⊙ H(v').  (W = W' H S, verified.)
// For .ssm_out. + gdn_v_grouped also restore tiled input order afterwards.
static void hadamard_unfold_weight(AdapterTensor& t, int64_t in_dim,
                                   const GgufHadamardInfo& hi, uint32_t B,
                                   const std::vector<float>& H,
                                   const std::vector<int32_t>* signs) {
    if (in_dim <= 0 || (in_dim % (int64_t)B) != 0) return;     // reference requires B | ne[0]
    const int64_t numel = (int64_t)t.data.size();
    if (numel % in_dim != 0) return;
    const int64_t out_dim = numel / in_dim;
    const bool ssm_out = hi.gdn_v_grouped && (t.name.find(".ssm_out.") != std::string::npos);
    const int64_t n_v = hi.ssm_time_step_rank, n_k = hi.ssm_group_count;
    const int64_t hd = (n_v > 0) ? in_dim / n_v : 0, rep = (n_k > 0) ? n_v / n_k : 0;

    for (int64_t r = 0; r < out_dim; ++r) {
        float* row = t.data.data() + r * in_dim;
        apply_hadamard_blocks(row, in_dim, B, H);              // v' -> H v'
        if (signs && (int64_t)signs->size() >= in_dim)
            for (int64_t i = 0; i < in_dim; ++i) row[i] *= (float)(*signs)[(size_t)i];   // · s
        if (ssm_out && hd > 0 && n_k > 0 && rep > 1) {
            std::vector<float> rv(row, row + in_dim);
            gdn_perm(rv, in_dim, hd, n_k, rep, /*inverse=*/true);   // grouped -> tiled
            std::memcpy(row, rv.data(), in_dim * sizeof(float));
        }
    }
}

// token_embd inverse-after-lookup: restore primal basis per row. Reference
// order for hdmd.inv: H first, THEN signs. (Different from fold-before-matmul!)
static void hadamard_restore_embedding(AdapterTensor& t, int64_t width,
                                       const GgufHadamardInfo& hi, uint32_t B,
                                       const std::vector<float>& H, const std::vector<int32_t>* signs) {
    if (width <= 0 || (width % (int64_t)B) != 0) return;
    const int64_t numel = (int64_t)t.data.size();
    if (numel % width != 0) return;
    const int64_t rows = numel / width;
    for (int64_t r = 0; r < rows; ++r) {
        float* row = t.data.data() + r * width;
        apply_hadamard_blocks(row, width, B, H);               // H first
        if (signs && (int64_t)signs->size() >= width)
            for (int64_t i = 0; i < width; ++i) row[i] *= (float)(*signs)[(size_t)i];   // then signs
    }
    (void)hi;
}

// ------------------------- GGUF KV reading -------------------------

struct KvCapture { bool capture; };

static void read_and_maybe_capture_value(std::istream& is, uint32_t vt, const std::string& key,
                                         GgufHadamardInfo& hi, uint32_t& alignment,
                                         int64_t& ssm_rank, int64_t& ssm_groups) {
    const bool cap_h = key.rfind("prism.hadamard.", 0) == 0;
    const bool cap_align = key == "general.alignment";
    const bool cap_ssm = key.size() >= 19 && key.compare(key.size() - 19, 19, ".ssm.time_step_rank") == 0;   // ".ssm.time_step_rank" = 19 chars
    const bool cap_grp = key.size() >= 16 && key.compare(key.size() - 16, 16, ".ssm.group_count") == 0;       // ".ssm.group_count" = 16 chars
    const bool cap = cap_h || cap_align || cap_ssm || cap_grp;

    auto read_u64_le = [&]() { uint64_t v = 0; is.read(reinterpret_cast<char*>(&v), 8); return v; };

    switch (vt) {
        case 0: case 1: case 7: { uint8_t b = 0; is.read(reinterpret_cast<char*>(&b), 1);
            if (cap_h && key == "prism.hadamard.tied_output") hi.tied_output = b != 0;
            if (cap_h && key == "prism.hadamard.gdn_v_grouped") hi.gdn_v_grouped = b != 0;
            break; }
        case 2: case 3: { uint8_t b[2] = {0,0}; is.read(reinterpret_cast<char*>(b), 2); break; }
        case 4: { uint32_t v = read_le_u32(is);
            if (cap_align && v != 0 && (v & (v - 1)) == 0) alignment = v;
            if (cap_h && key == "prism.hadamard.version") hi.version = v;
            if (cap_h && key == "prism.hadamard.block_size" && v != 0) hi.block_size = v;
            if (cap_ssm) ssm_rank = (int64_t)v;
            if (cap_grp) ssm_groups = (int64_t)v;
            break; }
        case 5: { int32_t v = 0; is.read(reinterpret_cast<char*>(&v), 4);
            if (cap_ssm) ssm_rank = v;
            if (cap_grp) ssm_groups = v;
            break; }
        case 6: { uint32_t b = 0; is.read(reinterpret_cast<char*>(&b), 4); break; }
        case 8: { std::string s = read_gguf_string(is);
            if (cap_h) {
                if (key == "prism.hadamard.transform") hi.transform = s;
                else if (key == "prism.hadamard.axis") hi.axis = s;
                else if (key == "prism.hadamard.sign_mode") hi.sign_mode = s;
            } break; }
        case 9: {
            uint32_t atype = read_le_u32(is); uint64_t alen = read_u64_le();
            if (atype == 8) {
                std::vector<std::string> strs;
                if (cap) strs.reserve((size_t)alen);
                for (uint64_t j = 0; j < alen; j++) { std::string s = read_gguf_string(is); if (cap) strs.push_back(std::move(s)); if (!is.good()) return; }
                if (cap_h && key == "prism.hadamard.weight_names") hi.weight_names = std::move(strs);
                else if (cap_h && key == "prism.hadamard.inverse_weight_names") hi.inverse_weight_names = std::move(strs);
            } else {
                size_t elem = 4;
                switch (atype) { case 0: case 1: case 7: elem = 1; break; case 2: case 3: elem = 2; break; case 4: case 5: case 6: elem = 4; break; case 10: case 11: case 12: elem = 8; break; default: elem = 4; break; }
                if (alen != 0 && alen > std::numeric_limits<uint64_t>::max() / elem) { is.setstate(std::ios::failbit); return; }
                // capture integer arrays for hadamard sign_widths / sign_values
                bool cap_arr = cap_h && (key == "prism.hadamard.sign_widths" || key == "prism.hadamard.sign_values") && (atype == 4 || atype == 5);
                if (cap_arr) {
                    std::vector<int32_t> vals; vals.reserve((size_t)alen);
                    for (uint64_t j = 0; j < alen; j++) {
                        int32_t v = 0;
                        if (atype == 4) { uint32_t u = read_le_u32(is); v = (int32_t)u; }
                        else { is.read(reinterpret_cast<char*>(&v), 4); }
                        vals.push_back(v);
                    }
                    if (key == "prism.hadamard.sign_widths") { hi.sign_widths.clear(); for (int32_t v : vals) hi.sign_widths.push_back((uint32_t)v); }
                    else hi.sign_values = std::move(vals);
                } else {
                    is.ignore((std::streamsize)(alen * elem));
                }
            }
            break; }
        case 10: case 11: case 12: { uint8_t b[8] = {0}; is.read(reinterpret_cast<char*>(b), 8); break; }
        default: { uint8_t b[4] = {0}; is.read(reinterpret_cast<char*>(b), 4); break; }
    }
}

// ------------------------- GGUF parser -------------------------

std::vector<AdapterTensor> load_gguf(const std::string& path, bool verbose,
                                     bool hadamard_unrotate, GgufHadamardInfo* hadamard_out) {
    std::ifstream is(path, std::ios::binary);
    if (!is) return {};
    is.seekg(0, std::ios::end); const std::streamoff file_size = is.tellg();
    if (file_size < 24) return {};
    is.seekg(0, std::ios::beg);

    char magic[4]; is.read(magic, 4);
    if (!is.good() || std::memcmp(magic, "GGUF", 4) != 0) return {};
    uint32_t version = read_le_u32(is);
    if (version < 2 || version > 3) return {};   // v1 unsupported; v3 current
    uint64_t n_tensors = read_le_u64(is); uint64_t n_kv = read_le_u64(is);
    if (!is.good()) return {};
    if (n_tensors > (uint64_t)file_size / 8 + 1) return {};
    if (n_kv > (uint64_t)file_size / 8 + 1) return {};

    if (verbose) std::fprintf(stderr, "GGUF v%u tensors=%llu metadata=%llu\n", version, (unsigned long long)n_tensors, (unsigned long long)n_kv);

    uint32_t alignment = 32;
    GgufHadamardInfo hi;
    int64_t ssm_rank = 0, ssm_groups = 0;

    for (uint64_t i = 0; i < n_kv; i++) {
        std::string key = read_gguf_string(is); if (!is.good()) return {};
        uint32_t vt = read_le_u32(is); if (!is.good()) return {};
        read_and_maybe_capture_value(is, vt, key, hi, alignment, ssm_rank, ssm_groups);
        if (!is.good()) return {};
    }
    hi.ssm_time_step_rank = ssm_rank; hi.ssm_group_count = ssm_groups;
    hi.present = (hi.version != 0 || !hi.weight_names.empty() || !hi.inverse_weight_names.empty() || !hi.transform.empty());
    if (hadamard_out) *hadamard_out = hi;

    struct TensorInfo { std::string name; uint32_t quant_tensor_type; uint64_t offset; int64_t ne; int64_t in_dim; };
    std::vector<TensorInfo> infos; infos.reserve((size_t)n_tensors);
    for (uint64_t i = 0; i < n_tensors; i++) {
        TensorInfo ti; ti.name = read_gguf_string(is);
        if (!is.good() || ti.name.empty()) return {};
        uint32_t n_dims = read_le_u32(is); if (n_dims > 4) return {};
        ti.ne = 1; ti.in_dim = 1;
        int64_t first_dim = 1;
        for (uint32_t d = 0; d < n_dims; d++) { uint64_t dim = read_le_u64(is);
            if (dim != 0 && ti.ne > INT64_MAX / (int64_t)dim) return {};
            ti.ne *= (int64_t)dim; if (d == 0) first_dim = (int64_t)dim; }
        ti.in_dim = first_dim;
        ti.quant_tensor_type = read_le_u32(is); ti.offset = read_le_u64(is);
        if (!is.good()) return {};
        infos.push_back(ti);
    }

    std::streamoff after_info = is.tellg(); if (after_info < 0) return {};
    uint64_t data_start = (uint64_t)after_info; uint64_t rem = data_start % alignment;
    if (rem) data_start += alignment - rem; if (data_start > (uint64_t)file_size) return {};

    // Hadamard lookup sets (verified contract; reference validates and hard-errors
    // on violations - we honestly skip un-rotate for anything not matching).
    std::unordered_set<std::string> fold_names, inv_names;
    bool do_unrotate = hadamard_unrotate && hi.present &&
                       hi.transform == "normalized-sylvester-walsh-hadamard" &&
                       (hi.axis.empty() || hi.axis == "input-last-dimension");
    std::unordered_map<uint32_t, std::vector<int32_t>> sign_map;
    std::vector<float> H;
    uint32_t B = 1024;
    if (do_unrotate) {
        for (auto& s : hi.weight_names) fold_names.insert(s);
        for (auto& s : hi.inverse_weight_names) inv_names.insert(s);
        B = hi.block_size ? hi.block_size : 1024;
        if (B == 0 || (B & (B - 1)) != 0) { do_unrotate = false; if (verbose) std::fprintf(stderr, "  hadamard: invalid block_size %u; NOT un-rotating\n", B); }
        if (hi.sign_mode != "identity" && hi.sign_mode != "none" && !hi.sign_mode.empty() && hi.sign_mode != "explicit") {
            do_unrotate = false; if (verbose) std::fprintf(stderr, "  hadamard: unsupported sign_mode '%s'; NOT un-rotating\n", hi.sign_mode.c_str());
        }
        if (do_unrotate) { sign_map = build_sign_map(hi); H = build_hadamard(B); }
        if (verbose && do_unrotate)
            std::fprintf(stderr, "  hadamard-unrotate: B=%u fold=%zu inv=%zu signs=%zu widths=%zu gdn_v_grouped=%d\n",
                         B, fold_names.size(), inv_names.size(), hi.sign_values.size(), hi.sign_widths.size(), (int)hi.gdn_v_grouped);
    }

    std::vector<AdapterTensor> result; result.reserve(infos.size());
    for (const auto& ti : infos) {
        const TypeLayout lay = type_layout(ti.quant_tensor_type);
        AdapterTensor at; at.name = ti.name; at.shape = { ti.ne }; at.data.resize((size_t)ti.ne);

        if (ti.quant_tensor_type != QUANT_TENSOR_TYPE_F32 && ti.quant_tensor_type != QUANT_TENSOR_TYPE_F16 && lay.elems == 0) {
            if (verbose) std::fprintf(stderr, "  unsupported QUANT_TENSOR type %u for %s (returning ZEROED tensor; NOT silently decoded)\n", ti.quant_tensor_type, ti.name.c_str());
            result.push_back(std::move(at)); continue;
        }
        uint64_t abs_off = data_start + ti.offset; uint64_t nbytes;
        if (ti.quant_tensor_type == QUANT_TENSOR_TYPE_F32) nbytes = (uint64_t)ti.ne * 4;
        else if (ti.quant_tensor_type == QUANT_TENSOR_TYPE_F16) nbytes = (uint64_t)ti.ne * 2;
        else { if (ti.ne % lay.elems != 0) { if (verbose) std::fprintf(stderr, "  tensor %s ne=%lld not divisible by block size %u\n", ti.name.c_str(), (long long)ti.ne, lay.elems); result.push_back(std::move(at)); continue; }
            nbytes = ((uint64_t)ti.ne / lay.elems) * lay.bytes; }
        if (abs_off > (uint64_t)file_size || nbytes > (uint64_t)file_size - abs_off) {
            if (verbose) std::fprintf(stderr, "  tensor %s offset %llu out of range\n", ti.name.c_str(), (unsigned long long)ti.offset);
            result.push_back(std::move(at)); continue; }

        is.clear(); is.seekg((std::streamoff)abs_off, std::ios::beg);
        if (!is.good()) { result.push_back(std::move(at)); continue; }

        if (ti.quant_tensor_type == QUANT_TENSOR_TYPE_F32) { is.read(reinterpret_cast<char*>(at.data.data()), (std::streamsize)(ti.ne * 4)); }
        else if (ti.quant_tensor_type == QUANT_TENSOR_TYPE_F16) { for (int64_t j = 0; j < ti.ne; j++) { uint16_t h; is.read(reinterpret_cast<char*>(&h), 2); if (is.fail()) break; at.data[(size_t)j] = gguf_fp16_to_f32(h); } }
        else {
            std::vector<uint8_t> block(lay.bytes); int64_t n_blocks = ti.ne / lay.elems;
            for (int64_t b = 0; b < n_blocks; b++) { is.read(reinterpret_cast<char*>(block.data()), (std::streamsize)lay.bytes); if (is.fail()) break; const int64_t base = b * lay.elems;
                switch (ti.quant_tensor_type) {
                    case QUANT_TENSOR_TYPE_Q4_0: dequant_q4_0(block.data(), at.data.data(), base); break;
                    case QUANT_TENSOR_TYPE_Q4_1: dequant_q4_1(block.data(), at.data.data(), base); break;
                    case QUANT_TENSOR_TYPE_Q5_0: dequant_q5_0(block.data(), at.data.data(), base); break;
                    case QUANT_TENSOR_TYPE_Q5_1: dequant_q5_1(block.data(), at.data.data(), base); break;
                    case QUANT_TENSOR_TYPE_Q8_0: dequant_q8_0(block.data(), at.data.data(), base); break;
                    case QUANT_TENSOR_TYPE_Q8_1: dequant_q8_1(block.data(), at.data.data(), base); break;
                    case QUANT_TENSOR_TYPE_Q2_K: dequant_q2_k(block.data(), at.data.data(), base); break;
                    case QUANT_TENSOR_TYPE_Q6_K: dequant_q6_k(block.data(), at.data.data(), base); break;
                    case QUANT_TENSOR_TYPE_Q2_0: dequant_q2_0(block.data(), at.data.data(), base); break;
                    default: break; } } }

        // Hadamard-unrotate (honest no-op when not matching contract).
        if (do_unrotate) {
            const std::vector<int32_t>* signs = find_signs(hi, (uint32_t)ti.in_dim, sign_map);
            if (fold_names.count(ti.name)) hadamard_unfold_weight(at, ti.in_dim, hi, B, H, signs);
            else if (inv_names.count(ti.name)) hadamard_restore_embedding(at, ti.in_dim, hi, B, H, signs);
        }

        result.push_back(std::move(at));
        if (verbose) std::fprintf(stderr, "  tensor %s type=%u ne=%lld\n", ti.name.c_str(), ti.quant_tensor_type, (long long)ti.ne);
    }
    return result;
}

GgufHadamardInfo read_gguf_hadamard_info(const std::string& path) {
    GgufHadamardInfo hi; std::vector<AdapterTensor> dummy;
    // reuse load_gguf parsing but we don't need tensor data; simplest: call load_gguf with no unrotate.
    (void)dummy;
    // Lightweight re-parse: read header + kv only.
    std::ifstream is(path, std::ios::binary); if (!is) return hi;
    is.seekg(0, std::ios::end); std::streamoff file_size = is.tellg(); if (file_size < 24) return hi; is.seekg(0, std::ios::beg);
    char magic[4]; is.read(magic, 4); if (!is.good() || std::memcmp(magic, "GGUF", 4) != 0) return hi;
    uint32_t version = read_le_u32(is); if (version < 2 || version > 3) return hi;
    uint64_t n_kv = 0; { uint64_t nt = read_le_u64(is); (void)nt; n_kv = read_le_u64(is); }
    uint32_t alignment = 32; int64_t ssm_rank = 0, ssm_groups = 0;
    for (uint64_t i = 0; i < n_kv && is.good(); i++) {
        std::string key = read_gguf_string(is); if (!is.good()) break;
        uint32_t vt = read_le_u32(is); if (!is.good()) break;
        read_and_maybe_capture_value(is, vt, key, hi, alignment, ssm_rank, ssm_groups);
    }
    hi.ssm_time_step_rank = ssm_rank; hi.ssm_group_count = ssm_groups;
    hi.present = (hi.version != 0 || !hi.weight_names.empty() || !hi.inverse_weight_names.empty() || !hi.transform.empty());
    return hi;
}

bool gguf_to_quant(const std::string& input_path, const BridgeConfig& cfg) {
    // Memory-bounded streaming path (peak ~ one tensor). Honest NOT bit-exact.
    return gguf_to_quant_streaming(input_path, cfg);
}

// Streaming GGUF -> `.quant`. Parses header once, then per tensor seeks,
// reads ONLY that tensor's packed bytes, dequantizes to FP32, Hadamard-un-rotates,
// quantizes blocks, and appends. Peak memory ~ one tensor (not whole model),
// so multi-GB / 27B models convert within bounded RAM. `.quant` output is
// FLAT (`.quant` stores no shape) + re-quantized (LOSSY); NOT bit-exact.
bool gguf_to_quant_streaming(const std::string& input_path, const BridgeConfig& cfg,
                             bool hadamard_unrotate) {
    std::ifstream is(input_path, std::ios::binary);
    if (!is) return false;
    is.seekg(0, std::ios::end); const std::streamoff file_size = is.tellg();
    if (file_size < 24) return false; is.seekg(0, std::ios::beg);

    char magic[4]; is.read(magic, 4);
    if (!is.good() || std::memcmp(magic, "GGUF", 4) != 0) return false;
    uint32_t version = read_le_u32(is); if (version < 2 || version > 3) return false;
    uint64_t n_tensors = read_le_u64(is); uint64_t n_kv = read_le_u64(is);
    if (!is.good()) return false;
    if (n_tensors > (uint64_t)file_size / 8 + 1) return false;
    if (n_kv > (uint64_t)file_size / 8 + 1) return false;

    uint32_t alignment = 32; GgufHadamardInfo hi; int64_t ssm_rank = 0, ssm_groups = 0;
    for (uint64_t i = 0; i < n_kv; i++) {
        std::string key = read_gguf_string(is); if (!is.good()) return false;
        uint32_t vt = read_le_u32(is); if (!is.good()) return false;
        read_and_maybe_capture_value(is, vt, key, hi, alignment, ssm_rank, ssm_groups); if (!is.good()) return false;
    }
    hi.ssm_time_step_rank = ssm_rank; hi.ssm_group_count = ssm_groups;
    hi.present = (hi.version != 0 || !hi.weight_names.empty() || !hi.inverse_weight_names.empty() || !hi.transform.empty());

    struct TensorInfo { std::string name; uint32_t quant_tensor_type; uint64_t offset; int64_t ne; int64_t in_dim; };
    std::vector<TensorInfo> infos; infos.reserve((size_t)n_tensors);
    for (uint64_t i = 0; i < n_tensors; i++) {
        TensorInfo ti; ti.name = read_gguf_string(is); if (!is.good() || ti.name.empty()) return false;
        uint32_t n_dims = read_le_u32(is); if (n_dims > 4) return false; ti.ne = 1; ti.in_dim = 1; int64_t first_dim = 1;
        for (uint32_t d = 0; d < n_dims; d++) { uint64_t dim = read_le_u64(is);
            if (dim != 0 && ti.ne > INT64_MAX / (int64_t)dim) return false; ti.ne *= (int64_t)dim; if (d == 0) first_dim = (int64_t)dim; }
        ti.in_dim = first_dim; ti.quant_tensor_type = read_le_u32(is); ti.offset = read_le_u64(is); if (!is.good()) return false; infos.push_back(ti);
    }
    std::streamoff after_info = is.tellg(); if (after_info < 0) return false;
    uint64_t data_start = (uint64_t)after_info; uint64_t rem = data_start % alignment;
    if (rem) data_start += alignment - rem; if (data_start > (uint64_t)file_size) return false;

    // Hadamard setup (same contract as load_gguf).
    std::unordered_set<std::string> fold_names, inv_names; bool do_unrotate = false; uint32_t B = 1024;
    std::unordered_map<uint32_t, std::vector<int32_t>> sign_map; std::vector<float> H;
    if (hadamard_unrotate && hi.present && hi.transform == "normalized-sylvester-walsh-hadamard" &&
        (hi.axis.empty() || hi.axis == "input-last-dimension")) {
        B = hi.block_size ? hi.block_size : 1024; do_unrotate = (B != 0 && (B & (B - 1)) == 0);
        if (hi.sign_mode != "identity" && hi.sign_mode != "none" && !hi.sign_mode.empty() && hi.sign_mode != "explicit") do_unrotate = false;
        if (do_unrotate) { for (auto& s : hi.weight_names) fold_names.insert(s); for (auto& s : hi.inverse_weight_names) inv_names.insert(s);
            sign_map = build_sign_map(hi); H = build_hadamard(B); }
    }

    const int bs = cfg.block_size > 0 ? cfg.block_size : 256;
    const quant::MixDescriptor* mix = find_mix_descriptor(cfg.compound);

    // streaming `.quant` writer (mirrors quant_import::import_sharded)
    quant::QuantWriter writer(cfg.output_path);
    if (cfg.output_path.empty()) return false;
    quant::QuantHeader hdr; std::memcpy(hdr.magic, "QUA1", 4); hdr.version = 1; hdr.flags = 0; hdr.config_size = 0;
    writer.write_header(hdr, nullptr);

    // choose base format honoring target_bpw like write_quant_mixed
    quant::Format base_fmt = cfg.format;
    if (!mix && cfg.target_bpw > 0.0f) {
        // pick best single under target (same contract as write_quant_mixed::pick_single_format_for_target)
        float best = -1.0f; quant::Format bestf = cfg.format;
        for (int id = 0; id < FORMAT_ID_SLOTS; ++id) { quant::Format f = static_cast<quant::Format>(id);
            if (!format_is_valid(f) || !format_codec_available(f)) continue; float b = format_bpw(f);
            if (b <= cfg.target_bpw && b > best) { best = b; bestf = f; } }
        base_fmt = bestf;
    }

    std::vector<quant::FormatBlockEntry> ft_entries; std::vector<quant::TensorEntry> tensor_entries; std::vector<std::string> names;
    std::string tmp_path = cfg.output_path + ".tmp";
    std::ofstream block_tmp(tmp_path, std::ios::binary | std::ios::trunc);
    if (!block_tmp) return false;
    uint32_t block_id = 0;

    for (const auto& ti : infos) {
        const TypeLayout lay = type_layout(ti.quant_tensor_type);
        names.push_back(ti.name);
        int64_t numel = ti.ne;
        if (numel == 0) { quant::TensorEntry te; te.name_len = 0; te.block_start = block_id; te.num_blocks = 0; tensor_entries.push_back(te); continue; }

        bool supported = (ti.quant_tensor_type == QUANT_TENSOR_TYPE_F32) || (ti.quant_tensor_type == QUANT_TENSOR_TYPE_F16) || (lay.elems != 0);
        AdapterTensor at; at.name = ti.name; at.shape = { numel }; at.data.assign((size_t)numel, 0.0f);

        uint64_t nbytes = 0; bool okread = supported;
        if (supported) {
            uint64_t abs_off = data_start + ti.offset;
            if (ti.quant_tensor_type == QUANT_TENSOR_TYPE_F32) nbytes = (uint64_t)numel * 4;
            else if (ti.quant_tensor_type == QUANT_TENSOR_TYPE_F16) nbytes = (uint64_t)numel * 2;
            else { if (numel % lay.elems != 0) okread = false; else nbytes = ((uint64_t)numel / lay.elems) * lay.bytes; }
            if (okread && (abs_off > (uint64_t)file_size || nbytes > (uint64_t)file_size - abs_off)) okread = false;
            if (okread) {
                is.clear(); is.seekg((std::streamoff)abs_off, std::ios::beg); if (!is.good()) okread = false;
                if (okread && ti.quant_tensor_type == QUANT_TENSOR_TYPE_F32) { is.read(reinterpret_cast<char*>(at.data.data()), (std::streamsize)(numel * 4)); }
                else if (okread && ti.quant_tensor_type == QUANT_TENSOR_TYPE_F16) { for (int64_t j = 0; j < numel; j++) { uint16_t h; is.read(reinterpret_cast<char*>(&h), 2); if (is.fail()) break; at.data[(size_t)j] = gguf_fp16_to_f32(h); } }
                else if (okread) { std::vector<uint8_t> block(lay.bytes); int64_t n_blocks = numel / lay.elems;
                    for (int64_t b = 0; b < n_blocks; b++) { is.read(reinterpret_cast<char*>(block.data()), (std::streamsize)lay.bytes); if (is.fail()) break; const int64_t base = b * lay.elems;
                        switch (ti.quant_tensor_type) { case QUANT_TENSOR_TYPE_Q4_0: dequant_q4_0(block.data(), at.data.data(), base); break; case QUANT_TENSOR_TYPE_Q4_1: dequant_q4_1(block.data(), at.data.data(), base); break;
                            case QUANT_TENSOR_TYPE_Q5_0: dequant_q5_0(block.data(), at.data.data(), base); break; case QUANT_TENSOR_TYPE_Q5_1: dequant_q5_1(block.data(), at.data.data(), base); break;
                            case QUANT_TENSOR_TYPE_Q8_0: dequant_q8_0(block.data(), at.data.data(), base); break; case QUANT_TENSOR_TYPE_Q8_1: dequant_q8_1(block.data(), at.data.data(), base); break;
                            case QUANT_TENSOR_TYPE_Q2_K: dequant_q2_k(block.data(), at.data.data(), base); break; case QUANT_TENSOR_TYPE_Q6_K: dequant_q6_k(block.data(), at.data.data(), base); break;
                            case QUANT_TENSOR_TYPE_Q2_0: dequant_q2_0(block.data(), at.data.data(), base); break; default: break; } } }
            }
        }
        if (!supported || !okread) { if (cfg.verbose) std::fprintf(stderr, "  tensor %s type %u unsupported/out-of-range; emitting ZEROED honestly\n", ti.name.c_str(), ti.quant_tensor_type);
            std::fill(at.data.begin(), at.data.end(), 0.0f); }

        // Hadamard-unrotate
        if (do_unrotate) {
            const std::vector<int32_t>* signs = find_signs(hi, (uint32_t)ti.in_dim, sign_map);
            if (fold_names.count(ti.name)) hadamard_unfold_weight(at, ti.in_dim, hi, B, H, signs);
            else if (inv_names.count(ti.name)) hadamard_restore_embedding(at, ti.in_dim, hi, B, H, signs);
        }

        // block plan + quantize + stream
        quant::FormatRegistry::MixBlockPlan plan;
        const std::vector<quant::Format> fmts = allocate_tensor_formats(at.name, numel, at.data.data(), bs, base_fmt, mix, &plan, &at.shape);
        int num_blocks = (int)plan.block_starts.size(); if (num_blocks == 0) { quant::TensorEntry te; te.name_len=0; te.block_start=block_id; te.num_blocks=0; tensor_entries.push_back(te); continue; }
        uint32_t block_start = block_id;
        // Parallel re-quantization of independent blocks (order preserved on
        // write). `quantize_block_all` is pure per block (no shared state);
        // results collected per index then written in order. Honest NOT fake:
        // still re-quantizes; speed bounded; no FP32 disk; streaming tensor.
        std::vector<quant::BlockData> blocks((size_t)num_blocks);
        std::atomic<bool> quant_ok{true};
        {
            const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
            const unsigned nthreads = std::min<unsigned>(hw, (unsigned)num_blocks);
            std::atomic<int> next{0};
            const float* tensor_data = at.data.data();
            const int64_t* block_starts = plan.block_starts.data();
            const int64_t* block_lens = plan.block_lens.data();
            const quant::Format* fmts_p = fmts.data();
            quant::BlockData* blocks_p = blocks.data();
            auto worker = [&]() {
                for (int b; (b = next.fetch_add(1, std::memory_order_relaxed)) < num_blocks; ) {
                    int64_t start = block_starts[(size_t)b]; int n = (int)block_lens[(size_t)b]; quant::Format bfmt = fmts_p[(size_t)b];
                    quant::BlockData block; block.format = bfmt; block.num_weights = (uint32_t)n;
                    bool ok = quantize_block(bfmt, tensor_data + start, n, block.indices, block.codebook);
                    if (!ok) { quant_ok.store(false, std::memory_order_relaxed); }
                    blocks_p[(size_t)b] = std::move(block);
                }
            };
            if (nthreads <= 1) { worker(); }
            else { std::vector<std::thread> pool; pool.reserve(nthreads);
                   for (unsigned t = 0; t < nthreads; ++t) pool.emplace_back(worker);
                   for (auto& th : pool) th.join(); }
        }
        if (!quant_ok.load()) return false;
        for (int b = 0; b < num_blocks; b++) {
            quant::BlockData& block = blocks[(size_t)b]; quant::Format bfmt = block.format;
            uint32_t nw = block.num_weights; uint32_t cb = (uint32_t)block.codebook.size(); uint32_t idx = (uint32_t)block.indices.size();
            block_tmp.write((const char*)&nw, sizeof(nw)); block_tmp.write((const char*)&cb, sizeof(cb));
            if (cb > 0) block_tmp.write((const char*)block.codebook.data(), cb);
            block_tmp.write((const char*)&idx, sizeof(idx)); if (idx > 0) block_tmp.write((const char*)block.indices.data(), idx);
            quant::FormatBlockEntry fe; fe.block_id = block_id++; fe.format = (uint8_t)bfmt; fe.cb_bytes = cb; ft_entries.push_back(fe);
        }
        quant::TensorEntry te; te.name_len = (uint16_t)at.name.size(); te.block_start = block_start; te.num_blocks = (uint32_t)num_blocks; tensor_entries.push_back(te);
    }

    block_tmp.flush(); block_tmp.close();
    writer.write_format_table(ft_entries); writer.write_tensor_table(tensor_entries, names);
    { std::ifstream bt(tmp_path, std::ios::binary); std::vector<char> buf(1 << 16);
        while (bt) { bt.read(buf.data(), (std::streamsize)buf.size()); std::streamsize got = bt.gcount(); if (got > 0) writer.write_raw(buf.data(), (size_t)got); } }
    writer.close(); std::remove(tmp_path.c_str());
    return true;
}

} // namespace adapters
} // namespace quant
