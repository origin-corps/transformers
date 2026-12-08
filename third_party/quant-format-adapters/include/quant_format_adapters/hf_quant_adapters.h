// ============================================================================
// hf_quant_adapters.h — input-side HF checkpoint format adapters (clean-room)
// ----------------------------------------------------------------------------
// Fusion-authored C++20 dequantizers for third-party Hugging Face checkpoint
// quantization formats. These are ADAPTERS, not Fusion wire formats: every
// function here turns one packed checkpoint weight (plus its scale/zero side
// tensors) into plain row-major F32 in normal HF Linear layout [out, in],
// which then feeds the landed HF converter and lands in existing Fusion
// wire/native types. No new Fusion format codes are created anywhere.
//
// Provenance: each format is reimplemented from its public format spec /
// paper semantics as recorded in third_party/quant-format-adapters/README.md
// (with .ref file:line evidence where a reference checkout was available).
// No third-party code is vendored in this directory.
// ============================================================================
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace quant_format_adapters {

// Packed int32 checkpoint tensor (safetensors I32 payload, little-endian
// host order words in row-major shape order).
struct Int32Words {
    std::vector<uint64_t> shape;
    std::vector<uint32_t> words;
};

// ---- GPTQ checkpoint adapter ------------------------------------------------
// Packed layout (GPTQModel/AutoGPTQ checkpoint_format "gptq" / "gptq_v2"):
//   qweight [ceil(in*bits/32), out] int32 — per output column, input-channel
//     values packed LSB-first as one bitstream (for bits 2/4/8 this is the
//     sequential pack-by-pack-factor layout; bits=3 values cross word
//     boundaries in the same bitstream).
//   qzeros  [groups, ceil(out*bits/32)] int32, same bitstream packing along
//     out per group row. For checkpoint_format "gptq" the stored zero is
//     the true zero minus one (zeros += 1 at dequant); "gptq_v2" stores the
//     true zero. Symmetric checkpoints may omit qzeros entirely.
//   scales  [groups, out] float; g_idx [in] int32 input->group map
//     (absent = contiguous groups of group_size inputs, group -1 = one group).
// Dequant: W[out,in] = (q - zero[group(in),out]) * scale[group(in),out].
struct GptqInput {
    int bits = 4;
    int64_t group_size = 128; // -1 = per-channel (single group)
    bool sym = false;         // symmetric: fixed zero 2^(bits-1) when qzeros absent
    bool zeros_plus_one = true; // checkpoint_format "gptq" (not "gptq_v2")
    uint64_t in_features = 0;
    uint64_t out_features = 0;
    Int32Words qweight;
    Int32Words qzeros;
    bool has_qzeros = false;
    std::vector<float> scales; // [groups, out]
    uint64_t scale_groups = 0;
    std::vector<int64_t> g_idx; // [in] or empty
    bool has_g_idx = false;
};

bool dequant_gptq(const GptqInput& in, std::vector<float>& out, std::string& error);

// ---- AWQ checkpoint adapter -------------------------------------------------
// Packed layout (AutoAWQ "gemm" version):
//   qweight [in, out/pack] int32, pack = 32/bits values per word along out,
//     stored interleaved: flat output position k of a pack is extracted at
//     bit shift order[k]*bits with order = interleave(first half, second
//     half) of [0..pack) — for 4-bit order = [0,4,1,5,2,6,3,7].
//   qzeros  [groups, out/pack] int32, same interleaved packing; absent =
//     symmetric fixed zero 2^(bits-1).
//   scales  [groups, out] float.
// Dequant: W[out,in] = (q[in,out] - zero[group(in),out]) * scale[group(in),out].
struct AwqInput {
    int bits = 4;
    int64_t group_size = 128; // -1 = one group per input (scales rows == in)
    uint64_t in_features = 0;
    uint64_t out_features = 0;
    Int32Words qweight;
    Int32Words qzeros;
    bool has_qzeros = false;
    std::vector<float> scales; // [groups, out]
    uint64_t scale_groups = 0;
};

bool dequant_awq(const AwqInput& in, std::vector<float>& out, std::string& error);

// ---- bitsandbytes 4-bit adapter (NF4 / FP4 blockwise) -----------------------
// Packed layout: uint8 [rows, ceil(cols/2)], two 4-bit codes per byte,
// even flat index in the HIGH nibble, odd in the low nibble (canonical
// bitsandbytes packing; see README assumption note). Flat row-major element
// i uses absmax block i/blocksize (blocksize 64 canonical):
//   W[i] = quant_map[code[i]] * absmax[i / blocksize]
// quant_map empty selects the built-in public codebook (NF4 quantile table /
// FP4 e2m1 table); a checkpoint-provided quant_map always wins.
// Double quantization: absmax entries are themselves uint8 codes decoded as
//   absmax[j] = nested_quant_map[code[j]] * nested_absmax[j/nested_blocksize]
//             + nested_absmax_offset[j/nested_blocksize]
struct BnbInput {
    bool nf4 = true; // false = fp4
    uint64_t rows = 0;
    uint64_t cols = 0;
    std::vector<uint8_t> packed;
    std::vector<float> quant_map; // 16 entries or empty = built-in
    int blocksize = 64;
    bool double_quant = false;
    std::vector<float> absmax;          // used when !double_quant
    std::vector<uint8_t> absmax_codes;  // used when double_quant
    std::vector<float> nested_quant_map;    // >=256 entries
    std::vector<float> nested_absmax;       // per nested block
    std::vector<float> nested_absmax_offset; // per nested block
    int nested_blocksize = 256;
};

bool dequant_bnb_4bit(const BnbInput& in, std::vector<float>& out, std::string& error);

// Built-in public codebooks (returned by reference, never mutated).
const std::vector<float>& bnb_nf4_codebook();
const std::vector<float>& bnb_fp4_codebook();

// ---- FP8 safetensors adapter ------------------------------------------------
// E4M3FN (torch float8_e4m3fn: no infinity, exp=15/mant=7 is NaN, max 448)
// and E5M2 (IEEE-like with Inf/NaN) byte -> float decoders.
float fp8_e4m3fn_to_float(uint8_t x);
float fp8_e5m2_to_float(uint8_t x);

enum class Fp8ScaleMode {
    None,     // scale 1 (direct decode)
    Scalar,   // one scale for the whole tensor
    PerRow,   // scales[row]
    Block2D,  // scales[ceil(rows/block_rows), ceil(cols/block_cols)] row-major grid
    FlatBlock // scales[i / block_len], block_len = block_rows
};

// codes are row-major rows x cols FP8 bytes. out receives rows*cols floats.
bool dequant_fp8(const std::vector<uint8_t>& codes, uint64_t rows, uint64_t cols, bool use_e4m3,
                 Fp8ScaleMode mode, const std::vector<float>& scales, uint64_t block_rows,
                 uint64_t block_cols, std::vector<float>& out, std::string& error);

// ---- EXL3 detection (dequant proven-blocker, see README/docs) ---------------
// EXL3 checkpoint tensors carry a ".trellis" packed-code tensor per linear.
// The trellis decode exists in the pinned reference only as CUDA tensor-core
// fragment kernels, so this adapter detects EXL3 checkpoints and reports the
// blocker instead of guessing values. No dequant values are invented.
bool is_exl3_trellis_tensor_name(const std::string& name);
std::string exl3_adapter_blocker_reason();

} // namespace quant_format_adapters
