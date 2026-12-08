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

// ---- AWQ "gemv" packing adapter (AutoAWQ WQLinear_GEMV) -------------------
// Row-wise identity packing (the "gemm" order above does NOT apply):
//   qweight [out, in/pack] int32 — code(out,i) at word i/pack, slot i%pack.
//   qzeros  [out, zeros_words] int32 — zero(out,g) at word g/pack, slot g%pack
//     (absent = symmetric fixed zero 2^(bits-1), only when zero_point=false
//     as declared by the converter).
//   scales  [out, scales_width] float — padded rows; entry (out,g) is used,
//     scales_width >= groups. Spec: `.ref/autoawq/awq/modules/linear/gemv.py`
//     `WQLinear_GEMV.from_linear` (identity order_map, 4-bit only upstream).
struct AwqGemvInput {
    int bits = 4;
    int64_t group_size = 128; // -1 = one group over all inputs
    uint64_t in_features = 0;
    uint64_t out_features = 0;
    Int32Words qweight;
    Int32Words qzeros;
    bool has_qzeros = false;
    std::vector<float> scales; // [out, scales_width]
    uint64_t scales_width = 0;
};

bool dequant_awq_gemv(const AwqGemvInput& in, std::vector<float>& out, std::string& error);

// ---- AWQ "gemv_fast" packing adapter (AutoAWQ WQLinear_GEMVFast) ------------
// Kernel-interleaved layout, inverted exactly from `pack_intweight`
// (`.ref/autoawq/awq/modules/linear/gemv_fast.py`): within each 32-wide K
// block two fixed permutations, then 4 consecutive output rows interleaved
// into int16 words (4 codes/word, 4-bit only). scales/qzeros are transposed
// fp16 [padded_groups, out]; qzeros entries are already -(scale*zero):
//   W[o,i] = code(o,i) * scales[g,out] + qzeros[g,out]   (g = i/group_size)
struct AwqGemvFastInput {
    int bits = 4;
    int64_t group_size = 128;
    uint64_t in_features = 0;
    uint64_t out_features = 0;
    std::vector<uint16_t> qweight; // [out/4, in] int16 packed words
    std::vector<float> scales;     // [scales_rows, out]
    uint64_t scales_rows = 0;
    std::vector<float> qzeros;     // [scales_rows, out] -(scale*zero) values, or empty
    bool has_qzeros = false;
};

bool dequant_awq_gemv_fast(const AwqGemvFastInput& in, std::vector<float>& out,
                           std::string& error);

// ---- bitsandbytes 4-bit adapter (NF4 / FP4 blockwise) -----------------------
// Packed layout: uint8 [rows, ceil(cols/2)], two 4-bit codes per byte,
// even flat index in the HIGH nibble, odd in the low nibble (bitsandbytes
// default-backend pack/unpack, see README). Flat row-major element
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

// ---- bitsandbytes 8-bit adapter (LLM.int8 vectorwise) ----------------------
// Packed layout: weight int8 [rows, cols] (codes widened to int32 by the
// caller), row absmax scales SCB [rows] (Linear8bitLt._save_to_state_dict
// stores SCB beside the int8 weight). Dequant is row-wise:
//   W[r,c] = codes[r,c] * SCB[r] / 127
// Spec: `.ref/bitsandbytes/.../functional.py` int8_vectorwise_quant/dequant
// (threshold 0 for stored weights: Int8Params._quantize discards outlier
// columns) and `.ref/transformers/.../bitsandbytes.py`
// dequantize_bnb_weight (`weight.data * SCB * 7.874015718698502e-3`).
struct Bnb8Input {
    uint64_t rows = 0;
    uint64_t cols = 0;
    std::vector<int32_t> codes;       // [rows, cols] int8 codes, sign-widened
    std::vector<float> row_scales;    // [rows] absmax per row
};

bool dequant_bnb_8bit(const Bnb8Input& in, std::vector<float>& out, std::string& error);

// ---- EXL3 trellis adapter -----------------------------------------------------
// Per-linear checkpoint tensors (`.ref/exllamav3` loader + conversion):
//   trellis [tiles_k, tiles_n, 16K] int16 packed ring bitstream; K = width/16
//     bits per weight (integer or half-integer .5 steps; half rates use the
//     mul1 codebook). suh [tiles_k*16] fp16, svh [tiles_n*16] fp16 — or the
//     packed-sign variants su/sv (see unpack_exl3_bf).
//   Codebook selected by marker tensors `.mcg` / `.mul1` (I32 scalars whose
//     presence selects the table; neither present = 3inst).
// Dense dequant (independent reference `.ref/exllamav3/tests/testlib/
// trellis.py` dequant()): tile windows -> codebook values -> tile_perm placement
// -> 128x128 Sylvester Hadamard on both dims -> diag(suh) * ... * diag(svh).
enum class Exl3Codebook { ThreeInst, Mcg, Mul1, Q4nx, R4nx };

struct Exl3Input {
    std::vector<uint16_t> trellis; // [tiles_k, tiles_n, tile_words] row-major
    uint64_t tiles_k = 0;
    uint64_t tiles_n = 0;
    uint64_t tile_words = 0; // 16*K uint16 per tile
    std::vector<float> suh;  // [tiles_k*16]
    std::vector<float> svh;  // [tiles_n*16]
    Exl3Codebook codebook = Exl3Codebook::ThreeInst;
};

// Packed-sign unpack (EXL3Linear.unpack_bf): each uint16 expands LSB-first to
// 16 values +/-1 (bit 0 -> +1, bit 1 -> -1).
bool unpack_exl3_bf(const std::vector<uint16_t>& words, std::vector<float>& values);

// One 16-bit trellis window -> codebook value (fp16-rounded, returned as float).
float exl3_decode_window(uint16_t window, Exl3Codebook codebook);

bool dequant_exl3(const Exl3Input& in, std::vector<float>& out, std::string& error);

// ---- EXL3 token-embedding trellis adapter ------------------------------------
// Per-token rows of 256-wide groups (zero-padded, back-to-back), each group a
// tail-biting mul1 ring: word 0 = fp16 scale bits, remaining words = LSB-first
// uint16 bitstream (dim*K bits). Decode per group:
//   values = mul1_decode(states) * scale -> FWHT-256 -> * signs[group]
// Spec: `.ref/exllamav3/exllamav3/modules/quant/exl3_lib/ngram_codec.py`
// (pack_rows/unpack_rows/dequant_rows) + `modules/embedding.py`
// TableEmbedding (signs [groups,256], K = (row_words/groups - 1)/16).
struct Exl3EmbeddingInput {
    std::vector<uint16_t> trellis; // [vocab, groups * (1 + 16K)] int16 words
    uint64_t vocab = 0;
    uint64_t groups = 0;
    uint64_t words_per_group = 0; // 1 + 16K
    std::vector<float> signs;     // [groups, 256]
    uint64_t hidden = 0;          // <= groups*256 (output trimmed to this)
};

bool dequant_exl3_embedding(const Exl3EmbeddingInput& in, std::vector<float>& out,
                            std::string& error);

// EXL3 checkpoint detection helpers (tensor-name level).
bool is_exl3_trellis_tensor_name(const std::string& name);
std::string exl3_adapter_blocker_reason();

} // namespace quant_format_adapters
