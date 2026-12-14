// ============================================================================
// gguf_bridge.h - GGUF loader: GGUF -> AdapterTensors (FP32) -> Quant mixed
// ============================================================================
#pragma once
#include "adapters/adapter_core.h"
#include <string>
#include <vector>
#include <cstdint>

namespace quant {
namespace adapters {

// PrismML "prism.hadamard.*" weight-folding metadata (Hadamard-unrotate).
// When present, listed tensors are stored PRE-ROTATED; a consumer without
// Hadamard-aware inference needs them un-rotated (see load_gguf hadamard_unrotate).
//
// Semantics (verified numerically against reference llama.cpp ops and against
// fold∘unfold == identity on the real model):
//   transform   = "normalized-sylvester-walsh-hadamard" (symmetric orthogonal H,
//                 H^T == H^{-1}; H built by Sylvester recursion, scaled 1/sqrt(B))
//   axis        = "input-last-dimension" (applied per block on the input dim)
//   block_size  = B (1024 in the real model)
//   sign_mode   = "explicit" (per-width ±1 vectors) or identity
//   sign_widths = list of widths; sign_values concatenated per width
//   weight_names          = fold-before-matmul tensors ("hdmd.rot")
//   inverse_weight_names  = inverse-after-lookup tensors ("hdmd.inv", e.g. token_embd.weight)
//   gdn_v_grouped = .ssm_out. input stored in grouped order; extra tiled↔grouped
//                 permutation (hd=n_in/n_v, nk=n_k, rep=n_v/n_k) - see reference
//   version     = 1 or 2 (tied_output variant); both carry the same fold contract
struct GgufHadamardInfo {
    bool present = false;
    uint32_t version = 0;
    bool tied_output = false;
    uint32_t block_size = 1024;
    std::string transform;      // expect "normalized-sylvester-walsh-hadamard"
    std::string axis;           // expect "input-last-dimension"
    std::string sign_mode;      // "explicit" or "identity"/"none"
    std::vector<uint32_t> sign_widths;
    std::vector<int32_t> sign_values;   // concatenated per sign_widths
    std::vector<std::string> weight_names;         // fold-before-matmul
    std::vector<std::string> inverse_weight_names; // inverse-after-lookup
    bool gdn_v_grouped = false;
    // qwen35 GDN geometry for the .ssm_out. permutation (from *.ssm.* KV).
    int64_t ssm_time_step_rank = 0;   // n_v
    int64_t ssm_group_count = 0;      // n_k
};

// HONEST LIMITS (read before trusting output):
//   * Reader supports GGUF v2 + v3 (magic "GGUF", LE). v1 unsupported.
//   * QUANT_TENSOR types: F32(0), F16(1), Q4_0(2), Q4_1(3), Q5_0(6), Q5_1(7),
//     Q8_0(8), Q8_1(9), Q2_K(10), Q6_K(14), and Q2_0(42).
//   * GGML tensor types: F32(0), F16(1), Q4_0(2), Q4_1(3), Q5_0(6), Q5_1(7),
//     Q8_0(8), Q8_1(9), Q2_K(10), Q4_K(12), Q5_K(13), Q6_K(14), Q8_K(15),
//     IQ2_XXS(16), IQ2_XS(17), IQ3_XXS(18), IQ1_S(19), IQ4_NL(20), IQ3_S(21),
//     IQ2_S(22), IQ4_XS(23), IQ1_M(29), and Q2_0(42). I-5 (2026-12-11):
//     K-quant and IQ decoders ported from llama.cpp ggml-quants.c with the
//     ggml-common.h grid codebooks verbatim (MIT). Q8_K bsums are ignored on
//     decode (they only feed dot products in reference).
//   * Q2_0 (GGML type id 42) is the PrismML stock 2-bit type ("q2_0"):
//     block 64 elements / 18 bytes = fp16 scale `d` + 16 packed bytes
//     (2 bits/elem LSB-first, codes 0..3); dequant y = (code-1)*d.
//     code 0=-d, 1=0, 2=+d, 3=+2*d. The Ternary-Bonsai-2.5-27B-Q2_0-mtp model
//     uses ONLY codes {0,1,2} (pure ternary {-1,0,+1}); code 3 is honored if
//     present. NOT "PQ2_0": NO PQ2_0 type exists in this repo or this reader;
//     type id 42 here is plain Q2_0. NOT a g128 wire layout in this model
//     (empirically block-64); the ternary g128 refers to quantization granularity
//     upstream / this repo's separate QuantEngine ternary engine, NOT Q2_0 wire.
//   * UNKNOWN / unsupported GGML types are returned as ZEROED tensors with an
//     honest verbose note; they are NOT silently decoded. Flat [numel] shape is
//     preserved (this loader does not recover multi-dim shape; `.quant` drops it).
//   * Hadamard-unrotate (hadamard_unrotate=true, default): un-folds tensors
//     listed in prism.hadamard.weight_names / inverse_weight_names. Result is
//     honest-LOSSY vs original: source is already quantized; un-rotation only
//     restores the pre-rotation basis of the (dequantized) stored weights.
std::vector<AdapterTensor> load_gguf(const std::string& path, bool verbose = false,
                                     bool hadamard_unrotate = true,
                                     GgufHadamardInfo* hadamard_out = nullptr);

// Read just the prism.hadamard.* + GDN metadata (no tensor data). Empty if absent.
GgufHadamardInfo read_gguf_hadamard_info(const std::string& path);

// GGUF -> Quant mixed-precision file.
bool gguf_to_quant(const std::string& input_path, const BridgeConfig& cfg);

// Memory-bounded streaming GGUF -> `.quant` (peak ~ one tensor; NOT bit-exact;
// `.quant` output FLAT + re-quantized). hadamard_unrotate applies prism.* un-fold.
bool gguf_to_quant_streaming(const std::string& input_path, const BridgeConfig& cfg,
                             bool hadamard_unrotate = true);

} // namespace adapters
} // namespace quant
