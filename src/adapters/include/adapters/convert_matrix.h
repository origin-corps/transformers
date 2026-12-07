// ============================================================================
// convert_matrix.h - maximal any->any converter matrix centered on `.quant`
// ----------------------------------------------------------------------------
// `.quant` (QUA1) is the CANONICAL HUB. Every conversion is a reader into
// FP32 AdapterTensors -> (optional re-quantize) `.quant` -> writer to the
// target. any->any == any->`.quant` + `.quant`->any.
//
//   INPUT formats  (auto-detected): .quant, .safetensors, .gguf (GGUF v2/v3,
//                  incl Q2_0 type 42 + Q4_0 MTP draft head; PrismML Hadamard
//                  un-rotate when prism.hadamard.* present), raw FP32/FP16/
//                  FP8-E4M3/FP8-E5M2.
//   OUTPUT formats: .quant, .safetensors (F32), .gguf (minimal F32 GGUF v3).
//
// HONEST LIMITS (no fake bit-exactness):
//   * `.quant` does NOT store original tensor shape -> output is FLAT [numel].
//   * `.quant` is quantized; output is dequantized FP32; conversion is LOSSY.
//   * safetensors->gguf / gguf->safetensors via `.quant` hub: NOT bit-exact,
//     shape-flattened, re-quantized; precision + metadata are NOT preserved.
//   * `.quant`->`.quant` re-quantizes at the chosen format/target (LOSSY;
//     no original precision recovery).
//   * `.quant`->any inherits `.quant`'s loss; cannot restore lost precision.
//   * minimal output writers synthesize no model metadata (GGUF v3 no KV,
//     safetensors no __metadata__); GGUF dim order/shape NOT recovered.
//   * NOT Inferno; NOT a runtime; weights only.
// ============================================================================
#pragma once
#include "adapters/adapter_core.h"
#include <string>
#include <vector>

namespace quant {
namespace adapters {

enum class ConvertFormat {
    QUANT,          // .quant (QUA1)
    SAFETENSORS,    // .safetensors
    GGUF,           // .gguf
    RAW_FP32, RAW_FP16, RAW_FP8_E4M3, RAW_FP8_E5M2,
    UNKNOWN
};

const char* convert_format_name(ConvertFormat f);

// Input format by magic bytes + extension fallback (reuses detect_format).
ConvertFormat detect_input_format(const std::string& path);
// Output format by extension (.quant/.safetensors/.gguf). UNKNOWN if unrecognized.
ConvertFormat detect_output_format(const std::string& path);

struct ConvertOptions {
    // Re-quantization target for `.quant` outputs / `.quant`->`.quant`.
    // Reuses BridgeConfig; `.quant`->safetensors/gguf always read back FP32.
    BridgeConfig bridge;
    // GGUF Hadamard-unrotate on input (prism.hadamard.*). Default on; honest no-op when absent.
    bool hadamard_unrotate = true;
    // For safetensors<->gguf via hub: scratch `.quant` path. Empty => auto temp beside output.
    std::string hub_tmp_path;
    bool verbose = false;
};

// `.quant` -> `.safetensors` (F32, flat [numel]). Existing verified semantics.
bool quant_to_safetensors(const std::string& in_quant, const std::string& out, bool verbose = false);
// `.quant` -> minimal `.gguf` (F32, GGUF v3, flat 1-D, no KV). 
bool quant_to_gguf(const std::string& in_quant, const std::string& out, bool verbose = false);

// any -> `.quant`. Dispatches reader by input format. `.quant`->`.quant` re-quantizes.
bool any_to_quant(const std::string& in, const std::string& out_quant, const ConvertOptions& opt);

// any -> any. Routes through `.quant` hub. `.quant`->`.quant` uses ptq_requant.
// Returns false on unknown input/output format or conversion failure (honest).
bool convert_any_to_any(const std::string& in, const std::string& out, const ConvertOptions& opt);

// safetensors <-> gguf explicitly via `.quant` hub (honest NOT bit-exact).
bool safetensors_to_gguf(const std::string& in_safetensors, const std::string& out_gguf, const ConvertOptions& opt);
bool gguf_to_safetensors(const std::string& in_gguf, const std::string& out_safetensors, const ConvertOptions& opt);

} // namespace adapters
} // namespace quant
