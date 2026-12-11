#pragma once
#include "quant/model.h"
#include <string>

namespace quant {
namespace adapters {

// True when the file starts with the GGUF magic ("GGUF").
bool model_file_is_gguf(const std::string& path);

// Runtime GGUF loading (plug-and-play, no conversion step):
// parses GGUF v2/v3 metadata + tensor infos, dequantizes via the existing
// gguf_bridge loader, maps llama-arch tensor names onto a DenseModel, and
// strict-assigns weights. Supported GGML types are exactly the bridge's
// (I-5 extended 2026-12-11): F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1,
// Q2_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S,
// IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, Q2_0.
// Anything else, a non-"llama"
// general.architecture, or a missing required tensor fails loud with a
// precise error instead of silently loading zeroed weights.
// On success `out` fully replaces any previous contents.
bool load_dense_from_gguf(const std::string& path, quant::DenseModel& out,
                          std::string& err);

// Format-dispatching load used by tools/engines: GGUF magic -> runtime
// GGUF path, otherwise DenseModel::load (.quant). Returns false with a
// populated error message on failure; never throws.
bool load_model_any(const std::string& path, quant::DenseModel& out,
                    std::string* err = nullptr);

}  // namespace adapters
}  // namespace quant
