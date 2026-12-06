/*
 * Ported from tools/mtmd/debug/mtmd-debug.h @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#pragma once

#include "quant/fusion_mtmd.h"

#include <vector>

// INTERNAL HEADER FOR DEBUGGING PURPOSES ONLY
// NOT INTENDED FOR PUBLIC USE
// Do not raise issues related to this debugging API

// encode take the pre-processed f32 values, print the intermidiate values via cb_eval callback
FUSION_MTMD_API void fusion_mtmd_debug_encode_image(fusion_mtmd_context * ctx, const std::vector<std::vector<float>> & image);
FUSION_MTMD_API void fusion_mtmd_debug_encode_audio(fusion_mtmd_context * ctx, const std::vector<float> & input); // will be broadcasted to fit n_mel

// preprocess take the raw input values
FUSION_MTMD_API void fusion_mtmd_debug_preprocess_image(fusion_mtmd_context * ctx, const std::vector<uint8_t> & rgb_values, int nx, int ny);
FUSION_MTMD_API void fusion_mtmd_debug_preprocess_audio(fusion_mtmd_context * ctx, const std::vector<float> & pcm_samples);
