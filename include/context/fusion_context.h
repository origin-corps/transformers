#pragma once
// SPDX-License-Identifier: Apache-2.0
// Fusion change notice: new Fusion-authored public context API home.
//
// include/context/ is the second top-level public include dir (beside
// quant/): it holds the runtime context surface that both the engine
// (quant/ arch graph + executor) and the shared common layer consume.
// fusion_context is defined in src/common/fusion_core_seam_bindings.cpp;
// this header is its public contract. An executor fills the context via
// fusion_context_set_logits after a graph run; the seam candidate access
// (fusion_core_seam_bindings.h sampler ops) serves it read-only.

#include "fusion/common/fusion_core_seam.h"

#include <cstdint>

fusion_context * fusion_context_create();
void fusion_context_destroy(fusion_context * ctx);

// Store per-token logits as the context candidate array (ids 0..n-1).
// Returns false on null/empty input. Clears any previous sampled token.
bool fusion_context_set_logits(fusion_context * ctx, const float * logits, int32_t n);

// Record the token sampled for this context (executor/server path).
void fusion_context_set_sampled_token(fusion_context * ctx, fusion_token token);

// Last recorded sampled token, or FUSION_TOKEN_NULL when none recorded.
fusion_token fusion_context_last_sampled(const fusion_context * ctx);
