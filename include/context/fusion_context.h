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
// (fusion_core_seam_bindings.h sampler ops) serves that storage. The
// context holds exactly one position (the most recent logits): the seam
// idx argument is accepted for contract compatibility and currently
// ignored, so multi-position callers must set_logits per position and
// sample before overwriting it.

#include "fusion/common/fusion_core_seam.h"

#include <cstdint>

// Create an empty context: no logits stored (seam get_candidates returns
// nullptr) and no sampled token (fusion_context_last_sampled returns
// FUSION_TOKEN_NULL). Ownership passes to the caller; release with
// fusion_context_destroy. destroy(nullptr) is a no-op.
fusion_context * fusion_context_create();
void fusion_context_destroy(fusion_context * ctx);

// Store per-token logits as the context candidate array (ids 0..n-1,
// p = 0, selected = -1, sorted = false). On success this replaces any
// previous candidates and clears any previous sampled token (a new
// position has no backend-sampled token yet). On failure (null ctx or
// logits, or n <= 0) returns false and leaves the previous candidates
// and sampled token unchanged. The candidate array served through the
// seam (fusion_core_seam_bindings.h sampler ops get_candidates) points
// into this storage: the returned pointer stays valid until the next
// successful set_logits or destroy, and sampler_apply on it mutates the
// stored candidates in place.
bool fusion_context_set_logits(fusion_context * ctx, const float * logits, int32_t n);

// Record the token sampled for this context (executor/server path).
// Null-safe no-op. The token is stored verbatim; recording
// FUSION_TOKEN_NULL clears the signal. A fusion/common sampling loop
// reads it back through the seam get_sampled_token op: a non-null value
// means a backend sampler already chose the token.
void fusion_context_set_sampled_token(fusion_context * ctx, fusion_token token);

// Last recorded sampled token, or FUSION_TOKEN_NULL when none recorded
// (including for a null context).
fusion_token fusion_context_last_sampled(const fusion_context * ctx);
