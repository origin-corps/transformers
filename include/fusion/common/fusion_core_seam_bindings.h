#pragma once
// SPDX-License-Identifier: Apache-2.0
// Fusion change notice: new Fusion-authored binding surface. Returns the
// concrete ops tables that fill fusion_core_seam.h from the landed
// vocab/grammar/sampler engines (quant::Vocab, quant::Grammar,
// quant::Sampler primitives). fusion_vocab handles are the Vocab objects
// themselves (pointer identity cast); no wrapper allocation is involved.

#include "fusion/common/fusion_core_seam.h"

namespace quant {
class Vocab;
} // namespace quant

const fusion_vocab_ops * fusion_core_seam_vocab_ops();
const fusion_core_sampler_ops * fusion_core_seam_sampler_ops();

const fusion_vocab * fusion_core_seam_wrap_vocab(const quant::Vocab * vocab);
const quant::Vocab * fusion_core_seam_unwrap_vocab(const fusion_vocab * vocab);

// Minimal real FusionContext for the seam: owns the candidate array that
// get_candidates serves. A future executor fills it via set_logits (and
// records the picked token via set_sampled_token); until an executor
// landing exists, callers feed logits explicitly. CPU execution is
// synchronous, so synchronize is a no-op by construction.
fusion_context * fusion_context_create();
void fusion_context_destroy(fusion_context * ctx);
bool fusion_context_set_logits(fusion_context * ctx, const float * logits, int32_t n);
void fusion_context_set_sampled_token(fusion_context * ctx, fusion_token token);
