#pragma once
// SPDX-License-Identifier: Apache-2.0
// Fusion change notice: new Fusion-authored binding surface. Returns the
// concrete ops tables that fill fusion_core_seam.h from the landed
// vocab/grammar/sampler engines (quant::Vocab, quant::Grammar,
// quant::Sampler primitives). fusion_vocab handles are the Vocab objects
// themselves (pointer identity cast); no wrapper allocation is involved.

#include "context/fusion_context.h"
#include "fusion/common/fusion_core_seam.h"

namespace quant {
class Vocab;
} // namespace quant

const fusion_vocab_ops * fusion_core_seam_vocab_ops();
const fusion_core_sampler_ops * fusion_core_seam_sampler_ops();

const fusion_vocab * fusion_core_seam_wrap_vocab(const quant::Vocab * vocab);
const quant::Vocab * fusion_core_seam_unwrap_vocab(const fusion_vocab * vocab);

// FusionContext public contract lives in context/fusion_context.h
// (included above); implementations are in the bindings TU.
