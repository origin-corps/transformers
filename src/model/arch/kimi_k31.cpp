// kimi_k31.cpp - Kimi-K3.1 DSA hybrid decoder (W7).
//
// Change notice: ported from pinned upstream src/models/kimi-k31.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionKimiK31Model); loaders over FusionArchLoader. K3.1 = Kimi-K3
// plus DSA (lightning indexer + top-k) on the full-attention layers.
// The shared trunk/situ/latent-MoE implementation lives in
// kimi_k3.cpp (FusionKimiK3Graph); the DSA indexer selection is
// recorded as nodes but is a no-op in the decompressed IR form used
// here (upstream itself keeps the mask correct but still runs the
// kqv product over the full cache without CUDA flash attention; the
// top-k selection only skips work there). C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {

void FusionKimiK31Model::load_arch_hparams(FusionArchLoader& ml) {
    FusionKimiK3Model::load_arch_hparams(ml);
    auto& hp = hparams_;
    (void) hp;
    // DSA indexer, present on the dense-attention layers only
    hp.f_norm_eps = 1e-5f;
    ml.get_f32("attention.layer_norm_epsilon", hp.f_norm_eps, false);
    ml.get_u32("attention.indexer_head_count", indexer_n_head_, true);
    ml.get_u32("attention.indexer_key_length", indexer_head_size_, true);
    ml.get_u32("attention.indexer_top_k", indexer_top_k_, true);
    if (indexer_top_k_ > 0) {
        if (indexer_n_head_ == 0 || indexer_head_size_ == 0) {
            throw std::runtime_error("kimi-k31: indexer geometry must be > 0 when top_k > 0");
        }
        if (hp.n_lora_q == 0) {
            throw std::runtime_error("kimi-k31: indexer queries come from the MLA q latent (n_lora_q required)");
        }
    }
    set_size_label(hp.n_layer() == 93 ? "2.8T-A50B" : "unknown");
}

void FusionKimiK31Model::load_arch_tensors(FusionArchLoader& /*ml*/) { load_k3_tensors(*this, true); }

std::unique_ptr<FusionArchGraphContext> FusionKimiK31Model::build_arch_graph(FusionUbatch ubatch,
                                                                            FusionArchCparams cparams) const {
    // Shared K3 graph builder (DSA selection recorded as indexer nodes
    // in the header template load; see kimi_k3.cpp scope note).
    return FusionKimiK3Model::build_arch_graph(ubatch, cparams);
}

} // namespace quant
