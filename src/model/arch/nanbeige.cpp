// nanbeige.cpp - weight-looping dense decoder (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, nanbeige). Changed:
// Fusion naming (FusionNanbeigeModel); loaders over FusionArchLoader;
// physical layers are created once and shared across loops (tensor
// roles copied per loop slot); graph recorded via the shared backbone
// with the loop_period extension (output-norm between loops); C++20.

#include <quant/arch_models.h>

#include <stdexcept>

namespace quant {

void FusionNanbeigeModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);

    uint32_t n_loops = 1;
    ml.get_u32("num_loops", n_loops, false);
    if (n_loops == 0) {
        throw std::runtime_error("nanbeige: num_loops must be >= 1");
    }
    bool skip_loop_final_norm = false;
    ml.get_bool("skip_loop_final_norm", skip_loop_final_norm, false);
    hp.skip_loop_final_norm = skip_loop_final_norm;

    const uint32_t n_phys = hp.n_layer();
    const uint64_t total = static_cast<uint64_t>(n_phys) * n_loops;
    if (total > 16384) {
        throw std::runtime_error("nanbeige: expanded layer count out of range");
    }
    hp.n_loops = n_loops;
    if (n_loops > 1) {
        hp.n_layer_all = static_cast<uint32_t>(total);
        layers_.assign(hp.n_layer_all, FusionArchLayer{});
        auto expand_flags = [&hp, n_phys, total](std::vector<uint8_t>& flags) {
            if (flags.empty()) return;
            std::vector<uint8_t> phys(flags.begin(), flags.begin() + std::min<size_t>(flags.size(), n_phys));
            flags.assign(static_cast<size_t>(total), 0);
            for (uint64_t i = 0; i < total; ++i) {
                flags[static_cast<size_t>(i)] = phys[static_cast<size_t>(i % n_phys)];
            }
        };
        expand_flags(hp.is_swa_impl);
        expand_flags(hp.rope_pattern);
    }

    set_size_label("unknown");
}

void FusionNanbeigeModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_phys = hp.n_layer_phys();
    const int64_t n_head = hp.n_head();
    const int64_t n_head_kv = hp.n_head_kv();
    const int64_t n_embd_head = hp.n_embd_head_k();
    const int64_t n_rot = hp.n_rot();
    const int64_t n_ff = hp.n_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_phys; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd_head * n_head,
                           n_embd_head * n_head_kv, n_embd_head * n_head_kv, kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head * n_head, n_embd}, kTensorRequired));
        layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorNotRequired));
        layer.set("rope_freqs", create_tensor(tn("rope_freqs", "weight", i), {n_rot / 2},
                                              kTensorNotRequired | (i != 0 ? kTensorDuplicated : 0)));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_gate_b", create_tensor(tn("ffn_gate", "bias", i), {n_ff}, kTensorNotRequired));
        layer.set("ffn_down_b", create_tensor(tn("ffn_down", "bias", i), {n_embd}, kTensorNotRequired));
        layer.set("ffn_up_b", create_tensor(tn("ffn_up", "bias", i), {n_ff}, kTensorNotRequired));
    }

    // Share physical weights across loops; each slot keeps its own KV index.
    for (uint32_t j = 1; j < hp.n_loops; ++j) {
        for (int64_t i = 0; i < n_phys; ++i) {
            layers_.at(static_cast<size_t>(i + static_cast<int64_t>(j) * n_phys)) =
                layers_.at(static_cast<size_t>(i));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionNanbeigeModel::build_arch_graph(FusionUbatch ubatch,
                                                                              FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.loop_period = hparams_.n_layer_phys();
    opt.use_hp_attn_scale = true;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
