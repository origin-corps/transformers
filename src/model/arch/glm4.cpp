// glm4.cpp - GLM-4 dense decoder with pre/post norms and fused
// split-SwiGLU FFN (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, glm4). Changed:
// Fusion naming (FusionGlm4Model); loaders over FusionArchLoader;
// graph recorded via the shared backbone in pre+post norm mode with
// sequential fused-SwiGLU FFN; trailing NextN/MTP blocks
// (nextn_predict_layers) are excluded from the effective layer count
// and not executed; rope dimension sections are read by the common
// loader and standard rope is recorded; C++20.

#include <quant/arch_models.h>

#include <stdexcept>

namespace quant {

void FusionGlm4Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);

    uint32_t n_nextn = 0;
    if (ml.get_u32("nextn_predict_layers", n_nextn, false) && n_nextn > 0) {
        if (n_nextn >= hp.n_layer_all) {
            throw std::runtime_error("glm4: nextn_predict_layers must be < block_count");
        }
        hp.n_layer_all -= n_nextn;
    }

    switch (hp.n_layer()) {
        case 17: set_size_label("1B"); break;
        case 40: set_size_label("9B"); break;
        case 61: set_size_label("32B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionGlm4Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                           static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd},
                                      kTensorRequired));
        layer.set("attn_post_norm", create_tensor(tn("attn_post_norm", "weight", i), {n_embd}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff * 2}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_post_norm", create_tensor(tn("ffn_post_norm", "weight", i), {n_embd}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionGlm4Model::build_arch_graph(FusionUbatch ubatch,
                                                                          FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.seq_ffn = true;
    opt.seq_swiglu_split = true;
    opt.post_attn_norm = true;
    opt.post_ffn_norm = true;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
