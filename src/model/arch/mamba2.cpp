// mamba2.cpp - Mamba2 recurrent SSM decoder arch (W4).
//
// Change notice: ported from pinned upstream src/models/mamba2.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843; shared layer builder
// src/models/mamba-base.cpp). Changed: Fusion naming (FusionMamba2Model);
// loaders over FusionArchLoader; graph recorded on FusionMambaBase
// (FusionArchGraphContext IR); named per-layer conv/SSM recurrent
// states; residual stream + output norm + output projection per the
// upstream graph; C++20.

#include <quant/arch_models.h>

#include <stdexcept>
#include <string>

namespace quant {
namespace {

class FusionMamba2ModelGraph final : public FusionMambaBase {
public:
    FusionMamba2ModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionMambaBase(model, ubatch, cparams) {
        const auto& hp = model.hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_seqs = ubatch_.n_seqs;
        const int64_t d_conv = hp.ssm_d_conv;
        const int64_t d_inner = hp.ssm_d_inner;
        const int64_t d_state = hp.ssm_d_state;
        const int64_t n_group = hp.ssm_n_group;
        const int64_t conv_dim = d_inner + 2 * n_group * d_state;
        const int64_t conv_len = d_conv > 0 ? d_conv - 1 : 0;
        const int64_t conv_size = conv_len * conv_dim;
        const int64_t ssm_size = d_state * d_inner;

        FusionRecurrentState st;
        st.head = 0;
        st.size = 1;
        st.r_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());
        st.s_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());

        FusionGraphInputRs inp;
        inp.mctx = &st;

        FusionTensor inpL = build_inp_embd(model.tok_embd());

        for (int il = 0; il < n_layer; ++il) {
            const auto& layer = model.layer(il);
            const std::string suffix = std::to_string(il);

            FusionTensor conv_state = input_tensor("mamba2_conv_" + suffix,
                                                   conv_size * n_seqs > 0 ? conv_size * n_seqs : conv_size);
            FusionTensor ssm_state = input_tensor("mamba2_ssm_" + suffix,
                                                  ssm_size * n_seqs > 0 ? ssm_size * n_seqs : ssm_size);
            st.r_layers[static_cast<size_t>(il)] = conv_state;
            st.s_layers[static_cast<size_t>(il)] = ssm_state;

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);

            cur = build_mamba2_layer(&inp, cur, ubatch_, il);
            cur = add(cur, inpL);
            cb(cur, "l_out", il);
            inpL = cur;
        }

        FusionTensor cur = build_norm(inpL, model.output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(cur, "result_norm", -1);
        t_embd = cur;

        cur = build_lora_mm(model.output(), cur);
        cb(cur, "result_output", -1);
        t_logits = cur;
    }
};

} // namespace

void FusionMamba2Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    switch (hp.n_layer()) {
        case 24: set_size_label("small"); break;
        case 48: set_size_label("medium"); break;
        case 64: set_size_label("xl"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionMamba2Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();

    const int64_t d_conv = hp.ssm_d_conv;
    const int64_t d_inner = hp.ssm_d_inner;
    const int64_t d_state = hp.ssm_d_state;
    const int64_t dt_rank = hp.ssm_dt_rank; // n_head in the Fusion mamba2 builder
    const int64_t n_group = hp.ssm_n_group;

    if (d_conv == 0) throw std::runtime_error("mamba2: ssm.conv_kernel must be > 0");
    if (d_inner == 0) throw std::runtime_error("mamba2: ssm.inner_size must be > 0");
    if (d_state == 0) throw std::runtime_error("mamba2: ssm.state_size must be > 0");
    if (dt_rank == 0) throw std::runtime_error("mamba2: ssm.time_step_rank must be > 0");
    if (n_group == 0) throw std::runtime_error("mamba2: ssm.group_count must be > 0");

    const int64_t conv_dim = d_inner + 2 * n_group * d_state;
    const int64_t d_in_proj = d_inner + conv_dim + dt_rank;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ssm_in", create_tensor(tn("ssm_in", "weight", i), {n_embd, d_in_proj}, kTensorRequired));
        layer.set("ssm_conv1d", create_tensor(tn("ssm_conv1d", "weight", i), {d_conv, conv_dim}, kTensorRequired));
        layer.set("ssm_conv1d_b", create_tensor(tn("ssm_conv1d", "bias", i), {conv_dim}, kTensorRequired));
        layer.set("ssm_dt_b", create_tensor(tn("ssm_dt", "bias", i), {dt_rank}, kTensorRequired));
        layer.set("ssm_a", create_tensor(tn("ssm_a", "", i), {1, dt_rank}, kTensorRequired));
        layer.set("ssm_d", create_tensor(tn("ssm_d", "", i), {1, dt_rank}, kTensorRequired));
        layer.set("ssm_norm", create_tensor(tn("ssm_norm", "weight", i), {d_inner / n_group, n_group}, kTensorRequired));
        layer.set("ssm_out", create_tensor(tn("ssm_out", "weight", i), {d_inner, n_embd}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionMamba2Model::build_arch_graph(FusionUbatch ubatch,
                                                                            FusionArchCparams cparams) const {
    return std::make_unique<FusionMamba2ModelGraph>(*this, ubatch, cparams);
}

} // namespace quant
