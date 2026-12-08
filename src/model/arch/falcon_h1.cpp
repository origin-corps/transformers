// falcon_h1.cpp - FalconH1 hybrid parallel Mamba2 + attention arch (W4).
//
// Change notice: ported from pinned upstream src/models/falcon-h1.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion
// naming (FusionFalconH1Model); loaders over FusionArchLoader; graph
// recorded on FusionMambaBase (FusionArchGraphContext IR); per-layer
// named conv/SSM recurrent states; shared attn_norm feeding both
// branches; attention output + mamba2 output summed into the residual,
// then FFN; C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace quant {
namespace {

class FusionFalconH1ModelGraph final : public FusionMambaBase {
public:
    FusionFalconH1ModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionMambaBase(model, ubatch, cparams) {
        const auto& hp = model.hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_seqs = ubatch_.n_seqs;
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);
        const int64_t n_tokens = ubatch_.n_tokens;

        const int64_t d_conv = hp.ssm_d_conv;
        const int64_t d_inner = hp.ssm_d_inner;
        const int64_t d_state = hp.ssm_d_state;
        const int64_t n_group = hp.ssm_n_group;
        const int64_t conv_dim = d_inner + 2 * n_group * d_state;
        const int64_t conv_len = d_conv > 0 ? d_conv - 1 : 0;
        const int64_t conv_size = conv_len * conv_dim;
        const int64_t ssm_size = d_state * d_inner;

        const float kq_scale = hp.f_attention_scale == 0.0f
                                   ? 1.0f / std::sqrt(static_cast<float>(n_embd_head))
                                   : hp.f_attention_scale;

        FusionRecurrentState st;
        st.head = 0;
        st.size = 1;
        st.r_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());
        st.s_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());

        FusionGraphInputRs inp;
        inp.mctx = &st;

        FusionTensor inpL = build_inp_embd(model.tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        (void) n_tokens;

        for (int il = 0; il < n_layer; ++il) {
            const auto& layer = model.layer(il);
            const std::string suffix = std::to_string(il);
            FusionTensor inpSA = inpL;

            FusionTensor conv_state = input_tensor("falconh1_conv_" + suffix,
                                                   conv_size * n_seqs > 0 ? conv_size * n_seqs : conv_size);
            FusionTensor ssm_state = input_tensor("falconh1_ssm_" + suffix,
                                                  ssm_size * n_seqs > 0 ? ssm_size * n_seqs : ssm_size);
            st.r_layers[static_cast<size_t>(il)] = conv_state;
            st.s_layers[static_cast<size_t>(il)] = ssm_state;

            FusionTensor attn_normed = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(attn_normed, "attn_norm", il);

            // self-attention branch
            FusionTensor attn_out;
            {
                auto qkv = build_qkv(layer, attn_normed, n_embd_head, n_head, n_head_kv, il);
                FusionTensor q = build_rope(qkv.q, inp_pos, il);
                FusionTensor k = build_rope(qkv.k, inp_pos, il);
                FusionTensor v = qkv.v;
                cb(q, "Qcur", il);
                cb(k, "Kcur", il);
                cb(v, "Vcur", il);
                attn_out = build_attn(layer.t("wo"), layer.t("wo_b"), q, k, v, kq_scale, il, true);
                cb(attn_out, "attn_out", il);
            }

            // mamba2 branch on the same normalized input
            FusionTensor ssm_out = build_mamba2_layer(&inp, attn_normed, ubatch_, il);
            cb(ssm_out, "ssm_out", il);

            FusionTensor cur = add(attn_out, ssm_out);
            cur = add(cur, inpSA);
            cb(cur, "layer_out", il);

            FusionTensor ffn_inp = cur;
            cb(ffn_inp, "ffn_inp", il);

            FusionTensor ffn_cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(ffn_cur, "ffn_norm", il);

            FusionTensor ffn_out = build_ffn(ffn_cur, layer.t("ffn_up"), layer.t("ffn_up_b"),
                                             layer.t("ffn_gate"), layer.t("ffn_gate_b"),
                                             layer.t("ffn_down"), layer.t("ffn_down_b"),
                                             FusionFfnAct::kSilu, il);
            cb(ffn_out, "ffn_out", il);

            inpL = add(ffn_out, ffn_inp);
            cb(inpL, "l_out", il);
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

void FusionFalconH1Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_f32("attention.scale", hp.f_attention_scale, false);
    ml.get_f32("logit_scale", hp.f_logit_scale, false); // read but not applied upstream; see loader note
    hp.f_logit_scale = 0.0f;
    set_size_label("unknown");
}

void FusionFalconH1Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();

    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_embd_head_v = hp.n_embd_head_v();
    const int64_t n_head = hp.n_head();
    const int64_t n_head_kv = hp.n_head_kv(0);
    const int64_t n_rot = hp.n_rot();

    // Mamba2 mixer params
    const int64_t d_conv = hp.ssm_d_conv;
    const int64_t d_inner = hp.ssm_d_inner;
    const int64_t d_state = hp.ssm_d_state;
    const int64_t n_ssm_head = hp.ssm_dt_rank;
    const int64_t n_group = hp.ssm_n_group;
    const int64_t conv_dim = d_inner + 2 * n_group * d_state;
    const int64_t d_in_proj = conv_dim + d_inner + n_ssm_head; // 2*d_inner + 2*n_group*d_state + n_ssm_head

    if (d_conv == 0) throw std::runtime_error("falcon-h1: ssm.conv_kernel must be > 0");
    if (d_inner == 0) throw std::runtime_error("falcon-h1: ssm.inner_size must be > 0");
    if (d_state == 0) throw std::runtime_error("falcon-h1: ssm.state_size must be > 0");
    if (n_ssm_head == 0) throw std::runtime_error("falcon-h1: ssm.time_step_rank must be > 0");
    if (n_group == 0) throw std::runtime_error("falcon-h1: ssm.group_count must be > 0");

    (void) n_embd_head_v;
    (void) n_rot;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));

        // mamba2 mixer
        layer.set("ssm_in", create_tensor(tn("ssm_in", "weight", i), {n_embd, d_in_proj}, kTensorRequired));
        layer.set("ssm_conv1d", create_tensor(tn("ssm_conv1d", "weight", i), {d_conv, conv_dim}, kTensorRequired));
        layer.set("ssm_conv1d_b", create_tensor(tn("ssm_conv1d", "bias", i), {conv_dim}, kTensorNotRequired));
        layer.set("ssm_dt_b", create_tensor(tn("ssm_dt", "bias", i), {n_ssm_head}, kTensorRequired));
        layer.set("ssm_a", create_tensor(tn("ssm_a", "", i), {1, n_ssm_head}, kTensorRequired));
        layer.set("ssm_d", create_tensor(tn("ssm_d", "", i), {1, n_ssm_head}, kTensorRequired));
        layer.set("ssm_norm", create_tensor(tn("ssm_norm", "weight", i), {d_inner / n_group, n_group}, kTensorNotRequired));
        layer.set("ssm_out", create_tensor(tn("ssm_out", "weight", i), {d_inner, n_embd}, kTensorRequired));

        // attention
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                           static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));
        layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorNotRequired));

        // dense feed-forward
        const int64_t n_ff = hp.n_ff;
        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_gate_b", create_tensor(tn("ffn_gate", "bias", i), {n_ff}, kTensorNotRequired));
        layer.set("ffn_down_b", create_tensor(tn("ffn_down", "bias", i), {n_embd}, kTensorNotRequired));
        layer.set("ffn_up_b", create_tensor(tn("ffn_up", "bias", i), {n_ff}, kTensorNotRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionFalconH1Model::build_arch_graph(FusionUbatch ubatch,
                                                                              FusionArchCparams cparams) const {
    return std::make_unique<FusionFalconH1ModelGraph>(*this, ubatch, cparams);
}

} // namespace quant
