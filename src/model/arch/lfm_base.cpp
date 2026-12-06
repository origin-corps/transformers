// lfm_base.cpp - short-conv builder base (W1).
//
// Change notice: ported from pinned upstream src/models/lfm-base.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming;
// graph ops recorded on FusionArchGraphContext IR with throwing shape
// checks; recurrent state via FusionGraphInputRs; C++20.

#include <quant/arch_models.h>

#include <stdexcept>

#define ARCH_REQUIRE(cond, msg) \
    do { \
        if (!(cond)) throw std::runtime_error(msg); \
    } while (0)

namespace quant {

FusionTensor FusionLfmBase::build_lfm_shortconv(const FusionRecurrentState* mctx_recr, FusionGraphInputRs* inp_recr,
                                                 FusionTensor cur, int il) {
    const auto& hp = model().hparams();
    const auto& layer = model().layer(il);
    const int64_t n_seq_tokens = ubatch().n_seq_tokens;
    const int64_t n_seqs = ubatch().n_seqs;

    ARCH_REQUIRE(n_seqs != 0, "lfm shortconv: n_seqs must be nonzero");
    ARCH_REQUIRE(ubatch().equal_seqs(), "lfm shortconv: ubatch sequences must be equal length");
    ARCH_REQUIRE(ubatch().n_tokens == n_seq_tokens * n_seqs, "lfm shortconv: token count mismatch");
    ARCH_REQUIRE(hp.n_shortconv_l_cache > 1, "lfm shortconv: cache length must exceed 1");

    const uint32_t d_conv = hp.n_shortconv_l_cache - 1;
    const int64_t n_embd = hp.n_embd;

    FusionTensor bcx = build_lora_mm(layer.t("shortconv_in_proj"), cur);
    cb(bcx, "layers.conv.in_proj", il);
    bcx = reshape_3d(bcx, bcx.ne_dim(0), n_seq_tokens, n_seqs);

    constexpr int64_t n_chunks = 3;
    ARCH_REQUIRE(bcx.ne_dim(0) % n_chunks == 0, "lfm shortconv: projection not divisible by 3");
    const int64_t chunk_size = bcx.ne_dim(0) / n_chunks;
    FusionTensor b = view_3d(bcx, chunk_size, bcx.ne_dim(1), bcx.ne_dim(2), bcx.nb_dim(1), bcx.nb_dim(2),
                             0 * chunk_size * bcx.element_size());
    FusionTensor c = view_3d(bcx, chunk_size, bcx.ne_dim(1), bcx.ne_dim(2), bcx.nb_dim(1), bcx.nb_dim(2),
                             1 * chunk_size * bcx.element_size());
    FusionTensor x = view_3d(bcx, chunk_size, bcx.ne_dim(1), bcx.ne_dim(2), bcx.nb_dim(1), bcx.nb_dim(2),
                             2 * chunk_size * bcx.element_size());

    FusionTensor bx = transpose(mul(b, x));

    FusionTensor conv_state = mctx_recr->get_r_l(il);
    FusionTensor conv_rs = build_rs(inp_recr, conv_state, hp.n_embd_r(), n_seqs);
    FusionTensor conv = reshape_3d(conv_rs, d_conv, n_embd, n_seqs);

    if (hp.causal_attn) {
        bx = concat(conv, bx, 0);
    } else {
        const int64_t pad = static_cast<int64_t>((hp.n_shortconv_l_cache - 1) / 2);
        FusionTensor left = cont(view_3d(conv, pad, n_embd, n_seqs, conv.nb_dim(1), conv.nb_dim(2),
                                         (static_cast<int64_t>(d_conv) - pad) * conv.nb_dim(0)));
        bx = pad_ext(concat(left, bx, 0), 0, pad, 0, 0, 0, 0, 0, 0);
    }
    ARCH_REQUIRE(bx.ne_dim(0) > conv.ne_dim(0), "lfm shortconv: convolution input too short");

    build_conv_state_store(inp_recr, conv_state, bx, d_conv, 0);

    FusionTensor conv_kernel = layer.t("shortconv_conv");
    FusionTensor conv_out = ssm_conv(bx, conv_kernel);
    cb(conv_out, "layers.conv.conv", il);

    FusionTensor y = mul(c, conv_out);
    y = reshape_2d(y, y.ne_dim(0), n_seq_tokens * n_seqs);
    y = build_lora_mm(layer.t("shortconv_out_proj"), y);
    cb(y, "layers.conv.out_proj", il);

    return y;
}

FusionTensor FusionLfmBase::build_lfm_shortconv(FusionTensor cur, int il) {
    const auto& hp = model().hparams();
    const auto& layer = model().layer(il);
    const int64_t d_conv = static_cast<int64_t>(hp.n_shortconv_l_cache) - 1;

    FusionTensor bcx = build_lora_mm(layer.t("shortconv_in_proj"), cur);
    cb(bcx, "layers.conv.in_proj", il);

    const int64_t chunk_size = bcx.ne_dim(0) / 3;
    FusionTensor b = view_2d(bcx, chunk_size, bcx.ne_dim(1), bcx.nb_dim(1), 0 * chunk_size * bcx.element_size());
    FusionTensor c = view_2d(bcx, chunk_size, bcx.ne_dim(1), bcx.nb_dim(1), 1 * chunk_size * bcx.element_size());
    FusionTensor x = view_2d(bcx, chunk_size, bcx.ne_dim(1), bcx.nb_dim(1), 2 * chunk_size * bcx.element_size());

    FusionTensor bx = cont(transpose(mul(b, x)));
    bx = pad_ext(bx, d_conv, 0, 0, 0, 0, 0, 0, 0);

    FusionTensor conv_out = ssm_conv(bx, layer.t("shortconv_conv"));
    cb(conv_out, "layers.conv.conv", il);

    FusionTensor y = mul(c, reshape_2d(conv_out, chunk_size, n_tokens()));
    y = build_lora_mm(layer.t("shortconv_out_proj"), y);
    cb(y, "layers.conv.out_proj", il);

    return y;
}

FusionTensor FusionLfmBase::build_lfm_dense_ffn(FusionTensor cur, int il) {
    const auto& layer = model().layer(il);
    ARCH_REQUIRE(!layer.has("ffn_up_b"), "lfm dense ffn: unexpected up bias");
    ARCH_REQUIRE(!layer.has("ffn_gate_b"), "lfm dense ffn: unexpected gate bias");
    ARCH_REQUIRE(!layer.has("ffn_down_b"), "lfm dense ffn: unexpected down bias");
    return build_ffn(cur, layer.t("ffn_up"), FusionTensor::absent(),
                     layer.t("ffn_gate"), FusionTensor::absent(),
                     layer.t("ffn_down"), FusionTensor::absent(),
                     FusionFfnAct::kSilu, il);
}

FusionTensor FusionLfmBase::build_lfm_moe_ffn(FusionTensor cur, int il) {
    const auto& hp = model().hparams();
    const auto& layer = model().layer(il);
    return build_moe_ffn(cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                         layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                         layer.t("ffn_exp_probs_b"), hp.n_expert, hp.n_expert_used,
                         FusionFfnAct::kSilu, true, hp.expert_weights_scale,
                         static_cast<FusionGatingFunc>(hp.expert_gating_func), il);
}

} // namespace quant

#undef ARCH_REQUIRE
