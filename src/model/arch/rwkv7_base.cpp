// rwkv7_base.cpp - RWKV7 time/channel-mix builder base (W1).
//
// Change notice: ported from pinned upstream src/models/rwkv7-base.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming;
// graph ops recorded on FusionArchGraphContext IR with throwing checks;
// arch dispatch via QuantArch; C++20.

#include <quant/arch_models.h>

#include <stdexcept>

namespace quant {

FusionTensor FusionRwkv7Base::build_rwkv7_channel_mix(const FusionArchLayer& layer, FusionTensor cur,
                                                      FusionTensor x_prev, QuantArch arch) const {
    FusionTensor sx = sub(x_prev, cur);
    switch (arch) {
        case QuantArch::Rwkv7: {
            FusionTensor xk = add(mul(sx, layer.t("channel_mix_lerp_k")), cur);
            FusionTensor k = sqr(relu(build_lora_mm(layer.t("channel_mix_key"), xk)));
            cur = build_lora_mm(layer.t("channel_mix_value"), k);
            break;
        }
        default:
            throw std::runtime_error("rwkv7 channel mix: unsupported arch");
    }
    return cur;
}

FusionTensor FusionRwkv7Base::build_rwkv7_time_mix(FusionGraphInputRs* inp, FusionTensor cur, FusionTensor x_prev,
                                                   FusionTensor& first_layer_value, const FusionUbatch& ubatch_v,
                                                   int il) const {
    const FusionRecurrentState* mctx_cur = inp->mctx;
    const auto& hp = model().hparams();
    const auto& layer = model().layer(il);

    const int64_t n_tokens_v = ubatch_v.n_tokens;
    const int64_t n_seqs = ubatch_v.n_seqs;
    const int64_t n_embd = hp.n_embd;
    const int64_t head_size = hp.wkv_head_size;
    const int64_t head_count = n_embd / head_size;
    const int64_t n_seq_tokens = ubatch_v.n_seq_tokens;
    const int64_t kv_head = mctx_cur->get_head();

    const bool has_gating = layer.has("time_mix_g1") && layer.has("time_mix_g2");

    FusionTensor sx = sub(x_prev, cur);
    FusionTensor dummy = new_tensor(ArchElemType::F32, n_embd, n_seq_tokens, n_seqs, has_gating ? 6 : 5);
    sx = repeat(sx, dummy);

    FusionTensor xxx = add(mul(sx, layer.t("time_mix_lerp_fused")), cur);

    const int64_t es = xxx.element_size();
    FusionTensor xr = view_2d(xxx, n_embd, n_tokens_v, xxx.nb_dim(1), 0);
    FusionTensor xw = view_2d(xxx, n_embd, n_tokens_v, xxx.nb_dim(1), n_embd * n_tokens_v * es);
    FusionTensor xk = view_2d(xxx, n_embd, n_tokens_v, xxx.nb_dim(1), n_embd * n_tokens_v * 2 * es);
    FusionTensor xv = view_2d(xxx, n_embd, n_tokens_v, xxx.nb_dim(1), n_embd * n_tokens_v * 3 * es);
    FusionTensor xa = view_2d(xxx, n_embd, n_tokens_v, xxx.nb_dim(1), n_embd * n_tokens_v * 4 * es);
    FusionTensor xg = has_gating ? view_2d(xxx, n_embd, n_tokens_v, xxx.nb_dim(1), n_embd * n_tokens_v * 5 * es)
                                 : FusionTensor::absent();

    FusionTensor r = build_lora_mm(layer.t("time_mix_receptance"), xr);
    FusionTensor w = add(build_lora_mm(layer.t("time_mix_w2"),
                                       tanh(build_lora_mm(layer.t("time_mix_w1"), xw))),
                         layer.t("time_mix_w0"));
    w = exp(scale(sigmoid(w), -0.606531f));

    FusionTensor k = build_lora_mm(layer.t("time_mix_key"), xk);
    FusionTensor v = build_lora_mm(layer.t("time_mix_value"), xv);
    if (!first_layer_value.present) {
        first_layer_value = v;
    } else {
        v = add(v, mul(sub(first_layer_value, v),
                       sigmoid(add(build_lora_mm(layer.t("time_mix_v2"),
                                                 build_lora_mm(layer.t("time_mix_v1"), xv)),
                                   layer.t("time_mix_v0")))));
    }
    FusionTensor g = FusionTensor::absent();
    if (layer.has("time_mix_g1") && layer.has("time_mix_g2")) {
        g = build_lora_mm(layer.t("time_mix_g2"), sigmoid(build_lora_mm(layer.t("time_mix_g1"), xg)));
    }
    FusionTensor a = sigmoid(add(build_lora_mm(layer.t("time_mix_a2"),
                                               build_lora_mm(layer.t("time_mix_a1"), xa)),
                                 layer.t("time_mix_a0")));

    FusionTensor kk = reshape_3d(mul(k, layer.t("time_mix_k_k")), head_size, head_count, n_tokens_v);
    kk = l2_norm(kk, 1e-12f);

    FusionTensor ka = mul(k, layer.t("time_mix_k_a"));
    k = add(k, sub(mul(a, ka), ka));

    r = reshape_3d(r, head_size, head_count, n_tokens_v);
    w = reshape_3d(w, head_size, head_count, n_tokens_v);
    k = reshape_3d(k, head_size, head_count, n_tokens_v);
    v = reshape_3d(v, head_size, head_count, n_tokens_v);
    a = reshape_3d(a, head_size, head_count, n_tokens_v);

    FusionTensor wkv_state = build_rs(inp, mctx_cur->get_s_l(il), hp.n_embd_s(), n_seqs);

    FusionTensor wkv_output = rwkv_wkv7(r, w, k, v, neg(kk), mul(kk, a), wkv_state);
    cur = view_1d(wkv_output, n_embd * n_tokens_v, 0);
    wkv_state = view_1d(wkv_output, n_embd * head_size * n_seqs, n_embd * n_tokens_v * wkv_output.element_size());

    build_forward_expand(cpy(wkv_state,
                             view_1d(mctx_cur->get_s_l(il), hp.n_embd_s() * n_seqs,
                                     static_cast<int64_t>(hp.n_embd_s()) * kv_head * mctx_cur->get_s_l(il).element_size())));

    if (layer.has("time_mix_ln") && layer.has("time_mix_ln_b")) {
        cur = reshape_3d(cur, n_embd / head_count, head_count, n_tokens_v);
        cur = norm(cur, 64e-5f);
        cur = reshape_2d(cur, n_embd, n_tokens_v);
        cur = add(mul(cur, layer.t("time_mix_ln")), layer.t("time_mix_ln_b"));
    } else {
        cur = reshape_2d(cur, n_embd, n_tokens_v);
    }
    FusionTensor rk = sum_rows(mul(mul(k, r), reshape_2d(layer.t("time_mix_r_k"), head_size, head_count)));
    cur = add(cur, reshape_2d(mul(v, rk), n_embd, n_tokens_v));

    if (has_gating) {
        cur = mul(cur, g);
    }
    cur = build_lora_mm(layer.t("time_mix_output"), cur);

    return reshape_3d(cur, n_embd, n_seq_tokens, n_seqs);
}

} // namespace quant
