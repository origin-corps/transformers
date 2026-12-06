// rwkv6_base.cpp - RWKV6 time/channel-mix builder base (W1).
//
// Change notice: ported from pinned upstream src/models/rwkv6-base.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming;
// graph ops recorded on FusionArchGraphContext IR with throwing checks;
// arch dispatch via QuantArch; C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

#define ARCH_REQUIRE(cond, msg) \
    do { \
        if (!(cond)) throw std::runtime_error(msg); \
    } while (0)

namespace quant {

FusionTensor FusionRwkv6Base::build_rwkv6_channel_mix(const FusionArchLayer& layer, FusionTensor cur,
                                                      FusionTensor x_prev, QuantArch arch) const {
    FusionTensor sx = sub(x_prev, cur);
    switch (arch) {
        case QuantArch::Rwkv6: {
            FusionTensor xk = add(mul(sx, layer.t("channel_mix_lerp_k")), cur);
            FusionTensor xr = add(mul(sx, layer.t("channel_mix_lerp_r")), cur);

            FusionTensor r = sigmoid(build_lora_mm(layer.t("channel_mix_receptance"), xr));
            FusionTensor k = sqr(relu(build_lora_mm(layer.t("channel_mix_key"), xk)));
            cur = mul(r, build_lora_mm(layer.t("channel_mix_value"), k));
            break;
        }
        default:
            throw std::runtime_error("rwkv6 channel mix: unsupported arch");
    }
    return cur;
}

FusionTensor FusionRwkv6Base::build_rwkv6_time_mix(FusionGraphInputRs* inp, FusionTensor cur, FusionTensor x_prev,
                                                   const FusionUbatch& ubatch_v, int il) const {
    const FusionRecurrentState* mctx_cur = inp->mctx;
    const auto& hp = model().hparams();
    const auto& layer = model().layer(il);

    const int64_t n_tokens_v = ubatch_v.n_tokens;
    const int64_t n_seqs = ubatch_v.n_seqs;
    const int64_t n_seq_tokens = ubatch_v.n_seq_tokens;
    const int64_t n_embd = hp.n_embd;
    const int64_t head_size = hp.wkv_head_size;
    const int64_t n_head = n_embd / head_size;
    const int64_t n_head_kv = hp.n_head_kv(static_cast<uint32_t>(il));
    const int64_t kv_head = mctx_cur->get_head();

    const bool is_qrwkv = !layer.has("time_mix_first");

    FusionTensor sx = sub(x_prev, cur);

    sx = reshape_2d(sx, n_embd, n_tokens_v);
    cur = reshape_2d(cur, n_embd, n_tokens_v);

    FusionTensor xxx = add(mul(sx, layer.t("time_mix_lerp_x")), cur);

    xxx = reshape_4d(tanh(build_lora_mm(layer.t("time_mix_w1"), xxx)),
                     layer.t("time_mix_w1").ne_dim(1) / 5, 1, 5, n_tokens_v);

    xxx = cont(permute(xxx, 0, 1, 3, 2));

    xxx = build_lora_mm(reshape_4d(layer.t("time_mix_w2"), layer.t("time_mix_w2").ne_dim(0),
                                   layer.t("time_mix_w2").ne_dim(1), 1, 5), xxx);

    FusionTensor xw, xk, xv, xr, xg;
    const int64_t es = xxx.element_size();
    if (layer.has("time_mix_lerp_fused")) {
        sx = reshape_3d(sx, n_embd, 1, n_tokens_v);
        cur = reshape_3d(cur, n_embd, 1, n_tokens_v);
        xxx = add(mul(add(xxx, layer.t("time_mix_lerp_fused")), sx), cur);
        xw = view_2d(xxx, n_embd, n_tokens_v, xxx.nb_dim(1), 0);
        xk = view_2d(xxx, n_embd, n_tokens_v, xxx.nb_dim(1), n_embd * n_tokens_v * es);
        xv = view_2d(xxx, n_embd, n_tokens_v, xxx.nb_dim(1), n_embd * n_tokens_v * 2 * es);
        xr = view_2d(xxx, n_embd, n_tokens_v, xxx.nb_dim(1), n_embd * n_tokens_v * 3 * es);
        xg = view_2d(xxx, n_embd, n_tokens_v, xxx.nb_dim(1), n_embd * n_tokens_v * 4 * es);
    } else {
        xw = view_2d(xxx, n_embd, n_tokens_v, xxx.nb_dim(1), 0);
        xk = view_2d(xxx, n_embd, n_tokens_v, xxx.nb_dim(1), n_embd * n_tokens_v * es);
        xv = view_2d(xxx, n_embd, n_tokens_v, xxx.nb_dim(1), n_embd * n_tokens_v * 2 * es);
        xr = view_2d(xxx, n_embd, n_tokens_v, xxx.nb_dim(1), n_embd * n_tokens_v * 3 * es);
        xg = view_2d(xxx, n_embd, n_tokens_v, xxx.nb_dim(1), n_embd * n_tokens_v * 4 * es);

        xw = add(mul(add(xw, layer.t("time_mix_lerp_w")), sx), cur);
        xk = add(mul(add(xk, layer.t("time_mix_lerp_k")), sx), cur);
        xv = add(mul(add(xv, layer.t("time_mix_lerp_v")), sx), cur);
        xr = add(mul(add(xr, layer.t("time_mix_lerp_r")), sx), cur);
        xg = add(mul(add(xg, layer.t("time_mix_lerp_g")), sx), cur);
    }
    FusionTensor r = build_lora_mm(layer.t("time_mix_receptance"), xr);
    FusionTensor k = build_lora_mm(layer.t("time_mix_key"), xk);
    FusionTensor v = build_lora_mm(layer.t("time_mix_value"), xv);
    if (layer.has("time_mix_receptance_b")) {
        r = add(r, layer.t("time_mix_receptance_b"));
    }
    if (layer.has("time_mix_key_b")) {
        k = add(k, layer.t("time_mix_key_b"));
    }
    if (layer.has("time_mix_value_b")) {
        v = add(v, layer.t("time_mix_value_b"));
    }
    FusionTensor g = build_lora_mm(layer.t("time_mix_gate"), xg);
    if (is_qrwkv) {
        g = sigmoid(g);
    } else {
        g = silu(g);
    }
    if (n_head_kv != 0 && n_head_kv != n_head) {
        ARCH_REQUIRE(n_head % n_head_kv == 0, "rwkv6 time mix: head divisibility");
        k = reshape_4d(k, head_size, 1, n_head_kv, n_tokens_v);
        v = reshape_4d(v, head_size, 1, n_head_kv, n_tokens_v);
        FusionTensor tmp = new_tensor(ArchElemType::F32, head_size, n_head / n_head_kv, n_head_kv, n_tokens_v);
        k = repeat(k, tmp);
        v = repeat(v, tmp);
    }
    k = reshape_3d(k, head_size, n_head, n_tokens_v);
    v = reshape_3d(v, head_size, n_head, n_tokens_v);
    r = reshape_3d(r, head_size, n_head, n_tokens_v);

    FusionTensor w = build_lora_mm(layer.t("time_mix_decay_w2"), tanh(build_lora_mm(layer.t("time_mix_decay_w1"), xw)));

    w = add(w, layer.t("time_mix_decay"));
    w = exp(neg(exp(w)));
    w = reshape_3d(w, head_size, n_head, n_tokens_v);

    if (is_qrwkv) {
        k = sub(k, mul(k, w));
    }
    FusionTensor wkv_state = build_rs(inp, mctx_cur->get_s_l(il), hp.n_embd_s(), n_seqs);

    FusionTensor wkv_output;
    if (is_qrwkv) {
        wkv_output = gated_linear_attn(k, v, r, w, wkv_state, std::pow(static_cast<float>(head_size), -0.5f));
    } else {
        wkv_output = rwkv_wkv6(k, v, r, layer.t("time_mix_first"), w, wkv_state);
    }
    cur = view_1d(wkv_output, n_embd * n_tokens_v, 0);
    wkv_state = view_1d(wkv_output, n_embd * head_size * n_seqs, n_embd * n_tokens_v * wkv_output.element_size());

    build_forward_expand(cpy(wkv_state,
                             view_1d(mctx_cur->get_s_l(il), hp.n_embd_s() * n_seqs,
                                     static_cast<int64_t>(hp.n_embd_s()) * kv_head * mctx_cur->get_s_l(il).element_size())));

    if (!is_qrwkv) {
        cur = reshape_3d(cur, n_embd / n_head, n_head, n_tokens_v);
        cur = norm(cur, 64e-5f);
        cur = reshape_2d(cur, n_embd, n_tokens_v);
        cur = add(mul(cur, layer.t("time_mix_ln")), layer.t("time_mix_ln_b"));
    } else {
        cur = reshape_2d(cur, n_embd, n_tokens_v);
    }
    cur = mul(cur, g);
    cur = build_lora_mm(layer.t("time_mix_output"), cur);

    return reshape_3d(cur, n_embd, n_seq_tokens, n_seqs);
}

} // namespace quant

#undef ARCH_REQUIRE
