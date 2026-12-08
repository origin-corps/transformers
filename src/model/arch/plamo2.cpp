// plamo2.cpp - Plamo2 hybrid Mamba/attention decoder (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, plamo2). Changed:
// Fusion naming (FusionPlamo2Model); loaders over FusionArchLoader;
// direct hybrid graph on FusionMambaBase: pre-norm mixer (custom
// Plamo2 Mamba layer with B/C/dt RMS norms, or attention with 2D
// per-head Q/K norms), post-mixer norm + residual, sequential
// split-SwiGLU FFN with post norm + residual; recurrent layers are
// those with zero KV heads (attention.head_count_kv array); named
// per-layer conv/SSM states (plamo2_conv_N / plamo2_ssm_N); C++20.

#include <quant/arch_models.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace quant {
namespace {

class FusionPlamo2ModelGraph final : public FusionMambaBase {
public:
    FusionPlamo2ModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                           const std::vector<bool>& recurrent)
        : FusionMambaBase(model, ubatch, cparams), recurrent_(recurrent) {
        build();
    }

private:
    const std::vector<bool>& recurrent_;

    FusionTensor build_plamo2_attn_layer(FusionTensor cur, FusionTensor inp_pos, int il) {
        const auto& hp = model().hparams();
        const auto& layer = model().layer(il);
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv_at(static_cast<uint32_t>(il));
        auto qkv = build_qkv(layer, cur, hp.n_embd_head_k(), n_head, n_head_kv, il);
        FusionTensor q = build_norm(qkv.q, layer.t("attn_q_norm"), FusionTensor::absent(),
                                    FusionNormType::kRms, il);
        cb(q, "Qcur_normed", il);
        q = build_rope(q, inp_pos, il);
        FusionTensor k = build_norm(qkv.k, layer.t("attn_k_norm"), FusionTensor::absent(),
                                    FusionNormType::kRms, il);
        cb(k, "Kcur_normed", il);
        k = build_rope(k, inp_pos, il);
        cb(q, "Qcur", il);
        cb(k, "Kcur", il);
        cb(qkv.v, "Vcur", il);
        FusionTensor out = build_attn(layer.t("wo"), FusionTensor::absent(), q, k, qkv.v,
                                      1.0f / std::sqrt(static_cast<float>(hp.n_embd_head_v())), il, true);
        cb(out, "attn_out", il);
        return out;
    }

    FusionTensor build_plamo2_mamba_layer(FusionGraphInputRs* inp, FusionTensor cur, int il) {
        const FusionRecurrentState* mctx_cur = inp->mctx;
        const auto& hp = model().hparams();
        const auto& layer = model().layer(il);
        const int64_t kv_head = mctx_cur->get_head();

        const int64_t d_conv = hp.ssm_d_conv;
        const int64_t d_inner = hp.ssm_d_inner;
        const int64_t d_state = hp.ssm_d_state;
        const int64_t n_heads = hp.ssm_dt_rank;
        const int64_t n_group = hp.ssm_n_group;
        const int64_t n_seqs = ubatch_.n_seqs;
        const int64_t n_seq_tokens = ubatch_.n_seq_tokens;
        const int64_t head_dim = n_heads > 0 ? d_inner / n_heads : 0;
        const int64_t dt_dim = std::max<int64_t>(64, static_cast<int64_t>(hp.n_embd) / 16);

        if (n_seqs == 0 || !ubatch_.equal_seqs() || ubatch_.n_tokens != n_seq_tokens * n_seqs ||
            n_heads <= 0 || d_inner % n_heads != 0 || n_group != 0) {
            throw std::runtime_error("plamo2 mamba layer: bad ubatch/ssm configuration");
        }

        const FusionTensor conv_states_all = mctx_cur->get_r_l(il);
        const FusionTensor ssm_states_all = mctx_cur->get_s_l(il);

        FusionTensor conv = build_rs(inp, conv_states_all, hp.n_embd_r(), n_seqs);
        conv = reshape_3d(conv, d_conv - 1, d_inner, n_seqs);
        cur = reshape_3d(cur, cur.ne_dim(0), n_seq_tokens, n_seqs);

        FusionTensor zx = build_lora_mm(layer.t("ssm_in"), cur);
        cb(zx, "mamba_in_proj", il);
        zx = permute(zx, 0, 2, 1, 3);
        zx = cont(reshape_4d(zx, head_dim * 2, n_heads, n_seq_tokens, n_seqs));
        FusionTensor x = view_4d(zx, head_dim, n_heads, n_seq_tokens, n_seqs, zx.nb_dim(1), zx.nb_dim(2),
                                 zx.nb_dim(3), head_dim * zx.element_size());
        x = cont(reshape_3d(x, head_dim * n_heads, n_seq_tokens, n_seqs));
        cb(x, "mamba_x_split", il);
        FusionTensor z = view_4d(zx, head_dim, n_heads, n_seq_tokens, n_seqs, zx.nb_dim(1), zx.nb_dim(2),
                                 zx.nb_dim(3), 0);
        cb(z, "mamba_z_split", il);

        {
            FusionTensor conv_x = concat(conv, transpose(x), 0);
            cb(conv_x, "mamba_conv1d_input", il);
            FusionTensor last_conv = view_3d(conv_x, d_conv - 1, d_inner, n_seqs, conv_x.nb_dim(1),
                                             conv_x.nb_dim(2), n_seq_tokens * conv_x.nb_dim(0));
            build_forward_expand(cpy(last_conv, view_1d(conv_states_all, (d_conv - 1) * d_inner * n_seqs,
                                                        kv_head * (d_conv - 1) * d_inner *
                                                            conv_states_all.element_size())));
            x = ssm_conv(conv_x, layer.t("ssm_conv1d"));
            cb(x, "mamba_conv1d", il);
            x = silu(x);
        }

        FusionTensor x_bcdt = build_lora_mm(layer.t("ssm_x"), x);
        cb(x_bcdt, "mamba_bcdt_proj", il);
        FusionTensor b = view_3d(x_bcdt, d_state, n_seq_tokens, n_seqs, x_bcdt.nb_dim(1), x_bcdt.nb_dim(2), 0);
        FusionTensor c = view_3d(x_bcdt, d_state, n_seq_tokens, n_seqs, x_bcdt.nb_dim(1), x_bcdt.nb_dim(2),
                                 x_bcdt.element_size() * d_state);
        FusionTensor dt = view_3d(x_bcdt, dt_dim, n_seq_tokens, n_seqs, x_bcdt.nb_dim(1), x_bcdt.nb_dim(2),
                                  x_bcdt.element_size() * (2 * d_state));
        b = build_norm(b, layer.t("ssm_b_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
        c = build_norm(c, layer.t("ssm_c_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
        dt = build_norm(dt, layer.t("ssm_dt_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
        dt = build_lora_mm(layer.t("ssm_dt"), dt);
        dt = add(dt, layer.t("ssm_dt_b"));
        cb(dt, "mamba_dt_proj", il);

        FusionTensor a = reshape_2d(layer.t("ssm_a"), 1, n_heads);
        x = view_4d(x, head_dim, n_heads, n_seq_tokens, n_seqs, head_dim * x.element_size(),
                    head_dim * n_heads * x.element_size(), head_dim * n_heads * n_seq_tokens * x.element_size(), 0);
        b = view_4d(b, d_state, 1, n_seq_tokens, n_seqs, d_state * b.nb_dim(0), b.nb_dim(1), b.nb_dim(2), 0);
        c = view_4d(c, d_state, 1, n_seq_tokens, n_seqs, d_state * c.nb_dim(0), c.nb_dim(1), c.nb_dim(2), 0);

        auto get_ssm_rows = [&](FusionArchGraphContext* gctx, FusionTensor states, FusionTensor ids) {
            FusionTensor ssm = gctx->reshape_4d(states, d_state, head_dim, n_heads, mctx_cur->get_size());
            return gctx->ssm_scan(ssm, x, dt, a, b, c, ids, 1);
        };
        FusionTensor y_ssm = build_rs(inp, ssm_states_all, hp.n_embd_s(), n_seqs, get_ssm_rows);
        cb(y_ssm, "mamba_ssm_scan", il);
        build_forward_expand(cpy(view_1d(y_ssm, n_heads * head_dim * d_state * n_seqs,
                                         n_heads * head_dim * n_seq_tokens * n_seqs * y_ssm.element_size()),
                                 view_1d(ssm_states_all, n_heads * head_dim * d_state * n_seqs,
                                         kv_head * n_seqs * n_heads * head_dim * d_state *
                                             ssm_states_all.element_size())));

        FusionTensor y = view_4d(y_ssm, head_dim, n_heads, n_seq_tokens, n_seqs, head_dim * x.element_size(),
                                 head_dim * n_heads * x.element_size(),
                                 head_dim * n_heads * n_seq_tokens * x.element_size(), 0);
        FusionTensor d = reshape_2d(layer.t("ssm_d"), 1, n_heads);
        y = add(y, mul(x, d));
        cb(y, "mamba_y_add_d", il);
        y = swiglu_split(cont(z), y);
        cb(y, "mamba_y_swiglu_z", il);
        y = view_3d(y, head_dim * n_heads, n_seq_tokens, n_seqs, y.nb_dim(2), y.nb_dim(3), 0);
        FusionTensor out = build_lora_mm(layer.t("ssm_out"), y);
        cb(out, "mamba_out_proj", il);
        return reshape_2d(out, out.ne_dim(0), n_seq_tokens * n_seqs);
    }

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_seqs = ubatch_.n_seqs;
        const int64_t d_conv = hp.ssm_d_conv;
        const int64_t d_inner = hp.ssm_d_inner;
        const int64_t d_state = hp.ssm_d_state;
        const int64_t conv_len = d_conv > 0 ? d_conv - 1 : 0;
        const int64_t conv_size = conv_len * d_inner;
        const int64_t ssm_size = d_state * d_inner;

        FusionRecurrentState st;
        st.head = 0;
        st.size = 1;
        st.r_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());
        st.s_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());
        FusionGraphInputRs inp;
        inp.mctx = &st;

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        cb(inpL, "embedding_output", -1);
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids();

        for (int il = 0; il < n_layer; ++il) {
            t_layer_inp.at(static_cast<size_t>(il)) = inpL;
            FusionTensor residual = inpL;
            const auto& layer = model().layer(il);
            const bool is_recr = il < static_cast<int>(recurrent_.size()) ? recurrent_[static_cast<size_t>(il)] : false;

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(),
                                          FusionNormType::kRms, il);
            if (is_recr) {
                FusionTensor conv_state = input_tensor("plamo2_conv_" + std::to_string(il),
                                                       conv_size * n_seqs > 0 ? conv_size * n_seqs : conv_size);
                FusionTensor ssm_state = input_tensor("plamo2_ssm_" + std::to_string(il),
                                                      ssm_size * n_seqs > 0 ? ssm_size * n_seqs : ssm_size);
                st.r_layers[static_cast<size_t>(il)] = conv_state;
                st.s_layers[static_cast<size_t>(il)] = ssm_state;
                cur = build_plamo2_mamba_layer(&inp, cur, il);
            } else {
                cur = build_plamo2_attn_layer(cur, inp_pos, il);
            }

            if (il == n_layer - 1 && inp_out_ids.present) {
                cur = get_rows(cur, inp_out_ids);
                residual = get_rows(residual, inp_out_ids);
            }
            cur = build_norm(cur, layer.t("attn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_post_norm", il);
            cur = add(cur, residual);
            cb(cur, "attn_residual", il);
            residual = cur;

            cur = build_norm(cur, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_norm", il);
            {
                FusionTensor fused = mul_mat(layer.t("ffn_up"), cur);
                const int64_t n_ff_half = layer.t("ffn_down").ne_dim(0);
                const int64_t n_tok = fused.ne_dim(1);
                FusionTensor gate_half = view_2d(fused, n_ff_half, n_tok, fused.nb_dim(1), 0);
                FusionTensor value_half = view_2d(fused, n_ff_half, n_tok, fused.nb_dim(1),
                                                  arch_row_size(fused.type, n_ff_half));
                cur = swiglu_split(gate_half, value_half);
                cb(cur, "ffn_swiglu", il);
                cur = mul_mat(layer.t("ffn_down"), cur);
                cb(cur, "ffn_out", il);
            }
            cur = build_norm(cur, layer.t("ffn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_post_norm", il);
            cur = add(cur, residual);
            cb(cur, "ffn_residual", il);
            inpL = cur;
        }

        FusionTensor cur = build_norm(inpL, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(cur, "result_norm", -1);
        t_embd = cur;
        cur = build_lora_mm(model().output(), cur);
        cb(cur, "result_output", -1);
        t_logits = cur;
    }
};

} // namespace

void FusionPlamo2Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);

    recurrent_.assign(hp.n_layer(), false);
    if (const FusionKvValue* arr = ml.file.find_kv(ml.key("attention.head_count_kv"))) {
        if (arr->kind == FusionKvValue::Kind::kArrU32) {
            for (uint32_t i = 0; i < hp.n_layer(); ++i) {
                const bool is_recr = i < arr->arr_u32.size() && arr->arr_u32[i] == 0;
                recurrent_[i] = is_recr;
            }
        }
    }
    if (recurrent_.empty() || (!hp.n_head_kv_arr.empty())) {
        for (uint32_t i = 0; i < hp.n_layer(); ++i) {
            recurrent_[i] = hp.n_head_kv_at(i) == 0;
        }
    }

    switch (hp.n_layer()) {
        case 16: set_size_label("1B"); break;
        case 32:
            if (hp.n_embd == 2048) set_size_label("2B");
            else if (hp.n_embd == 4096) set_size_label("8B");
            else set_size_label("unknown");
            break;
        default: set_size_label("unknown"); break;
    }
}

void FusionPlamo2Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t qk_dim = hp.n_embd_head_k();
    const int64_t v_dim = hp.n_embd_head_v();
    const int64_t n_ff = hp.n_ff;

    const int64_t d_conv = hp.ssm_d_conv;
    const int64_t d_inner = hp.ssm_d_inner;
    const int64_t d_state = hp.ssm_d_state;
    const int64_t n_ssm_heads = hp.ssm_dt_rank;
    const int64_t n_group = hp.ssm_n_group;
    const int64_t dt_dim = std::max<int64_t>(64, n_embd / 16);

    if (d_conv == 0 || d_inner == 0 || d_state == 0 || n_ssm_heads == 0) {
        throw std::runtime_error("plamo2: ssm.conv_kernel/inner_size/state_size/time_step_rank must be > 0");
    }
    if (n_group != 0) {
        throw std::runtime_error("plamo2: ssm.group_count must be 0 (grouped heads unsupported)");
    }

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const bool is_recr = i < static_cast<int>(recurrent_.size()) ? recurrent_[static_cast<size_t>(i)] : false;

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));

        if (is_recr) {
            layer.set("ssm_in", create_tensor(tn("ssm_in", "weight", i), {n_embd, 2 * d_inner}, kTensorRequired));
            layer.set("ssm_conv1d", create_tensor(tn("ssm_conv1d", "weight", i), {d_conv, d_inner}, kTensorRequired));
            layer.set("ssm_x", create_tensor(tn("ssm_x", "weight", i), {d_inner, dt_dim + 2 * d_state},
                                             kTensorRequired));
            layer.set("ssm_dt", create_tensor(tn("ssm_dt", "weight", i), {dt_dim, n_ssm_heads}, kTensorRequired));
            layer.set("ssm_dt_b", create_tensor(tn("ssm_dt", "bias", i), {n_ssm_heads}, kTensorRequired));
            layer.set("ssm_a", create_tensor(tn("ssm_a", "", i), {n_ssm_heads}, kTensorRequired));
            layer.set("ssm_d", create_tensor(tn("ssm_d", "", i), {n_ssm_heads}, kTensorRequired));
            layer.set("ssm_out", create_tensor(tn("ssm_out", "weight", i), {d_inner, n_embd}, kTensorRequired));
            layer.set("ssm_dt_norm", create_tensor(tn("ssm_dt_norm", "", i), {dt_dim}, kTensorRequired));
            layer.set("ssm_b_norm", create_tensor(tn("ssm_b_norm", "", i), {d_state}, kTensorRequired));
            layer.set("ssm_c_norm", create_tensor(tn("ssm_c_norm", "", i), {d_state}, kTensorRequired));
        } else {
            const int64_t n_head_kv = hp.n_head_kv_at(static_cast<uint32_t>(i));
            layer.set("wqkv", create_tensor(tn("attn_qkv", "weight", i),
                                            {n_embd, qk_dim * n_head + qk_dim * n_head_kv + v_dim * n_head_kv},
                                            kTensorRequired));
            layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {qk_dim, n_head}, kTensorRequired));
            layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {qk_dim, n_head_kv},
                                                   kTensorRequired));
            layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_head * v_dim, n_embd}, kTensorRequired));
        }

        layer.set("attn_post_norm", create_tensor(tn("attn_post_norm", "", i), {n_embd}, kTensorRequired));
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff * 2}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_post_norm", create_tensor(tn("ffn_post_norm", "", i), {n_embd}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionPlamo2Model::build_arch_graph(FusionUbatch ubatch,
                                                                            FusionArchCparams cparams) const {
    return std::make_unique<FusionPlamo2ModelGraph>(*this, ubatch, cparams, recurrent_);
}

} // namespace quant
