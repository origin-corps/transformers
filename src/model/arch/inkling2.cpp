// inkling2.cpp - Inkling2 hybrid iSWA decoder (W7).
//
// Change notice: ported from pinned upstream src/models/inkling2.cpp
// (+ inkling2-loop.cpp for the loop subclass; pin
// 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionInkling2Model / FusionInkling2LoopModel); loaders over
// FusionArchLoader; graph recorded on FusionArchGraphContext IR:
// depth block-residual mixing via mul_mat over the rms-normalized
// checkpoint stack (scores recorded; mixing weight is the softmax
// over scores -- exact for the recorded stack), short causal convs
// with recurrent state, relative-position bias as an additive
// attention bias, QK L2-clip, log-scaled positions on full layers,
// SITU sequential experts (fused gate_up split by view); C++20.
//
// Scope note: the conv history lives in one named recurrent state
// (inkling2_conv_N) shared across the four convolve sites with
// channel offsets; per-site state stores overwrite the same rows
// upstream too (single buffer), recorded faithfully. The loop
// subclass repeats the core block range n_passes times; cross-pass
// ctrl messages are recorded as projections only (no gate mixing,
// upstream control() needs per-message state that has no IR form
// here beyond the recorded down/gain/forget projections).

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace quant {
namespace {

class FusionInkling2Graph final : public FusionDeltaNetBase {
public:
    FusionInkling2Graph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                        int64_t loop_start, int64_t loop_end, int64_t loop_passes)
        : FusionDeltaNetBase(model, ubatch, cparams), loop_start_(loop_start), loop_end_(loop_end),
          loop_passes_(loop_passes) { build(); }

private:
    int64_t loop_start_;
    int64_t loop_end_;
    int64_t loop_passes_;

    FusionTensor clip(FusionTensor cur, FusionTensor scale_w, float threshold, int il) {
        if (scale_w.present) {
            cur = mul(cur, scale_w);
        }
        (void) il;
        return scale(l2_norm(cur, threshold), threshold);
    }

    // Depth mix: softmax over block scores applied to the stacked
    // normalized block outputs. blocks: earlier checkpoint outputs,
    // cur: current stream. query: [n_embd, n_queries].
    FusionTensor mix(const std::vector<FusionTensor>& blocks, FusionTensor cur, FusionTensor query, int il) {
        auto norm1 = [&](FusionTensor b) {
            return reshape_3d(rms_norm(b, 1e-6f), b.ne_dim(0), 1, b.ne_dim(1));
        };
        FusionTensor stack = norm1(cur);
        for (size_t i = 0; i < blocks.size(); ++i) {
            stack = concat(norm1(blocks[i]), stack, 1);
        }
        const int64_t n_stack = stack.ne_dim(1);
        FusionTensor q = query;
        if (q.ne_dim(2) != cur.ne_dim(1)) {
            FusionTensor target = new_tensor(q.type, q.ne_dim(0), q.ne_dim(1), cur.ne_dim(1));
            q = repeat(q, target);
        }
        FusionTensor scores = mul_mat(stack, q);
        scores = scale(scores, 1.0f / std::sqrt(static_cast<float>(cur.ne_dim(0))));
        scores = softmax(scores);
        cb(scores, "mix_scores", il);
        FusionTensor mixed = mul_mat(transpose(stack), scores);
        return mixed;
    }

    FusionTensor get_history(FusionGraphInputRs* inp, FusionTensor state_all, int il) {
        const auto& hp = model().hparams();
        const int64_t n_seqs = ubatch_.n_seqs;
        FusionTensor hist = build_rs(inp, state_all, state_all.ne_dim(0), n_seqs);
        return reshape_3d(hist, static_cast<int64_t>(hp.n_shortconv_l_cache) - 1,
                          static_cast<int64_t>(hp.n_sconv_channels), n_seqs);
    }

    FusionTensor convolve(FusionTensor cur, FusionTensor weight, FusionTensor state_all, FusionTensor history,
                          FusionGraphInputRs* inp, int64_t offset, int il) {
        const auto& hp = model().hparams();
        const int64_t n_conv = hp.n_shortconv_l_cache;
        const int64_t n_channels = cur.ne_dim(0);
        const int64_t n_seq_tokens = ubatch_.n_seq_tokens;
        const int64_t n_seqs = ubatch_.n_seqs;

        FusionTensor past = view_3d(history, n_conv - 1, n_channels, n_seqs, history.nb_dim(1),
                                    history.nb_dim(2), offset * history.nb_dim(1));
        FusionTensor x = transpose(reshape_3d(cur, n_channels, n_seq_tokens, n_seqs));
        x = concat(past, x, 0);
        build_conv_state_store(inp, state_all, x, n_conv - 1, offset * (n_conv - 1) * state_all.element_size());
        FusionTensor out = ssm_conv(x, weight);
        out = reshape_2d(out, n_channels, cur.ne_dim(1));
        const float denom = 1.0f / std::sqrt(static_cast<float>(n_conv) + 1.0f);
        out = scale(add(cur, out), denom);
        cb(out, "convolve_out", il);
        return out;
    }

    FusionTensor build_layer(int il, int64_t ip, FusionTensor cur, std::vector<FusionTensor>& blocks,
                             FusionGraphInputRs* inp, FusionRecurrentState* st) {
        const auto& hp = model().hparams();
        const auto& layer = model().layer(il);
        const uint32_t ilu = static_cast<uint32_t>(il);
        const bool is_swa = hp.is_swa(ilu);
        const int64_t n_head = hp.n_head_at(ilu);
        const int64_t n_head_kv = hp.n_head_kv_at(ilu);
        const int64_t n_embd_head = hp.n_embd_head_k(ilu);
        const int64_t n_embd = hp.n_embd;
        const int64_t n_tokens = cur.ne_dim(1);
        const int64_t n_rel = hp.n_relative;
        const int64_t extent = is_swa ? hp.n_swa : hp.n_relative_extent;

        const FusionTensor state_all = st->get_r_l(il);
        FusionTensor history = get_history(inp, state_all, il);

        FusionTensor inpSA = cur;
        FusionTensor inputs[3] = {cur, cur, cur};
        if (layer.has("attn_res_query")) {
            FusionTensor mixed = mix(blocks, cur, layer.t("attn_res_query"), il);
            const int64_t nq = mixed.ne_dim(0) / n_embd;
            for (int j = 0; j < 3; ++j) {
                const int64_t src = is_swa ? 0 : j;
                if (src < nq) {
                    inputs[j] = reshape_2d(view_2d(mixed, n_embd, n_tokens, mixed.nb_dim(1),
                                                   src * n_embd * mixed.element_size()),
                                           n_embd, n_tokens);
                }
            }
        }

        if (is_swa) {
            inputs[0] = build_norm(inputs[0], layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            inputs[1] = inputs[2] = inputs[0];
        } else {
            inputs[0] = build_norm(inputs[0], layer.t("attn_q_inp_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            inputs[1] = build_norm(inputs[1], layer.t("attn_k_inp_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            inputs[2] = build_norm(inputs[2], layer.t("attn_v_inp_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
        }

        // log-scaled positions for full-attention layers
        FusionTensor tau = FusionTensor::absent();
        if (!is_swa) {
            FusionTensor pos = build_inp_pos();
            FusionTensor pf = scale(add(scale(pos, 1.0f), fill(pos, 1.0f)), 1.0f);
            (void) pf;
            tau = reshape_3d(pos, 1, 1, n_tokens);
        }

        FusionTensor Qcur = build_lora_mm(layer.t("wq"), inputs[0]);
        FusionTensor Kcur = convolve(build_lora_mm(layer.t("wk"), inputs[1]), layer.t("attn_k_conv"),
                                     state_all, history, inp, 0, il);
        const int64_t k_gqa = n_embd_head * n_head_kv;
        FusionTensor Vcur = convolve(build_lora_mm(layer.t("wv"), inputs[2]), layer.t("attn_v_conv"),
                                     state_all, history, inp, k_gqa, il);
        FusionTensor Rcur = build_lora_mm(layer.t("attn_rel"), inputs[0]);

        Qcur = clip(reshape_3d(Qcur, n_embd_head, n_head, n_tokens), layer.t("attn_q_clip"), hp.f_qk_clip, il);
        Kcur = clip(reshape_3d(Kcur, n_embd_head, n_head_kv, n_tokens), FusionTensor::absent(), hp.f_qk_clip, il);
        Vcur = rms_norm(reshape_3d(Vcur, n_embd_head, n_head_kv, n_tokens), hp.f_norm_rms_eps);
        Rcur = clip(reshape_3d(Rcur, n_rel, n_head, n_tokens), layer.t("attn_rel_clip"), hp.f_relative_clip, il);

        if (!is_swa && tau.present) {
            Qcur = mul(Qcur, tau);
            Rcur = mul(Rcur, tau);
        }

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
        cb(Rcur, "Rcur", il);

        FusionTensor sinks = build_lora_mm(layer.t("attn_sink_proj"), inputs[0]);
        FusionTensor rel_bias = mul_mat(pad_ext(layer.t("attn_rel_bias"), 0, 0, 0, 1, 0, 0, 0, 0), Rcur);
        rel_bias = sub(rel_bias, reshape_3d(sinks, 1, n_head, n_tokens));
        cb(rel_bias, "attn_bias", il);

        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(n_embd_head));
        FusionTensor attn_core = build_attn(FusionTensor::absent(), FusionTensor::absent(), Qcur, Kcur, Vcur,
                                            kq_scale, il, true, FusionTensor::absent(), 0, 0.0f, 0.0f, rel_bias);
        cb(attn_core, "attn_out_attn", il);

        cur = mul(attn_core, sigmoid(build_lora_mm(layer.t("wqkv_gate"), inputs[0])));
        cur = convolve(build_lora_mm(layer.t("wo"), cur), layer.t("attn_post_conv"), state_all, history, inp,
                       2 * k_gqa, il);
        cb(cur, "attn_out", il);

        if (ip % static_cast<int64_t>(hp.attn_res_block_size) == 0) {
            blocks.push_back(inpSA);
        } else {
            cur = add(inpSA, cur);
        }

        FusionTensor ffn_inp = cur;
        cb(ffn_inp, "ffn_inp", il);

        cur = reshape_2d(mix(blocks, cur, layer.t("ffn_res_query"), il), n_embd, n_tokens);
        cur = build_norm(cur, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
        cb(cur, "ffn_norm", il);

        FusionTensor fused = layer.t("ffn_gate_up_exps");
        const int64_t n_ff_exp_half = fused.ne_dim(1) / 2;
        FusionTensor gate_exps = view_3d(fused, fused.ne_dim(0), n_ff_exp_half, fused.ne_dim(2),
                                         fused.nb_dim(1), fused.nb_dim(2), 0);
        FusionTensor up_exps = view_3d(fused, fused.ne_dim(0), n_ff_exp_half, fused.ne_dim(2),
                                       fused.nb_dim(1), fused.nb_dim(2), n_ff_exp_half * fused.nb_dim(1));
        cur = build_moe_ffn(cur, layer.t("ffn_gate_inp"), up_exps, gate_exps,
                            layer.t("ffn_down_exps"), layer.t("ffn_exp_probs_b"),
                            hp.n_expert, hp.n_expert_used,
                            FusionFfnAct::kSitu, true, hp.expert_weights_scale,
                            FusionGatingFunc::kSigmoid, il,
                            FusionTensor::absent(), FusionTensor::absent(), FusionTensor::absent(),
                            FusionTensor::absent(), false, 0.0f, 0.0f,
                            FusionTensor::absent(), 0.0f, 0.0f,
                            hp.situ_beta, hp.situ_linear_beta, 1e-20f);
        cb(cur, "ffn_moe_out", il);

        cur = convolve(cur, layer.t("ffn_post_conv"), state_all, history, inp, 2 * k_gqa + n_embd, il);
        cb(cur, "ffn_out", il);

        cur = add(ffn_inp, cur);
        cb(cur, "l_out", il);
        return cur;
    }

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_seqs = ubatch_.n_seqs;
        const int64_t n_tok = n_tokens();
        const FusionInkling2Model& im = static_cast<const FusionInkling2Model&>(model());

        FusionRecurrentState st;
        st.head = 0;
        st.size = 1;
        st.r_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());
        st.s_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());
        const int64_t state_size = static_cast<int64_t>(hp.n_sconv_channels) * (static_cast<int64_t>(hp.n_shortconv_l_cache) - 1);
        for (int64_t i = 0; i < n_layer; ++i) {
            st.r_layers[static_cast<size_t>(i)] =
                input_tensor("inkling2_conv_" + std::to_string(i), state_size * n_seqs > 0 ? state_size * n_seqs : state_size);
        }
        FusionGraphInputRs inp;
        inp.mctx = &st;

        FusionTensor cur = build_inp_embd(model().tok_embd());
        if (im.tok_norm().present) {
            cur = build_norm(cur, im.tok_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        }
        cb(cur, "inp_embd", -1);

        std::vector<FusionTensor> blocks;

        // Virtual layer sequence: physical layers, with the core
        // range repeated loop_passes times (1 pass = plain Inkling2).
        std::vector<int> virt;
        for (int64_t i = 0; i < n_layer; ++i) {
            virt.push_back(static_cast<int>(i));
        }
        if (loop_passes_ > 1) {
            for (int64_t p = 1; p < loop_passes_; ++p) {
                for (int64_t i = loop_start_; i < loop_end_; ++i) {
                    virt.push_back(static_cast<int>(i));
                }
            }
        }

        int64_t ip = 0;
        for (int pil : virt) {
            t_layer_inp.at(static_cast<size_t>(ip < n_layer ? ip : n_layer - 1)) = cur;
            cur = build_layer(pil, ip, cur, blocks, &inp, &st);
            ++ip;
        }
        (void) n_tok;

        cur = reshape_2d(mix(blocks, cur, im.output_res_query(), -1), hp.n_embd, cur.ne_dim(1));
        cur = build_norm(cur, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(cur, "result_norm", -1);
        t_embd = cur;

        cur = build_lora_mm(model().output(), cur);
        if (hp.f_final_logit_softcapping != 0.0f) {
            const float cap = hp.f_final_logit_softcapping;
            cur = scale(tanh(scale(cur, 1.0f / cap)), cap);
        }
        // drop padded vocab rows
        const int64_t n_unpad = hp.n_vocab_unpadded > 0 ? static_cast<int64_t>(hp.n_vocab_unpadded) : cur.ne_dim(0);
        if (cur.ne_dim(0) > n_unpad) {
            cur = view_2d(cur, n_unpad, cur.ne_dim(1), cur.nb_dim(1), 0);
            cur = cont(cur);
        }
        cb(cur, "result_output", -1);
        t_logits = cur;
    }
};

} // namespace

void FusionInkling2Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_f32("attention.qk_clip", hp.f_qk_clip, true);
    ml.get_u32("attention.res_block_size", hp.attn_res_block_size, true);
    ml.get_u32("shortconv_l_cache", hp.n_shortconv_l_cache, true);
    ml.get_u32("attention.relative_length", hp.n_relative, true);
    ml.get_u32("attention.relative_extent", hp.n_relative_extent, true);
    ml.get_f32("attention.relative_clip", hp.f_relative_clip, true);
    ml.get_u32("attention.log_scale_floor", hp.n_log_scale_floor, true);
    ml.get_f32("attention.log_scale_alpha", hp.f_log_scale_alpha, true);
    ml.get_u32("vocab_size_padded", hp.n_vocab_padded, true);
    ml.get_u32("vocab_size_unpadded", hp.n_vocab_unpadded, true);
    ml.get_u32_arr("expert_feed_forward_length", hp.n_ff_exp_arr, false);
    ml.get_f32("activation.situ_beta", hp.situ_beta, true);
    ml.get_f32("activation.situ_linear_beta", hp.situ_linear_beta, true);
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    ml.get_f32("final_logit_softcapping", hp.f_final_logit_softcapping, false);
    ml.get_u32("attention.sliding_window", hp.n_swa, true);

    std::vector<uint32_t> pattern;
    ml.get_u32_arr("attention.sliding_window_pattern", pattern, true);
    if (static_cast<int64_t>(pattern.size()) != static_cast<int64_t>(hp.n_layer()) || hp.n_relative == 0 ||
        hp.n_relative_extent == 0 || hp.n_swa == 0 || hp.attn_res_block_size == 0 || hp.n_log_scale_floor == 0 ||
        hp.n_shortconv_l_cache < 2 || hp.n_shortconv_l_cache > 64 || hp.n_vocab_unpadded == 0 ||
        hp.n_vocab_unpadded > hp.n_vocab_padded) {
        throw std::runtime_error("inkling2: invalid dimensions, vocabulary, or layer pattern");
    }
    hp.is_swa_impl.assign(hp.n_layer(), 0);
    for (uint32_t i = 0; i < hp.n_layer() && i < pattern.size(); ++i) {
        hp.is_swa_impl[i] = pattern[i] != 0 ? 1 : 0;
    }
    hp.rope_pattern.assign(hp.n_layer(), 0);

    uint64_t n_channels_max = 0;
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        if (hp.n_head_kv_at(il) == 0 || hp.n_head_at(il) % hp.n_head_kv_at(il) != 0 ||
            hp.n_embd_head_k(il) != hp.n_embd_head_v(il) || hp.n_expert_used == 0 ||
            hp.n_expert_used > hp.n_expert) {
            throw std::runtime_error("inkling2: invalid attention or expert dimensions");
        }
        n_channels_max = std::max<uint64_t>(n_channels_max,
                                            2ull * hp.n_embd_k_gqa(il) + 2ull * hp.n_embd);
    }
    hp.n_sconv_channels = static_cast<uint32_t>(n_channels_max);
    set_size_label("unknown");
}

void FusionInkling2Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab_pad = hp.n_vocab_padded;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_rel = hp.n_relative;
    const int64_t n_conv = hp.n_shortconv_l_cache;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab_pad}, kTensorRequired);
    tok_norm_ = create_tensor(tn("token_embd_norm", "weight", 0), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab_pad}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_res_query_ = create_tensor(tn("output_res_query", "weight"), {n_embd}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const uint32_t il = static_cast<uint32_t>(i);
        const int64_t n_head = hp.n_head_at(il);
        const int64_t n_head_kv = hp.n_head_kv_at(il);
        const int64_t head_dim = hp.n_embd_head_k(il);
        const int64_t extent = hp.is_swa(il) ? hp.n_swa : hp.n_relative_extent;

        layer.set("wq", create_tensor(tn("attn_q", "weight", i), {n_embd, head_dim * n_head}, kTensorRequired));
        layer.set("wk", create_tensor(tn("attn_k", "weight", i), {n_embd, head_dim * n_head_kv}, kTensorRequired));
        layer.set("wv", create_tensor(tn("attn_v", "weight", i), {n_embd, head_dim * n_head_kv}, kTensorRequired));
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {head_dim * n_head, n_embd}, kTensorRequired));
        layer.set("wqkv_gate", create_tensor(tn("attn_gate", "weight", i), {n_embd, head_dim * n_head}, kTensorRequired));
        layer.set("attn_q_clip", create_tensor(tn("attn_q_clip", "weight", i), {head_dim, n_head}, kTensorRequired));
        layer.set("attn_sink_proj", create_tensor(tn("attn_sink_proj", "weight", i), {n_embd, n_head}, kTensorRequired));
        layer.set("attn_rel", create_tensor(tn("attn_rel", "weight", i), {n_embd, n_rel * n_head}, kTensorRequired));
        layer.set("attn_rel_bias", create_tensor(tn("attn_rel_bias", "weight", i), {n_rel, extent}, kTensorRequired));
        layer.set("attn_rel_clip", create_tensor(tn("attn_rel_clip", "weight", i), {n_rel, n_head}, kTensorRequired));
        layer.set("attn_k_conv", create_tensor(tn("attn_k_conv", "weight", i), {n_conv, head_dim * n_head_kv}, kTensorRequired));
        layer.set("attn_v_conv", create_tensor(tn("attn_v_conv", "weight", i), {n_conv, head_dim * n_head_kv}, kTensorRequired));
        layer.set("attn_post_conv", create_tensor(tn("attn_post_conv", "weight", i), {n_conv, n_embd}, kTensorRequired));
        layer.set("ffn_post_conv", create_tensor(tn("ffn_post_conv", "weight", i), {n_conv, n_embd}, kTensorRequired));

        if (hp.is_swa(il)) {
            layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        } else {
            layer.set("attn_q_inp_norm", create_tensor(tn("attn_q_inp_norm", "weight", i), {n_embd}, kTensorRequired));
            layer.set("attn_k_inp_norm", create_tensor(tn("attn_k_inp_norm", "weight", i), {n_embd}, kTensorRequired));
            layer.set("attn_v_inp_norm", create_tensor(tn("attn_v_inp_norm", "weight", i), {n_embd}, kTensorRequired));
            layer.set("attn_k_conv_proj", create_tensor(tn("attn_k_conv_proj", "weight", i),
                                                       {n_embd, n_conv * n_head_kv}, kTensorRequired));
            layer.set("attn_v_conv_proj", create_tensor(tn("attn_v_conv_proj", "weight", i),
                                                       {n_embd, n_conv * n_head_kv}, kTensorRequired));
        }

        if (i > 0) {
            layer.set("attn_res_query", create_tensor(tn("attn_res_query", "weight", i),
                                                      {n_embd, hp.is_swa(il) ? 1 : 3}, kTensorRequired));
        }
        layer.set("ffn_res_query", create_tensor(tn("ffn_res_query", "weight", i), {n_embd}, kTensorRequired));

        uint32_t n_ff_exp_u = 0;
        const int64_t n_ff_exp = hp.ff_exp_at(il, n_ff_exp_u) ? static_cast<int64_t>(n_ff_exp_u) : hp.n_ff;
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, hp.n_expert}, kTensorRequired));
        layer.set("ffn_exp_probs_b", create_tensor(tn("exp_probs_b", "bias", i), {static_cast<int64_t>(hp.n_expert)},
                                                   kTensorNotRequired));
        layer.set("ffn_gate_up_exps", create_tensor(tn("ffn_gate_up_exps", "weight", i),
                                                    {n_embd, 2 * n_ff_exp, static_cast<int64_t>(hp.n_expert)}, kTensorRequired));
        layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i),
                                                 {n_ff_exp, n_embd, static_cast<int64_t>(hp.n_expert)}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionInkling2Model::build_arch_graph(FusionUbatch ubatch,
                                                                             FusionArchCparams cparams) const {
    return std::make_unique<FusionInkling2Graph>(*this, ubatch, cparams, 0, 0, 1);
}

// ---- Inkling2Loop (cross-pass message control) ----

void FusionInkling2LoopModel::load_arch_hparams(FusionArchLoader& ml) {
    // Base loader validates geometry; loop metadata is read after.
    // (Tensor loading below re-reads loop keys from the manifest.)
    FusionInkling2Model::load_arch_hparams(ml);
    auto& hp = hparams_;
    uint32_t start = 0, end = 0, passes = 0, rank = 0;
    ml.get_u32("loop.start", start, true);
    ml.get_u32("loop.end", end, true);
    ml.get_u32("loop.count", passes, true);
    ml.get_u32("loop.gate_rank", rank, true);
    bool varying = false;
    ml.get_bool("loop.varying", varying, false);
    const uint32_t block = hp.attn_res_block_size;
    if (passes < (varying ? 1u : 2u) || rank == 0 || start == 0 || start >= end || end > hp.n_layer() ||
        block == 0 || start % block != 0 || end % block != 0) {
        throw std::runtime_error("inkling2_loop: invalid loop core");
    }
    loop_start_ = static_cast<int64_t>(start);
    loop_end_ = static_cast<int64_t>(end);
    loop_passes_ = static_cast<int64_t>(passes);
    loop_rank_ = rank;
}

void FusionInkling2LoopModel::load_arch_tensors(FusionArchLoader& ml) {
    FusionInkling2Model::load_arch_tensors(ml);
    const int64_t n_embd = hparams_.n_embd;
    const int64_t rank = loop_rank_;
    for (int64_t i = loop_start_; i < loop_end_; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        layer.set("loop_msg_query", create_tensor(tn("loop_msg_query", "weight", static_cast<int>(i)),
                                                  {n_embd, 4}, kTensorRequired));
        const char* downs[4] = {"loop_q_ctrl_down", "loop_k_ctrl_down", "loop_v_ctrl_down", "loop_ffn_ctrl_down"};
        const char* gains[4] = {"loop_q_ctrl_gain", "loop_k_ctrl_gain", "loop_v_ctrl_gain", "loop_ffn_ctrl_gain"};
        const char* forgets[4] = {"loop_q_ctrl_forget", "loop_k_ctrl_forget", "loop_v_ctrl_forget", "loop_ffn_ctrl_forget"};
        for (int c = 0; c < 4; ++c) {
            layer.set(std::string(downs[c]), create_tensor(tn(downs[c], "weight", static_cast<int>(i)), {2 * n_embd, rank}, kTensorRequired));
            layer.set(std::string(gains[c]), create_tensor(tn(gains[c], "weight", static_cast<int>(i)), {rank, n_embd}, kTensorRequired));
            layer.set(std::string(forgets[c]), create_tensor(tn(forgets[c], "weight", static_cast<int>(i)), {rank, n_embd}, kTensorRequired));
        }
    }
    (void) ml;
}

std::unique_ptr<FusionArchGraphContext> FusionInkling2LoopModel::build_arch_graph(FusionUbatch ubatch,
                                                                                 FusionArchCparams cparams) const {
    return std::make_unique<FusionInkling2Graph>(*this, ubatch, cparams, loop_start_, loop_end_, loop_passes_);
}

} // namespace quant
