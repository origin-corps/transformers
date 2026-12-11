// xing4.cpp - Xing4.0 manifold hyper-connection MLA decoder (W7).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, xing4-0). Changed:
// Fusion naming (FusionXing40Model); loaders over FusionArchLoader;
// graph recorded on the Fusion IR: MHC residual streams (hc=4,
// sinkhorn comb with reference clamp to [-30,30] and the transposed
// [src,dst] comb layout of the xing reference kernel; pre gate has no
// eps term), DeepSeek2-style MLA attention in absorbed form (wk_b
// absorption, shared latent KV, wv_b expansion recorded explicitly as
// in DeepSeek-V3.2), dense lead then MoE + shared expert (fused
// gate/up split by view when ffn_gate_up_exps is present), stream-mean
// head collapse. NextN/MTP blocks are excluded from the trunk graph
// (DenseBackbone convention); the MTP graph has no Fusion entry point.
// C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionXing40ModelGraph final : public FusionArchGraphContext {
public:
    FusionXing40ModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                           int64_t head_k_mla, int64_t head_v_mla)
        : FusionArchGraphContext(model, ubatch, cparams), head_k_(head_k_mla), head_v_(head_v_mla) {
        build();
    }

private:
    int64_t head_k_;
    int64_t head_v_;

    FusionTensor eps_tensor(float eps) { return fill(new_tensor(ArchElemType::F32, 1), eps); }

    // Xing sinkhorn over comb [src, dst, nt]: softmax over src (dim0),
    // dst-normalize, then (iters-1) src/dst rounds. Mirrors upstream
    // build_hc_sinkhorn decomposed semantics (shared hc_sinkhorn is
    // the DeepSeek dst-first order, so this arch records its own).
    FusionTensor hc_sinkhorn_xing(FusionTensor comb, float eps, int64_t iters) {
        const FusionTensor eps_t = eps_tensor(eps);
        comb = softmax(comb);
        comb = add(comb, eps_t);
        auto norm_dst = [&]() {
            FusionTensor t = cont(permute(comb, 1, 0, 2, 3));
            FusionTensor sum = add(sum_rows(t), eps_t);
            sum = permute(sum, 1, 0, 2, 3);
            comb = div(comb, sum);
        };
        auto norm_src = [&]() {
            FusionTensor sum = add(sum_rows(comb), eps_t);
            comb = div(comb, sum);
        };
        norm_dst();
        for (int64_t i = 1; i < iters; ++i) {
            norm_src();
            norm_dst();
        }
        return comb;
    }

    void hc_mixes(FusionTensor x, FusionTensor fn, FusionTensor scale_w, FusionTensor base, int il,
                  FusionTensor& pre, FusionTensor& post, FusionTensor& comb) {
        const auto& hp = model().hparams();
        const int64_t hc = hp.dsv4_hc_mult;
        const int64_t nt = x.ne_dim(2);
        const float eps = hp.dsv4_hc_eps;
        FusionTensor flat = reshape_2d(x, hc * hp.n_embd, nt);
        FusionTensor flat_norm = rms_norm(flat, hp.f_norm_rms_eps);
        FusionTensor mixes = build_lora_mm(fn, flat_norm);
        cb(mixes, "hc_mixes", il);
        auto affine = [&](int64_t offset, int64_t width, int64_t si) {
            FusionTensor z = view_2d(mixes, width, nt, mixes.nb_dim(1), offset * mixes.nb_dim(0));
            FusionTensor a = view_1d(scale_w, 1, si * scale_w.element_size());
            FusionTensor b = view_1d(base, width, offset * base.element_size());
            return add(mul(z, a), b);
        };
        // Reference pre gate has no eps term (with_clamp kernel).
        pre = sigmoid(affine(0, hc, 0));
        cb(pre, "hc_pre", il);
        post = scale(sigmoid(affine(hc, hc, 1)), 2.0f);
        cb(post, "hc_post", il);
        FusionTensor comb_lin = clamp(affine(2 * hc, hc * hc, 2), -30.0f, 30.0f);
        comb = hc_sinkhorn_xing(reshape_3d(comb_lin, hc, hc, nt), eps,
                                hp.dsv4_hc_sinkhorn_iters > 0 ? hp.dsv4_hc_sinkhorn_iters : 1);
        cb(comb, "hc_comb", il);
    }

    // Post with [src,dst] comb: out_dst = post_dst*branch + sum_src comb[src,dst]*res_src.
    FusionTensor hc_post_x(FusionTensor branch, FusionTensor residual, FusionTensor post, FusionTensor comb) {
        const auto& hp = model().hparams();
        const int64_t hc = hp.dsv4_hc_mult;
        const int64_t nt = branch.ne_dim(1);
        FusionTensor out = FusionTensor::absent();
        for (int64_t dst = 0; dst < hc; ++dst) {
            FusionTensor post_dst = view_2d(post, 1, nt, post.nb_dim(1), dst * post.element_size());
            FusionTensor cur = mul(branch, post_dst);
            for (int64_t src = 0; src < hc; ++src) {
                FusionTensor res_src = view_2d(residual, hp.n_embd, nt, residual.nb_dim(2),
                                               src * residual.nb_dim(1));
                FusionTensor comb_w = view_2d(comb, 1, nt, comb.nb_dim(2),
                                              src * comb.nb_dim(0) + dst * comb.nb_dim(1));
                cur = add(cur, mul(res_src, comb_w));
            }
            cur = reshape_3d(cur, hp.n_embd, 1, nt);
            out = out.present ? concat(out, cur, 1) : cur;
        }
        return out;
    }

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_head = hp.n_head();
        const int64_t kv_lora = hp.n_lora_kv;
        const int64_t rope_dim = hp.n_rot();
        const int64_t nope_dim = head_k_ - rope_dim;
        const int64_t hc = hp.dsv4_hc_mult;
        const int64_t nt = n_tokens();

        if (head_k_ <= 0 || head_v_ <= 0 || kv_lora <= 0 || rope_dim <= 0 || nope_dim < 1 || hc != 4) {
            throw std::runtime_error("xing40 graph: bad MLA/HC dims (hc must be 4)");
        }
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head_k_));
        const FusionGatingFunc gating = fusion_gating_from_wire(hp.expert_gating_func);

        FusionTensor inp = build_inp_embd(model().tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor streams = reshape_3d(inp, hp.n_embd, 1, nt);
        {
            FusionTensor target = new_tensor(ArchElemType::F32, hp.n_embd, hc, nt);
            streams = repeat(streams, target);
        }
        cb(streams, "hc_init", -1);

        for (int il = 0; il < n_layer; ++il) {
            const auto& layer = model().layer(il);
            if (il < static_cast<int>(t_layer_inp.size())) {
                t_layer_inp.at(static_cast<size_t>(il)) = streams;
            }

            FusionTensor residual = streams;
            FusionTensor pre, post, comb;
            hc_mixes(streams, layer.t("hc_attn_fn"), layer.t("hc_attn_scale"), layer.t("hc_attn_base"), il,
                     pre, post, comb);
            FusionTensor cur = hc_pre(streams, pre);
            cb(cur, "hc_attn_pre", il);
            cur = build_norm(cur, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);

            FusionTensor q = build_lora_mm(layer.t("wq_a"), cur);
            cb(q, "q_a", il);
            q = build_norm(q, layer.t("attn_q_a_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            q = build_lora_mm(layer.t("wq_b"), q);
            q = reshape_3d(q, head_k_, n_head, nt);
            FusionTensor q_nope = view_3d(q, nope_dim, n_head, nt, q.row_size(), q.nb_dim(1), 0);
            FusionTensor q_pe = view_3d(q, rope_dim, n_head, nt, q.row_size(), q.nb_dim(1),
                                        arch_row_size(q.type, nope_dim));
            q_pe = build_rope(q_pe, inp_pos, il);
            cb(q_pe, "q_pe", il);
            q_nope = permute(q_nope, 0, 2, 1, 3);
            FusionTensor q_abs = build_lora_mm(layer.t("wk_b"), q_nope);
            q_abs = permute(q_abs, 0, 2, 1, 3);
            FusionTensor q_states = concat(q_abs, q_pe, 0);
            cb(q_states, "Qcur", il);

            FusionTensor kv_full = build_lora_mm(layer.t("wkv_a_mqa"), cur);
            cb(kv_full, "kv_cmpr_pe", il);
            FusionTensor kv_cmpr = view_2d(kv_full, kv_lora, nt, kv_full.nb_dim(1), 0);
            FusionTensor k_pe = view_3d(kv_full, rope_dim, 1, nt, kv_full.row_size(), kv_full.nb_dim(1),
                                        arch_row_size(kv_full.type, kv_lora));
            k_pe = build_rope(k_pe, inp_pos, il);
            cb(k_pe, "k_pe", il);
            kv_cmpr = build_norm(kv_cmpr, layer.t("attn_kv_a_norm"), FusionTensor::absent(),
                                 FusionNormType::kRms, il);
            kv_cmpr = reshape_3d(kv_cmpr, kv_lora, 1, nt);
            FusionTensor k_states = concat(kv_cmpr, k_pe, 0);
            cb(k_states, "Kcur", il);

            FusionTensor v_target = new_tensor(ArchElemType::F32, kv_lora, n_head, nt);
            FusionTensor v_bcast = repeat(kv_cmpr, v_target);
            FusionTensor v_perm = permute(v_bcast, 0, 2, 1, 3);
            FusionTensor v_mm = build_lora_mm(layer.t("wv_b"), v_perm);
            FusionTensor v_states = cont(permute(v_mm, 0, 2, 1, 3));
            cb(v_states, "Vcur", il);

            cur = build_attn(layer.t("wo"), FusionTensor::absent(), q_states, k_states, v_states, kq_scale, il,
                             true);
            cb(cur, "attn_out", il);
            streams = hc_post_x(cur, residual, post, comb);
            cb(streams, "hc_attn_post", il);

            residual = streams;
            hc_mixes(streams, layer.t("hc_ffn_fn"), layer.t("hc_ffn_scale"), layer.t("hc_ffn_base"), il,
                     pre, post, comb);
            cur = hc_pre(streams, pre);
            cb(cur, "hc_ffn_pre", il);
            cur = build_norm(cur, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_norm", il);

            if (layer.has("ffn_gate_inp")) {
                FusionTensor gate_exps = layer.t("ffn_gate_exps");
                FusionTensor up_exps = layer.t("ffn_up_exps");
                if (layer.has("ffn_gate_up_exps")) {
                    FusionTensor fused = layer.t("ffn_gate_up_exps");
                    const int64_t n_ff_exp = fused.ne_dim(1) / 2;
                    gate_exps = view_3d(fused, fused.ne_dim(0), n_ff_exp, fused.ne_dim(2), fused.nb_dim(1),
                                        fused.nb_dim(2), 0);
                    up_exps = view_3d(fused, fused.ne_dim(0), n_ff_exp, fused.ne_dim(2), fused.nb_dim(1),
                                      fused.nb_dim(2), n_ff_exp * fused.nb_dim(1));
                }
                FusionTensor moe_out = build_moe_ffn(cur, layer.t("ffn_gate_inp"), up_exps, gate_exps,
                                                     layer.t("ffn_down_exps"), layer.t("ffn_exp_probs_b"),
                                                     hp.n_expert, hp.n_expert_used, FusionFfnAct::kSilu,
                                                     hp.expert_weights_norm, hp.expert_weights_scale, gating, il);
                cb(moe_out, "ffn_moe_out", il);
                FusionTensor shexp = build_ffn(cur, layer.t("ffn_up_shexp"), FusionTensor::absent(),
                                                layer.t("ffn_gate_shexp"), FusionTensor::absent(),
                                                layer.t("ffn_down_shexp"), FusionTensor::absent(),
                                                FusionFfnAct::kSilu, il);
                cb(shexp, "ffn_shexp", il);
                cur = add(moe_out, shexp);
                cb(cur, "ffn_out", il);
            } else {
                cur = build_ffn(cur, layer.t("ffn_up"), FusionTensor::absent(),
                                layer.t("ffn_gate"), FusionTensor::absent(),
                                layer.t("ffn_down"), FusionTensor::absent(),
                                FusionFfnAct::kSilu, il);
                cb(cur, "ffn_out", il);
            }
            streams = hc_post_x(cur, residual, post, comb);
            streams = build_cvec(streams, il);
            cb(streams, "l_out", il);
        }

        // Stream-mean head collapse (no hc_head in xing4.0).
        FusionTensor result = view_2d(streams, hp.n_embd, nt, streams.nb_dim(2), 0);
        for (int64_t s = 1; s < hc; ++s) {
            result = add(result, view_2d(streams, hp.n_embd, nt, streams.nb_dim(2), s * streams.nb_dim(1)));
        }
        result = scale(result, 1.0f / static_cast<float>(hc));
        cb(result, "hc_mean", -1);
        result = build_norm(result, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(result, "result_norm", -1);
        t_embd = result;
        result = build_lora_mm(model().output(), result);
        cb(result, "result_output", -1);
        t_logits = result;
    }
};

} // namespace

void FusionXing40Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, false);
    ml.get_u32("attention.q_lora_rank", hp.n_lora_q, true);
    ml.get_u32("attention.kv_lora_rank", hp.n_lora_kv, true);
    ml.get_u32("attention.key_length_mla", head_k_mla_, false);
    ml.get_u32("attention.value_length_mla", head_v_mla_, false);
    if (head_k_mla_ == 0) head_k_mla_ = hp.n_embd_head_k();
    if (head_v_mla_ == 0) head_v_mla_ = hp.n_embd_head_v();
    ml.get_u32_arr("expert_feed_forward_length", hp.n_ff_exp_arr, false);
    ml.get_u32("expert_shared_count", hp.n_expert_shared, true);
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    ml.get_bool("expert_weights_norm", hp.expert_weights_norm, false);
    uint32_t wire_gating = 0;
    ml.get_u32("expert_gating_func", wire_gating, false);
    if (wire_gating == 0) wire_gating = 1; // softmax fallback for files without the key
    hp.expert_gating_func = wire_gating;
    ml.get_u32("hyper_connection_count", hp.dsv4_hc_mult, true);
    ml.get_u32("hyper_connection_sinkhorn_iterations", hp.dsv4_hc_sinkhorn_iters, true);
    ml.get_f32("hyper_connection_epsilon", hp.dsv4_hc_eps, true);
    if (hp.dsv4_hc_mult != 4) {
        throw std::runtime_error("xing40: requires 4 residual streams");
    }
    float yarn_log_mul = 0.0f;
    if (ml.get_f32("rope.scaling.yarn_log_mul", yarn_log_mul, false)) {
        // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX] cancel converter factor; the IR
        // rope scale folds it via rope_yarn_attn_factor when yarn is on.
        (void) yarn_log_mul;
    }
    switch (hp.n_layer()) {
        default: set_size_label("unknown"); break;
    }
}

void FusionXing40Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;
    const int64_t head_k = head_k_mla_ > 0 ? static_cast<int64_t>(head_k_mla_) : hp.n_embd_head_k();
    const int64_t head_v = head_v_mla_ > 0 ? static_cast<int64_t>(head_v_mla_) : hp.n_embd_head_v();
    const int64_t rope_dim = hp.n_rot();
    const int64_t nope_dim = head_k - rope_dim;
    const int64_t q_lora = hp.n_lora_q;
    const int64_t kv_lora = hp.n_lora_kv;
    const int64_t hc = hp.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_mix_dim = (2 + hc) * hc;
    const int64_t n_ff_exp_fallback = n_expert > 0 && hp.n_expert_used > 0 ? n_ff / hp.n_expert_used : n_ff;

    if (head_k <= 0 || head_v <= 0 || kv_lora <= 0 || rope_dim <= 0 || nope_dim < 1 || q_lora <= 0 || hc != 4) {
        throw std::runtime_error("xing40: bad MLA/HC dims (hc must be 4)");
    }

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const uint32_t il = static_cast<uint32_t>(i);

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_q_a_norm", create_tensor(tn("attn_q_a_norm", "weight", i), {q_lora}, kTensorRequired));
        layer.set("attn_kv_a_norm", create_tensor(tn("attn_kv_a_norm", "weight", i), {kv_lora}, kTensorRequired));
        layer.set("wq_a", create_tensor(tn("attn_q_a", "weight", i), {n_embd, q_lora}, kTensorRequired));
        layer.set("wq_b", create_tensor(tn("attn_q_b", "weight", i), {q_lora, n_head * head_k}, kTensorRequired));
        layer.set("wkv_a_mqa", create_tensor(tn("attn_kv_a_mqa", "weight", i), {n_embd, kv_lora + rope_dim},
                                             kTensorRequired));
        layer.set("wk_b", create_tensor(tn("attn_k_b", "weight", i), {nope_dim, kv_lora, n_head}, kTensorRequired));
        layer.set("wv_b", create_tensor(tn("attn_v_b", "weight", i), {kv_lora, head_v, n_head}, kTensorRequired));
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_head * head_v, n_embd}, kTensorRequired));
        layer.set("hc_attn_fn", create_tensor(tn("hc_attn_fn", "weight", i), {hc_dim, hc_mix_dim}, kTensorRequired));
        layer.set("hc_attn_base", create_tensor(tn("hc_attn_base", "weight", i), {hc_mix_dim}, kTensorRequired));
        layer.set("hc_attn_scale", create_tensor(tn("hc_attn_scale", "weight", i), {3}, kTensorRequired));
        layer.set("hc_ffn_fn", create_tensor(tn("hc_ffn_fn", "weight", i), {hc_dim, hc_mix_dim}, kTensorRequired));
        layer.set("hc_ffn_base", create_tensor(tn("hc_ffn_base", "weight", i), {hc_mix_dim}, kTensorRequired));
        layer.set("hc_ffn_scale", create_tensor(tn("hc_ffn_scale", "weight", i), {3}, kTensorRequired));
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));

        if (il < hp.n_layer_dense_lead) {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        } else {
            if (n_expert == 0) throw std::runtime_error("xing40: n_expert must be > 0");
            if (hp.n_expert_used == 0) throw std::runtime_error("xing40: n_expert_used must be > 0");
            uint32_t n_ff_exp_u = 0;
            const int64_t n_ff_exp = hp.ff_exp_at(il, n_ff_exp_u) ? static_cast<int64_t>(n_ff_exp_u)
                                                                  : n_ff_exp_fallback;
            const int64_t n_ff_shexp = n_ff_exp * static_cast<int64_t>(hp.n_expert_shared);
            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert},
                                                    kTensorRequired));
            layer.set("ffn_exp_probs_b", create_tensor(tn("exp_probs_b", "bias", i), {n_expert}, kTensorNotRequired));
            if (manifest_ != nullptr && manifest_->tensors.count(tn("ffn_gate_up_exps", "weight", i)) != 0) {
                layer.set("ffn_gate_up_exps", create_tensor(tn("ffn_gate_up_exps", "weight", i),
                                                            {n_embd, 2 * n_ff_exp, n_expert}, kTensorRequired));
            } else {
                layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i),
                                                         {n_embd, n_ff_exp, n_expert}, kTensorRequired));
                layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i),
                                                       {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            }
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i),
                                                     {n_ff_exp, n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i),
                                                      {n_embd, n_ff_shexp}, kTensorRequired));
            layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i),
                                                      {n_ff_shexp, n_embd}, kTensorRequired));
            layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i),
                                                    {n_embd, n_ff_shexp}, kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionXing40Model::build_arch_graph(FusionUbatch ubatch,
                                                                            FusionArchCparams cparams) const {
    const int64_t head_k = head_k_mla_ > 0 ? static_cast<int64_t>(head_k_mla_) : hparams_.n_embd_head_k();
    const int64_t head_v = head_v_mla_ > 0 ? static_cast<int64_t>(head_v_mla_) : hparams_.n_embd_head_v();
    return std::make_unique<FusionXing40ModelGraph>(*this, ubatch, cparams, head_k, head_v);
}

} // namespace quant
