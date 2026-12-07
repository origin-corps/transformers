// dense_backbone.cpp - shared dense/MoE decoder backbone (W3 base).
//
// Change notice: new Fusion graph-builder base for the W3 arch cluster
// (pinned upstream pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed:
// Fusion naming; the graph records FusionArchGraphContext IR with
// throwing checks; per-arch variation enters through
// FusionDenseArchOptions plus hyperparameter fields (scales, rope
// enable) that the arch loaders fill from file metadata. C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

#define ARCH_REQUIRE(cond, msg) \
    do { \
        if (!(cond)) throw std::runtime_error(msg); \
    } while (0)

namespace quant {
namespace {

void build_qkv_full_norm(FusionDenseBackboneGraph& self, const FusionArchLayer& layer, FusionTensor x,
                         const FusionArchHyperparams& hp, int64_t n_head, int64_t n_head_kv,
                         FusionNormType qk_type, int il, FusionTensor& out_q, FusionTensor& out_k,
                         FusionTensor& out_v) {
    const int64_t n_tokens_v = x.ne_dim(1);
    FusionTensor q = self.mul_mat(layer.t("wq"), x);
    if (layer.t("wq_b").present) {
        q = self.add(q, layer.t("wq_b"));
    }
    q = self.build_norm(q, layer.t("attn_q_norm"), FusionTensor::absent(), qk_type, il);
    self.cb(q, "Qcur_normed", il);
    out_q = self.reshape_3d(q, hp.n_embd_head_k(), n_head, n_tokens_v);

    FusionTensor k = self.mul_mat(layer.t("wk"), x);
    if (layer.t("wk_b").present) {
        k = self.add(k, layer.t("wk_b"));
    }
    k = self.build_norm(k, layer.t("attn_k_norm"), FusionTensor::absent(), qk_type, il);
    self.cb(k, "Kcur_normed", il);
    out_k = self.reshape_3d(k, hp.n_embd_head_k(), n_head_kv, n_tokens_v);

    FusionTensor v = self.mul_mat(layer.t("wv"), x);
    if (layer.t("wv_b").present) {
        v = self.add(v, layer.t("wv_b"));
    }
    out_v = self.reshape_3d(v, hp.n_embd_head_v(), n_head_kv, n_tokens_v);
}

} // namespace

FusionDenseBackboneGraph::FusionDenseBackboneGraph(const FusionArchModelBase& model, FusionUbatch ubatch,
                                                   FusionArchCparams cparams, const FusionDenseArchOptions& opt)
    : FusionArchGraphContext(model, ubatch, cparams) {
    const auto& hp = model.hparams();
    const int64_t n_embd_head = hp.n_embd_head_v();
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();

    ARCH_REQUIRE(n_embd_head == static_cast<int64_t>(hp.n_embd_head_k()), "dense backbone graph: head k/v mismatch");
    if (hp.rope_enabled) {
        ARCH_REQUIRE(n_embd_head == static_cast<int64_t>(hp.n_rot()), "dense backbone graph: head/rot mismatch");
    }

    const float kq_scale = (opt.use_hp_attn_scale && hp.f_attention_scale != 0.0f)
                               ? hp.f_attention_scale
                               : 1.0f / std::sqrt(static_cast<float>(n_embd_head));

    FusionTensor inpL = build_inp_embd(model.tok_embd());
    if (hp.f_embedding_scale != 0.0f) {
        inpL = scale(inpL, hp.f_embedding_scale);
    }
    FusionTensor inp_pos = hp.rope_enabled ? build_inp_pos() : FusionTensor::absent();
    FusionTensor inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        t_layer_inp.at(static_cast<size_t>(il)) = inpL;
        FusionTensor inpSA = inpL;
        const auto& layer = model.layer(il);
        const int64_t n_head_kv = hp.n_head_kv(static_cast<uint32_t>(il));

        FusionTensor cur = inpL;
        if (opt.pre_attn_norm) {
            cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);
        }
        const FusionTensor attn_normed = cur;

        {
            FusionTensor q;
            FusionTensor k;
            FusionTensor v;
            if (opt.qk_norm == FusionDenseArchOptions::QkNorm::kFullBeforeReshape) {
                build_qkv_full_norm(*this, layer, cur, hp, n_head, n_head_kv, FusionNormType::kRms, il, q, k, v);
            } else {
                auto qkv = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);
                q = qkv.q;
                k = qkv.k;
                v = qkv.v;
                if (opt.qk_norm == FusionDenseArchOptions::QkNorm::kPerHeadBeforeRope) {
                    q = build_norm(q, layer.t("attn_q_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                    cb(q, "Qcur_normed", il);
                    k = build_norm(k, layer.t("attn_k_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                    cb(k, "Kcur_normed", il);
                }
            }

            const bool rope_layer = hp.rope_enabled &&
                                    !(opt.no_rope_layer_step != 0 &&
                                      (il + 1) % static_cast<int>(opt.no_rope_layer_step) == 0);
            if (rope_layer) {
                q = build_rope(q, inp_pos, il);
                k = build_rope(k, inp_pos, il);
            }
            cb(q, "Qcur", il);
            cb(k, "Kcur", il);
            cb(v, "Vcur", il);

            cur = build_attn(layer.t("wo"), layer.t("wo_b"), q, k, v, kq_scale, il, true);
            cb(cur, "attn_out", il);
        }
        if (il == n_layer - 1 && inp_out_ids.present) {
            cur = get_rows(cur, inp_out_ids);
            inpSA = get_rows(inpSA, inp_out_ids);
        }
        const FusionTensor attn_out = cur;
        if (opt.post_attn_norm) {
            cur = build_norm(cur, layer.t("attn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_post_norm", il);
        }
        if (hp.f_residual_scale != 0.0f) {
            cur = scale(cur, hp.f_residual_scale);
        }
        // Parallel-FFN archs have no ffn_inp residual add (see final add below).
        FusionTensor ffn_inp = opt.parallel_ffn ? inpSA : add(cur, inpSA);
        if (!opt.parallel_ffn) {
            cb(ffn_inp, "ffn_inp", il);
        }

        FusionTensor ffn_cur = opt.parallel_ffn ? attn_normed : ffn_inp;
        if (opt.pre_ffn_norm && !opt.parallel_ffn) {
            ffn_cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(ffn_cur, "ffn_norm", il);
        }

        if (layer.has("ffn_gate_inp")) {
            FusionTensor moe_out = build_moe_ffn(ffn_cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                  layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                                  layer.t("ffn_exp_probs_b"), hp.n_expert, hp.n_expert_used,
                                                  opt.moe_act, opt.moe_norm_w, hp.expert_weights_scale,
                                                  opt.gating, il);
            cb(moe_out, "ffn_moe_out", il);
            if (opt.shared_expert == FusionDenseArchOptions::SharedExpert::kPlain && layer.has("ffn_gate_shexp")) {
                FusionTensor shexp = build_ffn(ffn_cur, layer.t("ffn_up_shexp"), FusionTensor::absent(),
                                                layer.t("ffn_gate_shexp"), FusionTensor::absent(),
                                                layer.t("ffn_down_shexp"), FusionTensor::absent(),
                                                opt.ffn_act, il);
                cb(shexp, "ffn_shexp", il);
                moe_out = add(moe_out, shexp);
                cb(moe_out, "ffn_out", il);
            } else if (opt.shared_expert == FusionDenseArchOptions::SharedExpert::kSigmoidGate) {
                FusionTensor gate_inp = build_lora_mm(layer.t("ffn_gate_inp_shexp"), ffn_cur);
                cb(gate_inp, "ffn_shexp_gate_inp", il);
                FusionTensor gate = div(silu(gate_inp), gate_inp);
                cb(gate, "ffn_shexp_gate", il);
                FusionTensor shexp = build_ffn(ffn_cur, layer.t("ffn_up_shexp"), FusionTensor::absent(),
                                                layer.t("ffn_gate_shexp"), FusionTensor::absent(),
                                                layer.t("ffn_down_shexp"), FusionTensor::absent(),
                                                opt.ffn_act, il);
                cb(shexp, "ffn_shexp", il);
                moe_out = add(moe_out, mul(shexp, gate));
                cb(moe_out, "ffn_out", il);
            }
            cur = moe_out;
        } else if (opt.seq_ffn) {
            cur = build_ffn(ffn_cur, layer.t("ffn_up"), layer.t("ffn_up_b"), FusionTensor::absent(),
                            FusionTensor::absent(), layer.t("ffn_down"), layer.t("ffn_down_b"), opt.ffn_act, il);
            cb(cur, "ffn_out", il);
        } else {
            cur = build_ffn(ffn_cur, layer.t("ffn_up"), layer.t("ffn_up_b"), layer.t("ffn_gate"),
                            layer.t("ffn_gate_b"), layer.t("ffn_down"), layer.t("ffn_down_b"), opt.ffn_act, il);
            cb(cur, "ffn_out", il);
        }

        if (opt.post_ffn_norm) {
            cur = build_norm(cur, layer.t("ffn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, -1);
            cb(cur, "ffn_post_norm", -1);
        }
        if (hp.f_residual_scale != 0.0f) {
            cur = scale(cur, hp.f_residual_scale);
        }
        cur = opt.parallel_ffn ? add(add(cur, attn_out), inpSA) : add(cur, ffn_inp);
        cb(cur, "ffn_out", il);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);
        inpL = cur;
    }

    FusionTensor cur = build_norm(inpL, model.output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
    cb(cur, "result_norm", -1);
    t_embd = cur;

    cur = build_lora_mm(model.output(), cur);
    if (hp.f_logit_scale != 0.0f) {
        cur = scale(cur, 1.0f / hp.f_logit_scale);
    }
    cb(cur, "result_output", -1);
    t_logits = cur;
}

} // namespace quant

#undef ARCH_REQUIRE
