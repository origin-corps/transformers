// dense_backbone.cpp - shared dense/MoE decoder backbone (W3 base).
//
// Change notice: new Fusion graph-builder base for the W3 arch cluster
// (pinned upstream pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed:
// Fusion naming; the graph records FusionArchGraphContext IR with
// throwing checks; per-arch variation enters through
// FusionDenseArchOptions plus hyperparameter fields (scales, rope
// enable) that the arch loaders fill from file metadata. C++20.
//
// W4 extension: the options gained a norm kind + optional norm biases,
// an optional second attention norm, a selectable parallel-FFN input,
// an optional pre-attention Q scale, an embedding-output norm and an
// output bias. Every new option defaults to the W3 behaviour, so the
// W3 cluster graphs are unchanged; the sequential-GELU layer-norm
// cluster (and its gated sibling) opts in per arch.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

#define ARCH_REQUIRE(cond, msg) \
    do { \
        if (!(cond)) throw std::runtime_error(msg); \
    } while (0)

namespace quant {

FusionGatingFunc fusion_gating_from_wire(uint32_t wire_code) {
    switch (wire_code) {
        case 0: return FusionGatingFunc::kNone;
        case 1: return FusionGatingFunc::kSoftmax;
        case 2: return FusionGatingFunc::kSigmoid;
        case 3: return FusionGatingFunc::kSoftmaxWeight;
        case 4: return FusionGatingFunc::kSqrtSoftplus;
        default:
            throw std::runtime_error("dense backbone: unsupported expert gating code " +
                                     std::to_string(wire_code));
    }
}

namespace {

void build_qkv_full_norm(FusionDenseBackboneGraph& self, const FusionArchLayer& layer, FusionTensor x,
                         const FusionArchHyperparams& hp, int64_t n_head, int64_t n_head_kv,
                         FusionNormType qk_type, int il, FusionTensor& out_q, FusionTensor& out_k,
                         FusionTensor& out_v, bool only_if_present = false) {
    const int64_t n_tokens_v = x.ne_dim(1);
    const int64_t head_k = hp.n_embd_head_k();

    if (layer.has("wqkv")) {
        // Fused QKV path: norm the full-width Q/K slices before the head
        // reshape, matching the separate path below.
        FusionTensor qkv = self.mul_mat(layer.t("wqkv"), x);
        const FusionTensor qkv_b = layer.t("wqkv_b");
        if (qkv_b.present) {
            qkv = self.add(qkv, qkv_b);
        }
        const int64_t n_q = head_k * n_head;
        const int64_t n_k = head_k * n_head_kv;
        const int64_t row_bytes = qkv.row_size();
        FusionTensor q = self.view_2d(qkv, n_q, n_tokens_v, qkv.nb_dim(1), 0);
        if (!only_if_present || layer.has("attn_q_norm")) {
            q = self.build_norm(q, layer.t("attn_q_norm"), layer.t("attn_q_norm_b"), qk_type, il);
            self.cb(q, "Qcur_normed", il);
        }
        out_q = self.reshape_3d(q, head_k, n_head, n_tokens_v);
        FusionTensor k = self.view_2d(qkv, n_k, n_tokens_v, qkv.nb_dim(1), arch_row_size(qkv.type, n_q));
        if (!only_if_present || layer.has("attn_k_norm")) {
            k = self.build_norm(k, layer.t("attn_k_norm"), layer.t("attn_k_norm_b"), qk_type, il);
            self.cb(k, "Kcur_normed", il);
        }
        out_k = self.reshape_3d(k, head_k, n_head_kv, n_tokens_v);
        (void) row_bytes;
        out_v = self.view_3d(qkv, hp.n_embd_head_v(), n_head_kv, n_tokens_v, row_bytes, qkv.nb_dim(1),
                             arch_row_size(qkv.type, n_q + n_k));
        return;
    }

    FusionTensor q = self.mul_mat(layer.t("wq"), x);
    if (layer.t("wq_b").present) {
        q = self.add(q, layer.t("wq_b"));
    }
    if (!only_if_present || layer.has("attn_q_norm")) {
        q = self.build_norm(q, layer.t("attn_q_norm"), layer.t("attn_q_norm_b"), qk_type, il);
        self.cb(q, "Qcur_normed", il);
    }
    out_q = self.reshape_3d(q, head_k, n_head, n_tokens_v);

    FusionTensor k = self.mul_mat(layer.t("wk"), x);
    if (layer.t("wk_b").present) {
        k = self.add(k, layer.t("wk_b"));
    }
    if (!only_if_present || layer.has("attn_k_norm")) {
        k = self.build_norm(k, layer.t("attn_k_norm"), layer.t("attn_k_norm_b"), qk_type, il);
        self.cb(k, "Kcur_normed", il);
    }
    out_k = self.reshape_3d(k, head_k, n_head_kv, n_tokens_v);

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
        // Partial RoPE (rot < head) is recorded faithfully: the rope node
        // carries n_rot and the executor rotates only that prefix.
        ARCH_REQUIRE(hp.n_rot() > 0 && static_cast<int64_t>(hp.n_rot()) <= n_embd_head,
                     "dense backbone graph: rot dim exceeds head dim");
    }

    // Norm bias tensor for a role, or absent when this arch's norms carry
    // no bias. Single-sourced so norm_type/norm_bias cannot drift per site.
    auto norm_bias_of = [&opt](const FusionArchLayer& layer, const char* role) {
        return opt.norm_bias ? layer.t(role) : FusionTensor::absent();
    };

    const float kq_scale = opt.scale_q_before_attn
                               ? 1.0f
                               : ((opt.use_hp_attn_scale && hp.f_attention_scale != 0.0f)
                                      ? hp.f_attention_scale
                                      : 1.0f / std::sqrt(static_cast<float>(n_embd_head)));

    FusionTensor inpL = build_inp_embd(model.tok_embd());
    if (opt.tok_embd_norm) {
        inpL = build_norm(inpL, model.tok_embd_norm(),
                          opt.norm_bias ? model.tok_embd_norm_b() : FusionTensor::absent(), opt.norm_type, 0);
        cb(inpL, "inp_norm", 0);
    }
    if (hp.f_embedding_scale != 0.0f) {
        inpL = scale(inpL, hp.f_embedding_scale);
    }
    FusionTensor inp_pos = (hp.rope_enabled || opt.learned_pos_embd) ? build_inp_pos() : FusionTensor::absent();
    if (opt.learned_pos_embd && model.pos_embd().present) {
        FusionTensor pos = get_rows(model.pos_embd(), inp_pos);
        cb(pos, "pos_embd", -1);
        inpL = add(inpL, pos);
        cb(inpL, "inpL", -1);
    }
    FusionTensor inp_out_ids = build_inp_out_ids();
    // Embedding skip stream (normed embedding output) for embd_skip_scale.
    const FusionTensor embd_skip_stream = inpL;

    for (int il = 0; il < n_layer; ++il) {
        t_layer_inp.at(static_cast<size_t>(il)) = inpL;
        FusionTensor inpSA = inpL;
        FusionTensor inp_skip = embd_skip_stream;
        const auto& layer = model.layer(il);
        const int64_t n_head_kv = hp.n_head_kv(static_cast<uint32_t>(il));

        // Router scores on the raw layer input (before any norm/attention),
        // carried to the MoE branch far below instead of recomputed there.
        FusionTensor router_probs = FusionTensor::absent();
        if (opt.router_probs_on_input) {
            router_probs = build_lora_mm(layer.t("ffn_gate_inp"), inpL);
            cb(router_probs, "ffn_moe_logits", il);
        }

        // First attention norm (also the parallel-FFN source for archs
        // whose FFN reads it while attention reads a second norm).
        FusionTensor attn_norm_first = inpL;
        FusionTensor cur = inpL;
        if (opt.pre_attn_norm) {
            attn_norm_first = build_norm(inpL, layer.t("attn_norm"), norm_bias_of(layer, "attn_norm_b"),
                                         opt.norm_type, il);
            cb(attn_norm_first, "attn_norm", il);
            cur = attn_norm_first;
            if (opt.second_attn_norm && layer.has("attn_norm_2")) {
                cur = build_norm(inpL, layer.t("attn_norm_2"), norm_bias_of(layer, "attn_norm_2_b"),
                                 opt.norm_type, il);
                cb(cur, "attn_norm_2", il);
            }
        }
        FusionTensor attn_normed = cur;

        {
            FusionTensor q;
            FusionTensor k;
            FusionTensor v;
            if (opt.qk_norm == FusionDenseArchOptions::QkNorm::kFullBeforeReshape) {
                build_qkv_full_norm(*this, layer, cur, hp, n_head, n_head_kv, opt.norm_type, il, q, k, v,
                                    opt.qk_norm_only_if_present);
            } else {
                auto qkv = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);
                q = qkv.q;
                k = qkv.k;
                v = qkv.v;
                if (opt.qk_norm == FusionDenseArchOptions::QkNorm::kPerHeadBeforeRope) {
                    if (!opt.qk_norm_optional || layer.has("attn_q_norm")) {
                        q = build_norm(q, layer.t("attn_q_norm"), layer.t("attn_q_norm_b"), opt.norm_type, il);
                        cb(q, "Qcur_normed", il);
                    }
                    if (!opt.qk_norm_optional || layer.has("attn_k_norm")) {
                        k = build_norm(k, layer.t("attn_k_norm"), layer.t("attn_k_norm_b"), opt.norm_type, il);
                        cb(k, "Kcur_normed", il);
                    }
                }
            }

            if (hp.f_clamp_kqv > 0.0f) {
                const float c = hp.f_clamp_kqv;
                q = clamp(q, -c, c);
                k = clamp(k, -c, c);
                v = clamp(v, -c, c);
            }

            const bool rope_layer = hp.rope_enabled && hp.has_rope(static_cast<uint32_t>(il)) &&
                                    !(opt.no_rope_layer_step != 0 &&
                                      (il + 1) % static_cast<int>(opt.no_rope_layer_step) == 0);
            if (rope_layer) {
                float rope_base = hp.rope_freq_base_train;
                if (opt.rope_swa_base_from_hp && hp.is_swa(static_cast<uint32_t>(il))) {
                    rope_base = hp.rope_freq_base_train_swa;
                }
                q = build_rope(q, inp_pos, il, rope_base);
                k = build_rope(k, inp_pos, il, rope_base);
            }
            if (opt.qk_norm == FusionDenseArchOptions::QkNorm::kPerHeadAfterRope &&
                (!opt.qk_norm_rope_layers_only || rope_layer)) {
                q = build_norm(q, layer.t("attn_q_norm"), layer.t("attn_q_norm_b"), opt.norm_type, il);
                cb(q, "Qcur_normed", il);
                k = build_norm(k, layer.t("attn_k_norm"), layer.t("attn_k_norm_b"), opt.norm_type, il);
                cb(k, "Kcur_normed", il);
            }
            cb(q, "Qcur", il);
            cb(k, "Kcur", il);
            cb(v, "Vcur", il);
            if (opt.scale_q_before_attn) {
                q = scale(q, 1.0f / std::sqrt(static_cast<float>(n_embd_head)));
            }

            if (opt.attn_gate) {
                // Per-head sigmoid gate on the attention core before wo.
                FusionTensor core = build_attn(FusionTensor::absent(), FusionTensor::absent(), q, k, v,
                                               kq_scale, il, opt.attn_use_cache,
                                               opt.attn_sinks ? layer.t("attn_sinks") : FusionTensor::absent(),
                                               hp.swa_window(static_cast<uint32_t>(il)),
                                               hp.f_attn_logit_softcapping,
                                               opt.attn_alibi ? hp.f_max_alibi_bias : 0.0f,
                                               FusionTensor::absent(),
                                               hp.swa_chunked(static_cast<uint32_t>(il)),
                                               !opt.attn_temp_no_rope_layers_only || !rope_layer);
                const int64_t n_tok_core = core.ne_dim(1);
                FusionTensor gate = sigmoid(build_lora_mm(layer.t("wqkv_gate"), attn_normed));
                cb(gate, "attn_gate", il);
                FusionTensor core3 = reshape_3d(core, n_embd_head, n_head, n_tok_core);
                FusionTensor gate3 = reshape_3d(gate, 1, n_head, n_tok_core);
                FusionTensor gated = reshape_2d(mul(core3, gate3), n_embd_head * n_head, n_tok_core);
                cb(gated, "attn_gated", il);
                cur = mul_mat(layer.t("wo"), gated);
                if (layer.t("wo_b").present) {
                    cur = add(cur, layer.t("wo_b"));
                }
            } else {
                cur = build_attn(layer.t("wo"), layer.t("wo_b"), q, k, v, kq_scale, il, opt.attn_use_cache,
                                 opt.attn_sinks ? layer.t("attn_sinks") : FusionTensor::absent(),
                                 hp.swa_window(static_cast<uint32_t>(il)),
                                 hp.f_attn_logit_softcapping,
                                 opt.attn_alibi ? hp.f_max_alibi_bias : 0.0f,
                                 FusionTensor::absent(),
                                 hp.swa_chunked(static_cast<uint32_t>(il)),
                                 !opt.attn_temp_no_rope_layers_only || !rope_layer);
            }
            cb(cur, "attn_out", il);
        }
        if (il == n_layer - 1 && inp_out_ids.present) {
            cur = get_rows(cur, inp_out_ids);
            // Parallel-FFN archs read an attn-norm output in the FFN, so
            // that specific tensor must be row-selected too (the W3 code
            // missed this for the parallel cluster). Serial archs and the
            // ffn-norm-on-input parallel form consume no norm output here,
            // so they record no extra node.
            if (opt.parallel_ffn &&
                opt.parallel_ffn_input == FusionDenseArchOptions::ParallelFfnInput::kFirstAttnNorm) {
                attn_norm_first = get_rows(attn_norm_first, inp_out_ids);
            } else if (opt.parallel_ffn &&
                       opt.parallel_ffn_input == FusionDenseArchOptions::ParallelFfnInput::kAttnNormed) {
                attn_normed = get_rows(attn_normed, inp_out_ids);
            }
            if (router_probs.present) {
                router_probs = get_rows(router_probs, inp_out_ids);
            }
            if (opt.embd_skip_scale) {
                inp_skip = get_rows(inp_skip, inp_out_ids);
            }
            inpSA = get_rows(inpSA, inp_out_ids);
        }
        const FusionTensor attn_out = cur;
        if (opt.post_attn_norm) {
            cur = build_norm(cur, layer.t("attn_post_norm"), norm_bias_of(layer, "attn_post_norm_b"),
                             opt.norm_type, il);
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

        FusionTensor ffn_cur = ffn_inp;
        if (opt.parallel_ffn) {
            switch (opt.parallel_ffn_input) {
                case FusionDenseArchOptions::ParallelFfnInput::kFirstAttnNorm:
                    ffn_cur = attn_norm_first;
                    break;
                case FusionDenseArchOptions::ParallelFfnInput::kFfnNormOnInput:
                    ffn_cur = opt.pre_ffn_norm
                                  ? build_norm(inpSA, layer.t("ffn_norm"), norm_bias_of(layer, "ffn_norm_b"),
                                               opt.norm_type, il)
                                  : inpSA;
                    if (opt.pre_ffn_norm) {
                        cb(ffn_cur, "ffn_norm", il);
                    }
                    break;
                case FusionDenseArchOptions::ParallelFfnInput::kAttnNormed:
                default:
                    ffn_cur = attn_normed;
                    break;
            }
        } else if (opt.pre_ffn_norm) {
            ffn_cur = build_norm(ffn_inp, layer.t("ffn_norm"), norm_bias_of(layer, "ffn_norm_b"),
                                 opt.norm_type, il);
            cb(ffn_cur, "ffn_norm", il);
        }

        if (layer.has("ffn_gate_inp")) {
            FusionTensor moe_out = build_moe_ffn(ffn_cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                  layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                                  layer.t("ffn_exp_probs_b"), hp.n_expert, hp.n_expert_used,
                                                  opt.moe_act, opt.moe_norm_w, hp.expert_weights_scale,
                                                  opt.gating, il,
                                                  opt.expert_biases ? layer.t("ffn_gate_exps_b") : FusionTensor::absent(),
                                                  opt.expert_biases ? layer.t("ffn_up_exps_b") : FusionTensor::absent(),
                                                  opt.expert_biases ? layer.t("ffn_down_exps_b") : FusionTensor::absent(),
                                                  router_probs);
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
            if (opt.moe_shared_sum_scale != 1.0f && layer.has("ffn_gate_shexp")) {
                moe_out = scale(moe_out, opt.moe_shared_sum_scale);
                cb(moe_out, "ffn_moe_scaled", il);
            }
            cur = moe_out;
        } else if (opt.seq_ffn && opt.seq_swiglu_split) {
            // The up tensor packs gate rows first, then value rows; split
            // the projection into halves, gate with silu, then project down.
            FusionTensor fused = mul_mat(layer.t("ffn_up"), ffn_cur);
            const int64_t n_ff_half = layer.t("ffn_down").ne_dim(0);
            const int64_t n_tokens_f = fused.ne_dim(1);
            const int64_t row_bytes = fused.nb_dim(1);
            FusionTensor gate_half = view_2d(fused, n_ff_half, n_tokens_f, row_bytes, 0);
            FusionTensor value_half = view_2d(fused, n_ff_half, n_tokens_f, row_bytes,
                                              arch_row_size(fused.type, n_ff_half));
            cur = swiglu_split(gate_half, value_half);
            cb(cur, "ffn_swiglu", il);
            cur = mul_mat(layer.t("ffn_down"), cur);
            cb(cur, "ffn_out", il);
        } else if (opt.seq_ffn) {
            cur = build_ffn(ffn_cur, layer.t("ffn_up"), layer.t("ffn_up_b"), FusionTensor::absent(),
                            FusionTensor::absent(), layer.t("ffn_down"), layer.t("ffn_down_b"), opt.ffn_act, il,
                            opt.ffn_act_scales ? layer.t("ffn_act") : FusionTensor::absent());
            cb(cur, "ffn_out", il);
        } else {
            cur = build_ffn(ffn_cur, layer.t("ffn_up"), layer.t("ffn_up_b"), layer.t("ffn_gate"),
                            layer.t("ffn_gate_b"), layer.t("ffn_down"), layer.t("ffn_down_b"), opt.ffn_act, il);
            cb(cur, "ffn_out", il);
        }

        if (opt.post_ffn_norm) {
            cur = build_norm(cur, layer.t("ffn_post_norm"), norm_bias_of(layer, "ffn_post_norm_b"),
                             opt.norm_type, -1);
            cb(cur, "ffn_post_norm", -1);
        }
        if (hp.f_residual_scale != 0.0f) {
            cur = scale(cur, hp.f_residual_scale);
        }
        cur = opt.parallel_ffn ? add(add(cur, attn_out), inpSA) : add(cur, ffn_inp);
        cb(cur, "ffn_out", il);

        if (opt.embd_skip_scale) {
            FusionTensor skip = mul(inp_skip, layer.t("layer_output_scale"));
            cb(skip, "embd_skip", il);
            cur = add(cur, skip);
        }

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);
        inpL = cur;

        if (opt.loop_period > 0 && (il + 1) % static_cast<int>(opt.loop_period) == 0 &&
            il + 1 < n_layer && !hp.skip_loop_final_norm) {
            inpL = build_norm(inpL, model.output_norm(), FusionTensor::absent(), opt.norm_type, il);
            cb(inpL, "loop_norm", il);
        }
    }

    FusionTensor cur = build_norm(inpL, model.output_norm(),
                                  opt.norm_bias ? model.output_norm_b() : FusionTensor::absent(), opt.norm_type, -1);
    cb(cur, "result_norm", -1);
    t_embd = cur;

    cur = build_lora_mm(model.output(), cur);
    if (opt.output_bias && model.output_b().present) {
        cur = add(cur, model.output_b());
    }
    if (hp.f_logit_scale != 0.0f) {
        cur = scale(cur, opt.logit_scale_is_multiplier ? hp.f_logit_scale : 1.0f / hp.f_logit_scale);
    }
    if (hp.f_final_logit_softcapping != 0.0f) {
        // final logit soft-capping: tanh(x / cap) * cap
        cur = scale(cur, 1.0f / hp.f_final_logit_softcapping);
        cur = tanh(cur);
        cur = scale(cur, hp.f_final_logit_softcapping);
    }
    cb(cur, "result_output", -1);
    t_logits = cur;
}

} // namespace quant

#undef ARCH_REQUIRE
