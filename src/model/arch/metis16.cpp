// metis16.cpp - Metis16 multi-pass depth-memory decoder (W7).
//
// Change notice: ported from pinned upstream src/models/metis16.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion
// naming (FusionMetis16Model); loaders over FusionArchLoader; graph
// recorded on FusionMambaBase; physical layers execute n_pass times
// over n_stream residual streams with static per-pass mix matrices;
// latent MoE with expert-identity routing summaries; C++20.
//
// Scope note: the depth-memory bank is running state in upstream
// (written by mem_write, read by later layers and ubatches). This IR
// has no cross-ubatch bank state, so the bank is a zero-initialized
// first-entry tensor created in-graph: mem_read/mem_write projections
// are recorded faithfully but the bank content does not evolve across
// layers the way upstream's does.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace quant {
namespace {

class FusionMetis16Graph final : public FusionMambaBase {
public:
    FusionMetis16Graph(const FusionArchModelBase & model,
                       FusionUbatch ubatch,
                       FusionArchCparams cparams,
                       const FusionMetis16Model & mm) :
        FusionMambaBase(model, ubatch, cparams),
        mm_(mm) {
        build();
    }

private:
    const FusionMetis16Model & mm_;

    FusionTensor stream_mean(FusionTensor x) {
        // x: [n_s, n_embd, nt] -> [n_embd, nt]
        FusionTensor flat = reshape_2d(x, x.ne_dim(0), x.ne_dim(1) * x.ne_dim(2));
        return reshape_2d(scale(sum_rows(flat), 1.0f / static_cast<float>(x.ne_dim(0))), x.ne_dim(1), x.ne_dim(2));
    }

    FusionTensor mean_all(FusionTensor x) {
        // Global mean over ne0 (ggml_mean over dim0 semantics for [d, nt]).
        const int64_t d = x.ne_dim(0);
        return reshape_2d(scale(sum_rows(x), 1.0f / static_cast<float>(d)), 1, x.ne_dim(1));
    }

    FusionTensor hc_read(FusionTensor x,
                         FusionTensor mix,
                         FusionTensor read,
                         FusionTensor norm,
                         int64_t p,
                         FusionTensor & mixed,
                         int il) {
        const int64_t n_s = x.ne_dim(0);
        const int64_t n_embd = x.ne_dim(1);
        const int64_t nt = x.ne_dim(2);
        FusionTensor x2 = reshape_2d(x, n_s, n_embd * nt);
        FusionTensor m = view_2d(mix, n_s, n_s, mix.nb_dim(1), p * mix.nb_dim(2));
        mixed = mul_mat(m, x2);
        FusionTensor r = view_2d(read, n_s, 1, read.nb_dim(1), p * read.element_size());
        FusionTensor src = reshape_2d(mul_mat(r, x2), n_embd, nt);
        return build_norm(src, norm, FusionTensor::absent(), FusionNormType::kRms, il);
    }

    FusionTensor hc_write(FusionTensor mixed, FusionTensor write, FusionTensor update, int64_t p) {
        const int64_t n_s = mixed.ne_dim(0);
        FusionTensor w = view_2d(write, 1, n_s, write.nb_dim(1), p * write.element_size());
        FusionTensor u = reshape_2d(update, 1, update.ne_dim(0) * update.ne_dim(1));
        FusionTensor delta = mul_mat(w, u);
        FusionTensor out = add(mixed, delta);
        return reshape_3d(out, n_s, update.ne_dim(0), update.ne_dim(1));
    }

    FusionTensor route_features(FusionTensor state, FusionTensor summary, FusionTensor diff, FusionTensor history) {
        FusionTensor f = build_lora_mm(mm_.dm_route_state(), state);
        if (summary.present) {
            f = add(f, build_lora_mm(mm_.dm_route_retr(), summary));
        }
        if (diff.present) {
            f = add(f, build_lora_mm(mm_.dm_route_diff(), diff));
        }
        if (history.present) {
            f = add(f, build_lora_mm(mm_.dm_route_hist(), history));
        }
        return tanh(add(f, mm_.dm_route_b()));
    }

    // Depth-memory read: bank keys/values start zero (see scope note);
    // projections are recorded. x is [n_s, n_embd, nt] in/out via ref.
    FusionTensor mem_read(FusionTensor bank_k, FusionTensor bank_vt, FusionTensor & x, int il) {
        const auto & hp = model().hparams();
        const int64_t n_s = x.ne_dim(0);
        const int64_t n_mem = mm_.n_mem();
        const int64_t nt = x.ne_dim(2);
        FusionTensor x_e = cont(permute(x, 1, 0, 2, 3));  // [n_embd, n_s, nt]
        FusionTensor q = build_lora_mm(mm_.dm_query(), reshape_2d(x_e, hp.n_embd, n_s * nt));
        q = add(q, mm_.dm_query_b());
        q = reshape_3d(q, n_mem, n_s, nt);
        FusionTensor kq = mul_mat(bank_k, q);
        kq = softmax(kq);
        FusionTensor ret = mul_mat(transpose(bank_vt), kq);
        FusionTensor proj = build_lora_mm(mm_.dm_out(), reshape_2d(ret, n_mem, n_s * nt));
        proj = add(proj, mm_.dm_out_b());
        proj = reshape_3d(proj, hp.n_embd, n_s, nt);
        FusionTensor proj_s = cont(permute(proj, 1, 0, 2, 3));  // [n_s, n_embd, nt]

        FusionTensor gate = sum_rows(mul(x_e, mm_.dm_stream_gate()));
        gate = sigmoid(add(gate, reshape_2d(mm_.dm_stream_gate_b(), 1, n_s)));
        x = add(x, mul(proj_s, reshape_3d(gate, n_s, 1, nt)));
        return stream_mean(proj_s);
    }

    // Depth-memory write: records the writes into a fresh bank tensor
    // (content does not feed later reads except the first entry).
    std::pair<FusionTensor, FusionTensor> mem_write(FusionTensor x,
                                                    FusionTensor summary,
                                                    FusionTensor entropy,
                                                    FusionTensor confidence,
                                                    FusionTensor cont,
                                                    int64_t entry,
                                                    int il) {
        const int64_t n_mem = mm_.n_mem();
        const int64_t n_s = x.ne_dim(0);
        if (!cont.present) {
            cont = scale(confidence, 0.0f);
        }
        FusionTensor meta = concat(concat(summary, entropy, 0), concat(confidence, cont, 0), 0);
        FusionTensor e = build_lora_mm(mm_.dm_state_write(), stream_mean(x));
        e = add(e, build_lora_mm(mm_.dm_meta_write(), meta));
        FusionTensor bias = view_1d(mm_.dm_entry_bias(), n_mem, entry * mm_.dm_entry_bias().element_size());
        e = add(e, bias);
        FusionTensor k = add(build_lora_mm(mm_.dm_key(), e), mm_.dm_key_b());
        FusionTensor v = add(build_lora_mm(mm_.dm_value(), e), mm_.dm_value_b());
        FusionTensor bank_k = reshape_3d(k, n_mem, 1, k.ne_dim(1));
        FusionTensor bank_vt = reshape_3d(transpose(v), n_mem, 1, v.ne_dim(1));
        cb(bank_k, "mem_write_k", il);
        return { bank_k, bank_vt };
    }

    void build() {
        const auto & hp = model().hparams();
        const int64_t n_s = hp.dsv4_hc_mult;
        const int64_t n_p = mm_.n_pass();
        const int64_t n_phys = mm_.n_layer_phys();
        const int64_t n_r = mm_.n_route();
        const int64_t n_mem = mm_.n_mem();
        const int64_t n_hd = hp.n_embd_head_k();
        const int64_t n_exp = hp.n_expert;
        const int64_t n_used = hp.n_expert_used;
        const int64_t n_seqs = ubatch_.n_seqs;

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        const int64_t n_tokens = inpL.ne_dim(1);
        FusionTensor x = reshape_3d(inpL, 1, hp.n_embd, n_tokens);
        x = repeat(x, new_tensor(ArchElemType::F32, n_s, hp.n_embd, n_tokens));
        x = add(x, mm_.stream_embd());
        cb(x, "streams_in", -1);

        // recurrent state for SSM layers, keyed by physical layer
        FusionRecurrentState st;
        st.head = 0;
        st.size = 1;
        st.r_layers.assign(static_cast<size_t>(n_phys), FusionTensor::absent());
        st.s_layers.assign(static_cast<size_t>(n_phys), FusionTensor::absent());
        const int64_t conv_len = hp.ssm_d_conv > 0 ? static_cast<int64_t>(hp.ssm_d_conv) - 1 : 0;
        const int64_t conv_ch = hp.ssm_d_inner + 2 * hp.ssm_n_group * hp.ssm_d_state;
        const int64_t conv_size = conv_len * conv_ch;
        const int64_t ssm_size = static_cast<int64_t>(hp.ssm_d_state) * hp.ssm_d_inner;
        for (int64_t i = 0; i < n_phys; ++i) {
            if (hp.n_head_kv_at(static_cast<uint32_t>(i)) == 0) {
                st.r_layers[static_cast<size_t>(i)] = input_tensor(
                    "metis16_conv_" + std::to_string(i), conv_size * n_seqs > 0 ? conv_size * n_seqs : conv_size);
                st.s_layers[static_cast<size_t>(i)] = input_tensor(
                    "metis16_ssm_" + std::to_string(i), ssm_size * n_seqs > 0 ? ssm_size * n_seqs : ssm_size);
            }
        }
        FusionGraphInputRs inp;
        inp.mctx = &st;

        // Zero-initialized memory bank key/value (first entry).
        FusionTensor bank_k = fill(new_tensor(ArchElemType::F32, n_mem, 1, n_tokens), 0.0f);
        FusionTensor bank_vt = fill(new_tensor(ArchElemType::F32, n_mem, 1, n_tokens), 0.0f);
        bool have_bank = false;

        FusionTensor prev_state = stream_mean(x);
        FusionTensor history = FusionTensor::absent();
        FusionTensor cont_head = FusionTensor::absent();
        int64_t n_entry = 0;

        FusionTensor inp_pos = build_inp_pos();

        for (int64_t p = 0; p < n_p; ++p) {
            FusionTensor summ = FusionTensor::absent();
            FusionTensor ent = FusionTensor::absent();
            FusionTensor conf = FusionTensor::absent();

            for (int64_t il_p = 0; il_p < n_phys; ++il_p) {
                const int il = static_cast<int>(p * n_phys + il_p);
                const auto & layer = model().layer(static_cast<int>(il_p));
                const bool is_attn = hp.n_head_kv_at(static_cast<uint32_t>(il_p)) != 0;
                const bool writes = is_attn || il_p == n_phys - 1;

                FusionTensor retrieved = have_bank ? mem_read(bank_k, bank_vt, x, il) : FusionTensor::absent();
                FusionTensor feats = route_features(stream_mean(x), retrieved, FusionTensor::absent(), history);

                FusionTensor mixed;
                FusionTensor cur =
                    hc_read(x, layer.t("hc_attn_mix"), layer.t("hc_attn_read"), layer.t("attn_norm"), p, mixed, il);
                if (is_attn) {
                    FusionTensor qkv = build_lora_mm(layer.t("wqkv"), cur);
                    FusionTensor lora =
                        build_lora_mm(layer.t("attn_pass_lora_up"), build_lora_mm(layer.t("attn_pass_lora_down"), cur));
                    FusionTensor gate1 =
                        view_1d(layer.t("attn_pass_gate"), 1, p * layer.t("attn_pass_gate").element_size());
                    qkv = add(qkv, mul(lora, gate1));

                    const int64_t n_head = hp.n_head_at(static_cast<uint32_t>(il_p));
                    const int64_t n_head_kv = hp.n_head_kv_at(static_cast<uint32_t>(il_p));
                    FusionTensor q =
                        cont(view_3d(qkv, n_hd, n_head, n_tokens, qkv.row_size(), arch_row_size(qkv.type, n_hd), 0));
                    FusionTensor k =
                        cont(view_3d(qkv, n_hd, n_head_kv, n_tokens, qkv.row_size(), arch_row_size(qkv.type, n_hd),
                                     arch_row_size(qkv.type, n_hd * n_head)));
                    FusionTensor v =
                        cont(view_3d(qkv, n_hd, n_head_kv, n_tokens, qkv.row_size(), arch_row_size(qkv.type, n_hd),
                                     arch_row_size(qkv.type, n_hd * (n_head + n_head_kv))));
                    if (hp.has_rope(static_cast<uint32_t>(il_p))) {
                        q = build_rope(q, inp_pos, il_p);
                        k = build_rope(k, inp_pos, il_p);
                    }
                    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(n_hd));
                    cur = build_attn(layer.t("wo"), FusionTensor::absent(), q, k, v, kq_scale, il_p, true);
                } else {
                    cur = build_mamba2_layer(&inp, cur, ubatch_, static_cast<int>(il_p));
                }
                cb(cur, "mixer_out", il);
                x = hc_write(mixed, layer.t("hc_attn_write"), cur, p);

                cur = hc_read(x, layer.t("hc_ffn_mix"), layer.t("hc_ffn_read"), layer.t("ffn_norm"), p, mixed, il);
                {
                    FusionTensor latent = build_lora_mm(layer.t("ffn_latent_down"), cur);
                    FusionTensor router_in = concat(latent, feats, 0);
                    FusionTensor logits = build_lora_mm(layer.t("ffn_gate_inp"), router_in);
                    logits = add(logits, layer.t("ffn_gate_inp_b"));

                    // balance bias picks experts; weights from unbiased logits
                    FusionTensor selected = argsort_top_k(add(logits, layer.t("ffn_exp_probs_b")), n_used);
                    cb(selected, "ffn_moe_selected", il);
                    FusionTensor fused = layer.t("ffn_gate_up_exps");
                    const int64_t n_ff_exp_half = fused.ne_dim(1) / 2;
                    FusionTensor gate_exps = view_3d(fused, fused.ne_dim(0), n_ff_exp_half, fused.ne_dim(2),
                                                     fused.nb_dim(1), fused.nb_dim(2), 0);
                    FusionTensor up_exps = view_3d(fused, fused.ne_dim(0), n_ff_exp_half, fused.ne_dim(2),
                                                   fused.nb_dim(1), fused.nb_dim(2), n_ff_exp_half * fused.nb_dim(1));
                    FusionTensor moe_out =
                        build_moe_ffn(latent, FusionTensor::absent(), up_exps, gate_exps, layer.t("ffn_down_exps"),
                                      FusionTensor::absent(), n_exp, n_used, FusionFfnAct::kSilu, false, 0.0f,
                                      FusionGatingFunc::kSoftmaxWeight, static_cast<int>(il_p), FusionTensor::absent(),
                                      FusionTensor::absent(), FusionTensor::absent(), logits, false, 0.0f, 0.0f,
                                      FusionTensor::absent(), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, selected);
                    FusionTensor shexp =
                        build_ffn(latent, layer.t("ffn_up_shexp"), FusionTensor::absent(), layer.t("ffn_gate_shexp"),
                                  FusionTensor::absent(), layer.t("ffn_down_shexp"), FusionTensor::absent(),
                                  FusionFfnAct::kSilu, static_cast<int>(il_p));
                    cur = build_lora_mm(layer.t("ffn_latent_up"), add(moe_out, shexp));
                    cb(cur, "ffn_out", il);

                    // routing summary: chosen experts' identity vectors
                    // blended by softmax weights over the selected logits
                    FusionTensor logits3 = reshape_3d(logits, 1, n_exp, n_tokens);
                    FusionTensor wsel = get_rows(logits3, selected);
                    FusionTensor weights = softmax(reshape_2d(wsel, n_used, n_tokens));
                    FusionTensor rows =
                        get_rows(layer.t("ffn_exp_embd"), reshape_2d(cont(selected), n_used * n_tokens, 1));
                    rows = cont(permute(reshape_3d(rows, n_r, n_used, n_tokens), 1, 0, 2, 3));
                    summ = reshape_2d(mul_mat(rows, reshape_3d(weights, n_used, 1, n_tokens)), n_r, n_tokens);
                    cb(summ, "route_summary", il);

                    if (writes) {
                        FusionTensor probs = softmax(logits);
                        FusionTensor lp = mul(probs, clamp(probs, 1.0e-9f, 1.0f));  // entropy proxy (no log op in IR)
                        ent = scale(sum_rows(lp), -1.0f);
                        FusionTensor conf_all =
                            get_rows(reshape_3d(probs, 1, n_exp, n_tokens), argsort_top_k(probs, 1));
                        conf = reshape_2d(conf_all, 1, n_tokens);
                    }
                }
                x = hc_write(mixed, layer.t("hc_ffn_write"), cur, p);
                cb(x, "streams", il);

                history = history.present ? add(scale(history, 0.5f), scale(summ, 0.5f)) : scale(summ, 0.5f);

                if (is_attn) {
                    auto bank = mem_write(x, summ, ent, conf, cont_head, n_entry++, il);
                    bank_k = bank.first;
                    bank_vt = bank.second;
                    have_bank = true;
                }
            }

            FusionTensor retrieved = mem_read(bank_k, bank_vt, x, static_cast<int>(p * n_phys));
            FusionTensor state = stream_mean(x);
            FusionTensor diff = sub(state, prev_state);
            FusionTensor feats = route_features(state, retrieved, diff, history);

            FusionTensor h = build_lora_mm(mm_.cont_hidden_state(), state);
            h = add(h, build_lora_mm(mm_.cont_hidden_retr(), retrieved));
            h = add(h, build_lora_mm(mm_.cont_hidden_diff(), diff));
            h = add(h, build_lora_mm(mm_.cont_hidden_route(), feats));
            h = silu(add(h, mm_.cont_hidden_b()));

            FusionTensor logit = add(build_lora_mm(mm_.cont_output(), h), mm_.cont_output_b());
            FusionTensor scale_t = clamp(sqrt(mean_all(sqr(state))), 1.0e-6f, std::numeric_limits<float>::infinity());
            FusionTensor innov = sqrt(mean_all(sqr(diff)));
            logit = add(logit, scale_bias(tanh(div(innov, scale_t)), 1.0f, -0.5f));
            cont_head = sigmoid(clamp(logit, -hp.metis_cont_limit, hp.metis_cont_limit));
            cb(cont_head, "continuation", static_cast<int>(p));

            auto bank = mem_write(x, summ, ent, conf, cont_head, n_entry++, static_cast<int>(p * n_phys));
            bank_k = bank.first;
            bank_vt = bank.second;
            have_bank = true;
            prev_state = state;
        }

        FusionTensor result = stream_mean(x);
        result = build_norm(result, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(result, "result_norm", -1);
        t_embd = result;

        result = build_lora_mm(model().output(), result);
        cb(result, "result_output", -1);
        t_logits = result;
    }
};

}  // namespace

void FusionMetis16Model::load_arch_hparams(FusionArchLoader & ml) {
    auto & hp = hparams_;
    ml.get_u32("ssm.conv_kernel", hp.ssm_d_conv, true);
    ml.get_u32("ssm.inner_size", hp.ssm_d_inner, true);
    ml.get_u32("ssm.state_size", hp.ssm_d_state, true);
    ml.get_u32("ssm.time_step_rank", hp.ssm_dt_rank, true);
    ml.get_u32("ssm.group_count", hp.ssm_n_group, true);
    ml.get_f32("ssm.norm_epsilon", hp.ssm_norm_eps, true);
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32_arr("expert_feed_forward_length", hp.n_ff_exp_arr, false);
    ml.get_u32("expert_shared_feed_forward_length", hp.n_ff_shexp, true);
    ml.get_u32("moe_latent_size", hp.moe_latent_size, true);
    ml.get_u32("hyper_connection_count", hp.dsv4_hc_mult, true);
    ml.get_u32("metis.pass_count", hp.metis_n_pass, true);
    ml.get_u32("metis.memory_length", hp.metis_n_mem, true);
    ml.get_u32("metis.route_length", hp.metis_n_route, true);
    ml.get_u32("attention.pass_lora_rank", hp.metis_pass_lora_rank, true);
    ml.get_f32("metis.continuation_logit_limit", hp.metis_cont_limit, true);

    n_pass_ = hp.metis_n_pass;
    if (n_pass_ < 1 || hp.n_layer() % static_cast<uint32_t>(n_pass_) != 0) {
        throw std::runtime_error("metis16: layers do not split into passes");
    }
    n_layer_phys_ = hp.n_layer() / n_pass_;

    bool has_attn = false;
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        if (hp.n_head_kv_at(il) != hp.n_head_kv_at(il % static_cast<uint32_t>(n_layer_phys_))) {
            throw std::runtime_error("metis16: layer layout does not repeat per pass");
        }
        has_attn = has_attn || hp.n_head_kv_at(il) != 0;
    }
    if (!has_attn) {
        throw std::runtime_error("metis16: at least one attention layer is required");
    }
    set_size_label(n_layer_phys_ == 12 ? "3B" : (n_layer_phys_ == 20 ? "10B" : "unknown"));
}

void FusionMetis16Model::load_arch_tensors(FusionArchLoader & /*ml*/) {
    const auto & hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_s = hp.dsv4_hc_mult;
    const int64_t n_p = n_pass_;
    const int64_t n_m = hp.metis_n_mem;
    const int64_t n_r = hp.metis_n_route;
    const int64_t n_latent = hp.moe_latent_size;
    const int64_t n_head = hp.n_head();
    const int64_t n_head_kv0 = hp.n_head_kv_at(0);
    const int64_t head_dim = hp.n_embd_head_k();
    const int64_t d_inner_ssm = n_head_kv0 == 30 ? hp.n_embd : hp.ssm_d_inner;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), { n_embd, n_vocab }, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), { n_embd }, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), { n_embd, n_vocab }, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), { n_embd, n_vocab }, kTensorDuplicated);
    }

    stream_embd_ = create_tensor(tn("stream_embd", "weight"), { n_s, n_embd }, kTensorRequired);
    dm_state_write_ = create_tensor(tn("depth_mem_state_write", "weight"), { n_embd, n_m }, kTensorRequired);
    dm_meta_write_ = create_tensor(tn("depth_mem_meta_write", "weight"), { n_r + 3, n_m }, kTensorRequired);
    dm_entry_bias_ = create_tensor(tn("depth_mem_entry_bias", "weight"), { n_m, n_p * 8 }, kTensorRequired);
    dm_query_ = create_tensor(tn("depth_mem_query", "weight"), { n_embd, n_m }, kTensorRequired);
    dm_query_b_ = create_tensor(tn("depth_mem_query", "bias"), { n_m }, kTensorRequired);
    dm_key_ = create_tensor(tn("depth_mem_key", "weight"), { n_m, n_m }, kTensorRequired);
    dm_key_b_ = create_tensor(tn("depth_mem_key", "bias"), { n_m }, kTensorRequired);
    dm_value_ = create_tensor(tn("depth_mem_value", "weight"), { n_m, n_m }, kTensorRequired);
    dm_value_b_ = create_tensor(tn("depth_mem_value", "bias"), { n_m }, kTensorRequired);
    dm_out_ = create_tensor(tn("depth_mem_out", "weight"), { n_m, n_embd }, kTensorRequired);
    dm_out_b_ = create_tensor(tn("depth_mem_out", "bias"), { n_embd }, kTensorRequired);
    dm_route_state_ = create_tensor(tn("depth_mem_route_state", "weight"), { n_embd, n_r }, kTensorRequired);
    dm_route_retr_ = create_tensor(tn("depth_mem_route_retr", "weight"), { n_embd, n_r }, kTensorRequired);
    dm_route_diff_ = create_tensor(tn("depth_mem_route_diff", "weight"), { n_embd, n_r }, kTensorRequired);
    dm_route_hist_ = create_tensor(tn("depth_mem_route_hist", "weight"), { n_r, n_r }, kTensorRequired);
    dm_route_b_ = create_tensor(tn("depth_mem_route", "bias"), { n_r }, kTensorRequired);
    dm_stream_gate_ = create_tensor(tn("depth_mem_stream_gate", "weight"), { n_embd, n_s }, kTensorRequired);
    dm_stream_gate_b_ = create_tensor(tn("depth_mem_stream_gate", "bias"), { n_s }, kTensorRequired);
    cont_hidden_state_ = create_tensor(tn("cont_hidden_state", "weight"), { n_embd, n_r }, kTensorRequired);
    cont_hidden_retr_ = create_tensor(tn("cont_hidden_retr", "weight"), { n_embd, n_r }, kTensorRequired);
    cont_hidden_diff_ = create_tensor(tn("cont_hidden_diff", "weight"), { n_embd, n_r }, kTensorRequired);
    cont_hidden_route_ = create_tensor(tn("cont_hidden_route", "weight"), { n_r, n_r }, kTensorRequired);
    cont_hidden_b_ = create_tensor(tn("cont_hidden", "bias"), { n_r }, kTensorRequired);
    cont_output_ = create_tensor(tn("cont_output", "weight"), { n_r, 1 }, kTensorRequired);
    cont_output_b_ = create_tensor(tn("cont_output", "bias"), { 1 }, kTensorRequired);
    (void) d_inner_ssm;

    for (int64_t i = 0; i < n_layer_phys_; ++i) {
        auto & layer = layers_.at(static_cast<size_t>(i));
        const uint32_t il = static_cast<uint32_t>(i);
        const bool is_recr = hp.n_head_kv_at(il) == 0;

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), { n_embd }, kTensorRequired));
        layer.set("hc_attn_mix", create_tensor(tn("hc_attn_mix", "weight", i), { n_s, n_s, n_p }, kTensorRequired));
        layer.set("hc_attn_read", create_tensor(tn("hc_attn_read", "weight", i), { n_s, n_p }, kTensorRequired));
        layer.set("hc_attn_write", create_tensor(tn("hc_attn_write", "weight", i), { n_s, n_p }, kTensorRequired));
        layer.set("hc_ffn_mix", create_tensor(tn("hc_ffn_mix", "weight", i), { n_s, n_s, n_p }, kTensorRequired));
        layer.set("hc_ffn_read", create_tensor(tn("hc_ffn_read", "weight", i), { n_s, n_p }, kTensorRequired));
        layer.set("hc_ffn_write", create_tensor(tn("hc_ffn_write", "weight", i), { n_s, n_p }, kTensorRequired));
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), { n_embd }, kTensorRequired));

        if (is_recr) {
            const int64_t d_conv = hp.ssm_d_conv;
            const int64_t d_inner = hp.ssm_d_inner;
            const int64_t d_state = hp.ssm_d_state;
            const int64_t n_ssm_head = hp.ssm_dt_rank;
            const int64_t n_group = hp.ssm_n_group;
            const int64_t d_in = 2 * d_inner + 2 * n_group * d_state + n_ssm_head;
            layer.set("ssm_in", create_tensor(tn("ssm_in", "weight", i), { n_embd, d_in }, kTensorRequired));
            layer.set("ssm_conv1d", create_tensor(tn("ssm_conv1d", "weight", i),
                                                  { d_conv, d_inner + 2 * n_group * d_state }, kTensorRequired));
            layer.set("ssm_conv1d_b",
                      create_tensor(tn("ssm_conv1d", "bias", i), { d_inner + 2 * n_group * d_state }, kTensorRequired));
            layer.set("ssm_dt_b", create_tensor(tn("ssm_dt", "bias", i), { n_ssm_head }, kTensorRequired));
            layer.set("ssm_norm",
                      create_tensor(tn("ssm_norm", "weight", i), { d_inner / n_group, n_group }, kTensorRequired));
            layer.set("ssm_out", create_tensor(tn("ssm_out", "weight", i), { d_inner, n_embd }, kTensorRequired));
            layer.set("ssm_a", create_tensor(tn("ssm_a", "", i), { 1, n_ssm_head }, kTensorRequired));
            layer.set("ssm_d", create_tensor(tn("ssm_d", "", i), { 1, n_ssm_head }, kTensorRequired));
        } else {
            const int64_t n_qkv = head_dim * (hp.n_head_at(il) + 2 * hp.n_head_kv_at(il));
            const int64_t rank = hp.metis_pass_lora_rank;
            layer.set("wqkv", create_tensor(tn("attn_qkv", "weight", i), { n_embd, n_qkv }, kTensorRequired));
            layer.set("wo",
                      create_tensor(tn("attn_output", "weight", i),
                                    { head_dim * static_cast<int64_t>(hp.n_head_at(il)), n_embd }, kTensorRequired));
            layer.set("attn_pass_lora_down",
                      create_tensor(tn("attn_pass_lora_down", "weight", i), { n_embd, rank }, kTensorRequired));
            layer.set("attn_pass_lora_up",
                      create_tensor(tn("attn_pass_lora_up", "weight", i), { rank, n_qkv }, kTensorRequired));
            layer.set("attn_pass_gate", create_tensor(tn("attn_pass_gate", "weight", i), { n_p }, kTensorRequired));
        }

        uint32_t n_ff_exp_u32 = 0;
        const int64_t n_ff_exp = hp.ff_exp_at(il, n_ff_exp_u32) ?
                                     static_cast<int64_t>(n_ff_exp_u32) :
                                     static_cast<int64_t>(hp.n_ff) / (hp.n_expert_used > 0 ? hp.n_expert_used : 1);
        const int64_t n_ff_shexp = hp.n_ff_shexp;
        layer.set("ffn_latent_down",
                  create_tensor(tn("ffn_latent_down", "weight", i), { n_embd, n_latent }, kTensorRequired));
        layer.set("ffn_latent_up",
                  create_tensor(tn("ffn_latent_up", "weight", i), { n_latent, n_embd }, kTensorRequired));
        layer.set("ffn_gate_inp",
                  create_tensor(tn("ffn_gate_inp", "weight", i), { n_latent + n_r, hp.n_expert }, kTensorRequired));
        layer.set("ffn_gate_inp_b",
                  create_tensor(tn("ffn_gate_inp", "bias", i), { static_cast<int64_t>(hp.n_expert) }, kTensorRequired));
        layer.set("ffn_exp_probs_b",
                  create_tensor(tn("exp_probs_b", "bias", i), { static_cast<int64_t>(hp.n_expert) }, kTensorRequired));
        layer.set("ffn_exp_embd", create_tensor(tn("ffn_exp_embd", "weight", i),
                                                { n_r, static_cast<int64_t>(hp.n_expert) }, kTensorRequired));
        layer.set("ffn_gate_up_exps",
                  create_tensor(tn("ffn_gate_up_exps", "weight", i),
                                { n_latent, 2 * n_ff_exp, static_cast<int64_t>(hp.n_expert) }, kTensorRequired));
        layer.set("ffn_down_exps",
                  create_tensor(tn("ffn_down_exps", "weight", i),
                                { n_ff_exp, n_latent, static_cast<int64_t>(hp.n_expert) }, kTensorRequired));
        layer.set("ffn_gate_shexp",
                  create_tensor(tn("ffn_gate_shexp", "weight", i), { n_latent, n_ff_shexp }, kTensorRequired));
        layer.set("ffn_up_shexp",
                  create_tensor(tn("ffn_up_shexp", "weight", i), { n_latent, n_ff_shexp }, kTensorRequired));
        layer.set("ffn_down_shexp",
                  create_tensor(tn("ffn_down_shexp", "weight", i), { n_ff_shexp, n_latent }, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionMetis16Model::build_arch_graph(FusionUbatch ubatch,
                                                                             FusionArchCparams cparams) const {
    return std::make_unique<FusionMetis16Graph>(*this, ubatch, cparams, *this);
}

}  // namespace quant
