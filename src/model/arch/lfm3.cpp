// lfm3.cpp - LFM3 hybrid shortconv + SWA-attention decoder arch (W4).
//
// Change notice: ported from pinned upstream src/models/lfm3.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843; shared base
// src/models/lfm-base.cpp). Changed: Fusion naming (FusionLfm3Model);
// loaders over FusionArchLoader; graph recorded on FusionLfmBase;
// per-layer shortconv vs attention probed from manifest ssm_in tensor
// presence; required SWA pattern (attention.sliding_window_pattern)
// with rope.freq_base_swa; per-head sigmoid attention output gate
// (gate width = n_head) applied before output projection; optional
// sandwich post norms (both or neither, enforced at load); decision
// variant (causal_attn=false) uses stateless shortconv and cacheless
// attention; per-layer named conv recurrent state in causal mode;
// output.weight kTensorDuplicated fallback; C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace quant {
namespace {

class FusionLfm3ModelGraph final : public FusionLfmBase {
public:
    FusionLfm3ModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                         const std::vector<bool>& recurrent)
        : FusionLfmBase(model, ubatch, cparams), recurrent_(recurrent) { build(); }

private:
    const std::vector<bool>& recurrent_;

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_embd = hp.n_embd;
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);
        const int64_t n_seqs = ubatch_.n_seqs;
        const int64_t conv_size = (hp.n_shortconv_l_cache > 0 ? hp.n_shortconv_l_cache - 1 : 0) * n_embd;
        const int64_t n_seq_tokens = ubatch_.n_seq_tokens;
        (void) n_seq_tokens;

        if (n_embd_head != static_cast<int64_t>(hp.n_embd_head_k())) throw std::runtime_error("lfm3 graph: head k/v mismatch");
        if (hp.n_embd_k_gqa(0) != hp.n_embd_v_gqa(0)) throw std::runtime_error("lfm3 graph: k/v gqa mismatch");

        FusionRecurrentState st;
        st.head = 0;
        st.size = 1;
        st.r_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());

        FusionGraphInputRs inp_recr;
        inp_recr.mctx = &st;

        FusionTensor cur = build_inp_embd(model().tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids(); // absent in this slice
        (void) inp_out_ids;

        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(n_embd_head));

        for (int il = 0; il < n_layer; ++il) {
            const auto& layer = model().layer(il);
            FusionTensor prev_cur = cur;
            (void) hp.n_expert; // LFM3 FFN blocks are dense (no MoE tensors upstream)
            const bool is_recr = il < static_cast<int>(recurrent_.size()) ? recurrent_[static_cast<size_t>(il)] : false;

            const bool decision = !hp.causal_attn;
            FusionTensor conv_state = FusionTensor::absent();
            if (is_recr && !decision) {
                conv_state = input_tensor("lfm3_conv_" + std::to_string(il),
                                          conv_size * n_seqs > 0 ? conv_size * n_seqs : conv_size);
            }
            st.r_layers[static_cast<size_t>(il)] = conv_state;

            cur = build_norm(prev_cur, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "operator_norm", il);

            if (is_recr) {
                cur = decision ? build_lfm_shortconv(cur, il) : build_lfm_shortconv(&st, &inp_recr, cur, il);
            } else {
                // attention block with per-head sigmoid output gate
                auto qkv = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);
                FusionTensor q = qkv.q;
                FusionTensor k = qkv.k;
                FusionTensor v = qkv.v;

                FusionTensor gate = sigmoid(mul_mat(layer.t("wqkv_gate"), cur));
                cb(gate, "attn_gate", il);

                q = build_norm(q, layer.t("attn_q_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                k = build_norm(k, layer.t("attn_k_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                q = build_rope(q, inp_pos, il);
                k = build_rope(k, inp_pos, il);
                cb(q, "Qcur", il);
                cb(k, "Kcur", il);
                cb(v, "Vcur", il);

                FusionTensor attn_core = build_attn(FusionTensor::absent(), FusionTensor::absent(), q, k, v, kq_scale, il,
                                                    !decision, FusionTensor::absent(),
                                                    hp.swa_window(static_cast<uint32_t>(il)));
                cb(attn_core, "attn_out", il);
                {
                    const int64_t n_tokens_g = attn_core.ne_dim(1);
                    FusionTensor core3 = reshape_3d(attn_core, n_embd_head, n_head, n_tokens_g);
                    FusionTensor gate3 = reshape_3d(gate, 1, n_head, n_tokens_g);
                    attn_core = reshape_2d(mul(core3, gate3), n_embd_head * n_head, n_tokens_g);
                }
                cur = mul_mat(layer.t("wo"), attn_core);
                cb(cur, "attn_o_proj", il);
            }

            if (layer.has("attn_post_norm")) {
                cur = build_norm(cur, layer.t("attn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                cb(cur, "post_operator_norm", il);
            }
            cur = add(prev_cur, cur);

            FusionTensor ffn_normed = build_norm(cur, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(ffn_normed, "ffn_norm", il);

            FusionTensor ffn_out = build_lfm_dense_ffn(ffn_normed, il);
            cb(ffn_out, "ffn_out", il);

            if (layer.has("ffn_post_norm")) {
                ffn_out = build_norm(ffn_out, layer.t("ffn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                cb(ffn_out, "post_ffn_norm", il);
            }
            cur = add(cur, ffn_out);
            cb(cur, "l_out", il);
        }

        FusionTensor result = build_norm(cur, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(result, "result_norm", -1);
        t_embd = result;

        result = build_lora_mm(model().output(), result);
        cb(result, "result_output", -1);
        t_logits = result;
    }
};

} // namespace

void FusionLfm3Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("shortconv_l_cache", hp.n_shortconv_l_cache, false);
    if (hp.n_shortconv_l_cache == 0) {
        ml.get_u32("shortconv.l_cache", hp.n_shortconv_l_cache, false);
    }
    if (hp.n_shortconv_l_cache == 0) throw std::runtime_error("lfm3: shortconv_l_cache must be > 0");
    if (hp.n_shortconv_l_cache == 1) throw std::runtime_error("lfm3: shortconv_l_cache must exceed 1");

    load_swa_pattern(ml, hp, 4, false, true); // required pattern key
    ml.get_u32("attention.sliding_window", hp.n_swa, true);
    ml.get_f32("rope.freq_base_swa", hp.rope_freq_base_train_swa, true);
    ml.get_bool("causal_attn", hp.causal_attn, false);
    set_size_label(hp.n_ff == 7680 ? "1.7B" : "unknown");

    // Per-layer pattern probed from manifest tensor presence.
    recurrent_.assign(hp.n_layer(), false);
    if (manifest_ != nullptr) {
        for (uint32_t i = 0; i < hp.n_layer(); ++i) {
            recurrent_[i] = manifest_->tensors.count(tn("shortconv.conv", "weight", static_cast<int>(i))) != 0;
        }
    } else {
        for (uint32_t i = 0; i < hp.n_layer(); ++i) {
            recurrent_[i] = (i % 4) != 3;
        }
    }
}

void FusionLfm3Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_head_kv = hp.n_head_kv(0);
    const int64_t n_embd_head = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;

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
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_post_norm", create_tensor(tn("attn_post_norm", "weight", i), {n_embd}, kTensorNotRequired));
        layer.set("ffn_post_norm", create_tensor(tn("ffn_post_norm", "weight", i), {n_embd}, kTensorNotRequired));
        if (layer.has("attn_post_norm") != layer.has("ffn_post_norm")) {
            throw std::runtime_error("LFM3 requires both post norms or neither");
        }

        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));

        if (is_recr) {
            layer.set("shortconv_conv", create_tensor(tn("shortconv.conv", "weight", i), {hp.n_shortconv_l_cache, n_embd}, kTensorRequired));
            layer.set("shortconv_in_proj", create_tensor(tn("shortconv.in_proj", "weight", i), {n_embd, 3 * n_embd}, kTensorRequired));
            layer.set("shortconv_out_proj", create_tensor(tn("shortconv.out_proj", "weight", i), {n_embd, n_embd}, kTensorRequired));
        } else {
            create_qkv_tensors(layer, i, n_embd, n_embd_head * n_head, n_embd_head * n_head_kv, n_embd_head * n_head_kv, kTensorRequired);
            layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head}, kTensorRequired));
            layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd_head}, kTensorRequired));
            layer.set("wqkv_gate", create_tensor(tn("attn_gate", "weight", i), {n_embd, n_head}, kTensorRequired));
            layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head * n_head, n_embd}, kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionLfm3Model::build_arch_graph(FusionUbatch ubatch,
                                                                          FusionArchCparams cparams) const {
    return std::make_unique<FusionLfm3ModelGraph>(*this, ubatch, cparams, recurrent_);
}

} // namespace quant
