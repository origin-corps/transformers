// maion_coder.cpp - MaionCoder SWA decoder with interleaved latent MoE (W4).
//
// Change notice: ported from pinned upstream src/models/maion-coder.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion
// naming (FusionMaionCoderModel); loaders over FusionArchLoader; graph
// recorded on FusionArchGraphContext IR; per-head Q/K RMS norms before
// RoPE; sandwich attn/ffn post norms; required SWA pattern (one entry
// per layer) gating RoPE; dense/MoE interleave by
// interleave_moe_layer_step; MoE layers project through latent
// down/up with a precomputed router score tensor (softmax, norm-w);
// C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

#define ARCH_REQUIRE(cond, msg) \
    do { \
        if (!(cond)) throw std::runtime_error(msg); \
    } while (0)

namespace quant {
namespace {

class FusionMaionCoderModelGraph final : public FusionArchGraphContext {
public:
    FusionMaionCoderModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams) { build(); }

private:
    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);
        const int64_t n_expert = hp.n_expert;

        ARCH_REQUIRE(n_embd_head == static_cast<int64_t>(hp.n_embd_head_k()), "maion graph: head k/v mismatch");
        ARCH_REQUIRE(n_expert > 0, "maion graph: n_expert must be > 0");

        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(n_embd_head));
        const uint32_t gating_code = hp.expert_gating_func == 0 ? 2u : hp.expert_gating_func; // sigmoid default
        const FusionGatingFunc gating = fusion_gating_from_wire(gating_code);

        FusionTensor inpL = build_inp_embd(model().tok_embd());

        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids(); // absent in this slice
        (void) inp_out_ids;

        for (int il = 0; il < n_layer; ++il) {
            const auto& layer = model().layer(il);
            FusionTensor inpSA = inpL;

            // attention pre-normalization
            FusionTensor attn_normed = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(attn_normed, "attn_norm", il);

            // self-attention
            FusionTensor cur;
            {
                auto qkv = build_qkv(layer, attn_normed, n_embd_head, n_head, n_head_kv, il);
                FusionTensor q = qkv.q;
                FusionTensor k = qkv.k;
                FusionTensor v = qkv.v;

                q = build_norm(q, layer.t("attn_q_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                k = build_norm(k, layer.t("attn_k_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                cb(q, "Qcur_normed", il);
                cb(k, "Kcur_normed", il);

                q = build_rope(q, inp_pos, il);
                k = build_rope(k, inp_pos, il);
                cb(q, "Qcur", il);
                cb(k, "Kcur", il);
                cb(v, "Vcur", il);

                cur = build_attn(layer.t("wo"), FusionTensor::absent(), q, k, v, kq_scale, il, true,
                                 FusionTensor::absent(), hp.swa_window(static_cast<uint32_t>(il)));
                cb(cur, "attn_out", il);
            }

            // dual attention normalization (post)
            cur = build_norm(cur, layer.t("attn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_post_norm", il);

            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);

            // FFN pre-normalization
            FusionTensor ffn_cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(ffn_cur, "ffn_norm", il);

            if (layer.has("ffn_gate_inp")) {
                // Latent MoE: router scores precomputed on the FFN input,
                // experts run on the latent projection, output projected back.
                FusionTensor router_logits = mul_mat(layer.t("ffn_gate_inp"), ffn_cur);
                cb(router_logits, "ffn_moe_logits", il);
                FusionTensor inp_latent = mul_mat(layer.t("ffn_latent_down"), ffn_cur);
                FusionTensor moe_out = build_moe_ffn(inp_latent, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                     layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                                     FusionTensor::absent(), n_expert, hp.n_expert_used,
                                                     FusionFfnAct::kSilu, true, 0.0f,
                                                     FusionGatingFunc::kSoftmax, il,
                                                     FusionTensor::absent(), FusionTensor::absent(),
                                                     FusionTensor::absent(), router_logits);
                cb(moe_out, "ffn_moe_out", il);
                cur = mul_mat(layer.t("ffn_latent_up"), moe_out);
                cb(cur, "ffn_out", il);
            } else {
                cur = build_ffn(ffn_cur, layer.t("ffn_up"), FusionTensor::absent(),
                                layer.t("ffn_gate"), FusionTensor::absent(),
                                layer.t("ffn_down"), FusionTensor::absent(),
                                FusionFfnAct::kSilu, il);
                cb(cur, "ffn_out", il);
            }

            // dual FFN normalization (post)
            cur = build_norm(cur, layer.t("ffn_post_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_post_norm", il);

            cur = add(cur, ffn_inp);
            cb(cur, "l_out", il);
            inpL = cur;
        }

        FusionTensor cur = build_norm(inpL, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(cur, "result_norm", -1);
        t_embd = cur;

        cur = mul_mat(model().output(), cur);
        cb(cur, "result_output", -1);
        t_logits = cur;
    }
};

} // namespace

void FusionMaionCoderModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("interleave_moe_layer_step", hp.n_moe_layer_step, true);
    ml.get_u32("moe_latent_size", moe_latent_size_, true);
    if (hp.n_moe_layer_step == 0 || moe_latent_size_ == 0 || hp.n_expert == 0) {
        throw std::runtime_error("maion-coder requires a positive MoE layer step, latent size and expert count");
    }
    ml.get_u32("attention.sliding_window", hp.n_swa, true);
    load_swa_pattern(ml, hp, 4, false, true); // required per-layer pattern
    if (hp.n_swa == 0) {
        throw std::runtime_error("maion-coder requires a positive sliding window");
    }
    hp.rope_pattern = hp.is_swa_impl;
    hp.rope_freq_base_train_swa = hp.rope_freq_base_train;
    ml.get_f32("rope.freq_base_swa", hp.rope_freq_base_train_swa, false);
    set_size_label("unknown");
}

void FusionMaionCoderModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_head_kv = hp.n_head_kv(0);
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_embd_k_gqa = hp.n_embd_k_gqa(0);
    const int64_t n_embd_v_gqa = hp.n_embd_v_gqa(0);
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;

    if (n_expert == 0) throw std::runtime_error("n_expert must be > 0 for this MoE arch");
    if (hp.n_expert_used == 0) throw std::runtime_error("n_expert_used must be > 0 for this MoE arch");

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    auto manifest_dim = [&](const std::string& name, size_t dim, int64_t fallback) -> int64_t {
        if (manifest_ != nullptr) {
            auto it = manifest_->tensors.find(name);
            if (it != manifest_->tensors.end()) return it->second[dim];
        }
        return fallback;
    };

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const std::string b = "blk." + std::to_string(i) + ".";
        const bool moe_layer = (i + 1) % static_cast<int>(hp.n_moe_layer_step) == 0;

        // dual attention normalization
        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_post_norm", create_tensor(tn("attn_post_norm", "weight", i), {n_embd}, kTensorRequired));

        // attention projections
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));

        // per-head Q/K normalization
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd_head_k}, kTensorRequired));

        // dual FFN normalization
        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_post_norm", create_tensor(tn("ffn_post_norm", "weight", i), {n_embd}, kTensorRequired));

        if (moe_layer) {
            const int64_t n_ff_exp = manifest_dim(b + "ffn_up_exps.weight", 1, hp.n_ff);
            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_latent_down", create_tensor(tn("ffn_latent_down", "weight", i), {n_embd, moe_latent_size_}, kTensorRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {moe_latent_size_, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {moe_latent_size_, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff_exp, moe_latent_size_, n_expert}, kTensorRequired));
            layer.set("ffn_latent_up", create_tensor(tn("ffn_latent_up", "weight", i), {moe_latent_size_, n_embd}, kTensorRequired));
        } else {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionMaionCoderModel::build_arch_graph(FusionUbatch ubatch,
                                                                           FusionArchCparams cparams) const {
    return std::make_unique<FusionMaionCoderModelGraph>(*this, ubatch, cparams);
}

} // namespace quant

#undef ARCH_REQUIRE
