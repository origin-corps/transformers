// dbrx.cpp - DBRX MoE decoder arch (W4).
//
// Change notice: ported from pinned upstream src/models/dbrx.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion
// naming (FusionDbrxModel); loaders over FusionArchLoader; graph
// recorded on FusionArchGraphContext IR; mean/variance LayerNorm (not
// RMS); fused QKV projection; symmetric Q/K/V clamp when
// attention.clamp_kqv > 0; FFN norm tensor reads wire name
// blk.<il>.attn_out_norm.weight; MoE (no shared expert) with softmax
// gating + expert_weights_scale + weights-norm; C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

#define ARCH_REQUIRE(cond, msg) \
    do { \
        if (!(cond)) throw std::runtime_error(msg); \
    } while (0)

namespace quant {
namespace {

class FusionDbrxModelGraph final : public FusionArchGraphContext {
public:
    FusionDbrxModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                         float clamp_kqv)
        : FusionArchGraphContext(model, ubatch, cparams), clamp_kqv_(clamp_kqv) { build(); }

private:
    float clamp_kqv_;

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);

        ARCH_REQUIRE(n_embd_head == static_cast<int64_t>(hp.n_embd_head_k()), "dbrx graph: head k/v mismatch");
        ARCH_REQUIRE(n_embd_head == static_cast<int64_t>(hp.n_rot()), "dbrx graph: head/rot mismatch");

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids();

        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(n_embd_head));

        for (int il = 0; il < n_layer; ++il) {
            const auto& layer = model().layer(il);
            FusionTensor inpSA = inpL;

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kLayer, il);
            cb(cur, "attn_norm", il);

            {
                auto qkv = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);
                FusionTensor q = qkv.q;
                FusionTensor k = qkv.k;
                FusionTensor v = qkv.v;
                if (clamp_kqv_ > 0.0f) {
                    q = clamp(q, -clamp_kqv_, clamp_kqv_);
                    k = clamp(k, -clamp_kqv_, clamp_kqv_);
                    v = clamp(v, -clamp_kqv_, clamp_kqv_);
                }
                q = build_rope(q, inp_pos, il);
                k = build_rope(k, inp_pos, il);
                cb(q, "Qcur", il);
                cb(k, "Kcur", il);
                cb(v, "Vcur", il);
                cur = build_attn(layer.t("wo"), FusionTensor::absent(), q, k, v, kq_scale, il, true);
                cb(cur, "attn_out", il);
            }

            if (il == n_layer - 1 && inp_out_ids.present) {
                cur = get_rows(cur, inp_out_ids);
                inpSA = get_rows(inpSA, inp_out_ids);
            }

            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);

            FusionTensor ffn_cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kLayer, il);
            cb(ffn_cur, "attn_out_norm", il);

            FusionTensor moe_out = build_moe_ffn(ffn_cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                 layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                                 FusionTensor::absent(), hp.n_expert, hp.n_expert_used,
                                                 FusionFfnAct::kSilu, true, hp.expert_weights_scale,
                                                 FusionGatingFunc::kSoftmax, il);
            cb(moe_out, "ffn_moe_out", il);

            cur = add(moe_out, ffn_inp);
            cb(cur, "l_out", il);
            inpL = cur;
        }

        FusionTensor cur = build_norm(inpL, model().output_norm(), FusionTensor::absent(), FusionNormType::kLayer, -1);
        cb(cur, "result_norm", -1);
        t_embd = cur;

        cur = build_lora_mm(model().output(), cur);
        cb(cur, "result_output", -1);
        t_logits = cur;
    }
};

} // namespace

void FusionDbrxModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_epsilon", hp.f_norm_eps, true);
    ml.get_f32("attention.clamp_kqv", clamp_kqv_, false);
    set_size_label("unknown");
}

void FusionDbrxModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_embd_gqa = hp.n_embd_k_gqa(0);
    const int64_t n_ff = hp.n_ff; // per-expert width
    const int64_t n_expert = hp.n_expert;

    if (n_expert == 0) throw std::runtime_error("DBRX model cannot have zero experts");
    if (hp.n_expert_used == 0) throw std::runtime_error("DBRX model cannot have zero expert_used_count");

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        // fused QKV projection (preferred; separate q/k/v accepted by create_qkv_tensors)
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head, n_embd_gqa, n_embd_gqa, kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));
        // FFN norm wire name is attn_out_norm (not ffn_norm) in DBRX
        layer.set("ffn_norm", create_tensor(tn("attn_out_norm", "weight", i), {n_embd}, kTensorRequired));

        layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));
        layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff, n_expert}, kTensorRequired));
        layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff, n_embd, n_expert}, kTensorRequired));
        layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff, n_expert}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionDbrxModel::build_arch_graph(FusionUbatch ubatch,
                                                                          FusionArchCparams cparams) const {
    return std::make_unique<FusionDbrxModelGraph>(*this, ubatch, cparams, clamp_kqv_);
}

} // namespace quant

#undef ARCH_REQUIRE
