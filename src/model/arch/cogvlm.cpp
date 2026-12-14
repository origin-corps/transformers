// cogvlm.cpp - CogVLM dual-weight decoder (vision wave).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, cogvlm). Changed:
// Fusion naming (FusionCogvlmModel); loaders over FusionArchLoader;
// graph recorded directly on FusionArchGraphContext IR: fused QKV
// split by views, plain RoPE with the fixed 10000 base upstream
// overrides, SwiGLU FFN. Text batches (token input) use the plain
// weight set; embedding batches (cparams.inp_embd, the image rows
// upstream feeds with ubatch.token == null) use the visexp_* weight
// set — the recorded graph therefore carries both sets' nodes only
// on the branch actually taken, mirroring upstream's per-run choice.
// C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionCogvlmGraph final : public FusionArchGraphContext {
public:
    FusionCogvlmGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams) { build(); }

private:
    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_head = hp.n_head();
        const int64_t nt = n_tokens();
        const bool is_text = !cparams_.inp_embd;

        if (n_embd_head != static_cast<int64_t>(hp.n_embd_head_k())) {
            throw std::runtime_error("cogvlm graph: head k/v mismatch");
        }
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(n_embd_head));

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids();

        for (int il = 0; il < n_layer; ++il) {
            t_layer_inp.at(static_cast<size_t>(il)) = inpL;
            FusionTensor inpSA = inpL;
            const auto& layer = model().layer(il);
            const int64_t n_head_kv = hp.n_head_kv(static_cast<uint32_t>(il));

            const FusionTensor& wqkv = is_text ? layer.t("wqkv") : layer.t("visexp_wqkv");
            const FusionTensor& wo = is_text ? layer.t("wo") : layer.t("visexp_wo");
            const FusionTensor& ffn_gate = is_text ? layer.t("ffn_gate") : layer.t("vis_gate");
            const FusionTensor& ffn_up = is_text ? layer.t("ffn_up") : layer.t("vis_up");
            const FusionTensor& ffn_down = is_text ? layer.t("ffn_down") : layer.t("vis_down");

            FusionTensor cur = build_norm(inpSA, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);

            FusionTensor qkv = build_lora_mm(wqkv, cur);
            const int64_t q_dim = n_embd_head * n_head;
            const int64_t k_dim = n_embd_head * n_head_kv;
            FusionTensor q = reshape_3d(view_2d(qkv, q_dim, nt, qkv.nb_dim(1), 0), n_embd_head, n_head, nt);
            FusionTensor k = reshape_3d(view_2d(qkv, k_dim, nt, qkv.nb_dim(1), arch_row_size(qkv.type, q_dim)),
                                        n_embd_head, n_head_kv, nt);
            FusionTensor v = reshape_3d(view_2d(qkv, n_embd_head * n_head_kv, nt, qkv.nb_dim(1),
                                                arch_row_size(qkv.type, q_dim + k_dim)),
                                        n_embd_head, n_head_kv, nt);
            q = build_rope(q, inp_pos, il, 10000.0f);
            k = build_rope(k, inp_pos, il, 10000.0f);
            cb(q, "Qcur", il);
            cb(k, "Kcur", il);
            cb(v, "Vcur", il);

            cur = build_attn(wo, FusionTensor::absent(), q, k, v, kq_scale, il, true);
            cb(cur, "attn_out", il);
            if (il == n_layer - 1 && inp_out_ids.present) {
                cur = get_rows(cur, inp_out_ids);
                inpSA = get_rows(inpSA, inp_out_ids);
            }

            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);

            cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_norm", il);
            cur = build_ffn(cur, ffn_up, FusionTensor::absent(), ffn_gate,
                            FusionTensor::absent(), ffn_down, FusionTensor::absent(),
                            FusionFfnAct::kSilu, il);
            cb(cur, "ffn_out", il);

            cur = add(cur, ffn_inp);
            cur = build_cvec(cur, il);
            cb(cur, "l_out", il);
            inpL = cur;
        }

        FusionTensor result = build_norm(inpL, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(result, "result_norm", -1);
        t_embd = result;

        result = build_lora_mm(model().output(), result);
        cb(result, "result_output", -1);
        t_logits = result;
    }
};

} // namespace

void FusionCogvlmModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    set_size_label(hp.n_layer() == 32 ? "13B" : "unknown");
}

void FusionCogvlmModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();

    if (n_embd_head_k != static_cast<int64_t>(hp.n_embd_head_v())) {
        throw std::runtime_error("cogvlm: head k/v mismatch");
    }

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const int64_t qkv_dim = n_embd_head_k * n_head * 3;
        const int64_t wo_in = n_embd_head_k * n_head;

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("wqkv", create_tensor(tn("attn_qkv", "weight", i), {n_embd, qkv_dim}, kTensorRequired));
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {wo_in, n_embd}, kTensorRequired));
        layer.set("visexp_wqkv", create_tensor(tn("vis_attn_qkv", "weight", i), {n_embd, qkv_dim}, kTensorRequired));
        layer.set("visexp_wo", create_tensor(tn("vis_attn_output", "weight", i), {wo_in, n_embd}, kTensorRequired));
        layer.set("rope_freqs", create_tensor(tn("rope_freqs", "weight", i),
                                              {static_cast<int64_t>(hp.n_rot()) / 2},
                                              kTensorNotRequired | (i != 0 ? kTensorDuplicated : 0)));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("vis_gate", create_tensor(tn("vis_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("vis_down", create_tensor(tn("vis_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("vis_up", create_tensor(tn("vis_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionCogvlmModel::build_arch_graph(FusionUbatch ubatch,
                                                                            FusionArchCparams cparams) const {
    return std::make_unique<FusionCogvlmGraph>(*this, ubatch, cparams);
}

} // namespace quant
