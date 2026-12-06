// qwen3.cpp - dense decoder arch with Q/K norms (W2).
//
// Change notice: ported from pinned upstream src/models/qwen3.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionQwen3Model); loaders over FusionArchLoader; graph recorded on
// FusionArchGraphContext IR with throwing checks; C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

#define ARCH_REQUIRE(cond, msg) \
    do { \
        if (!(cond)) throw std::runtime_error(msg); \
    } while (0)

namespace quant {

void FusionQwen3Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);

    switch (hp.n_layer()) {
        case 28: set_size_label(hp.n_embd == 1024 ? "0.6B" : "1.7B"); break;
        case 36: set_size_label(hp.n_embd == 2560 ? "4B" : "8B"); break;
        case 40: set_size_label("14B"); break;
        case 64: set_size_label("32B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionQwen3Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_ff = hp.n_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    cls_out_ = create_tensor(tn("cls.output", "weight"), {n_embd, static_cast<int64_t>(hp.n_cls_out)}, kTensorNotRequired);
    dense_2_out_ = create_tensor(tn("dense_2", "weight"), {n_embd, static_cast<int64_t>(hp.n_embd_out())}, kTensorNotRequired);
    dense_2_out_b_ = create_tensor(tn("dense_2", "bias"), {static_cast<int64_t>(hp.n_embd_out())}, kTensorNotRequired);

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                           static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));

        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd_head_k}, kTensorRequired));
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head_k}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
    }
}

namespace {

class FusionQwen3Graph final : public FusionArchGraphContext {
public:
    explicit FusionQwen3Graph(const FusionQwen3Model& m, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(m, ubatch, cparams) {
        FusionTensor cur = build_backbone(m);
        cur = build_lora_mm(m.output(), cur);
        cb(cur, "result_output", -1);
        t_logits = cur;
    }

private:
    FusionTensor build_backbone(const FusionQwen3Model& m) {
        const auto& hp = m.hparams();
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_head = hp.n_head();

        ARCH_REQUIRE(n_embd_head == static_cast<int64_t>(hp.n_embd_head_k()), "qwen3 graph: head k/v mismatch");
        ARCH_REQUIRE(n_embd_head == static_cast<int64_t>(hp.n_rot()), "qwen3 graph: head/rot mismatch");

        FusionTensor inpL = build_inp_embd(m.tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids();

        for (int il = 0; il < n_layer; ++il) {
            t_layer_inp.at(static_cast<size_t>(il)) = inpL;
            FusionTensor inpSA = inpL;
            const auto& layer = m.layer(il);
            const int64_t n_head_kv = hp.n_head_kv(static_cast<uint32_t>(il));

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);

            {
                auto qkv = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);

                FusionTensor Qcur = build_norm(qkv.q, layer.t("attn_q_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                cb(Qcur, "Qcur_normed", il);
                Qcur = build_rope(Qcur, inp_pos, il);

                FusionTensor Kcur = build_norm(qkv.k, layer.t("attn_k_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                cb(Kcur, "Kcur_normed", il);
                Kcur = build_rope(Kcur, inp_pos, il);

                FusionTensor Vcur = qkv.v;
                cb(Qcur, "Qcur", il);
                cb(Kcur, "Kcur", il);
                cb(Vcur, "Vcur", il);

                cur = build_attn(layer.t("wo"), layer.t("wo_b"), Qcur, Kcur, Vcur,
                                 1.0f / std::sqrt(static_cast<float>(n_embd_head)), il, true);
            }
            if (il == n_layer - 1 && inp_out_ids.present) {
                cur = get_rows(cur, inp_out_ids);
                inpSA = get_rows(inpSA, inp_out_ids);
            }
            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);

            cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_norm", il);
            cur = build_ffn(cur, layer.t("ffn_up"), FusionTensor::absent(),
                            layer.t("ffn_gate"), FusionTensor::absent(),
                            layer.t("ffn_down"), FusionTensor::absent(),
                            FusionFfnAct::kSilu, il);
            cb(cur, "ffn_out", il);

            cur = add(cur, ffn_inp);
            cur = build_cvec(cur, il);
            cb(cur, "l_out", il);
            inpL = cur;
        }

        FusionTensor cur = build_norm(inpL, m.output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(cur, "result_norm", -1);
        t_embd = cur;
        return cur;
    }
};

} // namespace

std::unique_ptr<FusionArchGraphContext> FusionQwen3Model::build_arch_graph(FusionUbatch ubatch,
                                                                         FusionArchCparams cparams) const {
    return std::make_unique<FusionQwen3Graph>(*this, ubatch, cparams);
}

} // namespace quant

#undef ARCH_REQUIRE
