// qwen2.cpp - dense decoder arch (W2).
//
// Change notice: ported from pinned upstream src/models/qwen2.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionQwen2Model); loaders over FusionArchLoader; graph recorded on
// FusionArchGraphContext IR with throwing checks; C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

#define ARCH_REQUIRE(cond, msg) \
    do { \
        if (!(cond)) throw std::runtime_error(msg); \
    } while (0)

namespace quant {

void FusionQwen2Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);

    switch (hp.n_layer()) {
        case 24: set_size_label(hp.n_embd == 1024 ? "0.5B" : "1B"); break;
        case 28: set_size_label(hp.n_embd == 1536 ? "1.5B" : "7B"); break;
        case 32: set_size_label("7B"); break;
        case 36: set_size_label("3B"); break;
        case 40: set_size_label(hp.n_head() == 20 ? "4B" : "13B"); break;
        case 48: set_size_label("14B"); break;
        case 64: set_size_label("32B"); break;
        case 80: set_size_label("70B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionQwen2Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_ff = hp.n_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    output_b_ = create_tensor(tn("output", "bias"), {n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        create_qkv_tensors(layer, i, n_embd, n_embd, static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd, n_embd}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
    }
}

namespace {

class FusionQwen2Graph final : public FusionArchGraphContext {
public:
    explicit FusionQwen2Graph(const FusionQwen2Model& m, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(m, ubatch, cparams) {
        const auto& hp = m.hparams();
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_head = hp.n_head();

        ARCH_REQUIRE(n_embd_head == static_cast<int64_t>(hp.n_embd_head_k()), "qwen2 graph: head k/v mismatch");
        ARCH_REQUIRE(n_embd_head == static_cast<int64_t>(hp.n_rot()), "qwen2 graph: head/rot mismatch");

        FusionTensor inpL = build_inp_embd(m.tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids();

        for (int il = 0; il < n_layer; ++il) {
            FusionTensor inpSA = inpL;
            const auto& layer = m.layer(il);
            const int64_t n_head_kv = hp.n_head_kv(static_cast<uint32_t>(il));

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);

            {
                auto qkv = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);
                FusionTensor Qcur = build_rope(qkv.q, inp_pos, il);
                FusionTensor Kcur = build_rope(qkv.k, inp_pos, il);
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

        cur = build_lora_mm(m.output(), cur);
        if (m.output_b().present) {
            cur = add(cur, m.output_b());
        }
        cb(cur, "result_output", -1);
        t_logits = cur;
    }
};

} // namespace

std::unique_ptr<FusionArchGraphContext> FusionQwen2Model::build_arch_graph(FusionUbatch ubatch,
                                                                         FusionArchCparams cparams) const {
    return std::make_unique<FusionQwen2Graph>(*this, ubatch, cparams);
}

} // namespace quant

#undef ARCH_REQUIRE
