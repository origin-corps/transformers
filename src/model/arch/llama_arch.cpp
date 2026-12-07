// dense decoder arch (W2, first direct-graph arch).
//
// Change notice: ported from pinned upstream src/models/llama.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionDenseArchModelOne); loaders use FusionArchLoader over a parsed
// manifest; the graph records FusionArchGraphContext IR with throwing
// checks instead of executor tensors; C++20 (constexpr embed branch kept
// as the upstream template parameter).

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

#define ARCH_REQUIRE(cond, msg) \
    do { \
        if (!(cond)) throw std::runtime_error(msg); \
    } while (0)

namespace quant {
namespace {

bool rope_is_longrope(const FusionArchHyperparams& hp) {
    return hp.rope_scaling_type_train == FusionArchHyperparams::kRopeScalingLongrope;
}

} // namespace

void FusionDenseArchModelOne::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    uint32_t n_vocab = 0;
    if (!ml.get_u32("vocab_size", n_vocab, false)) {
        const FusionKvValue* toks = ml.file.find_kv("tokenizer.ggml.tokens");
        if (toks != nullptr && toks->kind == FusionKvValue::Kind::kArrStr) {
            n_vocab = static_cast<uint32_t>(toks->arr_str.size());
        }
    }
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);

    if (hp.n_expert == 8) {
        switch (hp.n_layer()) {
            case 32: set_size_label("8x7B"); break;
            case 56: set_size_label("8x22B"); break;
            default: set_size_label("unknown"); break;
        }
    } else {
        switch (hp.n_layer()) {
            case 16: set_size_label("1B"); break; // 3.2 1B
            case 22: set_size_label("1B"); break;
            case 26: set_size_label("3B"); break;
            case 28: set_size_label("3B"); break; // 3.2 3B
            case 30: set_size_label("256M"); break;
            case 32: set_size_label(n_vocab == 49152 ? "3B" : (n_vocab < 40000 ? "7B" : "8B")); break;
            case 36: set_size_label("8B"); break;
            case 40: set_size_label("13B"); break;
            case 48: set_size_label("34B"); break;
            case 80: set_size_label(hp.n_head() == hp.n_head_kv() ? "65B" : "70B"); break;
            default: set_size_label("unknown"); break;
        }
    }
}

void FusionDenseArchModelOne::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();
    const int64_t n_rot = hp.n_rot();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));

        create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                           static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                           static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head_k * n_head, n_embd}, kTensorRequired));
        layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorNotRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));

        if (rope_is_longrope(hp)) {
            layer.set("rope_long", create_tensor(tn("rope_factors_long", "weight", i), {n_rot / 2},
                                                 kTensorNotRequired | (i != 0 ? kTensorDuplicated : 0)));
            layer.set("rope_short", create_tensor(tn("rope_factors_short", "weight", i), {n_rot / 2},
                                                  kTensorNotRequired | (i != 0 ? kTensorDuplicated : 0)));
        } else {
            layer.set("rope_freqs", create_tensor(tn("rope_freqs", "weight", i), {n_rot / 2},
                                                  kTensorNotRequired | (i != 0 ? kTensorDuplicated : 0)));
        }

        if (n_expert == 0) {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));

            layer.set("ffn_gate_b", create_tensor(tn("ffn_gate", "bias", i), {n_ff}, kTensorNotRequired));
            layer.set("ffn_down_b", create_tensor(tn("ffn_down", "bias", i), {n_embd}, kTensorNotRequired));
            layer.set("ffn_up_b", create_tensor(tn("ffn_up", "bias", i), {n_ff}, kTensorNotRequired));
        } else {
            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff, n_expert}, kTensorNotRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff, n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff, n_expert}, kTensorRequired));

            if (hp.n_ff_shexp > 0) {
                layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i), {n_embd, static_cast<int64_t>(hp.n_ff_shexp)}, kTensorRequired));
                layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i), {n_embd, static_cast<int64_t>(hp.n_ff_shexp)}, kTensorRequired));
                layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i), {static_cast<int64_t>(hp.n_ff_shexp), n_embd}, kTensorRequired));
            }
        }
    }
}

template <bool Embed>
class FusionDenseArchModelOneGraph final : public FusionArchGraphContext {
public:
    explicit FusionDenseArchModelOneGraph(const FusionDenseArchModelOne& m, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(m, ubatch, cparams) {
        const auto& hp = m.hparams();
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_head = hp.n_head();
        const int64_t n_rot = hp.n_rot();

        ARCH_REQUIRE(n_embd_head == static_cast<int64_t>(hp.n_embd_head_k()), "llama graph: head k/v mismatch");
        ARCH_REQUIRE(n_embd_head == n_rot, "llama graph: head/rot mismatch");

        FusionTensor inpL = build_inp_embd(m.tok_embd());
        FusionTensor inp_pos = build_inp_pos();

        const float kq_scale = hp.f_attention_scale == 0.0f
                                   ? 1.0f / std::sqrt(static_cast<float>(n_embd_head))
                                   : hp.f_attention_scale;

        FusionTensor inp_out_ids = build_inp_out_ids();
        const bool use_cache = !Embed;

        for (int il = 0; il < n_layer; ++il) {
            t_layer_inp.at(static_cast<size_t>(il)) = inpL;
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

                if (hp.use_kq_norm) {
                    Qcur = rms_norm(Qcur, hp.f_norm_rms_eps);
                    Kcur = rms_norm(Kcur, hp.f_norm_rms_eps);
                    cb(Qcur, "Qcur_normed", il);
                    cb(Kcur, "Kcur_normed", il);
                }
                cur = build_attn(layer.t("wo"), layer.t("wo_b"), Qcur, Kcur, Vcur, kq_scale, il, use_cache);
                cb(cur, "attn_out", il);
            }
            if (il == n_layer - 1 && inp_out_ids.present) {
                cur = get_rows(cur, inp_out_ids);
                inpSA = get_rows(inpSA, inp_out_ids);
            }
            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);

            if (!layer.has("ffn_gate_inp")) {
                cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                cb(cur, "ffn_norm", il);
                cur = build_ffn(cur, layer.t("ffn_up"), layer.t("ffn_up_b"),
                                layer.t("ffn_gate"), layer.t("ffn_gate_b"),
                                layer.t("ffn_down"), layer.t("ffn_down_b"),
                                FusionFfnAct::kSilu, il);
                cb(cur, "ffn_out", il);
            } else {
                cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                cb(cur, "ffn_norm", il);
                cur = build_moe_ffn(cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                    layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                    FusionTensor::absent(), hp.n_expert, hp.n_expert_used,
                                    FusionFfnAct::kSilu, true, hp.expert_weights_scale,
                                    FusionGatingFunc::kSoftmax, il);
                cb(cur, "ffn_moe_out", il);
            }
            cur = add(cur, ffn_inp);
            cb(cur, "ffn_out", il);

            cur = build_cvec(cur, il);
            cb(cur, "l_out", il);
            inpL = cur;
        }

        FusionTensor cur = inpL;
        cur = build_norm(cur, m.output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(cur, "result_norm", -1);
        t_embd = cur;

        if constexpr (!Embed) {
            cur = build_lora_mm(m.output(), cur);
            cb(cur, "result_output", -1);
            t_logits = cur;
        }
    }
};

std::unique_ptr<FusionArchGraphContext> FusionDenseArchModelOne::build_arch_graph(FusionUbatch ubatch,
                                                                               FusionArchCparams cparams) const {
    return std::make_unique<FusionDenseArchModelOneGraph<false>>(*this, ubatch, cparams);
}

template class FusionDenseArchModelOneGraph<false>;
template class FusionDenseArchModelOneGraph<true>;

} // namespace quant

#undef ARCH_REQUIRE
