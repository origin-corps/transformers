// apertus.cpp - dense Apertus decoder with xIELU FFN activation (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, apertus). Changed:
// Fusion naming (FusionApertusModel); loaders over FusionArchLoader;
// graph recorded via the shared backbone in sequential-FFN mode with the
// xIELU activation (new FusionOp::kXielu, per-layer parameters from the
// xielu.* metadata arrays) and per-head Q/K norms; C++20.

#include <quant/arch_models.h>

#include <stdexcept>

namespace quant {
namespace {

void read_xielu_param(const FusionFileManifest& file, const char* key, std::vector<float>& out,
                      uint32_t n_layer) {
    const FusionKvValue* v = file.find_kv(key);
    if (v == nullptr) {
        throw std::runtime_error(std::string("apertus: missing metadata key: ") + key);
    }
    if (v->kind == FusionKvValue::Kind::kF32 || v->kind == FusionKvValue::Kind::kF64) {
        out.assign(n_layer, static_cast<float>(v->f64));
        return;
    }
    if (v->kind == FusionKvValue::Kind::kArrF32) {
        if (v->arr_f32.size() != n_layer) {
            throw std::runtime_error(std::string("apertus: xIELU parameter count mismatch for ") + key);
        }
        out = v->arr_f32;
        return;
    }
    throw std::runtime_error(std::string("apertus: xIELU key is not float/array: ") + key);
}

} // namespace

void FusionApertusModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    read_xielu_param(ml.file, "xielu.alpha_n", hp.xielu_alpha_n_arr, hp.n_layer());
    read_xielu_param(ml.file, "xielu.alpha_p", hp.xielu_alpha_p_arr, hp.n_layer());
    read_xielu_param(ml.file, "xielu.beta", hp.xielu_beta_arr, hp.n_layer());
    read_xielu_param(ml.file, "xielu.eps", hp.xielu_eps_arr, hp.n_layer());

    if (hp.n_embd_out_impl > 0 && hp.n_embd_out_impl < hp.n_vocab) {
        throw std::runtime_error("apertus: reduced output vocabulary padding is not recorded "
                                 "by the shared backbone lm_head");
    }

    switch (hp.n_layer()) {
        case 32: set_size_label("8B"); break;
        case 80: set_size_label("70B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionApertusModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab_out = hp.n_embd_out_impl > 0 ? static_cast<int64_t>(hp.n_embd_out_impl)
                                                       : static_cast<int64_t>(hp.n_vocab);
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_head_kv = hp.n_head_kv();
    const int64_t n_embd_head = hp.n_embd_head_k();
    const int64_t n_rot = hp.n_rot();
    const int64_t n_ff = hp.n_ff;

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, static_cast<int64_t>(hp.n_vocab)}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab_out}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab_out}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("rope_freqs", create_tensor(tn("rope_freqs", "weight", i), {n_rot / 2},
                                              kTensorNotRequired | (i != 0 ? kTensorDuplicated : 0)));
        create_qkv_tensors(layer, i, n_embd, n_embd_head * n_head,
                           n_embd_head * n_head_kv, n_embd_head * n_head_kv, kTensorRequired);
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_embd_head * n_head, n_embd}, kTensorRequired));
        layer.set("wo_b", create_tensor(tn("attn_output", "bias", i), {n_embd}, kTensorNotRequired));
        layer.set("attn_q_norm", create_tensor(tn("attn_q_norm", "weight", i), {n_embd_head}, kTensorRequired));
        layer.set("attn_q_norm_b", create_tensor(tn("attn_q_norm", "bias", i), {n_embd_head}, kTensorNotRequired));
        layer.set("attn_k_norm", create_tensor(tn("attn_k_norm", "weight", i), {n_embd_head}, kTensorRequired));
        layer.set("attn_k_norm_b", create_tensor(tn("attn_k_norm", "bias", i), {n_embd_head}, kTensorNotRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionApertusModel::build_arch_graph(FusionUbatch ubatch,
                                                                             FusionArchCparams cparams) const {
    FusionDenseArchOptions opt;
    opt.seq_ffn = true;
    opt.ffn_act = FusionFfnAct::kXielu;
    opt.qk_norm = FusionDenseArchOptions::QkNorm::kPerHeadBeforeRope;
    opt.use_hp_attn_scale = true;
    return std::make_unique<FusionDenseBackboneGraph>(*this, ubatch, cparams, opt);
}

} // namespace quant
