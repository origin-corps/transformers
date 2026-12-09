// eagle3.cpp - EAGLE3 draft head (feature fusion + 1 decoder layer).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, eagle3). Changed:
// Fusion naming (FusionEagle3Model); loaders over FusionArchLoader;
// encoder (target-feature fusion) and decoder graphs recorded on
// FusionArchGraphContext IR. The decoder consumes a named "inp_g"
// embedding input (the fused target features) alongside token
// embeddings; the encoder consumes a named "inp_embd_enc" input and
// is selected with FusionArchCparams::encoder_graph. Files needing
// tensors Fusion cannot supply fail loud: no own token_embd/output
// (upstream inherits them from the target model context, which the
// Fusion factory does not have) and the optional d2t vocab mapping
// (no set_rows op in the Fusion IR). The optional rope_freqs tensor
// is loaded but Fusion RoPE uses the recorded rope hyperparameters.
// C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionEagle3ModelGraph final : public FusionArchGraphContext {
public:
    FusionEagle3ModelGraph(const FusionEagle3Model& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams), eagle3_(model) { build(); }

private:
    const FusionEagle3Model& eagle3_;

    void build_encoder() {
        const int64_t nt = n_tokens();
        FusionTensor cur = input_tensor("inp_embd_enc", eagle3_.n_embd_inp_enc(), nt);
        cb(cur, "inp_embd", -1);
        if (eagle3_.norm_before_fc()) {
            cur = build_norm(cur, eagle3_.output_norm_enc(), FusionTensor::absent(), FusionNormType::kRms, -1);
            cb(cur, "enc_input_norm", -1);
        }
        cur = build_lora_mm(eagle3_.fc(), cur);
        cb(cur, "fc_out", -1);
        // Upstream t_h_nextn (g_embeddings for the decoder); Fusion
        // exposes it as t_embd. t_logits stays unset on this path.
        t_embd = cur;
    }

    void build_decoder() {
        const auto& hp = model().hparams();
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);
        const int64_t head_dim = hp.n_embd_head_v();
        const int64_t nt = n_tokens();

        if (!model().tok_embd().present) {
            throw std::runtime_error("eagle3 graph: no own token_embd (target-model embeddings unsupported)");
        }
        if (!model().output().present) {
            throw std::runtime_error("eagle3 graph: no own output projection (target-model lm_head unsupported)");
        }
        if (head_dim != static_cast<int64_t>(hp.n_embd_head_k())) {
            throw std::runtime_error("eagle3 graph: head k/v mismatch");
        }

        FusionTensor inp_pos = build_inp_pos();
        const auto& layer = model().layer(0);
        const int il = 0;

        FusionTensor inp_embd = build_inp_embd(model().tok_embd());
        FusionTensor inp_g = input_tensor("inp_g", hp.n_embd, nt);
        cb(inp_g, "inp_g_embeddings", -1);

        FusionTensor embd_norm = build_norm(inp_embd, layer.t("attn_norm"), FusionTensor::absent(),
                                            FusionNormType::kRms, il);
        cb(embd_norm, "embd_norm", il);
        FusionTensor g_norm = build_norm(inp_g, layer.t("attn_norm_2"), FusionTensor::absent(),
                                         FusionNormType::kRms, il);
        cb(g_norm, "g_norm", il);

        FusionTensor inp_sa = eagle3_.norm_before_residual() ? g_norm : inp_g;
        FusionTensor cur = concat(embd_norm, g_norm, 0);
        cb(cur, "concat_embd", il);

        FusionTensor q = reshape_3d(build_lora_mm(layer.t("wq"), cur), head_dim, n_head, nt);
        FusionTensor k = reshape_3d(build_lora_mm(layer.t("wk"), cur), head_dim, n_head_kv, nt);
        FusionTensor v = reshape_3d(build_lora_mm(layer.t("wv"), cur), head_dim, n_head_kv, nt);
        cb(q, "Qcur", il);
        cb(k, "Kcur", il);
        cb(v, "Vcur", il);
        q = build_rope(q, inp_pos, il);
        k = build_rope(k, inp_pos, il);
        cb(q, "Qcur_rope", il);
        cb(k, "Kcur_rope", il);

        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        cur = build_attn(layer.t("wo"), FusionTensor::absent(), q, k, v, kq_scale, il, true);
        cb(cur, "attn_out", il);

        FusionTensor ffn_inp = add(cur, inp_sa);
        cb(ffn_inp, "ffn_inp", il);
        cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
        cb(cur, "post_attn_norm", il);
        cur = build_ffn(cur, layer.t("ffn_up"), FusionTensor::absent(), layer.t("ffn_gate"),
                        FusionTensor::absent(), layer.t("ffn_down"), FusionTensor::absent(),
                        FusionFfnAct::kSilu, il);
        cb(cur, "ffn_out", il);
        cur = add(cur, ffn_inp);
        cb(cur, "eagle3_prenorm", il);

        // Upstream t_h_nextn (pre-norm state for the next draft token).
        t_embd = cur;

        cur = build_norm(cur, model().output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(cur, "result_norm", -1);
        cur = build_lora_mm(model().output(), cur);
        cb(cur, "result_output", -1);
        t_logits = cur;
    }

    void build() {
        if (cparams().encoder_graph) {
            build_encoder();
        } else {
            build_decoder();
        }
    }
};

} // namespace

void FusionEagle3Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);

    std::vector<uint32_t> target_layers;
    ml.get_u32_arr("target_layers", target_layers, true);
    if (target_layers.size() != 3) {
        throw std::runtime_error("eagle3: exactly 3 target layers (extract_layers) required");
    }
    target_layer_ids_ = target_layers;

    uint32_t n_embd_tgt = 0;
    ml.get_u32("target_hidden_size", n_embd_tgt, true);
    n_embd_inp_enc_ = static_cast<int64_t>(target_layers.size()) * static_cast<int64_t>(n_embd_tgt);

    ml.get_bool("norm_before_residual", norm_before_residual_, false);
    ml.get_bool("norm_before_fc", norm_before_fc_, false);

    if (hp.n_layer() != 1) {
        throw std::runtime_error("eagle3: exactly one decoder layer required");
    }
    set_size_label("unknown");
}

void FusionEagle3Model::load_arch_tensors(FusionArchLoader& ml) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_head = hp.n_head();
    const int64_t n_head_kv = hp.n_head_kv(0);
    const int64_t head_k = hp.n_embd_head_k();
    const int64_t head_v = hp.n_embd_head_v();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_embd_inp = n_embd_inp_enc_;

    if (ml.file.tensors.find("d2t") != ml.file.tensors.end()) {
        throw std::runtime_error("eagle3: d2t vocabulary mapping unsupported (no set_rows op in Fusion IR)");
    }

    fc_ = create_tensor(tn("fc", "weight"), {n_embd_inp, n_embd}, kTensorRequired);
    if (norm_before_fc_) {
        output_norm_enc_ = create_tensor("enc.output_norm", {n_embd_inp}, kTensorRequired);
    }

    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);

    // Own token embeddings are optional upstream (inherited from the
    // target model); the Fusion graph fails loud when absent.
    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorNotRequired);

    auto& layer = layers_.at(0);
    layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", 0), {n_embd}, kTensorRequired));
    layer.set("attn_norm_2", create_tensor(tn("attn_norm_2", "weight", 0), {n_embd}, kTensorRequired));
    layer.set("wq", create_tensor(tn("attn_q", "weight", 0), {2 * n_embd, head_k * n_head}, kTensorRequired));
    layer.set("wk", create_tensor(tn("attn_k", "weight", 0), {2 * n_embd, head_k * n_head_kv}, kTensorRequired));
    layer.set("wv", create_tensor(tn("attn_v", "weight", 0), {2 * n_embd, head_v * n_head_kv}, kTensorRequired));
    layer.set("wo", create_tensor(tn("attn_output", "weight", 0), {head_k * n_head, n_embd}, kTensorRequired));
    layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", 0), {n_embd}, kTensorRequired));
    layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", 0), {n_embd, n_ff}, kTensorRequired));
    layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", 0), {n_ff, n_embd}, kTensorRequired));
    layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", 0), {n_embd, n_ff}, kTensorRequired));
    // Loaded for wire compatibility; Fusion RoPE uses recorded rope
    // hyperparameters instead of per-layer rope_freqs tables.
    layer.set("rope_freqs", create_tensor(tn("rope_freqs", "weight", 0),
                                          {static_cast<int64_t>(hp.n_rot()) / 2}, kTensorNotRequired));
}

std::unique_ptr<FusionArchGraphContext> FusionEagle3Model::build_arch_graph(FusionUbatch ubatch,
                                                                            FusionArchCparams cparams) const {
    return std::make_unique<FusionEagle3ModelGraph>(*this, ubatch, cparams);
}

} // namespace quant
