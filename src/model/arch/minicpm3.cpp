// minicpm3.cpp - MiniCPM3 MLA-style LoRA attention decoder (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, minicpm3). Changed:
// Fusion naming (FusionMiniCpm3Model); loaders over FusionArchLoader;
// direct graph (not the shared backbone): LoRA Q/KV projections, shared
// rope key repeated to heads, rope applied to the trailing Q dims via
// slice+rope+concat (no rope-offset op needed), residual/depth scales;
// C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionMiniCpm3ModelGraph final : public FusionArchGraphContext {
public:
    FusionMiniCpm3ModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams) {
        const auto& hp = model.hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_head = hp.n_head();
        const int64_t head_k = hp.n_embd_head_k();
        const int64_t head_v = hp.n_embd_head_v();
        const int64_t rope_dim = hp.n_rot();
        const int64_t nope_dim = head_k - rope_dim;
        const int64_t kv_lora = hp.n_lora_kv;
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head_k));
        const float scale_res = 1.4f / std::sqrt(static_cast<float>(n_layer));

        if (rope_dim <= 0 || nope_dim < 0 || kv_lora <= 0 || hp.n_lora_q <= 0) {
            throw std::runtime_error("minicpm3 graph: bad rope/lora dims");
        }

        FusionTensor inpL = build_inp_embd(model.tok_embd());
        inpL = scale(inpL, 12.0f);
        cb(inpL, "inp_scaled", -1);
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids();

        for (int il = 0; il < n_layer; ++il) {
            t_layer_inp.at(static_cast<size_t>(il)) = inpL;
            FusionTensor inpSA = inpL;
            const auto& layer = model.layer(il);

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(),
                                          FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);
            const int64_t n_tokens = cur.ne_dim(1);

            // LoRA Q path.
            FusionTensor q = build_lora_mm(layer.t("wq_a"), cur);
            q = build_norm(q, layer.t("attn_q_a_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            q = build_lora_mm(layer.t("wq_b"), q);
            q = reshape_3d(q, head_k, n_head, n_tokens);
            cb(q, "q", il);

            // Compressed KV + shared rope key.
            FusionTensor kv_full = build_lora_mm(layer.t("wkv_a_mqa"), cur);
            const int64_t kv_row = kv_full.row_size();
            FusionTensor kv_compressed = view_2d(kv_full, kv_lora, n_tokens, kv_full.nb_dim(1), 0);
            kv_compressed = build_norm(kv_compressed, layer.t("attn_kv_a_norm"), FusionTensor::absent(),
                                       FusionNormType::kRms, il);
            FusionTensor k_pe = view_3d(kv_full, rope_dim, 1, n_tokens, kv_row, kv_full.nb_dim(1),
                                        kv_lora * kv_full.element_size());
            cb(k_pe, "k_pe", il);

            FusionTensor kv = build_lora_mm(layer.t("wkv_b"), kv_compressed);
            const int64_t kv_head_row = arch_row_size(kv.type, nope_dim + head_v);
            FusionTensor k_nope = view_3d(kv, nope_dim, n_head, n_tokens, kv_head_row, kv.nb_dim(1), 0);
            FusionTensor v = view_3d(kv, head_v, n_head, n_tokens, kv_head_row, kv.nb_dim(1),
                                     arch_row_size(kv.type, nope_dim));
            v = cont(v);
            cb(v, "v_states", il);

            // RoPE on the trailing Q dims only (slice + rope + concat).
            const int64_t q_row = q.row_size();
            FusionTensor q_nope = view_3d(q, nope_dim, n_head, n_tokens, q_row, q.nb_dim(1), 0);
            FusionTensor q_rope_slice = view_3d(q, rope_dim, n_head, n_tokens, q_row, q.nb_dim(1),
                                                nope_dim * q.element_size());
            FusionTensor q_roped = build_rope(q_rope_slice, inp_pos, il);
            FusionTensor q_states = concat(q_nope, q_roped, 0);
            cb(q_states, "q_states", il);

            FusionTensor k_pe_roped = build_rope(k_pe, inp_pos, il);
            FusionTensor k_rep = repeat(k_pe_roped, q_rope_slice);
            FusionTensor k_states = concat(k_nope, k_rep, 0);
            cb(k_states, "k_states", il);

            cur = build_attn(layer.t("wo"), FusionTensor::absent(), q_states, k_states, v, kq_scale, il, true);
            cb(cur, "attn_out", il);

            if (il == n_layer - 1 && inp_out_ids.present) {
                cur = get_rows(cur, inp_out_ids);
                inpSA = get_rows(inpSA, inp_out_ids);
            }
            cur = scale(cur, scale_res);
            cb(cur, "hidden_scaled", il);
            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);

            cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "ffn_norm", il);
            cur = build_ffn(cur, layer.t("ffn_up"), FusionTensor::absent(), layer.t("ffn_gate"),
                            FusionTensor::absent(), layer.t("ffn_down"), FusionTensor::absent(),
                            FusionFfnAct::kSilu, il);
            cb(cur, "ffn_out", il);
            cur = scale(cur, scale_res);
            cb(cur, "hidden_scaled_ffn", il);
            cur = add(cur, ffn_inp);
            cb(cur, "l_out", il);
            inpL = cur;
        }

        FusionTensor cur = build_norm(inpL, model.output_norm(), FusionTensor::absent(), FusionNormType::kRms, -1);
        cb(cur, "result_norm", -1);
        t_embd = cur;
        cur = scale(cur, 256.0f / static_cast<float>(hp.n_embd));
        cb(cur, "lmhead_scaling", -1);
        cur = build_lora_mm(model.output(), cur);
        cb(cur, "result_output", -1);
        t_logits = cur;
    }
};

} // namespace

void FusionMiniCpm3Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("attention.q_lora_rank", hp.n_lora_q, true);
    ml.get_u32("attention.kv_lora_rank", hp.n_lora_kv, true);

    switch (hp.n_layer()) {
        case 62: set_size_label("4B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionMiniCpm3Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t head_k = hp.n_embd_head_k();
    const int64_t head_v = hp.n_embd_head_v();
    const int64_t rope_dim = hp.n_rot();
    const int64_t nope_dim = head_k - rope_dim;
    const int64_t q_lora = hp.n_lora_q;
    const int64_t kv_lora = hp.n_lora_kv;
    const int64_t n_ff = hp.n_ff;

    if (q_lora <= 0 || kv_lora <= 0 || rope_dim <= 0 || nope_dim < 0) {
        throw std::runtime_error("minicpm3: bad lora/rope dims");
    }

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_q_a_norm", create_tensor(tn("attn_q_a_norm", "weight", i), {q_lora}, kTensorRequired));
        layer.set("attn_kv_a_norm", create_tensor(tn("attn_kv_a_norm", "weight", i), {kv_lora}, kTensorRequired));
        layer.set("wq_a", create_tensor(tn("attn_q_a", "weight", i), {n_embd, q_lora}, kTensorRequired));
        layer.set("wq_b", create_tensor(tn("attn_q_b", "weight", i), {q_lora, n_head * head_k}, kTensorRequired));
        layer.set("wkv_a_mqa", create_tensor(tn("attn_kv_a_mqa", "weight", i), {n_embd, kv_lora + rope_dim},
                                             kTensorRequired));
        layer.set("wkv_b", create_tensor(tn("attn_kv_b", "weight", i), {kv_lora, n_head * (nope_dim + head_v)},
                                         kTensorRequired));
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_head * head_v, n_embd}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
        layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));

        layer.set("rope_long", create_tensor(tn("rope_factors_long", "weight", i), {rope_dim / 2},
                                             kTensorNotRequired | (i != 0 ? kTensorDuplicated : 0)));
        layer.set("rope_short", create_tensor(tn("rope_factors_short", "weight", i), {rope_dim / 2},
                                              kTensorNotRequired | (i != 0 ? kTensorDuplicated : 0)));
    }
}

std::unique_ptr<FusionArchGraphContext> FusionMiniCpm3Model::build_arch_graph(FusionUbatch ubatch,
                                                                             FusionArchCparams cparams) const {
    return std::make_unique<FusionMiniCpm3ModelGraph>(*this, ubatch, cparams);
}

} // namespace quant
