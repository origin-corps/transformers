// deepseek2.cpp - DeepSeek-V2/V3 MLA + MoE decoder arch (W7).
//
// Change notice: ported from pinned upstream src/models/deepseek2.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion
// naming (FusionDeepseek2Model); loaders over FusionArchLoader; graph
// recorded on FusionArchGraphContext IR; MLA attention recorded in
// decompressed form (mathematically identical to upstream absorbed
// form): optional LoRA Q path, compressed KV latent + shared rope key,
// K/V decompressed via combined attn_kv_b or per-head attn_k_b/attn_v_b
// (probed from the manifest), rope on q/k rope slices only, repeated
// rope key; per-layer dense lead then MoE with optional router
// correction bias and plain shared expert; gating defaults to softmax
// (sigmoid on the GLM-4.7-lite shape) when the wire key is absent/0;
// C++20.
//
// Scope note: upstream absorbed-latent KV cache and YaRN attention
// scaling factors are not recorded (kq scale is 1/sqrt(head_k_mla));
// NextN/MTP trailing blocks are not loaded (trunk layers only); fused
// ffn_gate_up_exps files are not accepted (separate gate/up required).

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace quant {
namespace {

class FusionDeepseek2ModelGraph final : public FusionArchGraphContext {
public:
    FusionDeepseek2ModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                              int64_t head_k_mla, int64_t head_v_mla)
        : FusionArchGraphContext(model, ubatch, cparams), head_k_(head_k_mla), head_v_(head_v_mla) { build(); }

private:
    int64_t head_k_;
    int64_t head_v_;

    // Decompress one latent branch per head: weight [in, out_h, n_head]
    // applied head-by-head and stacked to [out_h, n_head, tokens].
    FusionTensor decompress_per_head(const FusionArchLayer& layer, const char* role, FusionTensor latent,
                                     int64_t n_head, int il) {
        const FusionTensor w = layer.t(role);
        const int64_t tokens = latent.ne_dim(1);
        FusionTensor acc = FusionTensor::absent();
        for (int64_t h = 0; h < n_head; ++h) {
            FusionTensor wh = view_2d(w, w.ne_dim(0), w.ne_dim(1), w.nb_dim(1),
                                      h * w.nb_dim(2));
            // wk_b is stored [out, contract, head]; transpose so the
            // mul_mat contract dim (ne0) matches the latent.
            if (wh.ne_dim(0) != latent.ne_dim(0)) {
                wh = transpose(wh);
            }
            FusionTensor part = reshape_3d(mul_mat(wh, latent), w.ne_dim(0), 1, tokens);
            acc = acc.present ? concat(acc, part, 1) : part;
            (void) il;
        }
        return acc;
    }

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_head = hp.n_head();
        const int64_t kv_lora = hp.n_lora_kv;
        const int64_t rope_dim = hp.n_rot();
        const int64_t nope_dim = head_k_ - rope_dim;

        if (head_k_ <= 0 || head_v_ <= 0 || kv_lora <= 0 || rope_dim <= 0 || nope_dim < 1) {
            throw std::runtime_error("deepseek2 graph: bad MLA dims");
        }

        const FusionGatingFunc gating = fusion_gating_from_wire(hp.expert_gating_func);
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head_k_));

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor inp_out_ids = build_inp_out_ids(); // absent in this slice
        (void) inp_out_ids;

        for (int il = 0; il < n_layer; ++il) {
            const auto& layer = model().layer(il);
            FusionTensor inpSA = inpL;

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);
            const int64_t n_tokens = cur.ne_dim(1);

            // Q path (optional LoRA)
            FusionTensor q;
            if (layer.has("wq_a")) {
                q = build_lora_mm(layer.t("wq_a"), cur);
                q = build_norm(q, layer.t("attn_q_a_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
                q = build_lora_mm(layer.t("wq_b"), q);
            } else {
                q = build_lora_mm(layer.t("wq"), cur);
            }
            q = reshape_3d(q, head_k_, n_head, n_tokens);
            cb(q, "q", il);

            // Compressed KV + shared rope key
            FusionTensor kv_full = build_lora_mm(layer.t("wkv_a_mqa"), cur);
            cb(kv_full, "kv_cmpr_pe", il);
            const int64_t kv_row = kv_full.row_size();
            FusionTensor kv_cmpr = view_2d(kv_full, kv_lora, n_tokens, kv_full.nb_dim(1), 0);
            FusionTensor k_pe = view_3d(kv_full, rope_dim, 1, n_tokens, kv_row, kv_full.nb_dim(1),
                                        kv_lora * kv_full.element_size());
            k_pe = build_rope(k_pe, inp_pos, il);
            cb(k_pe, "k_pe", il);
            kv_cmpr = build_norm(kv_cmpr, layer.t("attn_kv_a_norm"), FusionTensor::absent(), FusionNormType::kRms, il);

            FusionTensor k_nope;
            FusionTensor v;
            if (layer.has("wkv_b")) {
                FusionTensor kv = build_lora_mm(layer.t("wkv_b"), kv_cmpr);
                const int64_t kv_head_row = arch_row_size(kv.type, nope_dim + head_v_);
                k_nope = view_3d(kv, nope_dim, n_head, n_tokens, kv_head_row, kv.nb_dim(1), 0);
                v = view_3d(kv, head_v_, n_head, n_tokens, kv_head_row, kv.nb_dim(1),
                            arch_row_size(kv.type, nope_dim));
            } else {
                k_nope = decompress_per_head(layer, "wk_b", kv_cmpr, n_head, il);
                v = decompress_per_head(layer, "wv_b", kv_cmpr, n_head, il);
            }
            v = cont(v);
            cb(v, "v_states", il);

            // Q/K rope slices
            const int64_t q_row = q.row_size();
            FusionTensor q_nope = view_3d(q, nope_dim, n_head, n_tokens, q.row_size(), q.nb_dim(1), 0);
            FusionTensor q_pe = view_3d(q, rope_dim, n_head, n_tokens, q.row_size(), q.nb_dim(1),
                                        nope_dim * q.element_size());
            (void) q_row;
            q_pe = build_rope(q_pe, inp_pos, il);
            FusionTensor q_states = concat(q_nope, q_pe, 0);
            cb(q_states, "q_states", il);

            FusionTensor k_rep = repeat(k_pe, q_pe);
            FusionTensor k_states = concat(k_nope, k_rep, 0);
            cb(k_states, "k_states", il);

            cur = build_attn(layer.t("wo"), FusionTensor::absent(), q_states, k_states, v, kq_scale, il, true);
            cb(cur, "attn_out", il);

            FusionTensor ffn_inp = add(cur, inpSA);
            cb(ffn_inp, "ffn_inp", il);

            FusionTensor ffn_cur = build_norm(ffn_inp, layer.t("ffn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(ffn_cur, "ffn_norm", il);

            if (layer.has("ffn_gate_inp")) {
                FusionTensor moe_out = build_moe_ffn(ffn_cur, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                     layer.t("ffn_gate_exps"), layer.t("ffn_down_exps"),
                                                     layer.t("ffn_exp_probs_b"), hp.n_expert, hp.n_expert_used,
                                                     FusionFfnAct::kSilu, hp.expert_weights_norm, hp.expert_weights_scale,
                                                     gating, il);
                cb(moe_out, "ffn_moe_out", il);
                if (layer.has("ffn_gate_shexp")) {
                    FusionTensor shexp = build_ffn(ffn_cur, layer.t("ffn_up_shexp"), FusionTensor::absent(),
                                                   layer.t("ffn_gate_shexp"), FusionTensor::absent(),
                                                   layer.t("ffn_down_shexp"), FusionTensor::absent(),
                                                   FusionFfnAct::kSilu, il);
                    cb(shexp, "ffn_shexp", il);
                    cur = add(moe_out, shexp);
                    cb(cur, "ffn_out", il);
                } else {
                    cur = moe_out;
                }
            } else {
                cur = build_ffn(ffn_cur, layer.t("ffn_up"), FusionTensor::absent(),
                                layer.t("ffn_gate"), FusionTensor::absent(),
                                layer.t("ffn_down"), FusionTensor::absent(),
                                FusionFfnAct::kSilu, il);
                cb(cur, "ffn_out", il);
            }

            cur = add(cur, ffn_inp);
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

void FusionDeepseek2Model::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    const bool is_lite = (hp.n_layer() == 27 || hp.n_layer() == 26 ||
                          (hp.n_layer() == 48 && hp.n_vocab == 128256));
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_u32("leading_dense_block_count", hp.n_layer_dense_lead, false);
    if (!is_lite) {
        ml.get_u32("attention.q_lora_rank", hp.n_lora_q, true);
    }
    ml.get_u32("attention.kv_lora_rank", hp.n_lora_kv, true);
    ml.get_u32("attention.key_length_mla", head_k_mla_, false);
    ml.get_u32("attention.value_length_mla", head_v_mla_, false);
    if (head_k_mla_ == 0) head_k_mla_ = hp.n_embd_head_k();
    if (head_v_mla_ == 0) head_v_mla_ = hp.n_embd_head_v();
    ml.get_u32("expert_shared_count", hp.n_expert_shared, true);
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    ml.get_bool("expert_weights_norm", hp.expert_weights_norm, false);
    uint32_t wire_gating = 0;
    ml.get_u32("expert_gating_func", wire_gating, false);
    if (wire_gating == 0) {
        // compatibility default for files without the key
        wire_gating = ((hp.n_layer() == 47 || hp.n_layer() == 48) && hp.n_vocab == 154880) ? 2 : 1;
    }
    hp.expert_gating_func = wire_gating; // raw wire code; translated at graph build
    switch (hp.n_layer()) {
        case 27: set_size_label("16B"); break;
        case 47: set_size_label("30B-A3B"); break;
        case 60: set_size_label("236B"); break;
        case 61: set_size_label("671B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionDeepseek2Model::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;

    const int64_t head_k = head_k_mla_ > 0 ? static_cast<int64_t>(head_k_mla_) : hp.n_embd_head_k();
    const int64_t head_v = head_v_mla_ > 0 ? static_cast<int64_t>(head_v_mla_) : hp.n_embd_head_v();
    const int64_t rope_dim = hp.n_rot();
    const int64_t nope_dim = head_k - rope_dim;
    const int64_t q_lora = hp.n_lora_q;
    const int64_t kv_lora = hp.n_lora_kv;

    if (head_k <= 0 || head_v <= 0 || kv_lora <= 0 || rope_dim <= 0 || nope_dim < 1) {
        throw std::runtime_error("deepseek2: bad MLA dims (head/lora/rope)");
    }

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_norm_ = create_tensor(tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = layers_.at(static_cast<size_t>(i));
        const std::string b = "blk." + std::to_string(i) + ".";

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("attn_kv_a_norm", create_tensor(tn("attn_kv_a_norm", "weight", i), {kv_lora}, kTensorRequired));

        if (q_lora > 0) {
            layer.set("attn_q_a_norm", create_tensor(tn("attn_q_a_norm", "weight", i), {q_lora}, kTensorRequired));
            layer.set("wq_a", create_tensor(tn("attn_q_a", "weight", i), {n_embd, q_lora}, kTensorRequired));
            layer.set("wq_b", create_tensor(tn("attn_q_b", "weight", i), {q_lora, n_head * head_k}, kTensorRequired));
        } else {
            layer.set("wq", create_tensor(tn("attn_q", "weight", i), {n_embd, n_head * head_k}, kTensorRequired));
        }

        layer.set("wkv_a_mqa", create_tensor(tn("attn_kv_a_mqa", "weight", i), {n_embd, kv_lora + rope_dim}, kTensorRequired));
        if (manifest_ != nullptr && manifest_->tensors.count(b + "attn_kv_b.weight") != 0) {
            layer.set("wkv_b", create_tensor(b + "attn_kv_b.weight", {kv_lora, n_head * (nope_dim + head_v)}, kTensorRequired));
        } else {
            layer.set("wk_b", create_tensor(tn("attn_k_b", "weight", i), {nope_dim, kv_lora, n_head}, kTensorRequired));
            layer.set("wv_b", create_tensor(tn("attn_v_b", "weight", i), {kv_lora, head_v, n_head}, kTensorRequired));
        }
        layer.set("wo", create_tensor(tn("attn_output", "weight", i), {n_head * head_v, n_embd}, kTensorRequired));

        layer.set("ffn_norm", create_tensor(tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));

        if (static_cast<uint32_t>(i) < hp.n_layer_dense_lead) {
            layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
            layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
        } else {
            if (n_expert == 0) throw std::runtime_error("n_expert must be > 0");
            if (hp.n_expert_used == 0) throw std::runtime_error("n_expert_used must be > 0");

            uint32_t n_ff_exp_u32 = 0;
            const int64_t n_ff_exp = hp.ff_exp_at(static_cast<uint32_t>(i), n_ff_exp_u32)
                                         ? static_cast<int64_t>(n_ff_exp_u32)
                                         : n_ff / hp.n_expert_used;
            const int64_t n_ff_shexp = n_ff_exp * static_cast<int64_t>(hp.n_expert_shared);

            layer.set("ffn_gate_inp", create_tensor(tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_exp_probs_b", create_tensor(tn("exp_probs_b", "bias", i), {n_expert}, kTensorNotRequired));
            layer.set("ffn_gate_exps", create_tensor(tn("ffn_gate_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_down_exps", create_tensor(tn("ffn_down_exps", "weight", i), {n_ff_exp, n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", create_tensor(tn("ffn_up_exps", "weight", i), {n_embd, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_gate_shexp", create_tensor(tn("ffn_gate_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorRequired));
            layer.set("ffn_down_shexp", create_tensor(tn("ffn_down_shexp", "weight", i), {n_ff_shexp, n_embd}, kTensorRequired));
            layer.set("ffn_up_shexp", create_tensor(tn("ffn_up_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorRequired));
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionDeepseek2Model::build_arch_graph(FusionUbatch ubatch,
                                                                               FusionArchCparams cparams) const {
    const int64_t head_k = head_k_mla_ > 0 ? static_cast<int64_t>(head_k_mla_) : hparams_.n_embd_head_k();
    const int64_t head_v = head_v_mla_ > 0 ? static_cast<int64_t>(head_v_mla_) : hparams_.n_embd_head_v();
    return std::make_unique<FusionDeepseek2ModelGraph>(*this, ubatch, cparams, head_k, head_v);
}

} // namespace quant
