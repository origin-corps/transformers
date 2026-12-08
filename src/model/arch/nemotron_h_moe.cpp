// nemotron_h_moe.cpp - Nemotron-H-MoE hybrid decoder (W4).
//
// Change notice: ported from pinned upstream src/models/nemotron-h-moe.cpp (trunk loader/graph reused from nemotron-h.cpp upstream)
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843; shared builder
// src/models/mamba-base.cpp). Changed: Fusion naming
// (FusionNemotronHMoeModel); loaders over FusionArchLoader; graph
// recorded on FusionMambaBase; each layer is exactly one block kind
// (Mamba2 | attention without RoPE | FFN block) probed from the
// manifest tensor table (ssm_in / attn_qkv|attn_q / else FFN), since
// the common loader carries scalar head/ff fields only; FFN blocks are
// sequential ReLU-squared (dense with optional biases, or gate-less
// experts with optional latent down/up, router correction bias folded
// into the precomputed router logits, plus sequential shared expert);
// named per-layer conv/SSM recurrent states
// (nemotronh_conv_N / nemotronh_ssm_N); C++20.
//
// Scope note: upstream MTP draft-head graph is not in this slice; NextN/MTP trailing blocks are not loaded (trunk
// layers only); per-layer expert counts/widths are read from manifest
// tensor dims; the router correction bias also scales expert weights
// here (executor carries a single probs tensor; upstream applies it
// to selection only).

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace quant {
namespace {

constexpr int kBlockMamba2 = 0;
constexpr int kBlockAttention = 1;
constexpr int kBlockFfn = 2;

class FusionNemotronHMoeModelGraph final : public FusionMambaBase {
public:
    FusionNemotronHMoeModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams,
                              const std::vector<int>& block_kind)
        : FusionMambaBase(model, ubatch, cparams), block_kind_(block_kind) { build(); }

private:
    const std::vector<int>& block_kind_;

    int kind_at(int il) const {
        return il < static_cast<int>(block_kind_.size()) ? block_kind_[static_cast<size_t>(il)] : kBlockFfn;
    }

    void build() {
        const auto& hp = model().hparams();
        const int64_t n_layer = hp.n_layer();
        const int64_t n_embd_head = hp.n_embd_head_v();
        const int64_t n_head = hp.n_head();
        const int64_t n_head_kv = hp.n_head_kv(0);
        const int64_t n_seqs = ubatch_.n_seqs;
        const int64_t d_conv = hp.ssm_d_conv;
        const int64_t d_inner = hp.ssm_d_inner;
        const int64_t d_state = hp.ssm_d_state;
        const int64_t n_group = hp.ssm_n_group;
        const int64_t conv_dim = d_inner + 2 * n_group * d_state;
        const int64_t conv_len = d_conv > 0 ? d_conv - 1 : 0;
        const int64_t conv_size = conv_len * conv_dim;
        const int64_t ssm_size = d_state * d_inner;

        if (n_embd_head != static_cast<int64_t>(hp.n_embd_head_k())) {
            throw std::runtime_error("nemotronhmoe graph: head k/v mismatch");
        }

        FusionRecurrentState st;
        st.head = 0;
        st.size = 1;
        st.r_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());
        st.s_layers.assign(static_cast<size_t>(n_layer), FusionTensor::absent());

        FusionGraphInputRs inp;
        inp.mctx = &st;

        FusionTensor inpL = build_inp_embd(model().tok_embd());
        FusionTensor inp_out_ids = build_inp_out_ids(); // absent in this slice
        (void) inp_out_ids;

        const float kq_scale = hp.f_attention_scale == 0.0f
                                   ? 1.0f / std::sqrt(static_cast<float>(n_embd_head))
                                   : hp.f_attention_scale;

        for (int il = 0; il < n_layer; ++il) {
            const auto& layer = model().layer(il);
            FusionTensor inpSA = inpL;

            FusionTensor cur = build_norm(inpL, layer.t("attn_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            cb(cur, "attn_norm", il);

            const int kind = kind_at(il);
            if (kind == kBlockMamba2) {
                FusionTensor conv_state = input_tensor("nemotronhmoe_conv_" + std::to_string(il),
                                                       conv_size * n_seqs > 0 ? conv_size * n_seqs : conv_size);
                FusionTensor ssm_state = input_tensor("nemotronhmoe_ssm_" + std::to_string(il),
                                                      ssm_size * n_seqs > 0 ? ssm_size * n_seqs : ssm_size);
                st.r_layers[static_cast<size_t>(il)] = conv_state;
                st.s_layers[static_cast<size_t>(il)] = ssm_state;
                cur = build_mamba2_layer(&inp, cur, ubatch_, il);
            } else if (kind == kBlockAttention) {
                // Attention without RoPE
                auto qkv = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);
                cb(qkv.q, "Qcur", il);
                cb(qkv.k, "Kcur", il);
                cb(qkv.v, "Vcur", il);
                cur = build_attn(layer.t("wo"), layer.t("wo_b"), qkv.q, qkv.k, qkv.v, kq_scale, il, true);
                cb(cur, "attn_out", il);
            } else {
                // FFN block: dense sequential, or gate-less MoE + shared
                if (!layer.has("ffn_gate_inp")) {
                    cur = build_ffn(cur, layer.t("ffn_up"), layer.t("ffn_up_b"),
                                    FusionTensor::absent(), FusionTensor::absent(),
                                    layer.t("ffn_down"), layer.t("ffn_down_b"),
                                    FusionFfnAct::kReluSqr, il);
                    cb(cur, "ffn_out", il);
                } else {
                    FusionTensor inp_latent = cur;
                    if (layer.has("ffn_latent_down")) {
                        inp_latent = mul_mat(layer.t("ffn_latent_down"), cur);
                    }
                    FusionTensor router_logits = mul_mat(layer.t("ffn_gate_inp"), cur);
                    cb(router_logits, "ffn_moe_logits", il);
                    if (layer.has("ffn_exp_probs_b")) {
                        router_logits = add(router_logits, layer.t("ffn_exp_probs_b"));
                    }
                    const int64_t n_expert_i = layer.t("ffn_up_exps").ne_dim(2);
                    FusionTensor moe_out = build_moe_ffn(inp_latent, layer.t("ffn_gate_inp"), layer.t("ffn_up_exps"),
                                                         FusionTensor::absent(), layer.t("ffn_down_exps"),
                                                         FusionTensor::absent(), n_expert_i, hp.n_expert_used,
                                                         FusionFfnAct::kReluSqr, hp.expert_weights_norm,
                                                         hp.expert_weights_scale, FusionGatingFunc::kSigmoid, il,
                                                         FusionTensor::absent(), FusionTensor::absent(),
                                                         FusionTensor::absent(), router_logits);
                    cb(moe_out, "ffn_moe_out", il);
                    if (layer.has("ffn_latent_up")) {
                        moe_out = mul_mat(layer.t("ffn_latent_up"), moe_out);
                    }
                    if (layer.has("ffn_up_shexp")) {
                        FusionTensor shexp = build_ffn(cur, layer.t("ffn_up_shexp"), FusionTensor::absent(),
                                                       FusionTensor::absent(), FusionTensor::absent(),
                                                       layer.t("ffn_down_shexp"), FusionTensor::absent(),
                                                       FusionFfnAct::kReluSqr, il);
                        cb(shexp, "ffn_shexp", il);
                        cur = add(moe_out, shexp);
                        cb(cur, "ffn_out", il);
                    } else {
                        cur = moe_out;
                    }
                }
            }

            cur = add(cur, inpSA);
            cb(cur, "nemotron_h_block_out", il);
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

void FusionNemotronHMoeModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_epsilon", hp.f_norm_eps, true);
    if (!ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, false)) {
        hp.f_norm_rms_eps = hp.f_norm_eps;
    }
    ml.get_u32("expert_shared_count", hp.n_expert_shared, false);
    ml.get_bool("expert_weights_norm", hp.expert_weights_norm, false);
    ml.get_f32("expert_weights_scale", hp.expert_weights_scale, false);
    ml.get_u32("moe_latent_size", moe_latent_size_, false);
    set_size_label("unknown");

    // Probe block kinds from the manifest tensor table.
    block_kind_.assign(hp.n_layer(), kBlockFfn);
    if (manifest_ != nullptr) {
        for (uint32_t i = 0; i < hp.n_layer(); ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            if (manifest_->tensors.count(b + "ssm_in.weight") != 0) {
                block_kind_[i] = kBlockMamba2;
            } else if (manifest_->tensors.count(b + "attn_qkv.weight") != 0 ||
                       manifest_->tensors.count(b + "attn_q.weight") != 0) {
                block_kind_[i] = kBlockAttention;
            } else {
                block_kind_[i] = kBlockFfn;
            }
        }
    }
}

void FusionNemotronHMoeModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_embd_head_k = hp.n_embd_head_k();

    const int64_t d_conv = hp.ssm_d_conv;
    const int64_t d_inner = hp.ssm_d_inner;
    const int64_t d_state = hp.ssm_d_state;
    const int64_t n_ssm_head = hp.ssm_dt_rank;
    const int64_t n_group = hp.ssm_n_group;
    const int64_t conv_dim = d_inner + 2 * n_group * d_state;
    const int64_t d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_ssm_head;
    const int64_t moe_n_embd = moe_latent_size_ > 0 ? static_cast<int64_t>(moe_latent_size_) : n_embd;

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
        const int kind = i < static_cast<int>(block_kind_.size()) ? block_kind_[static_cast<size_t>(i)] : kBlockFfn;

        layer.set("attn_norm", create_tensor(tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));

        if (kind == kBlockMamba2) {
            if (d_conv == 0 || d_inner == 0 || d_state == 0 || n_ssm_head == 0 || n_group == 0) {
                throw std::runtime_error("nemotron_h_moe: ssm.conv_kernel/inner_size/state_size/time_step_rank/group_count must be > 0");
            }
            layer.set("ssm_in", create_tensor(b + "ssm_in.weight", {n_embd, d_in_proj}, kTensorRequired));
            layer.set("ssm_conv1d", create_tensor(b + "ssm_conv1d.weight", {d_conv, conv_dim}, kTensorRequired));
            layer.set("ssm_conv1d_b", create_tensor(b + "ssm_conv1d.bias", {conv_dim}, kTensorNotRequired));
            layer.set("ssm_dt_b", create_tensor(b + "ssm_dt.bias", {n_ssm_head}, kTensorRequired));
            layer.set("ssm_a", create_tensor(b + "ssm_a", {1, n_ssm_head}, kTensorRequired));
            layer.set("ssm_d", create_tensor(b + "ssm_d", {1, n_ssm_head}, kTensorRequired));
            layer.set("ssm_norm", create_tensor(b + "ssm_norm.weight", {d_inner / n_group, n_group}, kTensorRequired));
            layer.set("ssm_out", create_tensor(b + "ssm_out.weight", {d_inner, n_embd}, kTensorRequired));
        } else if (kind == kBlockAttention) {
            create_qkv_tensors(layer, i, n_embd, n_embd_head_k * n_head,
                               static_cast<int64_t>(hp.n_embd_k_gqa(static_cast<uint32_t>(i))),
                               static_cast<int64_t>(hp.n_embd_v_gqa(static_cast<uint32_t>(i))), kTensorRequired);
            layer.set("wo", create_tensor(b + "attn_output.weight", {n_embd_head_k * n_head, n_embd}, kTensorRequired));
            layer.set("wo_b", create_tensor(b + "attn_output.bias", {n_embd}, kTensorNotRequired));
        } else {
            // FFN block: MoE when a router tensor exists, else dense sequential
            layer.set("ffn_gate_inp", create_tensor(b + "ffn_gate_inp.weight",
                                                    {n_embd, manifest_dim(b + "ffn_gate_inp.weight", 1, hp.n_expert)},
                                                    kTensorNotRequired));
            if (layer.has("ffn_gate_inp")) {
                const int64_t n_expert_i = manifest_dim(b + "ffn_gate_inp.weight", 1, hp.n_expert);
                const int64_t n_ff_exp_i = manifest_dim(b + "ffn_up_exps.weight", 1,
                                                        hp.n_ff != 0 && hp.n_expert_used != 0
                                                            ? static_cast<int64_t>(hp.n_ff) / hp.n_expert_used
                                                            : static_cast<int64_t>(hp.n_ff));
                if (n_expert_i <= 0) throw std::runtime_error("nemotron_h_moe: MoE layer expert count must be > 0");
                if (hp.n_expert_used == 0) throw std::runtime_error("nemotron_h_moe: n_expert_used must be > 0 for MoE layers");
                layer.set("ffn_exp_probs_b", create_tensor(b + "exp_probs_b.bias", {n_expert_i}, kTensorRequired));
                layer.set("ffn_latent_down", create_tensor(b + "ffn_latent_down.weight", {n_embd, moe_n_embd}, kTensorNotRequired));
                layer.set("ffn_latent_up", create_tensor(b + "ffn_latent_up.weight", {moe_n_embd, n_embd}, kTensorNotRequired));
                layer.set("ffn_up_exps", create_tensor(b + "ffn_up_exps.weight", {moe_n_embd, n_ff_exp_i, n_expert_i}, kTensorRequired));
                layer.set("ffn_down_exps", create_tensor(b + "ffn_down_exps.weight", {n_ff_exp_i, moe_n_embd, n_expert_i}, kTensorRequired));
                if (hp.n_ff_shexp > 0) {
                    layer.set("ffn_up_shexp", create_tensor(b + "ffn_up_shexp.weight", {n_embd, hp.n_ff_shexp}, kTensorRequired));
                    layer.set("ffn_down_shexp", create_tensor(b + "ffn_down_shexp.weight", {hp.n_ff_shexp, n_embd}, kTensorRequired));
                }
            } else {
                const int64_t n_ff_i = manifest_dim(b + "ffn_up.weight", 1, hp.n_ff);
                layer.set("ffn_down", create_tensor(b + "ffn_down.weight", {n_ff_i, n_embd}, kTensorRequired));
                layer.set("ffn_up", create_tensor(b + "ffn_up.weight", {n_embd, n_ff_i}, kTensorRequired));
                layer.set("ffn_down_b", create_tensor(b + "ffn_down.bias", {n_embd}, kTensorNotRequired));
                layer.set("ffn_up_b", create_tensor(b + "ffn_up.bias", {n_ff_i}, kTensorNotRequired));
            }
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionNemotronHMoeModel::build_arch_graph(FusionUbatch ubatch,
                                                                               FusionArchCparams cparams) const {
    return std::make_unique<FusionNemotronHMoeModelGraph>(*this, ubatch, cparams, block_kind_);
}

} // namespace quant
