#pragma once

// arch_models.h - concrete architecture models and W1 graph-builder bases.
//
// Change notice: declarations ported from pinned upstream
// src/models/models.h (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843).
// Changed: upstream graph/model types replaced by FusionArchGraphContext /
// FusionArchModelBase; Fusion* naming; tensor roles are Fusion strings
// resolved through FusionArchLayer; native C++20.

#include <quant/arch_model.h>

#include <stdexcept>
#include <utility>

namespace quant {

// ---------------- W1 graph-builder bases ----------------

class FusionMambaBase : public FusionArchGraphContext {
public:
    explicit FusionMambaBase(const FusionArchModelBase& model, FusionUbatch ubatch = {}, FusionArchCparams cparams = {})
        : FusionArchGraphContext(model, ubatch, cparams) {}

    FusionTensor build_mamba_layer(FusionGraphInputRs* inp, FusionTensor cur, const FusionUbatch& ubatch, int il);
    FusionTensor build_mamba2_layer(FusionGraphInputRs* inp, FusionTensor cur, const FusionUbatch& ubatch, int il) const;
};

class FusionDeltaNetBase : public FusionArchGraphContext {
public:
    explicit FusionDeltaNetBase(const FusionArchModelBase& model, FusionUbatch ubatch = {}, FusionArchCparams cparams = {})
        : FusionArchGraphContext(model, ubatch, cparams) {}

    std::pair<FusionTensor, FusionTensor> build_delta_net(FusionTensor q, FusionTensor k, FusionTensor v,
                                                          FusionTensor g, FusionTensor b, FusionTensor s);
    FusionTensor build_conv_state(FusionGraphInputRs* inp, FusionTensor conv_states_all, FusionTensor qkv_mixed,
                                  int64_t conv_kernel_size, int64_t conv_channels, int il);
    FusionTensor build_kda_conv1d(FusionGraphInputRs* inp, FusionTensor conv_states_all, FusionTensor conv_states_seq,
                                  int64_t qkv, FusionTensor x_proj, FusionTensor conv_w,
                                  int64_t d_conv, int64_t head_dim, int64_t n_heads,
                                  int64_t n_seq_tokens, int64_t n_seqs, int il);
    FusionTensor build_conv_state_replay(FusionGraphInputRs* inp, FusionTensor conv_states_all, FusionTensor x,
                                         int64_t n_conv, int64_t channels, int il,
                                         FusionTensor hist_rows = FusionTensor::absent(), int64_t blk = 0);
    FusionTensor build_recurrent_attn_replay(FusionGraphInputRs* inp, FusionTensor ssm_states_all,
                                             FusionTensor q, FusionTensor k, FusionTensor v,
                                             FusionTensor g, FusionTensor b, FusionTensor s, int il);
    FusionTensor build_recurrent_attn(FusionGraphInputRs* inp, FusionTensor ssm_states_all,
                                      FusionTensor q, FusionTensor k, FusionTensor v,
                                      FusionTensor g, FusionTensor b, FusionTensor s, int il);
};

class FusionLfmBase : public FusionArchGraphContext {
public:
    explicit FusionLfmBase(const FusionArchModelBase& model, FusionUbatch ubatch = {}, FusionArchCparams cparams = {})
        : FusionArchGraphContext(model, ubatch, cparams) {}

    FusionTensor build_lfm_shortconv(const FusionRecurrentState* mctx_recr, FusionGraphInputRs* inp_recr,
                                     FusionTensor cur, int il);
    FusionTensor build_lfm_shortconv(FusionTensor cur, int il);
    FusionTensor build_lfm_dense_ffn(FusionTensor cur, int il);
    FusionTensor build_lfm_moe_ffn(FusionTensor cur, int il);
};

class FusionRwkv6Base : public FusionArchGraphContext {
public:
    explicit FusionRwkv6Base(const FusionArchModelBase& model, FusionUbatch ubatch = {}, FusionArchCparams cparams = {})
        : FusionArchGraphContext(model, ubatch, cparams) {}

    FusionTensor build_rwkv6_channel_mix(const FusionArchLayer& layer, FusionTensor cur, FusionTensor x_prev,
                                         QuantArch arch) const;
    FusionTensor build_rwkv6_time_mix(FusionGraphInputRs* inp, FusionTensor cur, FusionTensor x_prev,
                                      const FusionUbatch& ubatch, int il) const;
};

class FusionRwkv7Base : public FusionArchGraphContext {
public:
    explicit FusionRwkv7Base(const FusionArchModelBase& model, FusionUbatch ubatch = {}, FusionArchCparams cparams = {})
        : FusionArchGraphContext(model, ubatch, cparams) {}

    FusionTensor build_rwkv7_channel_mix(const FusionArchLayer& layer, FusionTensor cur, FusionTensor x_prev,
                                         QuantArch arch) const;
    FusionTensor build_rwkv7_time_mix(FusionGraphInputRs* inp, FusionTensor cur, FusionTensor x_prev,
                                      FusionTensor& first_layer_value, const FusionUbatch& ubatch, int il) const;
};

// ---------------- W3 shared dense/MoE backbone ----------------
//
// One parameterized pre/post-norm decoder backbone for the arch cluster
// whose graphs differ only in norm placement, Q/K norm placement, FFN
// activation/branching, MoE gating and shared-expert style. Per-arch
// loaders stay in each arch file; graph construction lives here so the
// cluster is verified once and reused (W1 base pattern).

// Map a file-metadata expert gating code (0 none, 1 softmax, 2 sigmoid,
// 3 softmax-over-selected-weights) to the Fusion gating enum. Throws on
// codes this slice cannot record (no silent fallback).
FusionGatingFunc fusion_gating_from_wire(uint32_t wire_code);

struct FusionDenseArchOptions {
    // Norm kind for every backbone norm (RMS default; the sequential-GELU
    // cluster norms are mean/variance norms). Q/K norm placement varies.
    enum class QkNorm : int32_t { kNone = 0, kPerHeadBeforeRope, kFullBeforeReshape, kPerHeadAfterRope };

    FusionFfnAct ffn_act = FusionFfnAct::kSilu;
    FusionFfnAct moe_act = FusionFfnAct::kSilu;
    FusionGatingFunc gating = FusionGatingFunc::kSoftmax;
    QkNorm qk_norm = QkNorm::kNone;
    // kFullBeforeReshape only: skip the Q/K norm when the layer carries no
    // such tensor (optional-norm archs). Default false keeps the norm node.
    bool qk_norm_only_if_present = false;
    // Sequential FFN: divide the activated up projection by the layer's
    // ffn_act scales before the down projection (when present).
    bool ffn_act_scales = false;
    // Shared expert branch applied alongside the routed experts.
    enum class SharedExpert : int32_t { kNone = 0, kPlain, kSigmoidGate };
    SharedExpert shared_expert = SharedExpert::kNone;
    bool moe_norm_w = true;
    // Wave-7 (w4b) additive extension, default 1 (unchanged): scale the
    // (routed + shared) MoE output sum when a plain shared expert ran.
    float moe_shared_sum_scale = 1.0f;
    bool use_hp_attn_scale = false; // f_attention_scale wins over 1/sqrt(head)
    bool pre_attn_norm = true;
    bool post_attn_norm = false;
    bool pre_ffn_norm = true;
    bool post_ffn_norm = false;
    bool seq_ffn = false;        // dense FFN has no gate branch (act on up)
    bool parallel_ffn = false;   // FFN reads the attn-normed input; outputs sum
    uint32_t no_rope_layer_step = 0; // skip rope when (il+1) % step == 0
    // Sliding-window attention per-layer windows come from hparams
    // (n_swa + is_swa_impl). Attn logit soft-capping / ALiBi read hparams.
    bool attn_alibi = false;      // pass hparams.f_max_alibi_bias to attention
    bool rope_swa_base_from_hp = false; // SWA layers use rope_freq_base_train_swa
    // Layer-norm cluster extensions (defaults keep the RMS cluster graphs
    // byte-identical: no bias adds, no extra norm branch, no Q scaling).
    FusionNormType norm_type = FusionNormType::kRms;
    bool norm_bias = false;       // pass the *_b norm tensors to build_norm
    bool second_attn_norm = false; // attn reads attn_norm_2 when the layer has one
    // Source of the parallel-FFN input (only consulted when parallel_ffn):
    // the attention input, the first attn norm (for second-norm archs), or
    // the FFN norm applied to the residual stream.
    enum class ParallelFfnInput : int32_t { kAttnNormed = 0, kFirstAttnNorm, kFfnNormOnInput };
    ParallelFfnInput parallel_ffn_input = ParallelFfnInput::kAttnNormed;
    bool scale_q_before_attn = false; // scale Q by 1/sqrt(head) and use attn scale 1
    bool tok_embd_norm = false;  // norm the embedding output before layer 0
    bool output_bias = false;    // add the output bias after the lm_head matmul
    // Wave-5 extensions (defaults keep earlier cluster graphs unchanged):
    bool router_probs_on_input = false; // router scores from the layer input, not the FFN input
    bool attn_sinks = false;            // pass the per-layer sink logits to build_attn
    bool expert_biases = false;         // pass gate/up/down expert bias tensors to build_moe_ffn
    bool logit_scale_is_multiplier = false; // backbone divides by the scale unless set
    bool learned_pos_embd = false;      // add gathered learned position rows to the embedding
    bool seq_swiglu_split = false;      // sequential FFN up tensor packs gate+up halves
    // Wave-6 (w4b) additive extension, default off: per-head Q/K norms are
    // applied only when the layer actually carries the norm tensors
    // (variants where they are optional; default keeps graphs unchanged).
    bool qk_norm_optional = false;
    // Wave-6 (w4b) additive extension, default on: record attention as
    // cache-backed (kAttn) vs stateless (kAttnNoCache) for diffusion
    // archs whose attention has no KV cache.
    bool attn_use_cache = true;
    // Post-rope Q/K norms only on rope layers (default: every layer).
    bool qk_norm_rope_layers_only = false;
    // Attention temperature scaling only on no-rope layers (default: all).
    bool attn_temp_no_rope_layers_only = false;
    // Wave-6 additive extensions, default off: per-head sigmoid attention
    // gate applied to the attention core before the output projection
    // (gate tensor role wqkv_gate, input = the attention-normed tensor).
    bool attn_gate = false;
    // Add mul(embedding_skip, layer_output_scale) after each block's
    // residual sum, where embedding_skip is the (normed) embedding output.
    bool embd_skip_scale = false;
    // Weight-looping decoders: apply the output norm to the residual stream
    // every loop_period layers (except after the last layer), unless the
    // hyperparams skip the loop-final norm. 0 = off.
    uint32_t loop_period = 0;
};

class FusionDenseBackboneGraph final : public FusionArchGraphContext {
public:
    FusionDenseBackboneGraph(const FusionArchModelBase& model, FusionUbatch ubatch,
                             FusionArchCparams cparams, const FusionDenseArchOptions& options);
};

// ---------------- W2 direct-graph archs ----------------

class FusionDenseArchModelOne final : public FusionArchModelBase {
public:
    FusionDenseArchModelOne() : FusionArchModelBase(QuantArch::Llama) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionQwenModel final : public FusionArchModelBase {
public:
    FusionQwenModel() : FusionArchModelBase(QuantArch::Qwen) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionQwen2Model final : public FusionArchModelBase {
public:
    FusionQwen2Model() : FusionArchModelBase(QuantArch::Qwen2) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

// ---------------- W3 archs on the shared backbone ----------------

class FusionBaichuanModel final : public FusionArchModelBase {
public:
    FusionBaichuanModel() : FusionArchModelBase(QuantArch::Baichuan) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionExaoneModel final : public FusionArchModelBase {
public:
    FusionExaoneModel() : FusionArchModelBase(QuantArch::Exaone) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionExaone4Model final : public FusionArchModelBase {
public:
    FusionExaone4Model() : FusionArchModelBase(QuantArch::Exaone4) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionInternlm2Model final : public FusionArchModelBase {
public:
    FusionInternlm2Model() : FusionArchModelBase(QuantArch::Internlm2) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionSmolLm3Model final : public FusionArchModelBase {
public:
    FusionSmolLm3Model() : FusionArchModelBase(QuantArch::Smollm3) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionArceeModel final : public FusionArchModelBase {
public:
    FusionArceeModel() : FusionArchModelBase(QuantArch::Arcee) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionQwen2MoeModel final : public FusionArchModelBase {
public:
    FusionQwen2MoeModel() : FusionArchModelBase(QuantArch::Qwen2moe) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionQwen3MoeModel final : public FusionArchModelBase {
public:
    FusionQwen3MoeModel() : FusionArchModelBase(QuantArch::Qwen3moe) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionGraniteModel final : public FusionArchModelBase {
public:
    FusionGraniteModel() : FusionArchModelBase(QuantArch::Granite) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionGraniteSwaModel final : public FusionArchModelBase {
public:
    FusionGraniteSwaModel() : FusionArchModelBase(QuantArch::GraniteSwa) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionGraniteMoeModel final : public FusionArchModelBase {
public:
    FusionGraniteMoeModel() : FusionArchModelBase(QuantArch::GraniteMoe) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionMiniCpmModel final : public FusionArchModelBase {
public:
    FusionMiniCpmModel() : FusionArchModelBase(QuantArch::Minicpm) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionOlmoModel final : public FusionArchModelBase {
public:
    FusionOlmoModel() : FusionArchModelBase(QuantArch::Olmo) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionOlmo2Model final : public FusionArchModelBase {
public:
    FusionOlmo2Model() : FusionArchModelBase(QuantArch::Olmo2) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionOlmoeModel final : public FusionArchModelBase {
public:
    FusionOlmoeModel() : FusionArchModelBase(QuantArch::Olmoe) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionXverseModel final : public FusionArchModelBase {
public:
    FusionXverseModel() : FusionArchModelBase(QuantArch::Xverse) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionSeedOssModel final : public FusionArchModelBase {
public:
    FusionSeedOssModel() : FusionArchModelBase(QuantArch::SeedOss) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionPlamoModel final : public FusionArchModelBase {
public:
    FusionPlamoModel() : FusionArchModelBase(QuantArch::Plamo) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionPlamo3Model final : public FusionArchModelBase {
public:
    FusionPlamo3Model() : FusionArchModelBase(QuantArch::Plamo3) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionBailingMoeModel final : public FusionArchModelBase {
public:
    FusionBailingMoeModel() : FusionArchModelBase(QuantArch::Bailingmoe) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionQwen3Model final : public FusionArchModelBase {
public:
    FusionQwen3Model() : FusionArchModelBase(QuantArch::Qwen3) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

// ---------------- W4 sequential-GELU / layer-norm cluster ----------------
//
// Archs whose graphs use mean/variance norms with bias tensors and a
// sequential (ungated) GELU FFN, plus the gated layer-norm sibling.
// All record on the shared backbone with the options above.

class FusionCodeshellModel final : public FusionArchModelBase {
public:
    FusionCodeshellModel() : FusionArchModelBase(QuantArch::Codeshell) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionFalconModel final : public FusionArchModelBase {
public:
    FusionFalconModel() : FusionArchModelBase(QuantArch::Falcon) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionGptneoxModel final : public FusionArchModelBase {
public:
    FusionGptneoxModel() : FusionArchModelBase(QuantArch::Gptneox) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionStarcoder2Model final : public FusionArchModelBase {
public:
    FusionStarcoder2Model() : FusionArchModelBase(QuantArch::Starcoder2) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionBloomModel final : public FusionArchModelBase {
public:
    FusionBloomModel() : FusionArchModelBase(QuantArch::Bloom) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionPhi2Model final : public FusionArchModelBase {
public:
    FusionPhi2Model() : FusionArchModelBase(QuantArch::Phi2) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionOrionModel final : public FusionArchModelBase {
public:
    FusionOrionModel() : FusionArchModelBase(QuantArch::Orion) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

// ---------------- W5 archs on the shared backbone ----------------
//
// Wave-5 cluster: router-probs-on-input and expert-bias/sink MoE archs
// plus the next dense/MoE families that fit the landed backbone options
// (parallel layer-norm, Q/K norm placement, mixed dense-lead MoE).

class FusionSmallThinkerModel final : public FusionArchModelBase {
public:
    FusionSmallThinkerModel() : FusionArchModelBase(QuantArch::Smallthinker) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionOpenaiMoeModel final : public FusionArchModelBase {
public:
    FusionOpenaiMoeModel() : FusionArchModelBase(QuantArch::OpenaiMoe) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionCohere2Model final : public FusionArchModelBase {
public:
    FusionCohere2Model() : FusionArchModelBase(QuantArch::Cohere2) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionCommandRModel final : public FusionArchModelBase {
public:
    FusionCommandRModel() : FusionArchModelBase(QuantArch::CommandR) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionStableLmModel final : public FusionArchModelBase {
public:
    FusionStableLmModel() : FusionArchModelBase(QuantArch::Stablelm) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionMaincoderModel final : public FusionArchModelBase {
public:
    FusionMaincoderModel() : FusionArchModelBase(QuantArch::Maincoder) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionOpenelmModel final : public FusionArchModelBase {
public:
    FusionOpenelmModel() : FusionArchModelBase(QuantArch::Openelm) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionGemmaModel final : public FusionArchModelBase {
public:
    FusionGemmaModel() : FusionArchModelBase(QuantArch::Gemma) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionGemma2Model final : public FusionArchModelBase {
public:
    FusionGemma2Model() : FusionArchModelBase(QuantArch::Gemma2) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionGemma3Model final : public FusionArchModelBase {
public:
    FusionGemma3Model() : FusionArchModelBase(QuantArch::Gemma3) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionRefactModel final : public FusionArchModelBase {
public:
    FusionRefactModel() : FusionArchModelBase(QuantArch::Refact) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionMptModel final : public FusionArchModelBase {
public:
    FusionMptModel() : FusionArchModelBase(QuantArch::Mpt) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionApertusModel final : public FusionArchModelBase {
public:
    FusionApertusModel() : FusionArchModelBase(QuantArch::Apertus) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionSpark25Model final : public FusionArchModelBase {
public:
    FusionSpark25Model() : FusionArchModelBase(QuantArch::Spark25) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionTalkieModel final : public FusionArchModelBase {
public:
    FusionTalkieModel() : FusionArchModelBase(QuantArch::Talkie) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionNanbeigeModel final : public FusionArchModelBase {
public:
    FusionNanbeigeModel() : FusionArchModelBase(QuantArch::Nanbeige) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionDeciModel final : public FusionArchModelBase {
public:
    FusionDeciModel() : FusionArchModelBase(QuantArch::Deci) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionMiniCpm3Model final : public FusionArchModelBase {
public:
    FusionMiniCpm3Model() : FusionArchModelBase(QuantArch::Minicpm3) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionPlamo2Model final : public FusionArchModelBase {
public:
    FusionPlamo2Model() : FusionArchModelBase(QuantArch::Plamo2) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    std::vector<bool> recurrent_; // per-layer Mamba (true) vs attention (false)
};

class FusionLlama4Model final : public FusionArchModelBase {
public:
    FusionLlama4Model() : FusionArchModelBase(QuantArch::Llama4) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionGrokModel final : public FusionArchModelBase {
public:
    FusionGrokModel() : FusionArchModelBase(QuantArch::Grok) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionEagle3Model final : public FusionArchModelBase {
public:
    FusionEagle3Model() : FusionArchModelBase(QuantArch::Eagle3) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
    const FusionTensor& fc() const { return fc_; }
    const FusionTensor& output_norm_enc() const { return output_norm_enc_; }
    int64_t n_embd_inp_enc() const { return n_embd_inp_enc_; }
    bool norm_before_residual() const { return norm_before_residual_; }
    bool norm_before_fc() const { return norm_before_fc_; }

private:
    FusionTensor fc_;              // target-feature fusion projection ("fc.weight")
    FusionTensor output_norm_enc_; // optional pre-fc norm ("enc.output_norm")
    int64_t n_embd_inp_enc_ = 0;   // 3 * target_hidden_size
    std::vector<uint32_t> target_layer_ids_;
    bool norm_before_residual_ = false;
    bool norm_before_fc_ = false;
};

class FusionRaon1MiniModel final : public FusionArchModelBase {
public:
    FusionRaon1MiniModel() : FusionArchModelBase(QuantArch::Raon1Mini) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
    bool is_recr(uint32_t il) const { return il < is_recr_.size() && is_recr_.at(il); }
    int64_t head_k_mla() const { return head_k_mla_; }
    int64_t head_v_mla() const { return head_v_mla_; }

private:
    std::vector<bool> is_recr_; // per-layer RDA (true) vs MLA (false)
    uint32_t head_k_mla_ = 0;
    uint32_t head_v_mla_ = 0;
};

class FusionLimiteModel final : public FusionArchModelBase {
public:
    FusionLimiteModel() : FusionArchModelBase(QuantArch::Limite) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
    const FusionTensor& value_embd() const { return value_embd_; }

private:
    FusionTensor value_embd_; // model-level per-token value embeddings ("value_embd")
};

class FusionHyV4Model final : public FusionArchModelBase {
public:
    FusionHyV4Model() : FusionArchModelBase(QuantArch::HyV4) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    uint32_t head_k_mla_ = 0;
    uint32_t head_v_mla_ = 0;
    uint32_t indexer_n_head_ = 0;
    uint32_t indexer_head_size_ = 0;
    uint32_t indexer_top_k_ = 0;
    std::vector<bool> indexer_full_;
};

// HyV4Flash: HyV4 iHC trunk plus sandwich norms, SWA/sparse layer
// mix over one MLA geometry, latent routed experts, and an optional
// Engram/PLE hash module. Trunk recorded in full; indexer selection
// and Engram hash lookup are recorded-node no-ops (see
// hy_v4_flash.cpp scope note). NextN/MTP excluded.
class FusionHyV4FlashModel final : public FusionArchModelBase {
public:
    FusionHyV4FlashModel() : FusionArchModelBase(QuantArch::HyV4Flash) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    uint32_t head_k_mla_ = 0;
    uint32_t head_v_mla_ = 0;
    uint32_t indexer_n_head_ = 0;
    uint32_t indexer_head_size_ = 0;
    uint32_t indexer_top_k_ = 0;
    uint32_t indexer_kpool_ = 0;
    bool indexer_kpool_select_tail_ = false;
    std::vector<bool> indexer_full_;
    std::vector<int> engram_layers_;
};

class FusionHyV3Model final : public FusionArchModelBase {
public:
    FusionHyV3Model() : FusionArchModelBase(QuantArch::HyV3) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionDomynEdgeModel final : public FusionArchModelBase {
public:
    FusionDomynEdgeModel() : FusionArchModelBase(QuantArch::DomynEdge) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionRicursiveModel final : public FusionArchModelBase {
public:
    FusionRicursiveModel() : FusionArchModelBase(QuantArch::Ricursive) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionLladaModel final : public FusionArchModelBase {
public:
    FusionLladaModel() : FusionArchModelBase(QuantArch::Llada) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionBitnetModel final : public FusionArchModelBase {
public:
    FusionBitnetModel() : FusionArchModelBase(QuantArch::Bitnet) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionArcticModel final : public FusionArchModelBase {
public:
    FusionArcticModel() : FusionArchModelBase(QuantArch::Arctic) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionChatglmModel final : public FusionArchModelBase {
public:
    FusionChatglmModel() : FusionArchModelBase(QuantArch::Chatglm) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionGlm4Model final : public FusionArchModelBase {
public:
    FusionGlm4Model() : FusionArchModelBase(QuantArch::Glm4) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionMistral3Model final : public FusionArchModelBase {
public:
    FusionMistral3Model() : FusionArchModelBase(QuantArch::Mistral3) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionMellumModel final : public FusionArchModelBase {
public:
    FusionMellumModel() : FusionArchModelBase(QuantArch::Mellum) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionJaisModel final : public FusionArchModelBase {
public:
    FusionJaisModel() : FusionArchModelBase(QuantArch::Jais) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionJais2Model final : public FusionArchModelBase {
public:
    FusionJais2Model() : FusionArchModelBase(QuantArch::Jais2) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionNemotronModel final : public FusionArchModelBase {
public:
    FusionNemotronModel() : FusionArchModelBase(QuantArch::Nemotron) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionGpt2Model final : public FusionArchModelBase {
public:
    FusionGpt2Model() : FusionArchModelBase(QuantArch::Gpt2) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionStarcoderModel final : public FusionArchModelBase {
public:
    FusionStarcoderModel() : FusionArchModelBase(QuantArch::Starcoder) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionRnd1Model final : public FusionArchModelBase {
public:
    FusionRnd1Model() : FusionArchModelBase(QuantArch::Rnd1) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionHunyuanDenseModel final : public FusionArchModelBase {
public:
    FusionHunyuanDenseModel() : FusionArchModelBase(QuantArch::HunyuanDense) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionHunyuanMoeModel final : public FusionArchModelBase {
public:
    FusionHunyuanMoeModel() : FusionArchModelBase(QuantArch::HunyuanMoe) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionMinimaxM2Model final : public FusionArchModelBase {
public:
    FusionMinimaxM2Model() : FusionArchModelBase(QuantArch::MinimaxM2) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

// MinimaxM3: M2-style GQA + per-head QK norms + optional MSA sparse
// indexer. The dense trunk is recorded in full; MSA block selection
// has no IR equivalent and is recorded as indexer nodes whose scores
// are computed but not applied (see minimax_m3.cpp scope note).
class FusionMinimaxM3Model final : public FusionArchModelBase {
public:
    FusionMinimaxM3Model() : FusionArchModelBase(QuantArch::MinimaxM3) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    uint32_t indexer_n_head_ = 0;
    uint32_t indexer_head_size_ = 0;
    uint32_t indexer_top_k_ = 0;
    uint32_t indexer_block_size_ = 0;
    uint32_t indexer_local_blocks_ = 0;
    std::vector<bool> indexer_full_;
};

// DFlash draft decoder (plain DFlash variant only; DSpark/DFlash2/
// LiliCorr variants and the encoder/inject graphs are out of scope,
// see dflash.cpp). The token-batch trunk is recorded in full.
class FusionDflashModel final : public FusionArchModelBase {
public:
    FusionDflashModel() : FusionArchModelBase(QuantArch::Dflash) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
    const FusionTensor& tok_norm() const { return tok_norm_; }

private:
    FusionFfnAct ffn_act_ = FusionFfnAct::kSilu;
    FusionTensor tok_norm_;
};

// Metis16: multi-pass depth-memory decoder over physical layers.
// Streams [n_s, n_embd, nt] with per-pass static mix matrices.
// SSM layers run through the shared mamba base; the depth-memory
// bank (mem_read/mem_write with running state) is recorded as plain
// projections over a zero-initialized bank (see metis16.cpp scope note:
// no cross-ubatch bank state exists in this IR).
class FusionMetis16Model : public FusionArchModelBase {
public:
    explicit FusionMetis16Model(QuantArch arch = QuantArch::Metis16) : FusionArchModelBase(arch) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
    const FusionTensor& stream_embd() const { return stream_embd_; }
    int64_t n_pass() const { return n_pass_; }
    int64_t n_layer_phys() const { return n_layer_phys_; }
    int64_t n_mem() const { return static_cast<int64_t>(hparams_.metis_n_mem); }
    int64_t n_route() const { return static_cast<int64_t>(hparams_.metis_n_route); }
    const FusionTensor& dm_state_write() const { return dm_state_write_; }
    const FusionTensor& dm_meta_write() const { return dm_meta_write_; }
    const FusionTensor& dm_entry_bias() const { return dm_entry_bias_; }
    const FusionTensor& dm_query() const { return dm_query_; }
    const FusionTensor& dm_query_b() const { return dm_query_b_; }
    const FusionTensor& dm_key() const { return dm_key_; }
    const FusionTensor& dm_key_b() const { return dm_key_b_; }
    const FusionTensor& dm_value() const { return dm_value_; }
    const FusionTensor& dm_value_b() const { return dm_value_b_; }
    const FusionTensor& dm_out() const { return dm_out_; }
    const FusionTensor& dm_out_b() const { return dm_out_b_; }
    const FusionTensor& dm_route_state() const { return dm_route_state_; }
    const FusionTensor& dm_route_retr() const { return dm_route_retr_; }
    const FusionTensor& dm_route_diff() const { return dm_route_diff_; }
    const FusionTensor& dm_route_hist() const { return dm_route_hist_; }
    const FusionTensor& dm_route_b() const { return dm_route_b_; }
    const FusionTensor& dm_stream_gate() const { return dm_stream_gate_; }
    const FusionTensor& dm_stream_gate_b() const { return dm_stream_gate_b_; }
    const FusionTensor& cont_hidden_state() const { return cont_hidden_state_; }
    const FusionTensor& cont_hidden_retr() const { return cont_hidden_retr_; }
    const FusionTensor& cont_hidden_diff() const { return cont_hidden_diff_; }
    const FusionTensor& cont_hidden_route() const { return cont_hidden_route_; }
    const FusionTensor& cont_hidden_b() const { return cont_hidden_b_; }
    const FusionTensor& cont_output() const { return cont_output_; }
    const FusionTensor& cont_output_b() const { return cont_output_b_; }

protected:
    int64_t n_pass_ = 1;
    int64_t n_layer_phys_ = 0;
    FusionTensor stream_embd_;
    FusionTensor dm_state_write_, dm_meta_write_, dm_entry_bias_, dm_query_, dm_query_b_;
    FusionTensor dm_key_, dm_key_b_, dm_value_, dm_value_b_, dm_out_, dm_out_b_;
    FusionTensor dm_route_state_, dm_route_retr_, dm_route_diff_, dm_route_hist_, dm_route_b_;
    FusionTensor dm_stream_gate_, dm_stream_gate_b_;
    FusionTensor cont_hidden_state_, cont_hidden_retr_, cont_hidden_diff_, cont_hidden_route_;
    FusionTensor cont_hidden_b_, cont_output_, cont_output_b_;
};

// Inkling2: hybrid iSWA decoder with relative-position bias,
// short causal convolutions over K/V/attention/FFN outputs, depth
// (block) residual mixing, and SITU sequential experts. Trunk
// recorded in full; the recurrent conv state is a named Fusion
// state (see inkling2.cpp scope note). Inkling2Loop (cross-pass
// messages) submits its own subclass below.
class FusionInkling2Model : public FusionArchModelBase {
public:
    explicit FusionInkling2Model(QuantArch arch = QuantArch::Inkling2) : FusionArchModelBase(arch) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
    const FusionTensor& tok_norm() const { return tok_norm_; }
    const FusionTensor& output_res_query() const { return output_res_query_; }
    uint32_t n_vocab_unpadded() const { return hparams_.n_vocab_unpadded; }

protected:
    FusionTensor tok_norm_;
    FusionTensor output_res_query_;
    uint32_t n_vocab_padded_ = 0;
    int64_t loop_start_ = 0;
    int64_t loop_end_ = 0;
    int64_t loop_passes_ = 1;
    int64_t loop_rank_ = 0;
};

class FusionInkling2LoopModel final : public FusionInkling2Model {
public:
    FusionInkling2LoopModel() : FusionInkling2Model(QuantArch::Inkling2Loop) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

// Qwen4Exp: gated-delta hybrid over low-rank hyper-connection
// streams, with sparse (QSA) full layers carrying a k-pool indexer.
// Trunk recorded in full; PLE layers fail loud (B-owned), indexer
// selection is a recorded-node no-op. NextN/MTP excluded.
class FusionQwen4expModel : public FusionArchModelBase {
public:
    explicit FusionQwen4expModel(QuantArch arch = QuantArch::Qwen4exp) : FusionArchModelBase(arch) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
    const FusionTensor& hc_head_norm() const { return hc_head_norm_; }
    const FusionTensor& hc_head_down() const { return hc_head_down_; }
    const FusionTensor& hc_head_up() const { return hc_head_up_; }

protected:
    std::vector<bool> recurrent_;
    uint32_t indexer_n_head_ = 0;
    uint32_t indexer_head_size_ = 0;
    uint32_t indexer_top_k_ = 0;
    uint32_t indexer_kpool_ = 0;
    FusionTensor hc_head_norm_;
    FusionTensor hc_head_down_;
    FusionTensor hc_head_up_;
};

class FusionPhimoeModel final : public FusionArchModelBase {
public:
    FusionPhimoeModel() : FusionArchModelBase(QuantArch::Phimoe) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionErnie45Model final : public FusionArchModelBase {
public:
    FusionErnie45Model() : FusionArchModelBase(QuantArch::Ernie45) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionErnie45MoeModel final : public FusionArchModelBase {
public:
    FusionErnie45MoeModel() : FusionArchModelBase(QuantArch::Ernie45Moe) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionPhi3Model final : public FusionArchModelBase {
public:
    FusionPhi3Model() : FusionArchModelBase(QuantArch::Phi3) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionDots1Model final : public FusionArchModelBase {
public:
    FusionDots1Model() : FusionArchModelBase(QuantArch::Dots1) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

// ---------------- W4 recurrent/SSM + MoE families ----------------

class FusionMambaModel final : public FusionArchModelBase {
public:
    FusionMambaModel() : FusionArchModelBase(QuantArch::Mamba) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionMamba2Model final : public FusionArchModelBase {
public:
    FusionMamba2Model() : FusionArchModelBase(QuantArch::Mamba2) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionFalconH1Model final : public FusionArchModelBase {
public:
    FusionFalconH1Model() : FusionArchModelBase(QuantArch::FalconH1) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionBailingmoe2Model final : public FusionArchModelBase {
public:
    FusionBailingmoe2Model() : FusionArchModelBase(QuantArch::Bailingmoe2) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionDbrxModel final : public FusionArchModelBase {
public:
    FusionDbrxModel() : FusionArchModelBase(QuantArch::Dbrx) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    float clamp_kqv_ = 0.0f; // attention.clamp_kqv: symmetric Q/K/V clamp when > 0
};

class FusionAfmoeModel final : public FusionArchModelBase {
public:
    FusionAfmoeModel() : FusionArchModelBase(QuantArch::Afmoe) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionDeepseekModel final : public FusionArchModelBase {
public:
    FusionDeepseekModel() : FusionArchModelBase(QuantArch::Deepseek) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionLfm2Model final : public FusionArchModelBase {
public:
    FusionLfm2Model() : FusionArchModelBase(QuantArch::Lfm2) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    std::vector<bool> recurrent_; // per-layer shortconv (true) vs attention (false)
};

class FusionGlm4MoeModel final : public FusionArchModelBase {
public:
    FusionGlm4MoeModel() : FusionArchModelBase(QuantArch::Glm4Moe) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionJambaModel final : public FusionArchModelBase {
public:
    FusionJambaModel() : FusionArchModelBase(QuantArch::Jamba) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    std::vector<bool> recurrent_; // per-layer Mamba1 (true) vs attention (false)
};

class FusionGraniteHybridModel final : public FusionArchModelBase {
public:
    FusionGraniteHybridModel() : FusionArchModelBase(QuantArch::GraniteHybrid) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    std::vector<bool> recurrent_; // per-layer Mamba2 (true) vs attention (false)
};

class FusionGrovemoeModel final : public FusionArchModelBase {
public:
    FusionGrovemoeModel() : FusionArchModelBase(QuantArch::Grovemoe) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionLladaMoeModel final : public FusionArchModelBase {
public:
    FusionLladaMoeModel() : FusionArchModelBase(QuantArch::LladaMoe) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionMinicpm5MoeModel final : public FusionArchModelBase {
public:
    FusionMinicpm5MoeModel() : FusionArchModelBase(QuantArch::Minicpm5Moe) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionNemotronHModel final : public FusionArchModelBase {
public:
    FusionNemotronHModel() : FusionArchModelBase(QuantArch::NemotronH) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    // Per-layer block kind probed from the manifest tensor table:
    // 0 = Mamba2, 1 = attention (no RoPE), 2 = FFN block (dense or MoE).
    std::vector<int> block_kind_;
    uint32_t moe_latent_size_ = 0; // moe_latent_size metadata; 0 = n_embd
};

class FusionNemotronHMoeModel final : public FusionArchModelBase {
public:
    FusionNemotronHMoeModel() : FusionArchModelBase(QuantArch::NemotronHMoe) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    std::vector<int> block_kind_; // 0=Mamba2, 1=attention, 2=FFN block (as NemotronH)
    uint32_t moe_latent_size_ = 0;
};

class FusionCohere2MoeModel final : public FusionArchModelBase {
public:
    FusionCohere2MoeModel() : FusionArchModelBase(QuantArch::Cohere2moe) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionExaoneMoeModel final : public FusionArchModelBase {
public:
    FusionExaoneMoeModel() : FusionArchModelBase(QuantArch::ExaoneMoe) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionLagunaModel final : public FusionArchModelBase {
public:
    FusionLagunaModel() : FusionArchModelBase(QuantArch::Laguna) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    std::vector<int64_t> head_counts_; // per-layer query heads probed from attn_q dims
    std::vector<int64_t> gate_widths_; // per-layer gate output width (per-head vs per-element)
};

class FusionLfm3Model final : public FusionArchModelBase {
public:
    FusionLfm3Model() : FusionArchModelBase(QuantArch::Lfm3) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    std::vector<bool> recurrent_; // per-layer shortconv (true) vs attention (false), probed from manifest
};

class FusionMaionCoderModel final : public FusionArchModelBase {
public:
    FusionMaionCoderModel() : FusionArchModelBase(QuantArch::MaionCoder) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    uint32_t moe_latent_size_ = 0;
};

class FusionDots3noteModel final : public FusionArchModelBase {
public:
    FusionDots3noteModel() : FusionArchModelBase(QuantArch::Dots3note) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    uint32_t head_k_mla_ = 0;
    uint32_t head_v_mla_ = 0;
    uint32_t kv_lora_swa_ = 0;
    uint32_t head_k_swa_ = 0;
    uint32_t head_v_swa_ = 0;
    uint32_t indexer_n_head_ = 0;
    uint32_t indexer_head_size_ = 0;
    uint32_t indexer_top_k_ = 0;
    std::vector<bool> indexer_full_;
};

class FusionZaya1Model final : public FusionArchModelBase {
public:
    FusionZaya1Model() : FusionArchModelBase(QuantArch::Zaya1) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionDeepseek32Model final : public FusionArchModelBase {
public:
    FusionDeepseek32Model() : FusionArchModelBase(QuantArch::Deepseek32) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    uint32_t head_k_mla_ = 0;
    uint32_t head_v_mla_ = 0;
    uint32_t indexer_n_head_ = 0;
    uint32_t indexer_head_size_ = 0;
    uint32_t indexer_top_k_ = 0;
    std::vector<bool> indexer_full_;
};

class FusionGlmDsaModel final : public FusionArchModelBase {
public:
    FusionGlmDsaModel() : FusionArchModelBase(QuantArch::GlmDsa) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    uint32_t head_k_mla_ = 0;
    uint32_t head_v_mla_ = 0;
    uint32_t indexer_n_head_ = 0;
    uint32_t indexer_head_size_ = 0;
    uint32_t indexer_top_k_ = 0;
    std::vector<bool> indexer_full_;
};

// Glm5Next: hybrid KDA + nope-MLA with k-pool DSA indexer over an
// mHC (hc=4) residual trunk. Trunk recorded in full; the k-pool
// cache/selection is a documented no-op in the decompressed form
// (see glm5_next.cpp scope note). NextN/MTP excluded.
class FusionGlm5NextModel final : public FusionArchModelBase {
public:
    FusionGlm5NextModel() : FusionArchModelBase(QuantArch::Glm5Next) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    std::vector<bool> recurrent_;
    uint32_t head_k_mla_ = 0;
    uint32_t head_v_mla_ = 0;
    uint32_t indexer_n_head_ = 0;
    uint32_t indexer_head_size_ = 0;
    uint32_t indexer_top_k_ = 0;
    uint32_t indexer_kpool_ = 0;
    bool indexer_kpool_select_tail_ = false;
    std::vector<bool> indexer_full_;
};

class FusionDeepseek2Model : public FusionArchModelBase {
public:
    explicit FusionDeepseek2Model(QuantArch arch = QuantArch::Deepseek2) : FusionArchModelBase(arch) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    uint32_t head_k_mla_ = 0; // attention.key_length_mla (0 = common head_k)
    uint32_t head_v_mla_ = 0; // attention.value_length_mla (0 = common head_v)
};

class FusionXing40Model final : public FusionArchModelBase {
public:
    FusionXing40Model() : FusionArchModelBase(QuantArch::Xing40) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    uint32_t head_k_mla_ = 0;
    uint32_t head_v_mla_ = 0;
};

class FusionDeepseek4Model : public FusionArchModelBase {
public:
    explicit FusionDeepseek4Model(QuantArch arch = QuantArch::Deepseek4) : FusionArchModelBase(arch) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

protected:
    uint32_t indexer_n_head_ = 0;
    uint32_t indexer_head_size_ = 0;
    uint32_t indexer_top_k_ = 0;
};

class FusionDeepseek41Model final : public FusionDeepseek4Model {
public:
    FusionDeepseek41Model() : FusionDeepseek4Model(QuantArch::Deepseek41) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

// Mistral4 reuses the DeepSeek2 loader and graph verbatim upstream
// (llama_model_mistral4 : llama_model_deepseek2, same tensor layout).
class FusionMistral4Model final : public FusionDeepseek2Model {
public:
    FusionMistral4Model() : FusionDeepseek2Model(QuantArch::Mistral4) {}
};

class FusionK2HorizonModel final : public FusionArchModelBase {
public:
    FusionK2HorizonModel() : FusionArchModelBase(QuantArch::K2Horizon) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionHrmTextModel final : public FusionArchModelBase {
public:
    FusionHrmTextModel() : FusionArchModelBase(QuantArch::HrmText) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionPanguEmbedModel final : public FusionArchModelBase {
public:
    FusionPanguEmbedModel() : FusionArchModelBase(QuantArch::PanguEmbed) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionDreamModel final : public FusionArchModelBase {
public:
    FusionDreamModel() : FusionArchModelBase(QuantArch::Dream) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionFlintModel final : public FusionArchModelBase {
public:
    FusionFlintModel() : FusionArchModelBase(QuantArch::Flint) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionKolibri1Model final : public FusionArchModelBase {
public:
    FusionKolibri1Model() : FusionArchModelBase(QuantArch::Kolibri1) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionBeamModel final : public FusionArchModelBase {
public:
    FusionBeamModel() : FusionArchModelBase(QuantArch::Beam) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionMapleModel final : public FusionArchModelBase {
public:
    FusionMapleModel() : FusionArchModelBase(QuantArch::Maple) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    std::vector<float> clamp_exp_; // per-layer swiglu clamp limits (swiglu_clamp_exp metadata)
};

class FusionCloverMoeModel final : public FusionArchModelBase {
public:
    FusionCloverMoeModel() : FusionArchModelBase(QuantArch::CloverMoe) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    std::vector<bool> recurrent_; // per-layer gated-delta (true) vs full attention (false)
};

class FusionErgoModel final : public FusionArchModelBase {
public:
    FusionErgoModel() : FusionArchModelBase(QuantArch::Ergo) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionQwen35moeModel final : public FusionArchModelBase {
public:
    FusionQwen35moeModel() : FusionArchModelBase(QuantArch::Qwen35moe) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    std::vector<bool> recurrent_;
};

class FusionQwen35Model final : public FusionArchModelBase {
public:
    FusionQwen35Model() : FusionArchModelBase(QuantArch::Qwen35) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    std::vector<bool> recurrent_; // per-layer linear-attention (true) vs full attention (false)
};

class FusionQwen3nextModel final : public FusionArchModelBase {
public:
    FusionQwen3nextModel() : FusionArchModelBase(QuantArch::Qwen3next) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    std::vector<bool> recurrent_; // per-layer gated-delta (true) vs full attention (false)
};

class FusionBailingmoe3Model final : public FusionArchModelBase {
public:
    FusionBailingmoe3Model() : FusionArchModelBase(QuantArch::Bailingmoe3) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    std::vector<bool> recurrent_; // per-layer KDA (true) vs MLA attention (false), probed
    uint32_t head_k_mla_ = 0;
    uint32_t head_v_mla_ = 0;
};

class FusionKimiLinearModel final : public FusionArchModelBase {
public:
    FusionKimiLinearModel() : FusionArchModelBase(QuantArch::KimiLinear) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    std::vector<bool> recurrent_; // per-layer KDA (true) vs MLA attention (false), probed
    uint32_t head_k_mla_ = 0;
    uint32_t head_v_mla_ = 0;
};

class FusionMinimax01Model final : public FusionArchModelBase {
public:
    FusionMinimax01Model() : FusionArchModelBase(QuantArch::Minimax01) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    std::vector<bool> recurrent_; // per-layer lightning (true) vs softmax attention (false)
};

class FusionMuseSparkModel final : public FusionArchModelBase {
public:
    FusionMuseSparkModel() : FusionArchModelBase(QuantArch::MuseSpark) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    uint32_t moe_latent_size_ = 0;
};

class FusionStep35Model final : public FusionArchModelBase {
public:
    FusionStep35Model() : FusionArchModelBase(QuantArch::Step35) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionMimo2Model final : public FusionArchModelBase {
public:
    FusionMimo2Model() : FusionArchModelBase(QuantArch::Mimo2) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionLfm2MoeModel final : public FusionArchModelBase {
public:
    FusionLfm2MoeModel() : FusionArchModelBase(QuantArch::Lfm2moe) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    std::vector<bool> recurrent_; // per-layer shortconv (true) vs attention (false)
};

// ---------------- B2 segment-6 completion (slice/archs-b-fix) ----------------

class FusionMuseGlimmerModel final : public FusionArchModelBase {
public:
    FusionMuseGlimmerModel() : FusionArchModelBase(QuantArch::MuseGlimmer) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionMistralLarge4Model final : public FusionArchModelBase {
public:
    FusionMistralLarge4Model() : FusionArchModelBase(QuantArch::MistralLarge4) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

private:
    uint32_t head_k_mla_ = 0;
    uint32_t head_v_mla_ = 0;
    uint32_t indexer_n_head_ = 0;
    uint32_t indexer_head_size_ = 0;
    uint32_t indexer_top_k_ = 0;
    std::vector<bool> indexer_full_;
    std::vector<uint8_t> kv_source_; // per-layer KV source (empty = own KV)
};

class FusionKimiK3Model : public FusionArchModelBase {
public:
    FusionKimiK3Model() : FusionArchModelBase(QuantArch::KimiK3) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;

    // Set by load_arch_tensors when output_res_score is present.
    const FusionTensor& output_res_score() const { return output_res_score_; }
    void set_output_res_score(FusionTensor t) { output_res_score_ = std::move(t); }

    int64_t head_k() const { return static_cast<int64_t>(head_k_mla_); }
    int64_t head_v() const { return static_cast<int64_t>(head_v_mla_); }
    bool is_recurrent(int i) const { return i < static_cast<int>(recurrent_.size()) && recurrent_[static_cast<size_t>(i)]; }

protected:
    std::vector<bool> recurrent_; // per-layer KDA (true) vs MLA attention (false), probed
    uint32_t head_k_mla_ = 0;
    uint32_t head_v_mla_ = 0;
    FusionTensor output_res_score_;
    // K3.1 DSA indexer (0 in plain K3).
    uint32_t indexer_n_head_ = 0;
    uint32_t indexer_head_size_ = 0;
    uint32_t indexer_top_k_ = 0;
    int64_t indexer_n_head() const { return static_cast<int64_t>(indexer_n_head_); }
    int64_t indexer_head_size() const { return static_cast<int64_t>(indexer_head_size_); }

template <typename Derived>
void load_k3_tensors(Derived& base, bool is31) {
    const auto& hp = base.hparams();
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_layer = hp.n_layer();
    const int64_t n_head = hp.n_head();
    const int64_t n_ff = hp.n_ff;
    const int64_t n_expert = hp.n_expert;
    const int64_t head_dim = hp.n_embd_head_kda;
    const int64_t d_inner = head_dim * n_head;
    const int64_t d_conv = hp.ssm_d_conv;
    const int64_t kv_lora = hp.n_lora_kv;
    const int64_t q_lora = hp.n_lora_q;
    const int64_t rope_dim = hp.n_rot();
    if (head_dim <= 0 || d_conv <= 0 || kv_lora <= 0 || rope_dim <= 0) {
        throw std::runtime_error("kimi-k3: bad KDA/MLA dims");
    }

    base.tok_embd_ = base.create_tensor(base.tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    base.output_norm_ = base.create_tensor(base.tn("output_norm", "weight"), {n_embd}, kTensorRequired);
    base.output_ = base.create_tensor(base.tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!base.output_.present) {
        base.output_ = base.create_tensor(base.tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }
    if (hp.attn_res_block_size > 0) {
        base.set_output_res_score(base.create_tensor(base.tn("output_res_score", "weight"), {n_embd}, kTensorRequired));
    }

    const int64_t n_embd_latent = hp.n_expert_latent > 0 ? static_cast<int64_t>(hp.n_expert_latent) : n_embd;

    for (int i = 0; i < n_layer; ++i) {
        auto& layer = base.layer(i);
        const bool is_recr = base.is_recurrent(i);

        layer.set("attn_norm", base.create_tensor(base.tn("attn_norm", "weight", i), {n_embd}, kTensorRequired));
        layer.set("ffn_norm", base.create_tensor(base.tn("ffn_norm", "weight", i), {n_embd}, kTensorRequired));
        if (hp.attn_res_block_size > 0) {
            layer.set("attn_res_score", base.create_tensor(base.tn("attn_res_score", "weight", i), {n_embd}, kTensorRequired));
            layer.set("ffn_res_score", base.create_tensor(base.tn("ffn_res_score", "weight", i), {n_embd}, kTensorRequired));
        }

        if (is_recr) {
            auto conv = [&](const char* stem) {
                FusionTensor t = base.create_tensor(base.tn(stem, "weight", i), {d_conv, 1, d_inner, 1}, kTensorNotRequired);
                return t.present ? t : base.create_tensor(base.tn(stem, "weight", i), {d_conv, 1, d_inner}, kTensorRequired);
            };
            layer.set("ssm_q_conv", conv("ssm_conv1d_q"));
            layer.set("ssm_k_conv", conv("ssm_conv1d_k"));
            layer.set("ssm_v_conv", conv("ssm_conv1d_v"));
            base.create_qkv_tensors(layer, i, n_embd, d_inner, d_inner, d_inner, kTensorRequired);
            layer.set("ssm_f_a", base.create_tensor(base.tn("ssm_f_a", "weight", i), {n_embd, head_dim}, kTensorRequired));
            layer.set("ssm_f_b", base.create_tensor(base.tn("ssm_f_b", "weight", i), {head_dim, d_inner}, kTensorRequired));
            layer.set("ssm_beta", base.create_tensor(base.tn("ssm_beta", "weight", i), {n_embd, n_head}, kTensorRequired));
            layer.set("ssm_a", base.create_tensor(base.tn("ssm_a", "", i), {n_head}, kTensorRequired));
            layer.set("ssm_dt_b", base.create_tensor(base.tn("ssm_dt", "bias", i), {d_inner}, kTensorRequired));
            layer.set("ssm_g", base.create_tensor(base.tn("ssm_g", "weight", i), {n_embd, d_inner}, kTensorRequired));
            layer.set("ssm_norm", base.create_tensor(base.tn("ssm_norm", "weight", i), {head_dim}, kTensorRequired));
            layer.set("wo", base.create_tensor(base.tn("attn_output", "weight", i), {d_inner, n_embd}, kTensorRequired));
        } else {
            if (q_lora > 0) {
                layer.set("wq_a", base.create_tensor(base.tn("attn_q_a", "weight", i), {n_embd, q_lora}, kTensorRequired));
                layer.set("attn_q_a_norm", base.create_tensor(base.tn("attn_q_a_norm", "weight", i), {q_lora}, kTensorRequired));
                layer.set("wq_b", base.create_tensor(base.tn("attn_q_b", "weight", i), {q_lora, n_head * base.head_k()}, kTensorRequired));
            } else {
                layer.set("wq", base.create_tensor(base.tn("attn_q", "weight", i), {n_embd, n_head * base.head_k()}, kTensorRequired));
            }
            layer.set("wkv_a_mqa", base.create_tensor(base.tn("attn_kv_a_mqa", "weight", i),
                                                      {n_embd, kv_lora + rope_dim}, kTensorRequired));
            layer.set("attn_kv_a_norm", base.create_tensor(base.tn("attn_kv_a_norm", "weight", i), {kv_lora}, kTensorRequired));
            layer.set("wk_b", base.create_tensor(base.tn("attn_k_b", "weight", i),
                                                  {base.head_k() - rope_dim, kv_lora, n_head}, kTensorRequired));
            layer.set("wv_b", base.create_tensor(base.tn("attn_v_b", "weight", i),
                                                  {kv_lora, base.head_v(), n_head}, kTensorRequired));
            layer.set("wqkv_gate", base.create_tensor(base.tn("attn_gate", "weight", i),
                                                        {n_embd, n_head * base.head_v()}, kTensorNotRequired));
            if (is31) {
                layer.set("indexer_attn_q_b", base.create_tensor(base.tn("indexer_attn_q_b", "weight", i),
                                                                  {q_lora, base.indexer_n_head() * base.indexer_head_size()},
                                                                  kTensorNotRequired));
                layer.set("indexer_attn_k", base.create_tensor(base.tn("indexer_attn_k", "weight", i),
                                                                {n_embd, base.indexer_head_size()}, kTensorNotRequired));
                layer.set("indexer_k_norm", base.create_tensor(base.tn("indexer_k_norm", "weight", i),
                                                                {base.indexer_head_size()}, kTensorNotRequired));
                layer.set("indexer_k_norm_b", base.create_tensor(base.tn("indexer_k_norm", "bias", i),
                                                                  {base.indexer_head_size()}, kTensorNotRequired));
                layer.set("indexer_proj", base.create_tensor(base.tn("indexer_proj", "weight", i),
                                                              {n_embd, base.indexer_n_head()}, kTensorNotRequired));
            }
            layer.set("wo", base.create_tensor(base.tn("attn_output", "weight", i), {n_head * base.head_v(), n_embd}, kTensorRequired));
        }

        if (static_cast<uint32_t>(i) < hp.n_layer_dense_lead) {
            layer.set("ffn_gate", base.create_tensor(base.tn("ffn_gate", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_up", base.create_tensor(base.tn("ffn_up", "weight", i), {n_embd, n_ff}, kTensorRequired));
            layer.set("ffn_down", base.create_tensor(base.tn("ffn_down", "weight", i), {n_ff, n_embd}, kTensorRequired));
        } else {
            if (n_expert == 0) throw std::runtime_error("n_expert must be > 0 for this MoE arch");
            if (hp.n_expert_used == 0) throw std::runtime_error("n_expert_used must be > 0 for this MoE arch");
            uint32_t n_ff_exp_u32 = 0;
            const int64_t n_ff_exp = hp.ff_exp_at(static_cast<uint32_t>(i), n_ff_exp_u32)
                                         ? static_cast<int64_t>(n_ff_exp_u32)
                                         : n_ff / hp.n_expert_used;

            layer.set("ffn_gate_inp", base.create_tensor(base.tn("ffn_gate_inp", "weight", i), {n_embd, n_expert}, kTensorRequired));
            layer.set("ffn_exp_probs_b", base.create_tensor(base.tn("exp_probs_b", "bias", i), {n_expert}, kTensorRequired));
            layer.set("ffn_gate_exps", base.create_tensor(base.tn("ffn_gate_exps", "weight", i), {n_embd_latent, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_up_exps", base.create_tensor(base.tn("ffn_up_exps", "weight", i), {n_embd_latent, n_ff_exp, n_expert}, kTensorRequired));
            layer.set("ffn_down_exps", base.create_tensor(base.tn("ffn_down_exps", "weight", i), {n_ff_exp, n_embd_latent, n_expert}, kTensorRequired));
            if (hp.n_expert_latent > 0) {
                layer.set("ffn_routed_down", base.create_tensor(base.tn("ffn_routed_down", "weight", i), {n_embd, n_embd_latent}, kTensorRequired));
                layer.set("ffn_routed_up", base.create_tensor(base.tn("ffn_routed_up", "weight", i), {n_embd_latent, n_embd}, kTensorRequired));
                layer.set("ffn_routed_norm", base.create_tensor(base.tn("ffn_routed_norm", "weight", i), {n_embd_latent}, kTensorNotRequired));
            }
            const int64_t n_ff_shexp = n_ff_exp * (hp.n_expert_shared > 0 ? static_cast<int64_t>(hp.n_expert_shared) : 1);
            layer.set("ffn_gate_shexp", base.create_tensor(base.tn("ffn_gate_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorNotRequired));
            layer.set("ffn_up_shexp", base.create_tensor(base.tn("ffn_up_shexp", "weight", i), {n_embd, n_ff_shexp}, kTensorNotRequired));
            layer.set("ffn_down_shexp", base.create_tensor(base.tn("ffn_down_shexp", "weight", i), {n_ff_shexp, n_embd}, kTensorNotRequired));
        }
    }
}
};

class FusionKimiK31Model final : public FusionKimiK3Model {
public:
    FusionKimiK31Model() : FusionKimiK3Model() { arch_ = QuantArch::KimiK31; }
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionGemma4Model final : public FusionArchModelBase {
public:
    FusionGemma4Model() : FusionArchModelBase(QuantArch::Gemma4) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
    const FusionTensor& per_layer_tok_embd() const { return per_layer_tok_embd_; }
    const FusionTensor& per_layer_model_proj() const { return per_layer_model_proj_; }
    const FusionTensor& per_layer_proj_norm() const { return per_layer_proj_norm_; }
    const FusionTensor& h_nextn() const { return h_nextn_; }
    // Graph-builder hand-off (upstream res->t_h_nextn analog).
    void set_h_nextn(FusionTensor t) { h_nextn_ = std::move(t); }
    int32_t n_layer_kv_from_start() const { return n_layer_kv_from_start_; }

private:
    FusionTensor per_layer_tok_embd_;
    FusionTensor per_layer_model_proj_;
    FusionTensor per_layer_proj_norm_;
    FusionTensor h_nextn_;
    // Number of leading layers with their own KV store; layers at/after
    // this index reuse the last own-KV layer's cache (upstream
    // n_layer_kv_from_start / kv_source_impl). -1 = all layers own KV.
    int32_t n_layer_kv_from_start_ = -1;
};

class FusionGemma4AssistantModel final : public FusionArchModelBase {
public:
    FusionGemma4AssistantModel() : FusionArchModelBase(QuantArch::Gemma4Assistant) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
    // Next-token-prediction hidden stream after nextn.post_projection
    // (upstream res->t_h_nextn). Recorded by the graph builder.
    const FusionTensor& h_nextn() const { return h_nextn_; }
    const FusionTensor& nextn_proj_pre() const { return nextn_proj_pre_; }
    const FusionTensor& nextn_proj_post() const { return nextn_proj_post_; }
    // Graph-builder hand-off (upstream res->t_h_nextn analog).
    void set_h_nextn(FusionTensor t) { h_nextn_ = std::move(t); }

private:
    FusionTensor nextn_proj_pre_;
    FusionTensor nextn_proj_post_;
    FusionTensor h_nextn_;
};

// Vision-language text decoders (segment-6 vision wave): standard
// pre-norm transformer graphs over the embedding-input path; the
// vision encoder lives in the multimodal bundle, these builders are
// the text side only (same split as upstream llama_model_* graphs,
// which consume build_inp_embd rows).

class FusionQwen2vlModel final : public FusionArchModelBase {
public:
    FusionQwen2vlModel() : FusionArchModelBase(QuantArch::Qwen2vl) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionPaddleocrModel final : public FusionArchModelBase {
public:
    FusionPaddleocrModel() : FusionArchModelBase(QuantArch::Paddleocr) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionHunyuanVlModel final : public FusionArchModelBase {
public:
    FusionHunyuanVlModel() : FusionArchModelBase(QuantArch::HunyuanVl) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

class FusionCogvlmModel final : public FusionArchModelBase {
public:
    FusionCogvlmModel() : FusionArchModelBase(QuantArch::Cogvlm) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

} // namespace quant
