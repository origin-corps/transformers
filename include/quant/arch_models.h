#pragma once

// arch_models.h - concrete architecture models and W1 graph-builder bases.
//
// Change notice: declarations ported from pinned upstream
// src/models/models.h (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843).
// Changed: upstream graph/model types replaced by FusionArchGraphContext /
// FusionArchModelBase; Fusion* naming; tensor roles are Fusion strings
// resolved through FusionArchLayer; native C++20.

#include <quant/arch_model.h>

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

// ---------------- W2 direct-graph archs ----------------

class FusionDenseLlamaModel final : public FusionArchModelBase {
public:
    FusionDenseLlamaModel() : FusionArchModelBase(QuantArch::Llama) {}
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

class FusionQwen3Model final : public FusionArchModelBase {
public:
    FusionQwen3Model() : FusionArchModelBase(QuantArch::Qwen3) {}
    void load_arch_hparams(FusionArchLoader& ml) override;
    void load_arch_tensors(FusionArchLoader& ml) override;
    std::unique_ptr<FusionArchGraphContext> build_arch_graph(FusionUbatch ubatch, FusionArchCparams cparams) const override;
};

} // namespace quant
