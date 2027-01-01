#pragma once
#include "quant/moe_variants.h"
#include "quant/native_weight.h"
#include "quant/transformer.h"
#include "quant/autograd.h"
#include <vector>

namespace quant {
class MoEBlock;
namespace native {

struct NativeMoEConfig {
    int64_t hidden_size = 512;
    int64_t num_heads = 8;
    int64_t ffn_hidden = 1024;
    int64_t num_layers = 4;
    int64_t num_experts = 8;
    int64_t top_k = 2;
    float load_balance_coef = 0.01f;
    float z_loss_coef = 0.001f;
    size_t block_size = 128;
    // Pure ternary (0, 1) with 128 weights/block uses the packed 2 BPW store.
    float frac_quant8 = 0.01f;
    float frac_quant = 0.95f;
    int64_t vocab_size = 256;
    int64_t max_seq_len = 128;

    // Zero keeps the original dense trunk followed by one sparse mixture.
    // Otherwise each physical layer has routed experts and one shared expert.
    int64_t loop_groups = 0;
    int64_t passes_per_group = 1;

    void use_packed_ternary() {
        block_size = 128;
        frac_quant8 = 0.0f;
        frac_quant = 1.0f;
    }
};

struct NativeMoEMetrics {
    float loss = 0.0f;
    float lb_loss = 0.0f;
    float z_loss = 0.0f;
    float grad_norm = 0.0f;
    size_t frozen_pct = 0;
    size_t quant8 = 0;
    size_t quant = 0;
    size_t quant1 = 0;
    size_t total_params = 0;
    size_t active_params = 0;  // one traversal; not FLOPs across passes
    size_t layer_executions = 0;
};

class NativeQuantMoEModel {
public:
    explicit NativeQuantMoEModel(const NativeMoEConfig& cfg);
    ~NativeQuantMoEModel();

    Tensor forward(const Tensor& input_ids);
    void backward(const Tensor& loss);
    void apply_update(float lr_scale, float lr_weight);
    void init_from_fp32();
    NativeMoEMetrics step(const float* input_ids, const float* targets,
                          size_t B, size_t S, float lr_s, float lr_w);
    size_t total_params() const { return total_params_; }
    size_t weight_bytes() const;
    void print_memory_report() const;

private:
    NativeMoEConfig cfg_;
    std::unique_ptr<Embedding> emb_;
    std::vector<std::unique_ptr<TransformerBlock>> layers_;
    std::vector<std::unique_ptr<MoEBlock>> routed_layers_;
    std::unique_ptr<RMSNorm> norm_;
    std::unique_ptr<Linear> lm_head_;
    std::unique_ptr<moe::SparseMoE> moe_;

    struct WeightState;
    std::vector<Tensor*> params_;
    std::vector<std::unique_ptr<WeightState>> weights_;
    size_t total_params_ = 0;
    size_t active_params_ = 0;
    NativeMoEMetrics last_forward_;
};

} // namespace native
} // namespace quant
