#include "quant/native_quant_moe.h"
#include "quant/moe_model.h"
#include "quant/transformer.h"
#include "quant/kv_cache.h"
#include "quant/autograd.h"
#include <cstring>
#include <cmath>
#include <algorithm>
#include <memory>
#include <cstdio>

namespace quant {
namespace native {

struct NativeQuantMoEModel::WeightState {
    std::vector<uint8_t> codes;
    std::vector<float> scales;
    std::unique_ptr<NativeQWeightStore> mixed;

    // Five trits fit in one byte. A tile spans whole bytes and whole
    // scale blocks, so even a large expert only needs fixed-size scratch.
    void sync_packed(Tensor& p, NativeQWeightStore& tile, const float* grad = nullptr,
                     float lr_scale = 0, float lr_weight = 0) {
        const size_t n = (size_t)p.numel();
        if (!grad) {
            codes.resize((n + 4) / 5);
            scales.resize((n + 127) / 128);
        }
        auto sync = [&](size_t base, NativeQWeightStore& scratch) {
            uint8_t* packed = codes.data() + base / 5;
            float* scale = scales.data() + base / 128;
            uint8_t* indices = scratch.indices_data();
            if (grad) {
                std::copy_n(scale, scratch.num_blocks(), scratch.block_scales_data());
                for (size_t j = 0; j < scratch.size(); j += 5) {
                    unsigned code = packed[j / 5];
                    for (size_t k = j; k < std::min(scratch.size(), j + 5); ++k) {
                        indices[k] = (uint8_t)(code % 3);
                        code /= 3;
                    }
                }
                scratch.apply_quant_update(grad + base, lr_scale, lr_weight);
            } else {
                scratch.convert_from_fp32(p.data<float>() + base);
            }
            for (size_t j = 0; j < scratch.size(); j += 5) {
                unsigned code = 0;
                for (size_t k = std::min(scratch.size(), j + 5); k > j; --k)
                    code = 3 * code + indices[k - 1];
                packed[j / 5] = (uint8_t)code;
            }
            std::copy_n(scratch.block_scales_data(), scratch.num_blocks(), scale);
            scratch.dequantize(p.data<float>() + base);
        };
        size_t base = 0;
        for (; base + tile.size() <= n; base += tile.size()) sync(base, tile);
        if (base < n) {
            NativeQWeightStore tail(n - base, 128);
            sync(base, tail);
        }
    }
};

NativeQuantMoEModel::NativeQuantMoEModel(const NativeMoEConfig& cfg) : cfg_(cfg) {
    QUANT_CHECK(cfg.block_size > 0 && cfg.num_heads > 0 && cfg.hidden_size > 0 &&
                cfg.hidden_size % cfg.num_heads == 0, "Invalid native MoE dimensions");
    QUANT_CHECK(cfg.num_layers > 0 && cfg.ffn_hidden > 0 && cfg.vocab_size > 0 && cfg.max_seq_len > 0,
                "Invalid native MoE model shape");
    QUANT_CHECK((cfg.loop_groups == 0 && cfg.passes_per_group == 1) ||
                (cfg.loop_groups > 0 && cfg.num_layers % cfg.loop_groups == 0 && cfg.passes_per_group > 0),
                "Native MoE groups must partition the physical layers");
    QUANT_CHECK(cfg.top_k > 0 && cfg.top_k <= cfg.num_experts, "Invalid native MoE top-k");
    QUANT_CHECK(cfg.frac_quant8 >= 0 && cfg.frac_quant >= 0 && cfg.frac_quant8 + cfg.frac_quant <= 1,
                "Invalid native MoE format fractions");
    emb_ = std::make_unique<Embedding>(cfg.vocab_size, cfg.hidden_size);
    TransformerConfig tcfg;
    tcfg.hidden_size = cfg.hidden_size;
    tcfg.num_heads = cfg.num_heads;
    tcfg.head_dim = cfg.hidden_size / cfg.num_heads;
    tcfg.ffn_hidden_size = cfg.ffn_hidden;
    tcfg.vocab_size = cfg.vocab_size;
    tcfg.max_seq_len = cfg.max_seq_len;
    moe::MoEAllConfig mc;
    mc.num_experts = cfg.num_experts;
    mc.top_k = cfg.top_k;
    mc.expert_hidden_size = cfg.ffn_hidden;
    mc.load_balance_coef = cfg.load_balance_coef;
    mc.z_loss_coef = cfg.z_loss_coef;
    if (cfg.loop_groups) {
        mc.use_shared_expert = true;
        mc.num_shared_experts = 1;
        for (int64_t i = 0; i < cfg.num_layers; ++i)
            routed_layers_.push_back(std::make_unique<MoEBlock>(tcfg, mc));
    } else {
        for (int64_t i = 0; i < cfg.num_layers; ++i)
            layers_.push_back(std::make_unique<TransformerBlock>(tcfg));
        moe_ = std::make_unique<moe::SparseMoE>(cfg.hidden_size, mc);
    }
    norm_ = std::make_unique<RMSNorm>(cfg.hidden_size);
    lm_head_ = std::make_unique<Linear>(cfg.hidden_size, cfg.vocab_size);

    auto linear = [this](Linear& layer) {
        params_.push_back(&layer.weight);
        if (layer.bias.numel()) params_.push_back(&layer.bias);
    };
    auto attention = [&](auto& layer) {
        params_.push_back(&layer.attention_norm.weight);
        linear(layer.attention.q_proj);
        linear(layer.attention.k_proj);
        linear(layer.attention.v_proj);
        linear(layer.attention.o_proj);
        params_.push_back(&layer.ffn_norm.weight);
    };
    auto ffn = [&](auto& expert) {
        linear(expert.gate_proj);
        linear(expert.up_proj);
        linear(expert.down_proj);
    };
    size_t inactive = 0;
    auto mixture = [&](moe::SparseMoE& pool) {
        linear(pool.router_weight);
        for (auto& e : pool.experts) ffn(e);
        const auto& e = pool.experts.front();
        const size_t per_expert = e.gate_proj.param_count() + e.up_proj.param_count() + e.down_proj.param_count();
        inactive += (cfg.num_experts - cfg.top_k) * per_expert;
    };
    params_.push_back(&emb_->weight);
    for (auto& layer : layers_) {
        attention(*layer);
        ffn(layer->ffn);
    }
    if (moe_) mixture(*moe_);
    for (auto& layer : routed_layers_) {
        attention(*layer);
        mixture(*layer->moe);
        ffn(*layer->shared_expert);
    }
    params_.push_back(&norm_->weight);
    linear(*lm_head_);
    for (auto* p : params_) total_params_ += (size_t)p->numel();
    active_params_ = total_params_ - inactive;
}

NativeQuantMoEModel::~NativeQuantMoEModel() = default;

Tensor NativeQuantMoEModel::forward(const Tensor& input_ids) {
    int64_t B = input_ids.dim(0), S = input_ids.dim(1);
    QUANT_CHECK(input_ids.rank() == 2 && B > 0 && S > 0 && S <= cfg_.max_seq_len, "Invalid native MoE batch");
    last_forward_ = {};
    Tensor h = emb_->forward(input_ids);
    h = h.reshape(Shape{B, S, cfg_.hidden_size});
    Tensor positions(Shape{B, S});
    for (int64_t i = 0; i < B * S; i++) positions.data<float>()[i] = (float)(i % S);
    int64_t head_dim = cfg_.hidden_size / cfg_.num_heads;
    Tensor mask;
    // Full-sequence training never reads a decode cache. In evaluation a
    // repeated pass starts at position zero, not after the preceding pass.
    KVCache cache;
    const bool needs_cache = !AutogradEngine::enabled() && B == 1;
    if (needs_cache) cache.init(1, S, cfg_.num_heads, head_dim);
    for (auto& l : layers_) {
        if (needs_cache) cache.clear();
        Tensor n = l->attention_norm.forward(h);
        Tensor a = l->attention.forward(n, positions, mask, cache, 0);
        a = AutogradEngine::add_op(a, h);
        Tensor fn = l->ffn_norm.forward(a);
        Tensor f = l->ffn.forward(fn);
        h = AutogradEngine::add_op(f, a);
        ++last_forward_.layer_executions;
    }
    if (moe_) {
        auto result = moe_->forward(h);
        h = result.output;
        last_forward_.lb_loss = result.load_balance_loss;
        last_forward_.z_loss = result.z_loss;
    } else {
        const int64_t span = cfg_.num_layers / cfg_.loop_groups;
        for (int64_t start = 0; start < cfg_.num_layers; start += span) {
            for (int64_t pass = 0; pass < cfg_.passes_per_group; ++pass) {
                for (int64_t i = start; i < start + span; ++i) {
                    if (needs_cache) cache.clear();
                    auto& layer = *routed_layers_[i];
                    h = layer.forward(h, positions, mask, cache, 0, AutogradEngine::enabled());
                    last_forward_.lb_loss += layer.load_balance_loss;
                    last_forward_.z_loss += layer.z_loss;
                    ++last_forward_.layer_executions;
                }
            }
        }
    }
    return lm_head_->forward(norm_->forward(h));
}

void NativeQuantMoEModel::backward(const Tensor& loss) {
    Tensor root = loss;
    AutogradEngine::instance().backward(root);
}

void NativeQuantMoEModel::init_from_fp32() {
    weights_.clear();
    const bool pack = cfg_.block_size == 128 && cfg_.frac_quant8 == 0.0f && cfg_.frac_quant == 1.0f;
    NativeQWeightStore tile(5 * 128, 128);
    for (Tensor* p : params_) {
        p->requires_grad(true);
        AutogradEngine::instance().register_parameter(p);
        auto state = std::make_unique<WeightState>();
        if (pack) {
            state->sync_packed(*p, tile);
        } else {
            auto store = std::make_unique<NativeQWeightStore>((size_t)p->numel(), cfg_.block_size);
            std::vector<float> sensitivity(store->size());
            for (size_t i = 0; i < sensitivity.size(); ++i)
                sensitivity[i] = std::abs(p->data<float>()[i]);
            store->initialize(p->data<float>(), sensitivity.data(), cfg_.frac_quant8, cfg_.frac_quant);
            store->dequantize(p->data<float>());
            state->mixed = std::move(store);
        }
        weights_.push_back(std::move(state));
    }
}

void NativeQuantMoEModel::apply_update(float lr_scale, float lr_weight) {
    QUANT_CHECK(weights_.size() == params_.size(), "Native MoE weights are not initialized");
    QUANT_CHECK(std::isfinite(lr_scale) && std::isfinite(lr_weight), "Invalid native MoE learning rate");
    if (lr_scale == 0.0f && lr_weight == 0.0f) return;
    NativeQWeightStore tile(5 * 128, 128);
    for (size_t i = 0; i < params_.size(); ++i) {
        Tensor* p = params_[i];
        if (!p->has_grad()) continue;
        auto& state = *weights_[i];
        // Only the integer codes and scales are updated. The model's
        // float tensors are a compute view, never a master weight copy.
        if (state.mixed) {
            state.mixed->apply_quant_update(p->grad().data<float>(), lr_scale, lr_weight);
            state.mixed->dequantize(p->data<float>());
        } else {
            state.sync_packed(*p, tile, p->grad().data<float>(), lr_scale, lr_weight);
        }
    }
}

NativeMoEMetrics NativeQuantMoEModel::step(const float* input_ids, const float* targets,
                                           size_t B, size_t S, float lr_s, float lr_w) {
    QUANT_CHECK(input_ids && targets && B > 0 && S > 0 && S <= (size_t)cfg_.max_seq_len &&
                B <= (size_t)INT64_MAX / S / sizeof(float), "Invalid native MoE batch");
    if (weights_.empty()) init_from_fp32();
    auto& engine = AutogradEngine::instance();
    for (auto* p : params_) {
        engine.register_parameter(p);
        // A previously active expert may have no routes this step. Leave its
        // gradient absent so that we don't unpack and repack untouched weights.
        p->clear_grad();
    }
    Tensor inp({(int64_t)B, (int64_t)S}), tgt(inp.shape());
    std::memcpy(inp.data(), input_ids, inp.size_bytes());
    std::memcpy(tgt.data(), targets, tgt.size_bytes());
    bool enabled = AutogradEngine::enabled();
    AutogradEngine::set_enabled(true);
    NativeMoEMetrics metrics;
    try {
        Tensor logits = forward(inp);
        metrics = last_forward_;
        Tensor loss = AutogradEngine::cross_entropy_op(logits, tgt);
        metrics.loss = loss.data<float>()[0];
        backward(loss);
    } catch (...) {
        engine.clear();
        AutogradEngine::set_enabled(enabled);
        throw;
    }
    engine.clear();
    AutogradEngine::set_enabled(enabled);
    double norm_sq = 0;
    for (const Tensor* p : params_) {
        if (!p->has_grad()) continue;
        const auto& grad = p->grad();
        const float* g = grad.data<float>();
        for (int64_t i = 0; i < grad.numel(); ++i) norm_sq += (double)g[i] * g[i];
    }
    metrics.grad_norm = (float)std::sqrt(norm_sq);
    metrics.total_params = total_params_;
    metrics.active_params = active_params_;
    QUANT_CHECK(std::isfinite(metrics.grad_norm) && std::isfinite(metrics.loss), "Non-finite native MoE step");
    apply_update(lr_s, lr_w);
    return metrics;
}

size_t NativeQuantMoEModel::weight_bytes() const {
    if (weights_.empty()) return total_params_ * sizeof(float);
    size_t bytes = 0;
    for (const auto& w : weights_) {
        if (w->mixed) {
            bytes += w->mixed->size() + w->mixed->num_blocks() * (sizeof(float) + sizeof(NativeFormat));
        } else {
            bytes += w->codes.size() + w->scales.size() * sizeof(float);
        }
    }
    return bytes;
}

void NativeQuantMoEModel::print_memory_report() const {
    const size_t bytes = weight_bytes();
    std::printf("[MEMORY] Weight representation: %zu bytes (%.3f BPW; excludes FP32 compute views and gradients)\n",
                bytes, 8.0 * (double)bytes / (double)total_params_);
}

} // namespace native
} // namespace quant
