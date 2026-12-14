#pragma once
#include "quant/types.h"
#include "quant/tensor.h"
#include "quant/math.h"
#include "quant/kernel.h"
#include "quant/kv_cache.h"
#include <optional>
#include "quant/constants.h"
#include "quant/attention_gate.h"
#include <vector>
#include <memory>

namespace quant {

struct TransformerConfig {
    int64_t vocab_size = 32000;
    int64_t hidden_size = 768;
    int64_t num_layers = 12;
    int64_t num_heads = 12;
    int64_t head_dim = 64;
    int64_t ffn_hidden_size = 3072;
    float norm_eps = 1e-5f;
    float rope_theta = 10000.0f;
    // R-18 (2026-12-11): 4M native context target. Default stays 2048 for
    // existing checkpoints/tests (config compat); callers opt into the
    // 4M window via TransformerConfig::kNative4M or by setting this field.
    // KV_4M_MAX_TOKENS (kv_cache.h) is the hard ceiling the cache enforces.
    int64_t max_seq_len = 2048;
    static constexpr int64_t kNative4M = 4194304;  // 4M tokens
    Activation activation = Activation::SiLU;
    int64_t num_kv_heads = 0;
    bool use_parallel_residual = false;

    // MTP (Multi-Token Prediction) — predict multiple future tokens simultaneously
    int mtp_num_heads = 0;        // 0 = disabled; >0 = number of future-token heads
    float mtp_loss_weight = 0.1f; // weight of MTP auxiliary loss relative to CE loss

    // RoPE scaling for long-context (YARN / NTK-aware interpolation)
    RoPEScalingMode rope_scaling_mode = RoPEScalingMode::None;
    float rope_scaling_factor = 1.0f;      // linear/NTK scale factor (e.g., 4.0 for 4× context)
    int64_t rope_original_max_seq_len = 0; // original context window (0 = use max_seq_len)

    // YARN-specific parameters
    float yarn_attn_factor = 1.0f;         // attention scaling factor
    float yarn_beta_fast = 32.0f;          // frequency boundary for fast-rotating dims
    float yarn_beta_slow = 1.0f;           // frequency boundary for slow-rotating dims

    // FP8 mixed precision
    bool use_fp8 = false;
    bool fp8_use_e4m3 = true;  // true = E4M3 (activations), false = E5M2 (gradients)

    // ── EXPERIMENTAL (ARCH-07 depth axis, HANDOVER R-17) ─────────────────────
    // Depth attention: each TransformerBlock may blend its block output with
    // an earlier layer's output through a gated residual (AttentionResidual).
    // Opt-in; default OFF and bit-identical to the legacy forward (no
    // depth-attention weights allocated, layer outputs untouched). When on,
    // zero-init gate bias (-8) makes every blend start as an exact identity
    // (gate ~3.4e-4), so enabling never perturbs a loaded checkpoint.
    // depth_after_norm: blend the post-attention residual stream (false,
    // default, AttentionResidual's documented operating point) or the
    // post-FFN block output (true).
    bool use_depth_attention = false;
    int64_t depth_attention_lookback = 1;  // blend with layer (idx - lookback)
    bool depth_after_norm = false;

    // ── EXPERIMENTAL (4M native context, HANDOVER R-18 / Wave-4 4.5) ────────
    // Declared context window. 0 = legacy behaviour (max_seq_len, dense
    // pre-allocation). KV_4M_MAX_TOKENS (2^22) opts into the 4M path: the
    // dense KVCache is NOT pre-allocated at the declared size; it grows by
    // doubling (initial window = cache_initial_window, default 2048) up to
    // min(declared, KV_4M_MAX_TOKENS) and NEVER compacts/truncates — a
    // position past the current capacity doubles the window instead of
    // dropping history. lazy_context_index (.idx) defers the dense window
    // to first append; the full sparse/lazy machinery is a named gap.
    int64_t declared_max_tokens = 0;
    bool lazy_context_index = false;
    int64_t cache_initial_window = 2048;
    int64_t kv_max_tokens() const {
        return declared_max_tokens > 0
                   ? std::min(declared_max_tokens, KV_4M_MAX_TOKENS)
                   : max_seq_len;
    }
    int64_t kv_initial_capacity() const {
        int64_t cap_max = kv_max_tokens();
        int64_t cap0 = cache_initial_window > 0 ? cache_initial_window : 2048;
        if (cap0 > cap_max) cap0 = cap_max;
        if (lazy_context_index) return 0;  // defer allocation to first append
        return cap0;
    }
};

class Embedding {
public:
    Tensor weight;
    Embedding() = default;
    explicit Embedding(int64_t vocab_size, int64_t dim);
    Tensor forward(const Tensor& input_ids) const;
    size_t param_count() const;
};

class Linear {
public:
    Tensor weight;
    Tensor bias;
    Format weight_format = Format::Q_32;
    Linear() = default;
    Linear(int64_t in_features, int64_t out_features);
    Tensor forward(const Tensor& input) const;
    size_t param_count() const;
};

class RMSNorm {
public:
    Tensor weight;
    float eps;
    RMSNorm() : eps(1e-5f) {}
    explicit RMSNorm(int64_t size, float eps = 1e-5f);
    Tensor forward(const Tensor& input) const;
};

class RotaryEmbedding {
public:
    Tensor cos_cached;
    Tensor sin_cached;
    int64_t head_dim;
    float theta;
    RoPEScalingMode scaling_mode = RoPEScalingMode::None;
    float scaling_factor = 1.0f;
    float mscale = 1.0f;
    float yarn_attn_factor = 1.0f;
    float attn_scale_mult() const { return mscale * yarn_attn_factor; }
    RotaryEmbedding() = default;
    RotaryEmbedding(int64_t head_dim, int64_t max_seq_len, float theta = 10000.0f);
    RotaryEmbedding(int64_t head_dim, int64_t max_seq_len, float theta,
                    RoPEScalingMode mode, float factor,
                    int64_t original_max_seq_len,
                    float yarn_beta_fast = 32.0f,
                    float yarn_beta_slow = 1.0f,
                    float yarn_attn_factor = 1.0f);
    void apply(Tensor& x, int64_t seq_start, int64_t seq_len) const;
};

class Attention {
public:
    Linear q_proj, k_proj, v_proj, o_proj;
    // Optional per-head Q/K RMSNorm (qwen3 family): applied over head_dim
    // BEFORE RoPE (pinned build_norm -> build_rope order). Absent = no-op.
    // Created on load when q/k norm tensors are present in the weight map.
    std::optional<RMSNorm> q_norm;
    std::optional<RMSNorm> k_norm;
    int64_t num_heads, num_kv_heads, head_dim;
    RotaryEmbedding rope;
    // L052: FP8 attention path (inference-only; training falls back to FP32).
    // Wired from TransformerConfig::use_fp8 / fp8_use_e4m3.
    bool use_fp8 = false;
    bool fp8_e4m3 = true;
    // Fusion Attention G gate (R-11): per-head selector weights (size
    // num_heads). Disabled by default; w=0 + mean-normalise == identity.
    bool gate_enabled_ = false;
    std::vector<float> gate_weights_;
    AttentionGateConfig gate_cfg_{};
    void set_gate_weights(const std::vector<float>& w, const AttentionGateConfig& cfg = {});
    Attention() = default;
    explicit Attention(const TransformerConfig& cfg);
    Tensor forward(const Tensor& x, const Tensor& positions,
                   const Tensor& mask, KVCache& cache, int layer_idx) const;
};

// L052: FP8 linear GEMM (inference-only slow path).
// Quantizes A (activations) and B (weights) to E4M3/E5M2 via math::fp8_gemm
// (elementwise quantize, FP32 accumulate). Training must use Linear::forward
// (autograd graph); this path is for the use_fp8 inference switch.
// Max roundtrip error bounds (measured, see tests/test_wave6_model_feats.cpp):
//   E4M3: <= 0.07 abs on [-1, 1]; E5M2: <= 0.16 abs on [-1, 1].
Tensor linear_forward_fp8(const Linear& lin, const Tensor& input, bool use_e4m3);

// NOTE (owner purge 2026-09-07): attention-variant layer classes REMOVED.
// Standard Attention + TransformerBlock remain the only sequence mixers until
// the Cender/ formula (Phase 19-23, owner-gated) proves parity. No variant
// lineage of any name lives here.

class FFN {
public:
    Linear gate_proj, up_proj, down_proj;
    Activation activation;
    FFN() : activation(Activation::SiLU) {}
    explicit FFN(const TransformerConfig& cfg);
    FFN(int64_t hidden, int64_t ffn_hidden)
        : gate_proj(hidden, ffn_hidden), up_proj(hidden, ffn_hidden),
          down_proj(ffn_hidden, hidden), activation(Activation::SiLU) {}
    Tensor forward(const Tensor& x) const;
};

class TransformerBlock {
public:
    RMSNorm attention_norm;
    Attention attention;
    RMSNorm ffn_norm;
    FFN ffn;
    bool use_parallel_residual = false;  // GPT-NeoX style: attn+ffn run on same pre-norm input
    // EXPERIMENTAL depth attention (R-17): owns a gate projection
    // (2*hidden -> hidden) and blends this block's output with an earlier
    // layer's output. Empty unless cfg.use_depth_attention; forward is
    // bit-identical to legacy when empty. See TransformerConfig.
    struct DepthAttention {
        Linear gate_proj;       // empty weight => disabled (legacy path)
        bool enabled = false;
        int64_t lookback = 1;   // blend with stream of layer (idx - lookback)
        bool after_norm = false; // false: post-attention stream; true: post-FFN output
    };
    DepthAttention depth_attention;
    TransformerBlock() = default;
    explicit TransformerBlock(const TransformerConfig& cfg);
    Tensor forward(const Tensor& x, const Tensor& positions,
                   const Tensor& mask, KVCache& cache, int layer_idx) const;
    // EXPERIMENTAL depth-attention blend (exposed for tests): elementwise
    // gated interpolation current*(1-g) + earlier*g, g = sigmoid(gate_proj(
    // concat([current, earlier]))). No-op (returns current) when disabled or
    // earlier_layer_output is empty.
    Tensor depth_blend(const Tensor& current_output,
                       const Tensor& earlier_layer_output) const;
};

} // namespace quant
