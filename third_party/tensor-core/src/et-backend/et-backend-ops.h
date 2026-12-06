#pragma once

#include "et-backend-common.h"
#include "quant_tensor.h"

#include <inttypes.h>

// Performance logging macros for ET ops
// Logs in machine-parseable pipe-delimited format: ET_PERF|field=value|...
#ifdef ET_PERF_RECORD
#    define ET_PERF_START() int64_t _et_perf_start = quant_tensor_time_us()

#    define ET_PERF_END(op_name, kernel_name, node)                                                                \
        do {                                                                                                       \
            int64_t _et_perf_end      = quant_tensor_time_us();                                                            \
            int64_t _et_perf_duration = _et_perf_end - _et_perf_start;                                             \
            QUANT_TENSOR_LOG_DEBUG("ET_PERF|op=%s|kernel=%s|duration_us=%" PRId64 "|tensor=%s|shape=[%" PRId64 ",%" PRId64 \
                           ",%" PRId64 ",%" PRId64 "]|start_us=%" PRId64 "|end_us=%" PRId64 "\n",                  \
                           op_name, kernel_name, _et_perf_duration, (node)->name, (node)->ne[0], (node)->ne[1],    \
                           (node)->ne[2], (node)->ne[3], _et_perf_start, _et_perf_end);                            \
        } while (0)

#    define ET_PERF_END_EXT(op_name, kernel_name, node, fmt, ...)                                                  \
        do {                                                                                                       \
            int64_t _et_perf_end      = quant_tensor_time_us();                                                            \
            int64_t _et_perf_duration = _et_perf_end - _et_perf_start;                                             \
            QUANT_TENSOR_LOG_DEBUG("ET_PERF|op=%s|kernel=%s|duration_us=%" PRId64 "|tensor=%s|shape=[%" PRId64 ",%" PRId64 \
                           ",%" PRId64 ",%" PRId64 "]|start_us=%" PRId64 "|end_us=%" PRId64 "|" fmt "\n",          \
                           op_name, kernel_name, _et_perf_duration, (node)->name, (node)->ne[0], (node)->ne[1],    \
                           (node)->ne[2], (node)->ne[3], _et_perf_start, _et_perf_end, ##__VA_ARGS__);             \
        } while (0)
#else

#    define ET_PERF_START() \
        do {                \
        } while (0)
#    define ET_PERF_END_EXT(op_name, kernel_name, node, fmt, ...) \
        do {                                                      \
            (void) (node);                                        \
        } while (0)
#    define ET_PERF_END(op_name, kernel_name, node) \
        do {                                        \
            (void) (node);                          \
        } while (0)

#endif  // ET_PERF_RECORD

struct quant_tensor_et_binary_params {
    quant_tensor_tensor src0;
    quant_tensor_tensor src1;
    quant_tensor_tensor dst;
};

// Q8_0 mul_mat with optional residual bias.
// bias.data == NULL means "no bias" - kernel skips the add.
// When non-NULL, bias must have the same shape and strides as dst.
struct quant_tensor_et_mm_q8_params {
    quant_tensor_tensor src0;
    quant_tensor_tensor src1;
    quant_tensor_tensor dst;
    quant_tensor_tensor bias;
};

struct quant_tensor_et_im2col_params {
    quant_tensor_tensor src0;
    quant_tensor_tensor src1;
    quant_tensor_tensor dst;
};

// Element map parameters for embarrassingly parallel binary operations (MUL, ADD, etc.)
// Operation type is determined by dst->op (QUANT_TENSOR_OP_MUL, QUANT_TENSOR_OP_ADD, etc.)
struct quant_tensor_et_elmap_params {
    quant_tensor_tensor src0;
    quant_tensor_tensor src1;
    quant_tensor_tensor dst;
};

struct quant_tensor_et_rope_settings {
    int32_t n_past;
    int32_t n_dims;  // Number of dimensions to apply ROPE to (must be even)
    int32_t mode;    // ROPE mode, QUANT_TENSOR_ROPE_TYPE_*
    int32_t n_ctx;
    int32_t n_ctx_orig;
    float   freq_base;    // Base frequency (usually 10000.0f)
    float   freq_scale;   // Frequency scaling factor
    float   ext_factor;   // Extension factor for YaRN
    float   attn_factor;  // Attention factor for YaRN
    float   beta_fast;    // Fast beta for YaRN
    float   beta_slow;    // Slow beta for YaRN
    int32_t sections[4];  // Sections for multi-modal ROPE
};

struct quant_tensor_et_rope_params {
    quant_tensor_tensor           src0;
    quant_tensor_tensor           src1;
    quant_tensor_tensor           src2;
    quant_tensor_tensor           dst;
    quant_tensor_et_rope_settings rope_params;
};

struct quant_tensor_et_rms_norm_params {
    quant_tensor_tensor src0;  // F32 input tensor
    quant_tensor_tensor dst;   // F32 output tensor
    float       eps;   // Epsilon parameter for numerical stability
};

struct quant_tensor_et_norm_params {
    quant_tensor_tensor src0;  // F32 input tensor
    quant_tensor_tensor dst;   // F32 output tensor
    float       eps;   // Epsilon parameter for numerical stability
};

struct quant_tensor_et_l2_norm_params {
    quant_tensor_tensor src0;  // F32 input tensor
    quant_tensor_tensor dst;   // F32 output tensor
    float       eps;   // Epsilon parameter for numerical stability
};

struct quant_tensor_et_group_norm_params {
    quant_tensor_tensor src0;      // F32 input tensor
    quant_tensor_tensor dst;       // F32 output tensor
    int32_t     n_groups;  // Number of channel groups
    float       eps;       // Epsilon parameter for numerical stability
};

struct quant_tensor_et_glu_params {
    quant_tensor_tensor src0;         // F32 input tensor A (or combined tensor if src1 is null)
    quant_tensor_tensor src1;         // F32 input tensor B (null for single tensor mode)
    quant_tensor_tensor dst;          // F32 output tensor (n/2 columns)
    int32_t     glu_op_type;  // GLU operation type (REGLU=0, GEGLU=1, SWIGLU=2, etc.)
    int32_t     swapped;      // Whether gate and value are swapped
    float       alpha;        // SWIGLU_OAI: sigmoid scaling factor (unused for other variants)
    float       limit;        // SWIGLU_OAI: clamp limit (unused for other variants)
};

struct quant_tensor_et_softmax_params {
    quant_tensor_tensor src0;      // F32 input tensor
    quant_tensor_tensor src1;      // F32 mask tensor (optional, may be zeroed if not used)
    quant_tensor_tensor src2;      // F32 sinks tensor (optional, may be zeroed if not used)
    quant_tensor_tensor dst;       // F32 output tensor
    float       scale;     // Scale factor
    float       max_bias;  // Max bias for ALiBi (0.0f if not used)
};

struct quant_tensor_et_flash_attn_ext_params {
    quant_tensor_tensor src0;      // Q tensor (F32)
    quant_tensor_tensor src1;      // K tensor (F32)
    quant_tensor_tensor src2;      // V tensor (F32)
    quant_tensor_tensor mask;      // mask tensor (F16 or F32), zeroed when absent
    quant_tensor_tensor dst;       // Output tensor (F32)
    float       scale;     // Scale factor applied to QK
    int32_t     has_mask;  // nonzero if mask is present
};

struct quant_tensor_et_get_rows_params {
    quant_tensor_tensor src0;  // Data tensor (F32 or Q8_0)
    quant_tensor_tensor src1;  // Row indices tensor (I32)
    quant_tensor_tensor dst;   // Output tensor (F32)
};

struct quant_tensor_et_cont_params {
    quant_tensor_tensor src0;  // F32 input tensor (non-contiguous)
    quant_tensor_tensor dst;   // F32 output tensor (contiguous)
};

struct quant_tensor_et_concat_params {
    quant_tensor_tensor src0;  // F32 input tensor 0
    quant_tensor_tensor src1;  // F32 input tensor 1
    quant_tensor_tensor dst;   // F32 output tensor
    int32_t     dim;   // Concatenation dimension
};

struct quant_tensor_et_repeat_params {
    quant_tensor_tensor src0;  // F32 input tensor (tile)
    quant_tensor_tensor dst;   // F32 output tensor (tiled result)
};

struct quant_tensor_et_fill_params {
    quant_tensor_tensor dst;  // F32 output tensor (contiguous)
    float       c;    // Constant value to fill
};

struct quant_tensor_et_tri_params {
    quant_tensor_tensor src0;      // F32 input tensor
    quant_tensor_tensor dst;       // F32 output tensor
    int32_t     tri_type;  // quant_tensor_tri_type enum value
};

struct quant_tensor_et_solve_tri_params {
    quant_tensor_tensor src0;  // A: lower-triangular [n, n, B1, B2]
    quant_tensor_tensor src1;  // B: RHS [k, n, B1, B2]
    quant_tensor_tensor dst;   // X: solution [k, n, B1, B2]
};

struct quant_tensor_et_pad_params {
    quant_tensor_tensor src0;   // F32 input (may be non-contiguous, nb[0] must == 4)
    quant_tensor_tensor dst;    // F32 output (contiguous, ne[0] % 16 == 0)
    int32_t     lp[4];  // left padding per dimension
    int32_t     rp[4];  // right padding per dimension
};

struct quant_tensor_et_diag_params {
    quant_tensor_tensor src0;  // F32 input vector
    quant_tensor_tensor dst;   // F32 output diagonal matrix
};

struct quant_tensor_et_ssm_conv_params {
    quant_tensor_tensor src0;  // conv_x: [d_conv - 1 + n_t, d_inner, n_seqs]
    quant_tensor_tensor src1;  // conv1d.weight: [d_conv, d_inner]
    quant_tensor_tensor dst;   // output: [d_inner, n_t, n_seqs]
};

struct quant_tensor_et_ssm_scan_params {
    quant_tensor_tensor src0;  // s:   [d_state, head_dim, n_head, n_seqs]
    quant_tensor_tensor src1;  // x:   [head_dim, n_head, n_seq_tokens, n_seqs]
    quant_tensor_tensor src2;  // dt:  [n_head, n_seq_tokens, n_seqs]
    quant_tensor_tensor src3;  // A:   [d_state, n_head] or [1, n_head]
    quant_tensor_tensor src4;  // B:   [d_state, n_group, n_seq_tokens, n_seqs]
    quant_tensor_tensor src5;  // C:   [d_state, n_group, n_seq_tokens, n_seqs]
    quant_tensor_tensor src6;  // ids: [n_seqs] i32
    quant_tensor_tensor dst;   // [y, states] packed output from quant_tensor_ssm_scan()
    int32_t     K;
};

struct quant_tensor_et_rwkv_wkv6_params {
    float * k;         // src[0]: [S, H, T]  key
    float * v;         // src[1]: [S, H, T]  value
    float * r;         // src[2]: [S, H, T]  receptance
    float * tf;        // src[3]: [S, H]     time_faaaa (per-head)
    float * td;        // src[4]: [S, H, T]  time_decay
    float * state_in;  // src[5]: [S*S*H, n_seqs]  initial state
    float * dst;       // [C, T + S*n_seqs]  output + state_out
    int32_t C;         // total channels (S * H)
    int32_t H;         // number of heads
    int32_t S;         // head size
    int32_t T;         // number of tokens
    int32_t n_seqs;    // number of sequences
};

struct quant_tensor_et_rwkv_wkv7_params {
    float * r;         // [S, H, T]  receptance
    float * w;         // [S, H, T]  decay
    float * k;         // [S, H, T]  key
    float * v;         // [S, H, T]  value
    float * a;         // [S, H, T]  bonus gate
    float * b;         // [S, H, T]  bonus key
    float * state_in;  // [S*S*H, n_seqs]  initial state
    float * dst;       // [C, T + S*n_seqs]  output + state_out
    int32_t C;         // total channels (S * H)
    int32_t H;         // number of heads
    int32_t S;         // head size
    int32_t T;         // number of tokens
    int32_t n_seqs;    // number of sequences
};

struct quant_tensor_et_gated_delta_net_params {
    quant_tensor_tensor q;         // [S_v, H_q, n_tokens, n_seqs_q]
    quant_tensor_tensor k;         // [S_v, H_k, n_tokens, n_seqs_k]
    quant_tensor_tensor v;         // [S_v, H, n_tokens, n_seqs]
    quant_tensor_tensor g;         // [1 or S_v, H, n_tokens, n_seqs]
    quant_tensor_tensor beta;      // [1, H, n_tokens, n_seqs]
    quant_tensor_tensor state_in;  // [S_v*S_v*H, K, n_seqs]
    quant_tensor_tensor dst;       // [S_v*H, n_tokens*n_seqs + S_v*n_seqs*K]
    int32_t     S_v;       // head dimension (value size)
    int32_t     H;         // number of value heads
    int32_t     H_q;       // number of Q heads
    int32_t     H_k;       // number of K heads
    int32_t     n_tokens;  // total tokens
    int32_t     n_seqs;    // number of sequences (from V)
    int32_t     n_seqs_q;  // Q sequence count
    int32_t     n_seqs_k;  // K sequence count
    int32_t     kda;       // 1 if per-element gate (g_ne0 == S_v), 0 if scalar
    int32_t     K;         // snapshot slot count
    float       scale;     // 1/sqrt(S_v)
};

struct quant_tensor_et_set_rows_params {
    quant_tensor_tensor src0;  // F32 source data tensor
    quant_tensor_tensor src1;  // I64 row indices tensor
    quant_tensor_tensor dst;   // F32/F16 destination tensor
};

struct quant_tensor_et_set_params {
    quant_tensor_tensor src1;    // F32 source view to write into dst
    quant_tensor_tensor dst;     // F32 destination/base tensor
    int32_t     nb1;     // destination view stride for dim 1
    int32_t     nb2;     // destination view stride for dim 2
    int32_t     nb3;     // destination view stride for dim 3
    int32_t     offset;  // byte offset into destination
};

struct quant_tensor_et_rms_norm_mul_params {
    quant_tensor_tensor src0;  // F32 input tensor (to be normalized)
    quant_tensor_tensor src1;  // F32 weights tensor (element-wise multiply)
    quant_tensor_tensor dst;   // F32 output tensor
    float       eps;   // Epsilon for numerical stability
};

struct quant_tensor_et_mul_mat_id_params {
    quant_tensor_tensor src0;  // Expert weight matrices (Q8_0/F16/F32) [K, M, n_expert]
    quant_tensor_tensor src1;  // Activations (F32) [K, n_expert_used, batch]
    quant_tensor_tensor src2;  // Expert indices (I32) [n_expert_used, batch]
    quant_tensor_tensor dst;   // Output (F32) [M, n_expert_used, batch, 1]
};

struct quant_tensor_et_sqr_params {
    quant_tensor_tensor src0;  // F32 input tensor
    quant_tensor_tensor dst;   // F32 output tensor
};

struct quant_tensor_et_unary_params {
    quant_tensor_tensor src0;      // F32 input tensor
    quant_tensor_tensor dst;       // F32 output tensor
    int32_t     unary_op;  // quant_tensor_unary_op enum value
};

struct quant_tensor_et_sum_rows_params {
    quant_tensor_tensor src0;  // F32 input tensor [ne00, ne01, ne02, ne03]
    quant_tensor_tensor dst;   // F32 output tensor [1, ne01, ne02, ne03]
};

struct quant_tensor_et_mean_params {
    quant_tensor_tensor src0;  // F32 input tensor [ne00, ne01, ne02, ne03]
    quant_tensor_tensor dst;   // F32 output tensor [1, ne01, ne02, ne03]
};

struct quant_tensor_et_clamp_params {
    quant_tensor_tensor src0;  // F32 input tensor (contiguous)
    quant_tensor_tensor dst;   // F32 output tensor (contiguous; may alias src0)
    float       min_val;
    float       max_val;
};

struct quant_tensor_et_cumsum_params {
    quant_tensor_tensor src0;  // F32 input tensor [ne00, ne01, ne02, ne03]
    quant_tensor_tensor dst;   // F32 output tensor [ne00, ne01, ne02, ne03]
};

struct quant_tensor_et_scale_params {
    quant_tensor_tensor src0;   // F32 input tensor
    quant_tensor_tensor dst;    // F32 output tensor
    float       scale;  // Scale factor
    float       bias;   // Bias (additive offset)
};

bool quant_tensor_et_op_cumsum(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_sqr(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_unary(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_sum_rows(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_mean(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_clamp(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_scale(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_mul(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_add(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_sub(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
// add_node is optional: when non-NULL and the pair (node, add_node) was
// validated by quant_tensor_et_can_fuse({MUL_MAT, ADD}), the Q8_0 path writes
// dst = mm(...) + add_node's "other" operand (the bias) in one launch.
bool quant_tensor_et_op_mul_mat(quant_tensor_backend_et_device_context * dev_ctx,
                        const quant_tensor_tensor *              node,
                        const quant_tensor_tensor *              add_node = nullptr);
bool quant_tensor_et_op_mul_mat_id(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_rope(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_rms_norm(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_norm(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_l2_norm(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_group_norm(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_glu(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_softmax(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_im2col(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_conv_2d(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_flash_attn_ext(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_get_rows(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_set_rows(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_cont(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_concat(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_repeat(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_rwkv_wkv6(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_rwkv_wkv7(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_cpy(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_gated_delta_net(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_elmap(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_fill(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_diag(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_tri(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_solve_tri(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_pad(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_set(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_ssm_conv(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_ssm_scan(quant_tensor_backend_et_device_context * dev_ctx, const quant_tensor_tensor * node);
bool quant_tensor_et_op_rms_norm_mul(quant_tensor_backend_et_device_context * dev_ctx,
                             const quant_tensor_tensor *              rms_norm_node,
                             const quant_tensor_tensor *              mul_node);
