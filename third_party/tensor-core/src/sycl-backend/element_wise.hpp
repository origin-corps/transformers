#ifndef QUANT_TENSOR_SYCL_ELEMENTWISE_HPP
#define QUANT_TENSOR_SYCL_ELEMENTWISE_HPP

#include "common.hpp"
#include "quant_tensor.h"
#include <limits> // For std::numeric_limits

#define SYCL_GLU_BLOCK_SIZE 256

template <typename T>
T neg_infinity() {
    return -std::numeric_limits<T>::infinity();
}

template<typename T_Dst, typename T_Src = T_Dst>
struct typed_data {
    const T_Src * src;
    T_Dst * dst;
};

template<typename T_Dst, typename T_Src = T_Dst>
typed_data<T_Dst, T_Src> cast_data(quant_tensor_tensor * dst) {
    return {
        /* .src = */ static_cast<const T_Src *>(dst->src[0]->data),
        /* .dst = */ static_cast<T_Dst *>(dst->data)
    };
}

const float GELU_QUICK_COEF = -1.702f;

// Single-element activations, shared with the mat-vec kernels that fuse a GLU epilogue
// (mmvq.cpp), so both apply the same formula.
template <typename T> static __dpct_inline__ T op_tanh(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
#if defined(__INTEL_LLVM_COMPILER) && (__INTEL_LLVM_COMPILER >= 20260000)
        return sycl::ext::oneapi::experimental::tanh(x);
#else
        return static_cast<T>(sycl::tanh(static_cast<float>(x)));
#endif
    } else {
        return sycl::tanh(x);
    }
}

template <typename T> static __dpct_inline__ T op_gelu(T x) {
    const T GELU_COEF_A    = static_cast<T>(0.044715f);
    const T SQRT_2_OVER_PI = static_cast<T>(0.79788456080286535587989211986876f);
    return static_cast<T>(0.5f) * x *
           (static_cast<T>(1.0f) +
            op_tanh(SQRT_2_OVER_PI * x * (static_cast<T>(1.0f) + GELU_COEF_A * x * x)));
}

template <typename T> static __dpct_inline__ T op_exp(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::exp(x);
    } else {
        return sycl::exp(x);
    }
}

template <typename T> static __dpct_inline__ T op_silu(T x) {
    return x / (static_cast<T>(1.0f) + op_exp(-x));
}

void quant_tensor_sycl_sqrt(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_sin(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_cos(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_acc(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_gelu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_silu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_gelu_quick(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_swiglu_oai(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);
void quant_tensor_sycl_swiglu_clamp(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_gelu_erf(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_tanh(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_relu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_sigmoid(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_hardsigmoid(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_hardswish(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_exp(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_expm1(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_log(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_softplus(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_neg(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_step(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_leaky_relu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_sqr(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_clamp(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_xielu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_sgn(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_abs(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_elu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_geglu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);
void quant_tensor_sycl_reglu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);
void quant_tensor_sycl_swiglu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);
void quant_tensor_sycl_geglu_erf(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);
void quant_tensor_sycl_geglu_quick(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);
void quant_tensor_sycl_floor(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);
void quant_tensor_sycl_ceil(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);
void quant_tensor_sycl_round(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);
void quant_tensor_sycl_trunc(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_arange(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

// fused UNARY(silu|sigmoid|softplus) + MUL; see quant_tensor_sycl_can_fuse() for the accepted shapes
void quant_tensor_sycl_op_unary_mul_fused(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * unary_node, quant_tensor_tensor * mul_node);

// fused f32 ADD + UNARY(silu|sigmoid|softplus) + MUL with the bias and the scale broadcast
// over dim 0; see quant_tensor_sycl_can_fuse() for the accepted shapes
void quant_tensor_sycl_op_add_unary_mul_fused(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * add_node,
                                      quant_tensor_tensor * unary_node, quant_tensor_tensor * mul_node);

#endif // QUANT_TENSOR_SYCL_ELEMENTWISE_HPP
