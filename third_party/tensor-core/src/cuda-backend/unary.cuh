#pragma once
#include "common.cuh"

#define CUDA_NEG_BLOCK_SIZE 256
#define CUDA_STEP_BLOCK_SIZE 256
#define CUDA_GELU_BLOCK_SIZE 256
#define CUDA_SILU_BLOCK_SIZE 256
#define CUDA_SILU_BACK_BLOCK_SIZE 256
#define CUDA_TANH_BLOCK_SIZE 256
#define CUDA_RELU_BLOCK_SIZE 256
#define CUDA_SIGMOID_BLOCK_SIZE 256
#define CUDA_HARDSIGMOID_BLOCK_SIZE 256
#define CUDA_EXP_BLOCK_SIZE 256
#define CUDA_HARDSWISH_BLOCK_SIZE 256
#define CUDA_SQR_BLOCK_SIZE 256
#define CUDA_SQRT_BLOCK_SIZE 256
#define CUDA_SIN_BLOCK_SIZE 256
#define CUDA_COS_BLOCK_SIZE 256
#define CUDA_GLU_BLOCK_SIZE 256
#define CUDA_XIELU_BLOCK_SIZE 256

void quant_tensor_cuda_op_abs(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_sgn(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_neg(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_step(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_gelu(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_silu(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_silu_back(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_gelu_erf(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_gelu_quick(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_tanh(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_relu(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_sigmoid(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_hardsigmoid(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_exp(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_hardswish(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_leaky_relu(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_sqr(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_sqrt(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_sin(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_cos(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_log(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_expm1(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_softplus(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_elu(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_floor(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_ceil(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_round(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_trunc(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_reglu(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_geglu(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_swiglu(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_swiglu_oai(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_swiglu_clamp(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_geglu_erf(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_geglu_quick(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_xielu(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_cuda_op_unary_mul(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * unary_node, quant_tensor_tensor * mul_node);

void quant_tensor_cuda_op_relu_sqr(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * relu_node, quant_tensor_tensor * sqr_node);

__device__ __forceinline__ float quant_tensor_cuda_op_silu_single(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float quant_tensor_cuda_op_gelu_single(float x) {
    const float GELU_COEF_A    = 0.044715f;
    const float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;

    return 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * x * (1.0f + GELU_COEF_A * x * x)));
}

__device__ __forceinline__ float quant_tensor_cuda_op_swiglu_oai_single(float x, float g, float alpha = 1.702f, float limit = 7.0f) {
    x = fminf(x, limit);
    g = fmaxf(fminf(g, limit), -limit);

    float out_glu = x / (1.0f + expf(-x * alpha));
    out_glu = out_glu * (1.0f + g);
    return out_glu;
}

__device__ __forceinline__ float quant_tensor_cuda_op_swiglu_clamp_single(float gate, float up, float limit) {
    gate = fminf(gate, limit);
    up = fmaxf(fminf(up, limit), -limit);

    return quant_tensor_cuda_op_silu_single(gate) * up;
}

__device__ __forceinline__ float quant_tensor_cuda_op_glu_single(quant_tensor_glu_op op, float gate, float up, float limit) {
    switch (op) {
        case QUANT_TENSOR_GLU_OP_SWIGLU:
            return up * quant_tensor_cuda_op_silu_single(gate);
        case QUANT_TENSOR_GLU_OP_GEGLU:
            return up * quant_tensor_cuda_op_gelu_single(gate);
        case QUANT_TENSOR_GLU_OP_SWIGLU_OAI:
            return quant_tensor_cuda_op_swiglu_oai_single(gate, up);
        case QUANT_TENSOR_GLU_OP_SWIGLU_CLAMP:
            return quant_tensor_cuda_op_swiglu_clamp_single(gate, up, limit);
        default:
            return up * gate;
    }
}
