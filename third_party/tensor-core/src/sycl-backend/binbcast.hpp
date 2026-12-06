#ifndef QUANT_TENSOR_SYCL_BINBCAST_HPP
#define QUANT_TENSOR_SYCL_BINBCAST_HPP
#include "common.hpp"


static __dpct_inline__ float op_repeat(const float a, const float b) {
    return b;
    QUANT_TENSOR_UNUSED(a);
}

static __dpct_inline__ float op_add(const float a, const float b) {
    return a + b;
}

static __dpct_inline__ float op_sub(const float a, const float b) {
    return a - b;
}

static __dpct_inline__ float op_mul(const float a, const float b) {
    return a * b;
}

static __dpct_inline__ float op_div(const float a, const float b) {
    return a / b;
}

void quant_tensor_sycl_add(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_sub(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_mul(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_div(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_repeat(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_op_add_add_fused(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * add0, quant_tensor_tensor * add1);

// Type combinations the standalone SYCL add() kernel can run. Fused ADD+ADD
// uses the same set; anything else falls back to two add() launches.
inline bool quant_tensor_sycl_add_kernel_supports(enum quant_tensor_type src0, enum quant_tensor_type src1, enum quant_tensor_type dst) {
    if (src0 == QUANT_TENSOR_TYPE_F32 && src1 == QUANT_TENSOR_TYPE_F32 && dst == QUANT_TENSOR_TYPE_F32) {
        return true;
    }
    if (src0 == QUANT_TENSOR_TYPE_F16 && src1 == QUANT_TENSOR_TYPE_F16 && dst == QUANT_TENSOR_TYPE_F16) {
        return true;
    }
    if (src0 == QUANT_TENSOR_TYPE_F16 && src1 == QUANT_TENSOR_TYPE_F32 && dst == QUANT_TENSOR_TYPE_F16) {
        return true;
    }
    if (src0 == QUANT_TENSOR_TYPE_I32 && src1 == QUANT_TENSOR_TYPE_I32 && dst == QUANT_TENSOR_TYPE_I32) {
        return true;
    }
    if (src0 == QUANT_TENSOR_TYPE_I16 && src1 == QUANT_TENSOR_TYPE_I16 && dst == QUANT_TENSOR_TYPE_I16) {
        return true;
    }
#ifdef QUANT_TENSOR_SYCL_HAS_BF16
    if (src0 == QUANT_TENSOR_TYPE_BF16 && src1 == QUANT_TENSOR_TYPE_BF16 && dst == QUANT_TENSOR_TYPE_BF16) {
        return true;
    }
    if (src0 == QUANT_TENSOR_TYPE_BF16 && src1 == QUANT_TENSOR_TYPE_F32 && dst == QUANT_TENSOR_TYPE_BF16) {
        return true;
    }
#endif
    return false;
}

#endif //QUANT_TENSOR_SYCL_BINBCAST_HPP

