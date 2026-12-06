#include "internal-ops.cuh"

#define CUDA_SAXPY_BLOCK_SIZE 256

// dst = a*x + y
static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool quant_tensor_cuda_internal_saxpy_supported(const quant_tensor_tensor * op) {
    const quant_tensor_tensor * x = op->src[0];
    const quant_tensor_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == QUANT_TENSOR_TYPE_F32 && y->type == QUANT_TENSOR_TYPE_F32 && op->type == QUANT_TENSOR_TYPE_F32 &&
        quant_tensor_are_same_shape(x, op) && quant_tensor_are_same_shape(y, op) &&
        quant_tensor_is_contiguous(x) && quant_tensor_is_contiguous(y) && quant_tensor_is_contiguous(op);
}

static void quant_tensor_cuda_internal_saxpy(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst) {
    const quant_tensor_tensor * x = dst->src[0];
    const quant_tensor_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[QUANT_TENSOR_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = quant_tensor_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

struct quant_tensor_cuda_internal_op {
    const char * id;
    bool (*supported)(const quant_tensor_tensor * op);
    void (*forward)(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);
};

static const quant_tensor_cuda_internal_op quant_tensor_cuda_internal_ops[] = {
    { "quant_tensor_internal_saxpy", quant_tensor_cuda_internal_saxpy_supported, quant_tensor_cuda_internal_saxpy },
};

static const quant_tensor_cuda_internal_op * quant_tensor_cuda_internal_op_find(const quant_tensor_tensor * op) {
    const char * id = quant_tensor_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const quant_tensor_cuda_internal_op & iop : quant_tensor_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool quant_tensor_cuda_internal_op_supported(const quant_tensor_tensor * op) {
    const quant_tensor_cuda_internal_op * iop = quant_tensor_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(op);
}

bool quant_tensor_cuda_op_internal(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst) {
    const quant_tensor_cuda_internal_op * iop = quant_tensor_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}
