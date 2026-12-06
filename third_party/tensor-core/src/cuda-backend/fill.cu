#include "fill.cuh"
#include "convert.cuh"

#define CUDA_FILL_BLOCK_SIZE 256

template <typename T>
static __global__ void fill_kernel(T * dst, const int64_t k, const T value) {
    const int64_t i = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    dst[i] = value;
}

void quant_tensor_cuda_op_fill(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst) {
    void * dst_d = dst->data;
    cudaStream_t stream = ctx.stream();

    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(dst));

    float value;
    memcpy(&value, dst->op_params, sizeof(float));

    const int64_t k = quant_tensor_nelements(dst);
    const int64_t num_blocks = (k + CUDA_FILL_BLOCK_SIZE - 1) / CUDA_FILL_BLOCK_SIZE;

    switch (dst->type) {
        case QUANT_TENSOR_TYPE_F32:
            fill_kernel<<<num_blocks, CUDA_FILL_BLOCK_SIZE, 0, stream>>>((float *)dst_d, k, value);
            break;
        case QUANT_TENSOR_TYPE_F16:
            fill_kernel<<<num_blocks, CUDA_FILL_BLOCK_SIZE, 0, stream>>>((half *)dst_d, k, quant_tensor_cuda_cast<half>(value));
            break;
        default:
            QUANT_TENSOR_ABORT("unsupported type");
    }
}
