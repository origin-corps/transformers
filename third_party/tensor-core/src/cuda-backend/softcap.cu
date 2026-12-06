#include "softcap.cuh"

static __global__ void softcap_f32(const float * x, float * dst, const float scale, const float softcap, const int k) {
    quant_tensor_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    quant_tensor_cuda_pdl_sync();
    dst[i] = tanhf(scale * x[i]) * softcap;
}

static void softcap_f32_cuda(const float * x, float * dst, const float scale, const float softcap, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    const quant_tensor_cuda_kernel_launch_params launch_params = quant_tensor_cuda_kernel_launch_params(num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
    quant_tensor_cuda_kernel_launch(softcap_f32, launch_params, x, dst, scale, softcap, k);
}

// fused QUANT_TENSOR_OP_SCALE + QUANT_TENSOR_UNARY_OP_TANH + QUANT_TENSOR_OP_SCALE
void quant_tensor_cuda_op_softcap(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst, quant_tensor_tensor * src) {
    const quant_tensor_tensor * src0 = src->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    QUANT_TENSOR_ASSERT(src0->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT( dst->type == QUANT_TENSOR_TYPE_F32);

    float scale;
    float softcap;
    memcpy(&scale,   (float *) src->op_params + 0, sizeof(float));
    memcpy(&softcap, (float *) dst->op_params + 0, sizeof(float));

    softcap_f32_cuda(src0_d, dst_d, scale, softcap, quant_tensor_nelements(src0), stream);
}
