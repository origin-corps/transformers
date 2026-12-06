#include "sum.cuh"
#include "sumrows.cuh"

#ifdef QUANT_TENSOR_CUDA_USE_CUB
#include <cub/cub.cuh>
using namespace cub;
#endif  // QUANT_TENSOR_CUDA_USE_CUB

#include <cstdint>

void sum_f32_cuda(quant_tensor_cuda_pool & pool, const float * x, float * dst, const int64_t ne, cudaStream_t stream) {
#ifdef QUANT_TENSOR_CUDA_USE_CUB
    size_t tmp_size = 0;
    DeviceReduce::Sum(nullptr,       tmp_size, x, dst, ne, stream);
    quant_tensor_cuda_pool_alloc<uint8_t> tmp_alloc(pool, tmp_size);
    DeviceReduce::Sum(tmp_alloc.ptr, tmp_size, x, dst, ne, stream);
#else
    // Use (inefficient) sum_rows implementation as a fallback.
    // For AMD there is rocPRIM which could be used as a drop-in replacement via hipcub but this would require C++11 -> C++14.
    sum_rows_f32_cuda(x, dst, ne, 1, stream);
    QUANT_TENSOR_UNUSED(pool);
#endif // QUANT_TENSOR_CUDA_USE_CUB
}

void quant_tensor_cuda_op_sum(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst) {
    const quant_tensor_tensor * src0 = dst->src[0];

    QUANT_TENSOR_ASSERT(src0->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT( dst->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguously_allocated(src0));

    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;

    const int64_t ne = quant_tensor_nelements(src0);

    quant_tensor_cuda_pool & pool = ctx.pool();
    cudaStream_t stream = ctx.stream();

    sum_f32_cuda(pool, src0_d, dst_d, ne, stream);
}
