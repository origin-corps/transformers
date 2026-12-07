#pragma once
#include "common.cuh"

#define CUDA_DEQUANTIZE_BLOCK_SIZE 256

template<typename T>
using to_t_cuda_t = void (*)(const void * x, T * y, int64_t k, cudaStream_t stream);

typedef to_t_cuda_t<float> to_fp32_cuda_t;
typedef to_t_cuda_t<half> to_fp16_cuda_t;
typedef to_t_cuda_t<nv_bfloat16> to_bf16_cuda_t;

to_fp16_cuda_t quant_tensor_get_to_fp16_cuda(quant_tensor_type type);

to_bf16_cuda_t quant_tensor_get_to_bf16_cuda(quant_tensor_type type);

to_fp32_cuda_t quant_tensor_get_to_fp32_cuda(quant_tensor_type type);

// QT-UNVERIFIED-GPU more general support for non-contiguous inputs

template<typename T>
using to_t_nc_cuda_t = void (*)(const void * x, T * y,
    int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
    int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream);

typedef to_t_nc_cuda_t<float> to_fp32_nc_cuda_t;
typedef to_t_nc_cuda_t<half> to_fp16_nc_cuda_t;
typedef to_t_nc_cuda_t<nv_bfloat16> to_bf16_nc_cuda_t;

to_fp32_nc_cuda_t quant_tensor_get_to_fp32_nc_cuda(quant_tensor_type type);
to_fp16_nc_cuda_t quant_tensor_get_to_fp16_nc_cuda(quant_tensor_type type);
to_bf16_nc_cuda_t quant_tensor_get_to_bf16_nc_cuda(quant_tensor_type type);

// for ne01 contiguous rows of ne00 elements, converts only the rows in rows[0..n_rows) and row 0, negative entries are skipped
typedef void (*to_fp16_rows_cuda_t)(const void * x, half * y,
    int64_t ne00, int64_t ne01, const int32_t * rows, int64_t n_rows, cudaStream_t stream);

to_fp16_rows_cuda_t quant_tensor_get_to_fp16_rows_cuda(quant_tensor_type type);

template<typename dst_t, typename src_t>
 __host__ __device__ inline dst_t quant_tensor_cuda_cast(src_t x) {
    if constexpr (std::is_same_v<dst_t, src_t>) {
        return x;
    } else if constexpr (std::is_same_v<dst_t, quant_tensor_fp8_e4m3_t>) {
        return { quant_tensor_cuda_fp32_to_f8_e4m3(quant_tensor_cuda_cast<float>(x)) };
    } else if constexpr (std::is_same_v<src_t, quant_tensor_fp8_e4m3_t>) {
#if defined(FP8_AVAILABLE) && !defined(QUANT_TENSOR_USE_HIP) && !defined(QUANT_TENSOR_USE_MUSA)
#if CUDART_VERSION >= 13040
        if constexpr (std::is_same_v<dst_t, nv_bfloat16>) {
            return static_cast<nv_bfloat16>(__nv_cvt_fp8_to_bf16raw(x.bits, __NV_E4M3));
        }
#endif
        if constexpr (std::is_same_v<dst_t, half>) {
            return static_cast<half>(__nv_cvt_fp8_to_halfraw(x.bits, __NV_E4M3));
        }
#endif
        return quant_tensor_cuda_cast<dst_t>(quant_tensor_cuda_f8_e4m3_to_fp32(x.bits));
#if defined(FP8_AVAILABLE) && !defined(QUANT_TENSOR_USE_HIP) && !defined(QUANT_TENSOR_USE_MUSA)
    } else if constexpr (std::is_same_v<src_t, __nv_fp8x2_e4m3> && std::is_same_v<dst_t, nv_bfloat162>) {
#if CUDART_VERSION >= 13040
        return static_cast<nv_bfloat162>(__nv_cvt_fp8x2_to_bf162raw(x.__x, __NV_E4M3));
#else
        return make_bfloat162(
            quant_tensor_cuda_cast<nv_bfloat16>(quant_tensor_cuda_f8_e4m3_to_fp32(x.__x & 0xFF)),
            quant_tensor_cuda_cast<nv_bfloat16>(quant_tensor_cuda_f8_e4m3_to_fp32(x.__x >> 8)));
#endif
    } else if constexpr (std::is_same_v<src_t, __nv_fp8x2_e4m3> && std::is_same_v<dst_t, float2>) {
#if CUDART_VERSION >= 13040
        return quant_tensor_cuda_cast<float2>(quant_tensor_cuda_cast<nv_bfloat162>(x));
#else
        return __half22float2(static_cast<half2>(__nv_cvt_fp8x2_to_halfraw2(x.__x, __NV_E4M3)));
#endif
#endif
    } else if constexpr(std::is_same_v<dst_t, nv_bfloat16>) {
        return __float2bfloat16(float(x));
    } else if constexpr(std::is_same_v<src_t, nv_bfloat16>) {
        return __bfloat162float(x);
    } else if constexpr(std::is_same_v<src_t, float2> && std::is_same_v<dst_t, half2>) {
        return __float22half2_rn(x);
    } else if constexpr(std::is_same_v<src_t, nv_bfloat162> && std::is_same_v<dst_t, float2>) {
#ifdef QUANT_TENSOR_USE_HIP
        return make_float2(__bfloat162float(__low2bfloat16(x)), __bfloat162float(__high2bfloat16(x)));
#else
#if !defined(QUANT_TENSOR_USE_MUSA) && __CUDA_ARCH__ >= 800
        return __bfloat1622float2(x);
#else
        return make_float2(__bfloat162float(x.x), __bfloat162float(x.y));
#endif // !defined(QUANT_TENSOR_USE_MUSA) && __CUDA_ARCH__ >= 800
#endif // QUANT_TENSOR_USE_HIP
    } else if constexpr(std::is_same_v<src_t, float2> && std::is_same_v<dst_t, nv_bfloat162>) {
        // bypass compile error on cuda 12.0.1
#ifdef QUANT_TENSOR_USE_HIP
        return __float22bfloat162_rn(x);
#else
        return {x.x, x.y};
#endif // QUANT_TENSOR_USE_HIP
    } else if constexpr(std::is_same_v<dst_t, int32_t>) {
        return int32_t(x);
    } else {
        return float(x);
    }
}
