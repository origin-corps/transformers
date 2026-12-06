#pragma once

#define QUANT_TENSOR_COMMON_DECL_C
#include "quant_tensor_common.h"

#include "quant_tensor.h"

// QUANT_TENSOR internal header

#ifdef __cplusplus
extern "C" {
#endif

// NOTE: these functions are defined as QUANT_TENSOR_API because they used by the CPU backend

// Quantization
QUANT_TENSOR_API void quantize_row_q1_0_ref(const float * QUANT_TENSOR_RESTRICT x, block_q1_0 * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void quantize_row_q2_0_ref(const float * QUANT_TENSOR_RESTRICT x, block_q2_0 * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void quantize_row_q4_0_ref(const float * QUANT_TENSOR_RESTRICT x, block_q4_0 * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void quantize_row_q4_1_ref(const float * QUANT_TENSOR_RESTRICT x, block_q4_1 * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void quantize_row_q5_0_ref(const float * QUANT_TENSOR_RESTRICT x, block_q5_0 * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void quantize_row_q5_1_ref(const float * QUANT_TENSOR_RESTRICT x, block_q5_1 * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void quantize_row_q8_0_ref(const float * QUANT_TENSOR_RESTRICT x, block_q8_0 * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void quantize_row_q8_1_ref(const float * QUANT_TENSOR_RESTRICT x, block_q8_1 * QUANT_TENSOR_RESTRICT y, int64_t k);

QUANT_TENSOR_API void quantize_row_mxfp4_ref(const float * QUANT_TENSOR_RESTRICT x, block_mxfp4 * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void quantize_row_nvfp4_ref(const float * QUANT_TENSOR_RESTRICT x, block_nvfp4 * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void quantize_row_f8_e4m3_ref(const float * QUANT_TENSOR_RESTRICT x, quant_tensor_fp8_e4m3_t * QUANT_TENSOR_RESTRICT y, int64_t k);

QUANT_TENSOR_API void quantize_row_q2_K_ref(const float * QUANT_TENSOR_RESTRICT x, block_q2_K * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void quantize_row_q3_K_ref(const float * QUANT_TENSOR_RESTRICT x, block_q3_K * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void quantize_row_q4_K_ref(const float * QUANT_TENSOR_RESTRICT x, block_q4_K * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void quantize_row_q5_K_ref(const float * QUANT_TENSOR_RESTRICT x, block_q5_K * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void quantize_row_q6_K_ref(const float * QUANT_TENSOR_RESTRICT x, block_q6_K * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void quantize_row_q8_K_ref(const float * QUANT_TENSOR_RESTRICT x, block_q8_K * QUANT_TENSOR_RESTRICT y, int64_t k);

QUANT_TENSOR_API void quantize_row_tq1_0_ref(const float * QUANT_TENSOR_RESTRICT x, block_tq1_0 * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void quantize_row_tq2_0_ref(const float * QUANT_TENSOR_RESTRICT x, block_tq2_0 * QUANT_TENSOR_RESTRICT y, int64_t k);

QUANT_TENSOR_API void quantize_row_iq3_xxs_ref(const float * QUANT_TENSOR_RESTRICT x, block_iq3_xxs * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void quantize_row_iq4_nl_ref (const float * QUANT_TENSOR_RESTRICT x, block_iq4_nl  * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void quantize_row_iq4_xs_ref (const float * QUANT_TENSOR_RESTRICT x, block_iq4_xs  * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void quantize_row_iq3_s_ref  (const float * QUANT_TENSOR_RESTRICT x, block_iq3_s   * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void quantize_row_iq2_s_ref  (const float * QUANT_TENSOR_RESTRICT x, block_iq2_s   * QUANT_TENSOR_RESTRICT y, int64_t k);

// Dequantization
QUANT_TENSOR_API void dequantize_row_q1_0(const block_q1_0 * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_q2_0(const block_q2_0 * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_q4_0(const block_q4_0 * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_q4_1(const block_q4_1 * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_q5_0(const block_q5_0 * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_q5_1(const block_q5_1 * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_q8_0(const block_q8_0 * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
//QUANT_TENSOR_API void dequantize_row_q8_1(const block_q8_1 * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);

QUANT_TENSOR_API void dequantize_row_mxfp4(const block_mxfp4 * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_nvfp4(const block_nvfp4 * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_f8_e4m3(const quant_tensor_fp8_e4m3_t * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);

QUANT_TENSOR_API void dequantize_row_q2_K(const block_q2_K * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_q3_K(const block_q3_K * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_q4_K(const block_q4_K * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_q5_K(const block_q5_K * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_q6_K(const block_q6_K * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_q8_K(const block_q8_K * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);

QUANT_TENSOR_API void dequantize_row_tq1_0(const block_tq1_0 * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_tq2_0(const block_tq2_0 * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);

QUANT_TENSOR_API void dequantize_row_iq2_xxs(const block_iq2_xxs * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_iq2_xs (const block_iq2_xs  * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_iq2_s  (const block_iq2_s   * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_iq3_xxs(const block_iq3_xxs * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_iq1_s  (const block_iq1_s   * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_iq1_m  (const block_iq1_m   * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_iq4_nl (const block_iq4_nl  * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_iq4_xs (const block_iq4_xs  * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
QUANT_TENSOR_API void dequantize_row_iq3_s  (const block_iq3_s   * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);

// Quantization utilizing an importance matrix (a.k.a. "Activation aWare Quantization")
QUANT_TENSOR_API size_t quantize_iq2_xxs(const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_iq2_xs (const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_iq2_s  (const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_iq3_xxs(const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_iq1_s  (const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_iq1_m  (const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_iq4_nl (const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_iq4_xs (const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_iq3_s  (const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);

QUANT_TENSOR_API size_t quantize_tq1_0(const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_tq2_0(const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);

QUANT_TENSOR_API size_t quantize_q2_K(const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_q3_K(const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_q4_K(const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_q5_K(const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_q6_K(const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_q1_0(const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_q2_0(const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_q4_0(const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_q4_1(const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_q5_0(const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_q5_1(const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_q8_0(const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);

QUANT_TENSOR_API size_t quantize_mxfp4(const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_nvfp4(const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
QUANT_TENSOR_API size_t quantize_f8_e4m3(const float * QUANT_TENSOR_RESTRICT src, void * QUANT_TENSOR_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);

QUANT_TENSOR_API void iq2xs_init_impl(enum quant_tensor_type type);
QUANT_TENSOR_API void iq2xs_free_impl(enum quant_tensor_type type);
QUANT_TENSOR_API void iq3xs_init_impl(int grid_size);
QUANT_TENSOR_API void iq3xs_free_impl(int grid_size);

#ifdef __cplusplus
}
#endif
