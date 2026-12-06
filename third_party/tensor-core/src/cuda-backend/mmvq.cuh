#include "common.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.

bool quant_tensor_cuda_should_use_mmvq(enum quant_tensor_type type, int cc, int64_t ne11);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(quant_tensor_type type, int cc);

void quant_tensor_cuda_mul_mat_vec_q(quant_tensor_backend_cuda_context & ctx,
    const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, const quant_tensor_tensor * ids, quant_tensor_tensor * dst, const quant_tensor_cuda_mm_fusion_args_host * fusion = nullptr);

void quant_tensor_cuda_op_mul_mat_vec_q(
    quant_tensor_backend_cuda_context & ctx,
    const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);
