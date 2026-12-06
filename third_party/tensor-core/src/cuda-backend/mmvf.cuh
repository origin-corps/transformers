#include "common.cuh"

#define MMVF_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVF kernels.

void quant_tensor_cuda_mul_mat_vec_f(quant_tensor_backend_cuda_context & ctx, const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, const quant_tensor_tensor * ids, quant_tensor_tensor * dst,
    const quant_tensor_cuda_mm_fusion_args_host * fusion = nullptr);

void quant_tensor_cuda_op_mul_mat_vec_f(
    quant_tensor_backend_cuda_context & ctx,
    const quant_tensor_tensor * src0, const quant_tensor_tensor * src1, quant_tensor_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

bool quant_tensor_cuda_should_use_mmvf(const quant_tensor_tensor * src0, quant_tensor_type type_src1, int cc, int warp_size, int64_t ne11, bool mul_mat_id);
