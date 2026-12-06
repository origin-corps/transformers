#include "common.cuh"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always the state row size, set in-kernel)
struct quant_tensor_cuda_ssm_scan_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots
};

void quant_tensor_cuda_op_ssm_scan(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst);

// same op, but writes the state snapshot(s) into the cache instead of dst (see quant_tensor_cuda_try_ssm_scan_cache_fusion)
void quant_tensor_cuda_op_ssm_scan_fused_cache(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst,
                                       quant_tensor_cuda_ssm_scan_fused_cache cache);
