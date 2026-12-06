#include "et-backend-memops.h"

#include "et-backend-kernels.h"
#include "quant_tensor_impl.h"

// Kernel parameter structure for memset operation
struct memset_params {
    uint32_t op_type;  // QUANT_TENSOR_ET_MEMOP_MEMSET
    uint32_t value;    // Value to set (extended to uint32_t for alignment)
    void *   dst_ptr;  // Destination device pointer
    size_t   size;     // Number of bytes to set
};

bool quant_tensor_et_memset(quant_tensor_backend_et_device_context * dev_ctx, void * dst_ptr, uint8_t value, size_t size) {
    if (!dev_ctx || !dst_ptr || size == 0) {
        QUANT_TENSOR_LOG_ERROR("ET: Invalid memset parameters\n");
        return false;
    }

    // Prepare kernel parameters
    memset_params params;
    params.op_type = QUANT_TENSOR_ET_MEMOP_MEMSET;
    params.value   = value;
    params.dst_ptr = dst_ptr;
    params.size    = size;

    // Launch memops kernel (will lazy-load if not already loaded)
    bool success = quant_tensor_et_launch_kernel(dev_ctx, "memops", &params, sizeof(params));

    if (!success) {
        QUANT_TENSOR_LOG_ERROR("ET: memset kernel launch failed\n");
        return false;
    }

    return true;
}
