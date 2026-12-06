#pragma once

#include "common.cuh"
#include "quant_tensor_backend_impl.h"

#include <cstddef>

// Opaque pipeline context -- owns all pinned buffers, streams, and events.
struct quant_tensor_cuda_ar_pipeline;

// Allocate a pipeline for n_devices GPUs.
// devices[] holds the GPU device IDs in rank order.
// Returns nullptr on allocation failure.
quant_tensor_cuda_ar_pipeline * quant_tensor_cuda_ar_pipeline_init(
    const int * devices, size_t n_devices);

// Release all resources owned by the pipeline.
void quant_tensor_cuda_ar_pipeline_free(quant_tensor_cuda_ar_pipeline * pipeline);

// Execute an in-place AllReduce (sum) across tensors[0..n_devices-1].
// tensors[i] must live on the device managed by backends[i] and be
// contiguous F32, F16, or BF16.
// Preconditions are checked by the CUDA comm dispatcher before calling this.
// Returns true once the reduction work has been enqueued successfully.
bool quant_tensor_cuda_ar_allreduce(
    quant_tensor_cuda_ar_pipeline * pipeline,
    quant_tensor_backend_t        * backends,
    quant_tensor_tensor           ** tensors);

