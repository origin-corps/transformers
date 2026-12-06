#pragma once

#include "et-backend-common.h"

#include <string>
#include <utility>
#include <vector>

#define ET_TRACE_BUFFER_SIZE (1024 * 1024 * 8UL)

// Load kernel from file or embedded data and store handle in device context
// Returns true on success, false on failure
//
// Loading strategy:
// - If QUANT_TENSOR_ET_KERNELS_PATH env var is set: tries to load from ${QUANT_TENSOR_ET_KERNELS_PATH}/${kernel_name}.elf
// - If file not found or env var not set: falls back to embedded kernel data
// - Returns false if kernel cannot be loaded from either source
//
// Kernel is loaded using the device's default stream
bool quant_tensor_et_load_kernel(quant_tensor_backend_et_device_context * dev_ctx, const std::string & kernel_name);

// Launch kernel with parameters on device's default stream
// Performs lazy loading: automatically loads kernel if not already loaded
// Kernel path: ${QUANT_TENSOR_ET_KERNELS_PATH}/${kernel_name}.elf (default: /opt/et/quant_tensor/kernels/)
// Returns true on success, false on failure
// Execution is synchronous - waits for completion
bool quant_tensor_et_launch_kernel(quant_tensor_backend_et_device_context * dev_ctx,
                           const std::string &              kernel_name,
                           void *                           params,
                           size_t                           params_size,
                           uint64_t                         shire_mask       = 0xFFFFFFFF,
                           bool                             enable_print     = false,
                           bool                             sync_error_check = false);

void quant_tensor_et_uberkernel_begin_graph(quant_tensor_backend_et_uberkernel_context * uk_ctx);
bool quant_tensor_et_uberkernel_end_graph(quant_tensor_backend_et_device_context * dev_ctx);
void quant_tensor_et_uberkernel_abort_graph(quant_tensor_backend_et_uberkernel_context * uk_ctx);
bool quant_tensor_et_uberkernel_failed(const quant_tensor_backend_et_uberkernel_context * uk_ctx);

// Unload kernel from device and free resources
// Safe to call even if kernel not loaded
void quant_tensor_et_unload_kernel(quant_tensor_backend_et_device_context * dev_ctx, const std::string & kernel_name);

// Unload all kernels from device context
// Called during device cleanup
void quant_tensor_et_unload_all_kernels(quant_tensor_backend_et_device_context * dev_ctx);

std::vector<std::pair<std::string, rt::KernelId>> quant_tensor_et_get_loaded_kernels(quant_tensor_backend_et_device_context * dev_ctx);
