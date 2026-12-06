#ifndef QUANT_TENSOR_SYCL_MEMTRACE_HPP
#define QUANT_TENSOR_SYCL_MEMTRACE_HPP

#include <cstddef>

#define QUANT_TENSOR_SYCL_MEMTRACE_TAG "[SYCL-MEMTRACE]"

enum quant_tensor_sycl_mem_type {
    QUANT_TENSOR_SYCL_MEM_BUFFER = 0,
    QUANT_TENSOR_SYCL_MEM_POOL_LEG,
    QUANT_TENSOR_SYCL_MEM_POOL_VMM,
    QUANT_TENSOR_SYCL_MEM_ASYNC,
    QUANT_TENSOR_SYCL_MEM_DIRECT,

    QUANT_TENSOR_SYCL_MEM_TYPE_COUNT,
};

bool quant_tensor_sycl_memtrace_enabled();

void quant_tensor_sycl_memtrace_add(quant_tensor_sycl_mem_type type, const void * ptr, size_t bytes);
void quant_tensor_sycl_memtrace_del(const void * ptr);

void quant_tensor_sycl_memtrace_report(const char * tag);
void quant_tensor_sycl_memtrace_report_device(const char * tag, int device, size_t dev_free, size_t dev_total);
void quant_tensor_sycl_memtrace_fail(quant_tensor_sycl_mem_type type, size_t bytes);

#endif  // QUANT_TENSOR_SYCL_MEMTRACE_HPP
