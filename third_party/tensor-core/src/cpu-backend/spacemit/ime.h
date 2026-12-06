#pragma once

#include "quant_tensor_alloc.h"

#ifdef __cplusplus
extern "C" {
#endif

quant_tensor_backend_buffer_type_t quant_tensor_backend_cpu_riscv64_spacemit_buffer_type(void);

void quant_tensor_backend_cpu_riscv64_spacemit_set_numa_thread_affinity(int thread_n);

void quant_tensor_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(int thread_n);

void * quant_tensor_backend_cpu_riscv64_spacemit_alloc_shared(size_t size, size_t alignment);

void quant_tensor_backend_cpu_riscv64_spacemit_free_shared(void * ptr);

#ifdef __cplusplus
}
#endif
