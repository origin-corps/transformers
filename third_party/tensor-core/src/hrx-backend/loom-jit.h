#pragma once

#include "hrx_runtime.h"

#include <cstddef>
#include <cstdint>
#include <vector>

// Shapes go to kernels as launch scalars. Thus each kernel and config pair compiles only one time.

struct quant_tensor_hrx_loom_jit;
struct quant_tensor_hrx_loom_launch_program;

struct quant_tensor_hrx_loom_source {
    const void * data       = nullptr;
    size_t       size       = 0;
    const char * identifier = nullptr;
};

struct quant_tensor_hrx_loom_config_binding {
    const char * key   = nullptr;
    const char * value = nullptr;
};

struct quant_tensor_hrx_loom_compile_options {
    quant_tensor_hrx_loom_source                 source;
    const quant_tensor_hrx_loom_source *         deps     = nullptr;
    size_t                               n_deps   = 0;
    const quant_tensor_hrx_loom_config_binding * config   = nullptr;
    size_t                               n_config = 0;
    const char *                         symbol   = nullptr;
};

struct quant_tensor_hrx_loom_launch_config {
    uint32_t workgroup_count[3] = { 0, 0, 0 };
    uint32_t workgroup_size[3]  = { 0, 0, 0 };
    uint32_t subgroup_size      = 0;
};

struct quant_tensor_hrx_loom_compile_result {
    std::vector<uint8_t>           hsaco;
    quant_tensor_hrx_loom_launch_program * launch = nullptr; // On success, the caller owns this.
};

// processor: the device architecture. kernel_target: the AMDGPU target of @quant_tensor_wave32 and @quant_tensor_wave64.
hrx_status_t quant_tensor_hrx_loom_jit_create(const char * processor, const char * kernel_target, quant_tensor_hrx_loom_jit ** out_jit);
void         quant_tensor_hrx_loom_jit_free(quant_tensor_hrx_loom_jit * jit);

// Not thread safe. Callers must lock each jit.
hrx_status_t quant_tensor_hrx_loom_compile(quant_tensor_hrx_loom_jit *                   jit,
                                   const quant_tensor_hrx_loom_compile_options * options,
                                   quant_tensor_hrx_loom_compile_result *        out_result);

void         quant_tensor_hrx_loom_launch_program_free(quant_tensor_hrx_loom_launch_program * program);
hrx_status_t quant_tensor_hrx_loom_launch_program_eval(quant_tensor_hrx_loom_launch_program * program,
                                               const int64_t *                workload,
                                               size_t                         n_workload,
                                               quant_tensor_hrx_loom_launch_config *  out_config);
