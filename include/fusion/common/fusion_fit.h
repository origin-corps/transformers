#pragma once
// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/fit.h @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// Carries the fit status/row/report data types the router-facing code
// consumes. The measurement itself (loading a model + context with no
// allocation to probe device memory) needs core model/context parameter
// structs owned by the core slice, so the fit entry points below take the
// Fusion params + measured device data and are declared for the core
// slice to fill (see docs/fusion-common.md "unknowns").

#include "fusion/common/fusion_log.h"
#include "fusion/common/fusion_params.h"

#include <cstdint>
#include <string>
#include <vector>

enum fusion_params_fit_status {
    FUSION_PARAMS_FIT_STATUS_SUCCESS = 0,
    FUSION_PARAMS_FIT_STATUS_FAILURE = 1,
    FUSION_PARAMS_FIT_STATUS_ERROR   = 2,
};

struct fusion_device_memory_data {
    int64_t total;
    int64_t free;
    size_t  model;
    size_t  context;
    size_t  compute;
};

using fusion_device_memory_data_vec = std::vector<fusion_device_memory_data>;

struct fusion_memory_breakdown_row {
    enum kind_t { DEVICE, HOST, BUFFER_TYPE };

    kind_t      kind = DEVICE;
    std::string name;
    std::string description;
    int64_t     total = 0;
    int64_t     free  = 0;
    size_t      model   = 0;
    size_t      context = 0;
    size_t      compute = 0;
};

struct fusion_memory_reports {
    uint32_t n_ctx_train = 0;
    uint32_t n_ctx_max   = 0;
    uint32_t n_ctx_min   = 0;
    std::vector<fusion_memory_breakdown_row> info_max;
    std::vector<fusion_memory_breakdown_row> info_min;
};

// DEFERRED-CORE: fit fusion_params (n_gpu_layers / n_ctx / devices) to the
// supplied per-device free-memory margins. Returns SUCCESS without changes
// when params.fit_params is false.
fusion_params_fit_status fusion_fit_params(fusion_params & params,
                                           const fusion_device_memory_data_vec & devices);

void fusion_fit_print(const fusion_params & params);

std::vector<fusion_memory_breakdown_row> fusion_memory_breakdown_rows(const struct fusion_context * ctx);
void fusion_memory_breakdown_print(const struct fusion_context * ctx);

// DEFERRED-CORE: measure min/max context without allocating; throws on failure.
fusion_memory_reports fusion_measure_memory(fusion_params & params);
