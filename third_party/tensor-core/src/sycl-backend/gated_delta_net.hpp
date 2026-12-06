#pragma once

#include <sycl/sycl.hpp>
#include "dpct/helper.hpp"
#include "common.hpp"
#include "quant_tensor.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct quant_tensor_sycl_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)

    // replay: the cpys of the k, v, g, beta inputs into the pending rows, null when not fused
    float * in_dst[4] = {};
    int64_t in_nb2[4] = {}; // token stride in elements
    int64_t in_nb3[4] = {}; // seq stride in elements
};

void quant_tensor_sycl_op_gated_delta_net(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);
void quant_tensor_sycl_gated_delta_net(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see quant_tensor_sycl_try_gdn_cache_fusion)
void quant_tensor_sycl_op_gated_delta_net_fused_cache(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst,
                                              quant_tensor_sycl_gated_delta_net_fused_cache cache);
