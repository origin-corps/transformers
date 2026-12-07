// ============================================================================
// rpc_client.h - tensor-core RPC client probe shared by fusion-rpc (--probe)
// and the round-trip test.
//
// A probe is a genuine client round-trip, not a connect check: it registers
// the remote endpoint as an RPC backend device, asks the server for its
// device memory, allocates tensors in server memory, copies input data to
// the server, computes an element-wise add graph ON the server, and copies
// the result back for comparison against the locally computed expectation.
// Any mismatch, allocation failure, or unreachable endpoint is reported as a
// failed probe with the exact step that failed.
// ============================================================================
#pragma once

#include <cmath>
#include <string>
#include <vector>

extern "C" {
#include "quant_tensor.h"
#include "quant_tensor_alloc.h"
#include "quant_tensor_backend.h"
#include "quant_tensor_rpc.h"
}

namespace fusion_tools {

struct RpcProbeReport {
    bool        ok = false;
    std::string failed_step;   // empty when ok
    size_t      device_free = 0;
    size_t      device_total = 0;
    int         n_elems = 0;
    double      max_abs_err = 0.0;
};

// Runs one add(a, b) round-trip against the RPC backend at `endpoint`
// (device index 0). Returns 0 on success (report.ok == true), 1 on failure.
inline int rpc_probe(const std::string& endpoint, int n, RpcProbeReport& rep) {
    rep = RpcProbeReport{};
    rep.n_elems = n;
    auto fail = [&](const char* step) {
        rep.failed_step = step;
        return 1;
    };

    quant_tensor_backend_t backend =
        quant_tensor_backend_rpc_init(endpoint.c_str(), 0);
    if (!backend) return fail("rpc_init (endpoint unreachable or protocol mismatch)");

    quant_tensor_backend_rpc_get_device_memory(endpoint.c_str(), 0,
                                               &rep.device_free, &rep.device_total);
    if (rep.device_total == 0) {
        quant_tensor_backend_free(backend);
        return fail("get_device_memory (server reported no device memory)");
    }
    if (!quant_tensor_backend_rpc_buffer_type(endpoint.c_str(), 0)) {
        quant_tensor_backend_free(backend);
        return fail("rpc_buffer_type (server offered no buffer type)");
    }

    quant_tensor_init_params ip = {};
    ip.mem_size = quant_tensor_tensor_overhead() * 64 +
                  quant_tensor_graph_overhead_custom(16, false);
    ip.no_alloc = true;
    quant_tensor_context* ctx = quant_tensor_init(ip);
    if (!ctx) {
        quant_tensor_backend_free(backend);
        return fail("tensor_init");
    }

    std::vector<float> a((size_t)n), b((size_t)n), expected((size_t)n), got((size_t)n);
    for (int i = 0; i < n; i++) {
        a[(size_t)i] = 0.5f * (float)i - 3.0f;
        b[(size_t)i] = 1.25f - 0.25f * (float)i;
        expected[(size_t)i] = a[(size_t)i] + b[(size_t)i];
    }

    quant_tensor_tensor* ta = quant_tensor_new_tensor_1d(ctx, QUANT_TENSOR_TYPE_F32, n);
    quant_tensor_tensor* tb = quant_tensor_new_tensor_1d(ctx, QUANT_TENSOR_TYPE_F32, n);
    quant_tensor_tensor* tc = quant_tensor_add(ctx, ta, tb);

    quant_tensor_backend_buffer_t buffer =
        quant_tensor_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) {
        quant_tensor_free(ctx);
        quant_tensor_backend_free(backend);
        return fail("alloc_ctx_tensors on RPC backend");
    }

    const size_t bytes = (size_t)n * sizeof(float);
    quant_tensor_backend_tensor_set(ta, a.data(), 0, bytes);
    quant_tensor_backend_tensor_set(tb, b.data(), 0, bytes);

    quant_tensor_cgraph* graph = quant_tensor_new_graph_custom(ctx, 16, false);
    quant_tensor_build_forward_expand(graph, tc);
    const enum quant_tensor_status st =
        quant_tensor_backend_graph_compute(backend, graph);
    if (st != QUANT_TENSOR_STATUS_SUCCESS) {
        quant_tensor_backend_buffer_free(buffer);
        quant_tensor_free(ctx);
        quant_tensor_backend_free(backend);
        return fail("graph_compute on RPC backend");
    }

    quant_tensor_backend_tensor_get(tc, got.data(), 0, bytes);
    double max_err = 0.0;
    for (int i = 0; i < n; i++)
        max_err = std::max(max_err, (double)std::fabs(got[(size_t)i] - expected[(size_t)i]));
    rep.max_abs_err = max_err;

    quant_tensor_backend_buffer_free(buffer);
    quant_tensor_free(ctx);
    quant_tensor_backend_free(backend);

    if (max_err > 1e-5) return fail("result mismatch vs local add(a, b)");
    rep.ok = true;
    return 0;
}

}  // namespace fusion_tools
