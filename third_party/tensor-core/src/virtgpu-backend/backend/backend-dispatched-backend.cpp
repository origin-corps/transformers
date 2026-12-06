#include "backend-dispatched.h"
#include "backend-virgl-apir.h"
#include "quant_tensor_backend_impl.h"
#include "quant_tensor_backend.h"
#include "quant_tensor_impl.h"
#include "shared/apir_backend.h"

#include <cstdint>

static uint32_t validate_graph_operation(size_t cgraph_size, uint32_t shmem_res_id, const char * operation) {
    if (cgraph_size == 0) {
        QUANT_TENSOR_LOG_ERROR(QUANT_TENSOR_VIRTGPU_BCK "%s: Zero-size computation graph\n", operation);
        return 1;
    }

    // place-holder: validate that the size of shmem_res_id is <= cgraph_size
    // need to add another method in the Virgl->APIR callback interface
    QUANT_TENSOR_UNUSED(shmem_res_id);

    return 0;  // Valid
}

uint32_t backend_backend_graph_compute(apir_encoder * enc, apir_decoder * dec, virgl_apir_context * ctx) {
    QUANT_TENSOR_UNUSED(ctx);

    static bool async_backend_initialized = false;
    static bool async_backend;

    if (!async_backend_initialized) {
        quant_tensor_backend_dev_props props;

        dev->iface.get_props(dev, &props);
        async_backend             = props.caps.async;
        async_backend_initialized = true;
    }

    uint32_t shmem_res_id;
    apir_decode_virtgpu_shmem_res_id(dec, &shmem_res_id);

    const void * shmem_data = ctx->iface->get_shmem_ptr(ctx->ctx_id, shmem_res_id);
    if (!shmem_data) {
        QUANT_TENSOR_LOG_ERROR(QUANT_TENSOR_VIRTGPU_BCK "%s: Couldn't get the shmem addr from virgl\n", __func__);
        apir_decoder_set_fatal(dec);
        return 1;
    }
    size_t cgraph_size;
    apir_decode_size_t(dec, &cgraph_size);

    if (validate_graph_operation(cgraph_size, shmem_res_id, __func__) != 0) {
        apir_decoder_set_fatal(dec);
        return 1;
    }

    apir_decoder secondary_dec = apir_new_decoder((const char *) shmem_data, cgraph_size);

    quant_tensor_cgraph * cgraph = apir_decode_quant_tensor_cgraph(&secondary_dec, cgraph_size);

    if (!cgraph || apir_decoder_get_fatal(&secondary_dec)) {
        QUANT_TENSOR_LOG_ERROR(QUANT_TENSOR_VIRTGPU_BCK "%s: Failed to deserialize computation graph\n", __func__);
        return 1;
    }

    if (cgraph->n_nodes < 0 || cgraph->n_leafs < 0) {
        QUANT_TENSOR_LOG_ERROR(QUANT_TENSOR_VIRTGPU_BCK "%s: Invalid negative node/leaf count: nodes=%d leafs=%d\n", __func__,
                       cgraph->n_nodes, cgraph->n_leafs);
        return 1;
    }

    quant_tensor_status status;
#if APIR_BACKEND_CHECK_SUPPORTS_OP == 1
    for (int idx = 0; idx < cgraph->n_nodes; idx++) {
        quant_tensor_tensor * op = quant_tensor_graph_node(cgraph, idx);
        if (dev->iface.supports_op(dev, op)) {
            continue;
        }
        QUANT_TENSOR_LOG_ERROR(QUANT_TENSOR_VIRTGPU_BCK "%s: Graph node %d (%s) not supported by the backend\n", __func__, idx,
                       quant_tensor_op_desc(op));

        status = QUANT_TENSOR_STATUS_ABORTED;
        apir_encode_quant_tensor_status(enc, &status);

        return 0;
    }
#endif

    // Check if backend is properly initialized
    if (!bck) {
        QUANT_TENSOR_LOG_ERROR(QUANT_TENSOR_VIRTGPU_BCK "%s: Backend not initialized (bck is null)\n", __func__);

        return 1;
    }

    status = bck->iface.graph_compute(bck, cgraph);

    if (async_backend && bck->iface.synchronize) {
        bck->iface.synchronize(bck);
    }

    apir_encode_quant_tensor_status(enc, &status);

    return 0;
}
