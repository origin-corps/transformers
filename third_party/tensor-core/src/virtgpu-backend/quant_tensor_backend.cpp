#include "../../include/quant_tensor_virtgpu.h"
#include "quant_tensor_remoting.h"

static const char * quant_tensor_backend_remoting_get_name(quant_tensor_backend_t backend) {
    UNUSED(backend);

    return "API Remoting backend";
}

static void quant_tensor_backend_remoting_free(quant_tensor_backend_t backend) {
    delete backend;
}

static quant_tensor_status quant_tensor_backend_remoting_graph_compute(quant_tensor_backend_t backend, quant_tensor_cgraph * cgraph) {
    virtgpu * gpu = DEV_TO_GPU(backend->device);

    return apir_backend_graph_compute(gpu, cgraph);
}

static void quant_tensor_backend_remoting_graph_optimize(quant_tensor_backend_t backend, quant_tensor_cgraph * cgraph, quant_tensor_backend_graph_optimize_params * params) {
    UNUSED(params);
    virtgpu * gpu = DEV_TO_GPU(backend->device);
#if true
    UNUSED(gpu);
    UNUSED(cgraph);
#else
    // not working yet

    apir_backend_graph_optimize(gpu, cgraph);
#endif
}

static quant_tensor_backend_i quant_tensor_backend_remoting_interface = {
    /* .get_name                = */ quant_tensor_backend_remoting_get_name,
    /* .free                    = */ quant_tensor_backend_remoting_free,
    /* .set_tensor_async        = */ NULL,  // quant_tensor_backend_remoting_set_tensor_async,
    /* .get_tensor_async        = */ NULL,  // quant_tensor_backend_remoting_get_tensor_async,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,  // quant_tensor_backend_remoting_cpy_tensor_async,
    /* .synchronize             = */ NULL,  // quant_tensor_backend_remoting_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ quant_tensor_backend_remoting_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ quant_tensor_backend_remoting_graph_optimize,
};

static quant_tensor_guid_t quant_tensor_backend_remoting_guid() {
    static quant_tensor_guid guid = { 0xb8, 0xf7, 0x4f, 0x86, 0x14, 0x03, 0x86, 0x02,
                              0x91, 0xc8, 0xdd, 0xe9, 0x02, 0x3f, 0xc0, 0x2b };

    return &guid;
}

quant_tensor_backend_t quant_tensor_backend_remoting_device_init(quant_tensor_backend_dev_t dev, const char * params) {
    UNUSED(params);

    quant_tensor_backend_remoting_device_context * ctx = (quant_tensor_backend_remoting_device_context *) dev->context;

    quant_tensor_backend_t remoting_backend = new quant_tensor_backend{
        /* .guid      = */ quant_tensor_backend_remoting_guid(),
        /* .interface = */ quant_tensor_backend_remoting_interface,
        /* .device    = */ quant_tensor_backend_reg_dev_get(quant_tensor_backend_virtgpu_reg(), ctx->device),
        /* .context   = */ ctx,
    };

    return remoting_backend;
}
