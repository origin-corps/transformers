#include "quant_tensor_remoting.h"

#include <mutex>

static const char * quant_tensor_backend_remoting_device_get_name(quant_tensor_backend_dev_t dev) {
    virtgpu * gpu = DEV_TO_GPU(dev);

    // Return the prefixed name that was built once during initialization
    return gpu->cached_device_info.name;
}

static const char * quant_tensor_backend_remoting_device_get_description(quant_tensor_backend_dev_t dev) {
    virtgpu * gpu = DEV_TO_GPU(dev);

    // Return the pre-cached description from the virtgpu structure
    return gpu->cached_device_info.description;
}

static enum quant_tensor_backend_dev_type quant_tensor_backend_remoting_device_get_type(quant_tensor_backend_dev_t dev) {
    virtgpu * gpu = DEV_TO_GPU(dev);

    return (enum quant_tensor_backend_dev_type) gpu->cached_device_info.type;
}

static void quant_tensor_backend_remoting_device_get_memory(quant_tensor_backend_dev_t dev, size_t * free, size_t * total) {
    virtgpu * gpu = DEV_TO_GPU(dev);

    *free  = gpu->cached_device_info.memory_free;
    *total = gpu->cached_device_info.memory_total;
}

static bool quant_tensor_backend_remoting_device_supports_op(quant_tensor_backend_dev_t dev, const quant_tensor_tensor * op) {
    if (quant_tensor_flash_attn_ext_has_bias(op)) {
        return false;
    }

    if ((op->op == QUANT_TENSOR_OP_ROPE || op->op == QUANT_TENSOR_OP_ROPE_BACK) &&
        !quant_tensor_rope_get_truncate(op)) {
        return false;
    }
#if USE_ALWAYS_TRUE_SUPPORTS_OP == 1
    /* quant-tensor-rpc cheats it like this */
    /* with the current implementation of serialize_tensor, the src/view aren't properly passed */
    UNUSED(dev);

    return true;
#else
    virtgpu * gpu = DEV_TO_GPU(dev);

    return apir_device_supports_op(gpu, op);
#endif
}

static bool quant_tensor_backend_remoting_device_supports_buft(quant_tensor_backend_dev_t dev, quant_tensor_backend_buffer_type_t buft) {
    bool supported = buft->device == dev;

    return supported;
}

static bool quant_tensor_backend_remoting_device_offload_op(quant_tensor_backend_dev_t dev, const quant_tensor_tensor * op) {
    UNUSED(dev);
    UNUSED(op);

    return false;
}

static void quant_tensor_backend_remoting_device_get_props(quant_tensor_backend_dev_t dev, quant_tensor_backend_dev_props * props) {
    props->name        = quant_tensor_backend_remoting_device_get_name(dev);
    props->description = quant_tensor_backend_remoting_device_get_description(dev);
    props->type        = quant_tensor_backend_remoting_device_get_type(dev);
    quant_tensor_backend_remoting_device_get_memory(dev, &props->memory_free, &props->memory_total);

    virtgpu * gpu = DEV_TO_GPU(dev);
    apir_device_get_props(gpu, &props->caps.async, &props->caps.host_buffer, &props->caps.buffer_from_host_ptr,
                          &props->caps.events, &props->caps.mmap_support);

    props->caps.buffer_from_host_ptr = false;
    props->caps.async                = false;
    props->caps.events               = false;
}

quant_tensor_backend_buffer_type_t quant_tensor_backend_remoting_device_get_buffer_type(quant_tensor_backend_dev_t dev) {
    virtgpu * gpu = DEV_TO_GPU(dev);

    static std::atomic<bool>        initialized = false;
    static quant_tensor_backend_buffer_type buft;

    if (!initialized) {
        static std::mutex           mutex;
        std::lock_guard<std::mutex> lock(mutex);

        if (!initialized) {
            buft = {
                /* .iface    = */ quant_tensor_backend_remoting_buffer_type_interface,
                /* .device   = */ dev,
                /* .context  = */ (void *) gpu->cached_buffer_type.host_handle,
            };
            initialized = true;
        }
    }

    return &buft;
}

static quant_tensor_backend_buffer_type_t quant_tensor_backend_remoting_device_get_buffer_from_ptr_type(quant_tensor_backend_dev_t dev) {
    virtgpu * gpu = DEV_TO_GPU(dev);

    static std::atomic<bool>        initialized = false;
    static quant_tensor_backend_buffer_type buft;

    if (!initialized) {
        static std::mutex           mutex;
        std::lock_guard<std::mutex> lock(mutex);

        if (!initialized) {
            buft = {
                /* .iface    = */ quant_tensor_backend_remoting_buffer_from_ptr_type_interface,
                /* .device   = */ dev,
                /* .context  = */ (void *) gpu->cached_buffer_type.host_handle,
            };
            initialized = true;
        }
    }

    return &buft;
}

static quant_tensor_backend_buffer_t quant_tensor_backend_remoting_device_buffer_from_ptr(quant_tensor_backend_dev_t dev,
                                                                          void *             ptr,
                                                                          size_t             size,
                                                                          size_t             max_tensor_size) {
    virtgpu * gpu = DEV_TO_GPU(dev);

    quant_tensor_backend_remoting_buffer_context * context = (quant_tensor_backend_remoting_buffer_context *) malloc(sizeof(*context));
    if (!context) {
        QUANT_TENSOR_ABORT(QUANT_TENSOR_VIRTGPU "%s: Couldn't allocate the buffer context ...", __func__);
    }

    context->gpu          = gpu;
    context->apir_context = apir_device_buffer_from_ptr(gpu, size, max_tensor_size);
    context->base         = ptr;
    context->is_from_ptr  = true;

    quant_tensor_backend_buffer_t buffer =
        quant_tensor_backend_buffer_init(quant_tensor_backend_remoting_device_get_buffer_from_ptr_type(dev),
                                 quant_tensor_backend_remoting_buffer_from_ptr_interface, (void *) context, size);

    return buffer;
}

const quant_tensor_backend_device_i quant_tensor_backend_remoting_device_interface = {
    /* .get_name             = */ quant_tensor_backend_remoting_device_get_name,
    /* .get_description      = */ quant_tensor_backend_remoting_device_get_description,
    /* .get_memory           = */ quant_tensor_backend_remoting_device_get_memory,
    /* .get_type             = */ quant_tensor_backend_remoting_device_get_type,
    /* .get_props            = */ quant_tensor_backend_remoting_device_get_props,
    /* .init_backend         = */ quant_tensor_backend_remoting_device_init,
    /* .get_buffer_type      = */ quant_tensor_backend_remoting_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ quant_tensor_backend_remoting_device_buffer_from_ptr,
    /* .supports_op          = */ quant_tensor_backend_remoting_device_supports_op,
    /* .supports_buft        = */ quant_tensor_backend_remoting_device_supports_buft,
    /* .offload_op           = */ quant_tensor_backend_remoting_device_offload_op,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};
