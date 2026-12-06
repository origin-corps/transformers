#include "quant_tensor_remoting.h"

static quant_tensor_backend_buffer_t quant_tensor_backend_remoting_buffer_type_alloc_buffer(quant_tensor_backend_buffer_type_t buft,
                                                                            size_t                     size) {
    virtgpu * gpu = BUFT_TO_GPU(buft);

    quant_tensor_backend_remoting_buffer_context * context = (quant_tensor_backend_remoting_buffer_context *) malloc(sizeof(*context));
    if (!context) {
        QUANT_TENSOR_ABORT(QUANT_TENSOR_VIRTGPU "%s: Couldn't allocate the buffer context ...", __func__);
    }

    context->gpu = gpu;

    bool async__unused, host_buffer__unused, events__unused, mmap_support__unused;
    bool buffer_from_host_ptr;
    apir_device_get_props(gpu, &async__unused, &host_buffer__unused, &buffer_from_host_ptr, &events__unused, &mmap_support__unused);

    if (buffer_from_host_ptr) {
        context->apir_context = apir_device_buffer_from_ptr(gpu, size, size);
        context->base         = context->apir_context.shmem.mmap_ptr;
        context->is_from_ptr  = true;
    } else {
        context->apir_context = apir_buffer_type_alloc_buffer(gpu, gpu->cached_buffer_type.host_handle, size);
        context->is_from_ptr  = false;
        context->base         = NULL;
    }

    quant_tensor_backend_buffer_t buffer =
        quant_tensor_backend_buffer_init(buft, quant_tensor_backend_remoting_buffer_interface, (void *) context, size);

    return buffer;
}

static const char * quant_tensor_backend_remoting_buffer_type_get_name(quant_tensor_backend_buffer_type_t buft) {
    virtgpu * gpu = BUFT_TO_GPU(buft);

    // Return the prefixed name that was built once during initialization
    return gpu->cached_buffer_type.name;
}

static size_t quant_tensor_backend_remoting_buffer_type_get_alignment(quant_tensor_backend_buffer_type_t buft) {
    virtgpu * gpu = BUFT_TO_GPU(buft);

    return gpu->cached_buffer_type.alignment;
}

static size_t quant_tensor_backend_remoting_buffer_type_get_max_size(quant_tensor_backend_buffer_type_t buft) {
    virtgpu * gpu = BUFT_TO_GPU(buft);

    return gpu->cached_buffer_type.max_size;
}

static size_t quant_tensor_backend_remoting_buffer_type_get_alloc_size(quant_tensor_backend_buffer_type_t buft,
                                                               const quant_tensor_tensor *        tensor) {
    virtgpu * gpu = BUFT_TO_GPU(buft);

    if (tensor->buffer == NULL || !tensor->buffer->context ||
        !buft->device->iface.supports_buft(buft->device, tensor->buffer->buft)) {
        return quant_tensor_nbytes(tensor);
    }

    return apir_buffer_type_get_alloc_size(gpu, gpu->cached_buffer_type.host_handle, tensor);
}

const quant_tensor_backend_buffer_type_i quant_tensor_backend_remoting_buffer_type_interface = {
    /* .get_name            = */ quant_tensor_backend_remoting_buffer_type_get_name,
    /* .alloc_buffer        = */ quant_tensor_backend_remoting_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ quant_tensor_backend_remoting_buffer_type_get_alignment,
    /* .get_max_size        = */ quant_tensor_backend_remoting_buffer_type_get_max_size,
    /* .get_alloc_size      = */ quant_tensor_backend_remoting_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

const quant_tensor_backend_buffer_type_i quant_tensor_backend_remoting_buffer_from_ptr_type_interface = {
    /* .get_name            = */ quant_tensor_backend_remoting_buffer_type_get_name,
    /* .alloc_buffer        = */ NULL,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ quant_tensor_backend_remoting_buffer_type_get_alignment,
    /* .get_max_size        = */ quant_tensor_backend_remoting_buffer_type_get_max_size,
    /* .get_alloc_size      = */ quant_tensor_backend_remoting_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};
