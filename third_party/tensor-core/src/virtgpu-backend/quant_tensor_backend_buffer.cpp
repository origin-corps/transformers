#include "quant_tensor_remoting.h"

#define BUFFER_TO_GPU(name) ((quant_tensor_backend_remoting_buffer_context *) (name)->context)->gpu

static void * quant_tensor_backend_remoting_buffer_get_base(quant_tensor_backend_buffer_t buffer) {
    quant_tensor_backend_remoting_buffer_context * context = (quant_tensor_backend_remoting_buffer_context *) buffer->context;
    if (context->base) {
        return context->base;
    }

    context->base = apir_buffer_get_base(BUFFER_TO_GPU(buffer), BUFFER_TO_APIR_CONTEXT(buffer));

    return context->base;
}

static void quant_tensor_backend_remoting_buffer_set_tensor(quant_tensor_backend_buffer_t buffer,
                                                    quant_tensor_tensor *         tensor,
                                                    const void *          data,
                                                    size_t                offset,
                                                    size_t                size) {
    virtgpu * gpu = BUFFER_TO_GPU(buffer);

    quant_tensor_backend_remoting_buffer_context * context = BUFFER_TO_QUANT_TENSOR_CONTEXT(buffer);
    if (context->is_from_ptr) {
        memcpy((char *) tensor->data + offset, data, size);
    } else {
        apir_buffer_set_tensor(gpu, BUFFER_TO_APIR_CONTEXT(buffer), tensor, data, offset, size);
    }

    return;
}

static void quant_tensor_backend_remoting_buffer_get_tensor(quant_tensor_backend_buffer_t buffer,
                                                    const quant_tensor_tensor *   tensor,
                                                    void *                data,
                                                    size_t                offset,
                                                    size_t                size) {
    virtgpu *                              gpu     = BUFFER_TO_GPU(buffer);
    quant_tensor_backend_remoting_buffer_context * context = BUFFER_TO_QUANT_TENSOR_CONTEXT(buffer);
    if (context->is_from_ptr) {
        memcpy(data, (const char *) tensor->data + offset, size);
    } else {
        apir_buffer_get_tensor(gpu, BUFFER_TO_APIR_CONTEXT(buffer), tensor, data, offset, size);
    }
}

static void quant_tensor_backend_remoting_buffer_set_tensor_from_ptr(quant_tensor_backend_buffer_t buffer,
                                                             quant_tensor_tensor *         tensor,
                                                             const void *          data,
                                                             size_t                offset,
                                                             size_t                size) {
    UNUSED(buffer);

    memcpy((char *) tensor->data + offset, data, size);

    return;
}

static void quant_tensor_backend_remoting_buffer_get_tensor_from_ptr(quant_tensor_backend_buffer_t buffer,
                                                             const quant_tensor_tensor *   tensor,
                                                             void *                data,
                                                             size_t                offset,
                                                             size_t                size) {
    UNUSED(buffer);

    memcpy(data, (const char *) tensor->data + offset, size);
}

static bool quant_tensor_backend_remoting_buffer_cpy_tensor(quant_tensor_backend_buffer_t buffer,
                                                    const quant_tensor_tensor *   src,
                                                    quant_tensor_tensor *         dst) {
    virtgpu * gpu = BUFFER_TO_GPU(buffer);

    bool ret = apir_buffer_cpy_tensor(gpu, BUFFER_TO_APIR_CONTEXT(buffer), src, dst);

    return ret;
}

static void quant_tensor_backend_remoting_buffer_clear(quant_tensor_backend_buffer_t buffer, uint8_t value) {
    virtgpu * gpu = BUFFER_TO_GPU(buffer);

    apir_buffer_clear(gpu, BUFFER_TO_APIR_CONTEXT(buffer), value);

    return;
}

static void quant_tensor_backend_remoting_buffer_free_buffer(quant_tensor_backend_buffer_t buffer) {
    virtgpu * gpu = BUFFER_TO_GPU(buffer);

    apir_buffer_free_buffer(gpu, BUFFER_TO_APIR_CONTEXT(buffer));

    quant_tensor_backend_remoting_buffer_context * context = BUFFER_TO_QUANT_TENSOR_CONTEXT(buffer);
    free(context);
    buffer->context = NULL;
}

const quant_tensor_backend_buffer_i quant_tensor_backend_remoting_buffer_interface = {
    /* .free_buffer     = */ quant_tensor_backend_remoting_buffer_free_buffer,
    /* .get_base        = */ quant_tensor_backend_remoting_buffer_get_base,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ quant_tensor_backend_remoting_buffer_set_tensor,
    /* .get_tensor      = */ quant_tensor_backend_remoting_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ quant_tensor_backend_remoting_buffer_cpy_tensor,
    /* .clear           = */ quant_tensor_backend_remoting_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

const quant_tensor_backend_buffer_i quant_tensor_backend_remoting_buffer_from_ptr_interface = {
    /* .free_buffer     = */ quant_tensor_backend_remoting_buffer_free_buffer,
    /* .get_base        = */ quant_tensor_backend_remoting_buffer_get_base,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ quant_tensor_backend_remoting_buffer_set_tensor_from_ptr,
    /* .get_tensor      = */ quant_tensor_backend_remoting_buffer_get_tensor_from_ptr,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ quant_tensor_backend_remoting_buffer_cpy_tensor,
    /* .clear           = */ quant_tensor_backend_remoting_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};
