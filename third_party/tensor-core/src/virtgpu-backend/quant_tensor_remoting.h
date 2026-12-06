#pragma once

#include "quant_tensor_backend_impl.h"
#include "quant_tensor_backend.h"
#include "quant_tensor_impl.h"
#include "virtgpu.h"

#include <memory>
#include <string>

#define QUANT_TENSOR_VIRTGPU_NAME "quant-tensor-virtgpu"
#define QUANT_TENSOR_VIRTGPU      "quant-tensor-virtgpu: "

// USE_ALWAYS_TRUE_SUPPORTS_OP: 1 is fast, 0 avoid micro-benchmark crashes

#define USE_ALWAYS_TRUE_SUPPORTS_OP 1
#define USE_METAL_GUEST_SUPPORTS_OP 0

#define DEV_TO_GPU(name) ((quant_tensor_backend_remoting_device_context *) (name)->context)->gpu

#define BUFFER_TO_QUANT_TENSOR_CONTEXT(name) ((quant_tensor_backend_remoting_buffer_context *) (name)->context)

#define BUFFER_TO_APIR_CONTEXT(name) &((quant_tensor_backend_remoting_buffer_context *) (name)->context)->apir_context

#define BUFFER_TO_HOST_HANDLE(name) ((quant_tensor_backend_remoting_buffer_context *) (name)->context)->apir_context.host_handle

#define GET_DEVICE_CONTEXT() (quant_tensor_backend_remoting_device_context *) quant_tensor_backend_remoting_get_device(0)->context

#define BUFT_TO_GPU(name) ((quant_tensor_backend_remoting_device_context *) (name)->device->context)->gpu

struct quant_tensor_backend_remoting_device_context {
    size_t      device;
    std::string name;
    std::string description;

    std::vector<std::tuple<void *, size_t, virtgpu_shmem *>> shared_memory;

    virtgpu * gpu;
};

struct quant_tensor_backend_remoting_buffer_context {
    apir_buffer_context_t apir_context;

    virtgpu * gpu;

    void * base;

    bool is_from_ptr;
};

extern const quant_tensor_backend_buffer_type_i quant_tensor_backend_remoting_buffer_type_interface;
extern const quant_tensor_backend_device_i      quant_tensor_backend_remoting_device_interface;
extern const quant_tensor_backend_buffer_i      quant_tensor_backend_remoting_buffer_interface;
extern const quant_tensor_backend_buffer_type_i quant_tensor_backend_remoting_buffer_from_ptr_type_interface;
extern const quant_tensor_backend_buffer_i      quant_tensor_backend_remoting_buffer_from_ptr_interface;

quant_tensor_backend_dev_t         quant_tensor_backend_remoting_get_device(size_t device);
quant_tensor_backend_t             quant_tensor_backend_remoting_device_init(quant_tensor_backend_dev_t dev, const char * params);
quant_tensor_backend_buffer_type_t quant_tensor_backend_remoting_device_get_buffer_type(quant_tensor_backend_dev_t dev);

static inline apir_buffer_type_host_handle_t quant_tensor_buffer_type_to_apir_handle(quant_tensor_backend_buffer_type_t buft) {
    // in the backend, the buffer handle is the buffer pointer
    return (apir_buffer_type_host_handle_t) buft->context;
}

static inline apir_buffer_host_handle_t quant_tensor_buffer_to_apir_handle(quant_tensor_backend_buffer_t buffer) {
    if (!buffer->context) {
        QUANT_TENSOR_ABORT(QUANT_TENSOR_VIRTGPU "%s: no context available :/", __func__);
    }
    return BUFFER_TO_HOST_HANDLE(buffer);
}
