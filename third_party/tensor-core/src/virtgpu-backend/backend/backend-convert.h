#include "shared/apir_backend.h"

#define BUFFER_TO_HOST_HANDLE(name) quant_tensor_buffer_to_apir_handle(name)

static inline apir_buffer_host_handle_t quant_tensor_buffer_to_apir_handle(quant_tensor_backend_buffer_t buffer) {
    // in the backend, the buffer handle is the buffer pointer
    return (apir_buffer_host_handle_t) buffer;
}

static inline apir_buffer_type_host_handle_t quant_tensor_buffer_type_to_apir_handle(quant_tensor_backend_buffer_type_t buft) {
    // in the backend, the buffer handle is the buffer pointer
    return (apir_buffer_type_host_handle_t) buft;
}
