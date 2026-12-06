#include "backend-dispatched.h"
#include "backend-virgl-apir.h"
#include "quant_tensor_backend_impl.h"
#include "quant_tensor_backend.h"
#include "quant_tensor_impl.h"

#include <cstdint>

uint32_t backend_buffer_type_get_name(apir_encoder * enc, apir_decoder * dec, virgl_apir_context * ctx) {
    QUANT_TENSOR_UNUSED(ctx);
    quant_tensor_backend_buffer_type_t buft;
    buft = apir_decode_quant_tensor_buffer_type(dec);

    const char * string = buft->iface.get_name(buft);

    const size_t string_size = strlen(string) + 1;
    apir_encode_array_size(enc, string_size);
    apir_encode_char_array(enc, string, string_size);

    return 0;
}

uint32_t backend_buffer_type_get_alignment(apir_encoder * enc, apir_decoder * dec, virgl_apir_context * ctx) {
    QUANT_TENSOR_UNUSED(ctx);
    quant_tensor_backend_buffer_type_t buft;
    buft = apir_decode_quant_tensor_buffer_type(dec);

    size_t value = buft->iface.get_alignment(buft);
    apir_encode_size_t(enc, &value);

    return 0;
}

uint32_t backend_buffer_type_get_max_size(apir_encoder * enc, apir_decoder * dec, virgl_apir_context * ctx) {
    QUANT_TENSOR_UNUSED(ctx);
    quant_tensor_backend_buffer_type_t buft;
    buft = apir_decode_quant_tensor_buffer_type(dec);

    size_t value = SIZE_MAX;
    if (buft->iface.get_max_size) {
        value = buft->iface.get_max_size(buft);
    }

    apir_encode_size_t(enc, &value);

    return 0;
}

/* APIR_COMMAND_TYPE_BUFFER_TYPE_IS_HOST is deprecated. Keeping the handler for backward compatibility. */
uint32_t backend_buffer_type_is_host(apir_encoder * enc, apir_decoder * dec, virgl_apir_context * ctx) {
    QUANT_TENSOR_UNUSED(ctx);
    QUANT_TENSOR_UNUSED(dec);
    const bool is_host = false;

    apir_encode_bool_t(enc, &is_host);

    return 0;
}

uint32_t backend_buffer_type_alloc_buffer(apir_encoder * enc, apir_decoder * dec, virgl_apir_context * ctx) {
    QUANT_TENSOR_UNUSED(ctx);
    quant_tensor_backend_buffer_type_t buft;
    buft = apir_decode_quant_tensor_buffer_type(dec);

    size_t size;
    apir_decode_size_t(dec, &size);

    quant_tensor_backend_buffer_t buffer;

    buffer = buft->iface.alloc_buffer(buft, size);

    apir_encode_quant_tensor_buffer(enc, buffer);

    if (buffer) {
        apir_track_backend_buffer(buffer);
    }

    return 0;
}

uint32_t backend_buffer_type_get_alloc_size(apir_encoder * enc, apir_decoder * dec, virgl_apir_context * ctx) {
    QUANT_TENSOR_UNUSED(ctx);
    quant_tensor_backend_buffer_type_t buft;
    buft = apir_decode_quant_tensor_buffer_type(dec);

    const quant_tensor_tensor * op = apir_decode_quant_tensor_tensor_inplace(dec);

    // Check for decode error
    if (op == nullptr) {
        QUANT_TENSOR_LOG_ERROR(QUANT_TENSOR_VIRTGPU_BCK "%s: Failed to decode tensor\n", __func__);
        apir_decoder_set_fatal(dec);
        return 1;
    }

    size_t value;
    if (buft->iface.get_alloc_size) {
        value = buft->iface.get_alloc_size(buft, op);
    } else {
        value = quant_tensor_nbytes(op);  // Default fallback
    }

    apir_encode_size_t(enc, &value);

    return 0;
}
