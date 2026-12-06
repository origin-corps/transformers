#ifdef QUANT_TENSOR_USE_CPU_HBM

#include "quant_tensor_backend.h"
#include "quant_tensor_backend_impl.h"
#include "quant_tensor_cpu.h"
#include "quant_tensor_impl.h"

#include "hbm.h"

// buffer type HBM

#include <hbwmalloc.h>

static const char * quant_tensor_backend_cpu_hbm_buffer_type_get_name(quant_tensor_backend_buffer_type_t buft) {
    return "CPU_HBM";

    QUANT_TENSOR_UNUSED(buft);
}

static void quant_tensor_backend_cpu_hbm_buffer_free_buffer(quant_tensor_backend_buffer_t buffer) {
    hbw_free(buffer->context);
}

static quant_tensor_backend_buffer_t quant_tensor_backend_cpu_hbm_buffer_type_alloc_buffer(quant_tensor_backend_buffer_type_t buft,
                                                                           size_t                     size) {
    void * ptr;
    int    result = hbw_posix_memalign(&ptr, quant_tensor_backend_cpu_buffer_type_get_alignment(buft), size);
    if (result != 0) {
        QUANT_TENSOR_LOG_ERROR("failed to allocate HBM buffer of size %zu\n", size);
        return NULL;
    }

    quant_tensor_backend_buffer_t buffer = quant_tensor_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft                 = buft;
    buffer->iface.free_buffer    = quant_tensor_backend_cpu_hbm_buffer_free_buffer;

    return buffer;
}

quant_tensor_backend_buffer_type_t quant_tensor_backend_cpu_hbm_buffer_type(void) {
    static struct quant_tensor_backend_buffer_type quant_tensor_backend_cpu_buffer_type_hbm = {
        /* .iface    = */ {
                           /* .get_name             = */ quant_tensor_backend_cpu_hbm_buffer_type_get_name,
                           /* .alloc_buffer         = */ quant_tensor_backend_cpu_hbm_buffer_type_alloc_buffer,
                           /* .alloc_buffer_n       = */ nullptr,
                           /* .get_alignment        = */ quant_tensor_backend_cpu_buffer_type_get_alignment,
                           /* .get_max_size         = */ nullptr,  // defaults to SIZE_MAX
                           /* .get_alloc_size       = */ nullptr,  // defaults to quant_tensor_nbytes
                           /* .get_alloc_size_n     = */ NULL,
                           /* .is_host              = */ quant_tensor_backend_cpu_buffer_type_is_host,
                           },
        /* .context  = */ nullptr,
    };

    return &quant_tensor_backend_cpu_buffer_type_hbm;
}
#endif
