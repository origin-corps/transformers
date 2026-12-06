#include "backend-dispatched.h"

#include "backend-virgl-apir.h"
#include "quant_tensor_backend_impl.h"
#include "quant_tensor_backend.h"
#include "quant_tensor_impl.h"

#include <cstdint>

quant_tensor_backend_reg_t reg = NULL;
quant_tensor_backend_dev_t dev = NULL;
quant_tensor_backend_t     bck = NULL;

uint64_t timer_start = 0;
uint64_t timer_total = 0;
uint64_t timer_count = 0;

uint32_t backend_dispatch_initialize(void * quant_tensor_backend_reg_fct_p) {
    if (reg != NULL) {
        QUANT_TENSOR_LOG_WARN(QUANT_TENSOR_VIRTGPU_BCK "%s: already initialized\n", __func__);
        return APIR_BACKEND_INITIALIZE_ALREADY_INITED;
    }
    quant_tensor_backend_reg_t (*quant_tensor_backend_reg_fct)(void) = (quant_tensor_backend_reg_t (*)()) quant_tensor_backend_reg_fct_p;

    reg = quant_tensor_backend_reg_fct();
    if (reg == NULL) {
        QUANT_TENSOR_LOG_ERROR(QUANT_TENSOR_VIRTGPU_BCK "%s: backend registration failed\n", __func__);
        return APIR_BACKEND_INITIALIZE_BACKEND_REG_FAILED;
    }

    size_t device_count = reg->iface.get_device_count(reg);
    if (!device_count) {
        QUANT_TENSOR_LOG_ERROR(QUANT_TENSOR_VIRTGPU_BCK "%s: no device found\n", __func__);
        return APIR_BACKEND_INITIALIZE_NO_DEVICE;
    }

    dev = reg->iface.get_device(reg, 0);

    if (!dev) {
        QUANT_TENSOR_LOG_ERROR(QUANT_TENSOR_VIRTGPU_BCK "%s: failed to get device\n", __func__);
        return APIR_BACKEND_INITIALIZE_NO_DEVICE;
    }

    bck = dev->iface.init_backend(dev, NULL);
    if (!bck) {
        QUANT_TENSOR_LOG_ERROR(QUANT_TENSOR_VIRTGPU_BCK "%s: backend initialization failed\n", __func__);
        return APIR_BACKEND_INITIALIZE_BACKEND_INIT_FAILED;
    }

    return APIR_BACKEND_INITIALIZE_SUCCESS;
}
