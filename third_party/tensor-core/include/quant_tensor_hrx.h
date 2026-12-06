#pragma once

#include "quant_tensor_backend.h"

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

#define QUANT_TENSOR_HRX_NAME "HRX"

QUANT_TENSOR_BACKEND_API quant_tensor_backend_t             quant_tensor_backend_hrx_init(size_t device);
QUANT_TENSOR_BACKEND_API bool                       quant_tensor_backend_is_hrx(quant_tensor_backend_t backend);
QUANT_TENSOR_BACKEND_API int                        quant_tensor_backend_hrx_get_device_count(void);
QUANT_TENSOR_BACKEND_API quant_tensor_backend_buffer_type_t quant_tensor_backend_hrx_buffer_type(size_t device);
QUANT_TENSOR_BACKEND_API quant_tensor_backend_reg_t         quant_tensor_backend_hrx_reg(void);

#ifdef __cplusplus
}
#endif // __cplusplus
