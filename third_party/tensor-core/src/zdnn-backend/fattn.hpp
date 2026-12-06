#ifndef QUANT_TENSOR_ZDNN_FATTN_HPP
#define QUANT_TENSOR_ZDNN_FATTN_HPP

#include "common.hpp"

bool quant_tensor_zdnn_supports_flash_attn_ext(const quant_tensor_backend_zdnn_device_context * ctx_dev, const quant_tensor_tensor * op);

void quant_tensor_zdnn_flash_attn_ext(quant_tensor_backend_zdnn_context * ctx, quant_tensor_tensor * dst);

#endif  // QUANT_TENSOR_ZDNN_FATTN_HPP
