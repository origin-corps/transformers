#ifndef QUANT_TENSOR_SYCL_FATTN_DPAS_HPP
#define QUANT_TENSOR_SYCL_FATTN_DPAS_HPP

#include "common.hpp"

// q4_0 / q8_0 K/V flash attention for decode and small batches on Xe2 XMX (s8 x s4 / s8 x s8 DPAS)
bool quant_tensor_sycl_flash_attn_ext_dpas_supported(int device, const quant_tensor_tensor * dst);
void quant_tensor_sycl_flash_attn_ext_dpas(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

#endif // QUANT_TENSOR_SYCL_FATTN_DPAS_HPP
