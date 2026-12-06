#ifndef QUANT_TENSOR_SYCL_FATTN_ONEDNN_HPP
#define QUANT_TENSOR_SYCL_FATTN_ONEDNN_HPP

#include "common.hpp"

// Static-only check: fused-XMX oneDNN Graph SDPA path==flash-attn op
// (f16 KV, no softcap/ALiBi, single stream, tuned head_dim, prefill-sized q.)
bool quant_tensor_sycl_flash_attn_ext_onednn_supported(const quant_tensor_tensor * dst, bool use_shape_limit = true);

// True once a oneDNN SDPA execute has failed on this device. Not part of _supported(): that also sizes the
// FA scratch buffer, and a size that depends on runtime state can come out smaller than a later call needs.
bool quant_tensor_sycl_flash_attn_ext_onednn_failed(int device);

// True when the oneDNN path binds an F16 KV cache in place instead of staging a dense copy of
// it. Depends only on the types and strides of K and V, so the answer holds for every call.
bool quant_tensor_sycl_fattn_onednn_binds_kv(const quant_tensor_tensor * K, const quant_tensor_tensor * V);

// Run flash attention through oneDNN's fused xmx SDPA
// execute the cached SDPA partition, write the f32 dst. Falls back to the TILE kernel on any failure.
void quant_tensor_sycl_flash_attn_ext_onednn(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

#endif // QUANT_TENSOR_SYCL_FATTN_ONEDNN_HPP
