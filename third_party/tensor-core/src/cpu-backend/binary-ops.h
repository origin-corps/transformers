#pragma once

#include "common.h"

#ifdef __cplusplus
extern "C" {
#endif

void quant_tensor_compute_forward_add_non_quantized(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_sub(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_mul(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_div(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);

#ifdef __cplusplus
}
#endif
