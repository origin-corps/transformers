#pragma once

#include "common.h"

#ifdef __cplusplus
extern "C" {
#endif

void quant_tensor_compute_forward_abs(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_sgn(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_neg(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_step(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_tanh(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_elu(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_relu(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_sigmoid(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_hardsigmoid(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_exp(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_hardswish(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_sqr(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_sqrt(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_sin(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_cos(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_log(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_expm1(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_softplus(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_floor(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_ceil(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_round(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_trunc(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
void quant_tensor_compute_forward_xielu(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);

#ifdef __cplusplus
}
#endif
