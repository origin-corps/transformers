#pragma once
#include "common.h"

size_t quant_tensor_backend_amx_desired_wsize(const struct quant_tensor_tensor * dst);

size_t quant_tensor_backend_amx_get_alloc_size(const struct quant_tensor_tensor * tensor);

void quant_tensor_backend_amx_convert_weight(struct quant_tensor_tensor * tensor, const void * data, size_t offset, size_t size);

void quant_tensor_backend_amx_mul_mat(const struct quant_tensor_compute_params * params, struct quant_tensor_tensor * dst);
