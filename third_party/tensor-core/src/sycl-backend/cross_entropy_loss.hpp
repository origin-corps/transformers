#pragma once

#include "common.hpp"

void quant_tensor_sycl_cross_entropy_loss(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

void quant_tensor_sycl_cross_entropy_loss_back(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);
