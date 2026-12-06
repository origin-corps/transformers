#pragma once

#include "common.hpp"

void quant_tensor_sycl_opt_step_adamw(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);
void quant_tensor_sycl_opt_step_sgd(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);
