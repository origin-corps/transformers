#pragma once
#include "backend.hpp"
#include "quant_tensor.h"

void quant_tensor_sycl_op_set(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);
