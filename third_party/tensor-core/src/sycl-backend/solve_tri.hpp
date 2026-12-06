#pragma once

#include "common.hpp"

#define SYCL_SOLVE_TRI_MAX_N 64
#define SYCL_SOLVE_TRI_MAX_K 64

void quant_tensor_sycl_solve_tri(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);
