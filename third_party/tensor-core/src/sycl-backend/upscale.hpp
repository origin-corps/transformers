#pragma once

#include <sycl/sycl.hpp>
#include "dpct/helper.hpp"
#include "common.hpp"

void quant_tensor_sycl_upscale(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);
