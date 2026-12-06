#pragma once

#include "hrx-backend-common.h"

// supports_X must return true only for nodes that op_X can run. op_X returns false on failure.

bool quant_tensor_hrx_supports_cpy(const quant_tensor_hrx_device_context * dev, const quant_tensor_tensor * op); // CPY DUP CONT
bool quant_tensor_hrx_op_cpy(quant_tensor_backend_hrx_context * ctx, const quant_tensor_tensor * node);

bool quant_tensor_hrx_supports_set_rows(const quant_tensor_hrx_device_context * dev, const quant_tensor_tensor * op);
bool quant_tensor_hrx_op_set_rows(quant_tensor_backend_hrx_context * ctx, const quant_tensor_tensor * node);

bool quant_tensor_hrx_supports_mul_mat(const quant_tensor_hrx_device_context * dev, const quant_tensor_tensor * op);
bool quant_tensor_hrx_op_mul_mat(quant_tensor_backend_hrx_context * ctx, const quant_tensor_tensor * node);
