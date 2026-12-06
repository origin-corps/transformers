#pragma once

// NPU weight requantization rules. quant_tensor_openvino_get_requant_type() (openvino-backend-extra.cpp) delegates
// the NPU-specific decisions here.

#include "openvino-backend/openvino-backend-extra.h"

#include <optional>

struct quant_tensor_tensor;

// Layout selected by QUANT_TENSOR_OPENVINO_NPU_REQUANT_POLICY (group-128 | channel-wise).
ExtraQuantType quant_tensor_openvino_get_npu_requant_type();

// token_embd.weight on NPU. nullopt: no NPU-specific rule, use the common default.
std::optional<ExtraQuantType> quant_tensor_openvino_npu_token_embd_requant_type(const quant_tensor_tensor * tensor);

// Any other weight on NPU.
std::optional<ExtraQuantType> quant_tensor_openvino_npu_weight_requant_type(const quant_tensor_tensor * tensor);
