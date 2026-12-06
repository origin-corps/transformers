#ifndef QUANT_TENSOR_ZDNN_QUANTIZE_HPP
#define QUANT_TENSOR_ZDNN_QUANTIZE_HPP

#include "common.hpp"

void quant_tensor_zdnn_quantize_inputs(int32_t       n_threads,
                         const quant_tensor_tensor * inputs,
                               int64_t       group_size,
                         const float       * channel_scales,
                               int8_t      * quants,
                               int8_t      * residuals,
                               float       * scales);

#endif  // QUANT_TENSOR_ZDNN_QUANTIZE_HPP
