#ifndef QUANT_TENSOR_ZDNN_MMQ_HPP
#define QUANT_TENSOR_ZDNN_MMQ_HPP

#include "common.hpp"

void quant_tensor_zdnn_mul_mat_q(
          quant_tensor_backend_zdnn_context * ctx,
    const               quant_tensor_tensor * src0,
    const               quant_tensor_tensor * src1,
                        quant_tensor_tensor * dst);

#endif  // QUANT_TENSOR_ZDNN_MMQ_HPP
