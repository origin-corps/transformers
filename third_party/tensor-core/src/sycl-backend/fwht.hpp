#ifndef QUANT_TENSOR_SYCL_FWHT_HPP
#define QUANT_TENSOR_SYCL_FWHT_HPP

#include "common.hpp"

// Fast Walsh-Hadamard transform, the fast path for a MUL_MAT whose src0 quant_tensor has
// tagged QUANT_TENSOR_HINT_SRC0_IS_HADAMARD. src0 is not read at all. Returns false if the
// shape is not one this can serve, in which case the caller must fall through to the
// ordinary mat-mul dispatch.
bool quant_tensor_sycl_op_fwht(quant_tensor_backend_sycl_context & ctx, const quant_tensor_tensor * src, quant_tensor_tensor * dst);

#endif  // QUANT_TENSOR_SYCL_FWHT_HPP
