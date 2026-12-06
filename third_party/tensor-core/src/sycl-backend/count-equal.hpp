#ifndef QUANT_TENSOR_SYCL_COUNT_EQUAL_HPP
#define QUANT_TENSOR_SYCL_COUNT_EQUAL_HPP
#include "common.hpp"

#define SYCL_COUNT_EQUAL_CHUNK_SIZE 128

void quant_tensor_sycl_count_equal(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

#endif //QUANT_TENSOR_SYCL_COUNT_EQUAL_HPP
