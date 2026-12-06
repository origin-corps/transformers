#pragma once

#include "quant_tensor_backend.h"

bool quant_tensor_cuda_get_tensor_n(int device,
        const quant_tensor_tensor * const * tensors, void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors);

bool quant_tensor_cuda_set_tensor_n(int device,
        quant_tensor_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors);
