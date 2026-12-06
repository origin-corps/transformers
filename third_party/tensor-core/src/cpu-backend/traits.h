#pragma once
#include "quant_tensor_backend_impl.h"
#include "cpu-backend-impl.h"
#include "quant_tensor.h"

#ifdef __cplusplus
#    include <vector>
extern "C" {
#endif

// return true if op part of extra "accelerator"
bool quant_tensor_cpu_extra_compute_forward(struct quant_tensor_compute_params * params, struct quant_tensor_tensor * op);
bool quant_tensor_cpu_extra_work_size(int n_threads, const struct quant_tensor_tensor * op, size_t * size);

#ifdef __cplusplus
}

namespace quant_tensor::cpu {
// register in tensor->extra
class tensor_traits {
  public:
    virtual ~tensor_traits();
    virtual bool work_size(int n_threads, const struct quant_tensor_tensor * op, size_t & size)        = 0;
    virtual bool compute_forward(struct quant_tensor_compute_params * params, struct quant_tensor_tensor * op) = 0;
};

class extra_buffer_type {
  public:
    virtual ~extra_buffer_type();
    virtual bool            supports_op(quant_tensor_backend_dev_t dev, const struct quant_tensor_tensor * op) = 0;
    virtual tensor_traits * get_tensor_traits(const struct quant_tensor_tensor * op)                   = 0;
};
}  // namespace quant_tensor::cpu

// implemented in cpu-backend.cpp.
std::vector<quant_tensor_backend_buffer_type_t> & quant_tensor_backend_cpu_get_extra_buffer_types();

#endif
