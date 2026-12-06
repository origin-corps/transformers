#include "traits.h"

#include "quant_tensor_backend_impl.h"
#include "quant_tensor_backend.h"

namespace quant_tensor::cpu {
tensor_traits::~tensor_traits() {}

extra_buffer_type::~extra_buffer_type() {}
}  // namespace quant_tensor::cpu

bool quant_tensor_cpu_extra_compute_forward(struct quant_tensor_compute_params * params, struct quant_tensor_tensor * op) {
    for (auto extra : quant_tensor_backend_cpu_get_extra_buffer_types()) {
        if (extra && extra->context) {
            auto buf_extra     = (quant_tensor::cpu::extra_buffer_type *) extra->context;
            auto tensor_traits = buf_extra->get_tensor_traits(op);
            if (tensor_traits && tensor_traits->compute_forward(params, op)) {
                return true;
            }
        }
    }
    return false;
}

bool quant_tensor_cpu_extra_work_size(int n_threads, const struct quant_tensor_tensor * op, size_t * size) {
    for (auto extra : quant_tensor_backend_cpu_get_extra_buffer_types()) {
        if (extra && extra->context) {
            auto buf_extra     = (quant_tensor::cpu::extra_buffer_type *) extra->context;
            auto tensor_traits = buf_extra->get_tensor_traits(op);
            if (tensor_traits && tensor_traits->work_size(n_threads, op, *size)) {
                return true;
            }
        }
    }
    return false;
}
