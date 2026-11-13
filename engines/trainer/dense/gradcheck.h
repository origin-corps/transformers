#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <functional>
#include <vector>

namespace quant {
namespace dense_engine {

// Numerical gradient checking (torch.autograd.gradcheck parity).
// Any loss that can write its own gradient can be validated against
// central finite differences — catches sign errors, dropped terms and
// wrong scaling that value-only tests cannot see.

struct GradCheckResult {
    bool passed = false;
    float max_abs_err = 0.0f;
    float max_rel_err = 0.0f;
    int64_t worst_index = -1;
    int64_t elements = 0;
    int64_t mismatches = 0;
};

// fn(x, grad) -> loss, and writes d(loss)/dx into `grad`.
using ScalarGradFn = std::function<float(const Tensor&, Tensor&)>;

// fn(xs, grads) -> loss, and writes the gradient of the loss w.r.t. each
// tensor in `xs` into the matching entry of `grads`.
using MultiGradFn = std::function<float(const std::vector<Tensor*>&,
                                        const std::vector<Tensor*>&)>;

GradCheckResult gradcheck(const ScalarGradFn& fn, const Tensor& x,
                          float tol = 1e-2f, float eps = 1e-3f);
GradCheckResult gradcheck_multi(const MultiGradFn& fn,
                                const std::vector<Tensor*>& xs,
                                float tol = 1e-2f, float eps = 1e-3f);

// Convenience: returns true and reports the worst error.
bool check_gradients(const ScalarGradFn& fn, const Tensor& x, float tol = 1e-2f,
                     float eps = 1e-3f, float* max_err = nullptr);

// Squared numerical gradient error of one loss fn (per element).
float numeric_grad_error(const ScalarGradFn& fn, const Tensor& x,
                          const Tensor& analytic, float eps = 1e-3f);

} // namespace dense_engine
} // namespace quant
