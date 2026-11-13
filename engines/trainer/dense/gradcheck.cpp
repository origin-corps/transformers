#include "gradcheck.h"
#include <cmath>
#include <stdexcept>

namespace quant {
namespace dense_engine {

namespace {

void compare(GradCheckResult& r, double num, double ana, int64_t idx,
             float tol) {
    double abs_err = std::fabs(num - ana);
    double denom = std::max(1e-6, std::fabs(num) + std::fabs(ana));
    double rel_err = abs_err / denom;
    r.elements++;
    if ((float)abs_err > r.max_abs_err) {
        r.max_abs_err = (float)abs_err;
        r.worst_index = idx;
    }
    if ((float)rel_err > r.max_rel_err) r.max_rel_err = (float)rel_err;
    if ((float)abs_err > tol && (float)rel_err > tol) r.mismatches++;
}

} // namespace

GradCheckResult gradcheck(const ScalarGradFn& fn, const Tensor& x, float tol,
                          float eps) {
    GradCheckResult r;
    if (x.rank() != 2)
        throw std::runtime_error("[gradcheck] needs a 2-D tensor");
    Tensor analytic = Tensor::zeros(x.shape());
    fn(x, analytic);
    int64_t rows = x.dim(0), cols = x.dim(1);
    for (int64_t i = 0; i < rows; i++) {
        for (int64_t j = 0; j < cols; j++) {
            Tensor xp = x.clone(), xm = x.clone();
            xp.data<float>()[i * cols + j] += eps;
            xm.data<float>()[i * cols + j] -= eps;
            Tensor dp = Tensor::zeros(x.shape()), dm = Tensor::zeros(x.shape());
            double up = fn(xp, dp);
            double dn = fn(xm, dm);
            double num = (up - dn) / (2.0 * (double)eps);
            double ana = analytic.data<float>()[i * cols + j];
            compare(r, num, ana, i * cols + j, tol);
        }
    }
    r.passed = (r.mismatches == 0);
    return r;
}

GradCheckResult gradcheck_multi(const MultiGradFn& fn,
                                const std::vector<Tensor*>& xs, float tol,
                                float eps) {
    GradCheckResult r;
    // reserve() BEFORE filling: analytics.push_back may reallocate and
    // invalidate the &analytics.back() pointers handed to fn().
    std::vector<Tensor> analytics;
    analytics.reserve(xs.size());
    std::vector<Tensor*> aps;
    aps.reserve(xs.size());
    for (auto* t : xs) {
        analytics.push_back(Tensor::zeros(t->shape()));
        aps.push_back(&analytics.back());
    }
    fn(xs, aps);
    int64_t elem_id = 0;
    for (size_t k = 0; k < xs.size(); k++) {
        Tensor* t = xs[k];
        int64_t rows = t->dim(0), cols = t->dim(1);
        for (int64_t i = 0; i < rows; i++) {
            for (int64_t j = 0; j < cols; j++) {
                Tensor xp = t->clone(), xm = t->clone();
                xp.data<float>()[i * cols + j] += eps;
                xm.data<float>()[i * cols + j] -= eps;
                std::vector<Tensor*> up_in = xs, dn_in = xs;
                up_in[k] = &xp;
                dn_in[k] = &xm;
                // reserve() BEFORE filling: push_back may reallocate and
                // invalidate the &ug[q] pointers we hand to fn().
                std::vector<Tensor> ug, dg;
                ug.reserve(xs.size());
                dg.reserve(xs.size());
                std::vector<Tensor*> ugp, dgp;
                ugp.reserve(xs.size());
                dgp.reserve(xs.size());
                for (size_t q = 0; q < xs.size(); q++) {
                    ug.push_back(Tensor::zeros(xs[q]->shape()));
                    dg.push_back(Tensor::zeros(xs[q]->shape()));
                    ugp.push_back(&ug[q]);
                    dgp.push_back(&dg[q]);
                }
                double up = fn(up_in, ugp);
                double dn = fn(dn_in, dgp);
                double num = (up - dn) / (2.0 * (double)eps);
                double ana = analytics[k].data<float>()[i * cols + j];
                compare(r, num, ana, elem_id, tol);
                elem_id++;
            }
        }
    }
    r.passed = (r.mismatches == 0);
    return r;
}

bool check_gradients(const ScalarGradFn& fn, const Tensor& x, float tol,
                     float eps, float* max_err) {
    GradCheckResult r = gradcheck(fn, x, tol, eps);
    if (max_err) *max_err = r.max_abs_err;
    return r.passed;
}

float numeric_grad_error(const ScalarGradFn& fn, const Tensor& x,
                          const Tensor& analytic, float eps) {
    GradCheckResult r;
    int64_t rows = x.dim(0), cols = x.dim(1);
    for (int64_t i = 0; i < rows; i++) {
        for (int64_t j = 0; j < cols; j++) {
            Tensor xp = x.clone(), xm = x.clone();
            xp.data<float>()[i * cols + j] += eps;
            xm.data<float>()[i * cols + j] -= eps;
            Tensor dp = Tensor::zeros(x.shape()), dm = Tensor::zeros(x.shape());
            double up = fn(xp, dp);
            double dn = fn(xm, dm);
            double num = (up - dn) / (2.0 * (double)eps);
            double ana = analytic.data<float>()[i * cols + j];
            double e = std::fabs(num - ana);
            if ((float)e > r.max_abs_err) r.max_abs_err = (float)e;
        }
    }
    return r.max_abs_err;
}

} // namespace dense_engine
} // namespace quant
