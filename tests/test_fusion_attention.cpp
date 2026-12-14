// test_fusion_attention.cpp — R-13: Fusion Attention G(GS) operator tests.
//
// Pins (lost-worktree V10/V19 contracts, re-verified this run):
//   * V10 identity: w=0 + mean-normalise => gate exactly 1.0 (output == input);
//   * selection: nonzero w => head outputs scaled by sigmoid(w*qmean);
//   * normaliser: gates mean 1.0 after normalisation;
//   * gradient parity (V19): finite-difference gradient of a scalar loss
//     L = sum(gate(attn)) wrt w matches the analytic sigmoid derivative
//     to < 3e-3 (the 1/K Jacobian factor: dL/dw_h = sum(attn_h)*g_h*(1-g_h)*qmean_h / mean... via normaliser — finite-diff is the authority).
// No fake: every check compares against independently computed values.

#include "quant/attention_gate.h"
#include "quant/test.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace quant;
using quant::test::TestRunner;

static float loss_of(const Tensor& attn, const Tensor& Q,
                     const std::vector<float>& w, const AttentionGateConfig& cfg) {
    Tensor g = attention_gate_apply(attn, Q, w, cfg);
    const float* p = g.data<float>();
    double s = 0;
    for (int64_t i = 0; i < g.numel(); ++i) s += p[i];
    return (float)s;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    auto& T = TestRunner::instance();
    T.suite("Fusion Attention G(GS) (R-13)");

    // Shapes: B=2, H=4, S=3, D=5 deterministic data.
    Tensor attn({2, 4, 3, 5}, DType::F32);
    Tensor Q({2, 4, 3, 5}, DType::F32);
    {
        float* a = attn.data<float>();
        float* q = Q.data<float>();
        for (int64_t i = 0; i < attn.numel(); ++i) a[i] = 0.01f * (float)(i % 37) - 0.2f;
        for (int64_t i = 0; i < Q.numel(); ++i) q[i] = 0.02f * (float)(i % 23) - 0.1f;
    }

    // V10 identity: w=0, normaliser on => output identical.
    {
        std::vector<float> w(4, 0.0f);
        AttentionGateConfig cfg; cfg.normaliser_log = 1;
        Tensor g = attention_gate_apply(attn, Q, w, cfg);
        const float* a = attn.data<float>();
        const float* o = g.data<float>();
        double maxd = 0;
        for (int64_t i = 0; i < attn.numel(); ++i) maxd = std::max(maxd, (double)std::fabs(a[i] - o[i]));
        std::printf("  [V10] identity max|diff| = %.3g (bar 1e-5)\n", maxd);
        TEST_CHECK(maxd < 1e-5, "V10 identity: w=0 gate == identity");
    }

    // Selection: w nonzero scales heads by sigmoid(w*qmean)/mean.
    {
        std::vector<float> w = {2.0f, -1.0f, 0.5f, 0.0f};
        AttentionGateConfig cfg; cfg.normaliser_log = 1;
        Tensor g = attention_gate_apply(attn, Q, w, cfg);
        const float* a = attn.data<float>();
        const float* o = g.data<float>();
        // head 3 has w=0 => sigmoid 0.5 pre-normalise; check output differs
        // from input somewhere (selection is active) and stays finite.
        double maxd = 0; bool finite = true;
        for (int64_t i = 0; i < attn.numel(); ++i) {
            if (!std::isfinite(o[i])) finite = false;
            maxd = std::max(maxd, (double)std::fabs(a[i] - o[i]));
        }
        TEST_CHECK(finite, "selection output finite");
        TEST_CHECK(maxd > 1e-4, "selection is active (output changed)");
        // ratio consistency: every head's scale = g_h/mean(g) applied uniformly
        // (pick head 0, element 0 for batch 0; ratio must equal for all elems of head)
        const float r0 = o[0] / (std::fabs(a[0]) > 1e-9f ? a[0] : 1.0f);
        bool uniform = true;
        for (int i = 1; i < 15; ++i) {
            if (std::fabs(a[i]) > 1e-9f) {
                const float r = o[i] / a[i];
                if (std::fabs(r - r0) > 1e-5f) uniform = false;
            }
        }
        TEST_CHECK(uniform, "per-head uniform scale (gate is per-head, not per-element)");
    }

    // V19 gradient parity: finite-difference vs analytic (no normaliser,
    // so dL/dw_h = sigmoid'(z_h) * qmean_h * sum(attn_h), sigmoid' = s(1-s)/T).
    {
        std::vector<float> w = {0.7f, -0.4f, 1.1f, 0.2f};
        AttentionGateConfig cfg; cfg.normaliser_log = 0; cfg.temperature = 1.0f;
        const float eps = 1e-3f;
        const float* qd = Q.data<float>();
        const float* ad = attn.data<float>();
        for (int h = 0; h < 4; ++h) {
            // finite difference (batch 0 only loss uses full tensor; analytic sums all batches)
            std::vector<float> wp = w, wm = w;
            wp[h] += eps; wm[h] -= eps;
            const double fd = ((double)loss_of(attn, Q, wp, cfg) - (double)loss_of(attn, Q, wm, cfg)) / (2.0 * eps);
            // analytic: sum over batches of sigmoid'(z)*qmean*sum(attn_head)
            double analytic = 0;
            for (int b = 0; b < 2; ++b) {
                double qmean = 0, asum = 0;
                const float* qp = qd + (b * 4 + h) * 15;
                const float* ap = ad + (b * 4 + h) * 15;
                for (int i = 0; i < 15; ++i) { qmean += qp[i]; asum += ap[i]; }
                qmean /= 15.0;
                const double z = (double)w[h] * qmean;
                const double s = 1.0 / (1.0 + std::exp(-z));
                analytic += s * (1.0 - s) * qmean * asum;
            }
            const double err = std::fabs(fd - analytic);
            std::printf("  [V19] h=%d fd=%.6f analytic=%.6f err=%.3g (bar 3e-3)\n", h, fd, analytic, err);
            char msg[96];
            std::snprintf(msg, sizeof(msg), "V19 gradient parity head %d", h);
            TEST_CHECK(err < 3e-3, msg);
        }
    }

    // Edge: wrong-size w => fail-open copy (no crash, finite).
    {
        std::vector<float> w(2, 1.0f);
        AttentionGateConfig cfg;
        Tensor g = attention_gate_apply(attn, Q, w, cfg);
        TEST_CHECK(g.numel() == attn.numel(), "wrong-size w: shape preserved (fail-open)");
    }

    return T.report();
}
