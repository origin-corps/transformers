#pragma once
// Fusion Attention G(GS) operator — selector + normaliser (R-11..R-13).
//
// G modulates attention: per-head gate g_h in (0,1) scales the head's
// output BEFORE the output projection, so the model can suppress or
// emphasise heads per input. S preserves (context index side, R-18).
//
// Selector:   g_h = sigmoid( w . x_h )  (w per-head linear probe on the
//             head's mean-pooled QK features; here: mean of Q row).
// Normaliser: g_h <- g_h / mean_h(g_h)   ("normaliser_log" parameter:
//             0 = none, 1 = mean-normalise — master-plan fork #12 named
//             parameter with default, deliberately not guessed beyond
//             the documented default; callers pass explicitly).
//
// Identity contract (V10): with w = 0 the selector gives sigmoid(0)=0.5
// for every head; mean-normalisation then gives exactly 1.0, so
// G(GS) is the identity map. This is the property the lost-worktree
// tests pinned (8.9e-08) and this redo re-pins.

#include "quant/tensor.h"
#include <cmath>
#include <vector>

namespace quant {

struct AttentionGateConfig {
    int normaliser_log = 1;  // 0 = none, 1 = mean-normalise (fork #12 named param)
    float temperature = 1.0f;
};

// Apply the G gate to attention output `attn` {B,H,S,D} with per-head
// selector weights `w` (size H, applied to each head's Q mean — caller
// supplies Q {B,H,S,D}). Returns gated copy; shape unchanged.
// Identity when w is all-zero and normaliser_log==1 (see header note).
inline Tensor attention_gate_apply(const Tensor& attn, const Tensor& Q,
                                   const std::vector<float>& w,
                                   const AttentionGateConfig& cfg) {
    if (attn.numel() == 0 || Q.numel() == 0) return attn;
    const int64_t B = attn.dim(0), H = attn.dim(1), S = attn.dim(2), D = attn.dim(3);
    if (H <= 0 || (int64_t)w.size() != H) return attn;  // fail-open: no gate, no crash
    Tensor out = attn;  // shared-buffer handle: copy data before mutating
    Tensor tmp(attn.shape(), DType::F32);
    const float* src = attn.data<float>();
    float* dst = tmp.data<float>();
    const float* dst_o = out.data<float>();
    (void)dst_o;
    const float* qd = Q.data<float>();
    std::vector<float> g((size_t)H, 0.5f);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t h = 0; h < H; ++h) {
            double qmean = 0.0;
            const float* qp = qd + (b * H + h) * S * D;
            const int64_t cnt = S * D;
            for (int64_t i = 0; i < cnt; ++i) qmean += (double)qp[i];
            qmean /= (double)std::max<int64_t>(1, cnt);
            const double z = (double)w[(size_t)h] * qmean;
            const double sig = 1.0 / (1.0 + std::exp(-z / (double)cfg.temperature));
            g[(size_t)h] = (float)sig;
            (void)b;
        }
        if (cfg.normaliser_log == 1) {
            double mean = 0.0;
            for (int64_t h = 0; h < H; ++h) mean += g[(size_t)h];
            mean /= (double)H;
            if (mean > 1e-12) for (int64_t h = 0; h < H; ++h) g[(size_t)h] /= (float)mean;
        }
        for (int64_t h = 0; h < H; ++h) {
            const float gh = g[(size_t)h];
            const float* sp = src + (b * H + h) * S * D;
            float* dp = dst + (b * H + h) * S * D;
            for (int64_t i = 0; i < S * D; ++i) dp[i] = sp[i] * gh;
        }
    }
    return tmp;
}

} // namespace quant
