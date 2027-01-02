// W2.1 probe: verify Vulkan moe_gather/moe_scatter_add/flash_attention numerically
// against CPU reference on THIS host's Vulkan device. Build ad-hoc, run once.
#include "quant/gpu_compute.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
using namespace quant::gpu;

static float maxdiff(const float * a, const float * b, size_t n) {
    float m = 0;
    for (size_t i = 0; i < n; i++)
        m = std::fmax(m, std::fabs(a[i] - b[i]));
    return m;
}

int main() {
    VulkanBackend & vk = get_vulkan_backend();
    if (!vk.init() || !vk.compute_ready()) {
        // Hardware absence is an honest SKIP (CI runners have no Vulkan
        // device; the numeric verify is only meaningful where the shaders
        // actually ran). NOT a pass: the message is printed and the CTest
        // label `gpu` keeps it out of hardware-less runs. On a Vulkan host
        // the full numeric gate below runs as before.
        printf(
            "SKIP: Vulkan not available or shaders invalid on this host — "
            "W2.1 numeric verify not exercised here\n");
        return 77;  // CTest SKIP_RETURN_CODE (see tests/CMakeLists.txt)
    }
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> U(-1.f, 1.f);

    // --- moe_gather: T=4 K=2 D=8, idx in [0,4) unique
    {
        int64_t T = 4, K = 2, D = 8;
        std::vector<float> x(4 * 8), w(T * K), ref(T * K * D), out(T * K * D, 0.f);
        std::vector<int64_t> idx(T * K);
        for (auto & v : x)
            v = U(rng);
        for (int i = 0; i < T * K; i++) {
            idx[i] = i % 4;
            w[i] = U(rng);
        }
        for (int64_t t = 0; t < T; t++)
            for (int64_t k = 0; k < K; k++)
                for (int64_t d = 0; d < D; d++)
                    ref[t * K * D + k * D + d] = w[t * K + k] * x[idx[t * K + k] * D + d];
        vk.moe_gather(x.data(), idx.data(), w.data(), out.data(), T, K, D);
        float md = maxdiff(ref.data(), out.data(), (size_t) T * K * D);
        printf("moe_gather maxdiff=%g %s\n", md, md < 1e-6 ? "OK" : "FAIL");
        if (md >= 1e-6)
            return 1;
    }

    // --- moe_scatter_add: unique targets so CPU order == any order
    {
        int64_t T = 4, K = 1, D = 8;
        std::vector<float> out(4 * 8), ref(4 * 8), e(T * K * D), w(T * K);
        std::vector<int64_t> idx(T * K);
        for (auto & v : out)
            v = U(rng);
        ref = out;
        for (int i = 0; i < T * K; i++) {
            idx[i] = i % 4;
            w[i] = U(rng);
        }
        for (auto & v : e)
            v = U(rng);
        for (int64_t t = 0; t < T; t++)
            for (int64_t k = 0; k < K; k++)
                for (int64_t d = 0; d < D; d++)
                    ref[idx[t * K + k] * D + d] += w[t * K + k] * e[t * K * D + k * D + d];
        vk.moe_scatter_add(out.data(), idx.data(), w.data(), e.data(), T, K, D);
        float md = maxdiff(ref.data(), out.data(), (size_t) 4 * 8);
        printf("moe_scatter_add maxdiff=%g %s\n", md, md < 1e-6 ? "OK" : "FAIL");
        if (md >= 1e-6)
            return 1;
    }

    // --- flash_attention: B=1 H=2 N=4 D=8 causal + non-causal
    for (bool causal : { false, true }) {
        int64_t B = 1, H = 2, N = 4, D = 8;
        size_t n = (size_t) B * H * N * D;
        std::vector<float> Q(n), Kc(n), V(n), ref(n, 0.f), out(n, 0.f);
        for (auto & v : Q)
            v = U(rng);
        for (auto & v : Kc)
            v = U(rng);
        for (auto & v : V)
            v = U(rng);
        // CPU ref
        float scale = 1.f / std::sqrt((float) D);
        for (int64_t b = 0; b < B; b++)
            for (int64_t h = 0; h < H; h++)
                for (int64_t qi = 0; qi < N; qi++) {
                    float m = -1e30f, s = 0;
                    float acc[64] = { 0 };
                    for (int64_t ki = 0; ki < N; ki++) {
                        if (causal && ki > qi)
                            continue;
                        float dot = 0;
                        for (int64_t d = 0; d < D; d++)
                            dot +=
                                Q[b * H * N * D + h * N * D + qi * D + d] * Kc[b * H * N * D + h * N * D + ki * D + d];
                        dot *= scale;
                        if (dot > m)
                            m = dot;
                    }
                    for (int64_t ki = 0; ki < N; ki++) {
                        if (causal && ki > qi)
                            continue;
                        float dot = 0;
                        for (int64_t d = 0; d < D; d++)
                            dot +=
                                Q[b * H * N * D + h * N * D + qi * D + d] * Kc[b * H * N * D + h * N * D + ki * D + d];
                        dot *= scale;
                        float p = std::exp(dot - m);
                        s += p;
                        for (int64_t d = 0; d < D; d++)
                            acc[d] += p * V[b * H * N * D + h * N * D + ki * D + d];
                    }
                    for (int64_t d = 0; d < D; d++)
                        ref[b * H * N * D + h * N * D + qi * D + d] = acc[d] / s;
                }
        vk.flash_attention(out.data(), Q.data(), Kc.data(), V.data(), B, H, N, D, causal);
        float md = maxdiff(ref.data(), out.data(), n);
        printf("flash_attention causal=%d maxdiff=%g %s\n", (int) causal, md, md < 1e-4 ? "OK" : "FAIL");
        if (md >= 1e-4)
            return 1;
    }
    printf("VULKAN W2.1 NUMERIC VERIFY PASSED\n");
    return 0;
}
