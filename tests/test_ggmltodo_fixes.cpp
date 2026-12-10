// test_ggmltodo_fixes.cpp - Targeted proof for the ggml-TODO completion slice
// (docs/ggml-todo-census.md). Covers the host-verifiable implemented clusters:
//   * UE4M3 encode: round-to-nearest-even, subnormal carry, exp-15 finite range
//   * UE4M3 decode: valid values still decode correctly (invalid ones assert)
//   * NVFP4 row validation rejects NaN / sign-bit-set UE4M3 scales
//   * quant_tensor_vec_cvar_f32 chained-width tails match the scalar reference
#include "quant/test.h"

#include "quant_tensor_impl.h" // quant_tensor_fp32_to_ue4m3 / quant_tensor_ue4m3_to_fp32
#include "quant_tensor.h"
#include "quant_tensor_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" double quant_tensor_vec_cvar_f32(int n, float * y, const float * x, float mean);

namespace {

// One-shot CPU graph runner for permuted-layout equivalence tests: builds a
// graph in a meta ctx, allocates it through the scheduler, uploads the
// registered base-tensor fills (views share the base allocation and must
// never be filled directly), computes, and reads the output back.
struct PermGraphRunner {
    quant_tensor_backend_t cpu  = nullptr;
    bool                   ok   = false;

    struct Fill {
        quant_tensor_tensor * t = nullptr;
        std::vector<char>     bytes;
    };

    PermGraphRunner() {
        cpu = quant_tensor_backend_init_by_type(QUANT_TENSOR_BACKEND_DEVICE_TYPE_CPU, nullptr);
        ok = (cpu != nullptr);
    }
    ~PermGraphRunner() {
        if (cpu) { quant_tensor_backend_free(cpu); }
    }

    // Direct CPU-backend execution (no scheduler split): allocate the meta
    // ctx tensors from the CPU default buffer type, upload fills, compute.
    template <typename Fn>
    bool run(Fn && build, std::vector<char> & out_bytes) {
        if (!ok) { return false; }
        std::vector<char> meta((size_t) 4096 * quant_tensor_tensor_overhead(), 0);
        struct quant_tensor_init_params p = {meta.size(), meta.data(), true};
        quant_tensor_context * ctx = quant_tensor_init(p);
        if (!ctx) { return false; }
        quant_tensor_cgraph * g = quant_tensor_new_graph_custom(ctx, 4096, false);
        std::vector<Fill> fills;
        quant_tensor_tensor * out_t = build(ctx, fills);
        if (!out_t) { quant_tensor_free(ctx); return false; }
        quant_tensor_build_forward_expand(g, out_t);
        quant_tensor_backend_buffer_type_t buft = quant_tensor_backend_get_default_buffer_type(cpu);
        quant_tensor_backend_buffer_t buf = quant_tensor_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) { quant_tensor_free(ctx); return false; }
        for (auto & f : fills) {
            quant_tensor_backend_tensor_set(f.t, f.bytes.data(), 0, f.bytes.size());
        }
        const auto status = quant_tensor_backend_graph_compute(cpu, g);
        if (status != QUANT_TENSOR_STATUS_SUCCESS) {
            quant_tensor_backend_buffer_free(buf);
            quant_tensor_free(ctx);
            return false;
        }
        out_bytes.assign((size_t) quant_tensor_nelements(out_t) * (size_t) quant_tensor_type_size(out_t->type), 0);
        quant_tensor_backend_tensor_get(out_t, out_bytes.data(), 0, out_bytes.size());
        quant_tensor_backend_buffer_free(buf);
        quant_tensor_free(ctx);
        return true;
    }
};

void perm_fill_f32(std::vector<PermGraphRunner::Fill> & fills, quant_tensor_tensor * t,
                   const std::vector<float> & vals) {
    PermGraphRunner::Fill f;
    f.t = t;
    f.bytes.resize(vals.size() * sizeof(float));
    std::memcpy(f.bytes.data(), vals.data(), f.bytes.size());
    fills.push_back(std::move(f));
}

void perm_fill_f16(std::vector<PermGraphRunner::Fill> & fills, quant_tensor_tensor * t,
                   const std::vector<float> & vals) {
    PermGraphRunner::Fill f;
    f.t = t;
    f.bytes.resize(vals.size() * sizeof(quant_tensor_fp16_t));
    auto * h = (quant_tensor_fp16_t *) f.bytes.data();
    for (size_t i = 0; i < vals.size(); ++i) { h[i] = quant_tensor_fp32_to_fp16(vals[i]); }
    fills.push_back(std::move(f));
}

// Physical layout of a contiguous base whose transpose view has logical
// shape [ne0, ne1] and logical values `logical` (index i0 + ne0*i1).
std::vector<float> perm_transpose_physical(const std::vector<float> & logical, int64_t ne0, int64_t ne1) {
    std::vector<float> phys(logical.size(), 0.0f);
    for (int64_t i1 = 0; i1 < ne1; ++i1) {
        for (int64_t i0 = 0; i0 < ne0; ++i0) {
            phys[(size_t) (i1 + ne1 * i0)] = logical[(size_t) (i0 + ne0 * i1)];
        }
    }
    return phys;
}

bool perm_close_f32(const std::vector<char> & bytes, const std::vector<float> & expected, double tol) {
    if (bytes.size() != expected.size() * sizeof(float)) { return false; }
    const float * got = (const float *) bytes.data();
    for (size_t i = 0; i < expected.size(); ++i) {
        if (std::fabs(double(got[i]) - double(expected[i])) > tol) { return false; }
    }
    return true;
}

bool perm_close_bytes(const std::vector<char> & a, const std::vector<char> & b, double tol) {
    if (a.size() != b.size() || a.size() % sizeof(float) != 0) { return false; }
    const float * fa = (const float *) a.data();
    const float * fb = (const float *) b.data();
    const size_t n = a.size() / sizeof(float);
    for (size_t i = 0; i < n; ++i) {
        if (std::fabs(double(fa[i]) - double(fb[i])) > tol) { return false; }
    }
    return true;
}

} // namespace

int main() {
    TEST_SUITE("GGML-TODO Fixes");

    // UE4M3 encode: exact powers and the top of the finite range.
    TEST_CHECK(quant_tensor_fp32_to_ue4m3(1.0f) == 0x38, "ue4m3(1.0) == 0x38 (exp7 man0)");
    TEST_CHECK(quant_tensor_fp32_to_ue4m3(256.0f) == 0x78, "ue4m3(256) == 0x78 (exp15 man0, finite)");
    TEST_CHECK(quant_tensor_fp32_to_ue4m3(448.0f) == 0x7E, "ue4m3(448) == 0x7E (max finite)");
    TEST_CHECK(quant_tensor_fp32_to_ue4m3(1e30f) == 0x7E, "ue4m3(huge) saturates to 0x7E");
    TEST_CHECK(quant_tensor_fp32_to_ue4m3(0.0f) == 0, "ue4m3(0) == 0");
    TEST_CHECK(quant_tensor_fp32_to_ue4m3(-3.0f) == 0, "ue4m3(negative) == 0");

    // UE4M3 encode: round-to-nearest-even at exact midpoints.
    // Step at 1.0 is 0.125: 1.0625 is halfway man0/man1 -> even man0.
    TEST_CHECK(quant_tensor_fp32_to_ue4m3(1.0625f) == 0x38, "ue4m3 ties-to-even down (1.0625 -> man0)");
    // 1.1875 is halfway man1/man2 -> even man2.
    TEST_CHECK(quant_tensor_fp32_to_ue4m3(1.1875f) == 0x3A, "ue4m3 ties-to-even up (1.1875 -> man2)");
    // Just above the midpoint must round up regardless of parity.
    TEST_CHECK(quant_tensor_fp32_to_ue4m3(1.07f) == 0x39, "ue4m3 above midpoint rounds up (1.07 -> man1)");

    // UE4M3 encode: subnormal range and carry into the smallest normal.
    TEST_CHECK(quant_tensor_fp32_to_ue4m3(0.001953125f) == 0x01, "ue4m3 subnormal unit == 0x01");
    TEST_CHECK(quant_tensor_fp32_to_ue4m3(0.0146f) == 0x07, "ue4m3 subnormal max == 0x07");
    TEST_CHECK(quant_tensor_fp32_to_ue4m3(0.01538f) == 0x08, "ue4m3 subnormal carry == 0x08 (smallest normal)");

    // UE4M3 decode: valid encodings unchanged (decode returns raw * 0.5).
    TEST_CHECK_CLOSE(quant_tensor_ue4m3_to_fp32(0x38), 0.5, 1e-7, "ue4m3 decode 0x38 == 0.5");
    TEST_CHECK_CLOSE(quant_tensor_ue4m3_to_fp32(0x78), 128.0, 1e-4, "ue4m3 decode 0x78 == 128");
    TEST_CHECK_CLOSE(quant_tensor_ue4m3_to_fp32(0x00), 0.0, 1e-12, "ue4m3 decode 0 == 0");

    // NVFP4 row validation: 36 bytes/block (4 UE4M3 scales + 32 packed qs).
    {
        std::vector<uint8_t> good(36 * 2, 0);
        for (int b = 0; b < 2; ++b) {
            good[b * 36 + 0] = 0x38;
            good[b * 36 + 1] = 0x40;
            good[b * 36 + 2] = 0x00;
            good[b * 36 + 3] = 0x7E;
        }
        TEST_CHECK(quant_tensor_validate_row_data(QUANT_TENSOR_TYPE_NVFP4, good.data(), good.size()),
                   "nvfp4 validate accepts valid UE4M3 scales");

        std::vector<uint8_t> nan_scale = good;
        nan_scale[36 + 1] = 0x7F; // NaN encoding
        TEST_CHECK(!quant_tensor_validate_row_data(QUANT_TENSOR_TYPE_NVFP4, nan_scale.data(), nan_scale.size()),
                   "nvfp4 validate rejects NaN UE4M3 scale 0x7F");

        std::vector<uint8_t> sign_scale = good;
        sign_scale[2] = 0xB8; // sign bit set in an unsigned format
        TEST_CHECK(!quant_tensor_validate_row_data(QUANT_TENSOR_TYPE_NVFP4, sign_scale.data(), sign_scale.size()),
                   "nvfp4 validate rejects sign-bit UE4M3 scale 0xB8");
    }

    // vec_cvar_f32: centered output and variance sum across tail widths.
    {
        const float mean = 0.25f;
        for (int n : {0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 33, 64, 100}) {
            std::vector<float> x(n), y(n), ref_y(n);
            double ref_sum = 0.0;
            for (int i = 0; i < n; ++i) {
                x[i] = std::sin(float(i) * 1.37f) * 3.0f + float(i % 5) * 0.11f;
                ref_y[i] = x[i] - mean;
                const double d = double(ref_y[i]);
                ref_sum += d * d;
            }
            const double sum = quant_tensor_vec_cvar_f32(n, y.data(), x.data(), mean);
            // The function returns the population variance (sum of squared
            // deviations / n), not the raw sum.
            const double ref_var = n > 0 ? ref_sum / double(n) : 0.0;
            bool y_ok = true;
            for (int i = 0; i < n; ++i) {
                if (std::fabs(double(y[i]) - double(ref_y[i])) > 1e-6) {
                    y_ok = false;
                }
            }
            char msg[128];
            std::snprintf(msg, sizeof(msg), "vec_cvar_f32 centered output n=%d", n);
            TEST_CHECK(y_ok, msg);
            std::snprintf(msg, sizeof(msg), "vec_cvar_f32 variance n=%d", n);
            TEST_CHECK_CLOSE(sum, ref_var, 1e-4 + 1e-4 * std::fabs(ref_var), msg);
        }
    }

    // Permuted-layout CPU kernels (ops.cpp QT-UNSUPPORTED-VARIANT sites):
    // contiguous and transposed-view runs must agree numerically.
    {
        PermGraphRunner runner;
        TEST_CHECK(runner.ok, "permute: CPU backend + sched initialise");

        // repeat F32: src [3,2] -> [6,4]
        const std::vector<float> rep_src = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
        std::vector<float> rep_expected(24);
        for (int i1 = 0; i1 < 4; ++i1) {
            for (int i0 = 0; i0 < 6; ++i0) { rep_expected[i0 + 6 * i1] = rep_src[(i0 % 3) + 3 * (i1 % 2)]; }
        }
        auto build_repeat = [&](bool permuted) {
            return [&, permuted](quant_tensor_context * ctx, std::vector<PermGraphRunner::Fill> & fills) -> quant_tensor_tensor * {
                quant_tensor_tensor * src = nullptr;
                if (permuted) {
                    auto * base = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 2, 3);
                    perm_fill_f32(fills, base, perm_transpose_physical(rep_src, 3, 2));
                    src = quant_tensor_transpose(ctx, base);
                } else {
                    src = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 3, 2);
                    perm_fill_f32(fills, src, rep_src);
                }
                return quant_tensor_repeat_4d(ctx, src, 6, 4, 1, 1);
            };
        };
        std::vector<char> out_c, out_p;
        TEST_CHECK(runner.run(build_repeat(false), out_c), "permute: repeat F32 contiguous runs");
        TEST_CHECK(runner.run(build_repeat(true),  out_p), "permute: repeat F32 transposed-src runs");
        TEST_CHECK(perm_close_f32(out_c, rep_expected, 1e-6), "permute: repeat F32 contiguous matches naive");
        TEST_CHECK(perm_close_f32(out_p, rep_expected, 1e-6), "permute: repeat F32 transposed-src matches naive");

        // repeat F16: src [3,2] -> [6,4]
        auto build_repeat16 = [&](bool permuted) {
            return [&, permuted](quant_tensor_context * ctx, std::vector<PermGraphRunner::Fill> & fills) -> quant_tensor_tensor * {
                quant_tensor_tensor * src = nullptr;
                if (permuted) {
                    auto * base = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F16, 2, 3);
                    perm_fill_f16(fills, base, perm_transpose_physical(rep_src, 3, 2));
                    src = quant_tensor_transpose(ctx, base);
                } else {
                    src = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F16, 3, 2);
                    perm_fill_f16(fills, src, rep_src);
                }
                return quant_tensor_repeat_4d(ctx, src, 6, 4, 1, 1);
            };
        };
        TEST_CHECK(runner.run(build_repeat16(false), out_c), "permute: repeat F16 contiguous runs");
        TEST_CHECK(runner.run(build_repeat16(true),  out_p), "permute: repeat F16 transposed-src runs");
        {
            bool ok16 = (out_p.size() == rep_expected.size() * sizeof(quant_tensor_fp16_t));
            if (ok16) {
                const auto * h = (const quant_tensor_fp16_t *) out_p.data();
                for (size_t i = 0; i < rep_expected.size(); ++i) {
                    if (std::fabs(double(quant_tensor_fp16_to_fp32(h[i])) - double(rep_expected[i])) > 1e-3) { ok16 = false; }
                }
            }
            TEST_CHECK(ok16, "permute: repeat F16 transposed-src matches naive");
        }

        // repeat I64: src [3,2] -> [6,4] (contiguous + transposed-src)
        {
            const std::vector<int64_t> i64_src = {10, 20, 30, 40, 50, 60};
            std::vector<int64_t> i64_expected(24);
            for (int i1 = 0; i1 < 4; ++i1) {
                for (int i0 = 0; i0 < 6; ++i0) { i64_expected[i0 + 6 * i1] = i64_src[(i0 % 3) + 3 * (i1 % 2)]; }
            }
            auto fill_i64 = [&](std::vector<PermGraphRunner::Fill> & fills, quant_tensor_tensor * t, const std::vector<int64_t> & vals) {
                PermGraphRunner::Fill f;
                f.t = t;
                f.bytes.resize(vals.size() * sizeof(int64_t));
                std::memcpy(f.bytes.data(), vals.data(), f.bytes.size());
                fills.push_back(std::move(f));
            };
            auto build_repeat_i64 = [&](bool permuted) {
                return [&, permuted](quant_tensor_context * ctx, std::vector<PermGraphRunner::Fill> & fills) -> quant_tensor_tensor * {
                    quant_tensor_tensor * src = nullptr;
                    if (permuted) {
                        auto * base = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_I64, 2, 3);
                        const auto phys_f = perm_transpose_physical(std::vector<float>{10.f, 20.f, 30.f, 40.f, 50.f, 60.f}, 3, 2);
                        std::vector<int64_t> phys(6);
                        for (int i = 0; i < 6; ++i) { phys[i] = (int64_t) phys_f[i]; }
                        fill_i64(fills, base, phys);
                        src = quant_tensor_transpose(ctx, base);
                    } else {
                        src = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_I64, 3, 2);
                        fill_i64(fills, src, i64_src);
                    }
                    return quant_tensor_repeat_4d(ctx, src, 6, 4, 1, 1);
                };
            };
            TEST_CHECK(runner.run(build_repeat_i64(false), out_c), "permute: repeat I64 contiguous runs");
            TEST_CHECK(runner.run(build_repeat_i64(true),  out_p), "permute: repeat I64 transposed-src runs");
            bool oki = (out_c.size() == i64_expected.size() * sizeof(int64_t)) &&
                       (std::memcmp(out_c.data(), i64_expected.data(), out_c.size()) == 0);
            TEST_CHECK(oki, "permute: repeat I64 contiguous matches naive");
            bool okp = (out_p.size() == i64_expected.size() * sizeof(int64_t)) &&
                       (std::memcmp(out_p.data(), i64_expected.data(), out_p.size()) == 0);
            TEST_CHECK(okp, "permute: repeat I64 transposed-src matches naive");
        }

        // repeat_back F32: src [6,4] -> shape of b [3,2]
        std::vector<float> rb_src(24);
        for (int i = 0; i < 24; ++i) { rb_src[i] = float(i) * 0.5f - 3.0f; }
        std::vector<float> rb_expected(6, 0.0f);
        for (int i1 = 0; i1 < 2; ++i1) {
            for (int i0 = 0; i0 < 3; ++i0) {
                float s = 0.0f;
                for (int a = 0; a < 2; ++a) {
                    for (int b = 0; b < 2; ++b) { s += rb_src[(i0 + 3 * a) + 6 * (i1 + 2 * b)]; }
                }
                rb_expected[i0 + 3 * i1] = s;
            }
        }
        auto build_repeat_back = [&](bool permuted) {
            return [&, permuted](quant_tensor_context * ctx, std::vector<PermGraphRunner::Fill> & fills) -> quant_tensor_tensor * {
                quant_tensor_tensor * src = nullptr;
                if (permuted) {
                    auto * base = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 4, 6);
                    perm_fill_f32(fills, base, perm_transpose_physical(rb_src, 6, 4));
                    src = quant_tensor_transpose(ctx, base);
                } else {
                    src = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 6, 4);
                    perm_fill_f32(fills, src, rb_src);
                }
                auto * b = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 3, 2);
                return quant_tensor_repeat_back(ctx, src, b);
            };
        };
        TEST_CHECK(runner.run(build_repeat_back(false), out_c), "permute: repeat_back contiguous runs");
        TEST_CHECK(runner.run(build_repeat_back(true),  out_p), "permute: repeat_back transposed-src runs");
        TEST_CHECK(perm_close_f32(out_c, rb_expected, 1e-5), "permute: repeat_back contiguous matches naive");
        TEST_CHECK(perm_close_f32(out_p, rb_expected, 1e-5), "permute: repeat_back transposed-src matches naive");

        // diag F32: src [4,1] -> [4,4]
        const std::vector<float> diag_src = {7.f, -2.f, 3.5f, 9.f};
        std::vector<float> diag_expected(16, 0.0f);
        for (int i = 0; i < 4; ++i) { diag_expected[i + 4 * i] = diag_src[i]; }
        auto build_diag = [&](bool permuted) {
            return [&, permuted](quant_tensor_context * ctx, std::vector<PermGraphRunner::Fill> & fills) -> quant_tensor_tensor * {
                quant_tensor_tensor * src = nullptr;
                if (permuted) {
                    auto * base = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 1, 4);
                    perm_fill_f32(fills, base, perm_transpose_physical(diag_src, 4, 1));
                    src = quant_tensor_transpose(ctx, base);
                } else {
                    src = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 4, 1);
                    perm_fill_f32(fills, src, diag_src);
                }
                return quant_tensor_diag(ctx, src);
            };
        };
        TEST_CHECK(runner.run(build_diag(false), out_c), "permute: diag contiguous runs");
        TEST_CHECK(runner.run(build_diag(true),  out_p), "permute: diag transposed-src runs");
        TEST_CHECK(perm_close_f32(out_c, diag_expected, 1e-6), "permute: diag contiguous matches naive");
        TEST_CHECK(perm_close_f32(out_p, diag_expected, 1e-6), "permute: diag transposed-src matches naive");

        // soft_max_ext_back F32: dy,y [3,2], scale 2
        const std::vector<float> sm_dy = {0.5f, -1.f, 2.f, 0.25f, 3.f, -0.75f};
        const std::vector<float> sm_y  = {0.2f, 0.3f, 0.5f, 0.4f, 0.1f, 0.5f};
        std::vector<float> sm_expected(6);
        for (int i1 = 0; i1 < 2; ++i1) {
            float dot = 0.0f;
            for (int i0 = 0; i0 < 3; ++i0) { dot += sm_y[i0 + 3 * i1] * sm_dy[i0 + 3 * i1]; }
            for (int i0 = 0; i0 < 3; ++i0) {
                sm_expected[i0 + 3 * i1] = 2.0f * (sm_dy[i0 + 3 * i1] - dot) * sm_y[i0 + 3 * i1];
            }
        }
        auto build_softmax_back = [&](bool permuted) {
            return [&, permuted](quant_tensor_context * ctx, std::vector<PermGraphRunner::Fill> & fills) -> quant_tensor_tensor * {
                quant_tensor_tensor * dy = nullptr;
                quant_tensor_tensor * y  = nullptr;
                if (permuted) {
                    auto * bdy = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 2, 3);
                    auto * by  = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 2, 3);
                    perm_fill_f32(fills, bdy, perm_transpose_physical(sm_dy, 3, 2));
                    perm_fill_f32(fills, by,  perm_transpose_physical(sm_y, 3, 2));
                    dy = quant_tensor_transpose(ctx, bdy);
                    y  = quant_tensor_transpose(ctx, by);
                } else {
                    dy = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 3, 2);
                    y  = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 3, 2);
                    perm_fill_f32(fills, dy, sm_dy);
                    perm_fill_f32(fills, y,  sm_y);
                }
                return quant_tensor_soft_max_ext_back(ctx, dy, y, 2.0f, 0.0f);
            };
        };
        TEST_CHECK(runner.run(build_softmax_back(false), out_c), "permute: soft_max_ext_back contiguous runs");
        TEST_CHECK(runner.run(build_softmax_back(true),  out_p), "permute: soft_max_ext_back transposed-srcs run");
        TEST_CHECK(perm_close_f32(out_c, sm_expected, 1e-6), "permute: soft_max_ext_back contiguous matches naive");
        TEST_CHECK(perm_close_f32(out_p, sm_expected, 1e-6), "permute: soft_max_ext_back transposed-srcs match naive");

        // cross_entropy_loss + back F32: logits/targets [4,3]
        const std::vector<float> cel_logits = {2.f, 0.f, -1.f, 0.5f,  -0.5f, 1.5f, 0.f, 2.f,  1.f, 1.f, -2.f, 0.f};
        const std::vector<float> cel_targets = {1.f, 0.f, 0.f, 0.f,  0.f, 0.f, 1.f, 0.f,  0.f, 0.f, 0.f, 1.f};
        auto cel_view = [&](quant_tensor_context * ctx, std::vector<PermGraphRunner::Fill> & fills,
                            bool permuted, const std::vector<float> & logical) -> quant_tensor_tensor * {
            if (permuted) {
                auto * base = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 3, 4);
                perm_fill_f32(fills, base, perm_transpose_physical(logical, 4, 3));
                return quant_tensor_transpose(ctx, base);
            }
            auto * t = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 4, 3);
            perm_fill_f32(fills, t, logical);
            return t;
        };
        auto build_cel = [&](bool permuted) {
            return [&, permuted](quant_tensor_context * ctx, std::vector<PermGraphRunner::Fill> & fills) -> quant_tensor_tensor * {
                auto * logits  = cel_view(ctx, fills, permuted, cel_logits);
                auto * targets = cel_view(ctx, fills, permuted, cel_targets);
                return quant_tensor_cross_entropy_loss(ctx, logits, targets);
            };
        };
        auto build_cel_back = [&](bool permuted) {
            return [&, permuted](quant_tensor_context * ctx, std::vector<PermGraphRunner::Fill> & fills) -> quant_tensor_tensor * {
                auto * logits  = cel_view(ctx, fills, permuted, cel_logits);
                auto * targets = cel_view(ctx, fills, permuted, cel_targets);
                auto * grad    = quant_tensor_new_tensor_1d(ctx, QUANT_TENSOR_TYPE_F32, 1);
                perm_fill_f32(fills, grad, std::vector<float>{1.0f});
                return quant_tensor_cross_entropy_loss_back(ctx, grad, logits, targets);
            };
        };
        TEST_CHECK(runner.run(build_cel(false), out_c), "permute: cross_entropy_loss contiguous runs");
        TEST_CHECK(runner.run(build_cel(true),  out_p), "permute: cross_entropy_loss transposed-srcs run");
        TEST_CHECK(perm_close_bytes(out_p, out_c, 1e-5), "permute: cross_entropy_loss transposed == contiguous");
        {
            // Naive true CE: -mean over rows of sum_i t_i * log_softmax(x)_i.
            double total = 0.0;
            for (int r = 0; r < 3; ++r) {
                double mx = -1e30, se = 0.0;
                for (int i = 0; i < 4; ++i) { mx = std::max(mx, double(cel_logits[r * 4 + i])); }
                for (int i = 0; i < 4; ++i) { se += std::exp(double(cel_logits[r * 4 + i]) - mx); }
                const double ls = std::log(se);
                for (int i = 0; i < 4; ++i) {
                    total += (double(cel_logits[r * 4 + i]) - mx - ls) * double(cel_targets[r * 4 + i]);
                }
            }
            const float expected = float(-total / 3.0);
            TEST_CHECK(perm_close_f32(out_c, {expected}, 1e-5), "permute: cross_entropy_loss contiguous matches naive CE");
            TEST_CHECK(perm_close_f32(out_p, {expected}, 1e-5), "permute: cross_entropy_loss transposed matches naive CE");
        }
        TEST_CHECK(runner.run(build_cel_back(false), out_c), "permute: cross_entropy_loss_back contiguous runs");
        TEST_CHECK(runner.run(build_cel_back(true),  out_p), "permute: cross_entropy_loss_back transposed-srcs run");
        TEST_CHECK(perm_close_bytes(out_p, out_c, 1e-5), "permute: cross_entropy_loss_back transposed == contiguous");

        // scale F32 out-of-place (fused vec_mad1 path, no memcpy): [5,3] * -2.5
        {
            const std::vector<float> sc_src = {1.f, -2.f, 3.f, 0.5f, -0.25f, 4.f, -5.f, 6.f, 0.f, 2.5f, -1.f, 0.75f, 8.f, -3.f, 1.25f};
            std::vector<float> sc_expected(sc_src.size());
            for (size_t i = 0; i < sc_src.size(); ++i) { sc_expected[i] = sc_src[i] * -2.5f; }
            auto build_scale = [&](quant_tensor_context * ctx, std::vector<PermGraphRunner::Fill> & fills) -> quant_tensor_tensor * {
                auto * a = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 5, 3);
                perm_fill_f32(fills, a, sc_src);
                return quant_tensor_scale(ctx, a, -2.5f);
            };
            TEST_CHECK(runner.run(build_scale, out_c), "permute: scale out-of-place runs");
            TEST_CHECK(perm_close_f32(out_c, sc_expected, 1e-6), "permute: scale fused mad1 path matches naive");
        }

        // solve_tri variants: all left/right x lower/upper x uni combos,
        // verified by substitution residual (A X == B or X A == B).
        {
            const int n = 4;
            auto run_solve_tri = [&](bool left, bool lower, bool uni, const char * tag) {
                // Math A (row-major), B (rows x cols), ggml physical = [col + ne0*row].
                const int brows = left ? n : 5;
                const int bcols = left ? 3 : n;
                std::vector<float> A(n * n), B(brows * bcols);
                for (int i = 0; i < n; ++i) {
                    for (int j = 0; j < n; ++j) {
                        float v = 0.0f;
                        if (lower && i > j) { v = float(i - j) * 0.5f + 0.25f; }
                        if (!lower && i < j) { v = float(j - i) * 0.75f - 0.5f; }
                        if (i == j) { v = uni ? 99.0f : 2.0f + float(i); }
                        A[i * n + j] = v;
                    }
                }
                for (int i = 0; i < brows * bcols; ++i) { B[i] = float(i % 7) - 3.0f; }
                auto build = [&](quant_tensor_context * ctx, std::vector<PermGraphRunner::Fill> & fills) -> quant_tensor_tensor * {
                    auto * ta = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, n, n);
                    std::vector<float> pa(n * n);
                    for (int r = 0; r < n; ++r) { for (int c = 0; c < n; ++c) { pa[c + n * r] = A[r * n + c]; } }
                    perm_fill_f32(fills, ta, pa);
                    auto * tb = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, bcols, brows);
                    std::vector<float> pb(brows * bcols);
                    for (int r = 0; r < brows; ++r) { for (int c = 0; c < bcols; ++c) { pb[c + bcols * r] = B[r * bcols + c]; } }
                    perm_fill_f32(fills, tb, pb);
                    return quant_tensor_solve_tri(ctx, ta, tb, left, lower, uni);
                };
                std::vector<char> out;
                char msg[128];
                std::snprintf(msg, sizeof(msg), "solve_tri %s runs", tag);
                TEST_CHECK(runner.run(build, out), msg);
                bool ok = (out.size() == B.size() * sizeof(float));
                if (ok) {
                    const float * Xp = (const float *) out.data();
                    auto X = [&](int r, int c) { return double(Xp[c + bcols * r]); };
                    auto Aeff = [&](int r, int c) { return (r == c && uni) ? 1.0 : double(A[r * n + c]); };
                    double worst = 0.0;
                    if (left) {
                        for (int r = 0; r < n; ++r) {
                            for (int c = 0; c < bcols; ++c) {
                                double s = 0.0;
                                for (int t = 0; t < n; ++t) { s += Aeff(r, t) * X(t, c); }
                                worst = std::max(worst, std::fabs(s - double(B[r * bcols + c])));
                            }
                        }
                    } else {
                        for (int r = 0; r < brows; ++r) {
                            for (int c = 0; c < n; ++c) {
                                double s = 0.0;
                                for (int t = 0; t < n; ++t) { s += X(r, t) * Aeff(t, c); }
                                worst = std::max(worst, std::fabs(s - double(B[r * bcols + c])));
                            }
                        }
                    }
                    ok = worst < 1e-3;
                }
                std::snprintf(msg, sizeof(msg), "solve_tri %s residual ~0", tag);
                TEST_CHECK(ok, msg);
            };
            run_solve_tri(true,  true,  false, "left/lower");
            run_solve_tri(true,  true,  true,  "left/lower/uni");
            run_solve_tri(true,  false, false, "left/upper");
            run_solve_tri(true,  false, true,  "left/upper/uni");
            run_solve_tri(false, true,  false, "right/lower");
            run_solve_tri(false, true,  true,  "right/lower/uni");
            run_solve_tri(false, false, false, "right/upper");
            run_solve_tri(false, false, true,  "right/upper/uni");
        }

        // add_cast less-strict constraint: b [16,1] repeats along dim 0 of
        // quantized a [32,2] (old can_repeat_rows required b.ne0 == a.ne0).
        {
            std::vector<char> abytes(2 * 34, 0);
            const float scales[2] = {0.5f, 0.25f};
            for (int row = 0; row < 2; ++row) {
                auto * blk = (uint8_t *) (abytes.data() + row * 34);
                const uint16_t h = quant_tensor_fp32_to_fp16(scales[row]);
                std::memcpy(blk, &h, sizeof(h));
                auto * qs = (int8_t *) (blk + 2);
                for (int i = 0; i < 32; ++i) { qs[i] = (int8_t) ((row == 0) ? (i - 16) : (16 - i)); }
            }
            std::vector<float> bvals(16);
            for (int i = 0; i < 16; ++i) { bvals[i] = float(i) * 0.1f; }
            std::vector<float> expected(64);
            for (int row = 0; row < 2; ++row) {
                for (int i = 0; i < 32; ++i) {
                    const float av = scales[row] * float(row == 0 ? (i - 16) : (16 - i));
                    expected[i + 32 * row] = av + bvals[i % 16];
                }
            }
            auto build_add_cast = [&](quant_tensor_context * ctx, std::vector<PermGraphRunner::Fill> & fills) -> quant_tensor_tensor * {
                auto * a = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_Q8_0, 32, 2);
                PermGraphRunner::Fill f;
                f.t = a;
                f.bytes = abytes;
                fills.push_back(std::move(f));
                auto * b = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 16, 1);
                perm_fill_f32(fills, b, bvals);
                return quant_tensor_add_cast(ctx, a, b, QUANT_TENSOR_TYPE_F32);
            };
            TEST_CHECK(runner.run(build_add_cast, out_c), "add_cast dim0-broadcast runs");
            TEST_CHECK(perm_close_f32(out_c, expected, 1e-4), "add_cast dim0-broadcast matches naive");
        }

        // get_rows non-F32 returns: F16/BF16 sources keep their type.
        {
            const std::vector<float> table = {1.f, 2.f, 3.f, 4.f,  5.f, 6.f, 7.f, 8.f,  9.f, 10.f, 11.f, 12.f};
            const std::vector<int32_t> idx = {2, 0, 2, 1};
            const std::vector<float> expected = {9.f, 10.f, 11.f, 12.f,  1.f, 2.f, 3.f, 4.f,  9.f, 10.f, 11.f, 12.f,  5.f, 6.f, 7.f, 8.f};
            auto build_get_rows16 = [&](quant_tensor_context * ctx, std::vector<PermGraphRunner::Fill> & fills) -> quant_tensor_tensor * {
                auto * a = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F16, 4, 3);
                perm_fill_f16(fills, a, table);
                auto * b = quant_tensor_new_tensor_1d(ctx, QUANT_TENSOR_TYPE_I32, 4);
                PermGraphRunner::Fill f;
                f.t = b;
                f.bytes.resize(idx.size() * sizeof(int32_t));
                std::memcpy(f.bytes.data(), idx.data(), f.bytes.size());
                fills.push_back(std::move(f));
                return quant_tensor_get_rows(ctx, a, b);
            };
            TEST_CHECK(runner.run(build_get_rows16, out_c), "get_rows F16-return runs");
            {
                bool ok16 = (out_c.size() == expected.size() * sizeof(quant_tensor_fp16_t));
                if (ok16) {
                    const auto * h = (const quant_tensor_fp16_t *) out_c.data();
                    for (size_t i = 0; i < expected.size(); ++i) {
                        if (std::fabs(double(quant_tensor_fp16_to_fp32(h[i])) - double(expected[i])) > 1e-3) { ok16 = false; }
                    }
                }
                TEST_CHECK(ok16, "get_rows F16-return rows copied in F16");
            }
            auto build_get_rowsbf = [&](quant_tensor_context * ctx, std::vector<PermGraphRunner::Fill> & fills) -> quant_tensor_tensor * {
                auto * a = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_BF16, 4, 3);
                PermGraphRunner::Fill f;
                f.t = a;
                f.bytes.resize(table.size() * sizeof(quant_tensor_bf16_t));
                auto * h = (quant_tensor_bf16_t *) f.bytes.data();
                for (size_t i = 0; i < table.size(); ++i) { h[i] = quant_tensor_fp32_to_bf16(table[i]); }
                fills.push_back(std::move(f));
                auto * b = quant_tensor_new_tensor_1d(ctx, QUANT_TENSOR_TYPE_I32, 4);
                PermGraphRunner::Fill fb;
                fb.t = b;
                fb.bytes.resize(idx.size() * sizeof(int32_t));
                std::memcpy(fb.bytes.data(), idx.data(), fb.bytes.size());
                fills.push_back(std::move(fb));
                return quant_tensor_get_rows(ctx, a, b);
            };
            TEST_CHECK(runner.run(build_get_rowsbf, out_c), "get_rows BF16-return runs");
            {
                bool okbf = (out_c.size() == expected.size() * sizeof(quant_tensor_bf16_t));
                if (okbf) {
                    const auto * h = (const quant_tensor_bf16_t *) out_c.data();
                    for (size_t i = 0; i < expected.size(); ++i) {
                        if (std::fabs(double(quant_tensor_bf16_to_fp32(h[i])) - double(expected[i])) > 1e-2) { okbf = false; }
                    }
                }
                TEST_CHECK(okbf, "get_rows BF16-return rows copied in BF16");
            }
            // get_rows_back F16 accumulation: grad rows scattered by idx.
            auto build_grb16 = [&](quant_tensor_context * ctx, std::vector<PermGraphRunner::Fill> & fills) -> quant_tensor_tensor * {
                const std::vector<float> grad = {1.f, 2.f, 3.f, 4.f,  0.5f, 0.5f, 0.5f, 0.5f,  -1.f, -2.f, -3.f, -4.f};
                auto * a = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F16, 4, 3);
                perm_fill_f16(fills, a, grad);
                auto * b = quant_tensor_new_tensor_1d(ctx, QUANT_TENSOR_TYPE_I32, 3);
                PermGraphRunner::Fill f;
                f.t = b;
                const int32_t gidx[3] = {1, 1, 0};
                f.bytes.resize(sizeof(gidx));
                std::memcpy(f.bytes.data(), gidx, sizeof(gidx));
                fills.push_back(std::move(f));
                auto * c = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F16, 4, 2);
                perm_fill_f16(fills, c, std::vector<float>(8, 0.0f));
                return quant_tensor_get_rows_back(ctx, a, b, c);
            };
            const std::vector<float> grb_expected = {-1.f, -2.f, -3.f, -4.f,  1.5f, 2.5f, 3.5f, 4.5f};
            TEST_CHECK(runner.run(build_grb16, out_c), "get_rows_back F16-return runs");
            {
                bool ok16 = (out_c.size() == grb_expected.size() * sizeof(quant_tensor_fp16_t));
                if (ok16) {
                    const auto * h = (const quant_tensor_fp16_t *) out_c.data();
                    for (size_t i = 0; i < grb_expected.size(); ++i) {
                        if (std::fabs(double(quant_tensor_fp16_to_fp32(h[i])) - double(grb_expected[i])) > 1e-3) { ok16 = false; }
                    }
                }
                TEST_CHECK(ok16, "get_rows_back F16 accumulates in F16");
            }
        }

        // ssm_conv dilation: sx [7,2,1], c [3,2], dilation 2 (span 5 <= 7).
        {
            const std::vector<float> sx = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f,  -1.f, -2.f, -3.f, -4.f, -5.f, -6.f, -7.f};
            const std::vector<float> cw = {0.5f, 1.0f, -0.25f,  2.0f, 0.0f, 1.0f};
            auto run_ssm = [&](int32_t dilation, const char * tag) {
                auto build = [&](quant_tensor_context * ctx, std::vector<PermGraphRunner::Fill> & fills) -> quant_tensor_tensor * {
                    auto * tsx = quant_tensor_new_tensor_3d(ctx, QUANT_TENSOR_TYPE_F32, 7, 2, 1);
                    perm_fill_f32(fills, tsx, sx);
                    auto * tc = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 3, 2);
                    perm_fill_f32(fills, tc, cw);
                    auto * o = quant_tensor_ssm_conv(ctx, tsx, tc);
                    quant_tensor_ssm_conv_set_dilation(o, dilation);
                    return o;
                };
                std::vector<char> out;
                char msg[128];
                std::snprintf(msg, sizeof(msg), "ssm_conv %s runs", tag);
                TEST_CHECK(runner.run(build, out), msg);
                const int nt = 7 - (3 - 1) * (int) dilation;
                std::vector<float> expected(2 * nt, 0.0f);
                for (int ch = 0; ch < 2; ++ch) {
                    for (int t = 0; t < nt; ++t) {
                        float s = 0.0f;
                        for (int k = 0; k < 3; ++k) { s += sx[(t + k * dilation) + 7 * ch] * cw[k + 3 * ch]; }
                        expected[ch + 2 * t] = s;
                    }
                }
                std::snprintf(msg, sizeof(msg), "ssm_conv %s matches naive", tag);
                TEST_CHECK(perm_close_f32(out, expected, 1e-5), msg);
            };
            run_ssm(1, "stride-1");
            run_ssm(2, "dilation-2");
        }

        // flash_attn_ext dense bias vs indexed-bias-with-mask equivalence:
        // D=4, q: 1 head x 1 token, k/v: 3 tokens, v = identity rows.
        // out = softmax(QK*scale + bias) since V selects rows by weight.
        {
            const std::vector<float> qv = {1.f, 0.f, 0.f, 0.f};
            const std::vector<float> kv = {1.f, 0.f, 0.f, 0.f,  0.f, 1.f, 0.f, 0.f,  0.f, 0.f, 1.f, 0.f};
            const std::vector<float> dbias = {0.0f, 0.5f, -0.5f};
            // expected softmax weights over scores [1,0,0] + bias
            double se = 0.0;
            const double scores[3] = {1.0, 0.5, -0.5};
            double mx = -1e30;
            for (double s : scores) { mx = std::max(mx, s); }
            for (double s : scores) { se += std::exp(s - mx); }
            std::vector<float> expected = {float(std::exp(scores[0] - mx) / se), float(std::exp(scores[1] - mx) / se), float(std::exp(scores[2] - mx) / se), 0.0f};

            auto build_dense = [&](quant_tensor_context * ctx, std::vector<PermGraphRunner::Fill> & fills) -> quant_tensor_tensor * {
                auto * tq = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 4, 1);
                perm_fill_f32(fills, tq, qv);
                auto * tk = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 4, 3);
                perm_fill_f32(fills, tk, kv);
                auto * tv = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 4, 3);
                perm_fill_f32(fills, tv, kv);
                auto * tmask = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F16, 3, 1);
                perm_fill_f16(fills, tmask, std::vector<float>(3, 0.0f));
                // dense bias [bins=3, q.ne2=1, 1, 1]
                auto * tb = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 3, 1);
                perm_fill_f32(fills, tb, dbias);
                auto * o = quant_tensor_flash_attn_ext(ctx, tq, tk, tv, tmask, 1.0f, 0.0f, 0.0f);
                quant_tensor_flash_attn_ext_set_bias(o, tb, nullptr);
                return o;
            };
            auto build_indexed = [&](quant_tensor_context * ctx, std::vector<PermGraphRunner::Fill> & fills) -> quant_tensor_tensor * {
                auto * tq = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 4, 1);
                perm_fill_f32(fills, tq, qv);
                auto * tk = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 4, 3);
                perm_fill_f32(fills, tk, kv);
                auto * tv = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 4, 3);
                perm_fill_f32(fills, tv, kv);
                auto * tmask = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F16, 3, 1);
                perm_fill_f16(fills, tmask, std::vector<float>(3, 0.0f));
                // indexed bias: bias [3, q.ne2=1, 1, 1], bins [kv=3, 1]
                auto * tb = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, 3, 1);
                perm_fill_f32(fills, tb, dbias);
                auto * tidx = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_I32, 3, 1);
                PermGraphRunner::Fill f;
                f.t = tidx;
                const int32_t bins[3] = {0, 1, 2};
                f.bytes.resize(sizeof(bins));
                std::memcpy(f.bytes.data(), bins, sizeof(bins));
                fills.push_back(std::move(f));
                auto * o = quant_tensor_flash_attn_ext(ctx, tq, tk, tv, tmask, 1.0f, 0.0f, 0.0f);
                quant_tensor_flash_attn_ext_set_bias(o, tb, tidx);
                return o;
            };
            std::vector<char> out_d, out_i;
            TEST_CHECK(runner.run(build_dense, out_d), "flash_attn dense bias runs");
            TEST_CHECK(runner.run(build_indexed, out_i), "flash_attn indexed bias runs");
            TEST_CHECK(perm_close_f32(out_d, expected, 1e-4), "flash_attn dense bias == naive softmax");
            TEST_CHECK(perm_close_bytes(out_i, out_d, 1e-5), "flash_attn indexed == dense");
        }

        // upscale bicubic antialias anchors: constant field stays constant;
        // scale-2 impulse response equals the 4-tap cubic at identity scale.
        {
            auto build_aa = [&](bool constant) {
                return [constant](quant_tensor_context * ctx, std::vector<PermGraphRunner::Fill> & fills) -> quant_tensor_tensor * {
                    const int in = constant ? 8 : 4;
                    const int ou = constant ? 8 : 8;
                    auto * a = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, in, in);
                    std::vector<float> vals((size_t) in * in, 0.0f);
                    if (constant) {
                        std::fill(vals.begin(), vals.end(), 3.25f);
                    } else {
                        vals[1 + in * 1] = 1.0f; // impulse at (1,1)
                    }
                    perm_fill_f32(fills, a, vals);
                    return quant_tensor_interpolate(ctx, a, ou, ou, 1, 1,
                        (uint32_t) QUANT_TENSOR_SCALE_MODE_BICUBIC | (uint32_t) QUANT_TENSOR_SCALE_FLAG_ANTIALIAS);
                };
            };
            std::vector<char> out_aa;
            TEST_CHECK(runner.run(build_aa(true), out_aa), "upscale AA-bicubic constant runs");
            TEST_CHECK(perm_close_f32(out_aa, std::vector<float>(64, 3.25f), 1e-5), "upscale AA-bicubic constant field preserved");
            TEST_CHECK(runner.run(build_aa(false), out_aa), "upscale AA-bicubic impulse runs");
            {
                const float * o = (const float *) out_aa.data();
                // src (1,1); dst scale 2. Independent recomputation of the
                // kernel's AA bicubic weights (support 2, invscale 0.5,
                // window bounds truncated like the bilinear AA branch,
                // normalized): center (3,3)=0.183541..., neighbor (2,2)=0.203722...
                TEST_CHECK(std::fabs(double(o[3 + 8 * 3]) - 0.18354108734629615) < 1e-4, "upscale AA-bicubic impulse center weight");
                TEST_CHECK(std::fabs(double(o[2 + 8 * 2]) - 0.20372193351291815) < 1e-4, "upscale AA-bicubic impulse neighbor weight");
            }
        }
    }

    return ::quant::test::TestRunner::instance().report();
}
