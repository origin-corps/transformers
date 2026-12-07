// test_ggmltodo_fixes.cpp - Targeted proof for the ggml-TODO completion slice
// (docs/ggml-todo-census.md). Covers the host-verifiable implemented clusters:
//   * UE4M3 encode: round-to-nearest-even, subnormal carry, exp-15 finite range
//   * UE4M3 decode: valid values still decode correctly (invalid ones assert)
//   * NVFP4 row validation rejects NaN / sign-bit-set UE4M3 scales
//   * quant_tensor_vec_cvar_f32 chained-width tails match the scalar reference
#include "quant/test.h"

#include "quant_tensor_impl.h" // quant_tensor_fp32_to_ue4m3 / quant_tensor_ue4m3_to_fp32

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" double quant_tensor_vec_cvar_f32(int n, float * y, const float * x, float mean);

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

    return ::quant::test::TestRunner::instance().report();
}
