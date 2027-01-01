#undef NDEBUG   // Release defines NDEBUG (/O2 /Ob2 /DNDEBUG), which compiles every
                // assert() below out of the binary. Tests that rely on assert()
                // were passing vacuously; this keeps them live in Release too.
// test_kernel.cpp — Unit test for Transformers-Fusion SIMD kernels
#include "quant/kernel.h"
#include <iostream>
#include <vector>
#include <cassert>
#include <cmath>

static void test_gradient_tiles(int rows, int cols, int inner) {
    std::vector<float> a(rows * inner), at(rows * inner), b(inner * cols);
    std::vector<float> regular(rows * cols, -1.0f), transposed(rows * cols, -2.0f);
    for (int m = 0; m < rows; ++m) {
        for (int k = 0; k < inner; ++k) {
            const float value = (float)((m * 7 + k * 13) % 19 - 9) / 11.0f;
            a[m * inner + k] = at[k * rows + m] = value;
        }
    }
    for (size_t i = 0; i < b.size(); ++i) b[i] = (float)((int)(i % 13) - 6) / 7.0f;
    quant::kernel::avx2_gemm(a.data(), b.data(), regular.data(), rows, cols, inner);
    quant::kernel::avx2_gemm_at(at.data(), b.data(), transposed.data(), rows, cols, inner);
    for (int m = 0; m < rows; ++m) {
        for (int n = 0; n < cols; ++n) {
            float sum = 0.0f;
            for (int k = 0; k < inner; ++k) {
#if defined(QUANT_AVX2)
                sum = std::fma(a[m * inner + k], b[k * cols + n], sum);
#else
                sum += a[m * inner + k] * b[k * cols + n];
#endif
            }
            assert(regular[m * cols + n] == sum);
            assert(transposed[m * cols + n] == sum);
        }
    }
}

int main() {
    std::cout << "=========================================" << std::endl;
    std::cout << "     Transformers-Fusion SIMD Kernel Unit Tests      " << std::endl;
    std::cout << "=========================================" << std::endl;

    constexpr int M = 4, N = 4, K = 64;
    std::vector<float> A(M * K, 1.0f);
    std::vector<float> B(K * N, 2.0f);
    std::vector<float> C(M * N, 0.0f);

    std::cout << "[Test 1] Testing scalar_gemm..." << std::endl;
    quant::kernel::scalar_gemm(A.data(), B.data(), C.data(), M, N, K);
    for (int i = 0; i < M * N; i++) {
        assert(std::abs(C[i] - 128.0f) < 1e-4f);
    }
    std::cout << "  -> PASSED: scalar_gemm verified!" << std::endl;

    std::cout << "[Test 2] Testing tiled_gemm..." << std::endl;
    std::fill(C.begin(), C.end(), 0.0f);
    quant::kernel::tiled_gemm(A.data(), B.data(), C.data(), M, N, K);
    for (int i = 0; i < M * N; i++) {
        assert(std::abs(C[i] - 128.0f) < 1e-4f);
    }
    std::cout << "  -> PASSED: tiled_gemm verified!" << std::endl;

    std::cout << "[Test 3] Testing avx2_gemm..." << std::endl;
    std::fill(C.begin(), C.end(), 0.0f);
    quant::kernel::avx2_gemm(A.data(), B.data(), C.data(), M, N, K);
    for (int i = 0; i < M * N; i++) {
        assert(std::abs(C[i] - 128.0f) < 1e-4f);
    }
    std::cout << "  -> PASSED: avx2_gemm verified!" << std::endl;

    test_gradient_tiles(67, 47, 133);
    test_gradient_tiles(5, 8, 1);
    test_gradient_tiles(1, 17, 65);
    test_gradient_tiles(4, 16, 0);

    std::cout << "\nALL SIMD KERNEL TESTS PASSED!" << std::endl;
    return 0;
}
