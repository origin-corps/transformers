// test_math_tiled.cpp — numerical proof for the D-6 tiled-GEMM rewrite.
//
// The AVX2 tiled-GEMM subsystem in src/math/math_avx2_tiled.cpp had never been
// compiled before (it lived behind #if defined(QUANT_AVX2) while no build
// defined that macro). The D-6 rewrite restructured it onto the ggml/llama.cpp
// pattern — the transpose is applied ONCE at panel pack time and the
// micro-kernel always runs on canonical packed panels.
//
// Two things must be proven here, not assumed:
//   1. the packed product is numerically right for ALL FOUR transpose variants
//      (None / TransA / TransB / TransAB) — a wrong panel shape reads panel_A
//      as K×M instead of M×K and silently computes the wrong product,
//   2. the activation is applied over each row's N VALID columns only, never
//      over the row-stride padding (the old `apply_activation(C, M*ldc, act)`
//      walked past each row and, with ldc > N, past the buffer).
//
// Every case is checked against a straightforward scalar reference.
#include "quant/math_tiled.h"
#include "quant/math.h"
#include "quant/test.h"

#include <cstdio>
#include <cmath>
#include <vector>

using namespace quant;
using namespace quant::math;

namespace {

// Reference C = alpha * op(A) * op(B) + beta * C, with the same transpose
// semantics the engine uses.
void ref_gemm(float alpha,
              const float* A, int64_t lda,
              const float* B, int64_t ldb,
              float beta,
              float* C, int64_t ldc,
              int64_t M, int64_t N, int64_t K,
              Transpose trans) {
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                float a, b;
                switch (trans) {
                    case Transpose::None:   a = A[i * lda + k]; b = B[k * ldb + j]; break;
                    case Transpose::TransA: a = A[k * lda + i]; b = B[k * ldb + j]; break;
                    case Transpose::TransB: a = A[i * lda + k]; b = B[j * ldb + k]; break;
                    case Transpose::TransAB:a = A[k * lda + i]; b = B[j * ldb + k]; break;
                    default: break;
                }
                sum += a * b;
            }
            C[i * ldc + j] = alpha * sum + beta * C[i * ldc + j];
        }
    }
}

float max_abs_diff(const float* a, const float* b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

// Max abs difference over each row's N VALID columns only.
//
// C is stored with a row stride `ldc` that is normally > N, so the memory
// layout is NOT a dense M*N block: element (i, j) lives at i*ldc + j. A flat
// M*N comparison would read the row padding of one row as the first columns of
// the next, and the padding holds a different sentinel than the reference
// buffer - which shows up as a constant, meaningless error magnitude instead
// of a real numeric difference.
float max_abs_diff_rows(const float* a, const float* b,
                        int64_t M, int64_t N, int64_t ldc) {
    float m = 0.0f;
    for (int64_t i = 0; i < M; ++i)
        for (int64_t j = 0; j < N; ++j) {
            const float d = std::fabs(a[(size_t)(i * ldc + j)] - b[(size_t)(i * ldc + j)]);
            if (d > m) m = d;
        }
    return m;
}

// One case: row-major A (M x K) and B (K x N), a row stride that leaves
// padding after each row of C, and the given transpose.
void run_case(const char* name, int64_t M, int64_t N, int64_t K,
              int64_t lda, int64_t ldb, int64_t ldc,
              Transpose trans, float alpha, float beta) {
    std::vector<float> A((size_t)(lda * (trans == Transpose::TransA || trans == Transpose::TransAB ? K : M)), 0.0f);
    std::vector<float> B((size_t)(ldb * (trans == Transpose::TransB || trans == Transpose::TransAB ? N : K)), 0.0f);
    std::vector<float> C((size_t)(ldc * M), -7.0f);
    // R must start from the SAME sentinel as C: beta*C is part of the BLAS
    // contract (C = alpha*op(A)*op(B) + beta*C), so a reference starting from
    // a different initial C would silently compare beta*sentinel as an error.
    std::vector<float> R((size_t)(ldc * M), -7.0f);

    for (size_t i = 0; i < A.size(); ++i) A[i] = std::sin(0.37f * (float)i) * 0.5f;
    for (size_t i = 0; i < B.size(); ++i) B[i] = std::cos(0.21f * (float)i) * 0.5f;
    // Pre-fill C with a known pattern so beta != 1 is exercised, and so the
    // row padding holds a sentinel we can check was NOT touched.
    for (size_t i = 0; i < C.size(); ++i) C[i] = -7.0f;

    ref_gemm(alpha, A.data(), lda, B.data(), ldb, beta, R.data(), ldc, M, N, K, trans);

    gemm_tiled(alpha, A.data(), lda, B.data(), ldb, beta, C.data(), ldc,
               M, N, K, trans, false);

    const float err = max_abs_diff_rows(C.data(), R.data(), M, N, ldc);
    const float tol = 2e-3f * std::fabs(alpha) + 2e-3f;
    char msg[220];
    snprintf(msg, sizeof(msg),
             "%s: M=%lld N=%lld K=%lld ldc=%lld err=%.3e (tol %.1e)",
             name, (long long)M, (long long)N, (long long)K, (long long)ldc,
             (double)err, (double)tol);
    TEST_CHECK(err <= tol, msg);

    // The row padding (columns N..ldc-1) must be untouched: the engine only
    // promises the leading N columns of each row.
    bool pad_intact = true;
    for (int64_t i = 0; i < M; ++i)
        for (int64_t j = N; j < ldc; ++j)
            if (C[(size_t)(i * ldc + j)] != -7.0f) { pad_intact = false; break; }
    snprintf(msg, sizeof(msg), "%s: row padding untouched", name);
    TEST_CHECK(pad_intact, msg);
}

} // namespace

static void test_tiled_gemm_transposes() {
    TEST_SUITE("math tiled gemm — transpose variants");
    // A tile-aligned case and a ragged case, each with padding after C's rows.
    run_case("None",   64, 64, 64, 64, 64, 72, Transpose::None,   1.0f, 0.0f);
    run_case("TransA", 64, 64, 64, 64, 64, 72, Transpose::TransA, 1.0f, 0.0f);
    run_case("TransB", 64, 64, 64, 64, 64, 72, Transpose::TransB, 1.0f, 0.0f);
    run_case("TransAB",64, 64, 64, 64, 64, 72, Transpose::TransAB,1.0f, 0.0f);
    // Ragged: tiles that are not multiples of TILE_M/TILE_N/TILE_K, plus a
    // beta != 1 so the C accumulate path is exercised. ldb must be >= N (like
    // every row-major leading dimension) - a smaller stride reads past B.
    run_case("ragged-None",   37, 53, 41, 41, 53, 61, Transpose::None,   0.75f, 0.5f);
    run_case("ragged-TransA", 37, 53, 41, 41, 53, 61, Transpose::TransA, 0.75f, 0.5f);
    run_case("ragged-TransB", 37, 53, 41, 41, 53, 61, Transpose::TransB, 0.75f, 0.5f);
    run_case("ragged-TransAB",37, 53, 41, 41, 53, 61, Transpose::TransAB,0.75f, 0.5f);
    // Small tiles (edge path).
    run_case("tiny-None", 3, 5, 7, 7, 7, 9, Transpose::None, 1.0f, 0.0f);
}

static void test_tiled_gemm_act_bounds() {
    TEST_SUITE("math tiled gemm — activation bounds (D-6 bug #3)");
    // C has a row stride larger than N. The activation must touch only the
    // leading N columns of each row; the padding must keep its sentinel.
    // ldb must be >= N (B is row-major K x N), otherwise the GEMM reads past
    // the end of each B row.
    const int64_t M = 20, N = 24, K = 16, lda = 16, ldb = 24, ldc = 32;
    std::vector<float> A((size_t)(lda * M), 0.0f);
    std::vector<float> B((size_t)(ldb * K), 0.0f);
    std::vector<float> C((size_t)(ldc * M), -7.0f);
    std::vector<float> R((size_t)(ldc * M), -7.0f);
    for (size_t i = 0; i < A.size(); ++i) A[i] = std::sin(0.11f * (float)i);
    for (size_t i = 0; i < B.size(); ++i) B[i] = std::cos(0.19f * (float)i);

    gemm_tiled_act(1.0f, A.data(), lda, B.data(), ldb, 0.0f, C.data(), ldc,
                   M, N, K, Activation::ReLU, Transpose::None);
    // Reference: plain GEMM then ReLU over the valid columns only.
    ref_gemm(1.0f, A.data(), lda, B.data(), ldb, 0.0f, R.data(), ldc, M, N, K, Transpose::None);
    for (int64_t i = 0; i < M; ++i)
        for (int64_t j = 0; j < N; ++j)
            if (R[(size_t)(i * ldc + j)] < 0.0f) R[(size_t)(i * ldc + j)] = 0.0f;

    const float err = max_abs_diff_rows(C.data(), R.data(), M, N, ldc);
    char msg[200];
    snprintf(msg, sizeof(msg), "gemm_tiled_act values match (err=%.3e)", (double)err);
    TEST_CHECK(err <= 2e-3f, msg);

    bool pad_intact = true;
    for (int64_t i = 0; i < M; ++i)
        for (int64_t j = N; j < ldc; ++j)
            if (C[(size_t)(i * ldc + j)] != -7.0f) { pad_intact = false; break; }
    TEST_CHECK(pad_intact, "gemm_tiled_act leaves the row padding untouched");
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("Transformers-Fusion — Math Tiled Test Suite\n");
    printf("==========================================\n");

    test_tiled_gemm_transposes();
    test_tiled_gemm_act_bounds();

    printf("\n==========================================\n");
    return TEST_REPORT() > 0 ? 1 : 0;
}
