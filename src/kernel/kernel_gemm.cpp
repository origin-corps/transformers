#include "quant/kernel.h"

#include <algorithm>

#if defined(QUANT_AVX2)
#include <immintrin.h>
#endif

namespace quant {
namespace kernel {

// C[M,N] = A[M,K] x B[K,N] — scalar reference GEMM (overwrites C)
void scalar_gemm(const float* A, const float* B, float* C,
                 int M, int N, int K) {
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++)
                acc += A[(size_t)m * K + k] * B[(size_t)k * N + n];
            C[(size_t)m * N + n] = acc;
        }
    }
}

// C[M,N] = A[M,K] x B[N,K]^T — B is row-major {N, K} (e.g. Linear weights {out, in})
void scalar_gemm_bt(const float* A, const float* B, float* C,
                    int M, int N, int K) {
    for (int m = 0; m < M; m++) {
        const float* a_row = A + (size_t)m * K;
        for (int n = 0; n < N; n++) {
            const float* b_row = B + (size_t)n * K;
            float acc = 0.0f;
            for (int k = 0; k < K; k++)
                acc += a_row[k] * b_row[k];
            C[(size_t)m * N + n] = acc;
        }
    }
}

#if defined(QUANT_AVX2)
// AVX2 variant of scalar_gemm_bt: 8-wide dot products over K
void avx2_gemm_bt(const float* A, const float* B, float* C,
                  int M, int N, int K) {
    for (int m = 0; m < M; m++) {
        const float* a_row = A + (size_t)m * K;
        for (int n = 0; n < N; n++) {
            const float* b_row = B + (size_t)n * K;
            __m256 acc = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                __m256 av = _mm256_loadu_ps(a_row + k);
                __m256 bv = _mm256_loadu_ps(b_row + k);
                acc = _mm256_fmadd_ps(av, bv, acc);
            }
            float sum = 0.0f;
            alignas(32) float lanes[8]; _mm256_storeu_ps(lanes, acc); for (int r = 0; r < 8; r++) sum += lanes[r];
            for (; k < K; k++) sum += a_row[k] * b_row[k];
            C[(size_t)m * N + n] = sum;
        }
    }
}
#else
void avx2_gemm_bt(const float* A, const float* B, float* C,
                  int M, int N, int K) {
    scalar_gemm_bt(A, B, C, M, N, K);
}
#endif

// C[M,N] = A[M,K] x B[K,N] — 64x64 block-tiled GEMM (cache-friendly)
void tiled_gemm(const float* A, const float* B, float* C,
                int M, int N, int K) {
    const int T = 64;
    for (int m0 = 0; m0 < M; m0 += T) {
        const int m1 = std::min(m0 + T, M);
        for (int n0 = 0; n0 < N; n0 += T) {
            const int n1 = std::min(n0 + T, N);
            for (int m = m0; m < m1; m++)
                for (int n = n0; n < n1; n++)
                    C[(size_t)m * N + n] = 0.0f;
            for (int k0 = 0; k0 < K; k0 += T) {
                const int k1 = std::min(k0 + T, K);
                for (int m = m0; m < m1; m++) {
                    for (int n = n0; n < n1; n++) {
                        float acc = 0.0f;
                        for (int k = k0; k < k1; k++)
                            acc += A[(size_t)m * K + k] * B[(size_t)k * N + n];
                        C[(size_t)m * N + n] += acc;
                    }
                }
            }
        }
    }
}

#if defined(QUANT_AVX2)
// C[M,N] = A[M,K] x B[K,N] — AVX2 GEMM.
// DEFECT FIX (2026-11-17, D-5): the previous body loaded 8 CONSECUTIVE A
// values and 8 CONSECUTIVE B values and accumulated their elementwise
// products — that is sum_k A[m][k..k+7]*B[k..k+7][n], i.e. 8 different
// dot products interleaved into one accumulator, then horizontally summed.
// The result was garbage for any K > 8 (test_backends_realonly T2/T3
// measured max-abs-err 3.01). This path never ran before the AVX2
// enablement fix (BASELINE.md §7): the scalar fallback compiled instead,
// so the bug was invisible.
//
// Rewritten as a register-blocked FMA kernel: MR = 4 rows of A, NR = 8
// columns of B per vector, one FMA per (row, vector) per k. B is read
// row-major ([K,N]) with contiguous 8-wide loads; A rows are broadcast.
void avx2_gemm(const float* A, const float* B, float* C,
               int M, int N, int K) {
    constexpr int MR = 4;
    constexpr int NR = 8;

    for (int m0 = 0; m0 < M; m0 += MR) {
        const int mrows = (m0 + MR <= M) ? MR : (M - m0);

        for (int n0 = 0; n0 < N; n0 += NR) {
            const int ncols = (n0 + NR <= N) ? NR : (N - n0);

            __m256 acc[MR];
            for (int r = 0; r < MR; r++) acc[r] = _mm256_setzero_ps();

            for (int k = 0; k < K; k++) {
                const float* b_row = B + (size_t)k * N + n0;
                __m256 bv;
                if (ncols == NR) {
                    bv = _mm256_loadu_ps(b_row);
                } else {
                    // Column tail: zero-pad so the masked lanes contribute 0.
                    alignas(32) float btail[NR] = {0,0,0,0,0,0,0,0};
                    for (int t = 0; t < ncols; t++) btail[t] = b_row[t];
                    bv = _mm256_load_ps(btail);
                }
                for (int r = 0; r < mrows; r++) {
                    const __m256 av = _mm256_set1_ps(A[(size_t)(m0 + r) * K + k]);
                    acc[r] = _mm256_fmadd_ps(av, bv, acc[r]);
                }
            }

            for (int r = 0; r < mrows; r++) {
                float* crow = C + (size_t)(m0 + r) * N + n0;
                if (ncols == NR) {
                    _mm256_storeu_ps(crow, acc[r]);
                } else {
                    alignas(32) float cout[NR];
                    _mm256_store_ps(cout, acc[r]);
                    for (int t = 0; t < ncols; t++) crow[t] = cout[t];
                }
            }
        }
    }
}
#else
void avx2_gemm(const float* A, const float* B, float* C,
               int M, int N, int K) {
    scalar_gemm(A, B, C, M, N, K);
}
#endif

#if defined(QUANT_AVX2)
// C[M,N] = A[M,K] x B[K,N] — AVX2, 64x64 cache tiles + 4x8 register tiles.
// DEFECT FIX (2026-11-17, D-5): same interleaved-dot-product bug as
// avx2_gemm above (8 consecutive A lanes x 8 consecutive B lanes
// accumulated elementwise). Rewritten on the same correct 4x8 FMA
// pattern, wrapped in cache tiling.
void avx2_tiled_gemm(const float* A, const float* B, float* C,
                     int M, int N, int K) {
    constexpr int T = 64;   // cache tile (fits L1/L2 working set)
    constexpr int MR = 4;   // register tile rows
    constexpr int NR = 8;   // register tile cols = AVX2 width

    for (int m0 = 0; m0 < M; m0 += T) {
        const int m1 = std::min(m0 + T, M);
        for (int n0 = 0; n0 < N; n0 += T) {
            const int n1 = std::min(n0 + T, N);
            for (int k0 = 0; k0 < K; k0 += T) {
                const int k1 = std::min(k0 + T, K);
                for (int mm = m0; mm < m1; mm += MR) {
                    const int mrows = (mm + MR <= m1) ? MR : (m1 - mm);
                    for (int nn = n0; nn < n1; nn += NR) {
                        const int ncols = (nn + NR <= n1) ? NR : (n1 - nn);

                        __m256 acc[MR];
                        for (int r = 0; r < MR; r++) acc[r] = _mm256_setzero_ps();

                        for (int k = k0; k < k1; k++) {
                            const float* b_row = B + (size_t)k * N + nn;
                            __m256 bv;
                            if (ncols == NR) {
                                bv = _mm256_loadu_ps(b_row);
                            } else {
                                alignas(32) float btail[NR] = {0,0,0,0,0,0,0,0};
                                for (int t = 0; t < ncols; t++) btail[t] = b_row[t];
                                bv = _mm256_load_ps(btail);
                            }
                            for (int r = 0; r < mrows; r++) {
                                const __m256 av =
                                    _mm256_set1_ps(A[(size_t)(mm + r) * K + k]);
                                acc[r] = _mm256_fmadd_ps(av, bv, acc[r]);
                            }
                        }

                        for (int r = 0; r < mrows; r++) {
                            float* crow = C + (size_t)(mm + r) * N + nn;
                            if (ncols == NR) {
                                if (k0 == 0) {
                                    _mm256_storeu_ps(crow, acc[r]);
                                } else {
                                    __m256 prev = _mm256_loadu_ps(crow);
                                    _mm256_storeu_ps(crow, _mm256_add_ps(prev, acc[r]));
                                }
                            } else {
                                alignas(32) float cout[NR];
                                _mm256_store_ps(cout, acc[r]);
                                for (int t = 0; t < ncols; t++)
                                    crow[t] += cout[t];
                            }
                        }
                    }
                }
            }
        }
    }
}
#else
void avx2_tiled_gemm(const float* A, const float* B, float* C,
                     int M, int N, int K) {
    tiled_gemm(A, B, C, M, N, K);
}
#endif

} // namespace kernel
} // namespace quant
