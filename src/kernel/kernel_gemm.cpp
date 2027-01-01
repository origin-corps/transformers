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
namespace {

// Accumulate a 4x16 tile (1x16 at the bottom edge). Never split the dot
// product into partial sums: each new panel continues the same FMA chain.
template<bool trans_a, int rows>
inline void gemm_tile(const float* A, const float* B, float* C, int M, int N, int K,
                      int m, int n, int begin, int end) {
    __m256 lo[rows], hi[rows];
    for (int r = 0; r < rows; ++r) {
        const float* c = C + (size_t)(m + r) * N + n;
        lo[r] = begin ? _mm256_loadu_ps(c) : _mm256_setzero_ps();
        hi[r] = begin ? _mm256_loadu_ps(c + 8) : _mm256_setzero_ps();
    }
    for (int k = begin; k < end; ++k) {
        const float* b = B + (size_t)k * N + n;
        const __m256 x = _mm256_loadu_ps(b);
        const __m256 y = _mm256_loadu_ps(b + 8);
        for (int r = 0; r < rows; ++r) {
            const size_t index = trans_a ? (size_t)k * M + m + r : (size_t)(m + r) * K + k;
            const __m256 a = _mm256_set1_ps(A[index]);
            lo[r] = _mm256_fmadd_ps(a, x, lo[r]);
            hi[r] = _mm256_fmadd_ps(a, y, hi[r]);
        }
    }
    for (int r = 0; r < rows; ++r) {
        float* c = C + (size_t)(m + r) * N + n;
        _mm256_storeu_ps(c, lo[r]);
        _mm256_storeu_ps(c + 8, hi[r]);
    }
}

template<bool trans_a>
void gemm_fma(const float* A, const float* B, float* C, int M, int N, int K) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        std::fill_n(C, (size_t)M * N, 0.0f);
        return;
    }
    constexpr int panel = 64;
    const int full = N - N % 16;
    for (int m0 = 0; m0 < M; m0 += std::min(panel, M - m0)) {
        const int end = m0 + std::min(panel, M - m0);
        for (int k0 = 0; k0 < K; k0 += std::min(panel, K - k0)) {
            const int stop = k0 + std::min(panel, K - k0);
            for (int n = 0; n < full; n += 16) {
                int m = m0;
                for (; end - m >= 4; m += 4)
                    gemm_tile<trans_a, 4>(A, B, C, M, N, K, m, n, k0, stop);
                for (; m < end; ++m)
                    gemm_tile<trans_a, 1>(A, B, C, M, N, K, m, n, k0, stop);
            }
        }
    }
    for (int n = full; n < N; n += std::min(8, N - n)) {
        const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(N - n), lanes);
        for (int m = 0; m < M; ++m) {
            __m256 sum = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                const size_t index = trans_a ? (size_t)k * M + m : (size_t)m * K + k;
                const __m256 x = _mm256_maskload_ps(B + (size_t)k * N + n, mask);
                sum = _mm256_fmadd_ps(_mm256_set1_ps(A[index]), x, sum);
            }
            _mm256_maskstore_ps(C + (size_t)m * N + n, mask, sum);
        }
    }
}

} // namespace

void avx2_gemm(const float* A, const float* B, float* C, int M, int N, int K) {
    gemm_fma<false>(A, B, C, M, N, K);
}

void avx2_gemm_at(const float* A, const float* B, float* C, int M, int N, int K) {
    gemm_fma<true>(A, B, C, M, N, K);
}
#else
void avx2_gemm(const float* A, const float* B, float* C, int M, int N, int K) {
    scalar_gemm(A, B, C, M, N, K);
}

void avx2_gemm_at(const float* A, const float* B, float* C, int M, int N, int K) {
    if (M <= 0 || N <= 0) return;
    std::fill_n(C, (size_t)M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        float* c = C + (size_t)m * N;
        for (int k = 0; k < K; ++k) {
            const float a = A[(size_t)k * M + m];
            const float* b = B + (size_t)k * N;
            for (int n = 0; n < N; ++n) c[n] += a * b[n];
        }
    }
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
