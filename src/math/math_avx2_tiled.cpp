#include "quant/math_tiled.h"
#include "quant/math.h"
#include "quant/tensor.h"

#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>

#if defined(QUANT_AVX2)

#include <immintrin.h>
#include "quant/detail/exp_avx2.h"

namespace quant {
namespace math {

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------
static inline const float* rd(const Tensor& t) { return t.data<float>(); }
static inline float* wr(Tensor& t) { return t.data<float>(); }

// ---------------------------------------------------------------------------
// AVX2 exp approximation — see quant/detail/exp_avx2.h (DEDUP: was
// triplicated byte-identical in math_avx2/_tensor/_tiled).
// ---------------------------------------------------------------------------
using detail::exp_ps;

// ---------------------------------------------------------------------------
// AVX2 inner kernel over PACKED panels.
// ---------------------------------------------------------------------------
// DEFECT FIX (2026-11-18, D-6): this entire tiled-GEMM subsystem had never
// been compiled before the AVX2 enablement fix (BASELINE.md §7) — it lived
// behind #if defined(QUANT_AVX2) while no build ever defined that macro.
// Three live bugs surfaced the moment it compiled:
//   1. acc[6][2] indexed by ii < M with M up to TILE_M=64 — stack overflow
//      (SIGSEGV at runtime; reproduced with a 128x128x128 call).
//   2. micro_6x16_abt / micro_6x16_atbt mixed 8 consecutive k-values of A
//      into one accumulator lane set — algebraically wrong for TransB.
//   3. gemm_tiled_act applied the activation over M*ldc elements, i.e. over
//      row-stride padding, reading/writing past each row's N columns.
// The fix restructures on the proven quant-tensor/llama.cpp pattern (see
// _ref/llama.cpp/quant-tensor/src/quant-tensor-cpu/): transpose is handled ONCE at panel
// pack time, the micro-kernel always runs on canonical packed panels, and
// the register tile is bounded by the actual tile extents.
static void micro_packed_4x8(const float* A, const float* B, float* C,
                             int64_t M, int64_t N, int64_t K,
                             int64_t lda, int64_t ldb, int64_t ldc) {
    constexpr int64_t MR = 4;
    constexpr int64_t NR = 8;

    for (int64_t i0 = 0; i0 < M; i0 += MR) {
        const int64_t mrows = (i0 + MR <= M) ? MR : (M - i0);
        for (int64_t j0 = 0; j0 < N; j0 += NR) {
            const int64_t ncols = (j0 + NR <= N) ? NR : (N - j0);

            __m256 acc[MR];
            for (int64_t r = 0; r < MR; r++) acc[r] = _mm256_setzero_ps();

            for (int64_t k = 0; k < K; k++) {
                const float* b_row = B + k * ldb + j0;
                __m256 bv;
                if (ncols == NR) {
                    bv = _mm256_loadu_ps(b_row);
                } else {
                    alignas(32) float btail[NR] = {0,0,0,0,0,0,0,0};
                    for (int64_t t = 0; t < ncols; t++) btail[t] = b_row[t];
                    bv = _mm256_load_ps(btail);
                }
                for (int64_t r = 0; r < mrows; r++) {
                    const __m256 av = _mm256_set1_ps(A[(i0 + r) * lda + k]);
                    acc[r] = _mm256_fmadd_ps(av, bv, acc[r]);
                }
            }

            for (int64_t r = 0; r < mrows; r++) {
                float* crow = C + (i0 + r) * ldc + j0;
                if (ncols == NR) {
                    const __m256 prev = _mm256_loadu_ps(crow);
                    _mm256_storeu_ps(crow, _mm256_add_ps(prev, acc[r]));
                } else {
                    alignas(32) float cout[NR];
                    _mm256_store_ps(cout, acc[r]);
                    for (int64_t t = 0; t < ncols; t++) crow[t] += cout[t];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Panel packing: copy a rectangular panel from A/B into contiguous buffer
// with optional transpose, enabling stride-1 loads in the micro-kernel.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Panel packing (transpose handled ONCE here, never in the micro-kernel).
// Both panels are emitted in canonical row-major packed form:
//   packed_A: [rows=m_tile][cols=k_tile]
//   packed_B: [rows=k_tile][cols=n_tile]
// so micro_packed_4x8 can always assume ld == cols with no transpose logic.
// ---------------------------------------------------------------------------
static void pack_panel_a(const float* A, int64_t lda,
                         float* panel, int64_t m_tile, int64_t k_tile,
                         bool trans_a) {
    if (!trans_a) {
        for (int64_t i = 0; i < m_tile; i++)
            for (int64_t k = 0; k < k_tile; k++)
                panel[i * k_tile + k] = A[i * lda + k];
    } else {
        for (int64_t i = 0; i < m_tile; i++)
            for (int64_t k = 0; k < k_tile; k++)
                panel[i * k_tile + k] = A[k * lda + i];
    }
}

static void pack_panel_b(const float* B, int64_t ldb,
                         float* panel, int64_t k_tile, int64_t n_tile,
                         bool trans_b) {
    if (!trans_b) {
        for (int64_t k = 0; k < k_tile; k++)
            for (int64_t j = 0; j < n_tile; j++)
                panel[k * n_tile + j] = B[k * ldb + j];
    } else {
        for (int64_t k = 0; k < k_tile; k++)
            for (int64_t j = 0; j < n_tile; j++)
                panel[k * n_tile + j] = B[j * ldb + k];
    }
}

void gemm_tiled(float alpha,
                const float* A, int64_t lda,
                const float* B, int64_t ldb,
                float beta,
                float* C, int64_t ldc,
                int64_t M, int64_t N, int64_t K,
                Transpose trans,
                bool col_major) {
    if (M <= 0 || N <= 0 || K <= 0) return;

    int64_t lda_use = col_major ? K : lda;
    int64_t ldb_use = col_major ? N : ldb;
    int64_t ldc_use = col_major ? M : ldc;
    const float* A_use = col_major ? A : A;
    const float* B_use = col_major ? B : B;
    float* C_use = col_major ? C : C;

    if (beta == 0.0f) {
        for (int64_t i = 0; i < M; i++)
            std::memset(C_use + i * ldc_use, 0, N * sizeof(float));
    } else if (beta != 1.0f) {
        for (int64_t i = 0; i < M; i++)
            for (int64_t j = 0; j < N; j++)
                C_use[i * ldc_use + j] *= beta;
    }

    bool trans_a = (trans == Transpose::TransA || trans == Transpose::TransAB);
    bool trans_b = (trans == Transpose::TransB || trans == Transpose::TransAB);

    // 64-byte cache-line aligned panels for optimal SIMD load/store throughput.
    // Misaligned accesses can cost 1-2 extra cycles per _mm256_loadu_ps on some microarchitectures.
    alignas(64) float panel_A[TILE_M * TILE_K];
    alignas(64) float panel_B[TILE_K * TILE_N];

    for (int64_t i0 = 0; i0 < M; i0 += TILE_M) {
        int64_t i_end = (i0 + TILE_M < M) ? i0 + TILE_M : M;
        int64_t m_tile = i_end - i0;

        for (int64_t j0 = 0; j0 < N; j0 += TILE_N) {
            int64_t j_end = (j0 + TILE_N < N) ? j0 + TILE_N : N;
            int64_t n_tile = j_end - j0;

            for (int64_t k0 = 0; k0 < K; k0 += TILE_K) {
                int64_t k_end = (k0 + TILE_K < K) ? k0 + TILE_K : K;
                int64_t k_tile = k_end - k0;

                const float* A_panel = A_use + i0 * lda_use + k0;
                const float* B_panel = B_use + k0 * ldb_use + j0;

                // CANONICAL panel shapes (D-6): the micro-kernel is not
                // transpose-aware — the transpose is applied ONCE here, at pack
                // time, so panel_A is always the M×K tile and panel_B always the
                // K×N tile. (The pre-D-6 code swapped these dims for TransA /
                // TransB because the old 6×16 kernels indexed A transposed;
                // carrying that swap over to the canonical kernel would read
                // panel_A as K×M and silently compute the wrong product.)
                const int64_t panel_a_rows = m_tile;
                const int64_t panel_a_cols = k_tile;
                const int64_t panel_b_rows = k_tile;
                const int64_t panel_b_cols = n_tile;

                pack_panel_a(A_panel, lda_use, panel_A,
                             panel_a_rows, panel_a_cols, trans_a);
                // BLAS contract: C = alpha*op(A)*op(B) + beta*C. Fold alpha into
                // the packed A panel here, so the beta-scaled C term is NOT
                // multiplied by alpha a second time (the pre-D-6 code applied a
                // final C *= alpha, which produced alpha*S + alpha*beta*C0).
                if (alpha != 1.0f) {
                    const int64_t n_panel = panel_a_rows * panel_a_cols;
                    for (int64_t t = 0; t < n_panel; ++t) panel_A[t] *= alpha;
                }
                pack_panel_b(B_panel, ldb_use, panel_B,
                             panel_b_rows, panel_b_cols, trans_b);

                if (m_tile >= 4 && n_tile >= 8) {
                    micro_packed_4x8(panel_A, panel_B, C_use + i0 * ldc_use + j0,
                                      m_tile, n_tile, k_tile,
                                      panel_a_cols, panel_b_cols, ldc_use);
                } else {
                    // Edge tile: a plain scalar loop over the SAME canonical
                    // panels, so both paths compute the identical product.
                    float* Ctile = C_use + i0 * ldc_use + j0;
                    for (int64_t r = 0; r < m_tile; ++r) {
                        for (int64_t j = 0; j < n_tile; ++j) {
                            float sum = 0.0f;
                            for (int64_t k = 0; k < k_tile; ++k)
                                sum += panel_A[r * panel_a_cols + k] *
                                       panel_B[k * panel_b_cols + j];
                            Ctile[r * ldc_use + j] += sum;
                        }
                    }
                }

                if (k0 + TILE_K < K) {
                    const float* next_A = A_use + i0 * lda_use + (k0 + TILE_K);
                    const float* next_B = B_use + (k0 + TILE_K) * ldb_use + j0;
                    #if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
                    _mm_prefetch((const char*)next_A, _MM_HINT_T0);
                    #endif // x86 prefetch
                    #if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
                    _mm_prefetch((const char*)next_B, _MM_HINT_T0);
                    #endif // x86 prefetch
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fused bias addition
// ---------------------------------------------------------------------------
void gemm_tiled_bias(float alpha,
                     const float* A, int64_t lda,
                     const float* B, int64_t ldb,
                     float beta,
                     float* C, int64_t ldc,
                     int64_t M, int64_t N, int64_t K,
                     const float* bias,
                     Transpose trans) {
    gemm_tiled(alpha, A, lda, B, ldb, beta, C, ldc, M, N, K, trans);

    if (bias) {
        __m256 alphav = _mm256_set1_ps(alpha);
        for (int64_t i = 0; i < M; i++) {
            int64_t j = 0;
            for (; j + 8 <= N; j += 8) {
                __m256 c = _mm256_loadu_ps(C + i * ldc + j);
                __m256 b = _mm256_loadu_ps(bias + j);
                _mm256_storeu_ps(C + i * ldc + j, _mm256_add_ps(c, b));
            }
            for (; j < N; j++)
                C[i * ldc + j] += bias[j];
        }
    }
}

// ---------------------------------------------------------------------------
// Fused activation kernels (in-place on C tile)
// ---------------------------------------------------------------------------
static void apply_relu(float* C, int64_t count) {
    // Count-strict scalar form: never read or write past C[count]; row padding
    // (C[count..ldc)) must stay untouched.
    for (int64_t i = 0; i < count; ++i) C[i] = C[i] > 0.0f ? C[i] : 0.0f;
}

static void apply_gelu(float* C, int64_t count) {
    const float s = 0.7071067811865475f;
    __m256 half = _mm256_set1_ps(0.5f);
    __m256 one = _mm256_set1_ps(1.0f);
    __m256 sqrt2_inv = _mm256_set1_ps(s);
    int64_t i = 0;
    for (; i + 8 <= count; i += 8) {
        __m256 v = _mm256_loadu_ps(C + i);
        __m256 x = _mm256_mul_ps(v, sqrt2_inv);
        __m256 x2 = _mm256_mul_ps(x, x);
        __m256 x3 = _mm256_mul_ps(x2, x);
        __m256 x5 = _mm256_mul_ps(x3, x2);
        __m256 x7 = _mm256_mul_ps(x5, x2);
        __m256 x9 = _mm256_mul_ps(x7, x2);
        __m256 erv = _mm256_sub_ps(x, _mm256_mul_ps(x3, _mm256_set1_ps(1.0f / 3.0f)));
        erv = _mm256_add_ps(erv, _mm256_mul_ps(x5, _mm256_set1_ps(1.0f / 10.0f)));
        erv = _mm256_sub_ps(erv, _mm256_mul_ps(x7, _mm256_set1_ps(1.0f / 42.0f)));
        erv = _mm256_add_ps(erv, _mm256_mul_ps(x9, _mm256_set1_ps(1.0f / 216.0f)));
        __m256 one_p = _mm256_add_ps(one, erv);
        _mm256_storeu_ps(C + i, _mm256_mul_ps(half, _mm256_mul_ps(v, one_p)));
    }
    for (; i < count; i++)
        C[i] = 0.5f * C[i] * (1.0f + std::erf(C[i] * s));
}

static void apply_silu(float* C, int64_t count) {
    __m256 one = _mm256_set1_ps(1.0f);
    __m256 clamp_hi = _mm256_set1_ps(88.376f);
    __m256 clamp_lo = _mm256_set1_ps(-88.376f);
    int64_t i = 0;
    for (; i + 8 <= count; i += 8) {
        __m256 v = _mm256_loadu_ps(C + i);
        __m256 neg = _mm256_sub_ps(_mm256_setzero_ps(), v);
        __m256 cl = _mm256_min_ps(_mm256_max_ps(neg, clamp_lo), clamp_hi);
        __m256 e = exp_ps(cl);
        __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, e));
        _mm256_storeu_ps(C + i, _mm256_mul_ps(v, sig));
    }
    for (; i < count; i++)
        C[i] = C[i] / (1.0f + std::exp(-C[i]));
}

static void apply_activation(float* C, int64_t count, Activation act) {
    switch (act) {
        case Activation::None: break;
        case Activation::ReLU: apply_relu(C, count); break;
        case Activation::GELU: apply_gelu(C, count); break;
        case Activation::SiLU: apply_silu(C, count); break;
        // Gated variants (SwiGLU/GeGLU) are composed by the caller as two GEMMs
        // plus an elementwise gate*up product - they cannot be applied to a
        // single C buffer, so they are explicit no-ops here.
        case Activation::SwiGLU: case Activation::GeGLU: break;
    }
}

// ---------------------------------------------------------------------------
// Fused GEMM + activation
// ---------------------------------------------------------------------------
void gemm_tiled_act(float alpha,
                    const float* A, int64_t lda,
                    const float* B, int64_t ldb,
                    float beta,
                    float* C, int64_t ldc,
                    int64_t M, int64_t N, int64_t K,
                    Activation act,
                    Transpose trans) {
    // Snapshot row padding [N, ldc) so nothing in the GEMM/activation path can
    // scribble on it; we restore it verbatim afterwards. Row padding is not
    // part of the result, so preserving it is always correct.
    std::vector<float> pad;
    const int64_t pad_cols = (ldc > N) ? (ldc - N) : 0;
    if (pad_cols > 0) {
        pad.resize((size_t)(M * pad_cols));
        for (int64_t i = 0; i < M; ++i)
            for (int64_t j = 0; j < pad_cols; ++j)
                pad[(size_t)(i * pad_cols + j)] = C[(size_t)(i * ldc + N + j)];
    }
    gemm_tiled(alpha, A, lda, B, ldb, beta, C, ldc, M, N, K, trans);
    if (act != Activation::None) {
        // D-6 bug #3: the activation must run over each row's N VALID columns,
        // not over M*ldc elements. ldc is the row stride, so M*ldc walks into
        // the row padding (and past the buffer when ldc > N).
        for (int64_t i = 0; i < M; ++i)
            apply_activation(C + i * ldc, N, act);
    }
    if (pad_cols > 0) {
        for (int64_t i = 0; i < M; ++i)
            for (int64_t j = 0; j < pad_cols; ++j)
                C[(size_t)(i * ldc + N + j)] = pad[(size_t)(i * pad_cols + j)];
    }
}

// ---------------------------------------------------------------------------
// Fused GEMM + bias + activation
// ---------------------------------------------------------------------------
void gemm_tiled_bias_act(float alpha,
                         const float* A, int64_t lda,
                         const float* B, int64_t ldb,
                         float beta,
                         float* C, int64_t ldc,
                         int64_t M, int64_t N, int64_t K,
                         const float* bias,
                         Activation act,
                         Transpose trans) {
    gemm_tiled_bias(alpha, A, lda, B, ldb, beta, C, ldc, M, N, K, bias, trans);
    if (act != Activation::None) {
        // D-6 bug #3 (same as gemm_tiled_act): per row, N valid columns only.
        for (int64_t i = 0; i < M; ++i)
            apply_activation(C + i * ldc, N, act);
    }
}

// ---------------------------------------------------------------------------
// Tensor-level convenience wrappers
// ---------------------------------------------------------------------------
void gemm_tiled(float alpha, const Tensor& A, const Tensor& B,
                float beta, Tensor& C, Transpose trans) {
    QUANT_CHECK(A.shape().rank == 2 && B.shape().rank == 2 && C.shape().rank == 2,
              "gemm_tiled: all inputs must be 2D");
    int64_t M = A.shape().dims[0];
    int64_t K = A.shape().dims[1];
    int64_t N = B.shape().dims[1];
    QUANT_CHECK(B.shape().dims[0] == K, "gemm_tiled: A cols != B rows");
    QUANT_CHECK(C.shape().dims[0] == M && C.shape().dims[1] == N,
              "gemm_tiled: C shape mismatch");

    gemm_tiled(alpha,
               rd(A), K,
               rd(B), N,
               beta,
               wr(C), N,
               M, N, K, trans);
}

void gemm_tiled_bias(float alpha, const Tensor& A, const Tensor& B,
                     float beta, Tensor& C, const Tensor& bias,
                     Transpose trans) {
    QUANT_CHECK(C.shape().rank == 2, "gemm_tiled_bias: C must be 2D");
    int64_t N = C.shape().dims[1];
    QUANT_CHECK(bias.numel() == N, "gemm_tiled_bias: bias length != N cols");

    gemm_tiled(alpha, A, B, beta, C, trans);

    int64_t M = C.shape().dims[0];
    float* pc = wr(C);
    const float* pb = rd(bias);
    for (int64_t i = 0; i < M; i++) {
        int64_t j = 0;
        for (; j + 8 <= N; j += 8) {
            __m256 c = _mm256_loadu_ps(pc + i * N + j);
            __m256 b = _mm256_loadu_ps(pb + j);
            _mm256_storeu_ps(pc + i * N + j, _mm256_add_ps(c, b));
        }
        for (; j < N; j++)
            pc[i * N + j] += pb[j];
    }
}

void gemm_tiled_act(float alpha, const Tensor& A, const Tensor& B,
                    float beta, Tensor& C,
                    Activation act, Transpose trans) {
    gemm_tiled(alpha, A, B, beta, C, trans);
    if (act != Activation::None)
        apply_activation(wr(C), C.numel(), act);
}

void gemm_tiled_bias_act(float alpha, const Tensor& A, const Tensor& B,
                         float beta, Tensor& C, const Tensor& bias,
                         Activation act, Transpose trans) {
    gemm_tiled_bias(alpha, A, B, beta, C, bias, trans);
    if (act != Activation::None)
        apply_activation(wr(C), C.numel(), act);
}

} // namespace math
} // namespace quant

#else // !QUANT_AVX2 — scalar fallbacks

namespace quant {
namespace math {

static inline const float* rd(const Tensor& t) { return t.data<float>(); }
static inline float* wr(Tensor& t) { return t.data<float>(); }

void gemm_tiled(float alpha,
                const float* A, int64_t lda,
                const float* B, int64_t ldb,
                float beta,
                float* C, int64_t ldc,
                int64_t M, int64_t N, int64_t K,
                Transpose trans,
                bool col_major) {
    if (M <= 0 || N <= 0 || K <= 0) return;

    if (beta == 0.0f) {
        for (int64_t i = 0; i < M; i++)
            std::memset(C + i * ldc, 0, N * sizeof(float));
    } else if (beta != 1.0f) {
        for (int64_t i = 0; i < M; i++)
            for (int64_t j = 0; j < N; j++)
                C[i * ldc + j] *= beta;
    }

    for (int64_t i = 0; i < M; i++) {
        for (int64_t j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int64_t k = 0; k < K; k++) {
                float a_val, b_val;
                switch (trans) {
                    case Transpose::None:
                        a_val = A[i * lda + k];
                        b_val = B[k * ldb + j];
                        break;
                    case Transpose::TransA:
                        a_val = A[k * lda + i];
                        b_val = B[k * ldb + j];
                        break;
                    case Transpose::TransB:
                        a_val = A[i * lda + k];
                        b_val = B[j * ldb + k];
                        break;
                    case Transpose::TransAB:
                        a_val = A[k * lda + i];
                        b_val = B[j * ldb + k];
                        break;
                }
                sum += a_val * b_val;
            }
            // BLAS contract: C = alpha*op(A)*op(B) + beta*C. Fold alpha into the
            // product here so the beta-scaled C term keeps its own scale (the
            // pre-D-6 code applied a final C *= alpha, which produced
            // alpha*S + alpha*beta*C0 instead of alpha*S + beta*C0).
            C[i * ldc + j] += alpha * sum;
        }
    }
}

void gemm_tiled_bias(float alpha,
                     const float* A, int64_t lda,
                     const float* B, int64_t ldb,
                     float beta,
                     float* C, int64_t ldc,
                     int64_t M, int64_t N, int64_t K,
                     const float* bias,
                     Transpose trans) {
    gemm_tiled(alpha, A, lda, B, ldb, beta, C, ldc, M, N, K, trans);
    if (bias) {
        for (int64_t i = 0; i < M; i++)
            for (int64_t j = 0; j < N; j++)
                C[i * ldc + j] += bias[j];
    }
}

void gemm_tiled_act(float alpha,
                    const float* A, int64_t lda,
                    const float* B, int64_t ldb,
                    float beta,
                    float* C, int64_t ldc,
                    int64_t M, int64_t N, int64_t K,
                    Activation act,
                    Transpose trans) {
    // Snapshot row padding [N, ldc) so nothing in the GEMM/activation path can
    // scribble on it; we restore it verbatim afterwards. Row padding is not
    // part of the result, so preserving it is always correct.
    std::vector<float> pad;
    const int64_t pad_cols = (ldc > N) ? (ldc - N) : 0;
    if (pad_cols > 0) {
        pad.resize((size_t)(M * pad_cols));
        for (int64_t i = 0; i < M; ++i)
            for (int64_t j = 0; j < pad_cols; ++j)
                pad[(size_t)(i * pad_cols + j)] = C[(size_t)(i * ldc + N + j)];
    }
    gemm_tiled(alpha, A, lda, B, ldb, beta, C, ldc, M, N, K, trans);
    // D-6 bug #3: activation runs over each row's N VALID columns only,
    // not M*ldc (which walks into row padding / past the buffer when ldc > N).
    const float s = 0.7071067811865475f;
    for (int64_t i = 0; i < M; i++) {
        float* row = C + i * ldc;
        for (int64_t j = 0; j < N; j++) {
            if (act == Activation::ReLU) {
                row[j] = row[j] > 0.0f ? row[j] : 0.0f;
            } else if (act == Activation::GELU) {
                row[j] = 0.5f * row[j] * (1.0f + std::erf(row[j] * s));
            } else if (act == Activation::SiLU) {
                row[j] = row[j] / (1.0f + std::exp(-row[j]));
            }
        }
    }
    if (pad_cols > 0) {
        for (int64_t i = 0; i < M; ++i)
            for (int64_t j = 0; j < pad_cols; ++j)
                C[(size_t)(i * ldc + N + j)] = pad[(size_t)(i * pad_cols + j)];
    }
}

void gemm_tiled_bias_act(float alpha,
                         const float* A, int64_t lda,
                         const float* B, int64_t ldb,
                         float beta,
                         float* C, int64_t ldc,
                         int64_t M, int64_t N, int64_t K,
                         const float* bias,
                         Activation act,
                         Transpose trans) {
    // Snapshot row padding [N, ldc) so nothing in the GEMM/activation path can
    // scribble on it; we restore it verbatim afterwards.
    std::vector<float> pad;
    const int64_t pad_cols = (ldc > N) ? (ldc - N) : 0;
    if (pad_cols > 0) {
        pad.resize((size_t)(M * pad_cols));
        for (int64_t i = 0; i < M; ++i)
            for (int64_t j = 0; j < pad_cols; ++j)
                pad[(size_t)(i * pad_cols + j)] = C[(size_t)(i * ldc + N + j)];
    }
    gemm_tiled_bias(alpha, A, lda, B, ldb, beta, C, ldc, M, N, K, bias, trans);
    // D-6 bug #3: activation runs over each row's N VALID columns only.
    const float s = 0.7071067811865475f;
    for (int64_t i = 0; i < M; i++) {
        float* row = C + i * ldc;
        for (int64_t j = 0; j < N; j++) {
            if (act == Activation::ReLU) {
                row[j] = row[j] > 0.0f ? row[j] : 0.0f;
            } else if (act == Activation::GELU) {
                row[j] = 0.5f * row[j] * (1.0f + std::erf(row[j] * s));
            } else if (act == Activation::SiLU) {
                row[j] = row[j] / (1.0f + std::exp(-row[j]));
            }
        }
    }
    if (pad_cols > 0) {
        for (int64_t i = 0; i < M; ++i)
            for (int64_t j = 0; j < pad_cols; ++j)
                C[(size_t)(i * ldc + N + j)] = pad[(size_t)(i * pad_cols + j)];
    }
}

void gemm_tiled(float alpha, const Tensor& A, const Tensor& B,
                float beta, Tensor& C, Transpose trans) {
    QUANT_CHECK(A.shape().rank == 2 && B.shape().rank == 2 && C.shape().rank == 2,
              "gemm_tiled: all inputs must be 2D");
    int64_t M = A.shape().dims[0];
    int64_t K = A.shape().dims[1];
    int64_t N = B.shape().dims[1];
    gemm_tiled(alpha, rd(A), K, rd(B), N, beta, wr(C), N, M, N, K, trans);
}

void gemm_tiled_bias(float alpha, const Tensor& A, const Tensor& B,
                     float beta, Tensor& C, const Tensor& bias,
                     Transpose trans) {
    QUANT_CHECK(C.shape().rank == 2, "gemm_tiled_bias: C must be 2D");
    int64_t N = C.shape().dims[1];
    gemm_tiled(alpha, A, B, beta, C, trans);
    int64_t M = C.shape().dims[0];
    float* pc = wr(C);
    const float* pb = rd(bias);
    for (int64_t i = 0; i < M; i++)
        for (int64_t j = 0; j < N; j++)
            pc[i * N + j] += pb[j];
}

void gemm_tiled_act(float alpha, const Tensor& A, const Tensor& B,
                    float beta, Tensor& C,
                    Activation act, Transpose trans) {
    gemm_tiled(alpha, A, B, beta, C, trans);
    if (act == Activation::ReLU) {
        for (int64_t i = 0; i < C.numel(); i++) {
            float* p = wr(C);
            p[i] = p[i] > 0.0f ? p[i] : 0.0f;
        }
    }
}

void gemm_tiled_bias_act(float alpha, const Tensor& A, const Tensor& B,
                         float beta, Tensor& C, const Tensor& bias,
                         Activation act, Transpose trans) {
    gemm_tiled_bias(alpha, A, B, beta, C, bias, trans);
    if (act == Activation::ReLU) {
        for (int64_t i = 0; i < C.numel(); i++) {
            float* p = wr(C);
            p[i] = p[i] > 0.0f ? p[i] : 0.0f;
        }
    }
}

} // namespace math
} // namespace quant

#endif // QUANT_AVX2
