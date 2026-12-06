#include "quant_tensor_zendnn.h"

#include "quant_tensor_backend_impl.h"
#include "quant_tensor_impl.h"

#define QUANT_TENSOR_COMMON_DECL_CPP
#include "quant_tensor_common.h"

#include "zendnnl.hpp"

#include <cstring>


struct quant_tensor_backend_zendnn_context {
    int n_threads = QUANT_TENSOR_DEFAULT_N_THREADS;
    std::unique_ptr<char[]> work_data;
    size_t work_size = 0;
};

template<typename T>
zendnnl::common::data_type_t quant_tensor_to_zendnn_type() {
    if constexpr (std::is_same_v<T, float>) {
        return zendnnl::common::data_type_t::f32;
    } else if constexpr (std::is_same_v<T, quant_tensor_bf16_t>) {
        return zendnnl::common::data_type_t::bf16;
    } else if constexpr (std::is_same_v<T, block_q8_0>) {
        return zendnnl::common::data_type_t::s8;
    } else {
        return zendnnl::common::data_type_t::none;
    }
}

/**
 * Builds the matmul_params shared by quant_tensor_zendnn_matmul() and quant_tensor_zendnn_group_matmul():
 * dtype selection plus, for Q8_0 weights, dynamic-quant setup. Callers still need to set
 * quant_params.src_scale.dims themselves, since that depends on the batch size(s) in use.
 */
template <typename TA, typename TB, typename TC>
static zendnnl::lowoha::matmul::matmul_params quant_tensor_zendnn_make_matmul_params(quant_tensor_backend_zendnn_context * ctx) {
    zendnnl::lowoha::matmul::matmul_params params;
    params.dtypes.src = quant_tensor_to_zendnn_type<TB>();
    params.dtypes.wei = quant_tensor_to_zendnn_type<TA>();
    params.dtypes.dst = quant_tensor_to_zendnn_type<TC>();
    params.num_threads = ctx->n_threads;

    if constexpr (std::is_same_v<TA, block_q8_0>) {
        params.dtypes.compute = zendnnl::common::data_type_t::s8;
        params.dynamic_quant = true;
        params.quant_params.src_scale.buff = nullptr;
        params.quant_params.src_scale.dt   = zendnnl::common::data_type_t::bf16;
        params.packing.pack_format_b = 1;
    }
    return params;
}

/**
 * ZenDNN matmul: computes C = B * A.
 *
 * - A: weights, shape (k, m), column-major (each column is a weight vector for one output).
 * - B: input, shape (n, k), row-major (each row is an input sample).
 * - C: output, shape (n, m), row-major.
 *
 * Dimensions:
 *   m = output features (columns of C, columns of A)
 *   n = batch size      (rows of C, rows of B)
 *   k = inner dimension (columns of B, rows of A)
 */
template <typename TA, typename TB, typename TC>
static bool quant_tensor_zendnn_matmul(quant_tensor_backend_zendnn_context * ctx, int64_t m, int64_t n, int64_t k,
                               const TA * A, int64_t lda, const TB * B, int64_t ldb, TC * C,
                               int64_t ldc) {

    zendnnl::lowoha::matmul::matmul_params params = quant_tensor_zendnn_make_matmul_params<TA, TB, TC>(ctx);

    zendnnl::lowoha::matmul::matmul_batch_params_t batch_params;

    if constexpr (std::is_same_v<TA, block_q8_0>) {
        params.quant_params.src_scale.dims = {n, k / QK8_0};
    }

    zendnnl::error_handling::status_t status = zendnnl::lowoha::matmul::matmul_direct(
        'r', false, true,   // row-major, don't transpose B, transpose A (because it's column-major)
        n,                  // M: rows of B and C
        m,                  // N: cols of A^T and C
        k,                  // K: cols of B, rows of A
        1.0f,               // alpha
        B, ldb,             // src: B[n,k]
        A, lda,             // weight: A[k,m] column-major (transposed)
        nullptr,            // bias
        0.0f,               // beta
        C, ldc,             // output C[n,m]
        true,               // is_weights_const
        batch_params,       // batch_params
        params              // params
    );

    if (status != zendnnl::error_handling::status_t::success) {
        QUANT_TENSOR_LOG_ERROR("%s, ZenDNN matmul failed: status=%d\n", __func__, static_cast<int>(status));
        return false;
    }
    return true;
}

static bool quant_tensor_zendnn_gemm(quant_tensor_backend_zendnn_context * ctx, int64_t m, int64_t n, int64_t k,
                              const void * A, int64_t lda, const void * B, int64_t ldb, void * C,
                              int64_t ldc, int Atype, int Btype, int Ctype) {

    assert(m >= 0);
    assert(n >= 0);
    assert(k >= 0);
    assert(lda >= k);
    assert(ldb >= k);
    assert(ldc >= m);

    // categorize types
    switch (Atype) {
        case QUANT_TENSOR_TYPE_F32:
            if (Btype != QUANT_TENSOR_TYPE_F32 || Ctype != QUANT_TENSOR_TYPE_F32)
                return false;
            return quant_tensor_zendnn_matmul<float, float, float>(
                ctx, m, n, k,
                (const float *)A, lda,
                (const float *)B, ldb,
                (float *)C, ldc);
        case QUANT_TENSOR_TYPE_BF16:
            if (Btype != QUANT_TENSOR_TYPE_BF16)
                return false;
            if (Ctype == QUANT_TENSOR_TYPE_BF16)
                return quant_tensor_zendnn_matmul<quant_tensor_bf16_t, quant_tensor_bf16_t, quant_tensor_bf16_t>(
                    ctx, m, n, k,
                    (const quant_tensor_bf16_t *)A, lda,
                    (const quant_tensor_bf16_t *)B, ldb,
                    (quant_tensor_bf16_t *)C, ldc);
            if (Ctype == QUANT_TENSOR_TYPE_F32)
                return quant_tensor_zendnn_matmul<quant_tensor_bf16_t, quant_tensor_bf16_t, float>(
                    ctx, m, n, k,
                    (const quant_tensor_bf16_t *)A, lda,
                    (const quant_tensor_bf16_t *)B, ldb,
                    (float *)C, ldc);
            return false;
        case QUANT_TENSOR_TYPE_Q8_0:
            if (Btype != QUANT_TENSOR_TYPE_F32 || Ctype != QUANT_TENSOR_TYPE_F32)
                return false;
            return quant_tensor_zendnn_matmul<block_q8_0, float, float>(
                ctx, m, n, k,
                (const block_q8_0 *)A, lda,
                (const float *)B, ldb,
                (float *)C, ldc);
        default:
            return false; // unsupported type
    }
}

static void quant_tensor_zendnn_compute_forward_mul_mat(
    quant_tensor_backend_zendnn_context * ctx,
    quant_tensor_tensor * dst) {

    const quant_tensor_tensor * src0 = dst->src[0];  // weights
    const quant_tensor_tensor * src1 = dst->src[1];  // inputs

    QUANT_TENSOR_TENSOR_BINARY_OP_LOCALS

    quant_tensor_type         const vec_dot_type = src0->type;
    quant_tensor_from_float_t const from_float = quant_tensor_get_type_traits(vec_dot_type)->from_float_ref;

    QUANT_TENSOR_ASSERT(ne0 == ne01);
    QUANT_TENSOR_ASSERT(ne1 == ne11);
    QUANT_TENSOR_ASSERT(ne2 == ne12);
    QUANT_TENSOR_ASSERT(ne3 == ne13);

    // we don't support permuted src0 or src1
    QUANT_TENSOR_ASSERT(nb00 == quant_tensor_type_size(src0->type));
    QUANT_TENSOR_ASSERT(nb10 == quant_tensor_type_size(src1->type));

    // dst cannot be transposed or permuted
    QUANT_TENSOR_ASSERT(nb0 == sizeof(float));
    QUANT_TENSOR_ASSERT(nb0 <= nb1);
    QUANT_TENSOR_ASSERT(nb1 <= nb2);
    QUANT_TENSOR_ASSERT(nb2 <= nb3);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    void * work_data = ctx->work_data.get();

    // ZenDNN requires FP32 for dynamic quantization, so conversion is skipped
    if (src1->type != vec_dot_type && src0->type != QUANT_TENSOR_TYPE_Q8_0) {
        const size_t nbw1 = quant_tensor_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1 * ne11;
        const size_t nbw3 = nbw2 * ne12;
        const size_t desired_wsize = ne13 * nbw3;
        if (ctx->work_size < desired_wsize) {
            ctx->work_data.reset(new char[desired_wsize]);
            ctx->work_size = desired_wsize;
        }
        work_data = ctx->work_data.get();

        // #pragma omp parallel for num_threads(ctx->n_threads)
        #pragma omp parallel for collapse(3) num_threads(ctx->n_threads) schedule(static)
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    const float * src1_f32 = (float *)((char *)src1->data + i11*nb11 + i12*nb12 + i13*nb13);
                    void * src1_conv = (char *)work_data + i11*nbw1 + i12*nbw2 + i13*nbw3;
                    from_float(src1_f32, src1_conv, ne10);
                }
            }
        }
    }

    for (int64_t i13 = 0; i13 < ne13; i13++) {
        for (int64_t i12 = 0; i12 < ne12; i12++) {
            const void* wdata = (src1->type == vec_dot_type || src0->type == QUANT_TENSOR_TYPE_Q8_0) ? src1->data : work_data;
            const size_t row_size = quant_tensor_row_size(vec_dot_type, ne10);
            if (!quant_tensor_zendnn_gemm(ctx,
                                  ne01,     // m
                                  ne11,     // n
                                  ne10,     // k
                                  static_cast<const char *>(src0->data) + (i12/r2)*nb02 + (i13/r3)*nb03,
                                  ne00,     // lda
                                  static_cast<const char *>(wdata) + (i12*ne11 + i13*ne12*ne11)*row_size,
                                  ne10,     // ldb
                                  static_cast<char *>(dst->data) + i12*nb2 + i13*nb3,
                                  ne01,     // ldc
                                  src0->type,
                                  src0->type == QUANT_TENSOR_TYPE_Q8_0 ? QUANT_TENSOR_TYPE_F32 : vec_dot_type,
                                  dst->type))
                QUANT_TENSOR_ABORT("%s: ZenDNN gemm failed\n", __func__);
        }
    }
}

struct mmid_row_mapping {
    int32_t i1;
    int32_t i2;
};

/**
 * ZenDNN batched matmul: computes C[i] = B[i] * A[i] for every active expert i via a single
 * group_matmul_direct() call. Batched analogue of quant_tensor_zendnn_matmul() - see its docs for the
 * per-expert A/B/C shape convention. m and k are shared by every expert; n (batch size) varies
 * per expert, hence the vector.
 */
template <typename TA, typename TB, typename TC>
static bool quant_tensor_zendnn_group_matmul(quant_tensor_backend_zendnn_context * ctx, int64_t m, int64_t k,
                                     const std::vector<int64_t> & n,
                                     const std::vector<const void *> & A, int64_t lda,
                                     const std::vector<const void *> & B, int64_t ldb,
                                     const std::vector<void *> & C, int64_t ldc) {

    const int n_experts = n.size();

    zendnnl::lowoha::matmul::matmul_params base_params = quant_tensor_zendnn_make_matmul_params<TA, TB, TC>(ctx);

    std::vector<char>         layout(n_experts, 'r');
    std::vector<bool>         trans_a(n_experts, false);
    std::vector<bool>         trans_b(n_experts, true);
    std::vector<int>          batch_m(n_experts);
    std::vector<int>          batch_n(n_experts, m);
    std::vector<int>          batch_k(n_experts, k);
    std::vector<float>        alpha(n_experts, 1.0f);
    std::vector<float>        beta(n_experts, 0.0f);
    std::vector<const void *> bias(n_experts, nullptr);
    std::vector<int>          lda_v(n_experts, lda);
    std::vector<int>          ldb_v(n_experts, ldb);
    std::vector<int>          ldc_v(n_experts, ldc);
    std::vector<bool>         is_wei_const(n_experts, true);
    std::vector<zendnnl::lowoha::matmul::matmul_params> params(n_experts, base_params);

    for (int i = 0; i < n_experts; i++) {
        batch_m[i] = n[i];

        // src_scale.dims depends on this expert's row count, unlike the rest of base_params
        if constexpr (std::is_same_v<TA, block_q8_0>) {
            params[i].quant_params.src_scale.dims = {n[i], k / QK8_0};
        }
    }

    zendnnl::error_handling::status_t status = zendnnl::lowoha::matmul::group_matmul_direct(
        layout, trans_a, trans_b, batch_m, batch_n, batch_k, alpha,
        B, ldb_v, A, lda_v, bias, beta,
        C, ldc_v, is_wei_const, params);

    if (status != zendnnl::error_handling::status_t::success) {
        QUANT_TENSOR_LOG_ERROR("%s, ZenDNN group matmul failed: status=%d\n", __func__, static_cast<int>(status));
        return false;
    }
    return true;
}

static bool quant_tensor_zendnn_group_gemm(quant_tensor_backend_zendnn_context * ctx, int64_t m, int64_t k,
                                    const std::vector<int64_t> & n,
                                    const std::vector<const void *> & A, int64_t lda,
                                    const std::vector<const void *> & B, int64_t ldb,
                                    const std::vector<void *> & C, int64_t ldc,
                                    int Atype, int Btype, int Ctype) {

    assert(m >= 0);
    for (size_t i = 0; i < n.size(); i++) {
        assert(n[i] >= 0);
    }
    assert(k >= 0);
    assert(lda >= k);
    assert(ldb >= k);
    assert(ldc >= m);

    // categorize types
    switch (Atype) {
        case QUANT_TENSOR_TYPE_F32:
            if (Btype != QUANT_TENSOR_TYPE_F32 || Ctype != QUANT_TENSOR_TYPE_F32)
                return false;
            return quant_tensor_zendnn_group_matmul<float, float, float>(ctx, m, k, n, A, lda, B, ldb, C, ldc);
        case QUANT_TENSOR_TYPE_BF16:
            if (Btype != QUANT_TENSOR_TYPE_BF16)
                return false;
            if (Ctype == QUANT_TENSOR_TYPE_BF16)
                return quant_tensor_zendnn_group_matmul<quant_tensor_bf16_t, quant_tensor_bf16_t, quant_tensor_bf16_t>(
                    ctx, m, k, n, A, lda, B, ldb, C, ldc);
            if (Ctype == QUANT_TENSOR_TYPE_F32)
                return quant_tensor_zendnn_group_matmul<quant_tensor_bf16_t, quant_tensor_bf16_t, float>(ctx, m, k, n, A, lda, B, ldb, C, ldc);
            return false;
        case QUANT_TENSOR_TYPE_Q8_0:
            if (Btype != QUANT_TENSOR_TYPE_F32 || Ctype != QUANT_TENSOR_TYPE_F32)
                return false;
            return quant_tensor_zendnn_group_matmul<block_q8_0, float, float>(ctx, m, k, n, A, lda, B, ldb, C, ldc);
        default:
            return false; // unsupported type
    }
}

static void quant_tensor_zendnn_compute_forward_mul_mat_id(
    quant_tensor_backend_zendnn_context * ctx,
    quant_tensor_tensor * dst) {

    const quant_tensor_tensor * src0 = dst->src[0];  // expert weights
    const quant_tensor_tensor * src1 = dst->src[1];  // inputs
    const quant_tensor_tensor * ids  = dst->src[2];  // expert ids

    QUANT_TENSOR_TENSOR_BINARY_OP_LOCALS

    // exit for no tokens to process
    if (ne2 == 0 || ne11 == 0) {
        return;
    }

    quant_tensor_type         const vec_dot_type = src0->type;
    quant_tensor_from_float_t const from_float = quant_tensor_get_type_traits(vec_dot_type)->from_float_ref;

    // we don't support permuted src0 or src1
    QUANT_TENSOR_ASSERT(nb00 == quant_tensor_type_size(src0->type));
    QUANT_TENSOR_ASSERT(nb10 == quant_tensor_type_size(src1->type));

    // dst cannot be transposed or permuted
    QUANT_TENSOR_ASSERT(nb0 == sizeof(float));
    QUANT_TENSOR_ASSERT(nb0 <= nb1);
    QUANT_TENSOR_ASSERT(nb1 <= nb2);
    QUANT_TENSOR_ASSERT(nb2 <= nb3);

    QUANT_TENSOR_ASSERT(ne03 == 1);
    QUANT_TENSOR_ASSERT(ne13 == 1);
    QUANT_TENSOR_ASSERT(ne3  == 1);

    // row groups
    const int n_ids = ids->ne[0]; // n_expert_used
    const int n_as  = ne02;       // n_experts

    std::vector<int64_t> matrix_row_counts(n_as, 0);
    std::vector<std::vector<mmid_row_mapping>> matrix_rows(n_as);

    int64_t total_rows = 0;
    int     n_active_experts = 0;
    // group rows by expert (preprocessing step)
    for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
        for (int id = 0; id < n_ids; ++id) {
            const int32_t i02 = *(const int32_t *)((const char *)ids->data + iid1*ids->nb[1] + id*ids->nb[0]);

            QUANT_TENSOR_ASSERT(i02 == -1 || (i02 >= 0 && i02 < n_as));

            if (i02 == -1) {
                memset((char *) dst->data + id*nb1 + iid1*nb2, 0, ne0*sizeof(float));
                continue;
            }

            if (matrix_row_counts[i02] == 0) {
                n_active_experts++;
            }
            matrix_rows[i02].push_back({id, iid1});
            matrix_row_counts[i02]++;
            total_rows++;
        }
    }

    if (total_rows == 0) {
        return; // no rows to process
    }

    const size_t row_size = quant_tensor_row_size(vec_dot_type, ne10);

    // For Q8_0, src1 is always F32; the gather buffer must hold F32 rows (ne10*4 bytes),
    // not Q8_0-encoded rows (row_size ≈ ne10/32*34 bytes) — they differ by ~4x.
    const size_t f32_row_size = (size_t)ne10 * sizeof(float);
    const size_t gather_row_size = (src0->type == QUANT_TENSOR_TYPE_Q8_0) ? f32_row_size : row_size;

    if (src1->type != vec_dot_type && src0->type != QUANT_TENSOR_TYPE_Q8_0) {
        QUANT_TENSOR_ASSERT(src1->type == QUANT_TENSOR_TYPE_F32);
    }

    // size for MoE gather/scatter buffers
    const size_t wdata_cur_size = total_rows * gather_row_size;
    const size_t dst_cur_size = total_rows * quant_tensor_row_size(dst->type, ne01);

    // allocate single buffer for all needs
    const size_t total_size = wdata_cur_size + dst_cur_size;
    if (ctx->work_size < total_size) {
        ctx->work_data.reset(new char[total_size]);
        ctx->work_size = total_size;
    }

    // partition the buffer
    char * wdata_cur = ctx->work_data.get();
    char * dst_cur = wdata_cur + wdata_cur_size;

    // per-expert data collected during gather, handed to quant_tensor_zendnn_group_gemm() as one batch
    std::vector<int64_t>      expert_row_count(n_active_experts);
    std::vector<const void *> batch_src(n_active_experts);
    std::vector<const void *> batch_wei(n_active_experts);
    std::vector<void *>       batch_dst(n_active_experts);

    // precompute per-expert buffer offsets and batch indices for the parallel loop below
    std::vector<int64_t> expert_wdata_off(n_as, 0);
    std::vector<int64_t> expert_dst_off(n_as, 0);
    std::vector<int>     expert_batch_idx(n_as, -1);
    {
        int64_t w_off = 0;
        int64_t d_off = 0;
        int     batch_idx = 0;
        for (int64_t cur_a = 0; cur_a < n_as; ++cur_a) {
            if (matrix_row_counts[cur_a] == 0) {
                continue;
            }
            expert_wdata_off[cur_a] = w_off;
            expert_dst_off[cur_a]   = d_off;
            expert_batch_idx[cur_a] = batch_idx;
            w_off += matrix_row_counts[cur_a] * gather_row_size;
            d_off += matrix_row_counts[cur_a] * quant_tensor_row_size(dst->type, ne01);
            batch_idx++;
        }
    }

    // gather + inline-convert input rows into each expert's batch slot
    #pragma omp parallel for num_threads(ctx->n_threads) schedule(static)
    for (int64_t cur_a = 0; cur_a < n_as; ++cur_a) {
        const int64_t cne1 = matrix_row_counts[cur_a];

        if (cne1 == 0) {
            continue;
        }

        const int64_t w_off     = expert_wdata_off[cur_a];
        const int64_t d_off     = expert_dst_off[cur_a];
        const int     batch_idx = expert_batch_idx[cur_a];

        for (int64_t ir1 = 0; ir1 < cne1; ++ir1) {
            const mmid_row_mapping & row_mapping = matrix_rows[cur_a][ir1];
            const int64_t id  = row_mapping.i1;
            const int64_t i11 = id % ne11;
            const int64_t i12 = row_mapping.i2;

            const char * src_row = (const char *) src1->data + i11*nb11 + i12*nb12;
            void *       dst_row = wdata_cur + w_off + ir1 * gather_row_size;

            if (src1->type != vec_dot_type && src0->type != QUANT_TENSOR_TYPE_Q8_0) {
                from_float((const float *) src_row, dst_row, ne10);
            } else {
                // no conversion: src1 already matches vec_dot_type, or src0 is Q8_0, whose
                // ZenDNN dynamic quantization requires the row to stay in F32
                std::memcpy(dst_row, src_row, gather_row_size);
            }
        }

        expert_row_count[batch_idx] = cne1;
        batch_src[batch_idx]        = wdata_cur + w_off;
        batch_wei[batch_idx]        = (const char *) src0->data + cur_a * nb02;
        batch_dst[batch_idx]        = dst_cur + d_off;
    }

    if (!quant_tensor_zendnn_group_gemm(ctx,
                                ne01,             // m
                                ne10,             // k
                                expert_row_count, // n (per expert)
                                batch_wei, ne00,  // A: weights, lda
                                batch_src, ne10,  // B: input, ldb
                                batch_dst, ne01,  // C: output, ldc
                                src0->type,
                                src0->type == QUANT_TENSOR_TYPE_Q8_0 ? QUANT_TENSOR_TYPE_F32 : vec_dot_type,
                                dst->type))
        QUANT_TENSOR_ABORT("%s: ZenDNN group gemm failed\n", __func__);

    // scatter output rows to destination
    #pragma omp parallel for num_threads(ctx->n_threads) schedule(static)
    for (int64_t cur_a = 0; cur_a < n_as; ++cur_a) {
        const int64_t cne1 = matrix_row_counts[cur_a];

        if (cne1 == 0) {
            continue;
        }

        const int64_t d_off = expert_dst_off[cur_a];

        for (int64_t ir1 = 0; ir1 < cne1; ++ir1) {
            const mmid_row_mapping & row_mapping = matrix_rows[cur_a][ir1];
            const int64_t id = row_mapping.i1;
            const int64_t i1 = id;
            const int64_t i2 = row_mapping.i2;

            std::memcpy(
                (char *) dst->data + i1*nb1 + i2*nb2,
                dst_cur + d_off + ir1 * quant_tensor_row_size(dst->type, ne01),
                quant_tensor_row_size(dst->type, ne01)
            );
        }
    }
}

// backend interface

static const char * quant_tensor_backend_zendnn_get_name(quant_tensor_backend_t backend) {
    return "ZenDNN";

    QUANT_TENSOR_UNUSED(backend);
}

static void quant_tensor_backend_zendnn_free(quant_tensor_backend_t backend) {
    quant_tensor_backend_zendnn_context * ctx = (quant_tensor_backend_zendnn_context *)backend->context;
    delete ctx;
    delete backend;
}

static quant_tensor_status quant_tensor_backend_zendnn_graph_compute(quant_tensor_backend_t backend, quant_tensor_cgraph * cgraph) {
    quant_tensor_backend_zendnn_context * ctx = (quant_tensor_backend_zendnn_context *)backend->context;

    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct quant_tensor_tensor * node = cgraph->nodes[i];

        if ((node->flags & QUANT_TENSOR_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        switch (node->op) {
            case QUANT_TENSOR_OP_MUL_MAT:
                quant_tensor_zendnn_compute_forward_mul_mat(ctx, node);
                break;
            case QUANT_TENSOR_OP_MUL_MAT_ID:
                quant_tensor_zendnn_compute_forward_mul_mat_id(ctx, node);
                break;
            case QUANT_TENSOR_OP_NONE:
            case QUANT_TENSOR_OP_RESHAPE:
            case QUANT_TENSOR_OP_VIEW:
            case QUANT_TENSOR_OP_PERMUTE:
            case QUANT_TENSOR_OP_TRANSPOSE:
                break;

            default:
                QUANT_TENSOR_ABORT("%s: unsupported op %s\n", __func__, quant_tensor_op_desc(node));
        }
    }

    return QUANT_TENSOR_STATUS_SUCCESS;

    QUANT_TENSOR_UNUSED(backend);
}

static struct quant_tensor_backend_i quant_tensor_backend_zendnn_i = {
    /* .get_name                = */ quant_tensor_backend_zendnn_get_name,
    /* .free                    = */ quant_tensor_backend_zendnn_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ NULL,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ quant_tensor_backend_zendnn_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

static quant_tensor_guid_t quant_tensor_backend_zendnn_guid(void) {
    static const char * guid_str = "AMD-ZENDNN-ACCEL";
    return reinterpret_cast<quant_tensor_guid_t>(const_cast<char*>(guid_str));
}

quant_tensor_backend_t quant_tensor_backend_zendnn_init(void) {
    quant_tensor_backend_zendnn_context * ctx = new quant_tensor_backend_zendnn_context;

    quant_tensor_backend_t backend = new quant_tensor_backend {
        /* .guid    = */ quant_tensor_backend_zendnn_guid(),
        /* .iface   = */ quant_tensor_backend_zendnn_i,
        /* .device  = */ quant_tensor_backend_reg_dev_get(quant_tensor_backend_zendnn_reg(), 0),
        /* .context = */ ctx,
    };

    return backend;
}

bool quant_tensor_backend_is_zendnn(quant_tensor_backend_t backend) {
    return backend != NULL && quant_tensor_guid_matches(backend->guid, quant_tensor_backend_zendnn_guid());
}

void quant_tensor_backend_zendnn_set_n_threads(quant_tensor_backend_t backend_zendnn, int n_threads) {
    QUANT_TENSOR_ASSERT(quant_tensor_backend_is_zendnn(backend_zendnn));

    quant_tensor_backend_zendnn_context * ctx = (quant_tensor_backend_zendnn_context *)backend_zendnn->context;
    ctx->n_threads = n_threads;
}

// device interface
static const char * quant_tensor_backend_zendnn_device_get_name(quant_tensor_backend_dev_t dev) {
    return "ZenDNN";

    QUANT_TENSOR_UNUSED(dev);
}
/**
 * ZenDNN is AMD's performance library providing optimized primitives and implementations
 * for deep learning workloads on AMD CPUs. It targets improved performance for common
 * neural network operations on AMD architectures. For more information, see:
 * https://www.amd.com/en/developer/zendnn.html
 */
static const char * quant_tensor_backend_zendnn_device_get_description(quant_tensor_backend_dev_t dev) {
    return "ZenDNN: AMD optimized primitives backend for QUANT_TENSOR (optimized for AMD CPUs)";

    QUANT_TENSOR_UNUSED(dev);
}

static void quant_tensor_backend_zendnn_device_get_memory(quant_tensor_backend_dev_t dev, size_t * free, size_t * total) {
    *free  = 0;
    *total = 0;

    QUANT_TENSOR_UNUSED(dev);
}

static enum quant_tensor_backend_dev_type quant_tensor_backend_zendnn_device_get_type(quant_tensor_backend_dev_t dev) {
    return QUANT_TENSOR_BACKEND_DEVICE_TYPE_ACCEL;

    QUANT_TENSOR_UNUSED(dev);
}

static void quant_tensor_backend_zendnn_device_get_props(quant_tensor_backend_dev_t dev, struct quant_tensor_backend_dev_props * props) {
    props->name        = quant_tensor_backend_zendnn_device_get_name(dev);
    props->description = quant_tensor_backend_zendnn_device_get_description(dev);
    props->type        = quant_tensor_backend_zendnn_device_get_type(dev);
    quant_tensor_backend_zendnn_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static quant_tensor_backend_t quant_tensor_backend_zendnn_device_init_backend(quant_tensor_backend_dev_t dev, const char * params) {
    quant_tensor_backend_t backend = quant_tensor_backend_zendnn_init();
    if (backend == NULL) {
        QUANT_TENSOR_LOG_ERROR("%s: error: failed to initialize ZenDNN backend\n", __func__);
        return NULL;
    }

    return backend;

    QUANT_TENSOR_UNUSED(dev);
    QUANT_TENSOR_UNUSED(params);
}

static quant_tensor_backend_buffer_type_t quant_tensor_backend_zendnn_device_get_buffer_type(quant_tensor_backend_dev_t dev) {
    return quant_tensor_backend_cpu_buffer_type();

    QUANT_TENSOR_UNUSED(dev);
}

static quant_tensor_backend_buffer_t quant_tensor_backend_zendnn_device_buffer_from_host_ptr(quant_tensor_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    return quant_tensor_backend_cpu_buffer_from_ptr(ptr, size);

    QUANT_TENSOR_UNUSED(dev);
    QUANT_TENSOR_UNUSED(max_tensor_size);
}

static bool quant_tensor_zendnn_adaptive_fallback_enabled() {
    static const bool enabled = std::getenv("QUANT_TENSOR_ZENDNN_ADAPTIVE_FALLBACK") == nullptr ||
                                std::atoi(std::getenv("QUANT_TENSOR_ZENDNN_ADAPTIVE_FALLBACK")) != 0;
    return enabled;
}

static bool quant_tensor_backend_zendnn_device_supports_op(quant_tensor_backend_dev_t dev, const struct quant_tensor_tensor * op) {
    if (quant_tensor_get_src_scale(op, 0)) {
        return false;
    }

    switch (op->op) {
        case QUANT_TENSOR_OP_NONE:
        case QUANT_TENSOR_OP_RESHAPE:
        case QUANT_TENSOR_OP_VIEW:
        case QUANT_TENSOR_OP_PERMUTE:
        case QUANT_TENSOR_OP_TRANSPOSE:
            return true;

        case QUANT_TENSOR_OP_MUL_MAT:
        case QUANT_TENSOR_OP_MUL_MAT_ID:
        {
            const quant_tensor_tensor * weights = op->src[0];
            const quant_tensor_tensor * inputs = op->src[1];

            const int64_t ne10 = inputs->ne[0];
            const int64_t ne0 = op->ne[0];
            const int64_t ne1 = op->ne[1];
            const int64_t min_batch = 1;

            if(!quant_tensor_is_contiguous(weights) || !quant_tensor_is_contiguous(inputs)) {
                return false;
            }

            // the inputs are read as F32; only BF16 weights also take BF16 inputs as they are
            if (inputs->type != QUANT_TENSOR_TYPE_F32 && !(inputs->type == QUANT_TENSOR_TYPE_BF16 && weights->type == QUANT_TENSOR_TYPE_BF16)) {
                return false;
            }

            if (quant_tensor_prec_get_src(op, 1) == QUANT_TENSOR_PREC_BF16 || quant_tensor_prec_get_src(op, 1) == QUANT_TENSOR_PREC_F32) {
                return false;
            }

            if (quant_tensor_zendnn_adaptive_fallback_enabled()) {
                const int64_t K = inputs->ne[0];
                const int64_t N = (inputs->ne[1]*inputs->ne[2]*inputs->ne[3]);
                const int64_t M = weights->ne[1];
                if(K <= 256 || N <= 128 || M <= 96) {
                    return false;
                }

                // MUL_MAT_ID's gather+matmul+scatter approach favors a moderate expert count
                if (op->op == QUANT_TENSOR_OP_MUL_MAT_ID) {
                    const int64_t n_experts = weights->ne[2];
                    const int64_t max_experts = 32;
                    if (n_experts > max_experts) {
                        return false;
                    }

                    // fall back once the average rows per expert (N / n_experts) is too thin
                    // to amortize each per-expert GEMM's overhead
                    if (N / n_experts <= 32) {
                        return false;
                    }
                }
            }
            else if (ne0 < min_batch || ne1 < min_batch || ne10 < min_batch) {
                return false;
            }

            switch (weights->type) {
                case QUANT_TENSOR_TYPE_F32:
                case QUANT_TENSOR_TYPE_BF16:
                case QUANT_TENSOR_TYPE_Q8_0:
                    return true;
                default:
                    return false;
            }
        } break;

        default:
            return false;
    }

    QUANT_TENSOR_UNUSED(dev);
}

static bool quant_tensor_backend_zendnn_device_supports_buft(quant_tensor_backend_dev_t dev, quant_tensor_backend_buffer_type_t buft) {
    return quant_tensor_backend_buft_is_host(buft);

    QUANT_TENSOR_UNUSED(dev);
}

static const struct quant_tensor_backend_device_i quant_tensor_backend_zendnn_device_i = {
    /* .get_name               = */ quant_tensor_backend_zendnn_device_get_name,
    /* .get_description        = */ quant_tensor_backend_zendnn_device_get_description,
    /* .get_memory             = */ quant_tensor_backend_zendnn_device_get_memory,
    /* .get_type               = */ quant_tensor_backend_zendnn_device_get_type,
    /* .get_props              = */ quant_tensor_backend_zendnn_device_get_props,
    /* .init_backend           = */ quant_tensor_backend_zendnn_device_init_backend,
    /* .get_buffer_type        = */ quant_tensor_backend_zendnn_device_get_buffer_type,
    /* .get_host_buffer_type   = */ NULL,
    /* .buffer_from_host_ptr   = */ quant_tensor_backend_zendnn_device_buffer_from_host_ptr,
    /* .supports_op            = */ quant_tensor_backend_zendnn_device_supports_op,
    /* .supports_buft          = */ quant_tensor_backend_zendnn_device_supports_buft,
    /* .offload_op             = */ NULL,
    /* .event_new              = */ NULL,
    /* .event_free             = */ NULL,
    /* .event_synchronize      = */ NULL,
};

// backend reg interface
static const char * quant_tensor_backend_zendnn_reg_get_name(quant_tensor_backend_reg_t reg) {
    return "ZenDNN";

    QUANT_TENSOR_UNUSED(reg);
}

static size_t quant_tensor_backend_zendnn_reg_get_device_count(quant_tensor_backend_reg_t reg) {
    return 1;

    QUANT_TENSOR_UNUSED(reg);
}

static quant_tensor_backend_dev_t quant_tensor_backend_zendnn_reg_get_device(quant_tensor_backend_reg_t reg, size_t index) {
    QUANT_TENSOR_ASSERT(index == 0);

    static quant_tensor_backend_device quant_tensor_backend_zendnn_device = {
        /* .iface   = */ quant_tensor_backend_zendnn_device_i,
        /* .reg     = */ reg,
        /* .context = */ nullptr,
    };

    return &quant_tensor_backend_zendnn_device;
}

static void * quant_tensor_backend_zendnn_get_proc_address(quant_tensor_backend_reg_t reg, const char * name) {
    if (std::strcmp(name, "quant_tensor_backend_set_n_threads") == 0) {
        return (void *) quant_tensor_backend_zendnn_set_n_threads;
    }
    return NULL;

    QUANT_TENSOR_UNUSED(reg);
    QUANT_TENSOR_UNUSED(name);
}

static const struct quant_tensor_backend_reg_i quant_tensor_backend_zendnn_reg_i = {
    /* .get_name         = */ quant_tensor_backend_zendnn_reg_get_name,
    /* .get_device_count = */ quant_tensor_backend_zendnn_reg_get_device_count,
    /* .get_device       = */ quant_tensor_backend_zendnn_reg_get_device,
    /* .get_proc_address = */ quant_tensor_backend_zendnn_get_proc_address,
};

quant_tensor_backend_reg_t quant_tensor_backend_zendnn_reg(void) {
    static struct quant_tensor_backend_reg quant_tensor_backend_zendnn_reg = {
        /* .api_version = */ QUANT_TENSOR_BACKEND_API_VERSION,
        /* .iface       = */ quant_tensor_backend_zendnn_reg_i,
        /* .context     = */ NULL,
    };

    return &quant_tensor_backend_zendnn_reg;
}

QUANT_TENSOR_BACKEND_DL_IMPL(quant_tensor_backend_zendnn_reg)
