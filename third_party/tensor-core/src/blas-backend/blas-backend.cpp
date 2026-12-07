#include "quant_tensor.h"
#include "quant_tensor_impl.h"
#include "quant_tensor_blas.h"
#include "quant_tensor_backend_impl.h"

#include <future>
#include <vector>
#include <cstring>

#if defined(QUANT_TENSOR_BLAS_USE_ACCELERATE)
#   include <Accelerate/Accelerate.h>
#elif defined(QUANT_TENSOR_BLAS_USE_MKL)
#   include <mkl.h>
#elif defined(QUANT_TENSOR_BLAS_USE_BLIS)
#   include <blis.h>
#elif defined(QUANT_TENSOR_BLAS_USE_NVPL)
#   include <nvpl_blas.h>
#else
#   include <cblas.h>
#endif

struct quant_tensor_backend_blas_context {
    int n_threads = QUANT_TENSOR_DEFAULT_N_THREADS;
    std::unique_ptr<char[]> work_data;
    size_t work_size = 0;
#ifndef QUANT_TENSOR_USE_OPENMP
    std::vector<std::future<void>> tasks;
#endif
};

static void quant_tensor_backend_blas_mul_mat(quant_tensor_backend_blas_context * ctx, struct quant_tensor_tensor * dst) {
    const struct quant_tensor_tensor * src0 = dst->src[0];
    const struct quant_tensor_tensor * src1 = dst->src[1];

    QUANT_TENSOR_TENSOR_BINARY_OP_LOCALS

    const enum quant_tensor_type type = src0->type;

    QUANT_TENSOR_ASSERT(ne0 == ne01);
    QUANT_TENSOR_ASSERT(ne1 == ne11);
    QUANT_TENSOR_ASSERT(ne2 == ne12);
    QUANT_TENSOR_ASSERT(ne3 == ne13);

    // we don't support permuted src0 or src1
    QUANT_TENSOR_ASSERT(nb00 == quant_tensor_type_size(type));
    QUANT_TENSOR_ASSERT(nb10 == quant_tensor_type_size(src1->type));

    // dst cannot be transposed or permuted
    QUANT_TENSOR_ASSERT(nb0 == sizeof(float));
    QUANT_TENSOR_ASSERT(nb0 <= nb1);
    QUANT_TENSOR_ASSERT(nb1 <= nb2);
    QUANT_TENSOR_ASSERT(nb2 <= nb3);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    const int64_t ne_plane      = ne01*ne00;
    const size_t  desired_wsize = type == QUANT_TENSOR_TYPE_F32 ? 0 : ne03*ne02*ne_plane*sizeof(float);

    if (ctx->work_size < desired_wsize) {
        ctx->work_data.reset(new char[desired_wsize]);
        ctx->work_size = desired_wsize;
    }
    void * wdata = ctx->work_data.get();

    // convert src0 to float
    if (type != QUANT_TENSOR_TYPE_F32) {
        const auto * type_traits = quant_tensor_get_type_traits(type);
        quant_tensor_to_float_t const to_float = type_traits->to_float;

        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                const void  *       x      = (char *)  src0->data + i02*nb02          + i03*nb03;
                      float * const wplane = (float *) wdata      + i02*ne_plane      + i03*ne02*ne_plane;

                const int min_cols_per_thread = 4096;
                const int min_rows_per_thread = std::max((int)(min_cols_per_thread/ne00), 1);
                const int n_threads = std::max(std::min(ctx->n_threads, (int)(ne01/min_rows_per_thread)), 1);

#ifdef QUANT_TENSOR_USE_OPENMP
                #pragma omp parallel for num_threads(n_threads)
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    to_float((const char *) x + i01*nb01, wplane + i01*ne00, ne00);
                }
#else
                for (int i = 1; i < n_threads; i++) {
                    const int64_t start =       i*ne01/n_threads;
                    const int64_t end   = (i + 1)*ne01/n_threads;
                    if (start < end) {
                        ctx->tasks.push_back(std::async(std::launch::async, [=]() {
                            for (int64_t i01 = start; i01 < end; i01++) {
                                to_float((const char *) x + i01*nb01, wplane + i01*ne00, ne00);
                            }
                        }));
                    }
                }
                {
                    // reuse the current thread for the first task
                    const int64_t start = 0;
                    const int64_t end   = ne01/n_threads;
                    for (int64_t i01 = start; i01 < end; i01++) {
                        to_float((const char *) x + i01*nb01, wplane + i01*ne00, ne00);
                    }
                }
#endif
            }
        }

#ifndef QUANT_TENSOR_USE_OPENMP
        // wait for all tasks to finish
        for (auto & task : ctx->tasks) {
            task.get();
        }
        ctx->tasks.clear();
#endif
    }

#if defined(QUANT_TENSOR_BLAS_USE_OPENBLAS)
    openblas_set_num_threads(ctx->n_threads);
#elif defined(QUANT_TENSOR_BLAS_USE_BLIS)
    bli_thread_set_num_threads(ctx->n_threads);
#elif defined(QUANT_TENSOR_BLAS_USE_NVPL)
    nvpl_blas_set_num_threads(ctx->n_threads);
#elif defined(QUANT_TENSOR_BLAS_USE_MKL)
    mkl_set_num_threads(ctx->n_threads);
#endif

    for (int64_t i13 = 0; i13 < ne13; i13++) {
        for (int64_t i12 = 0; i12 < ne12; i12++) {
            const int64_t i03 = i13/r3;
            const int64_t i02 = i12/r2;

            const float * x = (float *) ((char *) src0->data + i02*nb02 + i03*nb03);
            const float * y = (float *) ((char *) src1->data + i12*nb12 + i13*nb13);
                  float * d = (float *) ((char *)  dst->data + i12*nb2  + i13*nb3);

            if (type != QUANT_TENSOR_TYPE_F32) {
                x = (float *) wdata + i02*ne_plane + i03*ne02*ne_plane;
            }

            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        ne1, ne01, ne10,
                        1.0f,   y, ne10,
                                x, ne00,
                        0.0f,   d, ne01);
        }
    }
}

static void quant_tensor_backend_blas_out_prod(quant_tensor_backend_blas_context * ctx, struct quant_tensor_tensor * dst) {
    const struct quant_tensor_tensor * src0 = dst->src[0];
    const struct quant_tensor_tensor * src1 = dst->src[1];

    QUANT_TENSOR_TENSOR_BINARY_OP_LOCALS

    QUANT_TENSOR_ASSERT(ne0  == ne00);
    QUANT_TENSOR_ASSERT(ne1  == ne10);
    QUANT_TENSOR_ASSERT(ne2  == ne02);
    QUANT_TENSOR_ASSERT(ne02 == ne12);
    QUANT_TENSOR_ASSERT(ne3  == ne13);
    QUANT_TENSOR_ASSERT(ne03 == ne13);

    // we don't support permuted src0 or src1
    QUANT_TENSOR_ASSERT(nb00 == sizeof(float));

    // dst cannot be transposed or permuted
    QUANT_TENSOR_ASSERT(nb0 == sizeof(float));
    // QUANT_TENSOR_ASSERT(nb0 <= nb1);
    // QUANT_TENSOR_ASSERT(nb1 <= nb2);
    // QUANT_TENSOR_ASSERT(nb2 <= nb3);

    // Arguments to quant_tensor_compute_forward_out_prod (expressed as major,minor)
    // src0: (k,n)
    // src1: (k,m)
    // dst:  (m,n)
    //
    // Arguments to sgemm (see https://github.com/Reference-LAPACK/lapack/blob/master/BLAS/SRC/sgemm.f)
    // Also expressed as (major,minor)
    // a: (m,k): so src1 transposed
    // b: (k,n): so src0
    // c: (m,n)
    //
    // However, if quant_tensor_is_transposed(src1) is true, then
    // src1->data already contains a transposed version, so sgemm mustn't
    // transpose it further.

    int n = src0->ne[0];
    int k = src0->ne[1];
    int m = src1->ne[0];

    CBLAS_TRANSPOSE transposeA;
    int lda;

    if (!quant_tensor_is_transposed(src1)) {
        transposeA = CblasTrans;
        lda = m;
    } else {
        transposeA = CblasNoTrans;
        lda = k;
    }

    float * a = (float *) ((char *) src1->data);
    float * b = (float *) ((char *) src0->data);
    float * c = (float *) ((char *) dst->data);

    cblas_sgemm(CblasRowMajor, transposeA, CblasNoTrans, m, n, k, 1.0, a, lda, b, n, 0.0, c, n);

    QUANT_TENSOR_UNUSED(ctx);
}

// backend interface

static const char * quant_tensor_backend_blas_get_name(quant_tensor_backend_t backend) {
    return "BLAS";

    QUANT_TENSOR_UNUSED(backend);
}

static void quant_tensor_backend_blas_free(quant_tensor_backend_t backend) {
    quant_tensor_backend_blas_context * ctx = (quant_tensor_backend_blas_context *)backend->context;
    delete ctx;
    delete backend;
}

static enum quant_tensor_status quant_tensor_backend_blas_graph_compute(quant_tensor_backend_t backend, struct quant_tensor_cgraph * cgraph) {
    quant_tensor_backend_blas_context * ctx = (quant_tensor_backend_blas_context *)backend->context;

    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct quant_tensor_tensor * node = cgraph->nodes[i];

        if ((node->flags & QUANT_TENSOR_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        switch (node->op) {
            case QUANT_TENSOR_OP_MUL_MAT:
                quant_tensor_backend_blas_mul_mat(ctx, node);
                break;

            case QUANT_TENSOR_OP_OUT_PROD:
                quant_tensor_backend_blas_out_prod(ctx, node);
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

static struct quant_tensor_backend_i blas_backend_i = {
    /* .get_name                = */ quant_tensor_backend_blas_get_name,
    /* .free                    = */ quant_tensor_backend_blas_free,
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
    /* .graph_compute           = */ quant_tensor_backend_blas_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

static quant_tensor_guid_t quant_tensor_backend_blas_guid(void) {
    static quant_tensor_guid guid = { 0x12, 0xa8, 0xae, 0xf4, 0xc0, 0x1e, 0x61, 0x97, 0x8f, 0xeb, 0x33, 0x04, 0xa1, 0x33, 0x51, 0x2d };
    return &guid;
}

quant_tensor_backend_t quant_tensor_backend_blas_init(void) {
    quant_tensor_backend_blas_context * ctx = new quant_tensor_backend_blas_context;

    quant_tensor_backend_t backend = new quant_tensor_backend {
        /* .guid    = */ quant_tensor_backend_blas_guid(),
        /* .iface   = */ blas_backend_i,
        /* .device  = */ quant_tensor_backend_reg_dev_get(quant_tensor_backend_blas_reg(), 0),
        /* .context = */ ctx,
    };

#if defined(QUANT_TENSOR_BLAS_USE_OPENBLAS) && defined(QUANT_TENSOR_USE_OPENMP)
    if (openblas_get_parallel() != OPENBLAS_OPENMP) {
        QUANT_TENSOR_LOG_DEBUG("%s: warning: quant_tensor is using OpenMP, but OpenBLAS was compiled without OpenMP support\n", __func__);
    }
#endif

#if defined(BLIS_ENABLE_CBLAS) && defined(QUANT_TENSOR_USE_OPENMP) && !defined(BLIS_ENABLE_OPENMP)
    QUANT_TENSOR_LOG_DEBUG("%s: warning: quant_tensor is using OpenMP, but BLIS was compiled without OpenMP support\n", __func__);
#endif

    return backend;
}

bool quant_tensor_backend_is_blas(quant_tensor_backend_t backend) {
    return backend != NULL && quant_tensor_guid_matches(backend->guid, quant_tensor_backend_blas_guid());
}

void quant_tensor_backend_blas_set_n_threads(quant_tensor_backend_t backend_blas, int n_threads) {
    QUANT_TENSOR_ASSERT(quant_tensor_backend_is_blas(backend_blas));

    quant_tensor_backend_blas_context * ctx = (quant_tensor_backend_blas_context *)backend_blas->context;
    ctx->n_threads = n_threads;
}

// device interface

static const char * quant_tensor_backend_blas_device_get_name(quant_tensor_backend_dev_t dev) {
    return "BLAS";

    QUANT_TENSOR_UNUSED(dev);
}

static const char * quant_tensor_backend_blas_device_get_description(quant_tensor_backend_dev_t dev) {
    #if defined(QUANT_TENSOR_BLAS_USE_ACCELERATE)
        return "Accelerate";
    #elif defined(QUANT_TENSOR_BLAS_USE_MKL)
        return "MKL";
    #elif defined(QUANT_TENSOR_BLAS_USE_AOCL)
        return "AOCL-BLAS";
    #elif defined(QUANT_TENSOR_BLAS_USE_BLIS)
        return "BLIS";
    #elif defined(QUANT_TENSOR_BLAS_USE_NVPL)
        return "NVPL";
    #elif defined(QUANT_TENSOR_BLAS_USE_OPENBLAS)
        return "OpenBLAS";
    #else
        return "BLAS";
    #endif

    QUANT_TENSOR_UNUSED(dev);
}

static void quant_tensor_backend_blas_device_get_memory(quant_tensor_backend_dev_t dev, size_t * free, size_t * total) {
    // no memory to report
    *free  = 0;
    *total = 0;

    QUANT_TENSOR_UNUSED(dev);
}

static enum quant_tensor_backend_dev_type quant_tensor_backend_blas_device_get_type(quant_tensor_backend_dev_t dev) {
    return QUANT_TENSOR_BACKEND_DEVICE_TYPE_ACCEL;

    QUANT_TENSOR_UNUSED(dev);
}

static void quant_tensor_backend_blas_device_get_props(quant_tensor_backend_dev_t dev, struct quant_tensor_backend_dev_props * props) {
    props->name        = quant_tensor_backend_blas_device_get_name(dev);
    props->description = quant_tensor_backend_blas_device_get_description(dev);
    props->type        = quant_tensor_backend_blas_device_get_type(dev);
    quant_tensor_backend_blas_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static quant_tensor_backend_t quant_tensor_backend_blas_device_init_backend(quant_tensor_backend_dev_t dev, const char * params) {
    return quant_tensor_backend_blas_init();

    QUANT_TENSOR_UNUSED(dev);
    QUANT_TENSOR_UNUSED(params);
}

static quant_tensor_backend_buffer_type_t quant_tensor_backend_blas_device_get_buffer_type(quant_tensor_backend_dev_t dev) {
    return quant_tensor_backend_cpu_buffer_type();

    QUANT_TENSOR_UNUSED(dev);
}

static quant_tensor_backend_buffer_t quant_tensor_backend_blas_device_buffer_from_host_ptr(quant_tensor_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    return quant_tensor_backend_cpu_buffer_from_ptr(ptr, size);

    QUANT_TENSOR_UNUSED(dev);
    QUANT_TENSOR_UNUSED(max_tensor_size);
}

static bool quant_tensor_backend_blas_device_supports_op(quant_tensor_backend_dev_t dev, const struct quant_tensor_tensor * op) {
    const struct quant_tensor_tensor * src0 = op->src[0];
    const struct quant_tensor_tensor * src1 = op->src[1];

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
        {
            // BLAS usually is only faster for large matrices
            const struct quant_tensor_tensor * src0 = op->src[0];
            const struct quant_tensor_tensor * src1 = op->src[1];

            const int64_t ne10 = src1->ne[0];

            const int64_t ne0 = op->ne[0];
            const int64_t ne1 = op->ne[1];

            // QT-UNVERIFIED-GPU: find the optimal value
            const int64_t min_batch = 32;

            // default back to CPU fast path
            // see: https://github.com/quant-tensor-org/llama.cpp/issues/25565
            if (quant_tensor_get_op_params_i32(op, 1) == QUANT_TENSOR_HINT_SRC0_IS_HADAMARD) {
                return false;
            }

            return quant_tensor_is_contiguous(src0) &&
                   quant_tensor_is_contiguous(src1) &&
                   src1->type == QUANT_TENSOR_TYPE_F32 &&
                   (ne0 >= min_batch && ne1 >= min_batch && ne10 >= min_batch) &&
                   (src0->type == QUANT_TENSOR_TYPE_F32 || quant_tensor_get_type_traits(src0->type)->to_float != NULL);
        }

        case QUANT_TENSOR_OP_OUT_PROD:
            return op->src[0]->type == QUANT_TENSOR_TYPE_F32 &&
                   op->src[1]->type == QUANT_TENSOR_TYPE_F32 &&
                   quant_tensor_is_matrix(src0) &&
                   quant_tensor_is_matrix(src1) &&
                   quant_tensor_is_contiguous(src0) &&
                   (quant_tensor_is_contiguous(src1) || quant_tensor_is_transposed(src1)) &&
                   (src0->type == QUANT_TENSOR_TYPE_F32 || quant_tensor_get_type_traits(src0->type)->to_float != NULL);

        default:
            return false;

    }

    QUANT_TENSOR_UNUSED(dev);
}

static bool quant_tensor_backend_blas_device_supports_buft(quant_tensor_backend_dev_t dev, quant_tensor_backend_buffer_type_t buft) {
    return quant_tensor_backend_buft_is_host(buft);

    QUANT_TENSOR_UNUSED(dev);
}

static const struct quant_tensor_backend_device_i quant_tensor_backend_blas_device_i = {
    /* .get_name             = */ quant_tensor_backend_blas_device_get_name,
    /* .get_description      = */ quant_tensor_backend_blas_device_get_description,
    /* .get_memory           = */ quant_tensor_backend_blas_device_get_memory,
    /* .get_type             = */ quant_tensor_backend_blas_device_get_type,
    /* .get_props            = */ quant_tensor_backend_blas_device_get_props,
    /* .init_backend         = */ quant_tensor_backend_blas_device_init_backend,
    /* .get_buffer_type      = */ quant_tensor_backend_blas_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ quant_tensor_backend_blas_device_buffer_from_host_ptr,
    /* .supports_op          = */ quant_tensor_backend_blas_device_supports_op,
    /* .supports_buft        = */ quant_tensor_backend_blas_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// backend reg interface

static const char * quant_tensor_backend_blas_reg_get_name(quant_tensor_backend_reg_t reg) {
    return "BLAS";

    QUANT_TENSOR_UNUSED(reg);
}

static size_t quant_tensor_backend_blas_reg_get_device_count(quant_tensor_backend_reg_t reg) {
    return 1;

    QUANT_TENSOR_UNUSED(reg);
}

static quant_tensor_backend_dev_t quant_tensor_backend_blas_reg_get_device(quant_tensor_backend_reg_t reg, size_t index) {
    QUANT_TENSOR_ASSERT(index == 0);

    static quant_tensor_backend_device quant_tensor_backend_blas_device = {
        /* .iface   = */ quant_tensor_backend_blas_device_i,
        /* .reg     = */ reg,
        /* .context = */ nullptr,
    };

    return &quant_tensor_backend_blas_device;

    QUANT_TENSOR_UNUSED(reg);
    QUANT_TENSOR_UNUSED(index);
}

static void * quant_tensor_backend_blas_get_proc_address(quant_tensor_backend_reg_t reg, const char * name) {
    if (std::strcmp(name, "quant_tensor_backend_set_n_threads") == 0) {
        return (void *)quant_tensor_backend_blas_set_n_threads;
    }
    return NULL;

    QUANT_TENSOR_UNUSED(reg);
    QUANT_TENSOR_UNUSED(name);
}

static const struct quant_tensor_backend_reg_i quant_tensor_backend_blas_reg_i = {
    /* .get_name         = */ quant_tensor_backend_blas_reg_get_name,
    /* .get_device_count = */ quant_tensor_backend_blas_reg_get_device_count,
    /* .get_device       = */ quant_tensor_backend_blas_reg_get_device,
    /* .get_proc_address = */ quant_tensor_backend_blas_get_proc_address,
};

quant_tensor_backend_reg_t quant_tensor_backend_blas_reg(void) {
    static struct quant_tensor_backend_reg quant_tensor_backend_blas_reg = {
        /* .api_version = */ QUANT_TENSOR_BACKEND_API_VERSION,
        /* .iface       = */ quant_tensor_backend_blas_reg_i,
        /* .context     = */ NULL,
    };

    return &quant_tensor_backend_blas_reg;
}

QUANT_TENSOR_BACKEND_DL_IMPL(quant_tensor_backend_blas_reg)
