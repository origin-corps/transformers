// Fusion change (upstream include/quant_tensor_cpu.h @ 4b326040f9303c302abf1ab9703261be2286b167): public probe renamed quant_tensor_cpu_has_sgemm (Fusion naming).
#pragma once

#include "quant_tensor.h"
#include "quant_tensor_backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

    // the compute plan that needs to be prepared for quant_tensor_graph_compute()
    // since https://github.com/quant-tensor-org/quant_tensor/issues/287
    struct quant_tensor_cplan {
        size_t    work_size; // size of work buffer, calculated by `quant_tensor_graph_plan()`
        uint8_t * work_data; // work buffer, to be allocated by caller before calling to `quant_tensor_graph_compute()`

        int n_threads;
        struct quant_tensor_threadpool * threadpool;

        // abort quant_tensor_graph_compute when true
        quant_tensor_abort_callback abort_callback;
        void *              abort_callback_data;

        // use only reference implementations
        bool use_ref;
    };

    // numa strategies
    enum quant_tensor_numa_strategy {
        QUANT_TENSOR_NUMA_STRATEGY_DISABLED   = 0,
        QUANT_TENSOR_NUMA_STRATEGY_DISTRIBUTE = 1,
        QUANT_TENSOR_NUMA_STRATEGY_ISOLATE    = 2,
        QUANT_TENSOR_NUMA_STRATEGY_NUMACTL    = 3,
        QUANT_TENSOR_NUMA_STRATEGY_MIRROR     = 4,
        QUANT_TENSOR_NUMA_STRATEGY_COUNT
    };

    QUANT_TENSOR_BACKEND_API void    quant_tensor_numa_init(enum quant_tensor_numa_strategy numa); // call once for better performance on NUMA systems
    QUANT_TENSOR_BACKEND_API bool    quant_tensor_is_numa(void); // true if init detected that system has >1 NUMA node

    QUANT_TENSOR_BACKEND_API struct quant_tensor_tensor * quant_tensor_new_i32(struct quant_tensor_context * ctx, int32_t value);
    QUANT_TENSOR_BACKEND_API struct quant_tensor_tensor * quant_tensor_new_f32(struct quant_tensor_context * ctx, float value);

    QUANT_TENSOR_BACKEND_API struct quant_tensor_tensor * quant_tensor_set_i32 (struct quant_tensor_tensor * tensor, int32_t value);
    QUANT_TENSOR_BACKEND_API struct quant_tensor_tensor * quant_tensor_set_f32 (struct quant_tensor_tensor * tensor, float value);

    QUANT_TENSOR_BACKEND_API int32_t quant_tensor_get_i32_1d(const struct quant_tensor_tensor * tensor, int i);
    QUANT_TENSOR_BACKEND_API void    quant_tensor_set_i32_1d(const struct quant_tensor_tensor * tensor, int i, int32_t value);

    QUANT_TENSOR_BACKEND_API int32_t quant_tensor_get_i32_nd(const struct quant_tensor_tensor * tensor, int i0, int i1, int i2, int i3);
    QUANT_TENSOR_BACKEND_API void    quant_tensor_set_i32_nd(const struct quant_tensor_tensor * tensor, int i0, int i1, int i2, int i3, int32_t value);

    QUANT_TENSOR_BACKEND_API float   quant_tensor_get_f32_1d(const struct quant_tensor_tensor * tensor, int i);
    QUANT_TENSOR_BACKEND_API void    quant_tensor_set_f32_1d(const struct quant_tensor_tensor * tensor, int i, float value);

    QUANT_TENSOR_BACKEND_API float   quant_tensor_get_f32_nd(const struct quant_tensor_tensor * tensor, int i0, int i1, int i2, int i3);
    QUANT_TENSOR_BACKEND_API void    quant_tensor_set_f32_nd(const struct quant_tensor_tensor * tensor, int i0, int i1, int i2, int i3, float value);

    QUANT_TENSOR_BACKEND_API struct quant_tensor_threadpool *      quant_tensor_threadpool_new           (struct quant_tensor_threadpool_params  * params);
    QUANT_TENSOR_BACKEND_API void                          quant_tensor_threadpool_free          (struct quant_tensor_threadpool * threadpool);
    QUANT_TENSOR_BACKEND_API int                           quant_tensor_threadpool_get_n_threads (struct quant_tensor_threadpool * threadpool);
    QUANT_TENSOR_BACKEND_API void                          quant_tensor_threadpool_pause         (struct quant_tensor_threadpool * threadpool);
    QUANT_TENSOR_BACKEND_API void                          quant_tensor_threadpool_resume        (struct quant_tensor_threadpool * threadpool);

    // quant_tensor_graph_plan() has to be called before quant_tensor_graph_compute()
    // when plan.work_size > 0, caller must allocate memory for plan.work_data
    QUANT_TENSOR_BACKEND_API struct quant_tensor_cplan quant_tensor_graph_plan(
                  const struct quant_tensor_cgraph * cgraph,
                                       int   n_threads, /* = QUANT_TENSOR_DEFAULT_N_THREADS */
                    struct quant_tensor_threadpool * threadpool /* = NULL */ );
    QUANT_TENSOR_BACKEND_API enum quant_tensor_status  quant_tensor_graph_compute(struct quant_tensor_cgraph * cgraph, struct quant_tensor_cplan * cplan);

    // same as quant_tensor_graph_compute() but the work data is allocated as a part of the context
    // note: the drawback of this API is that you must have ensured that the context has enough memory for the work data
    QUANT_TENSOR_BACKEND_API enum quant_tensor_status  quant_tensor_graph_compute_with_ctx(struct quant_tensor_context * ctx, struct quant_tensor_cgraph * cgraph, int n_threads);

    //
    // system info
    //

    // x86
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_sse3       (void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_ssse3      (void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_avx        (void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_avx_vnni   (void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_avx2       (void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_bmi2       (void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_f16c       (void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_fma        (void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_avx512     (void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_avx512_vbmi(void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_avx512_vnni(void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_avx512_bf16(void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_amx_int8   (void);
    // ARM
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_neon       (void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_arm_fma    (void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_fp16_va    (void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_dotprod    (void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_matmul_int8(void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_sve        (void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_get_sve_cnt    (void);  // sve vector length in bytes
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_sme        (void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_sme2       (void);
    // other
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_riscv_v    (void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_get_rvv_vlen   (void);  // risc-v vector length in bytes
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_vsx        (void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_vxe        (void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_wasm_simd  (void);
    QUANT_TENSOR_BACKEND_API int quant_tensor_cpu_has_sgemm  (void);

    // Internal types and functions exposed for tests and benchmarks

    typedef void (*quant_tensor_vec_dot_t)  (int n, float * QUANT_TENSOR_RESTRICT s, size_t bs, const void * QUANT_TENSOR_RESTRICT x, size_t bx,
                                       const void * QUANT_TENSOR_RESTRICT y, size_t by, int nrc);

    struct quant_tensor_type_traits_cpu {
        quant_tensor_from_float_t        from_float;
        quant_tensor_vec_dot_t           vec_dot;
        enum quant_tensor_type           vec_dot_type;
        int64_t                  nrows; // number of rows to process simultaneously
    };

    QUANT_TENSOR_BACKEND_API const struct quant_tensor_type_traits_cpu * quant_tensor_get_type_traits_cpu(enum quant_tensor_type type);

    QUANT_TENSOR_BACKEND_API void quant_tensor_cpu_init(void);

    //
    // CPU backend
    //

    QUANT_TENSOR_BACKEND_API quant_tensor_backend_t quant_tensor_backend_cpu_init(void);

    QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_is_cpu                (quant_tensor_backend_t backend);
    QUANT_TENSOR_BACKEND_API void quant_tensor_backend_cpu_set_n_threads     (quant_tensor_backend_t backend_cpu, int n_threads);
    QUANT_TENSOR_BACKEND_API void quant_tensor_backend_cpu_set_threadpool    (quant_tensor_backend_t backend_cpu, quant_tensor_threadpool_t threadpool);
    QUANT_TENSOR_BACKEND_API void quant_tensor_backend_cpu_set_abort_callback(quant_tensor_backend_t backend_cpu, quant_tensor_abort_callback abort_callback, void * abort_callback_data);

    QUANT_TENSOR_BACKEND_API void quant_tensor_backend_cpu_set_use_ref(quant_tensor_backend_t backend_cpu, bool use_ref);

    QUANT_TENSOR_BACKEND_API quant_tensor_backend_reg_t quant_tensor_backend_cpu_reg(void);

    QUANT_TENSOR_BACKEND_API void quant_tensor_cpu_fp32_to_fp32(const float *,       float *, int64_t);
    QUANT_TENSOR_BACKEND_API void quant_tensor_cpu_fp32_to_i32 (const float *,     int32_t *, int64_t);
    QUANT_TENSOR_BACKEND_API void quant_tensor_cpu_fp32_to_fp16(const float *, quant_tensor_fp16_t *, int64_t);
    QUANT_TENSOR_BACKEND_API void quant_tensor_cpu_fp16_to_fp32(const quant_tensor_fp16_t *, float *, int64_t);
    QUANT_TENSOR_BACKEND_API void quant_tensor_cpu_fp32_to_bf16(const float *, quant_tensor_bf16_t *, int64_t);
    QUANT_TENSOR_BACKEND_API void quant_tensor_cpu_bf16_to_fp32(const quant_tensor_bf16_t *, float *, int64_t);

#ifdef __cplusplus
}
#endif
