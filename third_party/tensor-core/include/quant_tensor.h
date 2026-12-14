#pragma once

#ifdef QUANT_TENSOR_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef QUANT_TENSOR_BUILD
#            define QUANT_TENSOR_API __declspec(dllexport) extern
#        else
#            define QUANT_TENSOR_API __declspec(dllimport) extern
#        endif
#    else
#        define QUANT_TENSOR_API __attribute__ ((visibility ("default"))) extern
#    endif
#else
#    define QUANT_TENSOR_API extern
#endif

// QT-UNSUPPORTED-VARIANT: support for clang
#ifdef __GNUC__
#    define QUANT_TENSOR_DEPRECATED(func, hint) func __attribute__((deprecated(hint)))
#elif defined(_MSC_VER)
#    define QUANT_TENSOR_DEPRECATED(func, hint) __declspec(deprecated(hint)) func
#else
#    define QUANT_TENSOR_DEPRECATED(func, hint) func
#endif

#ifndef __GNUC__
#    define QUANT_TENSOR_ATTRIBUTE_FORMAT(...)
#elif defined(__MINGW32__) && !defined(__clang__)
#    define QUANT_TENSOR_ATTRIBUTE_FORMAT(...) __attribute__((format(gnu_printf, __VA_ARGS__)))
#else
#    define QUANT_TENSOR_ATTRIBUTE_FORMAT(...) __attribute__((format(printf, __VA_ARGS__)))
#endif

#if defined(_WIN32) && !defined(_WIN32_WINNT)
#    define _WIN32_WINNT 0x0A00
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define QUANT_TENSOR_FILE_MAGIC         0x67676d6c // "quant-tensor"
#define QUANT_TENSOR_FILE_VERSION       2

#define QUANT_TENSOR_QNT_VERSION        2    // bump this on quantization format changes
#define QUANT_TENSOR_QNT_VERSION_FACTOR 1000 // do not change this

#define QUANT_TENSOR_MAX_DIMS           4
#define QUANT_TENSOR_MAX_PARAMS         2048
#define QUANT_TENSOR_MAX_SRC            10
#define QUANT_TENSOR_MAX_N_THREADS      512
#define QUANT_TENSOR_MAX_OP_PARAMS      64

#ifndef QUANT_TENSOR_MAX_NAME
#   define QUANT_TENSOR_MAX_NAME        64
#endif

#define QUANT_TENSOR_DEFAULT_N_THREADS  4
#define QUANT_TENSOR_DEFAULT_GRAPH_SIZE 2048

#if UINTPTR_MAX == 0xFFFFFFFF
    #define QUANT_TENSOR_MEM_ALIGN 4
#elif defined(__EMSCRIPTEN__)
// emscripten uses max_align_t == 8, so we need QUANT_TENSOR_MEM_ALIGN == 8 for 64-bit wasm.
// (for 32-bit wasm, the first conditional is true and QUANT_TENSOR_MEM_ALIGN stays 4.)
// ref: https://github.com/quant-tensor-org/llama.cpp/pull/18628
    #define QUANT_TENSOR_MEM_ALIGN 8
#else
    #define QUANT_TENSOR_MEM_ALIGN 16
#endif

#define QUANT_TENSOR_EXIT_SUCCESS 0
#define QUANT_TENSOR_EXIT_ABORTED 1

// QT-TRACKED: convert to enum https://github.com/quant-tensor-org/llama.cpp/pull/16187#discussion_r2388538726
#define QUANT_TENSOR_ROPE_TYPE_NORMAL 0
#define QUANT_TENSOR_ROPE_TYPE_NEOX   2
#define QUANT_TENSOR_ROPE_TYPE_MROPE  8
#define QUANT_TENSOR_ROPE_TYPE_VISION 24
#define QUANT_TENSOR_ROPE_TYPE_IMROPE 40 // binary: 101000

#define QUANT_TENSOR_MROPE_SECTIONS   4

#define QUANT_TENSOR_UNUSED(x) (void)(x)
#ifdef __CUDACC__
template<typename... Args>
__host__ __device__ constexpr inline void quant_tensor_unused_vars_impl(Args&&...) noexcept {}
#define QUANT_TENSOR_UNUSED_VARS(...) quant_tensor_unused_vars_impl(__VA_ARGS__)
#else
#define QUANT_TENSOR_UNUSED_VARS(...) do { (void)sizeof((__VA_ARGS__, 0)); } while(0)
#endif // __CUDACC__

#define QUANT_TENSOR_PAD(x, n) (((x) + (n) - 1) & ~((n) - 1))

#ifndef NDEBUG
#   define QUANT_TENSOR_UNREACHABLE() do { fprintf(stderr, "statement should be unreachable\n"); abort(); } while(0)
#elif defined(__GNUC__)
#   define QUANT_TENSOR_UNREACHABLE() __builtin_unreachable()
#elif defined(_MSC_VER)
#   define QUANT_TENSOR_UNREACHABLE() __assume(0)
#else
#   define QUANT_TENSOR_UNREACHABLE() ((void) 0)
#endif

#ifdef __cplusplus
#   define QUANT_TENSOR_NORETURN [[noreturn]]
#elif defined(_MSC_VER)
#   define QUANT_TENSOR_NORETURN __declspec(noreturn)
#else
#   define QUANT_TENSOR_NORETURN _Noreturn
#endif

#define QUANT_TENSOR_ABORT(...) quant_tensor_abort(__FILE__, __LINE__, __VA_ARGS__)
#define QUANT_TENSOR_ASSERT(x) if (!(x)) QUANT_TENSOR_ABORT("QUANT_TENSOR_ASSERT(%s) failed", #x)

// used to copy the number of elements and stride in bytes of tensors into local variables.
// main purpose is to reduce code duplication and improve readability.
//
// example:
//
//    QUANT_TENSOR_TENSOR_LOCALS(int64_t, ne1, src1, ne);
//    QUANT_TENSOR_TENSOR_LOCALS(size_t,  nb1, src1, nb);
//
#define QUANT_TENSOR_TENSOR_LOCALS_1(type, prefix, pointer, array) \
    const type prefix##0 = (pointer) ? (pointer)->array[0] : 0; \
    QUANT_TENSOR_UNUSED(prefix##0);
#define QUANT_TENSOR_TENSOR_LOCALS_2(type, prefix, pointer, array) \
    QUANT_TENSOR_TENSOR_LOCALS_1    (type, prefix, pointer, array) \
    const type prefix##1 = (pointer) ? (pointer)->array[1] : 0; \
    QUANT_TENSOR_UNUSED(prefix##1);
#define QUANT_TENSOR_TENSOR_LOCALS_3(type, prefix, pointer, array) \
    QUANT_TENSOR_TENSOR_LOCALS_2    (type, prefix, pointer, array) \
    const type prefix##2 = (pointer) ? (pointer)->array[2] : 0; \
    QUANT_TENSOR_UNUSED(prefix##2);
#define QUANT_TENSOR_TENSOR_LOCALS(type, prefix, pointer, array) \
    QUANT_TENSOR_TENSOR_LOCALS_3  (type, prefix, pointer, array) \
    const type prefix##3 = (pointer) ? (pointer)->array[3] : 0; \
    QUANT_TENSOR_UNUSED(prefix##3);

#define QUANT_TENSOR_TENSOR_UNARY_OP_LOCALS \
    QUANT_TENSOR_TENSOR_LOCALS(int64_t, ne0, src0, ne) \
    QUANT_TENSOR_TENSOR_LOCALS(size_t,  nb0, src0, nb) \
    QUANT_TENSOR_TENSOR_LOCALS(int64_t, ne,  dst,  ne) \
    QUANT_TENSOR_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

#define QUANT_TENSOR_TENSOR_BINARY_OP_LOCALS \
    QUANT_TENSOR_TENSOR_LOCALS(int64_t, ne0, src0, ne) \
    QUANT_TENSOR_TENSOR_LOCALS(size_t,  nb0, src0, nb) \
    QUANT_TENSOR_TENSOR_LOCALS(int64_t, ne1, src1, ne) \
    QUANT_TENSOR_TENSOR_LOCALS(size_t,  nb1, src1, nb) \
    QUANT_TENSOR_TENSOR_LOCALS(int64_t, ne,  dst,  ne) \
    QUANT_TENSOR_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

#define QUANT_TENSOR_TENSOR_TERNARY_OP_LOCALS \
    QUANT_TENSOR_TENSOR_LOCALS(int64_t, ne0, src0, ne) \
    QUANT_TENSOR_TENSOR_LOCALS(size_t,  nb0, src0, nb) \
    QUANT_TENSOR_TENSOR_LOCALS(int64_t, ne1, src1, ne) \
    QUANT_TENSOR_TENSOR_LOCALS(size_t,  nb1, src1, nb) \
    QUANT_TENSOR_TENSOR_LOCALS(int64_t, ne2, src2, ne) \
    QUANT_TENSOR_TENSOR_LOCALS(size_t,  nb2, src2, nb) \
    QUANT_TENSOR_TENSOR_LOCALS(int64_t, ne,  dst,  ne) \
    QUANT_TENSOR_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

#define QUANT_TENSOR_TENSOR_BINARY_OP_LOCALS01 \
    QUANT_TENSOR_TENSOR_LOCALS(int64_t, ne0, src0, ne) \
    QUANT_TENSOR_TENSOR_LOCALS(size_t,  nb0, src0, nb) \
    QUANT_TENSOR_TENSOR_LOCALS(int64_t, ne1, src1, ne) \
    QUANT_TENSOR_TENSOR_LOCALS(size_t,  nb1, src1, nb)

#ifdef  __cplusplus
extern "C" {
#endif

    // Function type used in fatal error callbacks
    typedef void (*quant_tensor_abort_callback_t)(const char * error_message);

    // Set the abort callback (passing null will restore original abort functionality: printing a message to stdout)
    // Returns the old callback for chaining
    QUANT_TENSOR_API quant_tensor_abort_callback_t quant_tensor_set_abort_callback(quant_tensor_abort_callback_t callback);

    QUANT_TENSOR_NORETURN QUANT_TENSOR_ATTRIBUTE_FORMAT(3, 4)
    QUANT_TENSOR_API void quant_tensor_abort(const char * file, int line, const char * fmt, ...);

    enum quant_tensor_status {
        QUANT_TENSOR_STATUS_ALLOC_FAILED = -2,
        QUANT_TENSOR_STATUS_FAILED = -1,
        QUANT_TENSOR_STATUS_SUCCESS = 0,
        QUANT_TENSOR_STATUS_ABORTED = 1,
    };

    // get quant_tensor_status name string
    QUANT_TENSOR_API const char * quant_tensor_status_to_string(enum quant_tensor_status status);

    // ieee 754-2008 half-precision float16
    // todo: make this not an integral type
    typedef uint16_t quant_tensor_fp16_t;
    QUANT_TENSOR_API float       quant_tensor_fp16_to_fp32(quant_tensor_fp16_t);
    QUANT_TENSOR_API quant_tensor_fp16_t quant_tensor_fp32_to_fp16(float);
    QUANT_TENSOR_API void        quant_tensor_fp16_to_fp32_row(const quant_tensor_fp16_t *, float *, int64_t);
    QUANT_TENSOR_API void        quant_tensor_fp32_to_fp16_row(const float *, quant_tensor_fp16_t *, int64_t);

    // google brain half-precision bfloat16
    typedef struct { uint16_t bits; } quant_tensor_bf16_t;
    QUANT_TENSOR_API quant_tensor_bf16_t quant_tensor_fp32_to_bf16(float);
    QUANT_TENSOR_API float       quant_tensor_bf16_to_fp32(quant_tensor_bf16_t);  // consider just doing << 16
    QUANT_TENSOR_API void        quant_tensor_bf16_to_fp32_row(const quant_tensor_bf16_t *, float *, int64_t);
    QUANT_TENSOR_API void        quant_tensor_fp32_to_bf16_row_ref(const float *, quant_tensor_bf16_t *, int64_t);
    QUANT_TENSOR_API void        quant_tensor_fp32_to_bf16_row(const float *, quant_tensor_bf16_t *, int64_t);

    typedef struct { uint8_t bits; } quant_tensor_fp8_e4m3_t;

    struct quant_tensor_object;
    struct quant_tensor_context;
    struct quant_tensor_cgraph;

    // note: always add types at the end of the enum to keep backward compatibility
    enum quant_tensor_type {
        QUANT_TENSOR_TYPE_F32     = 0,
        QUANT_TENSOR_TYPE_F16     = 1,
        QUANT_TENSOR_TYPE_Q4_0    = 2,
        QUANT_TENSOR_TYPE_Q4_1    = 3,
        // QUANT_TENSOR_TYPE_Q4_2 = 4, support has been removed
        // QUANT_TENSOR_TYPE_Q4_3 = 5, support has been removed
        QUANT_TENSOR_TYPE_Q5_0    = 6,
        QUANT_TENSOR_TYPE_Q5_1    = 7,
        QUANT_TENSOR_TYPE_Q8_0    = 8,
        QUANT_TENSOR_TYPE_Q8_1    = 9,
        QUANT_TENSOR_TYPE_Q2_K    = 10,
        QUANT_TENSOR_TYPE_Q3_K    = 11,
        QUANT_TENSOR_TYPE_Q4_K    = 12,
        QUANT_TENSOR_TYPE_Q5_K    = 13,
        QUANT_TENSOR_TYPE_Q6_K    = 14,
        QUANT_TENSOR_TYPE_Q8_K    = 15,
        QUANT_TENSOR_TYPE_IQ2_XXS = 16,
        QUANT_TENSOR_TYPE_IQ2_XS  = 17,
        QUANT_TENSOR_TYPE_IQ3_XXS = 18,
        QUANT_TENSOR_TYPE_IQ1_S   = 19,
        QUANT_TENSOR_TYPE_IQ4_NL  = 20,
        QUANT_TENSOR_TYPE_IQ3_S   = 21,
        QUANT_TENSOR_TYPE_IQ2_S   = 22,
        QUANT_TENSOR_TYPE_IQ4_XS  = 23,
        QUANT_TENSOR_TYPE_I8      = 24,
        QUANT_TENSOR_TYPE_I16     = 25,
        QUANT_TENSOR_TYPE_I32     = 26,
        QUANT_TENSOR_TYPE_I64     = 27,
        QUANT_TENSOR_TYPE_F64     = 28,
        QUANT_TENSOR_TYPE_IQ1_M   = 29,
        QUANT_TENSOR_TYPE_BF16    = 30,
        // QUANT_TENSOR_TYPE_Q4_0_4_4 = 31, support has been removed from gguf files
        // QUANT_TENSOR_TYPE_Q4_0_4_8 = 32,
        // QUANT_TENSOR_TYPE_Q4_0_8_8 = 33,
        QUANT_TENSOR_TYPE_TQ1_0   = 34,
        QUANT_TENSOR_TYPE_TQ2_0   = 35,
        // QUANT_TENSOR_TYPE_IQ4_NL_4_4 = 36,
        // QUANT_TENSOR_TYPE_IQ4_NL_4_8 = 37,
        // QUANT_TENSOR_TYPE_IQ4_NL_8_8 = 38,
        QUANT_TENSOR_TYPE_MXFP4   = 39, // MXFP4 (1 block)
        QUANT_TENSOR_TYPE_NVFP4   = 40, // NVFP4 (4 blocks, E4M3 scale)
        QUANT_TENSOR_TYPE_Q1_0    = 41,
        QUANT_TENSOR_TYPE_Q2_0    = 42,
        QUANT_TENSOR_TYPE_F8_E4M3 = 43,
        QUANT_TENSOR_TYPE_COUNT   = 44,
    };

    // [TAG_QUANT_TENSOR_PREC]
    // this enum is used to declare the allowed numerical precision/data-types types that can be used during the compute of an op
    // the declared types can be:
    //  - result accumulation type
    //  - source tensor data representation type
    //  - etc.
    // the precision parameters are stored as quant_tensor_tensor.op_params to the respective ops
    enum quant_tensor_prec {
        QUANT_TENSOR_PREC_UNDEFINED = 0,
        QUANT_TENSOR_PREC_F32       = 10,
        QUANT_TENSOR_PREC_BF16      = 15,
        QUANT_TENSOR_PREC_F16       = 20,
        QUANT_TENSOR_PREC_Q8        = 30,
        QUANT_TENSOR_PREC_Q4        = 40,
    };

    // op hint
    enum quant_tensor_op_hint {
        QUANT_TENSOR_HINT_NONE             = 0,
        QUANT_TENSOR_HINT_SRC0_IS_HADAMARD = 1,
    };

    // model file types
    // [DEPRECATED] will be removed in v2 [TAG_QUANT_TENSOR_VERSION_MAJOR_UPDATE]
    enum quant_tensor_ftype {
        QUANT_TENSOR_FTYPE_UNKNOWN        = -1,
        QUANT_TENSOR_FTYPE_ALL_F32        = 0,
        QUANT_TENSOR_FTYPE_MOSTLY_F16     = 1,  // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_Q4_0    = 2,  // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_Q4_1    = 3,  // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_Q4_1_SOME_F16 = 4, // tok_embeddings.weight and output.weight are F16
        QUANT_TENSOR_FTYPE_MOSTLY_Q8_0    = 7,  // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_Q5_0    = 8,  // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_Q5_1    = 9,  // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_Q2_K    = 10, // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_Q3_K    = 11, // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_Q4_K    = 12, // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_Q5_K    = 13, // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_Q6_K    = 14, // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_IQ2_XXS = 15, // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_IQ2_XS  = 16, // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_IQ3_XXS = 17, // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_IQ1_S   = 18, // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_IQ4_NL  = 19, // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_IQ3_S   = 20, // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_IQ2_S   = 21, // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_IQ4_XS  = 22, // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_IQ1_M   = 23, // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_BF16    = 24, // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_MXFP4   = 25, // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_NVFP4   = 26, // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_Q1_0    = 27, // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_Q2_0    = 28, // except 1d tensors
        QUANT_TENSOR_FTYPE_MOSTLY_F8_E4M3 = 29, // except 1d tensors
    };

    // available tensor operations:
    // note: add new entries at the end of the enum. reorder (if needed) upon major version bumps [TAG_QUANT_TENSOR_VERSION_MAJOR_UPDATE]
    enum quant_tensor_op {
        QUANT_TENSOR_OP_NONE = 0,

        QUANT_TENSOR_OP_DUP,
        QUANT_TENSOR_OP_ADD,
        QUANT_TENSOR_OP_ADD_ID,
        QUANT_TENSOR_OP_ACC,
        QUANT_TENSOR_OP_SUB,
        QUANT_TENSOR_OP_MUL,
        QUANT_TENSOR_OP_DIV,
        QUANT_TENSOR_OP_SQR,
        QUANT_TENSOR_OP_SQRT,
        QUANT_TENSOR_OP_LOG,
        QUANT_TENSOR_OP_SIN,
        QUANT_TENSOR_OP_COS,
        QUANT_TENSOR_OP_SUM,
        QUANT_TENSOR_OP_SUM_ROWS,
        QUANT_TENSOR_OP_CUMSUM,
        QUANT_TENSOR_OP_MEAN,
        QUANT_TENSOR_OP_ARGMAX,
        QUANT_TENSOR_OP_COUNT_EQUAL,
        QUANT_TENSOR_OP_REPEAT,
        QUANT_TENSOR_OP_REPEAT_BACK,
        QUANT_TENSOR_OP_CONCAT,
        QUANT_TENSOR_OP_SILU_BACK,
        QUANT_TENSOR_OP_NORM, // normalize
        QUANT_TENSOR_OP_RMS_NORM,
        QUANT_TENSOR_OP_RMS_NORM_BACK,
        QUANT_TENSOR_OP_GROUP_NORM,
        QUANT_TENSOR_OP_L2_NORM,

        QUANT_TENSOR_OP_MUL_MAT,
        QUANT_TENSOR_OP_MUL_MAT_ID,
        QUANT_TENSOR_OP_OUT_PROD,

        QUANT_TENSOR_OP_SCALE,
        QUANT_TENSOR_OP_SET,
        QUANT_TENSOR_OP_CPY,
        QUANT_TENSOR_OP_CONT,
        QUANT_TENSOR_OP_RESHAPE,
        QUANT_TENSOR_OP_VIEW,
        QUANT_TENSOR_OP_PERMUTE,
        QUANT_TENSOR_OP_TRANSPOSE,
        QUANT_TENSOR_OP_GET_ROWS,
        QUANT_TENSOR_OP_GET_ROWS_BACK,
        QUANT_TENSOR_OP_SET_ROWS,
        QUANT_TENSOR_OP_DIAG,
        QUANT_TENSOR_OP_SOFT_MAX,
        QUANT_TENSOR_OP_SOFT_MAX_BACK,
        QUANT_TENSOR_OP_ROPE,
        QUANT_TENSOR_OP_ROPE_BACK,
        QUANT_TENSOR_OP_CLAMP,
        QUANT_TENSOR_OP_CONV_TRANSPOSE_1D,
        QUANT_TENSOR_OP_IM2COL,
        QUANT_TENSOR_OP_IM2COL_BACK,
        QUANT_TENSOR_OP_IM2COL_3D,
        QUANT_TENSOR_OP_COL2IM_1D,
        QUANT_TENSOR_OP_CONV_2D,
        QUANT_TENSOR_OP_CONV_3D,
        QUANT_TENSOR_OP_CONV_2D_DW,
        QUANT_TENSOR_OP_CONV_TRANSPOSE_2D,
        QUANT_TENSOR_OP_POOL_1D,
        QUANT_TENSOR_OP_POOL_2D,
        QUANT_TENSOR_OP_POOL_2D_BACK,
        QUANT_TENSOR_OP_UPSCALE,
        QUANT_TENSOR_OP_PAD,
        QUANT_TENSOR_OP_PAD_REFLECT_1D,
        QUANT_TENSOR_OP_ROLL,
        QUANT_TENSOR_OP_ARANGE,
        QUANT_TENSOR_OP_TIMESTEP_EMBEDDING,
        QUANT_TENSOR_OP_ARGSORT,
        QUANT_TENSOR_OP_TOP_K,
        QUANT_TENSOR_OP_LEAKY_RELU,
        QUANT_TENSOR_OP_TRI,
        QUANT_TENSOR_OP_FILL,

        QUANT_TENSOR_OP_FLASH_ATTN_EXT,
        QUANT_TENSOR_OP_FLASH_ATTN_BACK,
        QUANT_TENSOR_OP_SSM_CONV,
        QUANT_TENSOR_OP_SSM_SCAN,
        QUANT_TENSOR_OP_WIN_PART,
        QUANT_TENSOR_OP_WIN_UNPART,
        QUANT_TENSOR_OP_GET_REL_POS,
        QUANT_TENSOR_OP_ADD_REL_POS,
        QUANT_TENSOR_OP_RWKV_WKV6,
        QUANT_TENSOR_OP_GATED_LINEAR_ATTN,
        QUANT_TENSOR_OP_RWKV_WKV7,
        QUANT_TENSOR_OP_SOLVE_TRI,
        QUANT_TENSOR_OP_GATED_DELTA_NET,
        QUANT_TENSOR_OP_LIGHTNING_INDEXER,
        QUANT_TENSOR_OP_DSV4_HC_COMB,
        QUANT_TENSOR_OP_DSV4_HC_PRE,
        QUANT_TENSOR_OP_DSV4_HC_POST,
        QUANT_TENSOR_OP_TOP_K_MASK,

        QUANT_TENSOR_OP_UNARY,

        QUANT_TENSOR_OP_MAP_CUSTOM1,
        QUANT_TENSOR_OP_MAP_CUSTOM2,
        QUANT_TENSOR_OP_MAP_CUSTOM3,

        QUANT_TENSOR_OP_CUSTOM,

        QUANT_TENSOR_OP_CROSS_ENTROPY_LOSS,
        QUANT_TENSOR_OP_CROSS_ENTROPY_LOSS_BACK,
        QUANT_TENSOR_OP_OPT_STEP_ADAMW,
        QUANT_TENSOR_OP_OPT_STEP_SGD,

        QUANT_TENSOR_OP_GLU,

        QUANT_TENSOR_OP_SLEEP,

        QUANT_TENSOR_OP_SIGMOID_BACK,

        QUANT_TENSOR_OP_COUNT,
    };

    enum quant_tensor_unary_op {
        QUANT_TENSOR_UNARY_OP_ABS,
        QUANT_TENSOR_UNARY_OP_SGN,
        QUANT_TENSOR_UNARY_OP_NEG,
        QUANT_TENSOR_UNARY_OP_STEP,
        QUANT_TENSOR_UNARY_OP_TANH,
        QUANT_TENSOR_UNARY_OP_ELU,
        QUANT_TENSOR_UNARY_OP_RELU,
        QUANT_TENSOR_UNARY_OP_SIGMOID,
        QUANT_TENSOR_UNARY_OP_GELU,
        QUANT_TENSOR_UNARY_OP_GELU_QUICK,
        QUANT_TENSOR_UNARY_OP_SILU,
        QUANT_TENSOR_UNARY_OP_HARDSWISH,
        QUANT_TENSOR_UNARY_OP_HARDSIGMOID,
        QUANT_TENSOR_UNARY_OP_EXP,
        QUANT_TENSOR_UNARY_OP_EXPM1,
        QUANT_TENSOR_UNARY_OP_SOFTPLUS,
        QUANT_TENSOR_UNARY_OP_GELU_ERF,
        QUANT_TENSOR_UNARY_OP_XIELU,
        QUANT_TENSOR_UNARY_OP_FLOOR,
        QUANT_TENSOR_UNARY_OP_CEIL,
        QUANT_TENSOR_UNARY_OP_ROUND,
        QUANT_TENSOR_UNARY_OP_TRUNC,

        QUANT_TENSOR_UNARY_OP_COUNT,
    };

    enum quant_tensor_glu_op {
        QUANT_TENSOR_GLU_OP_REGLU,
        QUANT_TENSOR_GLU_OP_GEGLU,
        QUANT_TENSOR_GLU_OP_SWIGLU,
        QUANT_TENSOR_GLU_OP_SWIGLU_OAI,
        QUANT_TENSOR_GLU_OP_GEGLU_ERF,
        QUANT_TENSOR_GLU_OP_GEGLU_QUICK,
        QUANT_TENSOR_GLU_OP_SWIGLU_CLAMP,

        QUANT_TENSOR_GLU_OP_COUNT,
    };

    enum quant_tensor_object_type {
        QUANT_TENSOR_OBJECT_TYPE_TENSOR,
        QUANT_TENSOR_OBJECT_TYPE_GRAPH,
        QUANT_TENSOR_OBJECT_TYPE_WORK_BUFFER
    };

    enum quant_tensor_log_level {
        QUANT_TENSOR_LOG_LEVEL_NONE  = 0,
        QUANT_TENSOR_LOG_LEVEL_DEBUG = 1,
        QUANT_TENSOR_LOG_LEVEL_INFO  = 2,
        QUANT_TENSOR_LOG_LEVEL_WARN  = 3,
        QUANT_TENSOR_LOG_LEVEL_ERROR = 4,
        QUANT_TENSOR_LOG_LEVEL_CONT  = 5, // continue previous log
    };

    // this tensor...
    enum quant_tensor_tensor_flag {
        QUANT_TENSOR_TENSOR_FLAG_INPUT   =  1, // ...is an input for the QUANT_TENSOR compute graph
        QUANT_TENSOR_TENSOR_FLAG_OUTPUT  =  2, // ...is an output for the QUANT_TENSOR compute graph
        QUANT_TENSOR_TENSOR_FLAG_PARAM   =  4, // ...contains trainable parameters
        QUANT_TENSOR_TENSOR_FLAG_LOSS    =  8, // ...defines loss for numerical optimization (multiple loss tensors add up)
        QUANT_TENSOR_TENSOR_FLAG_COMPUTE = 16, // ...must be computed
    };

    enum quant_tensor_tri_type {
        QUANT_TENSOR_TRI_TYPE_UPPER_DIAG = 0,
        QUANT_TENSOR_TRI_TYPE_UPPER      = 1,
        QUANT_TENSOR_TRI_TYPE_LOWER_DIAG = 2,
        QUANT_TENSOR_TRI_TYPE_LOWER      = 3,
    };

    struct quant_tensor_init_params {
        // memory pool
        size_t mem_size;   // bytes
        void * mem_buffer; // if NULL, memory will be allocated internally
        bool   no_alloc;   // don't allocate memory for the tensor data
    };

    // n-dimensional tensor
    struct quant_tensor_tensor {
        enum quant_tensor_type type;

        struct quant_tensor_backend_buffer * buffer;

        int64_t ne[QUANT_TENSOR_MAX_DIMS]; // number of elements
        size_t  nb[QUANT_TENSOR_MAX_DIMS]; // stride in bytes:
                                   // nb[0] = quant_tensor_type_size(type)
                                   // nb[1] = nb[0]   * (ne[0] / quant_tensor_blck_size(type)) + padding
                                   // nb[i] = nb[i-1] * ne[i-1]

        // compute data
        enum quant_tensor_op op;

        // op params - allocated as int32_t for alignment
        int32_t op_params[QUANT_TENSOR_MAX_OP_PARAMS / sizeof(int32_t)];

        int32_t flags;

        struct quant_tensor_tensor * src[QUANT_TENSOR_MAX_SRC];

        // source tensor and offset for views
        struct quant_tensor_tensor * view_src;
        size_t               view_offs;

        void * data;

        char name[QUANT_TENSOR_MAX_NAME];

        void * extra; // extra things e.g. for cuda-backend.cu

        char padding[8];
    };

    static const size_t QUANT_TENSOR_TENSOR_SIZE = sizeof(struct quant_tensor_tensor);

    typedef struct quant_tensor_tensor * quant_tensor_tensor_t;

    // Abort callback
    // If not NULL, called before quant_tensor computation
    // If it returns true, the computation is aborted
    typedef bool (*quant_tensor_abort_callback)(void * data);


    //
    // GUID
    //

    // GUID types
    typedef uint8_t quant_tensor_guid[16];
    typedef quant_tensor_guid * quant_tensor_guid_t;

    QUANT_TENSOR_API bool quant_tensor_guid_matches(quant_tensor_guid_t guid_a, quant_tensor_guid_t guid_b);

    // misc

    QUANT_TENSOR_API const char * quant_tensor_version(void);
    QUANT_TENSOR_API const char * quant_tensor_commit(void);

    QUANT_TENSOR_API void    quant_tensor_time_init(void); // call this once at the beginning of the program
    QUANT_TENSOR_API int64_t quant_tensor_time_ms(void);
    QUANT_TENSOR_API int64_t quant_tensor_time_us(void);
    QUANT_TENSOR_API int64_t quant_tensor_cycles(void);
    QUANT_TENSOR_API int64_t quant_tensor_cycles_per_ms(void);

    // accepts a UTF-8 path, even on Windows
    QUANT_TENSOR_API FILE *  quant_tensor_fopen(const char * fname, const char * mode);

    QUANT_TENSOR_API void    quant_tensor_print_object (const struct quant_tensor_object * obj);
    QUANT_TENSOR_API void    quant_tensor_print_objects(const struct quant_tensor_context * ctx);

    QUANT_TENSOR_API int64_t quant_tensor_nelements (const struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API int64_t quant_tensor_nrows     (const struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API size_t  quant_tensor_nbytes    (const struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API size_t  quant_tensor_nbytes_pad(const struct quant_tensor_tensor * tensor); // same as quant_tensor_nbytes() but padded to QUANT_TENSOR_MEM_ALIGN

    QUANT_TENSOR_API int64_t quant_tensor_blck_size(enum quant_tensor_type type);
    QUANT_TENSOR_API size_t  quant_tensor_type_size(enum quant_tensor_type type);             // size in bytes for all elements in a block
    QUANT_TENSOR_API size_t  quant_tensor_row_size (enum quant_tensor_type type, int64_t ne); // size in bytes for all elements in a row

    QUANT_TENSOR_API const char * quant_tensor_type_name(enum quant_tensor_type type);
    QUANT_TENSOR_API const char * quant_tensor_op_name  (enum quant_tensor_op   op);
    QUANT_TENSOR_API const char * quant_tensor_op_symbol(enum quant_tensor_op   op);

    QUANT_TENSOR_API const char * quant_tensor_unary_op_name(enum quant_tensor_unary_op op);
    QUANT_TENSOR_API const char * quant_tensor_glu_op_name(enum quant_tensor_glu_op op);
    QUANT_TENSOR_API const char * quant_tensor_op_desc(const struct quant_tensor_tensor * t); // unary or op name

    QUANT_TENSOR_API size_t  quant_tensor_element_size(const struct quant_tensor_tensor * tensor);

    QUANT_TENSOR_API bool    quant_tensor_is_quantized(enum quant_tensor_type type);
    QUANT_TENSOR_API bool    quant_tensor_needs_scale(enum quant_tensor_type type);

    // QT-TRACKED-REFACTOR: temporary until model loading of quant_tensor examples is refactored
    QUANT_TENSOR_API enum quant_tensor_type quant_tensor_ftype_to_quant_tensor_type(enum quant_tensor_ftype ftype);

    QUANT_TENSOR_API bool quant_tensor_is_transposed(const struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API bool quant_tensor_is_permuted  (const struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API bool quant_tensor_is_empty     (const struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API bool quant_tensor_is_view      (const struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API bool quant_tensor_is_scalar    (const struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API bool quant_tensor_is_vector    (const struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API bool quant_tensor_is_matrix    (const struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API bool quant_tensor_is_3d        (const struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API int  quant_tensor_n_dims       (const struct quant_tensor_tensor * tensor); // returns 1 for scalars

    // returns whether the tensor elements can be iterated over with a flattened index (no gaps, no permutation)
    QUANT_TENSOR_API bool quant_tensor_is_contiguous  (const struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API bool quant_tensor_is_contiguous_0(const struct quant_tensor_tensor * tensor); // same as quant_tensor_is_contiguous()
    QUANT_TENSOR_API bool quant_tensor_is_contiguous_1(const struct quant_tensor_tensor * tensor); // contiguous for dims >= 1
    QUANT_TENSOR_API bool quant_tensor_is_contiguous_2(const struct quant_tensor_tensor * tensor); // contiguous for dims >= 2

    QUANT_TENSOR_API bool quant_tensor_is_contiguous_to_1(const struct quant_tensor_tensor * tensor); // contiguous for dims < 1
    QUANT_TENSOR_API bool quant_tensor_is_contiguous_to_2(const struct quant_tensor_tensor * tensor); // contiguous for dims < 2
    QUANT_TENSOR_API bool quant_tensor_is_contiguous_to_3(const struct quant_tensor_tensor * tensor); // contiguous for dims < 3

    // returns whether the tensor elements are allocated as one contiguous block of memory (no gaps, but permutation ok)
    QUANT_TENSOR_API bool quant_tensor_is_contiguously_allocated(const struct quant_tensor_tensor * tensor);

    // true for tensor that is stored in memory as CxWxHxN and has been permuted to WxHxCxN
    QUANT_TENSOR_API bool quant_tensor_is_contiguous_channels(const struct quant_tensor_tensor * tensor);

    // true if the elements in dimension 0 are contiguous, or there is just 1 block of elements
    QUANT_TENSOR_API bool quant_tensor_is_contiguous_rows(const struct quant_tensor_tensor * tensor);

    QUANT_TENSOR_API bool quant_tensor_are_same_shape (const struct quant_tensor_tensor * t0, const struct quant_tensor_tensor * t1);
    QUANT_TENSOR_API bool quant_tensor_are_same_stride(const struct quant_tensor_tensor * t0, const struct quant_tensor_tensor * t1);

    QUANT_TENSOR_API bool quant_tensor_can_repeat(const struct quant_tensor_tensor * t0, const struct quant_tensor_tensor * t1);

    // use this to compute the memory overhead of a tensor
    QUANT_TENSOR_API size_t quant_tensor_tensor_overhead(void);

    QUANT_TENSOR_API bool quant_tensor_validate_row_data(enum quant_tensor_type type, const void * data, size_t nbytes);

    // main

    QUANT_TENSOR_API struct quant_tensor_context * quant_tensor_init (struct quant_tensor_init_params params);
    QUANT_TENSOR_API void                  quant_tensor_reset(struct quant_tensor_context * ctx);
    QUANT_TENSOR_API void                  quant_tensor_free (struct quant_tensor_context * ctx);

    QUANT_TENSOR_API size_t  quant_tensor_used_mem(const struct quant_tensor_context * ctx);

    QUANT_TENSOR_API bool    quant_tensor_get_no_alloc(struct quant_tensor_context * ctx);
    QUANT_TENSOR_API void    quant_tensor_set_no_alloc(struct quant_tensor_context * ctx, bool no_alloc);

    QUANT_TENSOR_API void *  quant_tensor_get_mem_buffer     (const struct quant_tensor_context * ctx);
    QUANT_TENSOR_API size_t  quant_tensor_get_mem_size       (const struct quant_tensor_context * ctx);
    QUANT_TENSOR_API size_t  quant_tensor_get_max_tensor_size(const struct quant_tensor_context * ctx);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_new_tensor(
            struct quant_tensor_context * ctx,
            enum   quant_tensor_type type,
            int    n_dims,
            const int64_t *ne);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_new_tensor_1d(
            struct quant_tensor_context * ctx,
            enum   quant_tensor_type type,
            int64_t ne0);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_new_tensor_2d(
            struct quant_tensor_context * ctx,
            enum   quant_tensor_type type,
            int64_t ne0,
            int64_t ne1);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_new_tensor_3d(
            struct quant_tensor_context * ctx,
            enum   quant_tensor_type type,
            int64_t ne0,
            int64_t ne1,
            int64_t ne2);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_new_tensor_4d(
            struct quant_tensor_context * ctx,
            enum   quant_tensor_type type,
            int64_t ne0,
            int64_t ne1,
            int64_t ne2,
            int64_t ne3);

    QUANT_TENSOR_API void * quant_tensor_new_buffer(struct quant_tensor_context * ctx, size_t nbytes);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_dup_tensor (struct quant_tensor_context * ctx, const struct quant_tensor_tensor * src);
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_view_tensor(struct quant_tensor_context * ctx, struct quant_tensor_tensor * src);

    // Context tensor enumeration and lookup
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_get_first_tensor(const struct quant_tensor_context * ctx);
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_get_next_tensor (const struct quant_tensor_context * ctx, struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_get_tensor(struct quant_tensor_context * ctx, const char * name);

    // Converts a flat index into coordinates
    QUANT_TENSOR_API void quant_tensor_unravel_index(const struct quant_tensor_tensor * tensor, int64_t i, int64_t * i0, int64_t * i1, int64_t * i2, int64_t * i3);

    QUANT_TENSOR_API enum quant_tensor_unary_op quant_tensor_get_unary_op(const struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API enum quant_tensor_glu_op quant_tensor_get_glu_op(const struct quant_tensor_tensor * tensor);

    QUANT_TENSOR_API void *  quant_tensor_get_data    (const struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API float * quant_tensor_get_data_f32(const struct quant_tensor_tensor * tensor);

    QUANT_TENSOR_API const char *         quant_tensor_get_name   (const struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_set_name   (      struct quant_tensor_tensor * tensor, const char * name);
    QUANT_TENSOR_ATTRIBUTE_FORMAT(2, 3)
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_format_name(      struct quant_tensor_tensor * tensor, const char * fmt, ...);

    // Tensor flags
    QUANT_TENSOR_API void quant_tensor_set_input(struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API void quant_tensor_set_output(struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API void quant_tensor_set_param(struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API void quant_tensor_set_loss(struct quant_tensor_tensor * tensor);

    //
    // operations on tensors with backpropagation
    //

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_dup(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    // in-place, returns view(a)
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_dup_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_add(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_add_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_add_cast(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            enum   quant_tensor_type      type);

    // dst[i0, i1, i2] = a[i0, i1, i2] + b[i0, ids[i1, i2]]
    // an id of -1 adds nothing: dst[i0, i1, i2] = a[i0, i1, i2]
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_add_id(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            struct quant_tensor_tensor  * ids);

    // dst = a
    // view(dst, nb1, nb2, nb3, offset) += b
    // return dst
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_acc(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            size_t                nb1,
            size_t                nb2,
            size_t                nb3,
            size_t                offset);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_acc_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            size_t                nb1,
            size_t                nb2,
            size_t                nb3,
            size_t                offset);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_sub(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_sub_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_mul(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_mul_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_div(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_div_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_sqr(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_sqr_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_sqrt(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_sqrt_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_log(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_log_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_expm1(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_expm1_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_softplus(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_softplus_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_sin(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_sin_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_cos(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_cos_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    // return scalar
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_sum(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    // sums along rows, with input shape [a,b,c,d] return shape [1,b,c,d]
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_sum_rows(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_cumsum(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a);

    // mean along rows
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_mean(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    // argmax along rows
    // note: on ties the returned index is implementation-dependent
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_argmax(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    // count number of equal elements in a and b
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_count_equal(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    // if a is the same shape as b, and a is not parameter, return a
    // otherwise, return a new tensor: repeat(a) to fit in b
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_repeat(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    // repeat a to the specified shape
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_repeat_4d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
                       int64_t    ne0,
                       int64_t    ne1,
                       int64_t    ne2,
                       int64_t    ne3);

    // sums repetitions in a into shape of b
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_repeat_back(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b); // sum up values that are adjacent in dims > 0 instead of repeated with same stride

    // concat a and b along dim
    // used in stable-diffusion
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_concat(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            int                   dim);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_abs(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_abs_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_sgn(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_sgn_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_neg(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_neg_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_step(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_step_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_tanh(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_tanh_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_elu(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_elu_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_relu(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_leaky_relu(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a, float negative_slope, bool inplace);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_relu_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_sigmoid(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_sigmoid_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_gelu(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_gelu_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    // GELU using erf (error function) when possible
    // some backends may fallback to approximation based on Abramowitz and Stegun formula
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_gelu_erf(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_gelu_erf_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_gelu_quick(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_gelu_quick_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_silu(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_silu_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    // a - dy
    // b - x
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_silu_back(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    // a - dy
    // b - x
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_sigmoid_back(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    // hardswish(x) = x * relu6(x + 3) / 6
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_hardswish(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    // hardsigmoid(x) = relu6(x + 3) / 6
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_hardsigmoid(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_exp(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_exp_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_floor(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_floor_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_ceil(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_ceil_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_round(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_round_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

     /**
     * Truncates the fractional part of each element in the tensor (towards zero).
     * For example: trunc(3.7) = 3.0, trunc(-2.9) = -2.0
     * Similar to std::trunc in C/C++.
     */

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_trunc(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_trunc_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);



    // xIELU activation function
    // x = x * (c_a(alpha_n) + c_b(alpha_p, beta) * sigmoid(beta * x)) + eps * (x > 0)
    // where c_a = softplus and c_b(a, b) = softplus(a) + b are constraining functions
    // that constrain the positive and negative source alpha values respectively
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_xielu(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            float alpha_n,
            float alpha_p,
            float beta,
            float eps);

    // gated linear unit ops
    // A: n columns, r rows,
    // result is n / 2 columns, r rows,
    // expects gate in second half of row, unless swapped is true
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_glu(
            struct quant_tensor_context * ctx,
             struct quant_tensor_tensor * a,
             enum quant_tensor_glu_op     op,
             bool                 swapped);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_reglu(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_reglu_swapped(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_geglu(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_geglu_swapped(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_swiglu(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_swiglu_swapped(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_geglu_erf(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_geglu_erf_swapped(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_geglu_quick(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_geglu_quick_swapped(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    // A: n columns, r rows,
    // B: n columns, r rows,
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_glu_split(
            struct quant_tensor_context * ctx,
             struct quant_tensor_tensor * a,
             struct quant_tensor_tensor * b,
             enum quant_tensor_glu_op     op);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_reglu_split(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_geglu_split(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_swiglu_split(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_geglu_erf_split(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_geglu_quick_split(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_swiglu_oai(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            float                 alpha,
            float                 limit);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_swiglu_clamp(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            float                 limit);

    // normalize along rows
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_norm(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            float                 eps);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_norm_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            float                 eps);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_rms_norm(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            float                 eps);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_rms_norm_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            float                 eps);

    // group normalize along ne0*ne1*n_groups
    // used in stable-diffusion
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_group_norm(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int                   n_groups,
            float                 eps);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_group_norm_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int                   n_groups,
            float                 eps);

    // l2 normalize along rows
    // used in rwkv v7
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_l2_norm(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            float                 eps);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_l2_norm_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            float                 eps);

    // a - x
    // b - dy
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_rms_norm_back(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            float                 eps);

    // [TAG_QUANT_TENSOR_PREC]
    // set the minimum required accumulator type for the implementation to use during the compute
    // for example:
    //  - QUANT_TENSOR_PREC_F32  - requires accumulation of the results in F32
    //  - QUANT_TENSOR_PREC_BF16 - can accumulate the results in BF16, F32
    //  - QUANT_TENSOR_PREC_F16  - can accumulate the results in F16, F32
    //  - QUANT_TENSOR_PREC_Q8   - not allowed
    //  - QUANT_TENSOR_PREC_Q4   - not allowed
    //
    // return false on faliure
    QUANT_TENSOR_API bool quant_tensor_prec_set_acc(
            struct quant_tensor_tensor * a,
            enum quant_tensor_prec       prec);

    // [TAG_QUANT_TENSOR_PREC]
    // set the smallest rank that the implementation can use to internally convert the src[idx] data to
    // ranks in decreasing order:
    //  - QUANT_TENSOR_PREC_F32  - QUANT_TENSOR_TYPE_F32
    //  - QUANT_TENSOR_PREC_BF16 - QUANT_TENSOR_TYPE_BF16
    //  - QUANT_TENSOR_PREC_F16  - QUANT_TENSOR_TYPE_F16,
    //  - QUANT_TENSOR_PREC_Q8   - QUANT_TENSOR_TYPE_Q8_0, QUANT_TENSOR_TYPE_Q8_1, QUANT_TENSOR_TYPE_Q8_K, etc.
    //  - QUANT_TENSOR_PREC_Q4   - QUANT_TENSOR_TYPE_Q4_0, QUANT_TENSOR_TYPE_Q4_1, QUANT_TENSOR_TYPE_Q4_K, QUANT_TENSOR_TYPE_NVFP4, QUANT_TENSOR_TYPE_MXFP4, etc.
    //
    // for example:
    //   - quant_tensor_prec_set_src(a, QUANT_TENSOR_PREC_Q8, 1):
    //     - allows the implementation to quantize F32, BF16, F16 data of src[1] down to QUANT_TENSOR_TYPE_Q8_0
    //     - cannot quantize it down to QUANT_TENSOR_TYPE_Q4_0 or QUANT_TENSOR_TYPE_NVFP4
    //   - quant_tensor_prec_set_src(a, QUANT_TENSOR_PREC_Q4, 1):
    //     - allows the implementation to quantize F32, BF16, F16 data of src[1] down to 4-bit datatypes such as QUANT_TENSOR_TYPE_Q4_K, QUANT_TENSOR_TYPE_NVFP4 etc.
    //
    // return false on faliure
    QUANT_TENSOR_API bool quant_tensor_prec_set_src(
            struct quant_tensor_tensor * a,
            enum quant_tensor_prec       prec,
            int                  idx);

    // [TAG_QUANT_TENSOR_PREC]
    // get the accumulator / src[idx] precision set by the functions above
    // return QUANT_TENSOR_PREC_UNDEFINED when the op does not carry the requested precision
    QUANT_TENSOR_API enum quant_tensor_prec quant_tensor_prec_get_acc(
            const struct quant_tensor_tensor * a);

    QUANT_TENSOR_API enum quant_tensor_prec quant_tensor_prec_get_src(
            const struct quant_tensor_tensor * a,
            int                        idx);

    // A: k columns, n rows => [ne03, ne02, n, k]
    // B: k columns, m rows  (i.e. we transpose it internally) => [ne03 * x, ne02 * y, m, k]
    // result is n columns, m rows => [ne03 * x, ne02 * y, m, n]
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_mul_mat(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    // matrix multiplication with optional quantization scales
    // scale_a is F32, either a scalar or one value per output channel.
    // scale_b is an optional F32 scalar, the quantization scale of b.
    // Divide b by the scale before quantization, then multiply the matmul result by the scale.
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_mul_mat_ext(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            struct quant_tensor_tensor  * scale_a,
            struct quant_tensor_tensor  * scale_b);

    // change the hint of a matrix multiplication
    QUANT_TENSOR_API void quant_tensor_mul_mat_set_hint(
            struct quant_tensor_tensor * a,
            enum quant_tensor_op_hint    hint);

    // indirect matrix multiplication
    // an id of -1 skips the slot and zeroes the matching row of the result
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_mul_mat_id(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * as,
            struct quant_tensor_tensor  * b,
            struct quant_tensor_tensor  * ids);

    // indirect matrix multiplication with optional quantization scales
    // scale_as: F32, [1], [n_as] or [n_out, n_as], selected by ids
    // scale_b:  F32, [1] or [n_as], selected by ids
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_mul_mat_id_ext(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * as,
            struct quant_tensor_tensor  * b,
            struct quant_tensor_tensor  * ids,
            struct quant_tensor_tensor  * scale_as,
            struct quant_tensor_tensor  * scale_b);

    // A: m columns, n rows,
    // B: p columns, n rows,
    // result is m columns, p rows
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_out_prod(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    //
    // operations on tensors without backpropagation
    //

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_scale(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            float                 s);

    // in-place, returns view(a)
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_scale_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            float                 s);

    // x = s * a + b
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_scale_bias(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        float                 s,
        float                 b);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_scale_bias_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        float                 s,
        float                 b);

    // b -> view(a,offset,nb1,nb2,3), return modified a
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_set(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            size_t                nb1,
            size_t                nb2,
            size_t                nb3,
            size_t                offset); // in bytes

    // b -> view(a,offset,nb1,nb2,3), return view(a)
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_set_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            size_t                nb1,
            size_t                nb2,
            size_t                nb3,
            size_t                offset); // in bytes

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_set_1d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            size_t                offset); // in bytes

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_set_1d_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            size_t                offset); // in bytes

    // b -> view(a,offset,nb1,nb2,3), return modified a
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_set_2d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            size_t                nb1,
            size_t                offset); // in bytes

    // b -> view(a,offset,nb1,nb2,3), return view(a)
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_set_2d_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            size_t                nb1,
            size_t                offset); // in bytes

    // a -> b, return view(b)
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_cpy(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    // note: casting from f32 to i32 will discard the fractional part
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_cast(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            enum   quant_tensor_type      type);

    // make contiguous
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_cont(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    // make contiguous, with new shape
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_cont_1d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int64_t               ne0);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_cont_2d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int64_t               ne0,
            int64_t               ne1);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_cont_3d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_cont_4d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3);

    // return view(a), b specifies the new shape
    // QT-TRACKED: when we start computing gradient, make a copy instead of view
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_reshape(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    // return view(a)
    // QT-TRACKED: when we start computing gradient, make a copy instead of view
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_reshape_1d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int64_t               ne0);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_reshape_2d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int64_t               ne0,
            int64_t               ne1);

    // return view(a)
    // QT-TRACKED: when we start computing gradient, make a copy instead of view
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_reshape_3d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_reshape_4d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3);

    // offset in bytes
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_view_1d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int64_t               ne0,
            size_t                offset);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_view_2d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            size_t                nb1, // row stride in bytes
            size_t                offset);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_view_3d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            size_t                nb1, // row   stride in bytes
            size_t                nb2, // slice stride in bytes
            size_t                offset);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_view_4d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3,
            size_t                nb1, // row   stride in bytes
            size_t                nb2, // slice stride in bytes
            size_t                nb3,
            size_t                offset);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_permute(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int                   axis0,
            int                   axis1,
            int                   axis2,
            int                   axis3);

    // alias for quant_tensor_permute(ctx, a, 1, 0, 2, 3)
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_transpose(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    // supports 4D a:
    // a     [n_embd, ne1, ne2, ne3]
    // b I32 [n_rows, ne2, ne3, 1]
    //
    // return [n_embd, n_rows, ne2, ne3]
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_get_rows(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,  // data
            struct quant_tensor_tensor  * b); // row indices

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_get_rows_back(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,  // gradients of quant_tensor_get_rows result
            struct quant_tensor_tensor  * b,  // row indices
            struct quant_tensor_tensor  * c); // data for quant_tensor_get_rows, only used for its shape

    // a TD  [n_embd, ne1,    ne2,    ne3]
    // b TS  [n_embd, n_rows, ne02,   ne03] | ne02 == ne2, ne03 == ne3
    // c I64 [n_rows, ne11,   ne12,   1]    | c[i] in [0, ne1)
    //
    // undefined behavior if destination rows overlap
    //
    // broadcast:
    //   ne2 % ne11 == 0
    //   ne3 % ne12 == 0
    //
    // return view(a)
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_set_rows(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,  // destination
            struct quant_tensor_tensor  * b,  // source
            struct quant_tensor_tensor  * c); // row indices

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_diag(
        struct quant_tensor_context     * ctx,
        struct quant_tensor_tensor      * a);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_clamp(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            float                 min,
            float                 max);

    // in-place, returns view(a)
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_clamp_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            float                 min,
            float                 max);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_soft_max(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    // in-place, returns view(a)
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_soft_max_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a);

    // a    [ne0, ne01, ne02, ne03]
    // mask [ne0, ne11, ne12, ne13] | ne11 >= ne01, F16 or F32, optional
    //
    // broadcast:
    //   ne02 % ne12 == 0
    //   ne03 % ne13 == 0
    //
    // fused soft_max(a*scale + mask*(ALiBi slope))
    // max_bias = 0.0f for no ALiBi
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_soft_max_ext(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * mask,
            float                 scale,
            float                 max_bias);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_soft_max_ext_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * mask,
            float                 scale,
            float                 max_bias);

    QUANT_TENSOR_API void quant_tensor_soft_max_add_sinks(
            struct quant_tensor_tensor * a,
            struct quant_tensor_tensor * sinks);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_soft_max_ext_back(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            float                 scale,
            float                 max_bias);

    // in-place, returns view(a)
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_soft_max_ext_back_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            float                 scale,
            float                 max_bias);

    // rotary position embedding
    // if (mode & 1) - skip n_past elements (NOT SUPPORTED)
    // if (mode & QUANT_TENSOR_ROPE_TYPE_NEOX) - GPT-NeoX style
    //
    // b is an int32 vector with size a->ne[2], it contains the positions
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_rope(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            int                   n_dims,
            int                   mode);

    // in-place, returns view(a)
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_rope_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            int                   n_dims,
            int                   mode);

    // RoPE operations with extended options
    // a is the input tensor to apply RoPE to, shape [n_embd, n_head, n_token]
    // b is an int32 vector with size n_token
    // c is freq factors (e.g. phi3-128k), (optional)
    // mode can be QUANT_TENSOR_ROPE_TYPE_NORMAL or NEOX; for MROPE and VISION mode, use quant_tensor_rope_multi
    //
    // pseudo-code for computing theta:
    //   for i in [0, n_dims/2):
    //     theta[i] = b[i] * powf(freq_base, -2.0 * i / n_dims);
    //     theta[i] = theta[i] / c[i];  # if c is provided, divide theta by c
    //     theta[i] = rope_yarn(theta[i], ...);  # note: theta = theta * freq_scale is applied here
    //
    // other params are used by YaRN RoPE scaling, these default values will disable YaRN:
    //   freq_scale  = 1.0f
    //   ext_factor  = 0.0f
    //   attn_factor = 1.0f
    //   beta_fast   = 0.0f
    //   beta_slow   = 0.0f
    //
    // example:
    //   (marking: c = cos, s = sin, 0 = unrotated)
    //   given a single head with size = 8 --> [00000000]
    //   QUANT_TENSOR_ROPE_TYPE_NORMAL  n_dims = 4 --> [cscs0000]
    //   QUANT_TENSOR_ROPE_TYPE_NORMAL  n_dims = 8 --> [cscscscs]
    //   QUANT_TENSOR_ROPE_TYPE_NEOX    n_dims = 4 --> [ccss0000]
    //   QUANT_TENSOR_ROPE_TYPE_NEOX    n_dims = 8 --> [ccccssss]
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_rope_ext(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            struct quant_tensor_tensor  * c,
            int                   n_dims,
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    // multi-dimensional RoPE, for Qwen-VL and similar vision models
    // mode can be either VISION, MROPE, IMROPE, cannot be combined with NORMAL or NEOX
    // sections specify how many dimensions to rotate in each section:
    //   section length is equivalent to number of cos/sin pairs, NOT the number of dims
    //   (i.e. sum of 4 sections are expected to be n_dims/2)
    //   last sections can be 0, means ignored
    // all other options are identical to quant_tensor_rope_ext
    //
    // important note:
    //   - NEOX ordering is automatically applied and cannot be disabled for MROPE and VISION
    //     if you need normal ordering, there are 2 methods:
    //     (1) split the tensor manually using quant_tensor_view
    //     (2) permute the weight upon conversion
    //   - for VISION, n_dims must be head_size/2
    //
    // example M-RoPE:
    //  given sections = [t=4, y=2, x=2, 0]
    //  given a single head with size = 18 --> [000000000000000000]
    //  QUANT_TENSOR_ROPE_TYPE_MROPE   n_dims = 16 --> [ttttyyxxttttyyxx00] (cos/sin are applied in NEOX ordering)
    //  QUANT_TENSOR_ROPE_TYPE_IMROPE  n_dims = 16 --> [ttyxttyxttyxttyx00] (interleaved M-RoPE, still NEOX ordering)
    //  note: the theta for each dim is computed the same way as quant_tensor_rope_ext, no matter the section
    //        in other words, idx used for theta: [0123456789... until n_dims/2], not reset for each section
    //
    // example vision RoPE:
    //  given sections = [y=4, x=4, 0, 0] (last 2 sections are ignored)
    //  given a single head with size = 8 --> [00000000]
    //  QUANT_TENSOR_ROPE_TYPE_VISION  n_dims = 4 --> [yyyyxxxx]
    //  other values of n_dims are untested and is undefined behavior
    //  note: unlike MROPE, the theta for each dim is computed differently for each section
    //        in other words, idx used for theta: [0123] for y section, then [0123] for x section
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_rope_multi(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            struct quant_tensor_tensor  * c,
            int                   n_dims,
            int                   sections[QUANT_TENSOR_MROPE_SECTIONS],
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    // in-place, returns view(a)
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_rope_ext_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            struct quant_tensor_tensor  * c,
            int                   n_dims,
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_rope_multi_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            struct quant_tensor_tensor  * c,
            int                   n_dims,
            int                   sections[QUANT_TENSOR_MROPE_SECTIONS],
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    // rotary position embedding backward, i.e compute dx from dy
    // a - dy
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_rope_ext_back(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a, // gradients of quant_tensor_rope result
            struct quant_tensor_tensor  * b, // positions
            struct quant_tensor_tensor  * c, // freq factors
            int                   n_dims,
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_rope_multi_back(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            struct quant_tensor_tensor  * c,
            int                   n_dims,
            int                   sections[4],
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    // set the offset dims for RoPE
    // a must be QUANT_TENSOR_OP_ROPE or QUANT_TENSOR_OP_ROPE_BACK
    // vision RoPE is not supported
    // example: (marking: x = rotated, 0 = unrotated)
    //     n_embd = 10, n_dims = 4, offset = 2 --> [00xxxx0000]
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_rope_set_offset(
            struct quant_tensor_tensor  * a,
            int                   n_offs);

    // control rounding of YaRN correction bounds (default: true)
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_rope_set_truncate(
            struct quant_tensor_tensor * a,
            bool                 truncate);

    // im2col
    // converts data into a format that effectively results in a convolution when combined with matrix multiplication
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_im2col(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,  // convolution kernel
            struct quant_tensor_tensor  * b,  // data
            int                   s0, // stride dimension 0
            int                   s1, // stride dimension 1
            int                   p0, // padding dimension 0
            int                   p1, // padding dimension 1
            int                   d0, // dilation dimension 0
            int                   d1, // dilation dimension 1
            bool                  is_2D,
            enum quant_tensor_type        dst_type);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_im2col_back(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,  // convolution kernel
        struct quant_tensor_tensor  * b,  // gradient of im2col output
        int64_t             * ne, // shape of im2col input
        int                   s0, // stride dimension 0
        int                   s1, // stride dimension 1
        int                   p0, // padding dimension 0
        int                   p1, // padding dimension 1
        int                   d0, // dilation dimension 0
        int                   d1, // dilation dimension 1
        bool                  is_2D);

    // col2im_1d: scatter-add GEMM columns back to 1D signal
    // a: [K*OC, T_in]  (columns from matmul, K = a->ne[0]/OC)
    // result: [T_out, OC]  where T_out = (T_in - 1)*s0 + K - 2*p0
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_col2im_1d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,   // columns [K*OC, T_in]
        int                   s0,  // stride
        int                   oc,  // output channels
        int                   p0); // padding to crop from both sides

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_conv_1d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,   // convolution kernel
            struct quant_tensor_tensor  * b,   // data
            int                   s0,  // stride
            int                   p0,  // padding
            int                   d0); // dilation

    // conv_1d with padding = half
    // alias for quant_tensor_conv_1d(a, b, s, a->ne[0]/2, d)
    QUANT_TENSOR_API struct quant_tensor_tensor* quant_tensor_conv_1d_ph(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,  // convolution kernel
            struct quant_tensor_tensor  * b,  // data
            int                   s,  // stride
            int                   d); // dilation

    // depthwise
    // QT-TRACKED: this is very likely wrong for some cases! - needs more testing
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_conv_1d_dw(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,   // convolution kernel
            struct quant_tensor_tensor  * b,   // data
            int                   s0,  // stride
            int                   p0,  // padding
            int                   d0); // dilation

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_conv_1d_dw_ph(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,   // convolution kernel
            struct quant_tensor_tensor  * b,   // data
            int                   s0,  // stride
            int                   d0); // dilation

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_conv_transpose_1d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,   // convolution kernel
            struct quant_tensor_tensor  * b,   // data
            int                   s0,  // stride
            int                   p0,  // padding
            int                   d0); // dilation

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_conv_2d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,   // convolution kernel
            struct quant_tensor_tensor  * b,   // data
            int                   s0,  // stride dimension 0
            int                   s1,  // stride dimension 1
            int                   p0,  // padding dimension 0
            int                   p1,  // padding dimension 1
            int                   d0,  // dilation dimension 0
            int                   d1); // dilation dimension 1

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_im2col_3d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            int64_t               IC,
            int                   s0, // stride width
            int                   s1, // stride height
            int                   s2, // stride depth
            int                   p0, // padding width
            int                   p1, // padding height
            int                   p2, // padding depth
            int                   d0, // dilation width
            int                   d1, // dilation height
            int                   d2, // dilation depth
            enum quant_tensor_type        dst_type);

    // a: [OC*IC, KD, KH, KW]
    // b: [N*IC, ID, IH, IW]
    // result: [N*OC, OD, OH, OW]
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_conv_3d(
                struct quant_tensor_context * ctx,
                struct quant_tensor_tensor  * a,
                struct quant_tensor_tensor  * b,
                int64_t               IC,
                int                   s0, // stride width
                int                   s1, // stride height
                int                   s2, // stride depth
                int                   p0, // padding width
                int                   p1, // padding height
                int                   p2, // padding depth
                int                   d0, // dilation width
                int                   d1, // dilation height
                int                   d2  // dilation depth
        );

    // kernel size is a->ne[0] x a->ne[1]
    // stride is equal to kernel size
    // padding is zero
    // example:
    // a:     16   16    3  768
    // b:   1024 1024    3    1
    // res:   64   64  768    1
    // used in sam
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_conv_2d_sk_p0(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    // kernel size is a->ne[0] x a->ne[1]
    // stride is 1
    // padding is half
    // example:
    // a:      3    3    256  256
    // b:     64   64    256    1
    // res:   64   64    256    1
    // used in sam
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_conv_2d_s1_ph(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b);

    // depthwise (via im2col and mul_mat)
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_conv_2d_dw(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,  // convolution kernel
            struct quant_tensor_tensor  * b,  // data
            int                  s0,  // stride dimension 0
            int                  s1,  // stride dimension 1
            int                  p0,  // padding dimension 0
            int                  p1,  // padding dimension 1
            int                  d0,  // dilation dimension 0
            int                  d1); // dilation dimension 1

    // Depthwise 2D convolution
    // may be faster than quant_tensor_conv_2d_dw, but not available in all backends
    // a:   KW    KH    1    C    convolution kernel
    // b:   W     H     C    N    input data
    // res: W_out H_out C    N
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_conv_2d_dw_direct(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            int                   stride0,
            int                   stride1,
            int                   pad0,
            int                   pad1,
            int                   dilation0,
            int                   dilation1);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_conv_transpose_2d_p0(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            int                   stride);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_conv_2d_direct(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,   // convolution kernel [KW, KH, IC, OC]
            struct quant_tensor_tensor  * b,   // input data [W, H, C, N]
            int                   s0,  // stride dimension 0
            int                   s1,  // stride dimension 1
            int                   p0,  // padding dimension 0
            int                   p1,  // padding dimension 1
            int                   d0,  // dilation dimension 0
            int                   d1); // dilation dimension 1

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_conv_3d_direct(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,   // kernel [KW, KH, KD, IC * OC]
            struct quant_tensor_tensor  * b,   // input  [W, H, D, C * N]
            int                   s0,  // stride
            int                   s1,
            int                   s2,
            int                   p0,  // padding
            int                   p1,
            int                   p2,
            int                   d0,  // dilation
            int                   d1,
            int                   d2,
            int                   n_channels,
            int                   n_batch,
            int                   n_channels_out);

    enum quant_tensor_op_pool {
        QUANT_TENSOR_OP_POOL_MAX,
        QUANT_TENSOR_OP_POOL_AVG,
        QUANT_TENSOR_OP_POOL_COUNT,
    };

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_pool_1d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            enum quant_tensor_op_pool     op,
            int                   k0, // kernel size
            int                   s0, // stride
            int                   p0); // padding

    // the result will have 2*p0 padding for the first dimension
    // and 2*p1 padding for the second dimension
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_pool_2d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            enum quant_tensor_op_pool     op,
            int                   k0,
            int                   k1,
            int                   s0,
            int                   s1,
            float                 p0,
            float                 p1);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_pool_2d_back(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * af, // "a"/input used in forward pass
            enum quant_tensor_op_pool     op,
            int                   k0,
            int                   k1,
            int                   s0,
            int                   s1,
            float                 p0,
            float                 p1);

    enum quant_tensor_scale_mode {
        QUANT_TENSOR_SCALE_MODE_NEAREST  = 0,
        QUANT_TENSOR_SCALE_MODE_BILINEAR = 1,
        QUANT_TENSOR_SCALE_MODE_BICUBIC  = 2,

        QUANT_TENSOR_SCALE_MODE_COUNT = 3
    };

    enum quant_tensor_scale_flag {
        QUANT_TENSOR_SCALE_FLAG_ALIGN_CORNERS = (1 << 8),
        QUANT_TENSOR_SCALE_FLAG_ANTIALIAS     = (1 << 9),
    };

    // interpolate
    // multiplies ne0 and ne1 by scale factor
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_upscale(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int                   scale_factor,
            enum quant_tensor_scale_mode  mode);

    // Up- or downsamples the input to the specified size.
    // 2D scale modes (eg. bilinear) are applied to the first two dimensions.
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_interpolate(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3,
            uint32_t              mode); // quant_tensor_scale_mode [ | quant_tensor_scale_flag...]

    // pad each dimension with zeros: [x, ..., x] -> [x, ..., x, 0, ..., 0]
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_pad(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int                  p0,
            int                  p1,
            int                  p2,
            int                  p3);

    // pad each dimension with values on the other side of the torus (looping around)
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_pad_circular(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int                   p0,
            int                   p1,
            int                   p2,
            int                   p3);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_pad_ext(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int                  lp0,
            int                  rp0,
            int                  lp1,
            int                  rp1,
            int                  lp2,
            int                  rp2,
            int                  lp3,
            int                  rp3
            );

    // pad each dimension with values on the other side of the torus (looping around)
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_pad_ext_circular(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int                   lp0,
            int                   rp0,
            int                   lp1,
            int                   rp1,
            int                   lp2,
            int                   rp2,
            int                   lp3,
            int                   rp3);

    // pad each dimension with reflection: [a, b, c, d] -> [b, a, b, c, d, c]
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_pad_reflect_1d(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int                   p0,
            int                   p1);

    // Move tensor elements by an offset given for each dimension. Elements that
    // are shifted beyond the last position are wrapped around to the beginning.
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_roll(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int                   shift0,
            int                   shift1,
            int                   shift2,
            int                   shift3);

    // Convert matrix into a triangular one (upper, strict upper, lower or strict lower) by writing
    // zeroes everywhere outside the masked area
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_tri(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            enum quant_tensor_tri_type    type);

    // Fill tensor a with constant c
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_fill(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            float                 c);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_fill_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            float                 c);

    // Ref: https://github.com/CompVis/stable-diffusion/blob/main/ldm/modules/diffusionmodules/util.py#L151
    // timesteps: [N,]
    // return: [N, dim]
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_timestep_embedding(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * timesteps,
            int                   dim,
            int                   max_period);

    // sort rows
    enum quant_tensor_sort_order {
        QUANT_TENSOR_SORT_ORDER_ASC,
        QUANT_TENSOR_SORT_ORDER_DESC,
    };

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_argsort(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            enum quant_tensor_sort_order  order);

    // similar to quant_tensor_top_k but implemented as `argsort` + `view`
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_argsort_top_k(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int                   k);

    // top k elements per row
    // note: the resulting top k indices are in no particular order
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_top_k(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int                   k);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_arange(
            struct quant_tensor_context * ctx,
            float                 start,
            float                 stop,
            float                 step);

    // q:    [n_embd_k, n_batch, n_head,    ne3 ]
    // k:    [n_embd_k, n_kv,    n_head_kv, ne3 ]
    // v:    [n_embd_v, n_kv,    n_head_kv, ne3 ] !! not transposed !!
    // mask: [n_kv,     n_batch, ne32,      ne33]
    // res:  [n_embd_v, n_head,  n_batch,   ne3 ] !! permuted !!
    //
    // broadcast:
    //   n_head % n_head_kv == 0
    //   n_head % ne32      == 0
    //   ne3    % ne33      == 0
    //
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_flash_attn_ext(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * q,
            struct quant_tensor_tensor  * k,
            struct quant_tensor_tensor  * v,
            struct quant_tensor_tensor  * mask,
            float                 scale,
            float                 max_bias,
            float                 logit_softcap);

    // same as quant_tensor_flash_attn_ext, but each q slice attends to its own list of K/V rows
    // q:       [n_embd_k, n_batch, n_head,    ne3]
    // k:       [n_embd_k, n_rows,  n_head_kv, 1  ] shared by all q slices
    // v:       [n_embd_v, n_rows,  n_head_kv, 1  ]
    // mask:    [n_kv,     n_batch, ne32,      ne3]
    // kv_rows: [n_kv,     ne3] I32, mask column i of slice i3 uses row kv_rows[i, i3] of k and v
    // negative rows are padding, their mask entries must be -inf
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_flash_attn_ext_rows(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * q,
            struct quant_tensor_tensor  * k,
            struct quant_tensor_tensor  * v,
            struct quant_tensor_tensor  * mask,
            struct quant_tensor_tensor  * kv_rows,
            float                 scale,
            float                 max_bias,
            float                 logit_softcap);

    QUANT_TENSOR_API enum quant_tensor_prec quant_tensor_flash_attn_ext_get_prec(
            const struct quant_tensor_tensor * a);

    // Use finite mask entries as a sparse K/V set. Set 0 to disable.
    // n_kv_max must bound the number of finite entries in every mask row.
    QUANT_TENSOR_API void quant_tensor_flash_attn_ext_set_n_kv_max(
            struct quant_tensor_tensor * a,
            int32_t              n_kv_max);

    QUANT_TENSOR_API void quant_tensor_flash_attn_ext_set_sinks(
            struct quant_tensor_tensor * a,
            struct quant_tensor_tensor * sinks);

    QUANT_TENSOR_DEPRECATED(QUANT_TENSOR_API void quant_tensor_flash_attn_ext_add_sinks(
            struct quant_tensor_tensor * a,
            struct quant_tensor_tensor * sinks),
            "use quant_tensor_flash_attn_ext_set_sinks instead");

    // Add bias[bias_idxs[key, query], head, query] to the mask, in F32.
    // The bias is added after the KQ scaling.
    // Queries from all streams are flattened in stream order. Indices must be in [0, bias->ne[0]).
    // If bias_idxs is NULL, bias is a dense K*Q bias with shape [n_kv, n_batch, n_head_kv, n_stream].
    QUANT_TENSOR_API void quant_tensor_flash_attn_ext_set_bias(
            struct quant_tensor_tensor * a,
            struct quant_tensor_tensor * bias,
            struct quant_tensor_tensor * bias_idxs);

    QUANT_TENSOR_DEPRECATED(QUANT_TENSOR_API bool quant_tensor_flash_attn_ext_has_indexed_bias(const struct quant_tensor_tensor * a),
            "use quant_tensor_flash_attn_ext_bias_is_indexed instead");

    QUANT_TENSOR_DEPRECATED(QUANT_TENSOR_API void quant_tensor_flash_attn_ext_add_indexed_bias(
            struct quant_tensor_tensor * a,
            struct quant_tensor_tensor * bias,
            struct quant_tensor_tensor * bias_idxs),
            "use quant_tensor_flash_attn_ext_set_bias instead");

    // QT-TRACKED: needs to be adapted to quant_tensor_flash_attn_ext
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_flash_attn_back(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * q,
            struct quant_tensor_tensor  * k,
            struct quant_tensor_tensor  * v,
            struct quant_tensor_tensor  * d,
            bool                  masked);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_ssm_conv(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * sx,
            struct quant_tensor_tensor  * c);

    // Tap dilation for quant_tensor_ssm_conv (default 1); requires the
    // dilated span (d_conv-1)*dilation+1 <= sx length seen at build time.
    QUANT_TENSOR_API void quant_tensor_ssm_conv_set_dilation(
            struct quant_tensor_tensor  * a,
            int32_t               dilation);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_ssm_scan(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * s,
            struct quant_tensor_tensor  * x,
            struct quant_tensor_tensor  * dt,
            struct quant_tensor_tensor  * A,
            struct quant_tensor_tensor  * B,
            struct quant_tensor_tensor  * C,
            struct quant_tensor_tensor  * ids,
            int64_t               K);

    // partition into non-overlapping windows with padding if needed
    // example:
    // a:   768   64   64    1
    // w:    14
    // res: 768   14   14    25
    // used in sam
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_win_part(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int                   w);

    // reverse of quant_tensor_win_part
    // used in sam
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_win_unpart(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int                   w0,
            int                   h0,
            int                   w);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_unary(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            enum quant_tensor_unary_op    op);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_unary_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            enum quant_tensor_unary_op    op);

    // used in sam
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_get_rel_pos(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int                   qh,
            int                   kh);

    // used in sam
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_add_rel_pos(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * pw,
            struct quant_tensor_tensor  * ph);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_add_rel_pos_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * pw,
            struct quant_tensor_tensor  * ph);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_rwkv_wkv6(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * k,
            struct quant_tensor_tensor  * v,
            struct quant_tensor_tensor  * r,
            struct quant_tensor_tensor  * tf,
            struct quant_tensor_tensor  * td,
            struct quant_tensor_tensor  * state);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_gated_linear_attn(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * k,
            struct quant_tensor_tensor  * v,
            struct quant_tensor_tensor  * q,
            struct quant_tensor_tensor  * g,
            struct quant_tensor_tensor  * state,
            float scale);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_rwkv_wkv7(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * r,
            struct quant_tensor_tensor  * w,
            struct quant_tensor_tensor  * k,
            struct quant_tensor_tensor  * v,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            struct quant_tensor_tensor  * state);

    /* Solves a specific equation of the form Ax=B, where A is a triangular matrix
    *  without zeroes on the diagonal (i.e. invertible).
    *  B can have any number of columns, but must have the same number of rows as A
    *  If A is [n, n] and B is [n, m], then the result will be [n, m] as well
    *  Has O(n^3) complexity (unlike most matrix ops out there), so use on cases
    *  where n > 100 sparingly, pre-chunk if necessary.
    *
    *  If left = false, solves xA=B instead
    *  If lower = false, assumes upper triangular instead
    *  If uni = true, assumes diagonal of A to be all ones (will override actual values)
    *
    *  All left/right x lower/upper x uni combinations are implemented by
    *  the CPU backend; other backends reject non-default (left/lower/non-uni)
    *  variants loudly.
    */
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_solve_tri(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            bool                  left,
            bool                  lower,
            bool                  uni);

    // QT-TRACKED: add quant_tensor_gated_delta_net_set_bcast() to be able to configure Q, K broadcast type: tiled vs interleaved [TAG_QUANT_TENSOR_GDN_BCAST]
    // ref: https://github.com/quant-tensor-org/llama.cpp/pull/19468#discussion_r2786394306
    //
    // tensor shapes (S_k == S_v, H_v % H_k == 0):
    //   q, k  : [S_k, H_k, n_tokens, n_seqs]
    //   v     : [S_v, H_v, n_tokens, n_seqs]
    //   g     : [1, H_v, n_tokens, n_seqs] (scalar gate) or [S_v, H_v, n_tokens, n_seqs] (KDA)
    //   beta  : [1, H_v, n_tokens, n_seqs]
    //   state : [S_v, S_v, H_v, n_seqs] -- initial recurrent state s0
    //
    // the output packs the attention scores [S_v, H_v, n_tokens, n_seqs] followed by the final state [S_v, S_v, H_v, n_seqs]
    //
    // replay (optional, set all of pend_k, pend_v, pend_gb and n_rep, or none): first runs the pending tokens of the
    // previous ubatch, so that a rollback only drops pending tokens instead of restoring a snapshot
    //   pend_k  : [S_k, H_k, n_pend, n_seqs]
    //   pend_v  : [S_v, H_v, n_pend, n_seqs]
    //   pend_gb : [g0, H_v, 2*n_pend, n_seqs], the gates of the n_pend tokens, then their betas (in element 0)
    //   n_rep   : I32 [n_seqs], number of pending tokens to replay (<= n_pend)
    // the state output is the state after the replay if keep is true, else the final state.
    // op param 1 is n_pend (0 without replay): backends that do not implement the replay reject the op when it is set
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_gated_delta_net_ext(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * q,
            struct quant_tensor_tensor  * k,
            struct quant_tensor_tensor  * v,
            struct quant_tensor_tensor  * g,
            struct quant_tensor_tensor  * beta,
            struct quant_tensor_tensor  * state,
            struct quant_tensor_tensor  * pend_k,
            struct quant_tensor_tensor  * pend_v,
            struct quant_tensor_tensor  * pend_gb,
            struct quant_tensor_tensor  * n_rep,
            bool                  keep);

    // the output packs the attention scores followed by K state snapshots, most-recent first (slot 0 = final state,
    // slot s = state s tokens back). when n_tokens < K only slots 0..n_tokens-1 are written. when n_tokens > K only
    // slot 0 is guaranteed; backends may leave slots 1..K-1 unwritten.
    QUANT_TENSOR_DEPRECATED(QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_gated_delta_net(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * q,
            struct quant_tensor_tensor  * k,
            struct quant_tensor_tensor  * v,
            struct quant_tensor_tensor  * g,
            struct quant_tensor_tensor  * beta,
            struct quant_tensor_tensor  * state,
            int64_t               K),
        "use quant_tensor_gated_delta_net_ext instead");

    // DSA lightning indexer
    //
    // q:       [n_embd_idx, n_head_idx, n_batch, ne3 ]
    // k:       [n_embd_idx, 1,          n_kv,    ne3 ]
    // weights: [n_head_idx, n_batch,    1,       ne3 ] !! prescaled !!
    // mask:    [n_kv,       n_batch,    1,       ne33] !! f16 !!
    // res:     [n_kv,       n_batch,    1,       ne3 ]
    //
    // broadcast:
    //   ne3 % ne33 == 0
    //
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_lightning_indexer(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * q,
            struct quant_tensor_tensor  * k,
            struct quant_tensor_tensor  * weights,
            struct quant_tensor_tensor  * mask);

    // DeepSeek V4 hyper-connections (ref. https://arxiv.org/pdf/2512.24880)
    // In short these operations are replacements for the original residual connection (x = transformer(x) + x)
    // using a richer representation through streams.
    //
    // hc_comb: mixes [(2 + hc)*hc, n_tokens], scale [3], base [(2 + hc)*hc]
    //          -> [dst_hc, src_hc, n_tokens]
    // logits[dst, src, t] = mixes[2*hc + dst + hc*src, t]*scale[2]
    //                         + base[2*hc + dst + hc*src]
    // Softmax over dst, add eps, normalize over src, then repeat normalization
    // over dst followed by src for iterations 1 through n_iter - 1.
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_dsv4_hc_comb(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * mixes,
            struct quant_tensor_tensor  * scale,
            struct quant_tensor_tensor  * base,
            float                 eps,
            int32_t               n_iter);

    // hc_pre: x [n_embd, hc, n_tokens], weights [hc, n_tokens] -> [n_embd, n_tokens]
    //   result[i, t] = sum_h x[i, h, t]*weights[h, t]
    //
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_dsv4_hc_pre(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * x,
            struct quant_tensor_tensor  * weights);

    // hc_pre with a per-element gate (Qwen3.8-Flash-Next): gate [n_embd, hc, n_tokens]
    //   result[i, t] = scale*sum_h x[i, h, t]*sigmoid(gate[i, h, t])
    //
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_dsv4_hc_pre_gated(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * x,
            struct quant_tensor_tensor  * gate,
            float                 scale);

    // hc_post: x [n_embd, n_tokens], residual [n_embd, hc, n_tokens],
    //          post [hc, n_tokens], comb [dst_hc, src_hc, n_tokens]
    //          -> [n_embd, hc, n_tokens]
    //   result[i, dst, t] = x[i, t]*post[dst, t]
    //                       + sum_src residual[i, src, t]*comb[dst, src, t]
    //   comb == NULL uses the identity: result[i, dst, t] = x[i, t]*post[dst, t] + residual[i, dst, t]
    //
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_dsv4_hc_post(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * x,
            struct quant_tensor_tensor  * residual,
            struct quant_tensor_tensor  * post,
            struct quant_tensor_tensor  * comb);

    // top-k sparse attention mask: keep the mask cells of the live picks and the extra cells, set the rest to -inf
    //
    // mask:   [n_kv,    m1,  m2,  m3]  f16 or f32, broadcast to the rows of top_k
    // top_k:  [n_top,   ne1, ne2, ne3] i32, picks of each row
    // score:  [n_pick,  ne1, ne2, ne3] f32, can be NULL: a pick is live when its score is above -inf, else every pick is live
    // blocks: [n_blk,   n_pick]        i32, can be NULL: the member cells of each pick, else a pick is a cell
    // extra:  [n_extra, ne1, ne2, ne3] i32, can be NULL: cells of each row kept without a pick
    // res:    [n_kv,    ne1, ne2, ne3] same type as mask
    //
    // res[c, i] = mask[c, i % m] when c is a cell of a live pick of row i or an extra cell of row i, else -inf
    // picks and cells out of range are skipped
    //
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_top_k_mask(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * mask,
            struct quant_tensor_tensor  * top_k,
            struct quant_tensor_tensor  * score,
            struct quant_tensor_tensor  * blocks,
            struct quant_tensor_tensor  * extra);

    // custom operators

    typedef void (*quant_tensor_custom1_op_t)(struct quant_tensor_tensor * dst , const struct quant_tensor_tensor * a, int ith, int nth, void * userdata);
    typedef void (*quant_tensor_custom2_op_t)(struct quant_tensor_tensor * dst , const struct quant_tensor_tensor * a, const struct quant_tensor_tensor * b, int ith, int nth, void * userdata);
    typedef void (*quant_tensor_custom3_op_t)(struct quant_tensor_tensor * dst , const struct quant_tensor_tensor * a, const struct quant_tensor_tensor * b, const struct quant_tensor_tensor * c, int ith, int nth, void * userdata);

#define QUANT_TENSOR_N_TASKS_MAX (-1)
    // n_tasks == QUANT_TENSOR_N_TASKS_MAX means to use max number of tasks

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_map_custom1(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            quant_tensor_custom1_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_map_custom1_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            quant_tensor_custom1_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_map_custom2(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            quant_tensor_custom2_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_map_custom2_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            quant_tensor_custom2_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_map_custom3(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            struct quant_tensor_tensor  * c,
            quant_tensor_custom3_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_map_custom3_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            struct quant_tensor_tensor  * c,
            quant_tensor_custom3_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    typedef void (*quant_tensor_custom_op_t)(struct quant_tensor_tensor * dst, int ith, int nth, void * userdata);

    // Internal ops
    //
    // With fun == NULL the node is an internal op: userdata must point to a null-terminated string that identifies
    // an op implemented in the backends (e.g. "quant_tensor_internal_saxpy"). The string must outlive the graph.
    //
    // Internal ops work like the regular ops: the CPU backend implements all of them, the other backends report
    // the ones they implement in supports_op. They are not part of the API and can change or be removed at any time.

#define QUANT_TENSOR_INTERNAL_OP_PARAMS 8
    // the params of an internal op are stored in the op_params of the node, starting at this index

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_custom_4d(
            struct quant_tensor_context * ctx,
            enum quant_tensor_type        type,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3,
            struct quant_tensor_tensor ** args,
            int                   n_args,
            quant_tensor_custom_op_t      fun,
            int                   n_tasks,
            void                * userdata);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_custom_inplace(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor ** args,
            int                   n_args,
            quant_tensor_custom_op_t      fun,
            int                   n_tasks,
            void                * userdata);

    // Busy-wait operator for scheduling and backend testing.
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_sleep(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,   // wait after this tensor has executed, return value is simply a full view of this tensor
            int32_t               us); // amount of time to wait in microseconds

    // loss function

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_cross_entropy_loss(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,  // logits
            struct quant_tensor_tensor  * b); // labels

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_cross_entropy_loss_back(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,  // logits
            struct quant_tensor_tensor  * b,  // labels
            struct quant_tensor_tensor  * c); // gradients of cross_entropy_loss result

    // AdamW optimizer step
    // Paper: https://arxiv.org/pdf/1711.05101v3.pdf
    // PyTorch: https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_opt_step_adamw(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * grad,
            struct quant_tensor_tensor  * m,
            struct quant_tensor_tensor  * v,
            struct quant_tensor_tensor  * adamw_params); // parameters such as the learning rate

    // stochastic gradient descent step (with weight decay)
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_opt_step_sgd(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * grad,
            struct quant_tensor_tensor  * sgd_params); // alpha, weight decay

    // build forward multiple tensors and select one of them for computing
    // this is useful for creating graphs that have constant topology but compute different things based on the input
    // ref: https://github.com/quant-tensor-org/llama.cpp/pull/18550
    //
    // nodes:
    //   | - build forward into the graph but do not compute
    //   c - build forward into the graph and compute
    //
    //    |  |  ...  c  ...  |
    //    |  |  ...  c  ...  |
    //    |  |  ...  c  ...  |
    //   [0  1  ... idx ...  n-1]        <-- quant_tensor_build_forward_select(..., n, idx)
    //               c
    //               c
    //
    // example:
    //   struct quant_tensor_tensor * curs[3];
    //
    //   curs[0]  = compute0(...);
    //   curs[1]  = compute1(...);
    //   curs[2]  = compute2(...);
    //
    //   int idx = select_branch(some_input);
    //
    //   struct quant_tensor_tensor * out = quant_tensor_build_forward_select(cgraph, curs, 3, idx);
    //
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_build_forward_select(
            struct quant_tensor_cgraph  * cgraph,
            struct quant_tensor_tensor ** tensors,
            int                   n_tensors,
            int                   idx);

    QUANT_TENSOR_API void quant_tensor_build_forward_expand(
            struct quant_tensor_cgraph  * cgraph,
            struct quant_tensor_tensor  * tensor);

    // add the tensor and its parents to the graph without marking them for compute
    // the flag is set later, when the tensor is reached from a node that computes
    QUANT_TENSOR_API void quant_tensor_build_forward_order(
            struct quant_tensor_cgraph  * cgraph,
            struct quant_tensor_tensor  * tensor);

    QUANT_TENSOR_API void quant_tensor_build_backward_expand(
            struct quant_tensor_context *  ctx,        // context for gradient computation
            struct quant_tensor_cgraph  *  cgraph,
            struct quant_tensor_tensor  ** grad_accs);

    // graph allocation in a context
    QUANT_TENSOR_API struct quant_tensor_cgraph * quant_tensor_new_graph       (struct quant_tensor_context * ctx); // size = QUANT_TENSOR_DEFAULT_GRAPH_SIZE, grads = false
    QUANT_TENSOR_API struct quant_tensor_cgraph * quant_tensor_new_graph_custom(struct quant_tensor_context * ctx, size_t size, bool grads);
    QUANT_TENSOR_API struct quant_tensor_cgraph * quant_tensor_graph_dup       (struct quant_tensor_context * ctx, struct quant_tensor_cgraph * cgraph, bool force_grads);
    QUANT_TENSOR_API void                 quant_tensor_graph_cpy       (struct quant_tensor_cgraph * src, struct quant_tensor_cgraph * dst);
    QUANT_TENSOR_API void                 quant_tensor_graph_reset     (struct quant_tensor_cgraph * cgraph); // set regular grads + optimizer momenta to 0, set loss grad to 1
    QUANT_TENSOR_API void                 quant_tensor_graph_clear     (struct quant_tensor_cgraph * cgraph);

    QUANT_TENSOR_API int                   quant_tensor_graph_size   (struct quant_tensor_cgraph * cgraph);
    QUANT_TENSOR_API struct quant_tensor_tensor *  quant_tensor_graph_node   (struct quant_tensor_cgraph * cgraph, int i); // if i < 0, returns nodes[n_nodes + i]
    QUANT_TENSOR_API struct quant_tensor_tensor ** quant_tensor_graph_nodes  (struct quant_tensor_cgraph * cgraph);
    QUANT_TENSOR_API int                   quant_tensor_graph_n_nodes(struct quant_tensor_cgraph * cgraph);

    QUANT_TENSOR_API void   quant_tensor_graph_add_node(struct quant_tensor_cgraph * cgraph, struct quant_tensor_tensor * tensor);

    QUANT_TENSOR_API size_t quant_tensor_graph_overhead(void);
    QUANT_TENSOR_API size_t quant_tensor_graph_overhead_custom(size_t size, bool grads);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_graph_get_tensor  (const struct quant_tensor_cgraph * cgraph, const char * name);
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_graph_get_grad    (const struct quant_tensor_cgraph * cgraph, const struct quant_tensor_tensor * node);
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_graph_get_grad_acc(const struct quant_tensor_cgraph * cgraph, const struct quant_tensor_tensor * node);

    // print info and performance information for the graph
    QUANT_TENSOR_API void quant_tensor_graph_print(const struct quant_tensor_cgraph * cgraph);

    // dump the graph into a file using the dot format
    QUANT_TENSOR_API void quant_tensor_graph_dump_dot(const struct quant_tensor_cgraph * gb, const struct quant_tensor_cgraph * cgraph, const char * filename);

    // QT-PERF-UNVERIFIED these functions were sandwiched in the old optimization interface, is there a better place for them?
    typedef void (*quant_tensor_log_callback)(enum quant_tensor_log_level level, const char * text, void * user_data);

    // Set callback for all future logging events.
    // If this is not called, or NULL is supplied, everything is output on stderr.
    QUANT_TENSOR_API void quant_tensor_log_get(quant_tensor_log_callback * log_callback, void ** user_data);
    QUANT_TENSOR_API void quant_tensor_log_set(quant_tensor_log_callback   log_callback, void *  user_data);

    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_set_zero(struct quant_tensor_tensor * tensor);

    //
    // quantization
    //

    // - quant_tensor_quantize_init can be called multiple times with the same type
    //   it will only initialize the quantization tables for the first call or after quant_tensor_quantize_free
    //   automatically called by quant_tensor_quantize_chunk for convenience
    //
    // - quant_tensor_quantize_free will free any memory allocated by quant_tensor_quantize_init
    //   call this at the end of the program to avoid memory leaks
    //
    // note: these are thread-safe
    //
    QUANT_TENSOR_API void quant_tensor_quantize_init(enum quant_tensor_type type);
    QUANT_TENSOR_API void quant_tensor_quantize_free(void);

    // some quantization type cannot be used without an importance matrix
    QUANT_TENSOR_API bool quant_tensor_quantize_requires_imatrix(enum quant_tensor_type type);

    // calls quant_tensor_quantize_init internally (i.e. can allocate memory)
    QUANT_TENSOR_API size_t quant_tensor_quantize_chunk(
            enum quant_tensor_type   type,
               const float * src,
                      void * dst,
                   int64_t   start,
                   int64_t   nrows,
                   int64_t   n_per_row,
               const float * imatrix);

#ifdef __cplusplus
    // restrict not standard in C++
#    if defined(__GNUC__)
#        define QUANT_TENSOR_RESTRICT __restrict__
#    elif defined(__clang__)
#        define QUANT_TENSOR_RESTRICT __restrict
#    elif defined(_MSC_VER)
#        define QUANT_TENSOR_RESTRICT __restrict
#    else
#        define QUANT_TENSOR_RESTRICT
#    endif
#else
#    if defined (_MSC_VER) && (__STDC_VERSION__ < 201112L)
#        define QUANT_TENSOR_RESTRICT __restrict
#    else
#        define QUANT_TENSOR_RESTRICT restrict
#    endif
#endif
    typedef void (*quant_tensor_to_float_t)  (const void  * QUANT_TENSOR_RESTRICT x, float * QUANT_TENSOR_RESTRICT y, int64_t k);
    typedef void (*quant_tensor_from_float_t)(const float * QUANT_TENSOR_RESTRICT x, void  * QUANT_TENSOR_RESTRICT y, int64_t k);

    // QT-TRACKED-REFACTOR: deprecate struct definition from the public API, replace with functions [TAG_QUANT_TENSOR_AVOID_PUBLIC_STRUCTS]
    struct quant_tensor_type_traits {
        const char             * type_name;
        int64_t                  blck_size;
        int64_t                  blck_size_interleave; // interleave elements in blocks
        size_t                   type_size;
        bool                     is_quantized; // whether it's a block-quantized data-type
        //bool                     needs_scale; // add this flag in the next update [TAG_QUANT_TENSOR_VERSION_MAJOR_UPDATE]
        quant_tensor_to_float_t          to_float;
        quant_tensor_from_float_t        from_float_ref;
    };

    QUANT_TENSOR_API const struct quant_tensor_type_traits * quant_tensor_get_type_traits(enum quant_tensor_type type);

    // quant_tensor threadpool
    // QT-TRACKED: currently, only a few functions are in the base quant_tensor API, while the rest are in the CPU backend
    // the goal should be to create an API that other backends can use move everything to the quant_tensor base

    // scheduling priorities
    enum quant_tensor_sched_priority {
        QUANT_TENSOR_SCHED_PRIO_LOW = -1,
        QUANT_TENSOR_SCHED_PRIO_NORMAL,
        QUANT_TENSOR_SCHED_PRIO_MEDIUM,
        QUANT_TENSOR_SCHED_PRIO_HIGH,
        QUANT_TENSOR_SCHED_PRIO_REALTIME
    };

    // threadpool params
    // Use quant_tensor_threadpool_params_default() or quant_tensor_threadpool_params_init() to populate the defaults
    // QT-TRACKED-REFACTOR: deprecate struct definition from the public API, replace with functions [TAG_QUANT_TENSOR_AVOID_PUBLIC_STRUCTS]
    struct quant_tensor_threadpool_params {
        bool                cpumask[QUANT_TENSOR_MAX_N_THREADS]; // mask of cpu cores (all-zeros means use default affinity settings)
        int                 n_threads;                   // number of threads
        enum quant_tensor_sched_priority prio;                   // thread priority
        uint32_t            poll;                        // polling level (0 - no polling, 100 - aggressive polling)
        bool                strict_cpu;                  // strict cpu placement
        bool                paused;                      // start in paused state
    };

    struct quant_tensor_threadpool;     // forward declaration, see quant_tensor.c

    typedef struct quant_tensor_threadpool * quant_tensor_threadpool_t;

    QUANT_TENSOR_API struct quant_tensor_threadpool_params quant_tensor_threadpool_params_default(int n_threads);
    QUANT_TENSOR_API void                          quant_tensor_threadpool_params_init   (struct quant_tensor_threadpool_params * p, int n_threads);
    QUANT_TENSOR_API bool                          quant_tensor_threadpool_params_match  (const struct quant_tensor_threadpool_params * p0, const struct quant_tensor_threadpool_params * p1);

#ifdef  __cplusplus
}
#endif
