#include "common.hpp"
#include "sycl-backend/presets.hpp"
#include "quant_tensor.h"
#include "element_wise.hpp"

#define SYCL_GLOBAL_ID_LOOP(K, ITEM) \
    for (auto i = ITEM.get_global_id(0); i < (size_t)K; i += ITEM.get_global_range(0))

#define SYCL_LOCAL_ID_CALC(ITEM, IDX) \
    (ITEM.get_local_range(IDX) * ITEM.get_group(IDX) + ITEM.get_local_id(IDX))

static void acc_f32(const char * x, const char * y, float * dst, const int64_t ne,
    const int64_t ne0, const int64_t ne1, const int64_t ne2,
    const int64_t nb00, const int64_t nb01, const int64_t nb02, const int64_t nb03,
    const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
    const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13,
    const int64_t s11, const int64_t s12, const int64_t s13, const int64_t offset) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i = SYCL_LOCAL_ID_CALC(item_ct1, 2);

    if (i >= ne) {
        return;
    }

    int64_t src1_idx = i - offset;

    int64_t tmp = src1_idx;
    const int64_t i13 = tmp / s13;
    tmp -= i13 * s13;
    const int64_t i12 = tmp / s12;
    tmp -= i12 * s12;
    const int64_t i11 = tmp / s11;
    tmp -= i11 * s11;
    const int64_t i10 = tmp;

    int64_t tmp_dst = i;
    const int64_t i3 = tmp_dst / (ne2*ne1*ne0);
    tmp_dst -= i3 * (ne2*ne1*ne0);
    const int64_t i2 = tmp_dst / (ne1*ne0);
    tmp_dst -= i2 * (ne1*ne0);
    const int64_t i1 = tmp_dst / ne0;
    tmp_dst -= i1 * ne0;
    const int64_t i0 = tmp_dst;

    float val = *(const float *) (x + i0*nb00 + i1*nb01 + i2*nb02 + i3*nb03);
    if (src1_idx >= 0 && i10 < ne10 && i11 < ne11 && i12 < ne12 && i13 < ne13) {
        val += *(const float *) (y + i10*nb10 + i11*nb11 + i12*nb12 + i13*nb13);
    }
    dst[i] = val;
}

/* Unary OP funcs */
template<typename T>
static __dpct_inline__ T op_sgn(T x) {
    return x > static_cast<T>(0.f) ? static_cast<T>(1.f) : ((x < static_cast<T>(0.f) ? static_cast<T>(-1.f) : static_cast<T>(0.f)));
}


template<typename T>
static __dpct_inline__ T op_abs(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::fabs(x);  // or experimental namespace if needed
    } else {
        return sycl::fabs(x);
    }
}

template<typename T>
static __dpct_inline__ T op_expm1(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return static_cast<sycl::ext::oneapi::bfloat16>(
            sycl::expm1(static_cast<float>(x))
        );
    } else {
        return sycl::expm1(x);
    }
}

template<typename T>
static __dpct_inline__ T op_elu(T x) {
    return (x > static_cast<T>(0.f)) ? x : op_expm1(x);
}

template<typename T>
static __dpct_inline__ T op_erf(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return static_cast<sycl::ext::oneapi::bfloat16>(
            sycl::erf(static_cast<float>(x))
        );
    } else {
        return sycl::erf(x);
    }
}

template<typename T>
static __dpct_inline__ T op_gelu_erf(T x) {
    const T SQRT_2_INV = static_cast<T>(0.70710678118654752440084436210484f);
    return static_cast<T>(0.5f) * x * (static_cast<T>(1.0f) + op_erf(x * SQRT_2_INV));
}

template<typename T>
static __dpct_inline__ T op_gelu_quick(T x) {
    const T GELU_QUICK_COEF_LOCAL = static_cast<T>(-1.702f);
    return x * (static_cast<T>(1.0f) / (static_cast<T>(1.0f) + op_exp(GELU_QUICK_COEF_LOCAL * x)));
}

template<typename T>
static __dpct_inline__ T op_relu(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::fmax(x, static_cast<T>(0));
    } else {
        return sycl::fmax(x, static_cast<T>(0));
    }
}

template<typename T>
static __dpct_inline__ T op_sigmoid(T x) {
    return static_cast<T>(1.0f) / (static_cast<T>(1.0f) + op_exp(-x));
}

template<typename T>
static __dpct_inline__ T op_sqrt(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::sqrt(x);
    } else {
        return sycl::sqrt(x);
    }
}

template<typename T>
static __dpct_inline__ T op_sin(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::sin(x);
    } else {
        return sycl::sin(x);
    }
}

template<typename T>
static __dpct_inline__ T op_cos(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::cos(x);
    } else {
        return sycl::cos(x);
    }
}

template<typename T>
static __dpct_inline__ T op_hardsigmoid(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::fmin(
            static_cast<T>(1.0f), sycl::ext::oneapi::experimental::fmax(
                                      static_cast<T>(0.0f), (x + static_cast<T>(3.0f)) / static_cast<T>(6.0f)));
    } else {
        return sycl::fmin(static_cast<T>(1.0f),
                          sycl::fmax(static_cast<T>(0.0f), (x + static_cast<T>(3.0f)) / static_cast<T>(6.0f)));
    }
}

template<typename T>
static __dpct_inline__ T op_hardswish(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return x * sycl::ext::oneapi::experimental::fmin(static_cast<T>(1.0f), sycl::ext::oneapi::experimental::fmax(static_cast<T>(0.0f), (x + static_cast<T>(3.0f)) / static_cast<T>(6.0f)));
    } else {
        return x * sycl::fmin(static_cast<T>(1.0f), sycl::fmax(static_cast<T>(0.0f), (x + static_cast<T>(3.0f)) / static_cast<T>(6.0f)));
    }
}

template<typename T>
static __dpct_inline__ T op_log(T x) {
    if (x <= static_cast<T>(0)) {
        return neg_infinity<T>();
    }
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::log(x);
    } else {
        return sycl::log(x);
    }
}

template<typename T>
static __dpct_inline__ T op_softplus(T x) {
    const float xf = (float) x;
    const float ax = op_abs(xf);
    const float m  = sycl::fmax(xf, 0.0f);
    const float y  = m + sycl::log1p(sycl::exp(-ax));
    return (T) y;
}

template<typename T>
static __dpct_inline__ T op_neg(T x) {
    return -x;
}

template<typename T>
static __dpct_inline__ T op_step(T x) {
    return (x > static_cast<T>(0.0f)) ? static_cast<T>(1.0f) : static_cast<T>(0.0f);
}

template<typename T>
static __dpct_inline__ T op_leaky_relu(T x, float negative_slope) {
    T neg_slope_T = static_cast<T>(negative_slope);
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::fmax(x, static_cast<T>(0)) +
           sycl::ext::oneapi::experimental::fmin(x, static_cast<T>(0.0f)) * neg_slope_T;

    } else {
        return sycl::fmax(x, static_cast<T>(0)) +
           sycl::fmin(x, static_cast<T>(0.0f)) * neg_slope_T;
    }
}

template<typename T>
static __dpct_inline__ T op_xielu(T x, float alpha_n, float alpha_p, float beta, float eps) {
    const float xi        = static_cast<float>(x);
    const float gate_pos  = (xi > 0.0f);
    const float y_pos     = alpha_p * xi * xi + beta * xi;
    const float min_v_eps = sycl::fmin(xi, eps);
    const float y_neg     = (sycl::expm1(min_v_eps) - xi) * alpha_n + beta * xi;
    const float out       = gate_pos * y_pos + (1.0f - gate_pos) * y_neg;
    return static_cast<T>(out);
}

template<typename T>
static __dpct_inline__ T op_sqr(T x) {
    return x * x;
}

template<typename T>
static __dpct_inline__ T op_clamp(T x, float min_val, float max_val) {
    return x < static_cast<T>(min_val) ? static_cast<T>(min_val) : (x > static_cast<T>(max_val) ? static_cast<T>(max_val) : x);
}

template<typename T>
static __dpct_inline__ T op_floor(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::floor(x);
    } else {
        return sycl::floor(x);
    }
}

template<typename T>
static __dpct_inline__ T op_ceil(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::ceil(x);
    } else {
        return sycl::ceil(x);
    }
}

template<typename T>
static __dpct_inline__ T op_round(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return static_cast<sycl::ext::oneapi::bfloat16>(
            sycl::round(static_cast<float>(x))
        );
    } else {
        return sycl::round(x);
    }
}

template<typename T>
static __dpct_inline__ T op_trunc(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::trunc(x);
    } else {
        return sycl::trunc(x);
    }
}

template<typename T, typename F>
static void unary_op_flat_kernel(const T * x, T * dst, const int k, const sycl::nd_item<1> & item_ct1, F func) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = func(x[i]);
    }
}

template<typename T, typename F>
static void unary_op_generic_kernel(
        const T * x,
        T * dst,
        const int k,
        const sycl::uint3 ne0_fd, const sycl::uint3 ne1_fd, const sycl::uint3 ne2_fd,
        const size_t nb0,  const size_t nb1,  const size_t nb2,  const size_t nb3,
        const size_t nbd0, const size_t nbd1, const size_t nbd2, const size_t nbd3,
        const sycl::nd_item<1> & item_ct1,
        F func) {

    // 32-bit index math: k is int, so every logical index fits u32. 64-bit integer div/mod is
    // emulated on Xe and dominates this kernel otherwise, and even the 32-bit divide is worth
    // avoiding -- the divisors are launch-invariant, so the magic numbers are precomputed
    // host-side and each division becomes a multiply-high plus a shift.
    // Byte offsets are widened back to size_t only for the final address math.
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        sycl::uint2 dm = fast_div_modulo((uint32_t) i, ne0_fd);
        const uint32_t i0 = dm.y();
        dm = fast_div_modulo(dm.x(), ne1_fd);
        const uint32_t i1 = dm.y();
        dm = fast_div_modulo(dm.x(), ne2_fd);
        const uint32_t i2 = dm.y();
        const uint32_t i3 = dm.x();

        const char * src_base = (const char *) x;
        char       * dst_base = (char *) dst;

        const T * srcp = (const T *)(src_base + (size_t) i0*nb0  + (size_t) i1*nb1  + (size_t) i2*nb2  + (size_t) i3*nb3 );
        T *       dstp = (T *)(dst_base + (size_t) i0*nbd0 + (size_t) i1*nbd1 + (size_t) i2*nbd2 + (size_t) i3*nbd3);

        *dstp = func(*srcp);
    }
}

template<typename T>
static void unary_op_sqrt_kernel(const T * x, T * dst, const int k, const sycl::nd_item<1> &item_ct1) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = op_sqrt(x[i]);
    }
}

template<typename T>
static void unary_op_sin_kernel(const T * x, T * dst, const int k, const sycl::nd_item<1> &item_ct1) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = op_sin(x[i]);
    }
}

template<typename T>
static void unary_op_cos_kernel(const T * x, T * dst, const int k, const sycl::nd_item<1> &item_ct1) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = op_cos(x[i]);
    }
}

template<typename T>
static void unary_op_log_kernel(const T * x, T * dst, const int k, const sycl::nd_item<1> &item_ct1) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = op_log(x[i]);
    }
}


template<typename T>
static void unary_op_leaky_relu_kernel(const T * x, T * dst, const int k, float negative_slope, const sycl::nd_item<1> &item_ct1) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = op_leaky_relu(x[i], negative_slope);
    }
}

template<typename T>
static void unary_op_xielu_kernel(const T * x, T * dst, const int k, float alpha_n, float alpha_p, float beta, float eps, const sycl::nd_item<1> &item_ct1) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = op_xielu(x[i], alpha_n, alpha_p, beta, eps);
    }
}

template<typename T>
static void unary_op_sqr_kernel(const T * x, T * dst, const int k, const sycl::nd_item<1> &item_ct1) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = op_sqr(x[i]);
    }
}

template<typename T>
static void unary_op_ceil_kernel(const T * x, T * dst, const int k, const sycl::nd_item<1> &item_ct1) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = op_ceil(x[i]);
    }
}

template<typename T, typename F>
static void unary_gated_op_flat_kernel(const T * x, const T * g, T * dst, const uint64_t k, const sycl::nd_item<1> & item_ct1, F func) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = func(x[i]) * g[i];
    }
}

template<typename T, typename F>
static void unary_gated_op_generic_kernel(
        const T * x,
        const T * g,
        T * dst,
        const uint64_t k,
        const sycl::uint3 n_fd,
        const uint64_t o0,
        const uint64_t o1,
        const sycl::nd_item<1> & item_ct1,
        F func) {

    // rows of n columns at strides o0 and o1: two halves of one fused tensor, or two tensors
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        const sycl::uint2 rc = fast_div_modulo((uint32_t) i, n_fd);
        const int64_t j0 = rc.x() * o0 + rc.y();
        const int64_t j1 = o0 == o1 ? j0 : rc.x() * o1 + rc.y();
        dst[i] = func(x[j0]) * g[j1];
    }
}

// Fused UNARY + MUL. Unlike the gated ops above, `x` and `g` are separate tensors of the
// same shape; `o0`/`o1` are their row strides in elements, so a half-view needs no repack.
// `dst` is contiguous and indexed flat. Math is done in f32, as the CPU and CUDA references do.
template<typename T, typename F>
static void unary_mul_flat_kernel(const T * x, const T * g, T * dst, const int64_t k, const sycl::nd_item<1> &item_ct1, F op) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = (T) (op((float) x[i]) * (float) g[i]);
    }
}

template<typename T, typename F>
static void unary_mul_strided_kernel(const T * x, const T * g, T * dst, const int64_t k, const sycl::uint3 n_fd, const int64_t o0, const int64_t o1, const sycl::nd_item<1> &item_ct1, F op) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        const sycl::uint2 rc = fast_div_modulo((uint32_t) i, n_fd);
        const int64_t j0 = rc.x() * o0 + rc.y();
        const int64_t j1 = o0 == o1 ? j0 : rc.x() * o1 + rc.y();
        dst[i] = (T) (op((float) x[j0]) * (float) g[j1]);
    }
}

template<typename T, typename F>
static void unary_mul_sycl(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, queue_ptr main_stream, F op) {
    const size_t            num_blocks = ceil_div((size_t) k, (size_t) SYCL_GLU_BLOCK_SIZE);
    const sycl::nd_range<1> range(num_blocks * sycl::range<1>(SYCL_GLU_BLOCK_SIZE), sycl::range<1>(SYCL_GLU_BLOCK_SIZE));

    // o0 == o1 == n makes (i/n)*o0 + (i%n) == i, so the strided kernel degenerates to the flat one
    if (o0 == n && o1 == n) {
        main_stream->parallel_for(range, [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            unary_mul_flat_kernel(x, g, dst, k, item_ct1, op);
        });
        return;
    }

    // 32-bit fastdiv, exact only below 2^31; quant_tensor_sycl_can_fuse() already declined past that
    QUANT_TENSOR_ASSERT(k < ((int64_t) 1 << 31));
    const sycl::uint3 n_fd = init_fastdiv_values((uint32_t) n);
    main_stream->parallel_for(range, [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
        unary_mul_strided_kernel(x, g, dst, k, n_fd, o0, o1, item_ct1, op);
    });
}

// ADD(bias) + UNARY + MUL(scale) with both broadcast over dim 0, the delta-net alpha gate:
// dst[i] = op(a[i] + bias[i % ne0]) * scale[i % ne0]. k == ne0 makes that the flat index.
template<typename F>
static void add_unary_mul_flat_kernel(const float * a, const float * bias, const float * scale, float * dst,
                                      const int64_t k, const sycl::nd_item<1> &item_ct1, F op) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = op(a[i] + bias[i]) * scale[i];
    }
}

template<typename F>
static void add_unary_mul_bcast_kernel(const float * a, const float * bias, const float * scale, float * dst,
                                       const int64_t k, const sycl::uint3 ne0_fd, const sycl::nd_item<1> &item_ct1, F op) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        const uint32_t h = fastmodulo((uint32_t) i, ne0_fd);
        dst[i] = op(a[i] + bias[h]) * scale[h];
    }
}

template<typename F>
static void add_unary_mul_sycl(const float * a, const float * bias, const float * scale, float * dst,
                               const int64_t k, const int64_t ne0, queue_ptr main_stream, F op) {
    const size_t            num_blocks = ceil_div((size_t) k, (size_t) SYCL_GLU_BLOCK_SIZE);
    const sycl::nd_range<1> range(num_blocks * sycl::range<1>(SYCL_GLU_BLOCK_SIZE), sycl::range<1>(SYCL_GLU_BLOCK_SIZE));

    if (k == ne0) {
        main_stream->parallel_for(range, [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            add_unary_mul_flat_kernel(a, bias, scale, dst, k, item_ct1, op);
        });
        return;
    }

    // 32-bit fastdiv, exact only below 2^31; quant_tensor_sycl_can_fuse() already declined past that
    QUANT_TENSOR_ASSERT(k < ((int64_t) 1 << 31));
    const sycl::uint3 ne0_fd = init_fastdiv_values((uint32_t) ne0);
    main_stream->parallel_for(range, [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
        add_unary_mul_bcast_kernel(a, bias, scale, dst, k, ne0_fd, item_ct1, op);
    });
}

namespace quant_tensor_sycl_detail {
static void acc_f32_sycl(const char *x, const char *y, float *dst,
                         const int64_t n_elements,
                         const int64_t ne0, const int64_t ne1, const int64_t ne2,
                         const int64_t nb00, const int64_t nb01, const int64_t nb02, const int64_t nb03,
                         const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
                         const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13,
                         const int64_t s1, const int64_t s2, const int64_t s3,
                         const int64_t offset, queue_ptr stream) {
    const int num_blocks = (n_elements + SYCL_ACC_BLOCK_SIZE - 1) / SYCL_ACC_BLOCK_SIZE;
    stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_ACC_BLOCK_SIZE),
                                           sycl::range<3>(1, 1, SYCL_ACC_BLOCK_SIZE)),
                         [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                            acc_f32(x, y, dst, n_elements,
                                ne0, ne1, ne2,
                                nb00, nb01, nb02, nb03,
                                ne10, ne11, ne12, ne13,
                                nb10, nb11, nb12, nb13,
                                s1, s2, s3, offset);
                         });
}

template<typename T>
static void arange_kernel(T * dst, const int k, T start, T step,
                         const sycl::nd_item<1> &item_ct1) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = start + static_cast<T>(i) * step;
    }
}

template<typename KernelInvoker, typename... Args>
static inline void dispatch_quant_tensor_sycl_op_unary(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst, KernelInvoker kernel_invoker, Args&&... args) {
    QUANT_TENSOR_ASSERT(dst->src[0]->type == QUANT_TENSOR_TYPE_F32 || dst->src[0]->type == QUANT_TENSOR_TYPE_F16 || dst->src[0]->type == QUANT_TENSOR_TYPE_BF16);
    QUANT_TENSOR_ASSERT(dst->type == QUANT_TENSOR_TYPE_F32 || dst->type == QUANT_TENSOR_TYPE_F16 || dst->type == QUANT_TENSOR_TYPE_BF16);
    QUANT_TENSOR_ASSERT(dst->src[0]->type == dst->type);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(quant_tensor_sycl_set_device(ctx.device));
    switch (dst->type) {
        case QUANT_TENSOR_TYPE_F16:
            {
                auto data_pts = cast_data<sycl::half>(dst);
                kernel_invoker(data_pts.src, data_pts.dst, (int)quant_tensor_nelements(dst->src[0]), main_stream, std::forward<Args>(args)...);
                break;
            }
#ifdef QUANT_TENSOR_SYCL_HAS_BF16
        case QUANT_TENSOR_TYPE_BF16:
            {
                auto data_pts = cast_data<sycl::ext::oneapi::bfloat16>(dst);
                kernel_invoker(data_pts.src, data_pts.dst, (int)quant_tensor_nelements(dst->src[0]), main_stream, std::forward<Args>(args)...);
                break;
            }
#endif
        case QUANT_TENSOR_TYPE_F32:
            {
                auto data_pts = cast_data<float>(dst);
                kernel_invoker(data_pts.src, data_pts.dst, (int)quant_tensor_nelements(dst->src[0]), main_stream, std::forward<Args>(args)...);
                break;
            }
        default:
            QUANT_TENSOR_ABORT("QUANT_TENSOR tensor type not supported!\n");
    }
}

template<typename KernelInvoker, typename... Args>
static inline void dispatch_quant_tensor_sycl_op_fused_glu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst, KernelInvoker kernel_invoker, Args&&... args) {
    QUANT_TENSOR_ASSERT(dst->src[0]->type == QUANT_TENSOR_TYPE_F32 || dst->src[0]->type == QUANT_TENSOR_TYPE_F16);
    QUANT_TENSOR_ASSERT(dst->type == QUANT_TENSOR_TYPE_F32 || dst->type == QUANT_TENSOR_TYPE_F16);
    QUANT_TENSOR_ASSERT(dst->src[0]->type == dst->type);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(quant_tensor_sycl_set_device(ctx.device));
    const quant_tensor_tensor * src0 = dst->src[0];
    const quant_tensor_tensor * src1 = dst->src[1];
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;;
    QUANT_TENSOR_ASSERT(dst->ne[0] == nc);
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_1(dst->src[0]));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(dst));
    // The fused GLU kernels index with 32-bit fastdiv, which is exact only for indices below
    // 2^31. A dst that large is ~8 GB at f32, and the grid sizing already narrows to 32 bits,
    // so assert the bound rather than carry a second code path for it.
    QUANT_TENSOR_ASSERT(quant_tensor_nelements(dst) < ((int64_t) 1 << 31));
    const int32_t swapped = ((const int32_t *) dst->op_params)[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    if (src1) {
        QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_1(src1));
        QUANT_TENSOR_ASSERT(src1->nb[0] == quant_tensor_element_size(src1));
        QUANT_TENSOR_ASSERT(src1->ne[0] == nc);
        QUANT_TENSOR_ASSERT(src0->type == src1->type);
    }
    switch (dst->type) {
        case QUANT_TENSOR_TYPE_F16:
            {
                sycl::half * src0_p = (sycl::half *) src0_d;
                sycl::half * src1_p = (sycl::half *) src1_d;

                    if (!src1) {
                        src0_p += swapped ? nc : 0;
                        src1_p += swapped ? 0 : nc;
                    }
                kernel_invoker(src0_p,
                               src1_p,
                               (sycl::half *) dst_d,
                               quant_tensor_nelements(dst),
                               nc,
                               src0_o / sizeof(sycl::half),
                               src1_o / sizeof(sycl::half),
                               main_stream,
                               std::forward<Args>(args)...);
                break;
            }
        case QUANT_TENSOR_TYPE_F32:
            {
                float * src0_p = (float *) src0_d;
                float * src1_p = (float *) src1_d;

                    if (!src1) {
                        src0_p += swapped ? nc : 0;
                        src1_p += swapped ? 0 : nc;
                    }

                kernel_invoker(src0_p,
                               src1_p,
                               (float *) dst_d,
                               quant_tensor_nelements(dst),
                               nc,
                               src0_o / sizeof(float),
                               src1_o / sizeof(float),
                               main_stream,
                               std::forward<Args>(args)...);
                break;
            }
        default:
            QUANT_TENSOR_ABORT("QUANT_TENSOR tensor type not supported!\n");
    }
}

template<typename F>
static inline void quant_tensor_sycl_op_unary(
        quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst, F func) {

    quant_tensor_tensor * src0 = dst->src[0];

    const int64_t ne0  = dst->ne[0];
    const int64_t ne1  = dst->ne[1];
    const int64_t ne2  = dst->ne[2];

    const size_t  nb0  = src0->nb[0];
    const size_t  nb1  = src0->nb[1];
    const size_t  nb2  = src0->nb[2];
    const size_t  nb3  = src0->nb[3];

    const size_t  nbd0 = dst->nb[0];
    const size_t  nbd1 = dst->nb[1];
    const size_t  nbd2 = dst->nb[2];
    const size_t  nbd3 = dst->nb[3];

    // Hot unary ops (FFN/GDN silu, sigmoid, ...) run on contiguous tensors;
    // skip the strided index math entirely for them.
    const bool contiguous = quant_tensor_is_contiguous(src0) && quant_tensor_is_contiguous(dst);

    quant_tensor_sycl_detail::dispatch_quant_tensor_sycl_op_unary(ctx, dst,
        [=](const auto* src, auto* dst_ptr, int k_elements, queue_ptr stream) {

            const int num_blocks = ceil_div(k_elements, 256);

            if (contiguous) {
                stream->parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(256),
                                      sycl::range<1>(256)),
                    [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        unary_op_flat_kernel(src, dst_ptr, k_elements, item_ct1, func);
                    });
            } else {
                // Launch-invariant divisors: compute the magic numbers once on the host so the
                // kernel never issues an integer divide. Only the strided path needs them.
                const sycl::uint3 ne0_fd = init_fastdiv_values((uint32_t) ne0);
                const sycl::uint3 ne1_fd = init_fastdiv_values((uint32_t) ne1);
                const sycl::uint3 ne2_fd = init_fastdiv_values((uint32_t) ne2);
                stream->parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(256),
                                      sycl::range<1>(256)),
                    [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        unary_op_generic_kernel(
                            src, dst_ptr, k_elements,
                            ne0_fd, ne1_fd, ne2_fd,
                            nb0, nb1, nb2, nb3,
                            nbd0, nbd1, nbd2, nbd3,
                            item_ct1,
                            func
                        );
                    });
            }
        });
}

template<typename F>
static inline void quant_tensor_sycl_op_unary_gated(
        quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst, F func) {

    dispatch_quant_tensor_sycl_op_fused_glu(ctx, dst,
        [func](const auto * x_ptr, const auto * g_ptr, auto * dst_ptr, uint64_t k, uint64_t n, uint64_t o0, uint64_t o1, queue_ptr main_stream) {

            const uint32_t num_blocks = (uint32_t) ceil_div(k, SYCL_GLU_BLOCK_SIZE);
            const sycl::nd_range<1> launch_range(num_blocks * sycl::range<1>(SYCL_GLU_BLOCK_SIZE),
                                                 sycl::range<1>(SYCL_GLU_BLOCK_SIZE));

            // o0 == n and o1 == n make the index math the identity, so index flat
            // note: not quant_tensor_is_contiguous - a fused [gate|up] src0 is contiguous with o0 == 2n
            if (o0 == n && o1 == n) {
                main_stream->parallel_for(launch_range,
                    [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        unary_gated_op_flat_kernel(x_ptr, g_ptr, dst_ptr, k, item_ct1, func);
                    });
            } else {
                // launch-invariant divisor, and only this path needs it
                const sycl::uint3 n_fd = init_fastdiv_values((uint32_t) n);
                main_stream->parallel_for(launch_range,
                    [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        unary_gated_op_generic_kernel(x_ptr, g_ptr, dst_ptr, k, n_fd, o0, o1, item_ct1, func);
                    });
            }
        });
}


static inline void quant_tensor_sycl_op_arange(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    QUANT_TENSOR_ASSERT(dst->type == QUANT_TENSOR_TYPE_F32);
    float start, stop, step;
    memcpy(&start, dst->op_params, sizeof(float));
    memcpy(&stop, (float *) dst->op_params + 1, sizeof(float));
    memcpy(&step, (float *) dst->op_params + 2, sizeof(float));
    dpct::queue_ptr stream = ctx.stream();
    SYCL_CHECK(quant_tensor_sycl_set_device(ctx.device));
    float * dst_ptr = (float *)dst->data;
    const int k = (int)quant_tensor_nelements(dst);
    const int num_blocks = ceil_div(k, SYCL_ARANGE_BLOCK_SIZE);
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(SYCL_ARANGE_BLOCK_SIZE),
                          sycl::range<1>(SYCL_ARANGE_BLOCK_SIZE)),
        [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            arange_kernel(dst_ptr, k, start, step, item_ct1);
        });
}

} // namespace quant_tensor_sycl_detail



static inline void quant_tensor_sycl_op_sgn(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [](auto x) {
        return op_sgn(x);
    });
}


static inline void quant_tensor_sycl_op_abs(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [](auto x) {
        return op_abs(x);
    });
}

static inline void quant_tensor_sycl_op_elu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [](auto x) {
        return op_elu(x);
    });
}
static inline void quant_tensor_sycl_op_silu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [](auto x) {
        return op_silu(x);
    });
}

static inline void quant_tensor_sycl_op_gelu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [](auto x) {
        return op_gelu(x);
    });
}

static inline void quant_tensor_sycl_op_gelu_quick(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [](auto x) {
        return op_gelu_quick(x);
    });
}

static inline void quant_tensor_sycl_op_gelu_erf(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [](auto x) {
        return op_gelu_erf(x);
    });
}

static inline void quant_tensor_sycl_op_tanh(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [](auto x) {
        return op_tanh(x);
    });
}

static inline void quant_tensor_sycl_op_relu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [](auto x) {
        return op_relu(x);
    });
}

static inline void quant_tensor_sycl_op_hardsigmoid(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [](auto x) {
        return op_hardsigmoid(x);
    });
}

static inline void quant_tensor_sycl_op_hardswish(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [](auto x) {
        return op_hardswish(x);
    });
}

static inline void quant_tensor_sycl_op_exp(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [](auto x) {
        return op_exp(x);
    });
}

static inline void quant_tensor_sycl_op_expm1(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [](auto x) {
        return op_expm1(x);
    });
}

static inline void quant_tensor_sycl_op_log(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::dispatch_quant_tensor_sycl_op_unary(ctx, dst,
        [](const auto* src, auto* dst_ptr, int k_elements, queue_ptr stream) {
            const int num_blocks = ceil_div(k_elements, SYCL_EXP_BLOCK_SIZE); // Using EXP block size
            stream->parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(SYCL_EXP_BLOCK_SIZE),
                                  sycl::range<1>(SYCL_EXP_BLOCK_SIZE)),
                [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    unary_op_log_kernel(src, dst_ptr, k_elements, item_ct1);
                });
        });
}

static inline void quant_tensor_sycl_op_softplus(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [](auto x) {
        return op_softplus(x);
    });
}

static inline void quant_tensor_sycl_op_neg(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [](auto x) {
        return op_neg(x);
    });
}


static inline void quant_tensor_sycl_op_step(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [](auto x) {
        return op_step(x);
    });
}

static inline void quant_tensor_sycl_op_sigmoid(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [](auto x) {
        return op_sigmoid(x);
    });
}

static inline void quant_tensor_sycl_op_sqrt(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::dispatch_quant_tensor_sycl_op_unary(ctx, dst,
        [](const auto* src, auto* dst_ptr, int k_elements, queue_ptr stream) {
            const int num_blocks = ceil_div(k_elements, SYCL_SQRT_BLOCK_SIZE);
            stream->parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(SYCL_SQRT_BLOCK_SIZE),
                                  sycl::range<1>(SYCL_SQRT_BLOCK_SIZE)),
                [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    unary_op_sqrt_kernel(src, dst_ptr, k_elements, item_ct1);
                });
        });
}

static inline void quant_tensor_sycl_op_sin(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::dispatch_quant_tensor_sycl_op_unary(ctx, dst,
        [](const auto* src, auto* dst_ptr, int k_elements, queue_ptr stream) {
            const int num_blocks = ceil_div(k_elements, SYCL_SIN_BLOCK_SIZE);
            stream->parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(SYCL_SIN_BLOCK_SIZE),
                                  sycl::range<1>(SYCL_SIN_BLOCK_SIZE)),
                [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    unary_op_sin_kernel(src, dst_ptr, k_elements, item_ct1);
                });
        });
}

static inline void quant_tensor_sycl_op_cos(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::dispatch_quant_tensor_sycl_op_unary(ctx, dst,
        [](const auto* src, auto* dst_ptr, int k_elements, queue_ptr stream) {
            const int num_blocks = ceil_div(k_elements, SYCL_SIN_BLOCK_SIZE); // Using SIN block size
            stream->parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(SYCL_SIN_BLOCK_SIZE),
                                  sycl::range<1>(SYCL_SIN_BLOCK_SIZE)),
                [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    unary_op_cos_kernel(src, dst_ptr, k_elements, item_ct1);
                });
        });
}

static inline void quant_tensor_sycl_op_leaky_relu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    float negative_slope;
    memcpy(&negative_slope, dst->op_params, sizeof(float));
    quant_tensor_sycl_detail::dispatch_quant_tensor_sycl_op_unary(ctx, dst,
        [](const auto* src, auto* dst_ptr, int k_elements, queue_ptr stream, float slope) {
            const int num_blocks = ceil_div(k_elements, SYCL_RELU_BLOCK_SIZE);
            stream->parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(SYCL_RELU_BLOCK_SIZE),
                                  sycl::range<1>(SYCL_RELU_BLOCK_SIZE)),
                [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    unary_op_leaky_relu_kernel(src, dst_ptr, k_elements, slope, item_ct1);
                });
        }, negative_slope);
}

static inline void quant_tensor_sycl_op_sqr(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::dispatch_quant_tensor_sycl_op_unary(ctx, dst,
        [](const auto* src, auto* dst_ptr, int k_elements, queue_ptr stream) {
            const int num_blocks = ceil_div(k_elements, SYCL_SQR_BLOCK_SIZE);
            stream->parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(SYCL_SQR_BLOCK_SIZE),
                                  sycl::range<1>(SYCL_SQR_BLOCK_SIZE)),
                [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    unary_op_sqr_kernel(src, dst_ptr, k_elements, item_ct1);
                });
        });
}

static inline void quant_tensor_sycl_op_clamp(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    const float min_val = quant_tensor_get_op_params_f32(dst, 0);
    const float max_val = quant_tensor_get_op_params_f32(dst, 1);
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [min_val, max_val](auto x) {
        return op_clamp(x, min_val, max_val);
    });
}

static inline void quant_tensor_sycl_op_xielu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    const float alpha_n = quant_tensor_get_op_params_f32(dst, 1);
    const float alpha_p = quant_tensor_get_op_params_f32(dst, 2);
    const float beta    = quant_tensor_get_op_params_f32(dst, 3);
    const float eps     = quant_tensor_get_op_params_f32(dst, 4);
    quant_tensor_sycl_detail::dispatch_quant_tensor_sycl_op_unary(ctx, dst,
        [](const auto* src, auto* dst_ptr, int k_elements, queue_ptr stream, float alpha_n_arg, float alpha_p_arg, float beta_arg, float eps_arg) {
            const int num_blocks = ceil_div(k_elements, SYCL_RELU_BLOCK_SIZE);
            stream->parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(SYCL_RELU_BLOCK_SIZE),
                                  sycl::range<1>(SYCL_RELU_BLOCK_SIZE)),
                [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    unary_op_xielu_kernel(src, dst_ptr, k_elements, alpha_n_arg, alpha_p_arg, beta_arg, eps_arg, item_ct1);
                });
        }, alpha_n, alpha_p, beta, eps);
}

static inline void quant_tensor_sycl_op_floor(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [](auto x) {
        return op_floor(x);
    });
}

static inline void quant_tensor_sycl_op_ceil(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [](auto x) {
        return op_ceil(x);
    });
}

static inline void quant_tensor_sycl_op_round(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [](auto x) {
        return op_round(x);
    });
}

static inline void quant_tensor_sycl_op_trunc(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary(ctx, dst, [](auto x) {
        return op_trunc(x);
    });
}

static inline void quant_tensor_sycl_op_acc(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor *dst) {
    const quant_tensor_tensor * src0 = dst->src[0];
    const quant_tensor_tensor * src1 = dst->src[1];

    const char  * src0_d = (const char  *) src0->data;
    const char  * src1_d = (const char  *) src1->data;
    float       * dst_d  = (float       *)  dst->data;

    dpct::queue_ptr stream = ctx.stream();

    QUANT_TENSOR_ASSERT(src0->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(src1->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT( dst->type == QUANT_TENSOR_TYPE_F32);

    QUANT_TENSOR_ASSERT(dst->nb[0] == quant_tensor_element_size(dst));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguously_allocated(dst));
    QUANT_TENSOR_ASSERT(quant_tensor_are_same_shape(src0, dst));

    const int64_t s1     = (int64_t) ((const int32_t *) dst->op_params)[0] / (int64_t) sizeof(float);
    const int64_t s2     = (int64_t) ((const int32_t *) dst->op_params)[1] / (int64_t) sizeof(float);
    const int64_t s3     = (int64_t) ((const int32_t *) dst->op_params)[2] / (int64_t) sizeof(float);
    const int64_t offset = (int64_t) ((const int32_t *) dst->op_params)[3] / (int64_t) sizeof(float);

    quant_tensor_sycl_detail::acc_f32_sycl(src0_d, src1_d, dst_d, quant_tensor_nelements(dst),
        dst->ne[0], dst->ne[1], dst->ne[2],
        src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
        src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
        src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
        s1, s2, s3, offset, stream);
}

static inline void quant_tensor_sycl_op_geglu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary_gated(ctx, dst, [](auto x) {
        return op_gelu(x);
    });
}

static inline void quant_tensor_sycl_op_reglu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary_gated(ctx, dst, [](auto x) {
        return op_relu(x);
    });
}

static inline void quant_tensor_sycl_op_swiglu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary_gated(ctx, dst, [](auto x) {
        return op_silu(x);
    });
}

// Hands `launch` the functor for the unary op of a fused unary chain. Anything else
// quant_tensor_sycl_can_fuse() has already declined, so the default is a dispatcher bug.
template<typename F>
static void dispatch_fused_unary_op(quant_tensor_unary_op uop, F && launch) {
    switch (uop) {
        case QUANT_TENSOR_UNARY_OP_SILU:     launch([](float v) { return op_silu(v); });     break;
        case QUANT_TENSOR_UNARY_OP_SIGMOID:  launch([](float v) { return op_sigmoid(v); });  break;
        case QUANT_TENSOR_UNARY_OP_SOFTPLUS: launch([](float v) { return op_softplus(v); }); break;
        default:
            QUANT_TENSOR_ABORT("fused unary chain: unsupported unary op %s", quant_tensor_unary_op_name(uop));
    }
}

// dst = op(unary_node->src[0]) * other, written straight to the MUL output, saving the
// standalone unary launch. Preconditions come from quant_tensor_sycl_can_fuse(); re-asserted here.
void quant_tensor_sycl_op_unary_mul_fused(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * unary_node, quant_tensor_tensor * mul_node) {
    scope_op_debug_print scope_dbg_print(__func__, mul_node, /*num_src=*/2);

    const quant_tensor_tensor * x = unary_node->src[0];
    const quant_tensor_tensor * g = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];

    // g is picked by elimination; quant_tensor_can_fuse()'s single-use rule rules out MUL(unary, unary)
    QUANT_TENSOR_ASSERT(g != unary_node);
    QUANT_TENSOR_ASSERT(x->type == g->type && x->type == mul_node->type);
    QUANT_TENSOR_ASSERT(quant_tensor_are_same_shape(x, g) && quant_tensor_are_same_shape(x, mul_node));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_1(x) && quant_tensor_is_contiguous_1(g));
    // dst is indexed flat
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(mul_node));

    queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(quant_tensor_sycl_set_device(ctx.device));

    const int64_t k = quant_tensor_nelements(mul_node);
    const int64_t n = mul_node->ne[0];

    const auto dispatch_type = [&](auto op) {
        switch (mul_node->type) {
            case QUANT_TENSOR_TYPE_F32:
                unary_mul_sycl((const float *) x->data, (const float *) g->data, (float *) mul_node->data,
                               k, n, x->nb[1] / sizeof(float), g->nb[1] / sizeof(float), main_stream, op);
                break;
            case QUANT_TENSOR_TYPE_F16:
                unary_mul_sycl((const sycl::half *) x->data, (const sycl::half *) g->data, (sycl::half *) mul_node->data,
                               k, n, x->nb[1] / sizeof(sycl::half), g->nb[1] / sizeof(sycl::half), main_stream, op);
                break;
            default:
                QUANT_TENSOR_ABORT("fused unary+mul: unsupported type %s", quant_tensor_type_name(mul_node->type));
        }
    };

    dispatch_fused_unary_op(quant_tensor_get_unary_op(unary_node), dispatch_type);
}

// dst = op(a + bias) * scale for an ADD + UNARY + MUL chain whose bias and scale broadcast
// over dim 0. Preconditions come from quant_tensor_sycl_can_fuse(); re-asserted here.
void quant_tensor_sycl_op_add_unary_mul_fused(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * add_node,
                                      quant_tensor_tensor * unary_node, quant_tensor_tensor * mul_node) {
    // the dst-arity convention the other fusions follow; a and bias live on add_node
    scope_op_debug_print scope_dbg_print(__func__, mul_node, /*num_src=*/2);

    const quant_tensor_tensor * a     = add_node->src[0];
    const quant_tensor_tensor * bias  = add_node->src[1];
    const quant_tensor_tensor * scale = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];

    // scale is picked by elimination; quant_tensor_can_fuse()'s single-use rule rules out MUL(unary, unary)
    QUANT_TENSOR_ASSERT(scale != unary_node);
    QUANT_TENSOR_ASSERT(a->type == QUANT_TENSOR_TYPE_F32 && bias->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(scale->type == QUANT_TENSOR_TYPE_F32 && mul_node->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(quant_tensor_are_same_shape(a, mul_node));
    // a and dst are indexed flat
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(a) && quant_tensor_is_contiguous(mul_node));
    // bias and scale are one contiguous ne0-length row each, broadcast over the outer dims
    QUANT_TENSOR_ASSERT(bias->ne[0] == a->ne[0] && scale->ne[0] == a->ne[0]);
    QUANT_TENSOR_ASSERT(quant_tensor_nrows(bias) == 1 && quant_tensor_nrows(scale) == 1);
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(bias) && quant_tensor_is_contiguous(scale));

    queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(quant_tensor_sycl_set_device(ctx.device));

    const auto dispatch_op = [&](auto op) {
        add_unary_mul_sycl((const float *) a->data, (const float *) bias->data, (const float *) scale->data,
                           (float *) mul_node->data, quant_tensor_nelements(mul_node), mul_node->ne[0], main_stream, op);
    };

    dispatch_fused_unary_op(quant_tensor_get_unary_op(unary_node), dispatch_op);
}

__dpct_inline__ float quant_tensor_sycl_op_swiglu_oai_single(float x, float g, float alpha = 1.702f, float limit = 7.0f) {
    x = sycl::fmin(x, limit);
    g = sycl::fmax(sycl::fmin(g, limit), -limit);

    float out_glu = x / (1.0f + sycl::native::exp(-x * alpha));
    out_glu = out_glu * (1.0f + g);
    return out_glu;
}

template <typename T>
static void swiglu_oai_kernel(const T * x, const T * g, T * dst, const int64_t k,
                              const int64_t n, const int64_t o0, const int64_t o1,
                              float alpha, float limit, sycl::nd_item<3> item_ct1) {
    const int64_t i = int64_t(item_ct1.get_local_range(2)) * item_ct1.get_group(2) + item_ct1.get_local_id(2);

    if (i >= k) {
        return;
    }

    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    float xi = x[j0];
    float gi = g[j1];

    dst[i] = quant_tensor_sycl_op_swiglu_oai_single(xi, gi, alpha, limit);
}

template <typename T>
static void swiglu_oai_sycl(const T *       x,
                            const T *       g,
                            T *             dst,
                            const int64_t   k,
                            const int64_t   n,
                            const int64_t   o0,
                            const int64_t   o1,
                            const float     alpha,
                            const float     limit,
                            dpct::queue_ptr stream) {
    const int64_t num_blocks = (k + SYCL_GLU_BLOCK_SIZE - 1) / SYCL_GLU_BLOCK_SIZE;
    stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_GLU_BLOCK_SIZE),
                                           sycl::range<3>(1, 1, SYCL_GLU_BLOCK_SIZE)),
                         [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             swiglu_oai_kernel(x, g, dst, k, n, o0, o1, alpha, limit, item_ct1);
                         });
}

static void quant_tensor_sycl_op_swiglu_oai(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    const quant_tensor_tensor * src0 = dst->src[0];
    const quant_tensor_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    dpct::queue_ptr     stream = ctx.stream();

    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_1(src0));
    QUANT_TENSOR_ASSERT(src0->nb[0] == quant_tensor_element_size(src0));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(dst));
    QUANT_TENSOR_ASSERT(src0->type == QUANT_TENSOR_TYPE_F32 || src0->type == QUANT_TENSOR_TYPE_F16);
    QUANT_TENSOR_ASSERT(src0->type == dst->type);
    QUANT_TENSOR_ASSERT(dst->ne[0] == nc);
    QUANT_TENSOR_ASSERT(quant_tensor_nrows(dst) == quant_tensor_nrows(src0));

    if (src1) {
        QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_1(src1));
        QUANT_TENSOR_ASSERT(src1->nb[0] == quant_tensor_element_size(src1));
        QUANT_TENSOR_ASSERT(src1->ne[0] == nc);
        QUANT_TENSOR_ASSERT(src0->type == src1->type);
    }

    const int32_t swapped = quant_tensor_get_op_params_i32(dst, 1);
    const float   alpha   = quant_tensor_get_op_params_f32(dst, 2);
    const float   limit   = quant_tensor_get_op_params_f32(dst, 3);

    if (src0->type == QUANT_TENSOR_TYPE_F16) {
        sycl::half * src0_p = (sycl::half *) src0_d;
        sycl::half * src1_p = (sycl::half *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        swiglu_oai_sycl(src0_p, src1_p, (sycl::half *) dst_d, quant_tensor_nelements(dst), nc, src0_o / sizeof(sycl::half),
                        src1_o / sizeof(sycl::half), alpha, limit, stream);
    } else {
        float * src0_p = (float *) src0_d;
        float * src1_p = (float *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        swiglu_oai_sycl(src0_p, src1_p, (float *) dst_d, quant_tensor_nelements(dst), nc, src0_o / sizeof(float),
                        src1_o / sizeof(float), alpha, limit, stream);
    }
}

template <typename T>
static void swiglu_clamp_kernel(const T *        gate,
                                const T *        up,
                                T *              dst,
                                const int64_t    k,
                                const int64_t    n,
                                const int64_t    o0,
                                const int64_t    o1,
                                float            limit,
                                sycl::nd_item<3> item_ct1) {
    const int64_t i = int64_t(item_ct1.get_local_range(2)) * item_ct1.get_group(2) + item_ct1.get_local_id(2);

    if (i >= k) {
        return;
    }

    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    const float gate_value = sycl::fmin((float) gate[j0], limit);
    const float up_value   = sycl::fmax(sycl::fmin((float) up[j1], limit), -limit);
    dst[i]                 = (T) (gate_value / (1.0f + sycl::native::exp(-gate_value)) * up_value);
}

template <typename T>
static void swiglu_clamp_sycl(const T *       gate,
                              const T *       up,
                              T *             dst,
                              const int64_t   k,
                              const int64_t   n,
                              const int64_t   o0,
                              const int64_t   o1,
                              float           limit,
                              dpct::queue_ptr stream) {
    const int64_t num_blocks = (k + SYCL_GLU_BLOCK_SIZE - 1) / SYCL_GLU_BLOCK_SIZE;
    stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_GLU_BLOCK_SIZE),
                                           sycl::range<3>(1, 1, SYCL_GLU_BLOCK_SIZE)),
                         [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             swiglu_clamp_kernel(gate, up, dst, k, n, o0, o1, limit, item_ct1);
                         });
}

static void quant_tensor_sycl_op_swiglu_clamp(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    const quant_tensor_tensor * src0   = dst->src[0];
    const quant_tensor_tensor * src1   = dst->src[1];
    void *              src0_d = src0->data;
    void *              src1_d = src1 ? src1->data : src0->data;
    const int64_t       src0_o = src0->nb[1];
    const int64_t       src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void *              dst_d  = dst->data;
    const int64_t       nc     = src1 ? src0->ne[0] : src0->ne[0] / 2;
    dpct::queue_ptr     stream = ctx.stream();

    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_1(src0));
    QUANT_TENSOR_ASSERT(src0->nb[0] == quant_tensor_element_size(src0));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(dst));
    QUANT_TENSOR_ASSERT(src0->type == QUANT_TENSOR_TYPE_F32 || src0->type == QUANT_TENSOR_TYPE_F16);
    QUANT_TENSOR_ASSERT(src0->type == dst->type);
    QUANT_TENSOR_ASSERT(dst->ne[0] == nc);
    QUANT_TENSOR_ASSERT(quant_tensor_nrows(dst) == quant_tensor_nrows(src0));

    if (src1) {
        QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_1(src1));
        QUANT_TENSOR_ASSERT(src1->nb[0] == quant_tensor_element_size(src1));
        QUANT_TENSOR_ASSERT(src1->ne[0] == nc);
        QUANT_TENSOR_ASSERT(src0->type == src1->type);
    }

    const int32_t swapped = quant_tensor_get_op_params_i32(dst, 1);
    const float   limit   = quant_tensor_get_op_params_f32(dst, 3);

    if (src0->type == QUANT_TENSOR_TYPE_F16) {
        sycl::half * src0_p = (sycl::half *) src0_d;
        sycl::half * src1_p = (sycl::half *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        swiglu_clamp_sycl(src0_p, src1_p, (sycl::half *) dst_d, quant_tensor_nelements(dst), nc, src0_o / sizeof(sycl::half),
                          src1_o / sizeof(sycl::half), limit, stream);
    } else {
        float * src0_p = (float *) src0_d;
        float * src1_p = (float *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        swiglu_clamp_sycl(src0_p, src1_p, (float *) dst_d, quant_tensor_nelements(dst), nc, src0_o / sizeof(float),
                          src1_o / sizeof(float), limit, stream);
    }
}

static inline void quant_tensor_sycl_op_geglu_erf(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary_gated(ctx, dst, [](auto x) {
        return op_gelu_erf(x);
    });
}

static inline void quant_tensor_sycl_op_geglu_quick(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_sycl_detail::quant_tensor_sycl_op_unary_gated(ctx, dst, [](auto x) {
        return op_gelu_quick(x);
    });
}


void quant_tensor_sycl_sqrt(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_sqrt(ctx, dst);
}

void quant_tensor_sycl_sin(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_sin(ctx, dst);
}

void quant_tensor_sycl_cos(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_cos(ctx, dst);
}

void quant_tensor_sycl_acc(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    quant_tensor_sycl_op_acc(ctx, dst);
}

void quant_tensor_sycl_gelu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_gelu(ctx, dst);
}

void quant_tensor_sycl_silu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_silu(ctx, dst);
}

void quant_tensor_sycl_gelu_quick(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_gelu_quick(ctx, dst);
}

void quant_tensor_sycl_gelu_erf(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_gelu_erf(ctx, dst);
}

void quant_tensor_sycl_tanh(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_tanh(ctx, dst);
}

void quant_tensor_sycl_relu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_relu(ctx, dst);
}

void quant_tensor_sycl_sigmoid(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_sigmoid(ctx, dst);
}

void quant_tensor_sycl_hardsigmoid(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_hardsigmoid(ctx, dst);
}

void quant_tensor_sycl_hardswish(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_hardswish(ctx, dst);
}

void quant_tensor_sycl_exp(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_exp(ctx, dst);
}

void quant_tensor_sycl_expm1(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_expm1(ctx, dst);
}

void quant_tensor_sycl_log(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_log(ctx, dst);
}

void quant_tensor_sycl_softplus(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_softplus(ctx, dst);
}

void quant_tensor_sycl_neg(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_neg(ctx, dst);
}

void quant_tensor_sycl_step(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_step(ctx, dst);
}

void quant_tensor_sycl_leaky_relu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_leaky_relu(ctx, dst);
}

void quant_tensor_sycl_sqr(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_sqr(ctx, dst);
}

void quant_tensor_sycl_clamp(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_clamp(ctx, dst);
}

void quant_tensor_sycl_xielu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_xielu(ctx, dst);
}

void quant_tensor_sycl_sgn(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_sgn(ctx, dst);
}

void quant_tensor_sycl_abs(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_abs(ctx, dst);
}

void quant_tensor_sycl_elu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_elu(ctx, dst);
}

void quant_tensor_sycl_geglu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_geglu(ctx, dst);
}

void quant_tensor_sycl_reglu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_reglu(ctx, dst);
}

void quant_tensor_sycl_swiglu(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_swiglu(ctx, dst);
}

void quant_tensor_sycl_swiglu_oai(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_swiglu_oai(ctx, dst);
}

void quant_tensor_sycl_swiglu_clamp(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_swiglu_clamp(ctx, dst);
}

void quant_tensor_sycl_geglu_erf(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_geglu_erf(ctx, dst);
}

void quant_tensor_sycl_geglu_quick(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_geglu_quick(ctx, dst);
}

void quant_tensor_sycl_arange(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/0);
    quant_tensor_sycl_detail::quant_tensor_sycl_op_arange(ctx, dst);
}

void quant_tensor_sycl_floor(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_floor(ctx, dst);
}

void quant_tensor_sycl_ceil(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_ceil(ctx, dst);
}

void quant_tensor_sycl_round(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_round(ctx, dst);
}

void quant_tensor_sycl_trunc(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    quant_tensor_sycl_op_trunc(ctx, dst);
}
