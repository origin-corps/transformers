#include "opt-step.hpp"

#define SYCL_OPT_STEP_BLOCK_SIZE 256

template <typename T>
static void opt_step_adamw_f32_kernel(
    T * __restrict__ x,
    const T * __restrict__ g,
    T * __restrict__ g_m,
    T * __restrict__ g_v,
    const T * __restrict__ pars,
    const int64_t k,
    const sycl::nd_item<1> & item) {

    const int64_t i = (int64_t) item.get_global_id(0);
    if (i >= k) {
        return;
    }

    const float alpha  = pars[0];
    const float beta1  = pars[1];
    const float beta2  = pars[2];
    const float eps    = pars[3];
    const float wd     = pars[4];
    const float beta1h = pars[5];
    const float beta2h = pars[6];

    const float gi  = g[i];
    const float gmi = g_m[i] * beta1 +      gi * (1.0f - beta1);
    const float gvi = g_v[i] * beta2 + gi * gi * (1.0f - beta2);

    g_m[i] = gmi;
    g_v[i] = gvi;

    const float mh = gmi * beta1h;
    const float vh = sycl::sqrt(gvi * beta2h) + eps;

    x[i] = x[i] * (1.0f - alpha * wd) - alpha * mh / vh;
}

template <typename T>
static void opt_step_sgd_f32_kernel(
    T * __restrict__ x,
    const T * __restrict__ g,
    const T * __restrict__ pars,
    const int64_t k,
    const sycl::nd_item<1> & item) {

    const int64_t i = (int64_t) item.get_global_id(0);
    if (i >= k) {
        return;
    }

    x[i] = x[i] * (1.0f - pars[0] * pars[1]) - pars[0] * g[i];
}

void quant_tensor_sycl_opt_step_adamw(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/5);

    const quant_tensor_tensor * src0         = dst->src[0];
    const quant_tensor_tensor * src0_grad    = dst->src[1];
    const quant_tensor_tensor * src0_grad_m  = dst->src[2];
    const quant_tensor_tensor * src0_grad_v  = dst->src[3];
    const quant_tensor_tensor * adamw_params = dst->src[4];

    QUANT_TENSOR_ASSERT(src0->type         == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(src0_grad->type    == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(src0_grad_m->type  == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(src0_grad_v->type  == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(adamw_params->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(src0));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(src0_grad));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(src0_grad_m));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(src0_grad_v));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(adamw_params));
    QUANT_TENSOR_ASSERT(quant_tensor_are_same_shape(src0, src0_grad));
    QUANT_TENSOR_ASSERT(quant_tensor_are_same_shape(src0, src0_grad_m));
    QUANT_TENSOR_ASSERT(quant_tensor_are_same_shape(src0, src0_grad_v));
    QUANT_TENSOR_ASSERT(quant_tensor_nelements(adamw_params) == 7);

    dpct::queue_ptr stream = ctx.stream();
    SYCL_CHECK(quant_tensor_sycl_set_device(ctx.device));

    float       * src0_d         = (float       *) src0->data;
    const float * src0_grad_d    = (const float *) src0_grad->data;
    float       * src0_grad_m_d  = (float       *) src0_grad_m->data;
    float       * src0_grad_v_d  = (float       *) src0_grad_v->data;
    const float * adamw_params_d = (const float *) adamw_params->data;

    const int64_t ne = quant_tensor_nelements(src0);
    const int64_t num_blocks = (ne + SYCL_OPT_STEP_BLOCK_SIZE - 1) / SYCL_OPT_STEP_BLOCK_SIZE;

    stream->parallel_for(
        sycl::nd_range<1>(num_blocks * SYCL_OPT_STEP_BLOCK_SIZE, SYCL_OPT_STEP_BLOCK_SIZE),
        [=](sycl::nd_item<1> item) {
            opt_step_adamw_f32_kernel(src0_d, src0_grad_d, src0_grad_m_d, src0_grad_v_d, adamw_params_d, ne, item);
        });
}

void quant_tensor_sycl_opt_step_sgd(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3);

    const quant_tensor_tensor * src0       = dst->src[0];
    const quant_tensor_tensor * src0_grad  = dst->src[1];
    const quant_tensor_tensor * sgd_params = dst->src[2];

    QUANT_TENSOR_ASSERT(src0->type      == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(src0_grad->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(sgd_params->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(src0));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(src0_grad));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(sgd_params));
    QUANT_TENSOR_ASSERT(quant_tensor_are_same_shape(src0, src0_grad));
    QUANT_TENSOR_ASSERT(quant_tensor_nelements(sgd_params) == 2);

    dpct::queue_ptr stream = ctx.stream();
    SYCL_CHECK(quant_tensor_sycl_set_device(ctx.device));

    float       * src0_d      = (float       *) src0->data;
    const float * src0_grad_d = (const float *) src0_grad->data;
    const float * sgd_params_d = (const float *) sgd_params->data;

    const int64_t ne = quant_tensor_nelements(src0);
    const int64_t num_blocks = (ne + SYCL_OPT_STEP_BLOCK_SIZE - 1) / SYCL_OPT_STEP_BLOCK_SIZE;

    stream->parallel_for(
        sycl::nd_range<1>(num_blocks * SYCL_OPT_STEP_BLOCK_SIZE, SYCL_OPT_STEP_BLOCK_SIZE),
        [=](sycl::nd_item<1> item) {
            opt_step_sgd_f32_kernel(src0_d, src0_grad_d, sgd_params_d, ne, item);
        });
}
