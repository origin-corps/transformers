#include "quant_tensor_impl.h"
#include "opt-step-adamw.cuh"

#include <cstdint>

static __global__ void opt_step_adamw_f32(
    float * __restrict__ x, const float * __restrict__ g, float * __restrict__ g_m, float * __restrict__ g_v,
    const float * __restrict__ pars, const int64_t k) {

    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;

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

    const float gi = g[i];
    const float gmi = g_m[i]*beta1 +    gi*(1.0f - beta1);
    const float gvi = g_v[i]*beta2 + gi*gi*(1.0f - beta2);

    g_m[i] = gmi;
    g_v[i] = gvi;

    const float mh =       gmi*beta1h;
    const float vh = sqrtf(gvi*beta2h) + eps;

    x[i] = x[i]*(1.0f - alpha*wd) - alpha*mh/vh;
}

static void opt_step_adamw_f32_cuda(
    float * x, const float * g, float * g_m, float * g_v, const float * pars, const int64_t k, cudaStream_t stream) {

    const dim3 block_dims(CUDA_OPT_STEP_ADAMW_BLOCK_SIZE, 1, 1);
    const dim3 block_nums((k + CUDA_OPT_STEP_ADAMW_BLOCK_SIZE - 1) / CUDA_OPT_STEP_ADAMW_BLOCK_SIZE, 1, 1);
    opt_step_adamw_f32<<<block_nums, block_dims, 0, stream>>>(x, g, g_m, g_v, pars, k);
}

void quant_tensor_cuda_opt_step_adamw(quant_tensor_backend_cuda_context & ctx, quant_tensor_tensor * dst) {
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

    float       * src0_d         = (float       *) src0->data;
    const float * src0_grad_d    = (const float *) src0_grad->data;
    float       * src0_grad_m_d  = (float       *) src0_grad_m->data;
    float       * src0_grad_v_d  = (float       *) src0_grad_v->data;
    const float * adamw_params_d = (const float *) adamw_params->data;

    cudaStream_t stream = ctx.stream();

    const int64_t ne = quant_tensor_nelements(src0);

    opt_step_adamw_f32_cuda(src0_d, src0_grad_d, src0_grad_m_d, src0_grad_v_d, adamw_params_d, ne, stream);
}
