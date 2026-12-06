#include "quant_tensor_backend_impl.h"
#include "quant_tensor_feats.h"

#if defined(__aarch64__) || defined(_M_ARM64)

static int quant_tensor_backend_cpu_aarch64_score() {
    int score = 1;
    const quant_tensor_feats_arch64_runtime_t af = quant_tensor_feats_get_arch64_runtime();
    QUANT_TENSOR_UNUSED(af);

#ifdef QUANT_TENSOR_USE_DOTPROD
    if (!af.has_dotprod) { return 0; }
    score += 1<<1;
#endif
#ifdef QUANT_TENSOR_USE_FP16_VECTOR_ARITHMETIC
    if (!af.has_fp16) { return 0; }
    score += 1<<2;
#endif
#ifdef QUANT_TENSOR_USE_SVE
    if (!af.has_sve) { return 0; }
    score += 1<<3;
#endif
#ifdef QUANT_TENSOR_USE_MATMUL_INT8
    if (!af.has_i8mm) { return 0; }
    score += 1<<4;
#endif
#ifdef QUANT_TENSOR_USE_SVE2
    if (!af.has_sve2) { return 0; }
    score += 1<<5;
#endif
#ifdef QUANT_TENSOR_USE_SME
    if (!af.has_sme) { return 0; }
    score += 1<<6;
#endif

    return score;
}

QUANT_TENSOR_BACKEND_DL_SCORE_IMPL(quant_tensor_backend_cpu_aarch64_score)

# endif // defined(__aarch64__) || defined(_M_ARM64)
