// Fusion change (upstream src/cpu-backend/sgemm/sgemm.h @ 4b326040f9303c302abf1ab9703261be2286b167): internal SGEMM helper renamed to Fusion quant_tensor_* naming; dir renamed from depth-2 upstream stem.
#pragma once
#include <stdint.h>
#include <stdbool.h>

#if defined(__VXE__) || defined(__VXE2__)
#include <vecintrin.h>
#endif

#ifdef _MSC_VER
#define NOINLINE __declspec(noinline)
#else
#define NOINLINE __attribute__((__noinline__))
#endif

#ifdef __cplusplus
extern "C" {
#endif

bool quant_tensor_sgemm(const struct quant_tensor_compute_params * params, int64_t, int64_t, int64_t,
                     const void *, int64_t, const void *, int64_t, void *, int64_t,
                     int, int, int);

#ifdef __cplusplus
}
#endif
