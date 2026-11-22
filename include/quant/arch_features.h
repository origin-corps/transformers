#pragma once
// ============================================================================
// arch_features.h — the single source of truth for CPU ISA availability
// ============================================================================
// QUANT_AVX2 / QUANT_AVX512 / QUANT_NEON are defined by the build system
// (cmake/arch.cmake runs a real CPUID probe binary on the build host, then
// cmake/compiler.cmake adds -mavx2/-mfma and -DQUANT_AVX2 together). They are
// therefore stable for every TU in the build and may be used for code gating.
//
// Do NOT derive them from __AVX2__ here. __AVX2__ is a *compiler* macro set
// only when the TU is actually compiled with -mavx2; a TU compiled without
// that flag but including this header would otherwise silently select a
// scalar path while a sibling TU selects the AVX2 one (ODR hazard), or worse,
// believe it is vectorized when it is not. The build system owns the switch.
// ============================================================================

#if defined(QUANT_AVX2) && !defined(__AVX2__)
#  if defined(_MSC_VER)
#    error "QUANT_AVX2 is defined but the TU is not compiled with /arch:AVX2"
#  else
#    error "QUANT_AVX2 is defined but the TU is not compiled with -mavx2"
#  endif
#endif

#if defined(QUANT_AVX512) && !defined(__AVX512F__)
#  if defined(_MSC_VER)
#    error "QUANT_AVX512 is defined but the TU is not compiled with /arch:AVX512"
#  else
#    error "QUANT_AVX512 is defined but the TU is not compiled with -mavx512f"
#  endif
#endif
