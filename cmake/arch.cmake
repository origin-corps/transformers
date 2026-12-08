# ============================================================================
# arch.cmake — CPU instruction-set detection for Transformers-Fusion
# ============================================================================
# HISTORY (2026-11-16, inference-gauntlet §7):
#   This file used to begin with `set(HAVE_AVX2 FALSE)` etc. before calling
#   check_cxx_source_compiles(). Its result variables were then "already in
#   the cache", so CMake skipped the compile tests entirely and HAVE_AVX2
#   stayed FALSE on every host. Consequence: -mavx2/-mfma were NEVER added,
#   __AVX2__ was never defined, and every `#if defined(__AVX2__)` block in
#   the repository compiled to its scalar fallback. Measured GEMM on this
#   Zen 3 host before the fix: 1.3-2.0 GFLOPS (scalar; peak > 300 GFLOPS).
#
# CONTRACT (honest, runtime-verified):
#   * x86 host, native build: an ISA is enabled ONLY if a probe binary
#     compiled by this project's compiler RUNS on this machine and exits 0
#     after executing the ISA's feature check. Compile support is not
#     evidence — every x86 compiler can *emit* AVX-512 for a CPU that SIGILLs
#     the moment it *executes* it.
#   * Cross-compiling: we cannot run target binaries, so the ISA stays OFF
#     (portable reference path) unless the user explicitly forces it with
#     -DQUANT_AVX2=ON / -DQUANT_AVX512=ON. A loud warning is printed.
#   * The probe uses runtime CPUID only; it does not need -mavx2 itself and
#     is therefore safe to build before the feature flags are decided.
#     GCC/clang: <cpuid.h> + inline xgetbv.  MSVC: __cpuidex/_xgetbv.
#   * clang-cl is NOT detected via _MSC_VER here: this project's clang++
#     (GNU driver) targets *-pc-windows-msvc and does not define _MSC_VER.
#     Use the predefined target macros (_M_X64/__x86_64__) instead.
#   * AVX2: needs the CPUID bit AND OS XSAVE of XMM+YMM state.
#   * AVX-512: needs F+BW+VL AND OS XSAVE of opmask/ZMM_Hi256/Hi16_ZMM state.
#     The Zen 3 host in this workspace has no AVX-512 and must report 0.
# ============================================================================

include(CheckCXXCompilerFlag)

# ---------------------------------------------------------------------------
# Probe source: self-contained runtime CPUID, no project headers, no -m flags.
# Exit code: bitmask of what this machine can actually execute.
#   0 -> nothing usable
#   1 -> AVX2+FMA  (project flag bundle -mavx2 -mavx -mfma -mbmi2)
#   2 -> AVX-512F/BW/VL
# ---------------------------------------------------------------------------
set(_ARCH_PROBE_SRC [=[
#include <cstdio>
#include <cstdint>

#if defined(_MSC_VER)
#  include <intrin.h>
static void cpuid(int r[4], int leaf, int sub) { __cpuidex(r, leaf, sub); }
static unsigned long long xgetbv0() { return _xgetbv(0); }
#  define CP_PLATFORM_MSVC 1
#elif defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#  include <cpuid.h>
static void cpuid(int r[4], int leaf, int sub) {
    unsigned a, b, c, d;
    __cpuid_count((unsigned)leaf, (unsigned)sub, a, b, c, d);
    r[0] = (int)a; r[1] = (int)b; r[2] = (int)c; r[3] = (int)d;
}
static unsigned long long xgetbv0() {
    unsigned lo, hi;
    __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((unsigned long long)hi << 32) | lo;
}
#  define CP_PLATFORM_GCC_H 1
#else
#  error "arch probe: unsupported target architecture"
#endif

static bool os_ok_ymm() {
    int r[4];
    cpuid(r, 1, 0);
    const bool osxsave = (r[2] & (1 << 27)) != 0;
    const bool avx     = (r[2] & (1 << 28)) != 0;
    if (!osxsave || !avx) return false;
    const unsigned long long xcr0 = xgetbv0();
    return (xcr0 & 0x6) == 0x6;               /* XMM | YMM */
}

static bool os_ok_zmm() {
    int r[4];
    cpuid(r, 1, 0);
    const bool osxsave = (r[2] & (1 << 27)) != 0;
    if (!osxsave) return false;
    const unsigned long long xcr0 = xgetbv0();
    /* SSE(1) | AVX(2) | opmask(5) | ZMM_Hi256(6) | Hi16_ZMM(7) */
    if ((xcr0 & 0xE6) != 0xE6) return false;
    int l7[4];
    cpuid(l7, 7, 0);
    const bool f  = (l7[1] & (1u << 16)) != 0;
    const bool bw = (l7[1] & (1u << 30)) != 0;
    const unsigned vl_bit = 1u << 31;       /* bit 31: avoid signed shift */
    const bool vl = ((unsigned)l7[1] & vl_bit) != 0;
    return f && bw && vl;
}

int main() {
    int probe = 0;
    int max_leaf[4];
    cpuid(max_leaf, 0, 0);
    const unsigned max = (unsigned)max_leaf[0];
    if (max >= 7) {
        int l7[4];
        cpuid(l7, 7, 0);
        const bool avx2 = (l7[1] & (1u << 5)) != 0;
        const bool fma  = (l7[1] & (1u << 12)) != 0;
        const bool bmi2 = (l7[1] & (1u << 8)) != 0;
        const bool f16c = (l7[1] & (1u << 29)) != 0;   /* half<->float */
        /* BMI2 dropped from bit1 (2026-12-08): no BMI2 intrinsics exist in
           the tree (verified by grep), and requiring the bit made AVX2=OFF
           on AVX-512 runners whose kernels still use FMA intrinsics under
           __AVX2__ — a compile-time target mismatch once -march=native
           stopped masking it. F16C stays: vec_fp32_to_fp16 uses it
           unconditionally under QUANT_AVX2. */
        if (avx2 && fma && f16c && os_ok_ymm()) probe |= 1;
        if (os_ok_zmm() && os_ok_ymm()) probe |= 2;
        /* Bit4: FMA3 alone. AVX-512 enable gates on this (not bit1, which
           bundles F16C): kernels use FMA intrinsics under __AVX2__ in
           AVX-512 builds, so FMA3 execution is the hard requirement. */
        if (fma && os_ok_ymm()) probe |= 4;
    }
    std::printf("%d\n", probe);
    return probe;
}
]=])

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# _arch_flag_ok(<flag> <out-var>): does the toolchain accept this flag?
function(_arch_flag_ok flag out_var)
  string(MAKE_C_IDENTIFIER "ARCH_ACCEPTS_${flag}" cache_var)
  check_cxx_compiler_flag("${flag}" ${cache_var})
  set(${out_var} ${${cache_var}} PARENT_SCOPE)
endfunction()

# _arch_run_probe(<source> <tag> <out-exitcode>): compile AND execute.
# Returns the probe binary's exit status (or -1 when it did not compile / was
# not run). Never caches: stale probe results after a compiler change would
# silently reintroduce the original defect.
function(_arch_run_probe probe_src tag out_var)
  set(src "${CMAKE_BINARY_DIR}/CMakeFiles/arch_probe_${tag}.cpp")
  # Use a source-file signature; the resulting binary path is
  # ${bindir}/${CMakeFiles_probe.dir}/... which we resolve below.
  set(bindir "${CMAKE_BINARY_DIR}/CMakeFiles/arch_probe_${tag}_bin")
  set(exe "${bindir}/arch_probe_${tag}${CMAKE_EXECUTABLE_SUFFIX}")
  file(WRITE "${src}" "${probe_src}")
  try_compile(compiled "${bindir}" "${src}"
              OUTPUT_VARIABLE _probe_log
              CXX_STANDARD 20
              CXX_STANDARD_REQUIRED ON
              COPY_FILE "${exe}")
  if(NOT compiled)
    message(STATUS "ARCH: ${tag} probe did NOT compile on this toolchain")
    set(${out_var} -1 PARENT_SCOPE)
    return()
  endif()
  if(NOT EXISTS "${exe}")
    # Some generators do not honour COPY_FILE; fall back to a build-and-run.
    message(STATUS "ARCH: ${tag} probe binary not produced — cannot verify")
    set(${out_var} -1 PARENT_SCOPE)
    return()
  endif()
  execute_process(COMMAND "${exe}"
                  RESULT_VARIABLE rc
                  OUTPUT_QUIET ERROR_QUIET TIMEOUT 30)
  if(NOT rc MATCHES "^[0-9]+$")
    message(STATUS "ARCH: ${tag} probe failed to run (${rc}) — ISA disabled")
    set(${out_var} -1 PARENT_SCOPE)
    return()
  endif()
  set(${out_var} ${rc} PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# Common: compile + run the CPUID probe once, then gate each ISA on its bit.
# ---------------------------------------------------------------------------
function(_arch_detect_cpu)
  if(CMAKE_CROSSCOMPILING)
    message(WARNING
      "ARCH: cross-compiling for ${CMAKE_SYSTEM_PROCESSOR} — CPUID probe cannot run. "
      "AVX2/AVX-512 are DISABLED so the binary stays portable. Re-run with "
      "-DQUANT_AVX2=ON (respectively -DQUANT_AVX512=ON) when the target CPU is known "
      "to support them; a wrong force is a SIGILL at run time, not a build error.")
  endif()

  _arch_run_probe("${_ARCH_PROBE_SRC}" "isa" probe_rc)
  if(probe_rc EQUAL -1)
    if(CMAKE_CROSSCOMPILING AND QUANT_AVX2)
      set(QUANT_AVX2 ON CACHE INTERNAL "AVX2 forced ON by user for cross target")
      message(STATUS "ARCH: AVX2 forced ON by user for cross target")
    else()
      set(QUANT_AVX2 OFF CACHE INTERNAL "AVX2 not verified")
    endif()
    if(CMAKE_CROSSCOMPILING AND QUANT_AVX512)
      set(QUANT_AVX512 ON CACHE INTERNAL "AVX-512 forced ON by user for cross target")
    else()
      set(QUANT_AVX512 OFF CACHE INTERNAL "AVX-512 not verified")
    endif()
    return()
  endif()

  # probe_rc is the bit mask of WHAT THIS CPU CAN EXECUTE, not the toolchain's
  # ability to compile. Combine: flag support (compiler) AND CPU support (run).
  if(probe_rc GREATER 0)
    math(EXPR _avx2_bit "${probe_rc} & 1")
    math(EXPR _avx512_bit "${probe_rc} & 2")
    math(EXPR _fma_bit "${probe_rc} & 4")
  else()
    set(_avx2_bit 0)
    set(_avx512_bit 0)
    set(_fma_bit 0)
  endif()

  set(_tool_avx2 TRUE)
  if(MSVC)
    _arch_flag_ok("/arch:AVX2" _ok)
    if(NOT _ok)
      set(_tool_avx2 FALSE)
    endif()
  else()
    foreach(f -mavx2 -mavx -mfma -mbmi2 -mf16c)
      _arch_flag_ok("${f}" _ok)
      if(NOT _ok)
        message(STATUS "ARCH: compiler rejects ${f} — AVX2 disabled")
        set(_tool_avx2 FALSE)
        break()
      endif()
    endforeach()
  endif()

  set(_tool_avx512 TRUE)
  if(MSVC)
    _arch_flag_ok("/arch:AVX512" _ok)
    if(NOT _ok)
      set(_tool_avx512 FALSE)
    endif()
  else()
    foreach(f -mavx512f -mavx512bw -mavx512vl)
      _arch_flag_ok("${f}" _ok)
      if(NOT _ok)
        set(_tool_avx512 FALSE)
        break()
      endif()
    endforeach()
  endif()

  if(_avx2_bit AND _tool_avx2 AND NOT CMAKE_CROSSCOMPILING)
    set(QUANT_AVX2 ON CACHE INTERNAL "AVX2+FMA: compile support AND live CPUID probe both passed")
    message(STATUS "ARCH: AVX2+FMA enabled (CPUID probe passed, toolchain accepts the flags)")
  else()
    set(QUANT_AVX2 OFF CACHE INTERNAL "AVX2 not available")
    if(NOT _tool_avx2)
      message(STATUS "ARCH: AVX2 disabled — toolchain rejects one of -mavx2/-mavx/-mfma/-mbmi2")
    elseif(CMAKE_CROSSCOMPILING)
      message(STATUS "ARCH: AVX2 disabled — cross-compiling, probe cannot run")
    else()
      message(STATUS "ARCH: AVX2 disabled — this CPU does not execute AVX2+FMA (scalar path)")
    endif()
  endif()

  # AVX512 also requires the FMA3 bit: kernel AVX2/FMA paths compile
  # under __AVX2__ (defined by -mavx512* flags) and would SIGILL/mismatch
  # on a hypothetical AVX-512-without-FMA3 CPU.
  if(_avx512_bit AND _fma_bit AND _tool_avx512 AND NOT CMAKE_CROSSCOMPILING)
    set(QUANT_AVX512 ON CACHE INTERNAL "AVX-512F/BW/VL: compile support AND live CPUID probe both passed")
    message(STATUS "ARCH: AVX-512F/BW/VL enabled (CPUID probe passed, toolchain accepts the flags)")
  else()
    set(QUANT_AVX512 OFF CACHE INTERNAL "AVX-512 not available")
    if(NOT _tool_avx512)
      message(STATUS "ARCH: AVX-512 disabled — toolchain rejects one of -mavx512f/-mavx512bw/-mavx512vl")
    elseif(CMAKE_CROSSCOMPILING)
      message(STATUS "ARCH: AVX-512 disabled — cross-compiling, probe cannot run")
    else()
      message(STATUS "ARCH: AVX-512 disabled — this CPU does not execute F+BW+VL (scalar/AVX2 path)")
    endif()
  endif()
  message(STATUS "ARCH: probe exit=${probe_rc} (1=AVX2, 2=AVX-512, 4=FMA) -> AVX2=${QUANT_AVX2} AVX512=${QUANT_AVX512}")
endfunction()

# ---------------------------------------------------------------------------
# ARM: NEON is architectural on aarch64 (no runtime probe needed for the
# scalar-vs-NEON split this project has); keep the previous behaviour but make
# it explicit and cross-compilation-safe.
# ---------------------------------------------------------------------------
function(_try_neon)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|ARM64|arm64)")
    set(QUANT_NEON ON CACHE INTERNAL "NEON is baseline on aarch64")
    message(STATUS "ARCH: NEON enabled (aarch64 baseline)")
  endif()
endfunction()

# ---------------------------------------------------------------------------
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i686|i386|X86|EM64T)")
  _arch_detect_cpu()
else()
  message(STATUS "ARCH: non-x86 host (${CMAKE_SYSTEM_PROCESSOR}) — no AVX probes")
  set(QUANT_AVX2 OFF CACHE INTERNAL "not x86")
  set(QUANT_AVX512 OFF CACHE INTERNAL "not x86")
  _try_neon()
endif()

message(STATUS "ARCH: final — AVX2=${QUANT_AVX2} AVX512=${QUANT_AVX512} NEON=${QUANT_NEON}")
