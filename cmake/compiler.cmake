if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  message(STATUS "COMPILER: Clang ${CMAKE_CXX_COMPILER_VERSION}")

  add_compile_options(-Wall -Wextra -Wpedantic -fstack-protector-strong
    -Wno-unused-parameter -Wno-unused-variable -Wno-unused-function
    -Wno-missing-field-initializers -Wno-sign-compare -Wno-float-equal
    -Wno-cast-qual -Wno-unknown-argument -Wno-unused-command-line-argument)
  add_definitions(-D_CRT_SECURE_NO_WARNINGS)

  if(QUANT_SANITIZE)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
  endif()

  if(CMAKE_BUILD_TYPE STREQUAL "Release")
    add_compile_options(-O3 -DNDEBUG -D_FORTIFY_SOURCE=2)
  elseif(CMAKE_BUILD_TYPE STREQUAL "Debug")
    add_compile_options(-O0 -g -DQUANT_DEBUG)
  else()
    add_compile_options(-O2)
  endif()

  if(QUANT_AVX2)
    add_compile_options(-mavx2 -mavx -mbmi2 -mfma -mf16c)
    add_definitions(-DQUANT_AVX2)
  endif()
  if(QUANT_AVX512)
    # -mavx2/-mfma included: kernels gate AVX2/FMA intrinsics on __AVX2__
    # (predefined under -mavx512f), which does NOT imply FMA in GCC/Clang.
    add_compile_options(-mavx2 -mfma -mavx512f -mavx512bw -mavx512vl)
    add_definitions(-DQUANT_AVX512)
  endif()

elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
  message(STATUS "COMPILER: GCC ${CMAKE_CXX_COMPILER_VERSION}")
  add_compile_options(-Wall -Wextra -Wpedantic -fstack-protector-strong -Wno-unused-parameter)

  if(QUANT_SANITIZE)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
  endif()

  if(CMAKE_BUILD_TYPE STREQUAL "Release")
    # No -march=native (DEFECTS A2): it baked the BUILD host's ISA into
    # shipped binaries (SIGILL on older CPUs) and is invalid for s390x
    # GCC / meaningless when cross-compiling. SIMD selection happens via
    # the QUANT_AVX2/QUANT_AVX512 options below (-mavx2 etc.), same as
    # the Clang branch.
    add_compile_options(-O3 -DNDEBUG -D_FORTIFY_SOURCE=2)
  elseif(CMAKE_BUILD_TYPE STREQUAL "Debug")
    add_compile_options(-O0 -g -DQUANT_DEBUG)
  endif()

  if(QUANT_AVX2)
    add_compile_options(-mavx2 -mavx -mbmi2 -mfma -mf16c)
    add_definitions(-DQUANT_AVX2)
  endif()
  if(QUANT_AVX512)
    # -mavx2/-mfma included: kernels gate AVX2/FMA intrinsics on __AVX2__
    # (predefined under -mavx512f), which does NOT imply FMA in GCC/Clang.
    add_compile_options(-mavx2 -mfma -mavx512f -mavx512bw -mavx512vl)
    add_definitions(-DQUANT_AVX512)
  endif()

elseif(CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
  message(STATUS "COMPILER: MSVC")
  add_compile_options(/W3 /utf-8)
  add_definitions(-D_CRT_SECURE_NO_WARNINGS)

  # Per-config flags via string(APPEND): works for both single-config
  # (Ninja/NMake) and multi-config (Visual Studio) generators, and never
  # mixes /O2 with /RTC1 (Debug default) — MSVC rejects that combination.
  string(APPEND CMAKE_CXX_FLAGS_RELEASE " /O2 /DNDEBUG")
  string(APPEND CMAKE_CXX_FLAGS_DEBUG " /Od /Zi /DQUANT_DEBUG")

  if(QUANT_AVX2)
    # I-5 (DEFECTS): do NOT force-define __AVX2__. MSVC predefines __AVX2__
    # itself under /arch:AVX2; a manual -D silently enables AVX2 kernels in
    # TUs compiled without /arch:AVX2 (compile-time target mismatch).
    # QUANT_AVX2 stays the project-level feature macro (also emitted into
    # quant_config.h by arch.cmake). The flag goes into the per-config
    # CXX flags (same mechanism as /O2 above): the VS generator maps
    # /arch:AVX2 there to EnhancedInstructionSet=AdvancedVectorExtensions2
    # in the .vcxproj (verified 2026-12-11 minimal repro; a bare
    # add_compile_options(/arch:AVX2) does not serialize under VS).
    foreach(_cfg RELEASE RELWITHDEBINFO MINSIZEREL)
      string(APPEND CMAKE_CXX_FLAGS_${_cfg} " /arch:AVX2")
    endforeach()
    string(APPEND CMAKE_CXX_FLAGS_DEBUG " /arch:AVX2")
    add_definitions(-DQUANT_AVX2)
  endif()
  if(QUANT_AVX512)
    # Same reasoning: MSVC predefines __AVX512F__ under /arch:AVX512;
    # never force-define compiler feature macros.
    foreach(_cfg RELEASE RELWITHDEBINFO MINSIZEREL)
      string(APPEND CMAKE_CXX_FLAGS_${_cfg} " /arch:AVX512")
    endforeach()
    string(APPEND CMAKE_CXX_FLAGS_DEBUG " /arch:AVX512")
    add_definitions(-DQUANT_AVX512)
  endif()
endif()
