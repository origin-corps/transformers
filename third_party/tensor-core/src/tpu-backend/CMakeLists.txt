# TPU backend via PJRT (libtpu).
#
# STATUS: implemented, UNVERIFIED on hardware. The translation unit
# dlopen()s libtpu.so at runtime, so building needs only the vendored
# PJRT C API header in this directory (pjrt_c_api.h, OpenXLA,
# Apache-2.0) - no libtpu installation is required at configure or
# link time. At runtime the backend needs Linux + libtpu.so (override
# the search path with the QUANT_TENSOR_TPU_LIB environment variable)
# and a TPU device; without them quant_tensor_backend_tpu_init fails
# cleanly (returns NULL) and the executor reports "no TPU device" by
# name. Supported graph ops are a documented subset (see README.md);
# everything else fails loudly by operation name before execution.

quant_tensor_add_backend_library(quant-tensor-tpu
                         tpu-backend.cpp
                        )

# Vendored PJRT C API header (same directory as this file).
target_include_directories(quant-tensor-tpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # dlopen/dlsym/dlclose for the runtime libtpu load. Empty on modern
    # glibc (2.34+), where the dl* functions live in libc.
    target_link_libraries(quant-tensor-tpu PRIVATE ${CMAKE_DL_LIBS})
endif()

message(STATUS "TPU backend: PJRT/libtpu dlopen backend (UNVERIFIED on hardware; Linux + libtpu.so required at runtime)")
