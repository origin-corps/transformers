# Fusion-native backend (new this wave): Graviton (aarch64 CPU) backend.
# HONESTY: HOST-BLOCKED on non-aarch64 hosts, UNVERIFIED on aarch64.
# AWS Graviton processors are ARM64 CPUs. This backend has no SDK to find
# and no kernels of its own: on an aarch64 host it registers a backend
# whose graph_compute delegates to a cpu-backend instance, reusing the
# existing cpu-backend ARM kernels (see graviton-backend.cpp). The
# delegation path is real-path capable by construction but has never been
# built or run on aarch64 in this wave, so it is not claimed as verified.
# On every other processor this configure fails cleanly: an x86 binary is
# never produced, labelled or shipped as a "Graviton" binary.

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" QUANT_TENSOR_GRAVITON_PROCESSOR_LWR)
if (NOT QUANT_TENSOR_GRAVITON_PROCESSOR_LWR MATCHES "^(aarch64|arm64)(_|$)")
    message(FATAL_ERROR
        "Graviton backend host-blocked: AWS Graviton is an aarch64/arm64 CPU family, but CMAKE_SYSTEM_PROCESSOR='${CMAKE_SYSTEM_PROCESSOR}'. "
        "This backend is only configurable on aarch64 hosts, where it delegates to the cpu-backend ARM kernels; "
        "no x86 binary will be produced as a Graviton binary. On aarch64 enable QUANT_TENSOR_CPU=ON (default) and retry.")
endif()

if (QUANT_TENSOR_BACKEND_DL)
    message(FATAL_ERROR
        "Graviton backend: the delegation design requires the embedded (non-dynamic-loading) cpu backend; "
        "set QUANT_TENSOR_BACKEND_DL=OFF. (Clean refusal, not a silent fallback.)")
endif()

if (NOT TARGET quant-tensor-cpu)
    message(FATAL_ERROR
        "Graviton backend requires the cpu backend target (QUANT_TENSOR_CPU=ON, the default) because it delegates to "
        "cpu-backend kernels on aarch64; the cpu backend is not enabled in this configure.")
endif()

message(STATUS
    "Graviton backend: aarch64 host detected; building registration backend delegating to cpu-backend kernels (unverified on aarch64 in this wave).")

quant_tensor_add_backend_library(quant-tensor-graviton
                         graviton-backend.cpp
                        )

target_link_libraries(quant-tensor-graviton PRIVATE quant-tensor-cpu)
