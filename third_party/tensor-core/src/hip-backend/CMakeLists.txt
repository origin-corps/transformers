# Fusion change (upstream src/hip-backend/CMakeLists.txt @ 4b326040f9303c302abf1ab9703261be2286b167): point shared CUDA/HIP source globs at the Fusion cuda-backend dir.
if (NOT EXISTS $ENV{ROCM_PATH})
    if (NOT EXISTS /opt/rocm)
        set(ROCM_PATH /usr)
    else()
        set(ROCM_PATH /opt/rocm)
    endif()
else()
    set(ROCM_PATH $ENV{ROCM_PATH})
endif()

list(APPEND CMAKE_PREFIX_PATH  ${ROCM_PATH})
list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}/lib64/cmake")

if (NOT DEFINED CMAKE_HIP_FLAGS_DEBUG)
    set(CMAKE_HIP_FLAGS_DEBUG "-g -Xarch_device -O2 -Xarch_host -O0")
endif()

# CMake on Windows doesn't support the HIP language yet
if (WIN32)
    set(CXX_IS_HIPCC TRUE)
else()
    string(REGEX MATCH "hipcc(\.bat)?$" CXX_IS_HIPCC "${CMAKE_CXX_COMPILER}")
endif()

if (CXX_IS_HIPCC)
    if (LINUX)
        if (NOT ${CMAKE_CXX_COMPILER_ID} MATCHES "Clang")
            message(WARNING "Only LLVM is supported for HIP, hint: CXX=/opt/rocm/llvm/bin/clang++")
        endif()

        message(WARNING "Setting hipcc as the C++ compiler is legacy behavior."
                " Prefer setting the HIP compiler directly. See README for details.")
    endif()
else()
    # Forward (AMD)GPU_TARGETS to CMAKE_HIP_ARCHITECTURES.
    if(AMDGPU_TARGETS AND NOT GPU_TARGETS)
        set(GPU_TARGETS ${AMDGPU_TARGETS})
    endif()
    if(GPU_TARGETS AND NOT CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES ${GPU_TARGETS})
    endif()
    cmake_minimum_required(VERSION 3.21)
    enable_language(HIP)
endif()

find_package(hip     REQUIRED)
find_package(hipblas REQUIRED)
find_package(rocblas REQUIRED)

if (QUANT_TENSOR_HIP_RCCL)
    find_package(rccl REQUIRED)
endif()

if (${hip_VERSION} VERSION_LESS 6.3)
    message(FATAL_ERROR "At least ROCM/HIP V6.3 is required")
endif()

message(STATUS "HIP and hipBLAS found")

file(GLOB   QUANT_TENSOR_HEADERS_ROCM "../cuda-backend/*.cuh")
list(APPEND QUANT_TENSOR_HEADERS_ROCM "../../include/quant_tensor_cuda.h")

file(GLOB   QUANT_TENSOR_SOURCES_ROCM "../cuda-backend/*.cu")
file(GLOB   SRCS "../cuda-backend/template-instances/mmq*.cu")
list(APPEND QUANT_TENSOR_SOURCES_ROCM ${SRCS})
file(GLOB   SRCS "../cuda-backend/template-instances/mmf*.cu")
list(APPEND QUANT_TENSOR_SOURCES_ROCM ${SRCS})

quant_tensor_cuda_fattn_instances(${CMAKE_CURRENT_SOURCE_DIR}/../cuda-backend SRCS)
list(APPEND QUANT_TENSOR_SOURCES_ROCM ${SRCS})

quant_tensor_add_backend_library(quant-tensor-hip
                         ${QUANT_TENSOR_HEADERS_ROCM}
                         ${QUANT_TENSOR_SOURCES_ROCM}
                        )

# QT-TRACKED: do not use CUDA definitions for HIP
if (NOT QUANT_TENSOR_BACKEND_DL)
    target_compile_definitions(quant-tensor PUBLIC QUANT_TENSOR_USE_CUDA)
endif()

add_compile_definitions(QUANT_TENSOR_USE_HIP)

if (QUANT_TENSOR_CUDA_FORCE_MMQ)
    add_compile_definitions(QUANT_TENSOR_CUDA_FORCE_MMQ)
endif()

if (QUANT_TENSOR_CUDA_FORCE_CUBLAS)
    add_compile_definitions(QUANT_TENSOR_CUDA_FORCE_CUBLAS)
endif()

if (QUANT_TENSOR_CUDA_NO_PEER_COPY)
    add_compile_definitions(QUANT_TENSOR_CUDA_NO_PEER_COPY)
endif()

if (QUANT_TENSOR_HIP_GRAPHS)
    add_compile_definitions(QUANT_TENSOR_HIP_GRAPHS)
endif()

if (QUANT_TENSOR_HIP_NO_VMM)
    add_compile_definitions(QUANT_TENSOR_HIP_NO_VMM)
endif()

if (NOT QUANT_TENSOR_HIP_MMQ_MFMA)
    add_compile_definitions(QUANT_TENSOR_HIP_NO_MMQ_MFMA)
endif()

if (QUANT_TENSOR_HIP_RCCL)
    add_compile_definitions(QUANT_TENSOR_USE_NCCL) # RCCL has the same interface as NCCL.
endif()

if (QUANT_TENSOR_HIP_EXPORT_METRICS)
    set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -Rpass-analysis=kernel-resource-usage --save-temps")
endif()

if (NOT QUANT_TENSOR_CUDA_FA)
    add_compile_definitions(QUANT_TENSOR_CUDA_NO_FA)
endif()

if (CXX_IS_HIPCC)
    set_source_files_properties(${QUANT_TENSOR_SOURCES_ROCM} PROPERTIES LANGUAGE CXX)
    if (WIN32 AND CMAKE_BUILD_TYPE STREQUAL "Debug")
        # CMake on Windows doesn't support the HIP language yet.
        # Therefore we workaround debug build's failure on HIP backend this way.
        set_source_files_properties(${QUANT_TENSOR_SOURCES_ROCM} PROPERTIES COMPILE_FLAGS "-O2 -g")
    endif()
    target_link_libraries(quant-tensor-hip PRIVATE hip::device)
else()
    set_source_files_properties(${QUANT_TENSOR_SOURCES_ROCM} PROPERTIES LANGUAGE HIP)
endif()

if (QUANT_TENSOR_STATIC)
    message(FATAL_ERROR "Static linking not supported for HIP/ROCm")
endif()

if (QUANT_TENSOR_HIP_RCCL)
    target_link_libraries(quant-tensor-hip PRIVATE quant-tensor-base roc::rccl)
endif()

target_link_libraries(quant-tensor-hip PRIVATE quant-tensor-base hip::host roc::rocblas roc::hipblas)
