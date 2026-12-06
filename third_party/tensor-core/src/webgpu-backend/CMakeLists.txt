cmake_minimum_required(VERSION 3.13)

find_package(Python3 REQUIRED)

# Shader locations
set(SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/wgsl-shaders")
set(SHADER_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(SHADER_HEADER "${SHADER_OUTPUT_DIR}/quant-tensor-wgsl-shaders.hpp")
file(MAKE_DIRECTORY ${SHADER_OUTPUT_DIR})

message(STATUS "Shader output dir: ${SHADER_OUTPUT_DIR}")

# Find all WGSL sources
file(GLOB WGSL_SHADER_FILES
    "${SHADER_DIR}/*.wgsl"
    "${SHADER_DIR}/*.tmpl"
)

# Generate the header using a Python script
add_custom_command(
    OUTPUT ${SHADER_HEADER}
    COMMAND ${CMAKE_COMMAND} -E echo "Embedding WGSL shaders to quant-tensor-wgsl-shaders.hpp"
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SHADER_OUTPUT_DIR}
    COMMAND ${CMAKE_COMMAND} -E env PYTHONIOENCODING=utf-8
        ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/wgsl-shaders/embed_wgsl.py
            --input_dir "${SHADER_DIR}"
            --output_file "${SHADER_HEADER}"
    DEPENDS ${WGSL_SHADER_FILES} ${CMAKE_CURRENT_SOURCE_DIR}/wgsl-shaders/embed_wgsl.py
    VERBATIM
)

add_custom_target(generate_shaders DEPENDS ${SHADER_HEADER})

quant_tensor_add_backend_library(quant-tensor-webgpu
    webgpu-backend.cpp
    ${SHADER_HEADER}
    ../../include/quant_tensor_webgpu.h
)

add_dependencies(quant-tensor-webgpu generate_shaders)

# Dawn needs C++20 (https://dawn.googlesource.com/dawn/+/refs/heads/main/docs/quickstart-cmake.md#prerequisites)
target_compile_features(quant-tensor-webgpu PRIVATE cxx_std_20)

# Disable C++20 module scanning since emscan-deps fails to find webgpu_cpp.h
set_target_properties(quant-tensor-webgpu PROPERTIES CXX_SCAN_FOR_MODULES OFF)

if(EMSCRIPTEN)
    set(EMDAWNWEBGPU_DIR "" CACHE PATH "Path to emdawnwebgpu_pkg")

    if(NOT EMDAWNWEBGPU_DIR)
        # default built-in port
        target_compile_options(quant-tensor-webgpu PRIVATE "--use-port=emdawnwebgpu")
        target_link_options(quant-tensor-webgpu INTERFACE "--use-port=emdawnwebgpu")
    else()
        # custom port
        target_compile_options(quant-tensor-webgpu PRIVATE "--use-port=${EMDAWNWEBGPU_DIR}/emdawnwebgpu.port.py")
        target_link_options(quant-tensor-webgpu INTERFACE "--use-port=${EMDAWNWEBGPU_DIR}/emdawnwebgpu.port.py")
    endif()

    if (QUANT_TENSOR_WEBGPU_JSPI)
        target_compile_options(quant-tensor-webgpu PRIVATE "-fwasm-exceptions")
        target_link_options(quant-tensor-webgpu INTERFACE "-sJSPI" "-fwasm-exceptions")
    else()
        target_compile_options(quant-tensor-webgpu PRIVATE "-fexceptions")
        target_link_options(quant-tensor-webgpu INTERFACE "-sASYNCIFY" "-exceptions")
    endif()
else()
    find_package(Dawn REQUIRED)
    set(DawnWebGPU_TARGET dawn::webgpu_dawn)
endif()

if (QUANT_TENSOR_WEBGPU_DEBUG)
    target_compile_definitions(quant-tensor-webgpu PRIVATE QUANT_TENSOR_WEBGPU_DEBUG=1)
    if(EMSCRIPTEN)
        target_link_options(quant-tensor-webgpu INTERFACE "-sASSERTIONS=2")
    endif()
endif()

if (QUANT_TENSOR_WEBGPU_CPU_PROFILE)
    target_compile_definitions(quant-tensor-webgpu PRIVATE QUANT_TENSOR_WEBGPU_CPU_PROFILE=1)
endif()

if (QUANT_TENSOR_WEBGPU_GPU_PROFILE)
    target_compile_definitions(quant-tensor-webgpu PRIVATE QUANT_TENSOR_WEBGPU_GPU_PROFILE=1)
endif()

target_include_directories(quant-tensor-webgpu PRIVATE ${SHADER_OUTPUT_DIR})
target_link_libraries(quant-tensor-webgpu PRIVATE ${DawnWebGPU_TARGET})
