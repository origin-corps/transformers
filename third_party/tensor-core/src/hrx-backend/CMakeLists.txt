find_package(hrx CONFIG REQUIRED)
find_package(loomc CONFIG REQUIRED)

set(QUANT_TENSOR_HRX_KERNEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernels")
set(QUANT_TENSOR_HRX_KERNELS_CPP "${CMAKE_CURRENT_BINARY_DIR}/quant-tensor-hrx-kernels.cpp")

file(GLOB_RECURSE QUANT_TENSOR_HRX_KERNEL_FILES CONFIGURE_DEPENDS "${QUANT_TENSOR_HRX_KERNEL_DIR}/*.loom")

add_custom_command(
    OUTPUT  "${QUANT_TENSOR_HRX_KERNELS_CPP}"
    COMMAND "${CMAKE_COMMAND}"
            -DKERNEL_DIR=${QUANT_TENSOR_HRX_KERNEL_DIR}
            -DOUTPUT=${QUANT_TENSOR_HRX_KERNELS_CPP}
            -P "${CMAKE_CURRENT_SOURCE_DIR}/embed-kernels.cmake"
    DEPENDS ${QUANT_TENSOR_HRX_KERNEL_FILES} "${CMAKE_CURRENT_SOURCE_DIR}/embed-kernels.cmake"
    COMMENT "Embedding HRX Loom kernels"
    VERBATIM
)

file(GLOB QUANT_TENSOR_HRX_SOURCES CONFIGURE_DEPENDS "*.cpp" "ops/*.cpp")
file(GLOB QUANT_TENSOR_HRX_HEADERS CONFIGURE_DEPENDS "*.h")

quant_tensor_add_backend_library(quant-tensor-hrx
    ${QUANT_TENSOR_HRX_HEADERS}
    ${QUANT_TENSOR_HRX_SOURCES}
    "${QUANT_TENSOR_HRX_KERNELS_CPP}"
    ../../include/quant_tensor_hrx.h
)

target_link_libraries(quant-tensor-hrx PRIVATE hrx::hrx loomc::loomc)
target_include_directories(quant-tensor-hrx PRIVATE .)
target_compile_features(quant-tensor-hrx PRIVATE cxx_std_17)
