# quant_format_adapters — Fusion-authored clean-room C++20 dequantizers for
# third-party HF checkpoint quantization formats (input-side adapters only;
# see README.md in this directory for per-format provenance). Zero vendored
# third-party code lives here: every translation unit is original Fusion
# code written from the public format specs cited in the README.
add_library(quant_format_adapters STATIC
    src/gptq/gptq_dequant.cpp
    src/awq/awq_dequant.cpp
    src/bnb-nf4/bnb_dequant.cpp
    src/fp8/fp8_dequant.cpp
    src/exl/exl_detect.cpp
    src/exl/exl3_dequant.cpp
)
add_library(quant_format_adapters_alias ALIAS quant_format_adapters)
target_include_directories(quant_format_adapters PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(quant_format_adapters PRIVATE cxx_std_20)
set_target_properties(quant_format_adapters PROPERTIES CXX_STANDARD 20)
if(MSVC)
    target_compile_options(quant_format_adapters PRIVATE /utf-8)
else()
    target_compile_options(quant_format_adapters PRIVATE -Wall -Wextra)
endif()
