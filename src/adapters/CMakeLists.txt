# ============================================================================
# ADAPTER-EDITION — Subdirectory of main Transformers-Fusion project
# ----------------------------------------------------------------------------
# Links against the parent project's already-built libraries (quant_core,
# quant_format, quant_kernel, quant_model, quant_math).  Does NOT recompile parent
# sources — avoids ODR violations when built as a subdirectory.
#
# Scope: format converters (GGUF, Safetensors, PTQ) + native trainer
# (scratch + continual modes) + delta-adapter host + MTP-head trainer.
# ============================================================================
cmake_minimum_required(VERSION 3.20)
project(Transformers_Fusion_Adapter_Edition LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ── Options ────────────────────────────────────────────────────────────────
option(QUANT_ADAPTER_BUILD_TOOLS "Build adapter edition CLI tools" ON)
option(QUANT_ADAPTER_BUILD_TESTS "Build adapter edition tests" ON)

# Directory holding the parent project's already-built Release libraries
# (quant_core, quant_math, quant_format, quant_kernel, quant_model). Override with
#   -DPARENT_LIB_DIR=<absolute path to parent build Release dir>
set(PARENT_LIB_DIR "" CACHE PATH "Parent project Release lib directory")
if(NOT PARENT_LIB_DIR)
    set(PARENT_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../build_verify/Release")
endif()
foreach(_quant_lib quant_core quant_math quant_format quant_kernel quant_model)
    if(NOT TARGET ${_quant_lib})
        add_library(${_quant_lib} STATIC IMPORTED)
        set_target_properties(${_quant_lib} PROPERTIES
            IMPORTED_LOCATION "${PARENT_LIB_DIR}/${_quant_lib}.lib")
    endif()
endforeach()

# ── Library: quant_adapter ───────────────────────────────────────────────────
# Adapter bridge implementations + continual trainer + delta adapter + MTP heads
set(ADAPTER_SOURCES
    "src/adapter_core.cpp"
    "src/ptq_bridge.cpp"
    "src/gguf_bridge.cpp"
    "src/gguf_runtime.cpp"
    "src/safetensors_bridge.cpp"
    "src/convert_matrix.cpp"
    "src/continual_trainer.cpp"
    "src/delta_adapter.cpp"
    "src/mtp_head_trainer.cpp"
    "src/model_wire.cpp"
    "src/quant_wire.cpp"
    "src/hf_model_converter.cpp"
)

add_library(quant_adapter STATIC ${ADAPTER_SOURCES})
target_include_directories(quant_adapter PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/adapters>
)
target_link_libraries(quant_adapter PUBLIC
    quant_core
    quant_math
    quant_format
    quant_kernel
    quant_model
)
# model_wire.cpp/quant_wire.cpp compiled into this archive call
# quant::wire_tensor_expected_bytes (src/model/wire_dequant.cpp);
# executables pulling those members need the symbol on the link line.
if(TARGET quant_wire_dequant)
    target_link_libraries(quant_adapter PUBLIC quant_wire_dequant)
endif()
# HF converter consumes the third_party checkpoint-format adapters
# (GPTQ/AWQ/bitsandbytes/FP8 input-side dequantizers). Guarded: in a
# standalone adapters-tree configure the parent project may not have
# added the target yet.
if(TARGET quant_format_adapters)
    target_link_libraries(quant_adapter PUBLIC quant_format_adapters)
endif()
# convert_matrix dequantizes wire tensors for safetensors export.
if(TARGET quant_wire_dequant)
    target_link_libraries(quant_adapter PRIVATE quant_wire_dequant)
endif()
if(MSVC)
    target_compile_options(quant_adapter PRIVATE /W3 /utf-8 /DNOMINMAX)
else()
    target_compile_options(quant_adapter PRIVATE -Wall -Wextra)
endif()

# ── CLI tools ──────────────────────────────────────────────────────────────
if(QUANT_ADAPTER_BUILD_TOOLS)
    function(add_adapter_tool name src)
        if(TARGET ${name})
            return()
        endif()
        add_executable(${name} ${src} ${ARGN})
        target_include_directories(${name} PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
        )
        target_link_libraries(${name} PRIVATE quant_adapter)
        # D-2 build exposure: windows.h defines min/max macros that break
        # std::min/std::max. MSVC gets /DNOMINMAX above, but clang-cl is not
        # CMake's MSVC, so define NOMINMAX for every compiler/tool.
        target_compile_definitions(${name} PRIVATE NOMINMAX)
        if(MSVC)
            target_compile_options(${name} PRIVATE /W3 /utf-8 /DNOMINMAX)
        endif()
    endfunction()

    add_adapter_tool(hf_to_model_wire "tools/hf_to_model_wire.cpp")
    add_adapter_tool(quant_ptq    "tools/quant_ptq.cpp")
    add_adapter_tool(quant_adapt  "tools/quant_adapt.cpp")
    add_adapter_tool(quant_import "tools/quant_import.cpp")
    add_adapter_tool(quant_to_safetensors "tools/quant_to_safetensors.cpp")
    add_adapter_tool(quant_to_gguf "tools/quant_to_gguf.cpp")
    add_adapter_tool(quant_convert_any "tools/quant_convert_any.cpp")
    add_adapter_tool(bench_compare "tools/bench_compare.cpp")
    add_adapter_tool(bench_full "tools/bench_full.cpp")
    add_adapter_tool(bench_ollama_comparison "tools/bench_ollama_comparison.cpp")
    add_adapter_tool(bench_bitnet_comparison "tools/bench_bitnet_comparison.cpp")
    add_adapter_tool(bench_quant_loss "tools/bench_quant_loss.cpp")
    add_adapter_tool(bench_industry_real "tools/bench_industry_real.cpp")
    add_adapter_tool(probe_grp "tools/probe_grp.cpp")
    add_adapter_tool(probe_search "tools/probe_search.cpp")
    add_adapter_tool(probe_t4 "tools/probe_t4.cpp")
    add_adapter_tool(quant_verify_roundtrip "tools/quant_verify_roundtrip.cpp")
    add_adapter_tool(quant_refcheck "tools/quant_refcheck.cpp" "../../src/server/json_parser.cpp")
    add_adapter_tool(dump_quant "tools/dump_quant.cpp")
    add_adapter_tool(quant_chat "tools/quant_chat.cpp" "tools/qwen35_engine.cpp"
        "../../src/tokenizer/qwen35_tokenizer.cpp" "../../src/server/json_parser.cpp")
    if(MSVC)
        target_compile_options(quant_chat PRIVATE /O2 /arch:AVX2)
    endif()
    add_adapter_tool(quant_ppl "tools/quant_ppl.cpp" "tools/qwen35_engine.cpp"
        "../../src/tokenizer/qwen35_tokenizer.cpp" "../../src/server/json_parser.cpp")
    if(MSVC)
        target_compile_options(quant_ppl PRIVATE /O2 /arch:AVX2)
    endif()
    # Universal (non-qwen35) routing for quant_chat/quant_ppl goes
    # through the model-server runtime; link it only when the parent
    # project built it (QUANT_BUILD_MODEL_SERVER=ON). Without it the
    # tools keep the Qwen35Engine-only behavior (loud load failure
    # on other archs, as before).
    if(TARGET quant_model_server)
        foreach(_uni_tool quant_chat quant_ppl)
            target_include_directories(${_uni_tool} PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}/../../src/model_server"
                "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/fusion-json/include")
            target_link_libraries(${_uni_tool} PRIVATE quant_model_server)
            target_compile_definitions(${_uni_tool} PRIVATE QUANT_CHAT_HAS_UNIVERSAL=1)
        endforeach()
    endif()
endif()

# ── Tests ──────────────────────────────────────────────────────────────────
if(QUANT_ADAPTER_BUILD_TESTS)
    enable_testing()

    add_executable(test_adapter_bridges "tests/test_adapter_bridges.cpp")
    target_include_directories(test_adapter_bridges PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
    )
    target_link_libraries(test_adapter_bridges PRIVATE quant_adapter)
    if(MSVC)
        target_compile_options(test_adapter_bridges PRIVATE /W3 /utf-8 /DNOMINMAX)
    endif()
    add_test(NAME test_adapter_bridges COMMAND test_adapter_bridges)
    set_tests_properties(test_adapter_bridges PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    )

    add_executable(test_convert_matrix "tests/test_convert_matrix.cpp")
    target_include_directories(test_convert_matrix PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
    )
    target_link_libraries(test_convert_matrix PRIVATE quant_adapter)
    if(MSVC)
        target_compile_options(test_convert_matrix PRIVATE /W3 /utf-8 /DNOMINMAX)
    endif()
    add_test(NAME test_convert_matrix COMMAND test_convert_matrix)
    set_tests_properties(test_convert_matrix PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    )

    # Hadamard fold/unfold round-trip + Qwen35Engine streaming un-rotate
    # equivalence on a synthetic tiny qwen35 blk.* GGUF (no model file needed).
    add_executable(test_qwen35_hadamard "tests/test_qwen35_hadamard.cpp"
        "tools/qwen35_engine.cpp")
    target_include_directories(test_qwen35_hadamard PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
    )
    target_link_libraries(test_qwen35_hadamard PRIVATE quant_adapter)
    if(MSVC)
        target_compile_options(test_qwen35_hadamard PRIVATE /W3 /utf-8 /DNOMINMAX)
    endif()
    add_test(NAME test_qwen35_hadamard COMMAND test_qwen35_hadamard)
    set_tests_properties(test_qwen35_hadamard PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    )
endif()
