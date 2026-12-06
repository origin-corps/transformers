# tools/fusion/CMakeLists.txt - L7 Fusion tool suite (slice/l7-tools).
#
# Every executable is named fusion-* (OUTPUT_NAME). Tools that need the
# vendored tensor-core container (GGUF read/write) are only defined when
# QUANT_TENSOR_CORE=ON (the `quant-tensor` target exists); the rest of the
# suite builds against Fusion's own libraries alone. See README-L7.md for
# the per-tool landed/blocked table.

function(fusion_tool name src)
  add_executable(${name} ${src} ${ARGN})
  set_target_properties(${name} PROPERTIES OUTPUT_NAME ${name} CXX_STANDARD 20
                                           CXX_STANDARD_REQUIRED ON)
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endfunction()

# --- Measuring category (priority 1) ---------------------------------------
# Qwen35Tokenizer::load_from_dir needs JsonValue::parse, which lives in
# src/server/json_parser.cpp (same fix quant_evaluate applies).
fusion_tool(fusion-perplexity perplexity.cpp ${CMAKE_SOURCE_DIR}/src/server/json_parser.cpp)
target_link_libraries(fusion-perplexity PRIVATE quant_model quant_trainer quant_tokenizer)

fusion_tool(fusion-bench bench.cpp)
target_link_libraries(fusion-bench PRIVATE quant_model quant_tokenizer)

fusion_tool(fusion-batched-bench batched_bench.cpp)
target_link_libraries(fusion-batched-bench PRIVATE quant_model quant_tokenizer)

fusion_tool(fusion-fit-params fit_params.cpp)
target_link_libraries(fusion-fit-params PRIVATE quant_model quant_tokenizer)

fusion_tool(fusion-tuning tuning.cpp)
target_link_libraries(fusion-tuning PRIVATE quant_kernel quant_core)

if(QUANT_TENSOR_CORE AND TARGET quant-tensor)
  fusion_tool(fusion-imatrix imatrix.cpp)
  target_link_libraries(fusion-imatrix PRIVATE quant_model quant_tokenizer quant-tensor)
else()
  message(STATUS "fusion-imatrix: skipped (needs QUANT_TENSOR_CORE=ON)")
endif()
