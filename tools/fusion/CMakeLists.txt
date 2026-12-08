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

# --- Interactive / token tools (no tensor-core needed) ----------------------
set(FUSION_JSON_PARSER ${CMAKE_SOURCE_DIR}/src/server/json_parser.cpp)

fusion_tool(fusion-tokenize tokenize.cpp ${FUSION_JSON_PARSER})
target_link_libraries(fusion-tokenize PRIVATE quant_model quant_tokenizer)

fusion_tool(fusion-completion completion.cpp ${FUSION_JSON_PARSER})
target_link_libraries(fusion-completion PRIVATE quant_model quant_tokenizer)

fusion_tool(fusion-cli cli.cpp ${FUSION_JSON_PARSER})
target_link_libraries(fusion-cli PRIVATE quant_model quant_tokenizer)

# --- Tensor-core tools (GGUF container via vendored quant-tensor) ----------
if(QUANT_TENSOR_CORE AND TARGET quant-tensor)
  # NOTE: root CMakeLists already defines fusion-imatrix (origin/main);
  # the L7 imatrix.cpp is kept in-tree but not built under the duplicate
  # target name to avoid CMP0002. Re-enable by renaming one of them.
  # The NOT TARGET guard must scope to fusion-imatrix only: root defines
  # it whenever QUANT_BUILD_TOOLS=ON, and gating the whole block on it
  # silently dropped fusion-quantize/gguf-split/export-lora/
  # cvector-generator/results/rpc from the build (and the install).
  if(NOT TARGET fusion-imatrix)
    fusion_tool(fusion-imatrix imatrix.cpp ${FUSION_JSON_PARSER})
    target_link_libraries(fusion-imatrix PRIVATE quant_model quant_tokenizer quant-tensor)
  endif()

  fusion_tool(fusion-quantize quantize.cpp)
  target_include_directories(fusion-quantize PRIVATE ${CMAKE_SOURCE_DIR}/third_party/tensor-core/include)
  target_link_libraries(fusion-quantize PRIVATE quant_model quant_tokenizer quant-tensor)

  fusion_tool(fusion-gguf-split gguf_split.cpp)
  target_include_directories(fusion-gguf-split PRIVATE ${CMAKE_SOURCE_DIR}/third_party/tensor-core/include)
  target_link_libraries(fusion-gguf-split PRIVATE quant_model quant_tokenizer quant-tensor)

  fusion_tool(fusion-export-lora export_lora.cpp)
  target_include_directories(fusion-export-lora PRIVATE ${CMAKE_SOURCE_DIR}/third_party/tensor-core/include)
  target_link_libraries(fusion-export-lora PRIVATE quant_model quant_tokenizer quant_format quant-tensor)

  fusion_tool(fusion-cvector-generator cvector_generator.cpp ${FUSION_JSON_PARSER})
  target_include_directories(fusion-cvector-generator PRIVATE ${CMAKE_SOURCE_DIR}/third_party/tensor-core/include)
  target_link_libraries(fusion-cvector-generator PRIVATE quant_model quant_tokenizer quant-tensor)

  fusion_tool(fusion-results results.cpp ${FUSION_JSON_PARSER})
  target_include_directories(fusion-results PRIVATE ${CMAKE_SOURCE_DIR}/third_party/tensor-core/include)
  target_link_libraries(fusion-results PRIVATE quant_model quant_tokenizer quant-tensor)

  fusion_tool(fusion-rpc rpc.cpp)
  target_include_directories(fusion-rpc PRIVATE ${CMAKE_SOURCE_DIR}/third_party/tensor-core/include)
  target_link_libraries(fusion-rpc PRIVATE quant_model quant_tokenizer quant-tensor)

  # RPC client<->server round-trip test (server thread + shared client probe
  # in rpc_client.h). Registered with CTest when testing is enabled by the
  # parent build; the binary is a test, not a shipped tool.
  add_executable(fusion_rpc_roundtrip_test
    ${CMAKE_SOURCE_DIR}/tests/test_fusion_rpc_roundtrip.cpp)
  set_target_properties(fusion_rpc_roundtrip_test PROPERTIES CXX_STANDARD 20
                                                             CXX_STANDARD_REQUIRED ON)
  target_include_directories(fusion_rpc_roundtrip_test PRIVATE
    ${CMAKE_SOURCE_DIR}/third_party/tensor-core/include)
  target_link_libraries(fusion_rpc_roundtrip_test PRIVATE quant-tensor)
  add_test(NAME fusion-rpc-roundtrip COMMAND fusion_rpc_roundtrip_test)
else()
  message(STATUS "fusion-imatrix/quantize/gguf-split/export-lora/cvector-generator/results/rpc: skipped (need QUANT_TENSOR_CORE=ON)")
endif()

# --- Tools-gaps closure (slice/tools-gaps) ---------------------------------
# fusion-connect: diagnostic only (the pinned upstream tree has no connect
# sources to port - a single CMakeLists that downloads an external prebuilt
# binary). No tensor-core/model deps; builds and runs standalone. See the
# header of connect.cpp and README-L7.md for the file evidence.
fusion_tool(fusion-connect connect.cpp)

# fusion-tts: needs the fusion_mtmd library (QUANT_FUSION_MTMD=ON). Real
# speech generation additionally needs a loadable backbone (the
# fusion_mtmd_text glue is real but F32/I32-only) plus real TTS weights;
# on load failure the real path exits 2 cleanly and --synthetic covers the
# landed audio surface.
if(QUANT_FUSION_MTMD AND TARGET fusion_mtmd)
  fusion_tool(fusion-tts tts.cpp)
  target_include_directories(fusion-tts PRIVATE ${CMAKE_SOURCE_DIR}/third_party/tensor-core/include)
  target_link_libraries(fusion-tts PRIVATE fusion_mtmd)
else()
  message(STATUS "fusion-tts: skipped (need QUANT_FUSION_MTMD=ON for the fusion_mtmd library)")
endif()
