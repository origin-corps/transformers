# fusion-common: shared/common layer (params core, fusion_json wrapper over
# the vendored JSON library, Jinja engine, chat templates, sampling +
# speculative pure logic, schema->GBNF text generation, arg parsing, log,
# console, subproc, HTTP wrapper, download/HF-cache/preset/fit/file-lock,
# ngram engines, PEG parser, build-info).
# Fusion change notice: new Fusion-authored build target; sources are the
# per-file adapted translations listed in docs/fusion-common.md.
# Link discipline (recorded decision): the vendored JSON library and the
# vendored HTTP library are linked PRIVATE - the public headers are the
# fusion_json wrapper and the fusion_http string helpers (the client
# factory header is internal and documented as such).

find_package(Threads REQUIRED)

add_subdirectory(${CMAKE_SOURCE_DIR}/third_party/fusion-json ${CMAKE_BINARY_DIR}/third_party/fusion-json)
add_subdirectory(${CMAKE_SOURCE_DIR}/third_party/cpp-httplib ${CMAKE_BINARY_DIR}/third_party/cpp-httplib)
if(NOT TARGET fusion_subprocess)
  add_subdirectory(${CMAKE_SOURCE_DIR}/third_party/subprocess ${CMAKE_BINARY_DIR}/third_party/subprocess)
endif()

# Generated build-info header/cpp: Fusion project version only, no git scraping.
set(FUSION_BUILD_NUMBER 110)
set(FUSION_BUILD_COMMIT "transformers-fusion-${PROJECT_VERSION}")
set(BUILD_COMPILER "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
set(BUILD_TARGET "${CMAKE_SYSTEM_PROCESSOR}-${CMAKE_SYSTEM_NAME}")
configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/fusion_build_info.h.in
  ${CMAKE_CURRENT_BINARY_DIR}/fusion_build_info.h @ONLY)
configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/fusion_build_info.cpp.in
  ${CMAKE_CURRENT_BINARY_DIR}/fusion_build_info.cpp @ONLY)

add_library(fusion-common STATIC
  fusion_unicode.cpp
  fusion_json.cpp
  fusion_log.cpp
  fusion_file_lock.cpp
  fusion_trie.cpp
  fusion_json_schema.cpp
  fusion_schema_grammar.cpp
  fusion_console.cpp
  fusion_subproc.cpp
  fusion_http.cpp
  fusion_ngram_cache.cpp
  fusion_ngram_map.cpp
  fusion_ngram_mod.cpp
  fusion_hf_cache.cpp
  fusion_download.cpp
  fusion_peg_parser.cpp
  fusion_arg.cpp
  fusion_preset.cpp
  fusion_common.cpp
  fusion_sampling.cpp
  fusion_speculative.cpp
  fusion_chat.cpp
  jinja/lexer.cpp
  jinja/parser.cpp
  jinja/runtime.cpp
  jinja/value.cpp
  jinja/string.cpp
  jinja/caps.cpp
  ${CMAKE_CURRENT_BINARY_DIR}/fusion_build_info.cpp
)

set_target_properties(fusion-common PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  OUTPUT_NAME fusion-common)
if(BUILD_SHARED_LIBS)
  set_property(TARGET fusion-common PROPERTY POSITION_INDEPENDENT_CODE ON)
endif()

target_include_directories(fusion-common PUBLIC
  $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_include_directories(fusion-common PRIVATE
  ${CMAKE_SOURCE_DIR}/include/fusion/common)

# Vendored JSON library: PRIVATE (wrapper decision, see header of this file).
target_link_libraries(fusion-common PRIVATE fusion_json_vendor)
# .quant draft auto-detection (E-121): QuantReader (QUA1/FQM1) + wire
# reader (QW01) for speculative type inference from .quant drafts.
target_link_libraries(fusion-common PRIVATE quant_format quant_model_wire)
# Vendored HTTP library: PRIVATE. fusion_http.h is an internal header; its
# pure-string helpers are the documented public surface.
target_link_libraries(fusion-common PRIVATE httplib)
# Vendored single-header subprocess: header is included by fusion_subproc.h,
# so its include dir propagates, but no code is compiled from it.
target_link_libraries(fusion-common PUBLIC fusion_subprocess)
target_link_libraries(fusion-common PUBLIC Threads::Threads)
if(WIN32)
  target_link_libraries(fusion-common PUBLIC ws2_32)
endif()
target_compile_definitions(fusion-common PUBLIC FUSION_SUBPROCESS=1)
# The vendored subprocess header's platform table predates Android: bionic
# provides neither posix_spawn_file_actions_addchdir spelling, so on the
# Android NDK the header's HAVE_CWD fallback selects an undeclared function.
# Android gets the fork()+exec() path (the header's documented fallback for
# platforms without that file action) and no cwd support.
if(ANDROID)
  target_compile_definitions(fusion-common PUBLIC
    SUBPROCESS_SPAWN_VIA_FORK=1
    SUBPROCESS_HAVE_CWD=0)
endif()

if(QUANT_BUILD_TESTS AND BUILD_TESTING)
  add_executable(test_fusion_common test_fusion_common.cpp)
  target_link_libraries(test_fusion_common PRIVATE fusion-common)
  add_test(NAME test_fusion_common COMMAND $<TARGET_FILE:test_fusion_common>)
  set_tests_properties(test_fusion_common PROPERTIES LABELS "common" TIMEOUT 60)
endif()
