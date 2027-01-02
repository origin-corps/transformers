# tests/CMakeLists.txt — CTest integration with labels and timeouts
# Requires parent CMakeLists.txt to call add_subdirectory(tests)

# ── helper ────────────────────────────────────────────────────────
function(add_quant_test_full name src)
  set(_all_args ${ARGN})
  list(LENGTH _all_args _arg_count)
  math(EXPR _timeout_idx "${_arg_count} - 1")
  list(GET _all_args ${_timeout_idx} _timeout_val)
  list(REMOVE_AT _all_args ${_timeout_idx})
  set(deps ${_all_args})

  add_executable(${name} ${src})
  target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR}/include)
  target_link_libraries(${name} PRIVATE ${deps})
  add_test(NAME ${name} COMMAND $<TARGET_FILE:${name}>)
  set_tests_properties(${name} PROPERTIES
    WORKING_DIRECTORY $<TARGET_FILE_DIR:${name}>
    TIMEOUT ${_timeout_val}
  )
endfunction()

# ── Wave-0 helpers (fusion_build / fusion_test / fusion_test_cmd / ──────────
# fusion_build_and_test) ──────────────────────────────────────────────────────
# Translated from the pinned reference design, adapted to this tree:
# - C++20 (cxx_std_20) instead of the reference's cxx_std_17.
# - Every target also gets ${CMAKE_SOURCE_DIR}/include, matching
#   add_quant_test_full above, so portable tests include "quant/..." headers.
# - CTest label tokens are used verbatim: main, behavior, model, backend,
#   python. Existing tests keep their historical labels (core, training, ...)
#   unchanged; these helpers are additive, never a relabeling sweep.
# - Fixture semantics are preserved/passed through: FIXTURES_SETUP and
#   FIXTURES_REQUIRED (plus TIMEOUT) are accepted and set as test properties,
#   so generator/consumer test pairs keep the reference fixture contract.
# - LINK has no library default here (the reference defaults to its common
#   library); callers name the quant_* library explicitly.

function(fusion_build source)
  set(_options)
  set(_one_value)
  set(_multi_value LINK)
  cmake_parse_arguments(FUSION_BUILD "${_options}" "${_one_value}" "${_multi_value}" ${ARGN})
  set(_sources ${source} ${FUSION_BUILD_UNPARSED_ARGUMENTS})
  if(DEFINED FUSION_TEST_NAME)
    set(_target ${FUSION_TEST_NAME})
  else()
    get_filename_component(_target ${source} NAME_WE)
  endif()
  add_executable(${_target} ${_sources})
  target_compile_features(${_target} PRIVATE cxx_std_20)
  target_include_directories(${_target} PRIVATE ${CMAKE_SOURCE_DIR}/include)
  if(FUSION_BUILD_LINK)
    target_link_libraries(${_target} PRIVATE ${FUSION_BUILD_LINK})
  endif()
  if(DEFINED QUANT_TESTS_INSTALL AND QUANT_TESTS_INSTALL)
    install(TARGETS ${_target} RUNTIME)
  endif()
endfunction()

# Shared body for fusion_test / fusion_test_cmd: registers one CTest entry.
function(_fusion_add_test _command_target)
  set(_options)
  set(_one_value NAME LABEL WORKING_DIRECTORY TIMEOUT FIXTURES_SETUP FIXTURES_REQUIRED)
  set(_multi_value ARGS)
  cmake_parse_arguments(FUSION_TEST "${_options}" "${_one_value}" "${_multi_value}" ${ARGN})
  if(NOT DEFINED FUSION_TEST_LABEL)
    set(FUSION_TEST_LABEL "main")
  endif()
  if(NOT DEFINED FUSION_TEST_WORKING_DIRECTORY)
    set(FUSION_TEST_WORKING_DIRECTORY .)
  endif()
  if(DEFINED FUSION_TEST_NAME)
    set(_test_name ${FUSION_TEST_NAME})
  else()
    set(_test_name ${_command_target})
  endif()
  add_test(
    NAME ${_test_name}
    WORKING_DIRECTORY ${FUSION_TEST_WORKING_DIRECTORY}
    COMMAND ${_command_target} ${FUSION_TEST_ARGS})
  set_property(TEST ${_test_name} PROPERTY LABELS ${FUSION_TEST_LABEL})
  set_property(TEST ${_test_name} PROPERTY WORKING_DIRECTORY ${FUSION_TEST_WORKING_DIRECTORY})
  if(DEFINED FUSION_TEST_TIMEOUT)
    set_property(TEST ${_test_name} PROPERTY TIMEOUT ${FUSION_TEST_TIMEOUT})
  endif()
  if(DEFINED FUSION_TEST_FIXTURES_SETUP)
    set_property(TEST ${_test_name} PROPERTY FIXTURES_SETUP ${FUSION_TEST_FIXTURES_SETUP})
  endif()
  if(DEFINED FUSION_TEST_FIXTURES_REQUIRED)
    set_property(TEST ${_test_name} PROPERTY FIXTURES_REQUIRED ${FUSION_TEST_FIXTURES_REQUIRED})
  endif()
endfunction()

function(fusion_test target)
  _fusion_add_test($<TARGET_FILE:${target}> ${ARGN})
endfunction()

function(fusion_test_cmd target)
  _fusion_add_test(${target} ${ARGN})
endfunction()

# Builds and runs a test source file.
# Optional args: NAME LABEL WORKING_DIRECTORY TIMEOUT FIXTURES_SETUP
# FIXTURES_REQUIRED ARGS LINK (extra sources may follow the first source).
function(fusion_build_and_test source)
  set(_options)
  set(_one_value NAME LABEL WORKING_DIRECTORY TIMEOUT FIXTURES_SETUP FIXTURES_REQUIRED)
  set(_multi_value ARGS LINK)
  cmake_parse_arguments(FUSION_TEST "${_options}" "${_one_value}" "${_multi_value}" ${ARGN})
  set(_sources ${source} ${FUSION_TEST_UNPARSED_ARGUMENTS})
  if(NOT DEFINED FUSION_TEST_LABEL)
    set(FUSION_TEST_LABEL "main")
  endif()
  if(NOT DEFINED FUSION_TEST_WORKING_DIRECTORY)
    set(FUSION_TEST_WORKING_DIRECTORY .)
  endif()
  if(DEFINED FUSION_TEST_NAME)
    set(_target ${FUSION_TEST_NAME})
  else()
    get_filename_component(_target ${source} NAME_WE)
  endif()
  add_executable(${_target} ${_sources})
  target_compile_features(${_target} PRIVATE cxx_std_20)
  target_include_directories(${_target} PRIVATE ${CMAKE_SOURCE_DIR}/include)
  if(DEFINED QUANT_TESTS_INSTALL AND QUANT_TESTS_INSTALL)
    install(TARGETS ${_target} RUNTIME)
  endif()
  if(FUSION_TEST_LINK)
    target_link_libraries(${_target} PRIVATE ${FUSION_TEST_LINK})
  endif()
  add_test(
    NAME ${_target}
    WORKING_DIRECTORY ${FUSION_TEST_WORKING_DIRECTORY}
    COMMAND $<TARGET_FILE:${_target}> ${FUSION_TEST_ARGS})
  set_property(TEST ${_target} PROPERTY LABELS ${FUSION_TEST_LABEL})
  set_property(TEST ${_target} PROPERTY WORKING_DIRECTORY ${FUSION_TEST_WORKING_DIRECTORY})
  if(DEFINED FUSION_TEST_TIMEOUT)
    set_property(TEST ${_target} PROPERTY TIMEOUT ${FUSION_TEST_TIMEOUT})
  endif()
  if(DEFINED FUSION_TEST_FIXTURES_SETUP)
    set_property(TEST ${_target} PROPERTY FIXTURES_SETUP ${FUSION_TEST_FIXTURES_SETUP})
  endif()
  if(DEFINED FUSION_TEST_FIXTURES_REQUIRED)
    set_property(TEST ${_target} PROPERTY FIXTURES_REQUIRED ${FUSION_TEST_FIXTURES_REQUIRED})
  endif()
endfunction()

set(_default_timeout 60)
set(_long_timeout    300)
# test_grammar_integration: the ported reference suite is a heavy
# integration stress (35 JSON schemas + 70 grammars, per-schema string
# batteries). On CI runners it needs > 326s (observed: killed at the
# 300s TIMEOUT while still making progress), so it gets its own budget
# with headroom for slower runners; it must RUN everywhere, never be
# excluded from a profile.
set(_grammar_integration_timeout 900)

# ── core ──────────────────────────────────────────────────────────
add_quant_test_full(test_tensor     test_tensor.cpp     quant_core                              ${_default_timeout})
set_tests_properties(test_tensor     PROPERTIES LABELS "core")

# engine-TODO completion slice (docs/engine-todo-census.md): jinja UTF-8
# codepoint handling, whitespace split, case_sensitive filters, repetition.
add_quant_test_full(test_jinja_fixes test_jinja_fixes.cpp fusion-common ${_default_timeout})
set_tests_properties(test_jinja_fixes PROPERTIES LABELS "core")

# engine-TODO completion slice: eagle3 draft-model auto-detection.
add_quant_test_full(test_speculative_eagle3 test_speculative_eagle3.cpp fusion-common ${_default_timeout})
set_tests_properties(test_speculative_eagle3 PROPERTIES LABELS "core")

# engine marker round 2 (docs/engine-todo-census.md): fusion_preset::to_env().
add_quant_test_full(test_preset_env test_preset_env.cpp fusion-common ${_default_timeout})
set_tests_properties(test_preset_env PROPERTIES LABELS "core")

# engine marker round 8: docker manifest sidecar listing (E-011).
add_quant_test_full(test_docker_cache_list test_docker_cache_list.cpp fusion-common ${_default_timeout})
set_tests_properties(test_docker_cache_list PROPERTIES LABELS "core")

# ggml-TODO completion slice (docs/ggml-todo-census.md): UE4M3 rounding /
# validation, NVFP4 scale validation, vec_cvar_f32 tail widths.
# Links tensor-core libs directly, so it can only build when the
# tensor-core tree is configured (QUANT_TENSOR_CORE=ON); without the
# guard the default configure fails at generate/link time.
if(QUANT_TENSOR_CORE)
add_quant_test_full(test_ggmltodo_fixes test_ggmltodo_fixes.cpp quant-tensor quant-tensor-cpu ${_default_timeout})
set_tests_properties(test_ggmltodo_fixes PROPERTIES LABELS "core")
target_include_directories(test_ggmltodo_fixes PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/tensor-core/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/tensor-core/src
    ${CMAKE_BINARY_DIR}/third_party/tensor-core/src)
endif()

add_quant_test_full(test_math       test_math.cpp       quant_math                              ${_default_timeout})
set_tests_properties(test_math       PROPERTIES LABELS "core")

# D-6: numerical proof for the AVX2 tiled-GEMM rewrite (panel packing +
# transpose variants + activation bounds). The subsystem was dead code until
# the AVX2 enablement fix, so it had no test at all.
add_quant_test_full(test_math_tiled test_math_tiled.cpp quant_math                  ${_default_timeout})
set_tests_properties(test_math_tiled PROPERTIES LABELS "core")

# D-13: the MX quarantine set is pinned exactly (kept, registry-marked, never
# a dominance claim, never deleted).
add_quant_test_full(test_mx_quarantine test_mx_quarantine.cpp quant_format          ${_default_timeout})
set_tests_properties(test_mx_quarantine PROPERTIES LABELS "core")
# T-KS4 MX-HA (D-43) hybrid edge-seeking adaptive allocator.
add_quant_test_full(test_mx_ha test_mx_ha.cpp quant_format ${_default_timeout})
set_tests_properties(test_mx_ha PROPERTIES LABELS "core")
# fusion-imatrix 16-format adaptive allocation (operator goal 2026-12-11).
add_quant_test_full(test_fusion_imatrix test_fusion_imatrix.cpp quant_format ${_default_timeout})
set_tests_properties(test_fusion_imatrix PROPERTIES LABELS "core")
# R-7 (D-61): executable monotonicity alarm over the measured ladder.
add_quant_test_full(test_monotonicity test_monotonicity.cpp quant_format ${_default_timeout})
set_tests_properties(test_monotonicity PROPERTIES LABELS "core")
# R-13: Fusion Attention G(GS) operator (V10 identity + V19 gradient parity).
add_quant_test_full(test_fusion_attention test_fusion_attention.cpp quant_format ${_default_timeout})
set_tests_properties(test_fusion_attention PROPERTIES LABELS "core")
# T-KS5 staircheck D-41 Staircase verifier (honest no-data; no fabricated PPL).
add_quant_test_full(test_staircheck test_staircheck.cpp quant_format ${_default_timeout})
set_tests_properties(test_staircheck PROPERTIES LABELS "core;codec")

add_quant_test_full(test_wire_budgets test_wire_budgets.cpp quant_format        ${_default_timeout})
set_tests_properties(test_wire_budgets PROPERTIES LABELS "codec")
add_quant_test_full(test_bonsai_175_quality test_bonsai_175_quality.cpp quant_format ${_default_timeout})
set_tests_properties(test_bonsai_175_quality PROPERTIES LABELS "codec")
add_quant_test_full(test_inferno_pin test_inferno_pin.cpp quant_format        ${_default_timeout})
set_tests_properties(test_inferno_pin PROPERTIES LABELS "codec")

add_quant_test_full(test_format     test_format.cpp     quant_format                            ${_default_timeout})
set_tests_properties(test_format     PROPERTIES LABELS "core")

add_quant_test_full(test_kernel     test_kernel.cpp     quant_kernel                            ${_default_timeout})
set_tests_properties(test_kernel     PROPERTIES LABELS "core")

add_quant_test_full(test_model      test_model.cpp      quant_model                             ${_default_timeout})
# `model` label (additive, historical `core` kept): these are the
# model-fixture tests the models-check workflow selects with `-L model`.
# Without the label that workflow matched zero tests and was RED by
# construction (--no-tests=error) even though the tests exist.
set_tests_properties(test_model      PROPERTIES LABELS "core;model")
add_quant_test_full(test_hybrid_scheduler test_hybrid_scheduler.cpp quant_model     ${_default_timeout})
set_tests_properties(test_hybrid_scheduler PROPERTIES LABELS "core")
add_quant_test_full(test_hybrid_model test_hybrid_model.cpp quant_model          ${_default_timeout})
set_tests_properties(test_hybrid_model PROPERTIES LABELS "core")
add_quant_test_full(test_hybrid_moe  test_hybrid_moe.cpp  quant_model quant_moe_variants ${_default_timeout})
set_tests_properties(test_hybrid_moe PROPERTIES LABELS "core")
add_quant_test_full(test_hybrid_expert test_hybrid_expert.cpp quant_model     ${_default_timeout})
set_tests_properties(test_hybrid_expert PROPERTIES LABELS "core")
add_quant_test_full(test_tokenizer  test_tokenizer.cpp  quant_tokenizer                         ${_default_timeout})
set_tests_properties(test_tokenizer  PROPERTIES LABELS "core")

# L8: model wire file round-trip (v2/v3) + synthetic HF conversion (llama/qwen2).
# `model` label additive (see test_model note): wire round-trip fixtures.
add_quant_test_full(test_model_wire test_model_wire.cpp quant_model_wire ${_default_timeout})
set_tests_properties(test_model_wire PROPERTIES LABELS "core;wire;model")
add_quant_test_full(test_wire_edge_cases test_wire_edge_cases.cpp quant_model_wire ${_default_timeout})
set_tests_properties(test_wire_edge_cases PROPERTIES LABELS "core;wire;model")
# Alternatives closure: paged-KV block manager + continuous-batching scheduler.
if(QUANT_BUILD_MODEL_SERVER)
  add_quant_test_full(test_server_kv_paging test_server_kv_paging.cpp quant_model_server ${_default_timeout})
  set_tests_properties(test_server_kv_paging PROPERTIES LABELS "inference")

  add_quant_test_full(test_server_prompt_cache_export test_server_prompt_cache_export.cpp quant_model_server ${_default_timeout})
  target_include_directories(test_server_prompt_cache_export PRIVATE
      ${CMAKE_SOURCE_DIR}/src/model_server
      ${CMAKE_SOURCE_DIR}/third_party/subprocess/include
      ${CMAKE_SOURCE_DIR}/third_party/subprocess/include/sheredom)
  set_tests_properties(test_server_prompt_cache_export PROPERTIES LABELS "inference")

  # Quantize routes: POST /quantize round-trip + GET /quantize/formats ladder.
  add_quant_test_full(test_server_quantize test_server_quantize.cpp quant_model_server ${_default_timeout})
  target_include_directories(test_server_quantize PRIVATE ${CMAKE_SOURCE_DIR}/src/model_server)
  set_tests_properties(test_server_quantize PROPERTIES LABELS "inference")
endif()
add_quant_test_full(test_hf_converter test_hf_converter.cpp quant_model_wire ${_default_timeout})
set_tests_properties(test_hf_converter PROPERTIES LABELS "core;wire")
# Checkpoint format adapters (input-side): GPTQ/AWQ/bitsandbytes/FP8 synthetic
# checkpoint exact-value proofs + converter end-to-end (third_party lib).
add_quant_test_full(test_hf_quant_adapters test_hf_quant_adapters.cpp quant_model_wire quant_format_adapters ${_default_timeout})
set_tests_properties(test_hf_quant_adapters PROPERTIES LABELS "core;wire")
# Native .quant (QUA1) wire container: ModelWireFile <-> .quant lossless,
# HF/GPTQ -> .quant direct, native DenseModel load logits vs GGUF path.
add_quant_test_full(test_qckpt test_qckpt.cpp quant_format quant_model quant_moe_variants quant_trainer ${_default_timeout})
set_tests_properties(test_qckpt PROPERTIES LABELS "training")
add_quant_test_full(test_quant_wire test_quant_wire.cpp quant_model_wire quant_model quant_moe_variants quant_arch_models ${_default_timeout})
set_tests_properties(test_quant_wire PROPERTIES LABELS "core;wire")
# HF wave: config/tokenizer spec readers + GAP hparams mapping (mock graphs).
add_quant_test_full(test_hf_config test_hf_config.cpp quant_model_wire quant_arch_models quant_tokenizer ${_default_timeout})
set_tests_properties(test_hf_config PROPERTIES LABELS "core;wire")
# L2 vocab+grammar field (ported upstream tests + new synthetic tests).
add_quant_test_full(test_text_utf8 test_text_utf8.cpp quant_tokenizer ${_default_timeout})
set_tests_properties(test_text_utf8 PROPERTIES LABELS "core")
add_quant_test_full(test_text_unicode test_text_unicode.cpp quant_tokenizer ${_default_timeout})
set_tests_properties(test_text_unicode PROPERTIES LABELS "core")
add_quant_test_full(test_vocab_synthetic test_vocab_synthetic.cpp quant_tokenizer ${_default_timeout})
set_tests_properties(test_vocab_synthetic PROPERTIES LABELS "core")
add_quant_test_full(test_vocab_sessions test_vocab_sessions.cpp quant_tokenizer ${_default_timeout})
set_tests_properties(test_vocab_sessions PROPERTIES LABELS "core")
add_quant_test_full(test_fusion_seams test_fusion_seams.cpp quant_inference fusion-common ${_default_timeout})
set_tests_properties(test_fusion_seams PROPERTIES LABELS "core")
add_quant_test_full(test_fusion_sampler_numerics test_fusion_sampler_numerics.cpp quant_inference fusion-common ${_default_timeout})
set_tests_properties(test_fusion_sampler_numerics PROPERTIES LABELS "core")
add_quant_test_full(test_fusion_sampler_remainder test_fusion_sampler_remainder.cpp quant_inference fusion-common ${_default_timeout})
set_tests_properties(test_fusion_sampler_remainder PROPERTIES LABELS "core")
add_quant_test_full(test_grammar_parser test_grammar_parser.cpp quant_tokenizer ${_default_timeout})
set_tests_properties(test_grammar_parser PROPERTIES LABELS "core")
# The ported reference suite runs in per-section CTest entries: one
# process per group keeps each case's memory bounded and names the
# failing group directly in the CI log (a single monolithic run was
# OOM-killed before printing).
foreach(_gsec simple complex token_utf8 token_sets opaque special quantifiers failures)
  add_quant_test_full(test_grammar_integration_${_gsec} test_grammar_integration.cpp quant_tokenizer ${_long_timeout})
  set_tests_properties(test_grammar_integration_${_gsec} PROPERTIES
    LABELS "core"
    RESOURCE_LOCK "grammar_mem"
    ENVIRONMENT "GRAMMAR_SECTIONS=${_gsec}")
endforeach()
# The JSON-schema group carries the one schema whose conversion/matching
# blows up; each of its cases is its own process (GRAMMAR_SCHEMA_INDEX), so
# that schema fails BY NAME without OOM-killing the runner, and the other
# cases stay green. Count matches test_json_schema()'s test_schema() calls.
set(_grammar_schema_cases 35)
foreach(_si RANGE 0 ${_grammar_schema_cases})
  if(_si LESS ${_grammar_schema_cases})
    add_quant_test_full(test_grammar_integration_schema_${_si} test_grammar_integration.cpp quant_tokenizer ${_long_timeout})
    set_tests_properties(test_grammar_integration_schema_${_si} PROPERTIES
      LABELS "core"
      RESOURCE_LOCK "grammar_mem"
      ENVIRONMENT "GRAMMAR_SECTIONS=json_schema;GRAMMAR_SCHEMA_INDEX=${_si}")
  endif()
endforeach()
# Historical note: the old operator execution ban existed because the
# monolithic run exhausted RAM. The suite is now split per section above and
# serialized by RESOURCE_LOCK "grammar_mem"; it runs in every CI profile.
add_quant_test_full(test_json_schema test_json_schema.cpp quant_tokenizer ${_default_timeout})
# Deep-nesting regression: the parser's duplicate obj-map copy cascade
# surfaced as std::bad_alloc at ~60 levels; this pins 1..127 plus loud
# over-cap failure (see tests/test_json_parser_depth.cpp).
add_quant_test_full(test_json_parser_depth test_json_parser_depth.cpp quant_tokenizer ${_default_timeout})
set_tests_properties(test_json_schema PROPERTIES LABELS "core")
set_tests_properties(test_json_parser_depth PROPERTIES LABELS "core")
add_quant_test_full(test_json_schema_to_grammar test_json_schema_to_grammar.cpp quant_tokenizer ${_default_timeout})
set_tests_properties(test_json_schema_to_grammar PROPERTIES LABELS "core")

add_quant_test_full(test_debug      test_debug.cpp      quant_model quant_production                   ${_default_timeout})

# ── GLE telemetry ─────────────────────────────────────────────────
add_quant_test_full(test_gle_telemetry test_gle_telemetry.cpp quant_gle ${_default_timeout})
set_tests_properties(test_gle_telemetry PROPERTIES LABELS "gle")

# ── MIX component invariants (L013/L014) ─────────────────────────
add_quant_test_full(test_mix_components test_mix_components.cpp quant_format ${_default_timeout})
set_tests_properties(test_mix_components PROPERTIES LABELS "core")
set_tests_properties(test_debug      PROPERTIES LABELS "core")

add_quant_test_full(test_all        test_all.cpp        quant_moe_variants quant_backend quant_continual quant_distributed quant_core ${_long_timeout})
set_tests_properties(test_all        PROPERTIES LABELS "core;distributed")

# ── training ──────────────────────────────────────────────────────
add_quant_test_full(test_trainer    test_trainer.cpp    quant_trainer quant_inference quant_tokenizer ${_long_timeout})
set_tests_properties(test_trainer    PROPERTIES LABELS "training")

add_quant_test_full(test_training   test_training.cpp   quant_trainer quant_model quant_engine quant_math quant_core ${_long_timeout})
set_tests_properties(test_training   PROPERTIES LABELS "training" TIMEOUT 600)

add_quant_test_full(test_gradient_check test_gradient_check.cpp quant_trainer quant_model quant_math quant_core ${_long_timeout})
set_tests_properties(test_gradient_check PROPERTIES LABELS "training")

add_quant_test_full(test_expert_parallel test_expert_parallel.cpp quant_moe_variants quant_trainer quant_model quant_math quant_kernel ${_long_timeout})
set_tests_properties(test_expert_parallel PROPERTIES LABELS "training;distributed")

add_quant_test_full(test_mixed_precision_proof test_mixed_precision_proof.cpp quant_trainer quant_model quant_math quant_core ${_long_timeout})
set_tests_properties(test_mixed_precision_proof PROPERTIES LABELS "training")

add_quant_test_full(test_quant_engines   test_quant_engines.cpp   quant_format quant_kernel quant_math ${_long_timeout})
set_tests_properties(test_quant_engines   PROPERTIES LABELS "training")

add_quant_test_full(test_quant_convergence test_quant_convergence.cpp quant_format quant_kernel quant_math quant_core quant_model quant_trainer quant_inference ${_long_timeout})
set_tests_properties(test_quant_convergence PROPERTIES LABELS "training")

add_quant_test_full(test_native_quant   test_native_quant.cpp   quant_trainer quant_model quant_kernel quant_format ${_long_timeout})
set_tests_properties(test_native_quant   PROPERTIES LABELS "training")

add_quant_test_full(test_native_quant_moe test_native_quant_moe.cpp quant_trainer quant_model quant_moe_variants quant_kernel quant_format ${_long_timeout})
set_tests_properties(test_native_quant_moe PROPERTIES LABELS "training;distributed")

add_quant_test_full(test_moe_training test_moe_training.cpp quant_trainer quant_model quant_moe_variants quant_kernel ${_long_timeout})
set_tests_properties(test_moe_training PROPERTIES LABELS "training;distributed")
add_quant_test_full(test_grpo         test_grpo.cpp         quant_trainer quant_model quant_moe_variants quant_kernel ${_long_timeout})
set_tests_properties(test_grpo PROPERTIES LABELS "training;rl")
add_quant_test_full(test_rll_e2e      test_rll_e2e.cpp      quant_trainer quant_model quant_moe_variants quant_tokenizer ${_long_timeout})
set_tests_properties(test_rll_e2e PROPERTIES LABELS "training;rl")
add_quant_test_full(test_rollout_worker test_rollout_worker.cpp quant_trainer quant_model quant_moe_variants ${_long_timeout})
set_tests_properties(test_rollout_worker PROPERTIES LABELS "training;rl")

add_quant_test_full(test_training_features test_training_features.cpp quant_trainer quant_model quant_math quant_core ${_long_timeout})
set_tests_properties(test_training_features PROPERTIES LABELS "training")

add_quant_test_full(test_fine_tuning test_fine_tuning.cpp quant_trainer quant_model quant_tokenizer quant_format ${_long_timeout})
set_tests_properties(test_fine_tuning PROPERTIES LABELS "training")

add_quant_test_full(test_native_weight test_native_weight.cpp quant_trainer quant_model quant_kernel quant_format ${_long_timeout})
set_tests_properties(test_native_weight PROPERTIES LABELS "training")

# ── inference ─────────────────────────────────────────────────────
add_quant_test_full(test_inference_opt test_inference_opt.cpp quant_inference_opt quant_speculative quant_model quant_inference ${_default_timeout})
add_quant_test_full(test_inference_pool test_inference_pool.cpp quant_inference_opt ${_default_timeout})
set_tests_properties(test_inference_pool PROPERTIES LABELS "inference")
add_quant_test_full(test_attention_variants test_attention_variants.cpp quant_inference_opt quant_model quant_engine ${_default_timeout})
target_include_directories(test_attention_variants PRIVATE ${CMAKE_SOURCE_DIR}/engines/inference)
set_tests_properties(test_attention_variants PROPERTIES LABELS "inference")
add_quant_test_full(test_mtp_draft_model test_mtp_draft_model.cpp quant_speculative quant_model quant_inference quant_inferno ${_default_timeout})
set_tests_properties(test_mtp_draft_model PROPERTIES LABELS "inference")
set_tests_properties(test_inference_opt PROPERTIES LABELS "inference")

add_quant_test_full(test_inference_batch test_inference_batch.cpp quant_inference quant_inference_opt quant_model quant_math quant_core quant_moe_variants ${_default_timeout})
set_tests_properties(test_inference_batch PROPERTIES LABELS "inference")
# Sanitizer and coverage builds only: the two default-budget units that use
# over half of the 60 s budget there (test_inference_batch 47-77 s under TSan,
# 35 s with coverage; test_fusion_imatrix 33-43 s under ASan, 41-60+ s in the
# Debug coverage build). Every other default-budget unit stays under 10 s in
# those builds, so it keeps the 60 s hang budget.
if(QUANT_SANITIZE OR QUANT_COVERAGE OR CMAKE_CXX_FLAGS MATCHES "-fsanitize=|--coverage|-fprofile-instr-generate")
  set_tests_properties(test_inference_batch test_fusion_imatrix PROPERTIES TIMEOUT ${_long_timeout})
endif()

add_quant_test_full(test_streaming_empty_prompt test_streaming_empty_prompt.cpp quant_inference ${_default_timeout})
set_tests_properties(test_streaming_empty_prompt PROPERTIES LABELS "inference")

add_quant_test_full(test_ops          test_ops.cpp          quant_kernel quant_math quant_core quant_model quant_inference quant_backend quant_format ${_default_timeout})
set_tests_properties(test_ops          PROPERTIES LABELS "inference")

# ── GPU ───────────────────────────────────────────────────────────
if(WIN32)
  target_link_libraries(test_all PRIVATE quant_gpu)
  add_executable(test_gpu test_gpu.cpp)
  target_include_directories(test_gpu PRIVATE ${CMAKE_SOURCE_DIR}/include)
  target_link_libraries(test_gpu PRIVATE quant_math quant_gpu quant_backend)
  add_test(NAME test_gpu COMMAND $<TARGET_FILE:test_gpu>)
  set_tests_properties(test_gpu PROPERTIES
    WORKING_DIRECTORY $<TARGET_FILE_DIR:test_gpu>
    TIMEOUT ${_long_timeout}
    LABELS "gpu"
  )
endif()

# ── distributed / MoE ────────────────────────────────────────────
add_quant_test_full(test_moe_crash_repro test_moe_crash_repro.cpp quant_moe_variants quant_model ${_long_timeout})
set_tests_properties(test_moe_crash_repro PROPERTIES LABELS "distributed")

# ── AGI / multimodal / production ─────────────────────────────────
add_quant_test_full(test_agi          test_agi.cpp          quant_agi quant_trainer quant_model quant_tokenizer ${_long_timeout})
set_tests_properties(test_agi          PROPERTIES LABELS "inference")

add_quant_test_full(test_agi_flywheel  test_agi_flywheel.cpp quant_agi quant_trainer quant_model         ${_long_timeout})
set_tests_properties(test_agi_flywheel  PROPERTIES LABELS "inference")

add_quant_test_full(test_multimodal   test_multimodal.cpp   quant_multimodal quant_model quant_tokenizer quant_trainer quant_inference ${_long_timeout})
set_tests_properties(test_multimodal   PROPERTIES LABELS "inference")

add_quant_test_full(test_multimodal_encoders test_multimodal_encoders.cpp quant_multimodal quant_model quant_tokenizer ${_long_timeout})
set_tests_properties(test_multimodal_encoders PROPERTIES LABELS "inference")

add_quant_test_full(test_production   test_production.cpp   quant_production quant_model quant_tokenizer ${_long_timeout})
set_tests_properties(test_production   PROPERTIES LABELS "inference")

# ── protection / integrity ────────────────────────────────────────
add_quant_test_full(test_protected   test_protected.cpp   quant_moe_variants quant_backend quant_trainer quant_tokenizer quant_model quant_kernel quant_format quant_math quant_inference quant_engine ${_long_timeout})
set_tests_properties(test_protected   PROPERTIES LABELS "core;training")

add_quant_test_full(test_sha256_corrupt test_sha256_corrupt.cpp quant_core quant_format               ${_default_timeout})
set_tests_properties(test_sha256_corrupt PROPERTIES LABELS "core")
add_quant_test_full(test_quant_sha256_tag test_quant_sha256_tag.cpp quant_format quant_kernel ${_default_timeout})
set_tests_properties(test_quant_sha256_tag PROPERTIES LABELS "core")
# QuantMagic container (spec 2026-12-10): QMGC prefix + cell table + fail-closed.
add_quant_test_full(test_quantmagic test_quantmagic.cpp quant_format quant_kernel ${_default_timeout})
set_tests_properties(test_quantmagic PROPERTIES LABELS "core")

add_quant_test_full(test_hash_digest test_hash_digest.cpp quant_format quant_core ${_default_timeout})
set_tests_properties(test_hash_digest PROPERTIES LABELS "core")

add_quant_test_full(test_gguf_hash test_gguf_hash.cpp quant_model_wire quant_format quant_core ${_default_timeout})
set_tests_properties(test_gguf_hash PROPERTIES LABELS "core")

add_quant_test_full(test_format_registry_complete test_format_registry_complete.cpp quant_format quant_core ${_long_timeout})
set_tests_properties(test_format_registry_complete PROPERTIES LABELS "core")

add_quant_test_full(grp_proof_test test_grp_quality_proof.cpp quant_format quant_core quant_model quant_trainer quant_tokenizer quant_kernel quant_math quant_inference      ${_long_timeout})
set_tests_properties(grp_proof_test PROPERTIES LABELS "core")

add_quant_test_full(test_tier_order test_tier_order.cpp quant_format quant_core quant_model quant_trainer quant_tokenizer quant_kernel quant_math quant_inference      ${_long_timeout})
set_tests_properties(test_tier_order PROPERTIES LABELS "codec;core" TIMEOUT 600)

add_quant_test_full(test_ternary_tail test_ternary_tail.cpp quant_format quant_core ${_default_timeout})
set_tests_properties(test_ternary_tail PROPERTIES LABELS "codec;core")

add_quant_test_full(test_fp32_gather_quality test_fp32_gather_quality.cpp quant_format quant_core      ${_long_timeout})
set_tests_properties(test_fp32_gather_quality PROPERTIES LABELS "core")

add_quant_test_full(test_block_codec test_block_codec.cpp quant_kernel quant_format quant_core              ${_long_timeout})
set_tests_properties(test_block_codec PROPERTIES LABELS "core")

add_quant_test_full(test_quant_mix test_quant_mix.cpp quant_format quant_trainer quant_model quant_kernel quant_core ${_long_timeout})
set_tests_properties(test_quant_mix PROPERTIES LABELS "training;core")

# ── new architecture feature tests ──────────────────────────────
add_quant_test_full(test_cuda_backend test_cuda_backend.cpp quant_backend quant_gpu ${_default_timeout})
set_tests_properties(test_cuda_backend PROPERTIES LABELS "gpu;core")
add_quant_test_full(test_gpu_capability test_gpu_capability.cpp quant_backend quant_gpu quant_format quant_core ${_default_timeout})
set_tests_properties(test_gpu_capability PROPERTIES LABELS "gpu;core")
add_quant_test_full(test_backends_realonly test_backends_realonly.cpp quant_backend quant_gpu quant_core ${_default_timeout})
set_tests_properties(test_backends_realonly PROPERTIES LABELS "gpu;core")

add_quant_test_full(test_expert_prefetch test_expert_prefetch.cpp quant_moe_variants quant_core ${_default_timeout})
set_tests_properties(test_expert_prefetch PROPERTIES LABELS "distributed;moe")

add_quant_test_full(test_continual_anticollapse test_continual_anticollapse.cpp quant_continual quant_core ${_default_timeout})
set_tests_properties(test_continual_anticollapse PROPERTIES LABELS "training;core")

# ── paged KV cache ───────────────────────────────────────────────
add_quant_test_full(test_paged_kv_4m  paged_kv_4m_test.cpp  quant_model quant_kernel               ${_long_timeout})
set_tests_properties(test_paged_kv_4m  PROPERTIES LABELS "inference")

# ── parallel execution ────────────────────────────────────────────
include(ProcessorCount)
ProcessorCount(NPROC)
if(NPROC EQUAL 0)
  set(NPROC 4)
endif()
set_tests_properties(
  test_tensor test_math test_format test_kernel test_model test_tokenizer
  test_ops test_sha256_corrupt test_expert_prefetch test_continual_anticollapse
  test_cuda_backend
  PROPERTIES COST 1.0
)
# test_gpu exists only on WIN32 (see GPU section above).
if(WIN32)
  set_tests_properties(test_gpu PROPERTIES COST 1.0)
endif()
set_tests_properties(
  test_trainer test_training test_gradient_check test_expert_parallel
  test_all test_protected test_inference_opt test_agi test_multimodal
  test_production test_mixed_precision_proof test_native_quant test_moe_crash_repro
  test_quant_engines test_quant_convergence test_native_weight
  test_moe_training test_native_quant_moe test_multimodal_encoders
  test_agi_flywheel test_inference_batch test_paged_kv_4m
  test_training_features grp_proof_test test_block_codec
  test_fp32_gather_quality test_quant_mix test_format_registry_complete
  PROPERTIES COST 2.0
)

# ── codec fuzz roundtrip (L036) ───────────────────────────────────
# The full 10k-tensor / 69-format corpus is intentionally unchanged.
# CI evidence: the nightly ASAN shard completed this test in 750s, but
# the GCC-15 ASAN matrix leg exceeded the prior 1200s per-test limit under
# runner load. Keep the full fuzz corpus enabled and allow a 30-minute budget.
# 138-format corpus update (2026-12-05): nightly ASAN shard hit the 1800s cap
# (run 47525319624 shard 3 timeout); budget raised to 60 minutes, corpus unchanged.
add_quant_test_full(test_fuzz_codec test_fuzz_codec.cpp quant_kernel quant_format quant_core ${_long_timeout})
set_tests_properties(test_fuzz_codec PROPERTIES LABELS "codec;core" TIMEOUT 3600)

# ── BPW ironclad probe (audit 2026-08-26): claims vs actual bytes ──
add_quant_test_full(test_format_audit test_format_audit.cpp quant_kernel quant_format quant_core ${_default_timeout})
set_tests_properties(test_format_audit PROPERTIES LABELS "codec;core")

# ── EXPERIMENTAL research slice (outlier channel / codebook merger / EIN /
#    MoR toy / NCM level machinery) — standalone, no ladder/wire claims.
add_quant_test_full(test_research_modules test_research_modules.cpp quant_format quant_model quant_trainer quant_core ${_default_timeout})
set_tests_properties(test_research_modules PROPERTIES LABELS "core;research")

# ── STE per-tensor codebook regression (Phase 6) ──
add_quant_test_full(test_ste_codebook test_ste_codebook.cpp quant_trainer quant_format quant_core ${_default_timeout})
set_tests_properties(test_ste_codebook PROPERTIES LABELS "codec;trainer")

# ── Phase 11 missing tests A (J6) ──
add_quant_test_full(test_transformer test_transformer.cpp quant_model ${_default_timeout})
set_tests_properties(test_transformer PROPERTIES LABELS "core")
add_quant_test_full(test_sampler test_sampler.cpp quant_inference ${_default_timeout})
set_tests_properties(test_sampler PROPERTIES LABELS "inference")
add_quant_test_full(test_kv_cache_quant4 test_kv_cache_quant4.cpp quant_model ${_default_timeout})
set_tests_properties(test_kv_cache_quant4 PROPERTIES LABELS "inference")
# KV completion slice (slice/kv-cache-full): KVCache/Q4/Paged/Compressed
# units + DenseModel stepwise==full equivalence + multi-seq + bounds.
add_quant_test_full(test_kv_cache_full test_kv_cache_full.cpp quant_inference_opt quant_model quant_inference ${_default_timeout})
set_tests_properties(test_kv_cache_full PROPERTIES LABELS "inference")
# KV completion slice: server slot lifecycle over the model_shim runtime
# (needs the shim header dir, which the shared macro does not add).
add_quant_test_full(test_kv_server_lifecycle test_kv_server_lifecycle.cpp quant_model_server ${_default_timeout})

# engine-TODO completion slice: t_max_prompt_ms schema field registration + range.
add_quant_test_full(test_model_schema_tmaxprompt test_model_schema_tmaxprompt.cpp quant_model_server ${_default_timeout})
set_tests_properties(test_model_schema_tmaxprompt PROPERTIES LABELS "inference")
target_include_directories(test_model_schema_tmaxprompt PRIVATE
    ${CMAKE_SOURCE_DIR}/src/model_server
    ${CMAKE_SOURCE_DIR}/third_party/subprocess/include
    ${CMAKE_SOURCE_DIR}/third_party/subprocess/include/sheredom)

# engine marker round 2: speculative schema fields; base64 reuse + server_tokens copy.
add_quant_test_full(test_model_schema_specfields test_model_schema_specfields.cpp quant_model_server ${_default_timeout})
set_tests_properties(test_model_schema_specfields PROPERTIES LABELS "inference")
target_include_directories(test_model_schema_specfields PRIVATE
    ${CMAKE_SOURCE_DIR}/src/model_server
    ${CMAKE_SOURCE_DIR}/third_party/subprocess/include
    ${CMAKE_SOURCE_DIR}/third_party/subprocess/include/sheredom)
add_quant_test_full(test_gguf_peek_info test_gguf_peek_info.cpp quant_model_server ${_default_timeout})
set_tests_properties(test_gguf_peek_info PROPERTIES LABELS "inference")
target_include_directories(test_gguf_peek_info PRIVATE
    ${CMAKE_SOURCE_DIR}/src/model_server
    ${CMAKE_SOURCE_DIR}/third_party/subprocess/include
    ${CMAKE_SOURCE_DIR}/third_party/subprocess/include/sheredom)
add_quant_test_full(test_server_base64_tokens test_server_base64_tokens.cpp quant_model_server ${_default_timeout})
set_tests_properties(test_server_base64_tokens PROPERTIES LABELS "inference")
target_include_directories(test_server_base64_tokens PRIVATE
    ${CMAKE_SOURCE_DIR}/src/model_server
    ${CMAKE_SOURCE_DIR}/third_party/subprocess/include
    ${CMAKE_SOURCE_DIR}/third_party/subprocess/include/sheredom)
target_include_directories(test_kv_server_lifecycle PRIVATE ${CMAKE_SOURCE_DIR}/src/model_server)
set_tests_properties(test_kv_server_lifecycle PROPERTIES LABELS "inference;tc")

# .quant-first slice: native QUA1 serving (boot/tokenize/decode/checkpoint)
# on the model-server shim runtime.
add_quant_test_full(test_server_quant_serving test_server_quant_serving.cpp quant_model_server quant_format quant_model_wire ${_default_timeout})
target_include_directories(test_server_quant_serving PRIVATE
    ${CMAKE_SOURCE_DIR}/src/fusion_mtmd
    ${CMAKE_SOURCE_DIR}/src/model_server
    ${CMAKE_SOURCE_DIR}/third_party/subprocess/include
    ${CMAKE_SOURCE_DIR}/third_party/subprocess/include/sheredom)
set_tests_properties(test_server_quant_serving PROPERTIES LABELS "inference;tc")

# Runtime blockers slice (slice/runtime-blockers): multi-seq, recurrent
# rewind, embd batches, LoRA, chat template numeric proofs.
add_quant_test_full(test_runtime_blockers test_runtime_blockers.cpp quant_model_server quant_format quant_model_wire fusion-common ${_default_timeout})
target_include_directories(test_runtime_blockers PRIVATE ${CMAKE_SOURCE_DIR}/src/model_server ${CMAKE_SOURCE_DIR}/src/common ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/src/fusion_mtmd ${CMAKE_SOURCE_DIR}/third_party/subprocess/include ${CMAKE_SOURCE_DIR}/third_party/subprocess/include/sheredom)
if(QUANT_FUSION_MTMD)
  # Test TU must see the same (real) MTMD surface as quant_model_server.
  target_compile_definitions(test_runtime_blockers PRIVATE FUSION_SERVER_HAS_REAL_MTMD=1)
  target_link_libraries(test_runtime_blockers PRIVATE quant-tensor)
endif()
set_tests_properties(test_runtime_blockers PROPERTIES LABELS "inference;tc")

# ── Phase 11 missing tests B (J7) ──
add_quant_test_full(test_autograd test_autograd.cpp quant_model ${_long_timeout})
add_quant_test_full(test_attention_grads attention_grads_test.cpp quant_model ${_long_timeout})
set_tests_properties(test_attention_grads PROPERTIES LABELS "training;autograd")
set_tests_properties(test_autograd PROPERTIES LABELS "training")
# Unsloth-derived recipe reviews (independent C++20 implementations; no Python/Triton paste).
add_quant_test_full(test_unsloth_training test_unsloth_training.cpp quant_model ${_default_timeout})
set_tests_properties(test_unsloth_training PROPERTIES LABELS "training")
add_quant_test_full(test_optimizer test_optimizer.cpp quant_trainer ${_default_timeout})
set_tests_properties(test_optimizer PROPERTIES LABELS "training")
add_quant_test_full(test_code_gen test_code_gen.cpp quant_engine ${_long_timeout})
set_tests_properties(test_code_gen PROPERTIES LABELS "core")
add_quant_test_full(test_simd_math test_simd_math.cpp quant_math ${_default_timeout})
set_tests_properties(test_simd_math PROPERTIES LABELS "core")

# ── Phase 16 Wave 7 (L076/L079/L072/L073) ────────────────────────────────
add_quant_test_full(test_server_contract test_server_contract.cpp quant_production ${_default_timeout})
set_tests_properties(test_server_contract PROPERTIES LABELS "inference")
add_quant_test_full(test_wave7_missing test_wave7_missing.cpp quant_agi quant_core quant_tokenizer ${_long_timeout})
set_tests_properties(test_wave7_missing PROPERTIES LABELS "inference")
add_quant_test_full(test_unified_trainer test_unified_trainer.cpp quant_trainer quant_model quant_tokenizer ${_default_timeout})
set_tests_properties(test_unified_trainer PROPERTIES LABELS "training")

# Architecture models (W0-W2 mock verification)
add_quant_test_full(test_arch_models test_arch_models.cpp quant_arch_models ${_default_timeout})
set_tests_properties(test_arch_models PROPERTIES LABELS "core")
add_quant_test_full(test_arch_executor test_arch_executor.cpp quant_arch_models quant_inference ${_default_timeout})
set_tests_properties(test_arch_executor PROPERTIES LABELS "core;tc")
add_quant_test_full(test_quant_arch_load test_quant_arch_load.cpp quant_arch_models quant_format quant_inference ${_default_timeout})
set_tests_properties(test_quant_arch_load PROPERTIES LABELS "core;tc")
add_quant_test_full(test_quant_first_backends test_quant_first_backends.cpp quant_arch_models quant_backend quant_format ${_default_timeout})
set_tests_properties(test_quant_first_backends PROPERTIES LABELS "core;backend;tc")
add_quant_test_full(test_fusion_context_path test_fusion_context_path.cpp quant_arch_models quant_inference ${_default_timeout})
set_tests_properties(test_fusion_context_path PROPERTIES LABELS "core;tc")

# ── Phase 15 Wave 6 model-features evidence (L050-L061, Wave-6 owner) ──
add_quant_test_full(test_wave6_model_feats test_wave6_model_feats.cpp quant_trainer quant_model quant_moe_variants quant_inference quant_format quant_math quant_core ${_long_timeout})
set_tests_properties(test_wave6_model_feats PROPERTIES LABELS "training")

# ── EXPERIMENTAL ARCH-07 depth axis + 4M lazy context (R-17/R-18) ──
add_quant_test_full(test_arch07_4m test_arch07_4m.cpp quant_model ${_default_timeout})
set_tests_properties(test_arch07_4m PROPERTIES LABELS "core;tc")

# ── P1-P73 merged set (owner order: wired into tree, single-dir layout) ──
add_quant_test_full(test_data_trust test_data_trust.cpp quant_core ${_default_timeout})
set_tests_properties(test_data_trust PROPERTIES LABELS "core")
add_quant_test_full(test_guard_probes test_guard_probes.cpp quant_agi quant_core ${_default_timeout})
set_tests_properties(test_guard_probes PROPERTIES LABELS "core")
add_quant_test_full(test_hotswap_compact test_hotswap_compact.cpp quant_agi quant_core ${_default_timeout})
set_tests_properties(test_hotswap_compact PROPERTIES LABELS "core")
add_quant_test_full(test_platform_packs test_platform_packs.cpp quant_math quant_model quant_backend quant_core ${_default_timeout})
set_tests_properties(test_platform_packs PROPERTIES LABELS "core")
add_quant_test_full(test_agi_safety test_agi_safety.cpp quant_agi quant_model quant_core ${_default_timeout})
set_tests_properties(test_agi_safety PROPERTIES LABELS "training")


# ── Training-engine module proof (engines/trainer/dense numeric checks) ──
add_executable(test_trainer_engine test_trainer_engine.cpp)
target_include_directories(test_trainer_engine PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_SOURCE_DIR}/engines/trainer/dense)
target_link_libraries(test_trainer_engine PRIVATE quant_dense quant_core quant_math quant_model)
add_test(NAME test_trainer_engine COMMAND $<TARGET_FILE:test_trainer_engine>)
set_tests_properties(test_trainer_engine PROPERTIES
  WORKING_DIRECTORY $<TARGET_FILE_DIR:test_trainer_engine>
  LABELS "engine;training" TIMEOUT 60)

# ── MoE + multimodal training-engine proof (real numeric checks) ──
add_executable(test_trainer_moe_multimodal test_trainer_moe_multimodal.cpp)
target_include_directories(test_trainer_moe_multimodal PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_SOURCE_DIR}/engines/trainer/moe
  ${CMAKE_SOURCE_DIR}/engines/trainer/multimodal/dense
  ${CMAKE_SOURCE_DIR}/engines/trainer/multimodal/moe)
target_link_libraries(test_trainer_moe_multimodal PRIVATE
  quant_moe quant_multimodal quant_model quant_trainer quant_core quant_math)
add_test(NAME test_trainer_moe_multimodal COMMAND $<TARGET_FILE:test_trainer_moe_multimodal>)
set_tests_properties(test_trainer_moe_multimodal PROPERTIES
  WORKING_DIRECTORY $<TARGET_FILE_DIR:test_trainer_moe_multimodal>
  LABELS "engine;training" TIMEOUT 60)

# ── Core training-engine proof (parallel/loss-grad/eval/EWC/QAT/ckpt) ──
add_executable(test_trainer_core test_trainer_core.cpp)
target_include_directories(test_trainer_core PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_SOURCE_DIR}/engines/trainer/dense)
target_link_libraries(test_trainer_core PRIVATE
  quant_dense quant_trainer quant_continual quant_model quant_core quant_math)
add_test(NAME test_trainer_core COMMAND $<TARGET_FILE:test_trainer_core>)
set_tests_properties(test_trainer_core PROPERTIES
  WORKING_DIRECTORY $<TARGET_FILE_DIR:test_trainer_core>
  LABELS "engine;training" TIMEOUT 60)

# ── Wave-0 portable tests (L6): fusion_* helpers, behavior label ───────────
# Translated subsets whose deps exist in base. Disabled-tracked cases are
# named in each source header (unicode NFC/regex-split, sampling min-p/
# typical/XTC/DRY/temp-ext/top-n-sigma/queue accounting, GBNF parser and
# grammar-integration expectations) - never silently dropped.
fusion_build_and_test(test_unicode_portable.cpp LINK quant_tokenizer LABEL behavior)
fusion_build_and_test(test_sampling_portable.cpp LINK quant_inference LABEL behavior)
fusion_build_and_test(test_grammar_portable.cpp LINK quant_inference LABEL behavior)

# ci/ctest-exclusions.tsv is single-sourced; the generator's per-profile
# snapshots under ci/snapshots/ must match it (--check). Registered only
# when a Python 3 interpreter is found at configure time AND the generator
# script is present: *.py files are excluded from this PR branch per
# operator rule, so the test registers again wherever the script exists.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND AND EXISTS ${CMAKE_SOURCE_DIR}/ci/gen_ctest_exclusions.py)
  fusion_test_cmd(${Python3_EXECUTABLE}
    NAME test_ctest_exclusions_snapshot
    LABEL "python behavior"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    ARGS ${CMAKE_SOURCE_DIR}/ci/gen_ctest_exclusions.py --check
    TIMEOUT 120)
endif()

if(QUANT_BUILD_TOOLS)
  foreach(tool infer convert quantize)
    add_test(NAME test_cli_${tool}
      COMMAND ${CMAKE_COMMAND} -DTOOL=$<TARGET_FILE:quant_${tool}>
        -DKIND=${tool} -DCONVERTER=$<TARGET_FILE:quant_convert>
        -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-${tool}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/test_cli_usage.cmake)
    set_tests_properties(test_cli_${tool} PROPERTIES LABELS "cli" TIMEOUT 30)
  endforeach()
endif()

# W2.1: Vulkan moe_gather / moe_scatter_add / flash_attention numeric verify
# (task: numeric parity vs CPU reference on the real device; honest skip when
# Vulkan is unavailable or shaders fail validation).
add_quant_test_full(test_w21_vulkan_moe_attn test_w21_vulkan_moe_attn.cpp
                    quant_gpu quant_backend quant_core ${_default_timeout})
set_tests_properties(test_w21_vulkan_moe_attn PROPERTIES LABELS "gpu;core" SKIP_RETURN_CODE 77)
