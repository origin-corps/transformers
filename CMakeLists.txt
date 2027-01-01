cmake_minimum_required(VERSION 3.20)
# Display version: R0001.01 (owner scheme). CMake needs numeric: 1.1.0 mirrors R0001.01.
project(Transformers-Fusion VERSION 1.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(GNUInstallDirs)
include(CTest)
include(arch)
include(compiler)

option(QUANT_BUILD_TESTS "Build unit tests" ON)
option(QUANT_BUILD_BENCHMARKS "Build benchmarks" ON)
option(QUANT_BUILD_TOOLS "Build CLI tools" ON)
option(QUANT_BUILD_MODEL_SERVER "Build the Fusion model server (fusion-model-server)" ON)
option(QUANT_BUILD_ADAPTERS "Build adapter bridge tree (src/adapters, EXCLUDE_FROM_ALL, default OFF until QUANT_ names migrated)" OFF)
option(QUANT_SANITIZE "Enable address sanitizer" OFF)
option(QUANT_COVERAGE "Enable code coverage (GCC/Clang only)" OFF)
option(QUANT_TENSOR_CUDA "Build vendored tensor-core with its CUDA backend (implies QUANT_TENSOR_CORE)" OFF)
if(QUANT_TENSOR_CUDA)
  # Implied here, before quant_arch_models reads QUANT_TENSOR_CORE for its
  # compile definition and link below. Normal-variable set (not cache):
  # re-configuring without QUANT_TENSOR_CUDA restores the OFF default
  # instead of sticking ON in the cache.
  set(QUANT_TENSOR_CORE ON)
endif()
option(QUANT_TENSOR_TPU "Build vendored tensor-core with its TPU (PJRT/libtpu) backend (implies QUANT_TENSOR_CORE)" OFF)
if(QUANT_TENSOR_TPU)
  set(QUANT_TENSOR_CORE ON)
endif()

if(QUANT_COVERAGE)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} --coverage -fprofile-arcs -ftest-coverage")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} --coverage")
    message(STATUS "Code coverage enabled (--coverage)")
  else()
    message(WARNING "QUANT_COVERAGE only supported with GCC or Clang")
  endif()
endif()

set(QUANT_COVERAGE_LCOV_DIR "${CMAKE_BINARY_DIR}/coverage" CACHE PATH
  "Directory for lcov coverage reports")

configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/quant_config.h.in"
  "${CMAKE_BINARY_DIR}/quant_config.h"
)

add_library(quant_config INTERFACE)
target_include_directories(quant_config INTERFACE
  $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

# Reusable public-include entry for exported targets: source include/ in-tree,
# installed include/ dir for consumers.
set(FUSION_PUBLIC_INCLUDE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

add_library(quant_core
  src/core/tensor.cpp
  src/core/memory.cpp
  src/core/random.cpp
  src/core/tensor_view.cpp
  src/core/data_gen.cpp
  src/core/metrics.cpp
  src/core/parquet_streamer.cpp
  src/core/telemetry.cpp
)
target_include_directories(quant_core PUBLIC ${FUSION_PUBLIC_INCLUDE})
target_link_libraries(quant_core PUBLIC quant_config)

add_library(quant_math
  src/math/math.cpp
  src/math/math_avx2.cpp
  src/math/math_avx2_tiled.cpp
  src/math/math_avx2_vec.cpp
  src/math/simd_math.cpp
)
# NOTE (P18): src/math/math_avx2_tensor.cpp was a byte-identical duplicate of
# math_avx2.cpp (gemm/gemv/dot/axpy/norm/asum/relu → LNK2005) — DELETED
# (owner order 2026-09-13), do not re-add. See exp_avx2.h for the shared
# AVX2 exp approximation.
if(QUANT_AVX512)
  target_sources(quant_math PRIVATE src/math/math_avx512.cpp)
endif()
target_include_directories(quant_math PUBLIC ${FUSION_PUBLIC_INCLUDE})
target_link_libraries(quant_math PUBLIC quant_core)

add_library(quant_format
  src/codec/quant_format.cpp
  src/codec/qckpt_format.cpp
  src/codec/codebook.cpp
  src/codec/format_planner.cpp
  src/codec/format_registry.cpp
  src/codec/block_codec.cpp
  src/codec/staircheck.cpp
  src/codec/mx_ha.cpp
  src/codec/hash_digest.cpp
  src/codec/research_outlier.cpp
  src/codec/research_codebook_merger.cpp
  src/codec/fusion_imatrix.cpp
  src/codec/vector_quantizer.cpp
  src/codec/quant_engines_core.cpp
  src/codec/quant_engines_fp.cpp
  src/codec/quant_engines_quant1.cpp
  src/codec/quant_engines_quant2.cpp
  src/codec/quant_engines_quant4.cpp
  src/codec/quant_engines_quant8.cpp
  src/codec/quant_engines_quant.cpp
)
target_include_directories(quant_format PUBLIC ${FUSION_PUBLIC_INCLUDE})
target_link_libraries(quant_format PUBLIC quant_math)

add_library(quant_kernel
  src/kernel/kernel_tl.cpp
  src/kernel/kernel_quant8.cpp
  src/kernel/kernel_quant4.cpp
  src/kernel/kernel_q3.cpp
  src/kernel/kernel_q6.cpp
  src/kernel/kernel_q12.cpp
  src/kernel/kernel_q24.cpp
  src/kernel/kernel_gemm.cpp
  src/kernel/int8_quant.cpp
  src/kernel/kernel_production.cpp
)
target_include_directories(quant_kernel PUBLIC ${FUSION_PUBLIC_INCLUDE})
target_link_libraries(quant_kernel PUBLIC quant_format)

add_library(quant_model
  src/model/transformer.cpp
  src/model/hybrid_scheduler.cpp
  src/model/hybrid_block.cpp
  src/model/hybrid_expert.cpp
  src/model/hybrid_moe_model.cpp
  src/model/research_mor.cpp
  src/model/research_ncm.cpp
  src/model/model.cpp
  src/model/kv_cache.cpp
  src/model/kv_cache_quant4.cpp
  src/model/autograd_engine.cpp
  src/model/autograd_functions.cpp
  src/model/autograd_grad.cpp
  src/kernel/flash_attention.cpp
)
target_include_directories(quant_model PUBLIC ${FUSION_PUBLIC_INCLUDE})
target_link_libraries(quant_model PUBLIC quant_kernel)

# Architecture models (W0-W2): catalog registry/factory, graph-builder IR,
# mock container files, W1 recurrent bases, W2 direct-graph archs.
add_library(quant_arch_models STATIC
  src/model/arch_graph.cpp
  src/model/arch_model.cpp
  src/model/mock_gguf.cpp
  src/model/arch/mamba_base.cpp
  src/model/arch/delta_net_base.cpp
  src/model/arch/lfm_base.cpp
  src/model/arch/rwkv6_base.cpp
  src/model/arch/rwkv7_base.cpp
  src/model/arch/llama_arch.cpp
  src/model/arch/qwen.cpp
  src/model/arch/qwen2.cpp
  src/model/arch/qwen3.cpp
  src/model/arch/dense_backbone.cpp
  src/model/arch/baichuan.cpp
  src/model/arch/exaone.cpp
  src/model/arch/exaone4.cpp
  src/model/arch/internlm2.cpp
  src/model/arch/smollm3.cpp
  src/model/arch/arcee.cpp
  src/model/arch/qwen2moe.cpp
  src/model/arch/qwen3moe.cpp
  src/model/arch/granite.cpp
  src/model/arch/granite_swa.cpp
  src/model/arch/granite_moe.cpp
  src/model/arch/minicpm.cpp
  src/model/arch/olmo.cpp
  src/model/arch/olmo2.cpp
  src/model/arch/olmoe.cpp
  src/model/arch/xverse.cpp
  src/model/arch/seed_oss.cpp
  src/model/arch/plamo.cpp
  src/model/arch/plamo3.cpp
  src/model/arch/bailingmoe.cpp
  src/model/arch/codeshell.cpp
  src/model/arch/falcon.cpp
  src/model/arch/gptneox.cpp
  src/model/arch/gemma.cpp
  src/model/arch/gemma2.cpp
  src/model/arch/gemma3.cpp
  src/model/arch/refact.cpp
  src/model/arch/mpt.cpp
  src/model/arch/apertus.cpp
  src/model/arch/spark2_5.cpp
  src/model/arch/talkie.cpp
  src/model/arch/nanbeige.cpp
  src/model/arch/deci.cpp
  src/model/arch/minicpm3.cpp
  src/model/arch/plamo2.cpp
  src/model/arch/grok.cpp
  src/model/arch/limite.cpp
  src/model/arch/eagle3.cpp
  src/model/arch/raon1_mini.cpp
  src/model/arch/llama4.cpp
  src/model/arch/hy_v3.cpp
  src/model/arch/domyn_edge.cpp
  src/model/arch/ricursive.cpp
  src/model/arch/llada.cpp
  src/model/arch/bitnet.cpp
  src/model/arch/arctic.cpp
  src/model/arch/chatglm.cpp
  src/model/arch/glm4.cpp
  src/model/arch/mistral3.cpp
  src/model/arch/cohere2.cpp
  src/model/arch/starcoder2.cpp
  src/model/arch/bloom.cpp
  src/model/arch/phi2.cpp
  src/model/arch/orion.cpp
  src/model/arch/smallthinker.cpp
  src/model/arch/openai_moe.cpp
  src/model/arch/command_r.cpp
  src/model/arch/stablelm.cpp
  src/model/arch/maincoder.cpp
  src/model/arch/openelm.cpp
  src/model/arch/jais.cpp
  src/model/arch/jais2.cpp
  src/model/arch/mellum.cpp
  src/model/arch/nemotron.cpp
  src/model/arch/gpt2.cpp
  src/model/arch/starcoder.cpp
  src/model/arch/rnd1.cpp
  src/model/arch/hunyuan_dense.cpp
  src/model/arch/hunyuan_moe.cpp
  src/model/arch/minimax_m2.cpp
  src/model/arch/phimoe.cpp
  src/model/arch/ernie45.cpp
  src/model/arch/ernie45_moe.cpp
  src/model/arch/dots1.cpp
  src/model/arch/phi3.cpp
  src/model/arch/mamba.cpp
  src/model/arch/mamba2.cpp
  src/model/arch/falcon_h1.cpp
  src/model/arch/bailingmoe2.cpp
  src/model/arch/dbrx.cpp
  src/model/arch/afmoe.cpp
  src/model/arch/deepseek.cpp
  src/model/arch/lfm2.cpp
  src/model/arch/lfm2moe.cpp
  src/model/arch/glm4moe.cpp
  src/model/arch/jamba.cpp
  src/model/arch/granite_hybrid.cpp
  src/model/arch/grovemoe.cpp
  src/model/arch/llada_moe.cpp
  src/model/arch/minicpm5_moe.cpp
  src/model/arch/nemotron_h.cpp
  src/model/arch/nemotron_h_moe.cpp
  src/model/arch/cohere2moe.cpp
  src/model/arch/exaone_moe.cpp
  src/model/arch/laguna.cpp
  src/model/arch/lfm3.cpp
  src/model/arch/maion_coder.cpp
  src/model/arch/deepseek2.cpp
  src/model/arch/glm_dsa.cpp
  src/model/arch/deepseek32.cpp
  src/model/arch/dots3note.cpp
  src/model/arch/zaya1.cpp
  src/model/arch/pangu_embed.cpp
  src/model/arch/hrm_text.cpp
  src/model/arch/k2_horizon.cpp
  src/model/arch/dream.cpp
  src/model/arch/flint.cpp
  src/model/arch/kolibri1.cpp
  src/model/arch/beam.cpp
  src/model/arch/maple.cpp
  src/model/arch/clover_moe.cpp
  src/model/arch/ergo.cpp
  src/model/arch/qwen35.cpp
  src/model/arch/qwen35moe.cpp
  src/model/arch/qwen3next.cpp
  src/model/arch/bailingmoe3.cpp
  src/model/arch/kimi_linear.cpp
  src/model/arch/kimi_k3.cpp
  src/model/arch/kimi_k31.cpp
  src/model/arch/minimax_m3.cpp
  src/model/arch/dflash.cpp
  src/model/arch/glm5_next.cpp
  src/model/arch/metis16.cpp
  src/model/arch/hy_v4_flash.cpp
  src/model/arch/inkling2.cpp
  src/model/arch/qwen4exp.cpp
  src/model/arch/minimax01.cpp
  src/model/arch/muse_spark.cpp
  src/model/arch/step35.cpp
  src/model/arch/mimo2.cpp
  src/model/arch/muse_glimmer.cpp
  src/model/arch/mistral_large4.cpp
  src/model/arch/deepseek4.cpp
  src/model/arch/hy_v4.cpp
  src/model/arch/xing4.cpp
  src/model/arch/gemma4.cpp
  src/model/arch/gemma4_assistant.cpp
  src/model/arch/qwen2vl.cpp
  src/model/arch/paddleocr.cpp
  src/model/arch/hunyuan_vl.cpp
  src/model/arch/cogvlm.cpp
  src/model/arch_factory.cpp
  src/model/quant_arch_load.cpp
)
target_include_directories(quant_arch_models PUBLIC ${FUSION_PUBLIC_INCLUDE})
target_link_libraries(quant_arch_models PRIVATE quant_format quant_wire_dequant fusion-common)
set_target_properties(quant_arch_models PROPERTIES CXX_STANDARD 20)
# The executor TU is always compiled: with QUANT_TENSOR_CORE=ON it is the
# real tensor-core implementation; with it OFF the same TU compiles its
# loud-fail stub API (see src/model/arch_executor.cpp) so consumers that
# link quant_arch_models unconditionally (test_arch_executor,
# test_quant_arch_load, quant_model_server) still link, and run() fails
# loudly by name instead of dying at link time with undefined symbols.
target_sources(quant_arch_models PRIVATE src/model/arch_executor.cpp)
if(QUANT_TENSOR_CORE)
  target_compile_definitions(quant_arch_models PRIVATE FUSION_ARCH_EXECUTOR_HAS_TENSOR_CORE=1)
  target_include_directories(quant_arch_models PRIVATE third_party/tensor-core/include third_party/tensor-core/src)
  target_link_libraries(quant_arch_models PRIVATE quant-tensor quant-tensor-base quant-tensor-cpu)
endif()

add_library(quant_inference
  src/inference/sampler.cpp
  src/inference/generator.cpp
  src/common/fusion_core_seam_bindings.cpp
)
target_include_directories(quant_inference PUBLIC ${FUSION_PUBLIC_INCLUDE})
# generator.cpp includes quant/tokenizer.h (Tokenizer* members + calls):
# the dependency must be declared or static-link order breaks. Found via
# ASAN CI (2026-09-13): -fsanitize=undefined vptr checks keep a typeinfo
# reference to BPETokenizer alive that normal builds optimize out, so only
# the ASAN link died (undefined reference to `typeinfo for BPETokenizer`).
target_link_libraries(quant_inference PUBLIC quant_model quant_tokenizer)

add_library(quant_tokenizer
  src/tokenizer/bpe_tokenizer_advanced.cpp
  src/tokenizer/bpe_tokenizer_bpe.cpp
  src/tokenizer/bpe_tokenizer_unicode.cpp
  src/tokenizer/qwen35_tokenizer.cpp
  src/tokenizer/text_utf8.cpp
  src/tokenizer/text_unicode.cpp
  src/tokenizer/text_unicode_data.cpp
  src/tokenizer/vocab.cpp
  src/server/json_parser.cpp
  src/inference/grammar.cpp
  src/inference/json_schema.cpp
  src/inference/json_schema_to_grammar.cpp
  src/core/dataset.cpp
  # qwen35_tokenizer.cpp parses tokenizer.json via JsonValue; previously
  # every executable consumer had to compile json_parser.cpp separately
  # (any other consumer, e.g. quant_engine via Qwen35Tokenizer, failed
  # to link). Archive members pull on demand, so per-exe copies stay safe.
  src/server/json_parser.cpp
)
target_include_directories(quant_tokenizer PUBLIC ${FUSION_PUBLIC_INCLUDE})
target_link_libraries(quant_tokenizer PUBLIC quant_core)

# Shared GGUF wire-tensor dequantizer (one implementation for the
# server loader and the multimodal text glue; stdlib-only).
add_library(quant_wire_dequant STATIC
  src/model/wire_dequant.cpp
)
target_include_directories(quant_wire_dequant PUBLIC ${FUSION_PUBLIC_INCLUDE})
target_link_libraries(quant_wire_dequant PUBLIC quant_core)
set_target_properties(quant_wire_dequant PROPERTIES CXX_STANDARD 20)

# Input-side HF checkpoint format adapters (third_party home by operator
# order): clean-room C++20 dequantizers GPTQ/AWQ/bitsandbytes-4bit/FP8 ->
# F32 feeding the converter below. No Fusion format codes are added.
add_subdirectory(third_party/quant-format-adapters)

# Model wire file library (L8): reader/writer + HF converter core.
# Placement under src/adapters is justified beside the existing bridge
# loaders; the library is dependency-free so it wires into the main build
# directly instead of waiting on the adapters tree migration.
add_library(quant_model_wire
  src/adapters/src/model_wire.cpp
  src/adapters/src/quant_wire.cpp
  src/adapters/src/hf_model_converter.cpp
  src/adapters/src/hf_config.cpp
  src/adapters/src/hf_tokenizer_spec.cpp
)
target_include_directories(quant_model_wire PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/adapters/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(quant_model_wire PUBLIC quant_core quant_wire_dequant PRIVATE quant_format_adapters quant_format)

add_library(quant_trainer
  src/trainer/optimizer.cpp
  src/trainer/scheduler.cpp
  src/trainer/eval.cpp
  src/codec/ste_quantizer.cpp
  src/codec/qat.cpp
  src/trainer/finetune.cpp
  src/trainer/fine_tuning.cpp
  src/trainer/research_ein.cpp
  src/core/log_writer.cpp
  src/trainer/distributed.cpp
  src/trainer/native_weight.cpp
  src/trainer/native_trainer.cpp
  src/trainer/hf_streamer.cpp
  src/trainer/moe_trainer.cpp
  src/trainer/hpo_nas.cpp
  src/trainer/ddp.cpp
  src/trainer/pipeline.cpp
  src/trainer/reward.cpp
  src/trainer/continual_engine.cpp
  src/trainer/trainer_core.cpp
  src/trainer/trainer_data.cpp
  src/trainer/trainer_rl.cpp
  src/trainer/trainer_rl_ops.cpp
  src/trainer/rollout_worker.cpp
  src/trainer/training_utils.cpp
  src/trainer/zero_offload.cpp
  src/trainer/zero_optimizer_core.cpp
  src/trainer/zero_optimizer_mem.cpp
  src/trainer/qckpt_optimizer_bridge.cpp
)
target_include_directories(quant_trainer PUBLIC ${FUSION_PUBLIC_INCLUDE})
target_link_libraries(quant_trainer PUBLIC quant_model quant_inference quant_tokenizer quant_continual)

add_library(quant_engine
  engines/inference/inference.cpp
  engines/inference/stream.cpp
  engines/quant/quantize.cpp
  engines/quant/codec.cpp
  src/trainer/code_gen.cpp
)
target_include_directories(quant_engine PUBLIC ${FUSION_PUBLIC_INCLUDE}
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/engines/inference>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/engines/quant>)
target_link_libraries(quant_engine PUBLIC quant_inference quant_tokenizer)
# quant_adapter is added later (conditional on QUANT_BUILD_ADAPTERS);
# the engine->adapter GGUF link is attached there via if(TARGET ...).



add_library(quant_dense
  engines/trainer/dense/trainer.cpp
  engines/trainer/dense/dataloader.cpp
  engines/trainer/dense/optim.cpp
  engines/trainer/dense/loss.cpp
  engines/trainer/dense/parallel.cpp
  engines/trainer/dense/unified.cpp
  engines/trainer/dense/eval.cpp
  engines/trainer/dense/qat.cpp
  engines/trainer/dense/continual.cpp
  engines/trainer/dense/finetune.cpp
  engines/trainer/dense/schedulers.cpp
  engines/trainer/dense/losses.cpp
  engines/trainer/dense/opt_factory.cpp
  engines/trainer/dense/precision.cpp
  engines/trainer/dense/checkpoint.cpp
  engines/trainer/dense/callbacks.cpp
  engines/trainer/dense/distributed.cpp
  engines/trainer/dense/profiler.cpp
  engines/trainer/dense/ema.cpp
  engines/trainer/dense/noise.cpp
  engines/trainer/dense/data_augment.cpp
  engines/trainer/dense/curriculum.cpp
  engines/trainer/dense/metrics_dense.cpp
  engines/trainer/dense/lora.cpp
  engines/trainer/dense/distill.cpp
  engines/trainer/dense/regularizers.cpp
  engines/trainer/dense/rl_align.cpp
  engines/trainer/dense/grad_utils.cpp
  engines/trainer/dense/sampler.cpp
  engines/trainer/dense/init.cpp
  engines/trainer/dense/hooks.cpp
  engines/trainer/dense/swa.cpp
  engines/trainer/dense/pruning.cpp
  engines/trainer/dense/flops.cpp
  engines/trainer/dense/mtp.cpp
  engines/trainer/dense/gradcheck.cpp
)
target_include_directories(quant_dense PUBLIC ${FUSION_PUBLIC_INCLUDE}
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/engines/trainer/dense>)
target_link_libraries(quant_dense PUBLIC quant_trainer quant_continual)

add_library(quant_moe
  engines/trainer/moe/moe.cpp
  engines/trainer/moe/dispatch.cpp
  engines/trainer/moe/routers.cpp
  engines/trainer/moe/expert_parallel.cpp
  engines/trainer/moe/aux_losses.cpp
  engines/trainer/moe/layers.cpp
  engines/trainer/moe/moe_pipeline.cpp
  engines/trainer/moe/moe_eval.cpp
)
target_include_directories(quant_moe PUBLIC ${FUSION_PUBLIC_INCLUDE}
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/engines/trainer/moe>
)
target_link_libraries(quant_moe PUBLIC quant_model)

# GPU compute library (Cross-platform, all 18 backends registered)
if(WIN32)
  add_library(quant_gpu src/backend/gpu_compute.cpp src/backend/gpu_compute_full.cpp src/backend/gpu_compute_vulkan.cpp src/backend/gpu_compute_cuda.cpp src/backend/igpu_zero_copy.cpp src/backend/gpu_compute_sycl.cpp src/backend/gpu_compute_cann.cpp src/backend/gpu_compute_rpc.cpp src/backend/gpu_compute_metal.cpp src/backend/gpu_compute_openvino.cpp src/backend/gpu_compute_virtgpu.cpp src/backend/gpu_compute_webgpu.cpp src/backend/gpu_compute_zendnn.cpp src/backend/gpu_compute_hexagon.cpp src/backend/gpu_compute_hip.cpp src/backend/gpu_compute_musa.cpp src/backend/gpu_compute_opencl.cpp src/backend/gpu_compute_zdnn.cpp)
  target_include_directories(quant_gpu PUBLIC ${FUSION_PUBLIC_INCLUDE})
  target_link_libraries(quant_gpu PUBLIC quant_core)
  target_link_libraries(quant_gpu PUBLIC d3d12 dxgi d3dcompiler)
  # gpu_compute_rpc.cpp uses Winsock; MinGW needs the import library named.
  target_link_libraries(quant_gpu PUBLIC ws2_32)
  target_compile_definitions(quant_gpu PRIVATE QUANT_USE_DIRECTX)
  target_sources(quant_gpu PRIVATE src/backend/gpu_extras.cpp)
else()
  add_library(quant_gpu src/backend/gpu_compute.cpp src/backend/gpu_compute_full.cpp src/backend/gpu_compute_vulkan.cpp src/backend/gpu_compute_cuda.cpp src/backend/igpu_zero_copy.cpp src/backend/gpu_compute_sycl.cpp src/backend/gpu_compute_cann.cpp src/backend/gpu_compute_rpc.cpp src/backend/gpu_compute_metal.cpp src/backend/gpu_compute_openvino.cpp src/backend/gpu_compute_virtgpu.cpp src/backend/gpu_compute_webgpu.cpp src/backend/gpu_compute_zendnn.cpp src/backend/gpu_compute_hexagon.cpp src/backend/gpu_compute_hip.cpp src/backend/gpu_compute_musa.cpp src/backend/gpu_compute_opencl.cpp src/backend/gpu_compute_zdnn.cpp)
  target_include_directories(quant_gpu PUBLIC ${FUSION_PUBLIC_INCLUDE})
endif()

# Hardware backend abstraction
add_library(quant_backend
  src/backend/backend.cpp
)
target_include_directories(quant_backend PUBLIC ${FUSION_PUBLIC_INCLUDE})
# quant_kernel is required: backend.cpp:155 calls kernel::avx2_gemm. The
# dependency was invisible while the AVX2 path was compiled out (see
# .plan/inference-gauntlet/BASELINE.md §7) — with AVX2 enabled the link
# failed on an undefined quant::kernel::avx2_gemm.
target_link_libraries(quant_backend PUBLIC quant_math quant_kernel quant_gpu)
# backend.cpp uses Winsock (distributed ports) on Windows; on MinGW the
# import library must be named explicitly or every consumer fails to link
# (bench_inferno hit this first). PUBLIC so consumers inherit it.
if(WIN32)
    target_link_libraries(quant_backend PUBLIC ws2_32)
endif()

# All MoE variants
add_library(quant_moe_variants
  src/model/moe_core.cpp
  src/model/moe_variants.cpp
  src/model/moe_model.cpp
  src/model/expert_parallel.cpp
  src/model/expert_prefetch.cpp
  src/model/moe_advanced_support.cpp
  src/model/moe_quantized_test_core.cpp
  src/model/moe_quantized_test_extra.cpp
  src/model/mommoe_block.cpp
  src/model/native_quant_moe.cpp
)
target_include_directories(quant_moe_variants PUBLIC ${FUSION_PUBLIC_INCLUDE})
target_link_libraries(quant_moe_variants PUBLIC quant_model quant_backend quant_trainer)

# Distributed training (tensor parallelism, FSDP)
add_library(quant_distributed
  src/trainer/tensor_parallelism.cpp
  src/trainer/fsdp.cpp
)
target_include_directories(quant_distributed PUBLIC ${FUSION_PUBLIC_INCLUDE})
target_link_libraries(quant_distributed PUBLIC quant_model quant_kernel)

# Cat D: Inference optimization
add_library(quant_inference_opt
  src/inference/inference_opt.cpp
  src/inference/inference_attention.cpp
  src/inference/inference_paging.cpp
  src/inference/inference_speculative.cpp
  src/inference/inference_kv.cpp
  src/inference/inference_lowprec.cpp
  src/inference/inference_serve.cpp
)
target_include_directories(quant_inference_opt PUBLIC ${FUSION_PUBLIC_INCLUDE})
target_link_libraries(quant_inference_opt PUBLIC quant_model quant_inference)

# Cat F: MoE enhancement
add_library(quant_moe_enhance
  src/model/moe_enhance.cpp
)
target_include_directories(quant_moe_enhance PUBLIC ${FUSION_PUBLIC_INCLUDE})
target_link_libraries(quant_moe_enhance PUBLIC quant_model quant_moe_variants)

# Cat G: AGI Pipeline
add_library(quant_agi
  src/agi/agi.cpp
  src/agi/agi_flywheel.cpp
  src/agi/agi_extended.cpp
  src/agi/meta_cognition.cpp
  src/agi/self_eval.cpp
  src/agi/world_model.cpp
  src/agi/multi_agent.cpp
  src/agi/agi_guardrails.cpp
  src/agi/sandbox.cpp
)
target_include_directories(quant_agi PUBLIC ${FUSION_PUBLIC_INCLUDE})
target_link_libraries(quant_agi PUBLIC quant_trainer quant_model)

# Cat H: Multi-Modal
add_library(quant_multimodal
  src/multimodal/multimodal.cpp
  src/multimodal/multimodal_cross_attn.cpp
  src/multimodal/multimodal_fusion.cpp
  engines/trainer/multimodal/dense/modalities.cpp
  engines/trainer/multimodal/dense/codecs.cpp
  engines/trainer/multimodal/moe/modalities.cpp
  engines/trainer/multimodal/dense/vision.cpp
  engines/trainer/multimodal/dense/audio.cpp
  engines/trainer/multimodal/dense/projection.cpp
  engines/trainer/multimodal/dense/fusion_layers.cpp
  engines/trainer/multimodal/moe/mm_router.cpp
  engines/trainer/multimodal/moe/mm_experts.cpp
  engines/trainer/multimodal/moe/mm_fusion.cpp
  engines/trainer/multimodal/dense/video.cpp
  engines/trainer/multimodal/dense/cross_modal.cpp
)
target_include_directories(quant_multimodal PUBLIC ${FUSION_PUBLIC_INCLUDE}
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/engines/trainer/multimodal/dense>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/engines/trainer/multimodal/moe>
)
target_link_libraries(quant_multimodal PUBLIC quant_model)
target_link_libraries(quant_multimodal PUBLIC quant_tokenizer quant_trainer)

# Cat I: Production (HTTP server, logging, config, C API, plugins)
add_library(quant_production
  src/server/production_core.cpp
  src/server/production_gen.cpp
  src/server/production_api.cpp
  src/server/production_gen_ops.cpp
  src/server/http_server.cpp
  # src/server/json_parser.cpp moved to quant_tokenizer (JsonValue is the
  # schema/grammar surface); quant_production links quant_tokenizer PUBLIC.
)
target_include_directories(quant_production PUBLIC ${FUSION_PUBLIC_INCLUDE})
target_link_libraries(quant_production PUBLIC quant_model quant_inference quant_tokenizer)
if(WIN32)
  target_link_libraries(quant_production PUBLIC ws2_32)
endif()

# Vulkan compute backend (dynamically loaded at runtime, no SDK required)
option(QUANT_VULKAN "Enable Vulkan compute backend (dynamically loaded)" ON)
if(QUANT_VULKAN AND WIN32)
  target_compile_definitions(quant_gpu PRIVATE QUANT_USE_VULKAN)
endif()

# CUDA compute backend (dynamically loaded at runtime, no SDK required)
option(QUANT_CUDA "Enable CUDA compute backend (dynamically loaded)" ON)
if(QUANT_CUDA)
  target_compile_definitions(quant_gpu PRIVATE QUANT_USE_CUDA)
  target_compile_definitions(quant_backend PRIVATE QUANT_USE_CUDA)
endif()

# W2.2 CUDA depth: nvcc-compiled tiled kernels. When nvcc exists at configure
# time, src/backend/cuda/kernels.cu is compiled to a cubin for the archs the
# build targets and embedded as a byte array (quant_cuda_tiled_cubin.h).
# The runtime prefers the cubin's gemm_tiled_kernel and falls back to the
# embedded PTX gemm_kernel on any host/arch without it — the PTX path is
# never removed.
option(QUANT_CUDA_TILED "Build nvcc-compiled tiled CUDA kernels when nvcc is available" ON)
if(QUANT_CUDA AND QUANT_CUDA_TILED)
  find_program(NVCC_EXECUTABLE nvcc)
  if(NVCC_EXECUTABLE)
    message(STATUS "nvcc found: ${NVCC_EXECUTABLE} -> building tiled CUDA kernels")
    # Fatbin the archs the release matrix targets; sm_75 covers T4, 80 Ampere,
    # 89 Ada, 90 Hopper. One cubin with multiple targets keeps the runtime
    # simple: the driver picks the best matching image from the fatbin.
    set(_cuda_tiled_cubin "${CMAKE_BINARY_DIR}/quant_cuda_tiled.fatbin")
    set(_cuda_tiled_hdr "${CMAKE_BINARY_DIR}/quant_cuda_tiled_cubin.h")
    # W2.2c: gencode list must be driven by the ACTUAL nvcc version. Kaggle's
    # T4 image ships CUDA 11.8 where compute_89/90 are unparseable and the
    # build dies exactly as observed (v3, 2027-01-01). Parse --version at
    # configure time and emit only the archs this nvcc understands.
    execute_process(COMMAND "${NVCC_EXECUTABLE}" --version
                    OUTPUT_VARIABLE _nvcc_version_out
                    ERROR_QUIET)
    string(REGEX MATCH "release ([0-9]+)\\.([0-9]+)" _nvcc_match "${_nvcc_version_out}")
    set(_cuda_major "${CMAKE_MATCH_1}")
    set(_cuda_minor "${CMAKE_MATCH_2}")
    if(NOT _cuda_major)
      message(WARNING "nvcc --version unparseable; tiled CUDA disabled")
      set(_cuda_tiled_ok OFF)
    else()
      set(_cuda_tiled_ok ON)
      set(_cuda_gencodes "-gencode;arch=compute_75,code=sm_75")
      if(_cuda_major GREATER 11 OR (_cuda_major EQUAL 11 AND _cuda_minor GREATER_EQUAL 1))
        list(APPEND _cuda_gencodes "-gencode;arch=compute_80,code=sm_80")
      endif()
      if(_cuda_major GREATER 11 OR (_cuda_major EQUAL 11 AND _cuda_minor GREATER_EQUAL 8))
        list(APPEND _cuda_gencodes "-gencode;arch=compute_89,code=sm_89")
      endif()
      if(_cuda_major GREATER_EQUAL 12)
        list(APPEND _cuda_gencodes "-gencode;arch=compute_90,code=sm_90")
      endif()
      message(STATUS "nvcc CUDA ${_cuda_major}.${_cuda_minor} -> tiled gencodes: ${_cuda_gencodes}")
    endif()
    set(_cuda_tiled_cubin "${CMAKE_BINARY_DIR}/quant_cuda_tiled.cubin")
    set(_cuda_tiled_hdr "${CMAKE_BINARY_DIR}/quant_cuda_tiled_cubin.h")
    if(_cuda_tiled_ok)
    add_custom_command(
      OUTPUT "${_cuda_tiled_cubin}" "${_cuda_tiled_hdr}"
      COMMAND "${NVCC_EXECUTABLE}" -fatbin
              ${_cuda_gencodes}
              -o "${_cuda_tiled_cubin}"
              "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/cuda/kernels.cu"
      COMMAND ${CMAKE_COMMAND}
              -DINPUT=${_cuda_tiled_cubin}
              -DOUTPUT=${_cuda_tiled_hdr}
              -DNAMESPACE=quant_cuda_tiled::array
              -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.cmake"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/cuda/kernels.cu"
              "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.cmake"
      COMMENT "nvcc: tiled CUDA kernels -> cubin -> embedded header"
      VERBATIM)
    add_custom_target(quant_cuda_tiled_gen DEPENDS "${_cuda_tiled_hdr}")
    target_sources(quant_gpu PRIVATE "${_cuda_tiled_hdr}")
    add_dependencies(quant_gpu quant_cuda_tiled_gen)
    target_include_directories(quant_gpu PRIVATE "${CMAKE_BINARY_DIR}")
    target_compile_definitions(quant_gpu PRIVATE QUANT_HAS_CUDA_TILED)
    endif()  # _cuda_tiled_ok
  else()
    message(STATUS "nvcc not found: tiled CUDA kernels disabled, PTX fallback stays")
  endif()
endif()

# Optional backend paths (dlopen-based backends; SDK presence is probed at
# runtime, these options compile in the matching QUANT_USE_* path for
# release flavor builds. Default OFF keeps standard builds unchanged.)
foreach(_quant_backend OPENCL OPENVINO SYCL ROCM CANN HEXAGON MUSA WEBGPU VIRTGPU ZENDNN)
  option(QUANT_${_quant_backend} "Enable ${_quant_backend} backend path" OFF)
  if(QUANT_${_quant_backend})
    target_compile_definitions(quant_gpu PRIVATE QUANT_USE_${_quant_backend})
    target_compile_definitions(quant_backend PRIVATE QUANT_USE_${_quant_backend})
  endif()
endforeach()

# SYCL FP16 toggle: with QUANT_SYCL=ON under the Intel compiler (icpx/icx),
# device kernels compile with -fsycl; QUANT_SYCL_FP16 additionally stores
# half in device buffers (the linux SYCL FP16 release asset). Without the
# Intel compiler the SYCL TU keeps its fail-loud no-kernel behavior.
option(QUANT_SYCL_FP16 "SYCL device buffers/kernels use FP16 (requires QUANT_SYCL with icpx/icx)" OFF)
if(QUANT_SYCL AND CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
  target_compile_options(quant_gpu PRIVATE -fsycl)
  target_link_options(quant_gpu PRIVATE -fsycl)
  if(QUANT_SYCL_FP16)
    target_compile_definitions(quant_gpu PRIVATE QUANT_SYCL_FP16)
    target_compile_definitions(quant_backend PRIVATE QUANT_SYCL_FP16)
  endif()
endif()

# Apple ObjC runtime: gpu_compute_metal.cpp calls objc_getClass/objc_msgSend/
# sel_registerName directly (dynamic Metal dispatch, no Metal SDK needed).
# These live in libobjc (/usr/lib) — NOT auto-linked for plain C++ targets,
# so every Apple link otherwise dies with "_objc_getClass/_objc_msgSend/
# _sel_registerName not found" (macOS CI, bench_hardware link, 2026-09-13).
if(APPLE)
  target_link_libraries(quant_gpu PUBLIC "-lobjc")
endif()

if(QUANT_BUILD_TOOLS)
  add_executable(gen_ladder scripts/gen_ladder.cpp)
  target_include_directories(gen_ladder PRIVATE include)

  add_executable(quant_infer tools/infer.cpp
    src/tokenizer/qwen35_tokenizer.cpp
    src/server/json_parser.cpp
  )
  target_include_directories(quant_infer PRIVATE engines/inference)
  target_link_libraries(quant_infer PRIVATE quant_engine quant_tokenizer)

  # ============================================================================
  # transformers-cli — ONE CLI exposing ALL Transformers-Fusion repo
  # functionality. Styled like llama.cpp `llama-cli`, but MY repo functions.
  # Product: Transformers-Fusion / TransCender. NOT llama.cpp. NOT Inferno.
  # CLI name transformers-cli; aliases transformers, transformers-fusion-cli
  # (formerly Transformers-Fusion CLI). Honest no-fake; converters LOSSY;
  # NOT claim model-run; NOT claim CUDA; CUDA `.target sm_75`. No commit/push.
  # Requires QUANT_BUILD_ADAPTERS=ON (wraps `.quant` hub convert + adapters).
  # ============================================================================
  if(QUANT_BUILD_ADAPTERS)
    add_executable(transformers-cli tools/transformers_cli.cpp
      src/tokenizer/qwen35_tokenizer.cpp
      src/server/json_parser.cpp
    )
    target_include_directories(transformers-cli PRIVATE
      engines/inference
      src/adapters/include
      "${CMAKE_BINARY_DIR}"
    )
    target_link_libraries(transformers-cli PRIVATE
      quant_engine quant_tokenizer quant_format quant_core quant_backend
      quant_model quant_kernel quant_adapter quant_config
    )
    set_target_properties(transformers-cli PROPERTIES OUTPUT_NAME "transformers-cli")
    # Honest aliases: transformers, transformers-fusion-cli (same binary, no rename trickery)
    add_custom_command(TARGET transformers-cli POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              $<TARGET_FILE:transformers-cli>
              $<TARGET_FILE_DIR:transformers-cli>/transformers-fusion-cli$<TARGET_FILE_SUFFIX:transformers-cli>
      COMMENT "Creating honest alias binary: transformers-fusion-cli"
    )

    # transformers-launcher — `transformers` / `tf` shim (OpenCode-style combine):
    # no args -> interactive transformers-tui; with args -> transformers-cli one-shot.
    add_executable(transformers-launcher tools/transformers_launcher.cpp)
    set_target_properties(transformers-launcher PROPERTIES OUTPUT_NAME "transformers-launcher")
    # fusion-imatrix — honest minimal importance + precision allocation for my MX + formats.
    # NOT claim existing imatrix; NOT guaranteed quality; NOT real-PPL; NOT bit-exact; NOT Inferno.
    add_executable(fusion-imatrix tools/fusion_imatrix.cpp)
    target_link_libraries(fusion-imatrix PRIVATE quant_format quant_core quant_config)
    set_target_properties(fusion-imatrix PROPERTIES OUTPUT_NAME "fusion-imatrix")

    # `transformers` and `tf` are launcher binaries (NOT simple CLI copies).
    add_custom_command(TARGET transformers-launcher POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              $<TARGET_FILE:transformers-launcher>
              $<TARGET_FILE_DIR:transformers-launcher>/transformers$<TARGET_FILE_SUFFIX:transformers-launcher>
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              $<TARGET_FILE:transformers-launcher>
              $<TARGET_FILE_DIR:transformers-launcher>/tf$<TARGET_FILE_SUFFIX:transformers-launcher>
      COMMENT "Creating launchable aliases: transformers, tf"
    )

    # ==========================================================================
    # transformers-tui — INTERACTIVE stays-open TUI (menu + arrow keys).
    # Distinct from transformers-cli (scriptable ONE-SHOT + exit). Dispatches
    # to transformers-cli. NOT llama.cpp. NOT Inferno. NOT claim model-run.
    # ==========================================================================
    add_executable(transformers-tui tools/transformers_tui.cpp)
    target_link_libraries(transformers-tui PRIVATE quant_core quant_config)
    set_target_properties(transformers-tui PROPERTIES OUTPUT_NAME "transformers-tui")

    # Install: add executables to PATH target; aliases transformers + tf.
    # `cmake --install <build> --prefix <dir>`. System install = choose prefix.
    install(TARGETS transformers-cli transformers-tui transformers-launcher fusion-imatrix RUNTIME DESTINATION bin)
    # `transformers` / `tf` = launcher (no args -> TUI; args -> CLI one-shot)
    install(PROGRAMS
      $<TARGET_FILE:transformers-launcher> DESTINATION bin RENAME transformers${CMAKE_EXECUTABLE_SUFFIX}
    )
    install(PROGRAMS
      $<TARGET_FILE:transformers-launcher> DESTINATION bin RENAME tf${CMAKE_EXECUTABLE_SUFFIX}
    )
    install(PROGRAMS
      $<TARGET_FILE:transformers-cli> DESTINATION bin RENAME transformers-fusion-cli${CMAKE_EXECUTABLE_SUFFIX}
    )
  endif()

  add_executable(quant_train tools/train.cpp)
  target_link_libraries(quant_train PRIVATE quant_dense quant_tokenizer)

  add_executable(train_64m tools/train_64m.cpp)
  target_link_libraries(train_64m PRIVATE quant_dense quant_trainer quant_tokenizer)

  add_executable(quant_finetune tools/finetune.cpp)
  target_link_libraries(quant_finetune PRIVATE quant_trainer)

  add_executable(quant_convert tools/convert.cpp)
  target_link_libraries(quant_convert PRIVATE quant_format)

  add_executable(quant_bench tools/bench.cpp)
  target_link_libraries(quant_bench PRIVATE quant_kernel quant_inference quant_tokenizer)

  add_executable(quant_info tools/info.cpp)
  target_link_libraries(quant_info PRIVATE quant_format)

  add_executable(quant_format_list tools/format_list.cpp)
  target_link_libraries(quant_format_list PRIVATE quant_format)

  add_executable(quant_serve tools/serve.cpp)
  target_link_libraries(quant_serve PRIVATE quant_production quant_model quant_tokenizer)

  add_executable(quant_quantize tools/quantize.cpp)
  target_link_libraries(quant_quantize PRIVATE quant_format quant_kernel)

  add_executable(quant_server tools/quant_server.cpp
    src/tokenizer/qwen35_tokenizer.cpp
    src/server/json_parser.cpp
  )
  target_link_libraries(quant_server PRIVATE quant_model quant_tokenizer)
  # tools/quant_server.cpp is a full HTTP server (QuantHTTPServer over
  # Winsock); it needs ws2_32 on Windows. quant_serve gets it transitively
  # via quant_production PUBLIC ws2_32, but quant_server links neither
  # quant_production nor quant_cpp_httplib, so declare it directly.
  if(WIN32)
    target_link_libraries(quant_server PRIVATE ws2_32)
  endif()

  add_executable(quant_evaluate tools/evaluate.cpp
    src/tokenizer/qwen35_tokenizer.cpp
    src/server/json_parser.cpp
  )
  target_link_libraries(quant_evaluate PRIVATE quant_model quant_inference quant_tokenizer quant_trainer)

  add_executable(generate_comparison_visuals tools/generate_comparison_visuals.cpp)
  target_link_libraries(generate_comparison_visuals PRIVATE quant_format quant_core quant_math)

  # L8: HF (llama/qwen2) -> model wire converter CLI + translated example.
  add_executable(hf_to_model_wire src/adapters/tools/hf_to_model_wire.cpp)
  target_link_libraries(hf_to_model_wire PRIVATE quant_model_wire)
  set_target_properties(hf_to_model_wire PROPERTIES CXX_STANDARD 20)

  add_executable(model_wire_dump examples/model_wire_dump/model_wire_dump.cpp)
  target_link_libraries(model_wire_dump PRIVATE quant_model_wire)
  set_target_properties(model_wire_dump PROPERTIES CXX_STANDARD 20)

  # GGUF-hash example (translated): per-tensor + chained model digests.
  add_executable(gguf_hash examples/gguf_hash/gguf_hash.cpp)
  target_link_libraries(gguf_hash PRIVATE quant_model_wire quant_format quant_core fusion_mtmd_hash)
  target_include_directories(gguf_hash PRIVATE third_party/fusion_mtmd_hash)
  set_target_properties(gguf_hash PROPERTIES CXX_STANDARD 20)
endif()

# ---- Fusion model server (src/model_server, exe fusion-model-server) ----
# The server implementation is self-contained (vendored cpp-httplib + JSON +
# SHA-256 under third_party/). Generation wiring (slice/server-generation):
# the runtime/sampling/common shims now call the real engines --
# fusion-common (src/common sampler + seam bindings over quant::Vocab),
# quant_inference (seam bindings TU), and quant_arch_models
# (quant::FusionExecutor, needs QUANT_TENSOR_CORE; without it decode
# fails loudly by name). The remaining model_shim_* files (arg/chat/log/
# misc/mtmd) stay as the declared L3 surface for those subsystems.
if(QUANT_BUILD_MODEL_SERVER)
  find_package(Threads REQUIRED)

  # OPT-L3-3: compile the vendored cpp-httplib implementation as its own
  # translation unit (its ~8k-line implementation is not reparsed per server
  # TU) and keep Windows headers lean (NOMINMAX) for the server targets.
  add_library(quant_cpp_httplib STATIC third_party/cpp-httplib/httplib.cpp)
  target_compile_definitions(quant_cpp_httplib PRIVATE NOMINMAX)
  target_include_directories(quant_cpp_httplib PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/cpp-httplib>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party>)
  target_link_libraries(quant_cpp_httplib PUBLIC Threads::Threads)
  if(WIN32)
    target_link_libraries(quant_cpp_httplib PUBLIC ws2_32)
  endif()

  enable_language(C)
  if(NOT TARGET fusion_mtmd_hash)
    add_subdirectory(third_party/fusion_mtmd_hash ${CMAKE_BINARY_DIR}/third_party/fusion_mtmd_hash)
  endif()

  add_library(quant_model_server STATIC
    src/model_server/model_chat.cpp
    src/model_server/model_common.cpp
    src/model_server/model_connect.cpp
    src/model_server/model_context.cpp
    src/model_server/model_decision.cpp
    src/model_server/model_http.cpp
    src/model_server/model_mcp.cpp
    src/model_server/model_models.cpp
    src/model_server/model_models_sched.cpp
    src/model_server/model_quantize.cpp
    src/model_server/model_queue.cpp
    src/model_server/server_kv_paging.cpp
    src/model_server/model_realtime.cpp
    src/model_server/model_schema.cpp
    src/model_server/model_server.cpp
    src/model_server/model_slot_sched.cpp
    src/model_server/model_stream.cpp
    src/model_server/model_task.cpp
    src/model_server/model_tools.cpp
    src/model_server/model_shim_arg.cpp
    src/model_server/model_shim_chat.cpp
    src/model_server/model_shim_common.cpp
    src/model_server/model_shim_log.cpp
    src/model_server/model_shim_misc.cpp
    src/model_server/model_shim_runtime.cpp
    src/model_server/model_shim_sampling.cpp
  )
  # QUANT_EMBED_UI: a built web UI (Glory UI's dist/) is embedded into the
  # server, which then serves it exactly as the standalone static host does.
  # Without it the empty stub keeps the server headless (GET / answers JSON).
  # The generate step runs scripts/embed_ui.py at configure/build time, so a
  # rebuilt UI changes the asset table without touching the source tree.
  set(QUANT_FUSION_UI_DIST "" CACHE PATH
    "Built web UI (a folder holding index.html) to embed into fusion-server")
  if(QUANT_FUSION_UI_DIST)
    if(NOT EXISTS "${QUANT_FUSION_UI_DIST}/index.html")
      message(FATAL_ERROR "QUANT_FUSION_UI_DIST points at '${QUANT_FUSION_UI_DIST}', which holds no index.html")
    endif()
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    set(_ui_embedded_dir "${CMAKE_CURRENT_BINARY_DIR}/embedded-ui")
    add_custom_command(
      OUTPUT "${_ui_embedded_dir}/model_ui_assets.cpp" "${_ui_embedded_dir}/model_ui_assets.h"
      COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/scripts/embed_ui.py"
              "${QUANT_FUSION_UI_DIST}" "${_ui_embedded_dir}"
      COMMAND ${CMAKE_COMMAND} -E touch "${_ui_embedded_dir}/model_ui_assets.cpp"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/embed_ui.py"
      COMMENT "Embedding the web UI from ${QUANT_FUSION_UI_DIST}"
      VERBATIM)
    target_sources(quant_model_server PRIVATE "${_ui_embedded_dir}/model_ui_assets.cpp")
    target_include_directories(quant_model_server PRIVATE "${_ui_embedded_dir}")
    target_compile_definitions(quant_model_server PRIVATE FUSION_SERVER_UI_HAS_ASSETS=1)
  else()
    target_sources(quant_model_server PRIVATE src/model_server/model_ui_stub.cpp)
  endif()

  # G-SHM-MTMD: QUANT_FUSION_MTMD=ON swaps the stub MTMD TU for the
  # real-backend TU + lib linkage (default OFF keeps loud stubs).
  if(QUANT_FUSION_MTMD)
    target_sources(quant_model_server PRIVATE src/model_server/model_shim_mtmd_real.cpp)
    target_compile_definitions(quant_model_server PRIVATE FUSION_SERVER_HAS_REAL_MTMD=1)
    # fusion_mtmd target is defined below (add_subdirectory); link there
    # to avoid a forward-target error at generate time.
  else()
    target_sources(quant_model_server PRIVATE src/model_server/model_shim_mtmd.cpp)
  endif()
  target_compile_definitions(quant_model_server PRIVATE NOMINMAX)
  target_include_directories(quant_model_server PUBLIC ${FUSION_PUBLIC_INCLUDE} PRIVATE src/model_server third_party/fusion-json/include third_party/subprocess/include third_party/subprocess/include/sheredom third_party/fusion_mtmd_hash)
  target_link_libraries(quant_model_server PUBLIC quant_cpp_httplib fusion_json_vendor fusion_mtmd_hash Threads::Threads)
  # Real generation engines (see section comment above). fusion-common is
  # defined later in this file (same pattern as fusion_json_vendor above)
  # and requires QUANT_BUILD_FUSION_COMMON=ON (default).
  target_link_libraries(quant_model_server PRIVATE fusion-common quant_inference)
  # slice/server-loader: the GGUF container loader uses the landed wire
  # reader (quant_model_wire) and the arch catalog/factory + graph
  # builders (quant_arch_models) even without the tensor-core executor;
  # without QUANT_TENSOR_CORE decode still fails loudly by name.
  target_link_libraries(quant_model_server PRIVATE quant_model_wire quant_arch_models quant_wire_dequant quant_format)
  if(QUANT_TENSOR_CORE)
    target_compile_definitions(quant_model_server PRIVATE FUSION_SERVER_HAS_EXECUTOR=1)
  endif()

  add_executable(fusion-model-server tools/model_server_main.cpp)
  target_link_libraries(fusion-model-server PRIVATE quant_model_server)
endif()

if(QUANT_BUILD_TESTS)
  function(add_quant_test name src)
    add_executable(${name} ${src})
    target_include_directories(${name} PRIVATE include)
    target_link_libraries(${name} PRIVATE ${ARGN})
    add_test(NAME ${name} COMMAND $<TARGET_FILE:${name}>)
    set_tests_properties(${name} PROPERTIES WORKING_DIRECTORY $<TARGET_FILE_DIR:${name}>)
  endfunction()

  include(CTest)
  add_subdirectory(tests)

  if(QUANT_COVERAGE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    find_program(LCOV_PATH lcov)
    find_program(GENHTML_PATH genhtml)

    if(LCOV_PATH AND GENHTML_PATH)
      add_custom_target(coverage
        COMMAND ${CMAKE_COMMAND} -E make_directory ${QUANT_COVERAGE_LCOV_DIR}
        COMMAND ${LCOV_PATH} --directory ${CMAKE_BINARY_DIR} --zerocounters
        COMMAND ${CMAKE_COMMAND} -E echo "-- Running all tests for coverage..."
        COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure -j $ENV{NPROC}
        COMMAND ${LCOV_PATH} --directory ${CMAKE_BINARY_DIR} --capture
                 --output-file ${QUANT_COVERAGE_LCOV_DIR}/coverage.info
        COMMAND ${LCOV_PATH} --remove ${QUANT_COVERAGE_LCOV_DIR}/coverage.info
                 '/usr/*' '/opt/*' '${CMAKE_BINARY_DIR}/_deps/*'
                 '*/tests/*' '*/bench/*' '*/tools/*'
                 --output-file ${QUANT_COVERAGE_LCOV_DIR}/coverage_filtered.info
        COMMAND ${GENHTML_PATH} ${QUANT_COVERAGE_LCOV_DIR}/coverage_filtered.info
                 --output-directory ${QUANT_COVERAGE_LCOV_DIR}/html
                 --title "Transformers-Fusion Coverage"
                 --legend
        COMMENT "Generating code coverage report in ${QUANT_COVERAGE_LCOV_DIR}/html"
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
      )
      message(STATUS "Coverage target available: cmake --build . --target coverage")
    else()
      message(WARNING "lcov/genhtml not found; coverage target not available")
    endif()
  endif()
endif()

if(QUANT_BUILD_BENCHMARKS)
  macro(add_quant_bench name src deps)
    add_executable(${name} ${src})
    target_include_directories(${name} PRIVATE include)
    target_link_libraries(${name} PRIVATE ${deps} ${ARGN})
  endmacro()
  add_quant_bench(bench_kernels   bench/bench_kernels.cpp   quant_kernel quant_math)
add_quant_bench(bench_kshift bench/bench_kshift.cpp quant_format quant_core quant_math)
  add_quant_bench(bench_inference bench/bench_inference.cpp quant_inference quant_model quant_math quant_core)
  add_quant_bench(bench_gemm_tiled bench/bench_gemm_tiled.cpp quant_math quant_core)
  add_quant_bench(bench_hotswap_lat bench/bench_hotswap_lat.cpp quant_core)
  add_quant_bench(bench_throughput bench/bench_throughput.cpp quant_core)
  add_executable(probe_mi_extraction tools/probe_mi_extraction.cpp)
  target_include_directories(probe_mi_extraction PRIVATE include)
  target_link_libraries(probe_mi_extraction PRIVATE quant_agi quant_core)
  add_executable(bench_quality bench/bench_quality.cpp)
  target_include_directories(bench_quality PRIVATE include)
  target_link_libraries(bench_quality PRIVATE quant_inference quant_tokenizer quant_model quant_format quant_math quant_core)

  # J1-J15: All benchmarks
  add_quant_bench(bench_all bench/bench_all.cpp quant_model quant_math quant_format)

  # Hardware-probe / auto-select benchmark
  add_quant_bench(bench_hardware tests/test_bench.cpp quant_backend quant_math)

  # QUANT quantized GEMM benchmarks (Gap #2)
  add_quant_bench(bench_quant_quant bench/bench_quant_quant.cpp quant_kernel quant_math quant_core)

  # GPT-2 real inference quality test
  add_quant_bench(bench_gpt2_inference bench/bench_gpt2_inference.cpp quant_format quant_core)

  # Training benchmarks
  add_quant_bench(bench_training bench/bench_training.cpp quant_trainer quant_model quant_tokenizer)
  add_quant_bench(bench_multimodal bench/bench_multimodal.cpp quant_multimodal quant_model quant_tokenizer)

  # Training speed benchmarks
  add_quant_bench(bench_speed tools/bench_speed.cpp quant_trainer quant_model)

  # PoC Benchmark: all in-house QUANT/QUANT formats + QUANT_MIX routing
  add_quant_bench(bench_poc bench/bench_poc_benchmark.cpp quant_format quant_core quant_math)
  add_executable(bench_format_comparison bench/bench_format_comparison.cpp)
  target_include_directories(bench_format_comparison PRIVATE include)
  target_link_libraries(bench_format_comparison PRIVATE quant_trainer quant_continual quant_format quant_core quant_math quant_model quant_engine)
endif()

# Inferno kernel interconnect: dispatch across all 18 backend compute paths,
# FLOPS measured first, INFERNO derived. Links backend (dispatch) + math (SIMD).
add_library(quant_inferno STATIC
  inferno/inferno_scheduler.cpp
  src/core/inferno_integration.cpp
  src/core/inferno_kernel.cpp
)
target_include_directories(quant_inferno PUBLIC ${FUSION_PUBLIC_INCLUDE}
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inferno>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(quant_inferno PUBLIC quant_core quant_math quant_backend quant_kernel)
set_target_properties(quant_inferno PROPERTIES CXX_STANDARD 20)

# Thread safety primitives
add_library(quant_thread_safety STATIC
  src/core/thread_safety.cpp
)
target_include_directories(quant_thread_safety PUBLIC ${FUSION_PUBLIC_INCLUDE})
target_link_libraries(quant_thread_safety PUBLIC quant_core)

# GLE telemetry — Gauntlet Loop Enhanced append-only event stream (PART-J)
add_library(quant_gle STATIC
  src/gle/gle_telemetry.cpp
)
target_include_directories(quant_gle PUBLIC
  $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/src/gle>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(quant_gle PROPERTIES CXX_STANDARD 20)

# GLE report generator (markdown summary from events.jsonl)
add_executable(gle_report tools/gle_report.cpp)
target_link_libraries(gle_report PRIVATE quant_gle)

# Continual learning engine
add_library(quant_continual STATIC
  src/trainer/continual_engine.cpp
)
target_include_directories(quant_continual PUBLIC ${FUSION_PUBLIC_INCLUDE})
target_link_libraries(quant_continual PUBLIC quant_format quant_inferno)

# Speculative decoding engine
add_library(quant_speculative STATIC
  src/inference/speculative_decoder.cpp
  src/inference/mtp_draft_model.cpp
)
target_include_directories(quant_speculative PUBLIC ${FUSION_PUBLIC_INCLUDE})
target_link_libraries(quant_speculative PUBLIC quant_model quant_inferno)

add_executable(bench_inferno inferno/inferno_bench.cpp)
target_include_directories(bench_inferno PRIVATE include)
target_link_libraries(bench_inferno PRIVATE quant_inferno quant_backend quant_math quant_core)
# quant_backend (backend.cpp) uses Winsock on Windows (distributed ports);
# on Mingw the import libs must be named explicitly, as on quant_server.
if(WIN32)
    target_link_libraries(bench_inferno PRIVATE ws2_32)
endif()
set_target_properties(bench_inferno PROPERTIES CXX_STANDARD 20)

add_executable(inferno_info inferno/inferno_format_info.cpp)
target_include_directories(inferno_info PRIVATE include)
set_target_properties(inferno_info PROPERTIES CXX_STANDARD 20)

add_executable(inferno_train_sim inferno/inferno_training_sim.cpp)
target_include_directories(inferno_train_sim PRIVATE include)
target_link_libraries(inferno_train_sim PRIVATE quant_core)
set_target_properties(inferno_train_sim PROPERTIES CXX_STANDARD 20)

# Adapter bridge tree (P18: wired, no file missed, no delete).
# Default OFF for standalone/dev builds; CI configures with
# -DQUANT_BUILD_ADAPTERS=ON and the targets are part of ALL, so the default CI
# build compiles adapters + their tests and ctest runs them (DEFECTS.md D-2).
if(QUANT_BUILD_ADAPTERS)
  add_subdirectory(src/adapters)
  # GGUF runtime inside InferenceEngine is optional: configs without
  # adapters (e.g. XCFramework slices with QUANT_BUILD_ADAPTERS=OFF)
  # compile the engine without it instead of failing to link.
  if(TARGET quant_adapter)
    target_link_libraries(quant_engine PRIVATE quant_adapter)
    target_compile_definitions(quant_engine PRIVATE QUANT_ENGINE_GGUF_RUNTIME)
    # Tools dispatch GGUF through the same optional runtime; adapters-off
    # configs (build.yml, macos.yml, XCFramework slices) compile them
    # .quant-only instead of failing on the adapters include path.
    foreach(_quant_tool quant_infer quant_server quant_serve)
      if(TARGET ${_quant_tool})
        target_link_libraries(${_quant_tool} PRIVATE quant_adapter)
        target_compile_definitions(${_quant_tool} PRIVATE QUANT_TOOLS_GGUF_RUNTIME)
      endif()
    endforeach()
  endif()
endif()

option(QUANT_TENSOR_CORE "Build vendored tensor-core (third_party/tensor-core)" OFF)
if(QUANT_TENSOR_CORE)
  # tensor-core's CMake declares option(BUILD_SHARED_LIBS ...) with a shared
  # default; left in the cache it turns every Fusion library on the NEXT
  # configure into a DLL (and quant_core.dll then fails to link quant_math:
  # Tensor symbols are not dllexported). Scope it to static for the vendored
  # subtree and restore the previous value afterwards.
  set(_fusion_saved_bsl "${BUILD_SHARED_LIBS}")
  set(_fusion_saved_rpc "${QUANT_TENSOR_RPC}")
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "Embedded tensor-core build" FORCE)
  # RPC server sources (quant_tensor_backend_rpc_start_server, used by
  # fusion-rpc) are behind tensor-core's QUANT_TENSOR_RPC option (OFF by
  # default); enable them for the vendored subtree only.
  set(QUANT_TENSOR_RPC ON CACHE BOOL "Embedded tensor-core build" FORCE)
  add_subdirectory(third_party/tensor-core)
  if(_fusion_saved_bsl STREQUAL "")
    unset(BUILD_SHARED_LIBS CACHE)
  else()
    set(BUILD_SHARED_LIBS "${_fusion_saved_bsl}" CACHE BOOL "" FORCE)
  endif()
  if(_fusion_saved_rpc STREQUAL "")
    unset(QUANT_TENSOR_RPC CACHE)
  else()
    set(QUANT_TENSOR_RPC "${_fusion_saved_rpc}" CACHE BOOL "" FORCE)
  endif()
  unset(_fusion_saved_bsl)
  unset(_fusion_saved_rpc)
  # quant-first: the arch executor can select the tensor-core Vulkan backend
  # (FusionExecutorBackend::Vulkan). The target only exists after the
  # add_subdirectory above, so link + define here, not at quant_arch_models
  # definition time (where TARGET quant-tensor-vulkan is still false).
  if(QUANT_TENSOR_VULKAN AND TARGET quant-tensor-vulkan)
    target_link_libraries(quant_arch_models PRIVATE quant-tensor-vulkan)
    target_compile_definitions(quant_arch_models PRIVATE QUANT_TENSOR_HAS_VULKAN_BACKEND=1)
  endif()
  # CUDA mirror of the Vulkan wiring above: the executor selects the CUDA
  # backend only when compiled in (QUANT_TENSOR_HAS_CUDA_BACKEND);
  # requesting it in other builds fails loudly in arch_executor.cpp.
  if(QUANT_TENSOR_CUDA AND TARGET quant-tensor-cuda)
    target_link_libraries(quant_arch_models PRIVATE quant-tensor-cuda)
    target_compile_definitions(quant_arch_models PRIVATE QUANT_TENSOR_HAS_CUDA_BACKEND=1)
  endif()
  # TPU mirror of the CUDA wiring above: the executor selects the PJRT
  # backend only when compiled in (QUANT_TENSOR_HAS_TPU_BACKEND);
  # requesting it in other builds fails loudly in arch_executor.cpp.
  if(QUANT_TENSOR_TPU AND TARGET quant-tensor-tpu)
    target_link_libraries(quant_arch_models PRIVATE quant-tensor-tpu)
    target_compile_definitions(quant_arch_models PRIVATE QUANT_TENSOR_HAS_TPU_BACKEND=1)
  endif()
endif()

# L4 multimodal library (src/fusion_mtmd): projector graphs + media
# helpers on top of the vendored tensor core. Requires QUANT_TENSOR_CORE.
option(QUANT_FUSION_MTMD "Build fusion_mtmd library + fusion_mtmd_cli (requires QUANT_TENSOR_CORE)" OFF)
if(QUANT_FUSION_MTMD)
  add_subdirectory(src/fusion_mtmd)
  # G-SHM-MTMD: server links the real lib (target now exists).
  # $<> wrapper: the exported server target must not reference
  # fusion_mtmd (not in the export set; its vendored deps aren't
  # exported either) — build-tree only linkage.
  if(TARGET quant_model_server)
    target_link_libraries(quant_model_server PRIVATE "$<BUILD_INTERFACE:fusion_mtmd>")
  endif()
endif()

# L7 slice: Fusion tool suite (tools/fusion). Tensor-core-dependent tools
# inside are gated on QUANT_TENSOR_CORE there; see tools/fusion/README-L7.md.
if(QUANT_BUILD_TOOLS)
  add_subdirectory(tools/fusion)
endif()

# fusion-common: shared/common layer (slice L5). Default ON so the library
# and its smoke test build with the standard build; set OFF to skip.
option(QUANT_BUILD_FUSION_COMMON "Build fusion-common shared layer (src/common)" ON)
if(QUANT_BUILD_FUSION_COMMON)
  add_subdirectory(src/common)
endif()
# The JIT compile probe spawns the compiler without a shell (security audit 3,
# A4/A5). fusion-common carries the vendored subprocess wrapper; when the
# optional layer is off, the probe compiles to a clean "no toolchain" result.
# (Linked here, after the target exists; quant_engine is defined far above.)
if(TARGET fusion-common AND TARGET quant_engine)
  target_link_libraries(quant_engine PUBLIC fusion-common)
  target_compile_definitions(quant_engine PRIVATE QUANT_HAS_FUSION_SUBPROC=1)
endif()

# ===========================================================================
# P2 + install audit: complete install + packaging rules.
#
# `cmake --install build --prefix <dir>` produces a working tree:
#   - public headers: include/quant + include/fusion + include/context,
#     generated quant_config.h, shipped src-grown + vendored headers
#   - libraries: every Fusion static/shared library + vendored link deps,
#     exported as TransformersFusion::<target>; tensor-core (QUANT_TENSOR_CORE)
#     installs itself + ships its own quant-tensor package
#   - tools: every built CLI tool + benchmark + inferno/fusion tool
#   - CMake package config: find_package(TransformersFusion REQUIRED)
# ===========================================================================

# ---- helpers: install + export when the target exists ---------------------
function(fusion_install_library name)
  if(TARGET ${name})
    install(TARGETS ${name}
      EXPORT TransformersFusionTargets
      ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
      LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
      RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
      # NOTE: no PUBLIC_HEADER destination here. quant-tensor (vendored)
      # carries PUBLIC_HEADER paths relative to its own source dir and
      # installs them via its own rule; passing a destination from this
      # root scope would resolve them against the wrong directory.
      INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  endif()
endfunction()

function(fusion_install_tool name)
  if(TARGET ${name})
    # BUNDLE DESTINATION is required whenever the tool is a MACOSX_BUNDLE
    # (iOS slices in the xcframework build); ignored on other platforms.
    install(TARGETS ${name}
      RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
      BUNDLE DESTINATION ${CMAKE_INSTALL_BINDIR})
  endif()
endfunction()

# ---- libraries --------------------------------------------------------------
set(FUSION_INSTALL_LIBRARIES
  # core engine
  quant_config quant_core quant_math quant_format quant_kernel quant_model
  quant_arch_models quant_inference quant_tokenizer quant_wire_dequant
  quant_model_wire quant_format_adapters quant_trainer quant_engine quant_dense quant_moe quant_adapter
  quant_gpu quant_backend quant_moe_variants quant_distributed
  quant_inference_opt quant_moe_enhance quant_agi quant_multimodal
  quant_production quant_inferno quant_thread_safety quant_gle
  quant_continual quant_speculative
  # shared/common layer
  fusion-common
  # vendored targets needed to satisfy static-link interfaces
  httplib fusion_json_vendor fusion_subprocess
  # model server (QUANT_BUILD_MODEL_SERVER)
  quant_cpp_httplib quant_model_server fusion_mtmd_hash
)
foreach(_fusion_lib IN LISTS FUSION_INSTALL_LIBRARIES)
  fusion_install_library(${_fusion_lib})
endforeach()

# Vendored tensor-core (QUANT_TENSOR_CORE=ON): also export + install the
# tensor-core libs required by quant_arch_models / FusionExecutor. Tensor-core
# ships its own quant-tensor package; this adds the static archives to this
# export set so TransformersFusion::quant_arch_models links standalone.
if(QUANT_TENSOR_CORE)
  set(_fusion_tc_libs
      quant-tensor quant-tensor-base quant-tensor-cpu quant-tensor-rpc
      quant-tensor-cpu-extra quant-tensor-openmp-c quant-tensor-openmp-cxx
      quant-tensor-vulkan)
  # quant-tensor links every backend PUBLIC, so each compiled backend lib
  # must join the export set or generate fails ("not in any export set").
  if(QUANT_TENSOR_CUDA AND TARGET quant-tensor-cuda)
    list(APPEND _fusion_tc_libs quant-tensor-cuda)
  endif()
  if(QUANT_TENSOR_TPU AND TARGET quant-tensor-tpu)
    list(APPEND _fusion_tc_libs quant-tensor-tpu)
  endif()
  foreach(_fusion_tc IN LISTS _fusion_tc_libs)
    fusion_install_library(${_fusion_tc})
  endforeach()
endif()

# ---- tools ------------------------------------------------------------------
set(FUSION_INSTALL_TOOLS
  # root CLI tools (QUANT_BUILD_TOOLS)
  quant_infer quant_train train_64m quant_finetune quant_convert quant_bench
  quant_info quant_format_list quant_serve quant_quantize quant_server
  quant_evaluate generate_comparison_visuals hf_to_model_wire model_wire_dump
  # model server (QUANT_BUILD_MODEL_SERVER)
  fusion-model-server
  # telemetry
  gle_report
  # inferno
  inferno_info inferno_train_sim bench_inferno
  # L7 Fusion tool suite (QUANT_BUILD_TOOLS; tensor-core-gated entries appear
  # when QUANT_TENSOR_CORE=ON)
  fusion-perplexity fusion-bench fusion-batched-bench fusion-fit-params
  fusion-tuning fusion-tokenize fusion-completion fusion-cli
  fusion-imatrix fusion-quantize fusion-gguf-split fusion-export-lora
  fusion-cvector-generator fusion-results fusion-rpc
  fusion-connect fusion-tts
  # benchmarks (QUANT_BUILD_BENCHMARKS)
  bench_kernels bench_inference bench_gemm_tiled bench_hotswap_lat
  bench_throughput probe_mi_extraction bench_quality bench_all bench_hardware
  bench_quant_quant bench_gpt2_inference bench_training bench_multimodal
  bench_speed bench_poc bench_format_comparison
)
foreach(_fusion_tool IN LISTS FUSION_INSTALL_TOOLS)
  fusion_install_tool(${_fusion_tool})
endforeach()

# ---- public headers ---------------------------------------------------------
install(DIRECTORY include/quant DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        FILES_MATCHING PATTERN "*.h")
install(DIRECTORY include/context DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        FILES_MATCHING PATTERN "*.h")
install(DIRECTORY include/fusion DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        FILES_MATCHING PATTERN "*.h")
# Generated header (not the .in template): version/feature macros live in the
# configured copy at ${CMAKE_BINARY_DIR}/quant_config.h.
install(FILES "${CMAKE_BINARY_DIR}/quant_config.h" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
# Headers whose source tree lives outside include/, shipped to keep the
# exported targets' public include contracts whole:
install(DIRECTORY src/adapters/include/adapters DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        FILES_MATCHING PATTERN "*.h")
# quant_format_adapters public header: quant_model_wire links it
# (PRIVATE), so the exported target requires it in the export set.
install(DIRECTORY third_party/quant-format-adapters/include/quant_format_adapters
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} FILES_MATCHING PATTERN "*.h")
install(FILES inferno/inferno_scheduler.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES src/gle/gle_telemetry.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES engines/inference/inference.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES engines/quant/codec.h engines/quant/quantize.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
# Vendored sheredom/subprocess.h: required by fusion/common/fusion_subproc.h
# when FUSION_SUBPROCESS=1 (set by the exported fusion-common target).
install(FILES third_party/subprocess/include/sheredom/subprocess.h
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/sheredom)
# Vendored httplib.h: required by fusion/common/fusion_http.h (includes
# <httplib.h> unconditionally); shipping it keeps that public header
# self-contained against the installed tree.
install(FILES third_party/cpp-httplib/include/httplib.h
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

# ---- CMake package config ---------------------------------------------------
include(CMakePackageConfigHelpers)
configure_package_config_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/TransformersFusionConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/TransformersFusionConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/TransformersFusion)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/TransformersFusionConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/TransformersFusionConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/TransformersFusionConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/TransformersFusion)
install(EXPORT TransformersFusionTargets
  NAMESPACE TransformersFusion::
  FILE TransformersFusionTargets.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/TransformersFusion)
set(CPACK_PACKAGE_NAME "Transformers-Fusion")
set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
set(CPACK_PACKAGE_VENDOR "ORIGIN Labs")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "Zero-dependency C++20 AI engine (QUANT format)")
set(CPACK_GENERATOR "ZIP;TGZ")
include(CPack)
