# fusion_mtmd -- multimodal projector library (L4 slice).
#
# Ported from the pinned upstream multimodal tool tree
# (tools/mtmd @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843, MIT; see
# THIRD_PARTY_NOTICES.md and docs/fusion-mtmd-port.md) with Fusion naming:
# public headers include/quant/fusion_mtmd*.h, sources in this directory,
# projector graphs in models/. Depends on the vendored tensor core
# (third_party/tensor-core, QUANT_TENSOR_CORE=ON). The text-model glue
# (fusion_mtmd_text_glue.cpp) is backed by the landed arch factory/executor
# (quant_arch_models), vocab sessions (quant_tokenizer) and the
# fusion_context seam (quant_inference) -- see docs/mtmd-runtime-verification.md
# for the filled contract and its honest limits (GAP-L4-TEXT-01).
#
# Media: images via the vendored stb_image, audio via the vendored
# miniaudio (magic-byte gate unchanged: WAV/MP3/FLAC only), still-image
# WebP and video via external ffmpeg/ffprobe subprocesses when
# FUSION_MTMD_VIDEO is on (a custom video decoder can be supplied
# through fusion_mtmd_helper_video_init_params instead).

option(FUSION_MTMD_VIDEO "Enable video support in fusion_mtmd (needs the ffmpeg/ffprobe binaries in PATH at runtime)" ON)

if(NOT QUANT_TENSOR_CORE)
    message(FATAL_ERROR "QUANT_FUSION_MTMD requires QUANT_TENSOR_CORE=ON (vendored tensor core)")
endif()

# The parent project is C++-only; the tensor core and the vendored
# sha256.c need the C language enabled in this build tree.
enable_language(C)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/stb_image ${CMAKE_BINARY_DIR}/third_party/stb_image)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/miniaudio ${CMAKE_BINARY_DIR}/third_party/miniaudio)
if(NOT TARGET fusion_mtmd_subprocess)
  add_subdirectory(${CMAKE_SOURCE_DIR}/third_party/subprocess ${CMAKE_BINARY_DIR}/third_party/subprocess)
endif()
if(NOT TARGET fusion_mtmd_hash)
  add_subdirectory(${CMAKE_SOURCE_DIR}/third_party/fusion_mtmd_hash ${CMAKE_BINARY_DIR}/third_party/fusion_mtmd_hash)
endif()

set(FUSION_MTMD_CORE_SOURCES
    fusion_mtmd.cpp
    fusion_mtmd_audio.cpp
    fusion_mtmd_image.cpp
    fusion_mtmd_helper.cpp
    fusion_mtmd_helper_gen.cpp
    fusion_mtmd_model.cpp
    fusion_mtmd_subcontext.cpp
    fusion_mtmd_graph.cpp
    fusion_mtmd_text_glue.cpp
    fusion_mtmd_audio.h
    fusion_mtmd_hf_audio_seq2seq.cpp
    fusion_mtmd_hf_audio_seq2seq.h
    fusion_mtmd_image.h
    fusion_mtmd_model.h
    fusion_mtmd_subcontext.h
    fusion_mtmd_graph.h
    fusion_mtmd_impl.h
    fusion_mtmd_internal.h
    fusion_mtmd_helper_common.h
    fusion_mtmd_helper_impl.h
    fusion_mtmd_debug.h
)

if(FUSION_MTMD_VIDEO)
    list(APPEND FUSION_MTMD_CORE_SOURCES fusion_mtmd_helper_video_ffmpeg.cpp)
endif()

# All 73 projector graph translation units. The count is asserted so a
# dropped or extra file fails configure instead of silently shipping a
# partial field (see docs/fusion-mtmd-port.md for the per-model table).
file(GLOB FUSION_MTMD_MODEL_SOURCES CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/models/*.cpp)
list(LENGTH FUSION_MTMD_MODEL_SOURCES FUSION_MTMD_N_MODELS)
if(NOT FUSION_MTMD_N_MODELS EQUAL 73)
    message(FATAL_ERROR "fusion_mtmd: expected 73 projector model sources, found ${FUSION_MTMD_N_MODELS}")
endif()

add_library(fusion_mtmd STATIC
    ${FUSION_MTMD_CORE_SOURCES}
    ${FUSION_MTMD_MODEL_SOURCES}
    models/fusion_mtmd_models.h
)
target_include_directories(fusion_mtmd PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../adapters/include)
target_link_libraries(fusion_mtmd PUBLIC quant-tensor)
target_link_libraries(fusion_mtmd PRIVATE
    fusion_mtmd_hash
    fusion_mtmd_stb_image
    fusion_mtmd_miniaudio
    fusion_mtmd_subprocess
    # Native .quant (QUA1) mmproj loading: QuantReader dequantizes projector
    # tensors by name; GGUF stays the adapter bridge. Root-defined target.
    quant_format
    # Text-glue backends (landed L1/L2): arch factory + executor, vocab
    # sessions, fusion_context seam. Defined in the root CMakeLists before
    # this directory is added, so no cycle arises.
    quant_arch_models
    quant_tokenizer
    quant_inference
    quant_format
    quant_wire_dequant
    # QW01 wire-section text-model loading (read_model_wire_file sniff).
    quant_model_wire)
set_target_properties(fusion_mtmd PROPERTIES CXX_STANDARD 20)

# OPTIMIZATION PASS 1 (build time): unity-batch the 73 projector graph
# translation units (small, self-contained, include the shared graph
# header) while excluding the large core translation units, mirroring
# the upstream build layout. The vendored single-header decoders are
# compiled in exactly one translation unit each (fusion_mtmd_helper.cpp
# for stb_image/miniaudio, fusion_mtmd_helper_video_ffmpeg.cpp for the
# subprocess helper) -- OPTIMIZATION PASS 2 (link/code size).
set_target_properties(fusion_mtmd PROPERTIES
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16)
set_source_files_properties(${FUSION_MTMD_CORE_SOURCES}
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

# for M_PI under MSVC
target_compile_definitions(fusion_mtmd PRIVATE _USE_MATH_DEFINES)
if(FUSION_MTMD_VIDEO)
    # PUBLIC (upstream used PRIVATE): the helper header documents the macro
    # as a build feature, and the CLI version line reports it.
    target_compile_definitions(fusion_mtmd PUBLIC FUSION_MTMD_VIDEO)
endif()
if(MSVC)
    target_compile_definitions(fusion_mtmd PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

# CLI tool
add_executable(fusion_mtmd_cli fusion_mtmd_cli.cpp)
target_link_libraries(fusion_mtmd_cli PRIVATE fusion_mtmd)
set_target_properties(fusion_mtmd_cli PROPERTIES CXX_STANDARD 20)

# Media decode smoke test (own BMP/WAV generators; proves the stb_image
# and miniaudio paths plus the SHA-256 bitmap id). Video is covered by
# the FUSION_MTMD_VIDEO gate evidence in the same test.
add_executable(fusion_mtmd_media_smoke
    ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/test_fusion_mtmd_media.cpp)
target_link_libraries(fusion_mtmd_media_smoke PRIVATE fusion_mtmd)
set_target_properties(fusion_mtmd_media_smoke PROPERTIES CXX_STANDARD 20)
add_test(NAME fusion_mtmd_media_smoke COMMAND fusion_mtmd_media_smoke)

# Runtime verification harness (synthetic weights only -- see the file
# header and docs/mtmd-runtime-verification.md). Executes real projector
# graphs through the internal subcontext path with deterministically
# generated tiny tensors, checks output-shape invariance for every
# projector type with a token-count formula, and pins the text-glue
# failure edges. It never touches real mmproj files unless the operator
# sets the documented env vars, and it never claims real-weight passes.
add_executable(fusion_mtmd_runtime_verify
    ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/test_fusion_mtmd_runtime_verify.cpp)
target_include_directories(fusion_mtmd_runtime_verify PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(fusion_mtmd_runtime_verify PRIVATE fusion_mtmd quant_format quant_model_wire)
set_target_properties(fusion_mtmd_runtime_verify PROPERTIES CXX_STANDARD 20)
add_test(NAME fusion_mtmd_runtime_verify COMMAND fusion_mtmd_runtime_verify)

# Text-glue proof (GAP-L4-TEXT-01): builds a synthetic tiny text GGUF in-test
# (header + vocab metadata + F32 payloads), loads it through the real glue,
# and checks tokenize -> process -> logits/embeddings finiteness, bitwise
# determinism, perturbation propagation, embedding batches, the
# fusion_context seam feed, and clean-failure edges. See
# tests/test_fusion_mtmd_text_glue.cpp.
add_executable(fusion_mtmd_text_glue
    ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/test_fusion_mtmd_text_glue.cpp)
target_include_directories(fusion_mtmd_text_glue PRIVATE
    ${CMAKE_SOURCE_DIR}/third_party/tensor-core/include)
target_link_libraries(fusion_mtmd_text_glue PRIVATE fusion_mtmd)
set_target_properties(fusion_mtmd_text_glue PROPERTIES CXX_STANDARD 20)
add_test(NAME fusion_mtmd_text_glue COMMAND fusion_mtmd_text_glue)

# CLI end-to-end smoke (synthetic weights only): builds a tiny text GGUF +
# tiny MLP mmproj + BMP in-test (tests/fusion_mtmd_synth_files.h), proves
# the public tokenize/encode/eval path in-process, then runs the real
# fusion_mtmd_cli binary twice and requires exit 0 + identical stdout.
# See tests/test_fusion_mtmd_cli_smoke.cpp.
add_executable(fusion_mtmd_cli_smoke
    ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/test_fusion_mtmd_cli_smoke.cpp)
target_link_libraries(fusion_mtmd_cli_smoke PRIVATE fusion_mtmd)
set_target_properties(fusion_mtmd_cli_smoke PROPERTIES CXX_STANDARD 20)
add_test(NAME fusion_mtmd_cli_smoke COMMAND fusion_mtmd_cli_smoke)

# HF audio + seq2seq slice (FINAL WAVE hf-audio): family registry for all
# GAP-AUDIO/GAP-SEQ2SEQ inventory rows, token-shape formulas, HF name map,
# mel front-end reuse checks, and synthetic execution of the generic
# bidirectional-encoder / causal-decoder / cross-attention graph builder.
# See docs/hf-audio-seq2seq.md for the per-family verdicts and blockers.
add_executable(fusion_mtmd_hf_audio_seq2seq
    ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/test_fusion_mtmd_hf_audio_seq2seq.cpp)
target_include_directories(fusion_mtmd_hf_audio_seq2seq PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(fusion_mtmd_hf_audio_seq2seq PRIVATE fusion_mtmd)
set_target_properties(fusion_mtmd_hf_audio_seq2seq PROPERTIES CXX_STANDARD 20)
add_test(NAME fusion_mtmd_hf_audio_seq2seq COMMAND fusion_mtmd_hf_audio_seq2seq)

# .quant-first audio slice: native .quant mmproj loads through the audio
# path with output bitwise equal to the GGUF path; malformed inputs fail
# loudly by name. Synthetic weights only (tests/fusion_mtmd_synth_files.h).
add_executable(fusion_mtmd_quant_audio
    ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/test_fusion_mtmd_quant_audio.cpp)
target_include_directories(fusion_mtmd_quant_audio PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(fusion_mtmd_quant_audio PRIVATE fusion_mtmd)
set_target_properties(fusion_mtmd_quant_audio PROPERTIES CXX_STANDARD 20)
add_test(NAME fusion_mtmd_quant_audio COMMAND fusion_mtmd_quant_audio)
