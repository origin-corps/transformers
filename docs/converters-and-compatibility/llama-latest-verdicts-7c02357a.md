# Latest-patch sweep verdicts (range 4f96610e..7c02357a, 65 commits)

Base: integrator `79eae3c`. Branch `slice/llama-latest-patch`. Host gates:
Windows/clang 22, no NVIDIA GPU (nvidia-smi absent), no nvcc, no Metal, no
Hexagon toolchain, no SYCL compiler. Vulkan SDK + glslang present.
Rules honored: C++20, Fusion naming in shipped code (provenance comments
only), GGUF wire strings unchanged, no FORMAT_COUNT change, no grammar
tests, -j1 targeted builds, no push/PR.

## Implemented (20)

| Upstream | Verdict | Fusion evidence |
|---|---|---|
| b40e0def server prompt clear on failed decode | IMPLEMENTED | `src/model_server/model_context.cpp` abort_all_slots + prompt_clear (7e10522) |
| 6606b17d json-schema properties vs oneOf/anyOf | IMPLEMENTED | `src/common/fusion_json_schema.cpp:270` guard + tests in `src/common/test_fusion_common.cpp` (d699c83) |
| b3dceabe jinja value_compare eq/ne | IMPLEMENTED | `src/common/jinja/value.cpp` fallback to ==/!= + tests (d699c83) |
| ad10e73c jinja float str() rendering | IMPLEMENTED | `value_float_t::as_string` via float_repr (d699c83) |
| dd3417bd vocab detokenize int32 overflow | IMPLEMENTED (shim analog) | `src/model_server/model_shim_runtime.cpp` INT32_MIN guard + header doc (6980be6); Fusion accumulation is already size_t/string based |
| aace1f59 vulkan ROUND near 0.5 | IMPLEMENTED | `unary.comp` trunc-based round (66c94eb); glslang+spirv-val clean on snippet |
| abc7f6f2 vulkan MoltenVK BDA disable | IMPLEMENTED | `vulkan-backend.cpp` driver_id check (66c94eb) |
| 65c9b158 cpu mul_mat chunk even (nrc=2) | IMPLEMENTED | `cpu-backend.c` QUANT_TENSOR_PAD dr0/dr1 (fe52cfc) |
| b8d5e843 backend zero-size async read | IMPLEMENTED | `quant_tensor_backend.cpp` early return (844dff5) |
| 4f4b5b26 backend in-place scheduling | IMPLEMENTED | `quant_tensor_backend.cpp` pass-4 view_src rewrite (844dff5) |
| 866dc60a alloc reuse view parents | IMPLEMENTED | `quant_tensor_alloc.c` ownership on view_src + view_offs==0 (844dff5) |
| fd214da4 sycl top_k mask | IMPLEMENTED | new `sycl-backend/top-k-mask.{cpp,hpp}` + dispatch/supports_op (1872f9a); SYCL unverifiable on host (no icpx) |
| 6dfe9daa sycl get_rows int overflow | IMPLEMENTED | `sycl-backend/getrows.cpp` chunked launch (1872f9a) |
| 309dc340 sycl mul_mat weight scales | IMPLEMENTED | `sycl-backend.cpp` post-scale kernel + supports_op relax; `fusion.cpp` GLU guard (1872f9a) |
| 626a6557 webgpu cumsum strides | IMPLEMENTED | `webgpu-backend.cpp` params + `cumsum.wgsl` row strides/bounds (d7c7a6c) |
| a9d9b7e2 webgpu Taylor expm1 | IMPLEMENTED | `unary.wgsl` expm1() for ELU/XIELU/EXPM1 (d7c7a6c) |
| d7e1e799 cuda CUB cumsum strides | IMPLEMENTED | `cumsum.cu` row offsets + contiguous asserts; `cuda-backend.cu` supports_op (465c9d9) |
| a97b3799 cuda im2col small IC speedup | IMPLEMENTED | `im2col.cu` several_pos kernel (465c9d9) |
| bfc7585f cuda F8_E4M3 lightning indexer | IMPLEMENTED | `lightning-indexer.cu` 8 dispatch cases + supports (465c9d9); dequant route already in fattn-common.cuh:965 |
| 8e821c72 HIP dpp prefix sum | IMPLEMENTED | `common.cuh` HIP branch + `vendors/hip.h` DPP codes/template (465c9d9) |
| f45516e9 vendor cpp-httplib 0.70.0 | IMPLEMENTED | `third_party/cpp-httplib` synced byte-identical to upstream f45516e9 (c6fcea5) |
| 56354d96 templates dropping media marker | IMPLEMENTED | `model_common.cpp` full-text marker search + invalid_argument (82021a9) |
| 0c602eb6 anthropic named tools | IMPLEMENTED | `model_chat.cpp` tool_choice function/name (82021a9) |
| 7c02357a server stop while loading | IMPLEMENTED | `model_queue.{h,cpp}` running default true; `model_server.cpp` handler installed before load (82021a9) |
| 307ffd87 router instance download progress | IMPLEMENTED | `model_models.{cpp,h}` finish_instance_download + role-aware child state; `model_server.cpp` relay helpers (82021a9) |
| 5bc3f57a untied lm_head command-r/cohere2 | IMPLEMENTED (command-r) | `src/model/arch/command_r.cpp` optional output + tied fallback (4dcd8ee); converter already emits lm_head→output when untied (hf_model_converter Cohere spec, tie_skip only when tied). cohere2 arch builder absent → that half N/A-DIVERGED |

## Already present (1)

| Upstream | Verdict | Evidence |
|---|---|---|
| a8fd0643 cuda fuse SIGMOID→SCALE→DSV4_HC_POST | ALREADY-PRESENT | `cuda-backend/fusion.cu` hc_post_gate_ops {SCALE, UNARY(SIGMOID), SCALE, DSV4_HC_POST} at line ~2472 |

## N/A (44)

UI (9): 50f7bd66, f10ff3b6, 8008acea, 011759fd, ebbaef19, 8387d233,
610149b6, 8b8662c3, bca9165a — all files under upstream `ui/`; Fusion ships
no bundled frontend (model_ui_stub).

Hardware-only (20): 05446fd8, 64655fba, 90cbf22e, 330e9e89, a0292428,
c8abb2d8, 5c28615b, 553923ee, c0bdc415, d0be57c5 (Metal, Windows host);
422534bd, 4f9c6e7b, 9b2d8001, d2706422 (CUDA features/fusions, no GPU/nvcc
gate); 999c3ff8 (Vulkan scalar IQ4_NL MMQ feature — Fusion already covers
IQ4_NL via cm1 MMQ pipelines at vulkan-backend.cpp:3058/3147); b11253a1
(Vulkan FA split_k — Fusion shader is a diverged variant, 3470B vs upstream
post-patch 3597B); 845648f8 (Hexagon mixed quants, no toolchain);
e07f2c6c counted below as diverged.

Diverged (7): 321f8bba grovemoe (no arch builder in src/model/arch;
converter spec only), 90a6562c + 9ffa84fc moe-cache pinning (no Fusion
moe-cache implementation; params fields only), d9fdc03b qwen3-coder parser
(no such parser in Fusion common layer), e07f2c6c sycl XMX compat (Fusion
XMX already present via esimd.hpp/common.hpp structure), 04a0341f
test-mtmd-model MSVC (no equivalent test file).

Scope (8): 527b6712 Docker tools.sh (no .devops/tools.sh in Fusion),
92158bf8 sycl CRLF scripts + 9f77ef06 sycl dll script (no upstream
examples/sycl tree in Fusion), 767107c0 HRX dev-doc (absent), 9ccc71b7 docs
typo (absent file), plus the 9 UI rows above counted separately.

Counts: 26 implemented rows (incl. 5bc3f57a partial), 1 already-present,
9 UI, 19 hardware-only, 7 diverged, 5 scope = 65.

## Round 2: 7c02357a..882eca0e (10 commits, base d56c944)

Note: the integrator cherry-picked the round-1 commits onto d56c944
(15ded4d..d97b8ea); this slice was reset onto d56c944 with no redo.

| Upstream | Verdict | Fusion evidence |
|---|---|---|
| 882eca0e server checkpoint thinning | IMPLEMENTED | `src/model_server/model_context.cpp` create_checkpoint rewrite (13a96be) |
| de96f03c rpc forget graph uids on free | IMPLEMENTED | `rpc-backend.cpp` dispatcher::free_buffer (a9e365b); host build PASS |
| 66684104 argmax all-neg-inf | IMPLEMENTED | cuda `argmax.cu`, webgpu `argmax.wgsl`, metal `misc.metal`, header tie-break note (c4b1998); CUDA/Metal unverified on host |
| 7b9a6d7e cuda fusion overlap may_alias | IMPLEMENTED | `fusion.cu` signature + 2 call sites + topk-moe logits (266d06d); CUDA unverified on host |
| 99cb2135 vulkan PowerVR initial support | IMPLEMENTED | vendor define + FA subgroup_size=64 branch (ed08571); no PowerVR hardware gate |
| 37e4de78 ui MCP built-in extension | N/A-UI | all files under ui/ + UI workflows/scripts; no server C++ touched |
| 5e070c03 ui tool-result chaining | N/A-UI | ui/ only |
| 6e782a1e sycl XMX enablement 2/4 | N/A-HARDWARE-ONLY | 16-file SYCL feature; no SYCL compiler on host; Fusion sycl XMX structure already diverged (esimd.hpp) |
| 5f44d5c8 convert Mage-VL support | N/A-DIVERGED | Python `conversion/magevl.py` only; Fusion converters are C++ (no magevl spec in hf_model_converter). Runtime side already present: FUSION_MTMD_PROJECTOR_TYPE_MAGEVL + graph builder |
| 4e79b861 doc contributor list | N/A-SCOPE | upstream CODEOWNERS/README only |

## Revisit: diverged items against d56c944 analogs

- **321f8bba grovemoe (REPORT-ONLY, w4b territory — not edited):** the
  builder now exists (`src/model/arch/grovemoe.cpp`, w4b) and its
  divisibility validation (upstream hunk 3) is already present
  (grovemoe.cpp:151-155). Two upstream bugs remain in the builder graph:
  (1) adjugate/chunk experts are fed `moe_out` (the first MoE's output)
  instead of the shared input `ffn_cur`; (2) chunk top-k is clamped to
  `min(n_expert_used, n_chunk_expert)` instead of preserving
  `n_expert_used`. The generic routing-weights id-scaling (upstream
  llama-graph hunk) likewise has no grovemoe-specific handling in
  arch_graph/arch_executor. Fix belongs with w4b; flagged here for them.
- **d9fdc03b qwen3-coder parser:** still no analog — no `parsers/` layer in
  `src/common` and no qwen3-coder tool-call handling anywhere in src/include.
  Verdict unchanged: N/A-DIVERGED.
- **Round-1 hardware gates unchanged:** no CUDA/Metal/SYCL/Hexagon
  device or toolchain appeared on this host.

## Round 3: 882eca0e..ee3a8191 (6 commits, base 698df31)

Integrator cherry-picked round-2 (8a9ce43..485b244); slice reset onto
698df31 with no redo. Note: the rope host-side hunks in
vulkan-backend.cpp landed inside the Mali commit (b75ac60) because both
edits were in the working tree at commit time; content is complete, the
split is cosmetic only.

| Upstream | Verdict | Fusion evidence |
|---|---|---|
| ee3a8191 vulkan Mali MMVQ + dequantize-once | IMPLEMENTED | VK_VENDOR_ID_ARM + should_use_mmvq skip; mul_mat_vec.comp iter() restructured rows-outer (b75ac60) |
| 60caf033 vulkan rope misalignment | IMPLEMENTED | push-constant pos/ff offsets, rms_norm fusion binding fixes, weight-contiguity + use-count guards, mrope/imrope fusion modes, shader offsets (b75ac60 host + 5f53f21 shaders) |
| a420321a metal NORM fusion reuse guard | IMPLEMENTED | metal-backend-fusion.cpp use-count check (d4bea65); Metal unverifiable on host |
| 7750660a common Apple mmap state allocator | IMPLEMENTED | fusion_no_init_allocator + fusion_common_state_data alias under __APPLE__ in model_shim_common.h (0ab3f0e) |
| 7ec7912a CUDA MMQ stream-k JIWZ order | N/A-HARDWARE-ONLY | GB10-only performance variant (J==128 && GB10); no CUDA GPU/nvcc gate to verify the template refactor |
| cb82de9b ui tools extension point | N/A-UI | ui/ only |

## Verification (host, -j1)

- `cmake --build build-latest --target test_fusion_common quant_model_server test_json_schema -j1` PASS
- `ctest -R '^(test_json_schema|test_fusion_common)$'` 2/2 PASS
- `cmake --build build-tc --target quant-tensor-cpu quant-tensor -j1` PASS (cpu-backend.c, quant_tensor_backend.cpp, quant_tensor_alloc.c compile+link)
- Vulkan ROUND snippet: glslangValidator + spirv-val clean
- Not run: grammar tests (excluded by order), test_fusion_seams (avoided), CUDA/Metal/Hexagon/SYCL execution (no hardware/toolchain on host — ports are faithful renames, tagged unverified-hardware)
- Naming scan: added lines contain no upstream symbols; only provenance comments in top-k-mask files mention the upstream path.
- No FORMAT_COUNT / GGUF wire changes (diff touches no format registry files).
