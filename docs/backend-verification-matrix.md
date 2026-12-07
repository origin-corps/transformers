# Backend verification matrix — `third_party/tensor-core` (16 unverified backends)

- **Status tags retained:** all 16 backends below stay `unverified` after this
  pass. HRX stays `experimental`. Nothing in this matrix upgrades a backend to
  verified.
- **Base:** integrator `3d4b53d` (`fix(integration): complete post-rebase vendor
  dedupe wiring`), worktree branch `slice/backends-verify`, 2026-12-07.
- **Already verified (out of scope, unchanged):** CPU, Vulkan, RPC.
- **Verdict vocabulary:** `verified` / `builds-unrun` /
  `source-complete-host-blocked` / `incomplete-source`.
- **Update (2026-12-07, `slice/backends-expand`, base `edc2d1a`):** parity
  re-audit, 8 new tensor-core dirs (TPU, Trainium, Graviton, Nitro, Groq,
  IGPU_SHARED, RAM_SWAP, DISTRIBUTED), a union audit against the quant
  engine `BackendType` registry, a full cross-registry table, and a
  candidate assessment were added. See the final section
  *"Backends expansion"* below. Nothing below this note was upgraded to
  `verified` by that work.
- **Update (2026-12-07, `slice/backends-complete`, base `ed940df`):** the
  WebGPU WGSL generator was implemented in-tree (CMake script, no Python;
  byte-identical to the upstream format) so WebGPU is now
  `source-complete-host-blocked` instead of `incomplete-source`; HRX op
  files grew 2 → 4 (set-rows split out, experimental GET_ROWS added:
  kernel + op TU, syntax-checked, still unverified); 5 candidate-accelerator
  registration stubs were added (Gaudi, Tenstorrent, Graphcore IPU,
  Cerebras, SambaNova). Tensor-core dirs: 27 → **32**; union concepts:
  28 → **33** (engine-only GPU_DIRECTX unchanged), zero unlisted. See
  *"Backends completion"* at the end. Still nothing upgraded to
  `verified`.

## Host and method

- Host: Windows x86_64. MSVC 19.51 (`cl`), clang/clang++ 22.1.7
  (`C:\Program Files\LLVM\bin`), CMake 4.3.1-msvc1 (VS bundled), Ninja.
  `CUDA_PATH`, `ROCM_PATH`, `ONEAPI_ROOT`, `MUSA_PATH`, `ASCEND_HOME_PATH`,
  `ZENDNN_ROOT`, `OPENVINO_DIR`, `Hexagon_SDK_ROOT`, `EMSDK` all unset;
  `nvcc`, `hipcc`, `icpx`/`icx`, `dpcpp`, `xcrun`, `emcc`, `pkg-config`, `wgpu`
  all absent from PATH. Only `Vulkan_SDK` is set (Vulkan backend already verified).
- Method per backend: (pass 1) source inventory of
  `third_party/tensor-core/src/<backend>-backend/`; (pass 2) honest toolchain/SDK
  detection, then a **targeted single-backend configure only** where a
  toolchain/SDK probe was plausible (`-DQUANT_TENSOR_CPU=OFF`,
  tests/examples OFF, Ninja, Release). Builds are `-j1`-only by instruction;
  **no configure below reached compilation**, so no parallel build ever ran and
  no backend smoke/test was runnable. Grammar tests were never run; no `ctest`
  was run. (pass 3) referenced-file completeness check (kernel lists/scripts
  named by each backend `CMakeLists.txt` vs files on disk).
- No shipped code was changed in this pass (no compile break was reachable, so
  none could be proven-and-fixed); the "3 optimization passes where code
  changes" therefore do not apply — the three passes above are verification passes.
- Naming check: `third_party/tensor-core/src/**` contains **0** occurrences of
  the upstream `ggml` token; backend targets are the Fusion `quant-tensor-*`
  names. Kept as-is.

## Summary

| Backend | Dir (`src/…-backend`) | Inventory | Host SDK/toolchain probe | Targeted configure (this host) | Smoke/test | Verdict |
|---|---|---|---|---|---|---|
| CUDA | `cuda-backend` (315 files, 2.78 MB) | complete | no `nvcc`, no CUDAToolkit | FAIL: `cuda-backend/CMakeLists.txt:266` "CUDA Toolkit not found" | not run (no build) | `source-complete-host-blocked` |
| HIP | `hip-backend` (1 file: `CMakeLists.txt` only) | complete-by-design (shares `cuda-backend/*.cu` globs, `hip-backend/CMakeLists.txt:61-76`) | no `hipcc`/ROCm | FAIL: `hip-backend/CMakeLists.txt:47` `find_package(hip REQUIRED)` — no `hipConfig.cmake` | not run | `source-complete-host-blocked` |
| SYCL | `sycl-backend` (180 files) | complete | no `icpx`/oneAPI, clang has no `-fsycl` here | FAIL: `sycl-backend/CMakeLists.txt:16` "C++ compiler lacks SYCL support." | not run | `source-complete-host-blocked` |
| Metal | `metal-backend` (58 files, 27 `.metal` kernels) | complete | Windows host — no Apple SDKs (`xcrun`/`metal` absent) | FAIL: `metal-backend/CMakeLists.txt:1` `find_library(Foundation REQUIRED)` not found | not run | `source-complete-host-blocked` |
| OpenCL | `opencl-backend` (301 files, ~290 `.cl` kernels) | complete | runtime `OpenCL.dll` exists in System32; **no** `CL/cl.h` header or import lib | FAIL: `opencl-backend/CMakeLists.txt:1`; FindOpenCL missing `OpenCL_LIBRARY`+`OpenCL_INCLUDE_DIR` (Adreno fetch disabled for the attempt) | not run | `source-complete-host-blocked` |
| WebGPU | `webgpu-backend` (65 files, 60 `.wgsl`/`.tmpl`) | **incomplete**: CMake-generated WGSL header required but generator script missing (see evidence) | no Dawn, no Emscripten | FAIL: `webgpu-backend/CMakeLists.txt:69` `find_package(Dawn REQUIRED)` — and generation would fail next | not run | `incomplete-source` |
| BLAS | `blas-backend` (2 files, `blas-backend.cpp` 19.8 KB) | complete for declared narrow scope (mul_mat/out_prod SGEMM only) | no BLAS library/`cblas.h` installed | FAIL: `blas-backend/CMakeLists.txt:105` "BLAS not found…" (FindBLAS missing `BLAS_LIBRARIES`) | not run | `source-complete-host-blocked` |
| CANN | `cann-backend` (7 files, 463 KB) | complete | no Ascend toolkit/`npu-smi`; Linux-only backend | FAIL: `cann-backend/CMakeLists.txt:16` SoC auto-detect via `bash -c npu-smi …` (`:10`) fails before the UNIX-only check | not run | `source-complete-host-blocked` |
| ZenDNN | `zendnn-backend` (2 files, `zendnn-backend.cpp` 34.9 KB) | complete for declared narrow scope (mul_mat/mul_mat_id only) | no ZenDNN install, `ZENDNN_ROOT` unset | not configured: unset `ZENDNN_ROOT` makes CMake `ExternalProject`-download+build ZenDNN/oneDNN/libxsmm from GitHub (`zendnn-backend/CMakeLists.txt:17-55`); no local SDK exists to target | not run | `source-complete-host-blocked` |
| zDNN | `zdnn-backend` (16 files, 88 KB) | complete for declared narrow scope (mul_mat/fattn family) | no `zdnn.h`/library (s390x SDK) | FAIL: `zdnn-backend/CMakeLists.txt:15` "zdnn: include directory not found…" | not run | `source-complete-host-blocked` |
| ET | `et-backend` (78 files) | complete (host backend + RISC-V device kernels; all 50 listed kernels present as `.c`) | no ET platform (`/opt/et`, `ET_PLATFORM` unset) | FAIL: `et-backend/CMakeLists.txt:21` `include(aifoundry-utils/ProjectFunctions)`; `:25` `find_package(runtime REQUIRED)` | not run | `source-complete-host-blocked` |
| Hexagon | `hexagon-backend` (151 files, 4.58 MB incl. `htp/` device sources) | complete | no Hexagon SDK (`HEXAGON_SDK_ROOT`/`HEXAGON_TOOLS_ROOT` unset) | FAIL: `hexagon-backend/CMakeLists.txt:5` "Make sure HEXAGON_SDK_ROOT point to the correct Hexagon SDK installation." | not run | `source-complete-host-blocked` |
| HRX | `hrx-backend` (21 files, 10 `.loom` kernels) | **incomplete (experimental)**: 2 op files only (`ops/copy.cpp`, `ops/mul-mat.cpp`); Loom-JIT host glue present | no `hrx`/`loomc` CMake packages | FAIL: `hrx-backend/CMakeLists.txt:1-2` `find_package(hrx CONFIG REQUIRED)` / `loomc` | not run | `incomplete-source` (`experimental`) |
| OpenVINO | `openvino-backend` (118 files) | complete | no OpenVINO toolkit (`OpenVINO_DIR` unset) | FAIL: `openvino-backend/CMakeLists.txt:5` `find_package(OpenVINO REQUIRED …)`; `:6` also requires OpenCL | not run | `source-complete-host-blocked` |
| VirtGPU | `virtgpu-backend` (41 files) | complete (APIR remoting frontend + generated dispatch) | no `pkg-config`, no `libdrm` (Linux); Windows host | FAIL: "Could NOT find PkgConfig" at `find_package(PkgConfig REQUIRED)` (`virtgpu-backend/CMakeLists.txt:24-25`). The `venus_hw.h` build-time download (`:9-19`) was **not** triggered; source `include/` unchanged (verified) | not run | `source-complete-host-blocked` |
| MUSA | `musa-backend` (3 files) | complete-by-design (shares `cuda-backend/*.cu` globs, `musa-backend/CMakeLists.txt:32-47`; own `mudnn.cu` is the optional copy path) | no MUSA toolkit (`MUSA_PATH` unset) | FAIL: `musa-backend/CMakeLists.txt:113` "MUSA Toolkit not found" | not run | `source-complete-host-blocked` |

Counts: `verified` 0 · `builds-unrun` 0 · `source-complete-host-blocked` 14 ·
`incomplete-source` 2 (WebGPU, HRX). No backend changed its prior `unverified`
status; CPU/Vulkan/RPC remain the only verified backends.

## Per-backend evidence notes

- **CUDA** — `cuda-backend/cuda-backend.cu` (231 KB) plus per-op `.cu/.cuh` pairs
  and `template-instances/`; distinct `QUANT_TENSOR_OP_*` tokens: 93.
  `find_package(CUDAToolkit)` at `cuda-backend/CMakeLists.txt:16`; fatal at `:266`
  when absent. CCCL is `FetchContent` only when `QUANT_TENSOR_CUDA_CCCL_VERSION`
  is set (top-level `CMakeLists.txt:201` documents the bundled-toolkit default).
  Needs: CUDA toolkit + NVIDIA GPU host.
- **HIP** — own dir is `CMakeLists.txt` only by design: it globs
  `../cuda-backend/*.cu|cuh` + mmq/mmf/fattn instances (`:61-76`, helper defined in
  `third_party/tensor-core/cmake/common.cmake:60`) and requires ROCm ≥ 6.3 (`:55-57`).
  Needs: ROCm + `hipcc`/clang HIP + AMD GPU.
- **SYCL** — `sycl-backend.cpp` (384 KB) + per-op units + `template-instances/`
  (89 distinct op tokens). Gate is the `-fsycl` compiler check (`:7-17`); the
  backend also wants IntelSYCL/MKL/oneDNN downstream. Needs: oneAPI `icpx` or
  SYCL-capable clang plus Level-Zero/MKL/DNNL packages.
- **Metal** — 27 `.metal` kernel files all present (every `kernels/…` reference in
  its CMakeLists resolves on disk); `.m`/`.mm` host objects require macOS SDKs.
  Blocked-by-host in the strictest sense: Metal cannot be configured on Windows.
  Needs: macOS/Xcode host (`xcrun metal`).
- **OpenCL** — host driver runtime exists (`C:\Windows\System32\OpenCL.dll`) but
  there is no OpenCL SDK (headers/import library) on this host, so
  `find_package(OpenCL REQUIRED)` (`opencl-backend/CMakeLists.txt:1`) fails before
  any kernel embedding. Needs: OpenCL headers+lib (ICD loader SDK) on the host.
- **WebGPU — incomplete-source.** `webgpu-backend/CMakeLists.txt:20-30` generates
  `quant-tensor-wgsl-shaders.hpp` by running
  `wgsl-shaders/embed_wgsl.py`, but that script does **not exist** anywhere in the
  vendored tree, while `webgpu-backend-shader-lib.hpp:4` does
  `#include "quant-tensor-wgsl-shaders.hpp"`. So even on a host with Dawn, the
  `generate_shaders` step cannot run as vendored — restoring/writing an embedder
  that produces the header the shader-lib expects is required first (not attempted
  here: the break cannot be proven-fixed without a Dawn build). Separately, Dawn
  itself is absent here (`:69`), and there is no Emscripten path on this host.
- **BLAS** — single translation unit implementing the mul_mat/out_prod SGEMM path
  over system BLAS (`blas-backend/CMakeLists.txt:9,105`); complete for that declared
  scope, not a general op backend. Needs: a BLAS vendor install discoverable by
  FindBLAS (`cblas.h` + libs, e.g. OpenBLAS/MKL/Accelerate).
- **CANN** — host backend `cann-backend.cpp` (125 KB) + `aclnn_ops.cpp` (228 KB);
  CMake auto-detects the Ascend SoC via `bash -c "npu-smi info|…"` (`:10`) and
  fatals at `:16` when that fails; the backend is additionally Linux-only
  ("CANN: CANN toolkit supports unix but not …"). Needs: Linux + Ascend CANN
  toolkit + NPU.
- **ZenDNN** — `zendnn-backend.cpp` (34.9 KB) covers mul_mat/mul_mat_id over
  ZenDNN; when `ZENDNN_ROOT` is unset its CMake downloads and builds
  ZenDNN+oneDNN+libxsmm from GitHub (`zendnn-backend/CMakeLists.txt:17-55`) and
  links POSIX libs (`m`, `pthread`, `:87`). No local SDK exists on this host, so
  no targeted configure was attempted (a network ExternalProject build is not a
  host-toolchain compile). Needs: ZenDNN install (`ZENDNN_ROOT`) on a Linux/AMD host.
- **zDNN** — `zdnn-backend.cpp` + `mmq/mmf/fattn/quantize` units (mul_mat family);
  requires `zdnn.h` + the zDNN library via `ZDNN_ROOT`/system paths
  (`zdnn-backend/CMakeLists.txt:8-26`). Needs: IBM zSystems Linux + zDNN SDK.
- **ET** — host backend (`et-backend.cpp` 96.7 KB, `et-backend-ops.cpp` 104.6 KB)
  plus cross-compiled device kernels; pass-3 check: all 50 kernels listed in
  `et-backend/CMakeLists.txt:28-79` have a matching `et-kernels/src/<name>.c`.
  Configure needs the ET platform CMake package (`:21,25`, default `/opt/et`).
  Needs: Esperanto ET platform SDK (or sysemu target) on a Linux host.
- **Hexagon** — host backend (`hexagon-backend.cpp` 169 KB) + `htp/` on-device
  sources (151 files total). Configure fatals without `HEXAGON_SDK_ROOT` (`:5`);
  a real build also needs the Hexagon tools + Android/QNN host flow. Needs:
  Qualcomm Hexagon SDK.
- **HRX — incomplete-source, experimental.** Host glue (`hrx-backend.cpp` 43.7 KB,
  `loom-jit.cpp`) and 10 `.loom` kernels exist, but op coverage is two files:
  `ops/copy.cpp` and `ops/mul-mat.cpp` (CONT/CPY/DUP/FILL/MUL_MAT family). Both
  required CMake packages are absent here (`hrx`/`loomc`,
  `hrx-backend/CMakeLists.txt:1-2`). HRX remains tagged `experimental` regardless.
- **OpenVINO** — `openvino-backend.cpp` (137 KB) + `openvino/op|pass/` tree (66 op
  tokens); requires the OpenVINO Runtime/Threading CMake package and OpenCL
  (`openvino-backend/CMakeLists.txt:5-6`). Needs: OpenVINO toolkit (+ OpenCL SDK).
- **VirtGPU** — APIR remoting frontend (`virtgpu.cpp` 20.1 KB) + generated
  dispatch under `backend/`; frontend requires `pkg-config`+`libdrm`
  (`virtgpu-backend/CMakeLists.txt:24-25`) and downloads `venus_hw.h` from
  virglrenderer at build time (`:9-19`, target dir `include/`). The attempted
  configure failed before any build step; verified afterwards that
  `src/virtgpu-backend/include/` still contains only the tracked `apir_hw.h`.
  Needs: Linux + libdrm + virglrenderer headers.
- **MUSA** — own dir is `CMakeLists.txt` + `mudnn.cu/.cuh` by design; the backend
  compiles the shared `cuda-backend` sources with the MUSA clang
  (`musa-backend/CMakeLists.txt:32-56`) and fatals when the toolkit is missing
  (`:113`). Needs: Moore Threads MUSA toolkit + `MUSA_PATH`.

## What "verified" would take (next hosts/toolchains)

Each row above needs its named SDK/toolchain on a suitable host, then: targeted
single-backend configure (−j1) → build that backend target → run the top-level
Fusion harness that exercises it (`tests/test_cuda_backend.cpp` /
`tests/test_backends_realonly.cpp` are the existing CUDA/backend smoke entries;
the vendored tensor-core tree itself ships no `tests/` dir — see the guard at
`third_party/tensor-core/CMakeLists.txt:319-326`). WebGPU additionally needs its
missing `embed_wgsl.py` generator restored before any build can be attempted.
Until such a run exists, every backend above remains honestly `unverified`.

## Backends expansion (2026-12-07, `slice/backends-expand`, base `edc2d1a`)

Pass 1 (audit), pass 2 (implement), pass 3 (gate + optimization fixes) on
`slice/backends-expand`. Host: Windows x86_64, clang/clang++ 22.1.7, CMake
4.3.1-msvc1, Ninja. All builds `-j1`; targeted configures only; **no grammar
tests and no `test_fusion_seams` were run**; `ctest` was not run. New shipped
files contain 0 occurrences of the upstream `ggml` or `llama` tokens
(checked over all 24 new files).

### Parity audit (pass 1, re-verified)

Pinned upstream tree `.ref/ggml/src` at `4b326040f9303c302abf1ab9703261be2286b167`
contains 19 backend dirs: blas, cann, cpu, cuda, et, hexagon, hip, hrx, metal,
musa, opencl, openvino, rpc, sycl, virtgpu, vulkan, webgpu, zdnn, zendnn.
Fusion `third_party/tensor-core/src/` contained the same 19 `*-backend` dirs
before this wave. Directory-stem set difference (dirs only):
`missing in fusion: []`, no unexplained extras. **Verdict: exact parity,
re-confirmed; no upstream backend is missing.** The 16 unverified rows above
plus the previously verified CPU/Vulkan/RPC make up the 19.

Fusion-native backends living outside tensor-core (quant engine) were
inventoried with path evidence: `GPU_DIRECTX`, `IGPU_SHARED`, `RAM_SWAP`,
`DISTRIBUTED`, plus the quant-engine CPU family (see union audit). This wave
adds thin tensor-core registrations for IGPU_SHARED/RAM_SWAP/DISTRIBUTED
(files below) and keeps GPU_DIRECTX as a documented engine-only native entry
(rationale under the full table). No engine implementation was duplicated
inside tensor-core.

### Union audit — quant-engine `BackendType` vs tensor-core dirs (pass 1)

The quant engine has its own registry, separate from tensor-core:
`enum class BackendType` in `include/quant/backend.h:9-34` (24 entries),
implemented by `ComputeBackend` subclasses in `src/backend/backend.cpp` over
per-backend files in `src/backend/` (`gpu_compute_*.cpp`, `gpu_compute.cpp`,
`gpu_compute_full.cpp`, `gpu_extras.cpp`, `igpu_zero_copy.cpp`).

| Engine `BackendType` | Tensor-core dir? | Engine impl evidence | Status after this wave |
|---|---|---|---|
| CPU_SCALAR | yes — `cpu-backend` | `CPUScalarBackend` (`src/backend/backend.cpp:109`) | both present (CPU granularity, see note) |
| CPU_AVX2 | yes — `cpu-backend` | `CPUAVX2Backend` (`backend.cpp:148`) | both present |
| CPU_AVX512 | yes — `cpu-backend` | `CPUAVX512Backend` (`backend.cpp:292`) | both present |
| CPU_NEON | yes — `cpu-backend` | `CPUNEONBackend` (`backend.cpp:1872`) | both present |
| GPU_CUDA | yes — `cuda-backend` | `GPUCUDABackend` (`backend.cpp:724`), `gpu_compute_cuda.cpp` | both present; host-blocked |
| GPU_DIRECTX | **no (by decision, below)** | `GPUDirectXBackend` (`backend.cpp:561`); `DirectXCompute` (`src/backend/gpu_compute.cpp:490`, `D3D12CreateDevice` at `:275`); full D3D12 impl `src/backend/gpu_compute_full.cpp:417` | **engine-only native** — zero unlisted (union) |
| GPU_VULKAN | yes — `vulkan-backend` | `GPUVulkanBackend` (`backend.cpp:1719`), `gpu_compute_vulkan.cpp` | both present; verified (prior) |
| GPU_SYCL | yes — `sycl-backend` | `GPUSYCLBackend` (`backend.cpp:1051`), `gpu_compute_sycl.cpp` | both present; host-blocked |
| GPU_CANN | yes — `cann-backend` | `GPUCANNBackend` (`backend.cpp:1128`), `gpu_compute_cann.cpp` | both present; host-blocked |
| GPU_METAL | yes — `metal-backend` | `GPUMetalBackend` (`backend.cpp:891`), `gpu_compute_metal.cpp` | both present; host-blocked |
| RPC | yes — `rpc-backend` | `GPURPCBackend` (`backend.cpp:1204`), `gpu_compute_rpc.cpp` | both present; verified (prior) |
| IGPU_SHARED | yes — **`igpu-shared-backend` (new, thin)** | `IGPUSharedBackend` (`backend.cpp:374`), `src/backend/igpu_zero_copy.cpp` (Vulkan shared-memory) | tensor registration stub; engine real |
| RAM_SWAP | yes — **`ram-swap-backend` (new, thin)** | `RAMSwapBackend` (`backend.cpp:1300`, `CPUScalarBackend` subclass, large-GEMM tiling) | tensor registration stub; engine strategy |
| DISTRIBUTED | yes — **`distributed-backend` (new, thin)** | `DistributedBackend` (`backend.cpp:1343`, local sharding, loud-fails until `init(world_size>1, rank)`) | tensor registration stub; engine strategy |
| CPU | yes — `cpu-backend` | `CPUBackend` (`backend.cpp:1935`) | both present |
| GPU_HIP | yes — `hip-backend` | `GPUHIPBackend` (`backend.cpp:1977`), `gpu_compute_hip.cpp` | both present; host-blocked |
| DSP_HEXAGON | yes — `hexagon-backend` | `DSPHexagonBackend` (`backend.cpp:2078`), `gpu_compute_hexagon.cpp` | both present; host-blocked |
| NPU_ZDNN | yes — `zdnn-backend` | `NPUZDNNBackend` (`backend.cpp:2141`), `gpu_compute_zdnn.cpp` | both present; host-blocked |
| GPU_MUSA | yes — `musa-backend` | `GPUMUSABackend` (`backend.cpp:2204`), `gpu_compute_musa.cpp` | both present; host-blocked |
| GPU_OPENCL | yes — `opencl-backend` | `GPUOpenCLBackend` (`backend.cpp:2269`), `gpu_compute_opencl.cpp` | both present; host-blocked |
| NPU_OPENVINO | yes — `openvino-backend` | `GPUOpenVINOBackend` (`backend.cpp:1433`), `gpu_compute_openvino.cpp` | both present; host-blocked |
| GPU_VIRTGPU | yes — `virtgpu-backend` | `GPUVirtGPUBackend` (`backend.cpp:1498`), `gpu_compute_virtgpu.cpp` | both present; host-blocked |
| GPU_WEBGPU | yes — `webgpu-backend` | `GPUWebGPUBackend` (`backend.cpp:1560`), `gpu_compute_webgpu.cpp` | both present; incomplete-source |
| CPU_ZENDNN | yes — `zendnn-backend` | `GPUZenDNNBackend` (`backend.cpp:1622`), `gpu_compute_zendnn.cpp` | both present; host-blocked |

Tensor-core dirs with **no** engine `BackendType` entry (both directions are
now listed, none silent): `blas-backend`, `et-backend`, `hrx-backend`
(pre-existing gaps) and the 5 new dirs `tpu-backend`, `trainium-backend`,
`graviton-backend`, `nitro-backend`, `groq-backend`.

**CPU granularity note (one row, both views).** The engine enum splits CPU
into `CPU_SCALAR` / `CPU_AVX2` / `CPU_AVX512` / `CPU_NEON` / `CPU` (generic),
each a separate `ComputeBackend` subclass in `src/backend/backend.cpp`,
selected at runtime by CPUID/feature probes. Tensor-core instead builds
**one** `cpu-backend` whose variant mechanism
(`src/CMakeLists.txt:490-598`, `quant_tensor_add_cpu_backend_variant`) can
produce up to 14 named x86 variant targets under
`QUANT_TENSOR_CPU_ALL_VARIANTS` (x64, sse42, sandybridge, ivybridge,
piledriver, haswell, skylakex, cannonlake, cascadelake, icelake, cooperlake,
zen4, alderlake, sapphirerapids — platform subset availability varies) or a
single `quant-tensor-cpu` with `-march=native` by default (what this wave's
smoke build produced). Same kernels, two selection granularities; neither
registry needs the other's names.

**Union counts.** Tensor-core dirs after this wave: 19 parity + 8 new = **27**.
Engine `BackendType` entries: **24**. Distinct backend concepts across both
registries: **28** (27 tensor stems + `GPU_DIRECTX`, the one remaining
engine-only concept; 23 of 24 engine entries now map to a tensor stem, and
the 5 engine CPU entries map to the single `cpu-backend` stem). **Zero
unlisted names in the union.**

### Full table (27 tensor dirs + DirectX disposition)

`Inference`/`Training` describe the **tensor-core** registration unless a row
says engine. Training in tensor-core means the backend opt-step/graph path;
per `include/quant_tensor_opt.h:1-3` only the CPU opt-step is host-verified,
CUDA/SYCL/Vulkan/Metal ports are unverified stubs, and other backends report
OPT_STEP unsupported (scheduler runs it on CPU).

| Backend (tensor dir unless noted) | Origin | Status | Inference | Training |
|---|---|---|---|---|
| CPU (`cpu-backend`) | parity | `verified` (prior; smoke rebuilt this wave) | verified | host-verified (CPU opt-step) |
| Vulkan (`vulkan-backend`) | parity | `verified` (prior) | verified | unverified stub port |
| RPC (`rpc-backend`) | parity | `verified` (prior) | verified (transport) | — (transport) |
| CUDA (`cuda-backend`) | parity | `source-complete-host-blocked` | host-blocked | host-blocked |
| HIP (`hip-backend`) | parity | `source-complete-host-blocked` | host-blocked | unsupported → CPU fallback |
| SYCL (`sycl-backend`) | parity | `source-complete-host-blocked` | host-blocked | unverified stub port |
| Metal (`metal-backend`) | parity | `source-complete-host-blocked` | host-blocked (needs macOS) | unverified stub port |
| OpenCL (`opencl-backend`) | parity | `source-complete-host-blocked` | host-blocked | unsupported → CPU fallback |
| WebGPU (`webgpu-backend`) | parity | `incomplete-source` | blocked (missing generator + Dawn) | unsupported |
| BLAS (`blas-backend`) | parity | `source-complete-host-blocked` | host-blocked (narrow SGEMM scope) | unsupported |
| CANN (`cann-backend`) | parity | `source-complete-host-blocked` | host-blocked | unsupported → CPU fallback |
| ZenDNN (`zendnn-backend`) | parity | `source-complete-host-blocked` | host-blocked | unsupported → CPU fallback |
| zDNN (`zdnn-backend`) | parity | `source-complete-host-blocked` | host-blocked | unsupported → CPU fallback |
| ET (`et-backend`) | parity | `source-complete-host-blocked` | host-blocked | unsupported → CPU fallback |
| Hexagon (`hexagon-backend`) | parity | `source-complete-host-blocked` | host-blocked | unsupported → CPU fallback |
| HRX (`hrx-backend`) | parity | `incomplete-source` (`experimental`) | blocked (no SDK) | unsupported |
| OpenVINO (`openvino-backend`) | parity | `source-complete-host-blocked` | host-blocked | unsupported → CPU fallback |
| VirtGPU (`virtgpu-backend`) | parity | `source-complete-host-blocked` | host-blocked | unsupported → CPU fallback |
| MUSA (`musa-backend`) | parity | `source-complete-host-blocked` | host-blocked | unsupported → CPU fallback |
| TPU (`tpu-backend`) | **new** | `stub-unverified` | **no — loud-fail by op name** | **no — loud-fail (`training=false`)** |
| Trainium (`trainium-backend`) | **new** | `stub-unverified` | **no — loud-fail by op name** | **no — loud-fail (`training=false`)** |
| Graviton (`graviton-backend`) | **new** | `host-blocked` on x86 / `unverified` aarch64 delegation | delegated-cpu (unverified) | delegated-cpu (unverified) |
| Nitro (`nitro-backend`) | **new** | `stub-unverified`, **not a compute device** | **no — loud-fail by op name** | **no — loud-fail (`training=false`)** |
| Groq (`groq-backend`) | **new** | `stub-unverified` | **no — loud-fail by op name** | **no — loud-fail (`training=false`)** |
| IGPU_SHARED (`igpu-shared-backend`) | **new** | `thin-stub` (engine real) | tensor-core: no; engine: native Vulkan zero-copy | tensor-core: no |
| RAM_SWAP (`ram-swap-backend`) | **new** | `thin-stub` strategy (engine real) | tensor-core: no; engine: native tiling strategy | tensor-core: no |
| DISTRIBUTED (`distributed-backend`) | **new** | `thin-stub` strategy (engine real) | tensor-core: no; engine: local sharding only after `init` | tensor-core: no |
| GPU_DIRECTX (no tensor dir) | engine-only | `native` (engine; not re-verified this wave) | engine `DirectXCompute` path present | engine `ComputeBackend` path present |

**DirectX disposition (evidence-required decision).** Real impl evidence:
`GPUDirectXBackend` (`src/backend/backend.cpp:561`), `DirectXCompute`
(`src/backend/gpu_compute.cpp:490`, `D3D12CreateDevice` at `:275`), full
D3D12 implementation (`src/backend/gpu_compute_full.cpp:417`). Decision:
**matrix-only native entry, no tensor-core `directx-backend` dir this wave.**
Rationale: the DirectX/D3D12 code implements the quant-engine
`ComputeBackend`/`GPUBackendInterface` surface (raw-buffer gemm/gemv/norm
kernels), not the tensor-core tensor-op backend interface; a tensor-core dir
could only be a second stub registration duplicating the IGPU_SHARED pattern
without adding a scheduler path, and this wave's mandate was a thin dir only
where the pattern fits honestly (as for the three strategies above, whose
engine files are the tensor-adjacent zero-copy/tiling/sharding paths). If a
future wave wires D3D12 buffers into the tensor-core scheduler, a
`directx-backend` thin registration pointing at `gpu_compute.cpp` is the
honest shape to add then. Until then DirectX is listed everywhere it exists
(engine registry + this matrix) — zero unlisted names.

### New dirs — per-backend evidence (pass 2 + gate)

Common pattern (following `blas-backend`): `CMakeLists.txt` with
`QUANT_TENSOR_<NAME>` option (default OFF, declared in tensor-core
`CMakeLists.txt`), `<stem>-backend.cpp` implementing
`quant_tensor_backend_i` / device / reg interfaces, public header
`include/quant_tensor_<stem>.h`, `quant_tensor_add_backend()` wiring in
`src/CMakeLists.txt`, and registration + dynamic-load entries in
`src/quant_tensor_backend_reg.cpp`. Stub devices report
`QUANT_TENSOR_BACKEND_DEVICE_TYPE_ACCEL` deliberately: `init_best()` probes
GPU→IGPU→CPU by first match, and a stub must never be auto-selected.
`supports_op()` accepts only no-op view ops (NONE/RESHAPE/VIEW/PERMUTE/
TRANSPOSE, as in BLAS) and rejects every compute op;
`graph_compute()` aborts via `QUANT_TENSOR_ABORT` naming the op
(`quant_tensor_op_desc` + `quant_tensor_op_name`) — no silent no-ops.
Features are exposed via the `quant_tensor_backend_get_features` proc
address (`training=false` for every stub, above).

- **TPU** (`tpu-backend/`, `quant_tensor_tpu.h`, target
  `quant-tensor-tpu`): Google TPU via libtpu/PJRT detection points
  (`QUANT_TENSOR_TPU_ROOT` / `LIBTPU_PATH` / `TPU_ROOT` → `pjrt_c_api.h` +
  lib tpu/pjrt). Targeted configure this host: **clean FAIL** at
  `tpu-backend/CMakeLists.txt:30` "libtpu/PJRT not found …". TU syntax-checked
  host-side (clang++ `-fsyntax-only`, exit 0); no binary built, none claimed.
  Even with an SDK present the CMake builds only the stub (WARNING) and does
  not link the SDK.
- **Trainium** (`trainium-backend/`, `quant_tensor_trainium.h`): AWS Neuron
  SDK detection (`QUANT_TENSOR_TRAINIUM_ROOT` / `NEURON_SDK_ROOT` /
  `NEURON_HOME` → Neuron runtime header + lib nrt/neuron). Trainium
  generations 1/2/3 are named for coverage only; no generation is detected
  or claimed. Configure: **clean FAIL** at `trainium-backend/CMakeLists.txt:32`.
  (Pass-3 fix: the option was first spelled `QUANT_TENSOR_TRAINTIUM`, which
  the `quant_tensor_add_backend(Trainium)` helper silently skipped since it
  derives `QUANT_TENSOR_TRAINIUM` — caught by this configure succeeding when
  it must fail, proven with a minimal CMake repro, fixed everywhere.)
- **Graviton** (`graviton-backend/`, `quant_tensor_graviton.h`): real-path
  capable by delegation — on aarch64, `graph_compute()` forwards to a
  `quant_tensor_backend_cpu_init()` instance and device queries delegate to
  the cpu device, reusing cpu-backend ARM kernels; no kernels duplicated.
  CMake refuses non-aarch64 processors, dynamic-loading mode, and
  `QUANT_TENSOR_CPU=OFF`. Configure on this x86-64 host: **clean FAIL** at
  `graviton-backend/CMakeLists.txt:14` (`CMAKE_SYSTEM_PROCESSOR='AMD64'`) —
  **no x86 binary is produced as a Graviton binary** (TU was syntax-checked
  only, exit 0). aarch64 path is `unverified` (never built here); features
  report `training/inference=unverified-cpu-delegated`, `verified=false`.
- **Nitro** (`nitro-backend/`, `quant_tensor_nitro.h`): AWS Nitro is
  virtualization/offload hardware, **not a tensor compute device** — stated
  verbatim in the CMake fatal, the loud-fail message, the header, and the
  features (`compute_device=false`). Default configure: **clean FAIL** at
  `nitro-backend/CMakeLists.txt:21` (no tensor SDK exists to find). With an
  explicit acknowledgement root (`QUANT_TENSOR_NITRO_ROOT` → existing dir)
  the registration stub builds (`quant-tensor-nitro`, `-j1`, exit 0) — that
  acknowledgement is not an SDK discovery and claims no compute.
- **Groq** (`groq-backend/`, `quant_tensor_groq.h`): Groq LPU registration
  stub. Comments state exactly that the GroqCard/groqflow-class compiler
  stack is a proprietary toolchain for LPU hardware, not a public
  CUDA/Neuron-style SDK, and no public header/library contract is assumed;
  detection points (`QUANT_TENSOR_GROQ_ROOT` / `GROQ_SDK_ROOT`) are
  provisional search names only. Configure: **clean FAIL** at
  `groq-backend/CMakeLists.txt:34`. TU syntax-checked (exit 0). Training:
  inference-oriented architecture (operator-stated, below); training is
  declared unsupported loudly (`training=false`, `supports_op` rejects all
  compute ops, graph abort by op name) and inference is equally
  unimplemented in this stub.
  - *Operator-stated facts (recorded as stated 2026-12-07, **not**
    independently verified in this wave):* "LPU (Language Processing Unit) —
    Groq ka primary chip architecture, AI inference ke liye design kiya gaya;
    NVIDIA ke saath license deal ke baad Groq 3 LPX racks Samsung ke 4nm node
    par manufacture ho rahe hain." Rendered plainly: the LPU is Groq's primary
    chip architecture designed for AI inference; after a license deal with
    NVIDIA, Groq 3 LPX racks are being manufactured on Samsung's 4nm node.
    This wave verifies none of the manufacturing/deal claims; they are
    recorded only as the operator's stated basis for including Groq.
- **IGPU_SHARED** (`igpu-shared-backend/`, `quant_tensor_igpu_shared.h`):
  thin registration pointing at the real engine path
  (`src/backend/igpu_zero_copy.cpp` Vulkan shared-memory + `IGPUSharedBackend`
  `src/backend/backend.cpp:374`). Includes no engine/Vulkan code; zero-copy
  interop into the tensor-core scheduler is explicitly not wired. Configure
  succeeds (no SDK probe — the stub calls no vendor API) and
  `quant-tensor-igpu-shared` builds `-j1` warning-free after the pass-3
  noreturn fix. Wired manually in `src/CMakeLists.txt` (hyphenated dir vs
  underscore identifiers `QUANT_TENSOR_USE_IGPU_SHARED`), replicating
  `quant_tensor_add_backend()` exactly.
- **RAM_SWAP** (`ram-swap-backend/`, `quant_tensor_ram_swap.h`): thin
  registration for the host-RAM paging/tiling strategy; real impl is
  `RAMSwapBackend` (`src/backend/backend.cpp:1300`). Same wiring note
  (`QUANT_TENSOR_RAM_SWAP`). Builds `-j1`; runtime smoke below.
- **DISTRIBUTED** (`distributed-backend/`, `quant_tensor_distributed.h`):
  thin registration for the multi-device distribution strategy; real impl is
  `DistributedBackend` (`src/backend/backend.cpp:1343`). Single-device tensor
  build loud-fails distribution ops by name; multi-device transport would be
  the RPC backend and is **not** wired or faked here. Standard
  `quant_tensor_add_backend(Distributed)` wiring. Builds `-j1`; runtime
  smoke below.

Runtime smoke (strategies build, throwaway program in the build dir, not
shipped): enumeration printed `regs=3 devs=3` (IGPU_SHARED, RAM_SWAP,
DISTRIBUTED); for each, `supports_mul_mat=0`, `supports_reshape=1`, and
features `training=false inference=false stub=true verified=false` — i.e.
the scheduler-facing honesty is exercised, not just compiled.

CPU regression smoke (own build dir `.ztmp/build-backends2-cpu`, standalone
tensor-core, `QUANT_TENSOR_CPU=ON` defaults, tests/examples OFF):
configure OK ("Adding CPU backend variant quant-tensor-cpu: -march=native"),
`cmake --build --target quant-tensor-cpu quant-tensor -j1` exit 0, then a
throwaway registry program linked against the built libs printed
`regs=1 devs=1 / reg[0]=CPU / cpu_init=<ptr> / cpu_name=CPU`, exit 0. The
vendored tree ships no smoke executable of its own (guard at tensor-core
`CMakeLists.txt:319-326`), hence the throwaway build-dir program; grammar
tests and `test_fusion_seams` were not run. One pre-existing warning in
untouched `cpu-backend/arch/x86/quants.c` (`-Wkeyword-macro`) is unrelated.

Pass-3 optimization fixes on this code: (1) Trainium spelling silent-skip
bug above; (2) `QUANT_TENSOR_NORETURN` on every stub loud-fail helper
(`-Wmissing-noreturn`), removing the then-unreachable `break`
(`-Wunreachable-code-break`); strategies rebuild warning-free. GUIDs: all 8
new backend GUIDs distinct (script check over single-line guid initializers:
23 captured blocks, 0 duplicates). Device type ACCEL for stubs (above) is
the scheduling-safety choice, re-checked against `init_best()` first-match
semantics in `quant_tensor_backend_reg.cpp`.

### Candidate assessment (docs only — no dirs this wave)

Assessment basis: 0 hits for `gaudi|habana|tenstorrent|sambanova|cerebras|
graphcore|groq` (groq now excepted by this wave) across the pinned upstream
src tree, Fusion tensor-core src, `src/backend/`, and `include/quant/` at
audit time; no SDK was probed on this host for these five and nothing here is
verified. Each would enter, if ever ordered, as a `stub-unverified` dir in
exactly the TPU/Groq shape — none is claimed implementable today.

- **Intel Gaudi / Habana:** No upstream dir and no Fusion shim exists. Gaudi
  accelerators compile through Intel's proprietary SynapseAI stack
  (graph-level compilation to the device), which fits the tensor-op backend
  pattern poorly. Verdict: **not stub-worthy this wave**; a future stub dir
  is possible only as an honest loud-fail registration if the operator orders
  Gaudi coverage, with the proprietary-graph-compiler caveat stated up front.
- **Tenstorrent:** No upstream dir and no Fusion shim exists. Tenstorrent
  devices (Tensix cores) are programmed through the TT-Metal stack, a
  device-kernel model quite different from tensor-op dispatch. Verdict:
  **future stub candidate only**; a real backend would be a kernel-porting
  project, not a registration exercise, and is host-blocked here regardless.
- **Graphcore IPU:** No upstream dir and no Fusion shim exists. IPUs are
  programmed through Graphcore's proprietary Poplar toolchain with a
  graph-execution model. Verdict: **not stub-worthy this wave** beyond a
  possible future loud-fail registration; no public tensor-op SDK surface is
  assumed, and none was probed.
- **Cerebras:** No upstream dir and no Fusion shim exists. Cerebras systems
  are whole-wafer appliances programmed through a proprietary
  compile-to-fabric flow, not a host-attached tensor backend in the usual
  sense. Verdict: **docs-listed candidate only**; a stub dir would be
  pure registration honesty with no plausible near-term execution path.
- **SambaNova:** No upstream dir and no Fusion shim exists. SambaNova RDUs
  run through the proprietary SambaFlow dataflow stack. Verdict: same as
  Cerebras — **candidate for a future operator-ordered stub wave**, no dir
  this wave, no execution path claimed or implied.

### What "verified" would take for the new names

TPU/Trainium/Groq: a real SDK + device host, then an actual execution impl
replacing the stub (PJRT calls / Neuron runtime calls / Groq toolchain
integration) plus graph-level smoke — until then every op loud-fails by name.
Graviton: an aarch64 (Graviton) host build+run of the delegation path.
Nitro: nothing — it is not a compute device; "verified" can only ever mean
"listed, and loud-fails stating so". IGPU_SHARED/RAM_SWAP/DISTRIBUTED:
scheduler/buffer interop between tensor-core and the engine implementations
named above. DirectX: a scheduler-level D3D12 buffer path (then a thin
`directx-backend` registration becomes honest). Until such runs exist, the
8 new tensor dirs stay `stub-unverified` / `thin-stub` / host-blocked as
tabulated, and the parity dirs above keep their prior honest statuses.

## Backends completion (2026-12-07, `slice/backends-complete`, base `ed940df`)

Pass 1 (audit), pass 2 (implement), pass 3 (gate + optimization fixes) on
`slice/backends-complete`. Host: Windows x86_64, clang/clang++ 22.1.7
(`C:\Program Files\LLVM\bin`), CMake 4.3.1-msvc1, Ninja. All builds `-j1`;
targeted configures only; **no grammar tests and no `test_fusion_seams`
were run**; `ctest` was not run. Changed shipped files (27) contain **0**
occurrences of the upstream `ggml`/`llama` tokens (checked). The pinned
reference tree `.ref/ggml` at `4b326040f9303c302abf1ab9703261be2286b167`
was studied read-only (the vendored tree's `.wgsl` diffs vs. it are pure
`ggml`→`quant_tensor` renames).

### WebGPU — WGSL embedder implemented in-tree

`webgpu-backend/CMakeLists.txt` previously ran a Python script
(`wgsl-shaders/embed_wgsl.py`) that was never vendored, so generation
could never succeed. It now runs `embed-wgsl.cmake` — a Fusion-native
CMake-script generator (no Python required or shipped) shipped beside
the backend — at **configure time** via `execute_process`, then again at
build time via the existing `generate_shaders` custom command. The
script reproduces the upstream embedder's output format exactly:
sorted `*.wgsl` files; recursive `#include "..."` expansion with
upstream's single-pass `re.sub` whitespace semantics; `const char*
wgsl_<name> = R"<delim>(...)<delim>";` entries; >60000-char sources
split into `wgsl_<name>_part<N>` chunks joined by `wgsl_<name>_str()`;
the `wgsl`→`wgsl_x`… raw-delimiter rule. Two implementation bugs found
by the golden diff and fixed: (1) a double sentinel strip when the
include is a shader's very first line (`conv2d.wgsl` starts with
`#include`); (2) re-scanning replaced text, which ate blank lines the
single-pass upstream expansion creates (fixed by a true single-pass
scan with a never-rescanned prefix).

Proof (configure `.ztmp/build-backends3-webgpu`, `QUANT_TENSOR_WEBGPU=ON`,
CPU OFF): log line 5 `-- Embedded WGSL shaders to
quant-tensor-wgsl-shaders.hpp` (generation succeeded) **before** the
Dawn detection fails cleanly (`find_package(Dawn REQUIRED)`,
`webgpu-backend/CMakeLists.txt` Dawn branch; configure exit 1 is that
expected missing-SDK failure, not a generation failure). The generated
header hashes identically to a golden produced read-only by running the
pinned upstream script on this tree's own `.wgsl` sources into the build
dir (comparison only; the script is not shipped):
SHA256 `31169A16D9ADA4B610CC7E7F0513746076F691B46226B603DBAE26698C4A19A3`,
1,526,727 bytes, `git diff --no-index` empty. A TU including the
generated header is `clang++ -fsyntax-only` clean (exit 0). **Verdict
change: WebGPU `incomplete-source` → `source-complete-host-blocked`**
(Dawn/Emscripten still absent on this host; no WebGPU compile claimed).

### HRX — op files 2 → 4, experimental GET_ROWS added

Parity audit (pass 1): `git diff --no-index` of Fusion
`src/hrx-backend` vs. the pinned reference `src/ggml-hrx` shows only
`ggml`→`quant_tensor` renames — **upstream pinned HRX also ships exactly
2 op files** (`ops/copy.cpp` incl. SET_ROWS, `ops/mul-mat.cpp`) plus an
inline FILL in the backend TU. Fusion already matched that surface;
the expansion this wave is therefore (a) structural, (b) one genuinely
new op, both honestly tagged experimental:

- SET_ROWS split out of `ops/copy.cpp` into `ops/set-rows.cpp`; the
  shared helpers (`cpy_dst_code`, `span`, `fits_i32`) moved to
  `hrx-backend-common.h` as inlines. Semantics unchanged.
- **New `GET_ROWS`** (f32 table + i32 ids, mirroring the CPU backend's
  f32 path exactly): `ops/get-rows.cpp` plus
  `kernels/rows/get_rows_f32.loom`, modelled line-by-line on
  `rows/set_rows_f32.loom` with src/dst roles swapped; wired into
  `supports_op` and `graph_compute` dispatch in `hrx-backend.cpp`.
  Out-of-range ids skip their row (set-rows' defensive contract).

Op files before/after: **2 → 4** (`copy.cpp`, `set-rows.cpp`,
`get-rows.cpp`, `mul-mat.cpp`). Op surface before (incl. inline):
FILL, CPY, DUP, CONT, SET_ROWS, MUL_MAT (+ no-op views). After: + GET_ROWS.

Proof (host has no `hrx`/`loomc` SDK): targeted configure still
clean-fails at `hrx-backend/CMakeLists.txt:1` `find_package(hrx
CONFIG REQUIRED)` (exit 1, unchanged). All four op TUs are
`clang++ -fsyntax-only` clean (exit 0) against the backend's own
headers plus a **build-dir-only** stub `hrx_runtime.h` declaring just
the opaque types the in-tree headers name (not shipped; no SDK surface
invented into the tree). The `.loom` kernel has **not** been compiled
by loomc and no device run exists: HRX stays `incomplete-source`
(`experimental`, unverified), now with GET_ROWS included.

### Candidate stubs — 5 new honest registrations

Following the TPU/Groq stub pattern exactly (loud-fail by op name,
`supports_op` rejects all compute ops, ACCEL device type so
`init_best()` never auto-selects a stub, features
`training=false inference=false stub=true verified=false`, SDK
detection clean-fails when absent, builds only the stub even when
detection points exist):

| Backend | Dir / target | Detection points (provisional) | Configure on this host |
|---|---|---|---|
| Gaudi (`GAUDI`) | `gaudi-backend` / `quant-tensor-gaudi` | `QUANT_TENSOR_GAUDI_ROOT` / `GAUDI_SDK_ROOT` / `HABANA_SDK_ROOT` → `synapse_api.h`+lib | clean FAIL `gaudi-backend/CMakeLists.txt:33` |
| Tenstorrent (`TENSTORRENT`) | `tenstorrent-backend` / `quant-tensor-tenstorrent` | `QUANT_TENSOR_TENSTORRENT_ROOT` / `TENSTORRENT_ROOT` / `TT_METAL_HOME` → `tt_metal.hpp`+lib | clean FAIL `tenstorrent-backend/CMakeLists.txt:34` |
| Graphcore IPU (`IPU`) | `ipu-backend` / `quant-tensor-ipu` | `QUANT_TENSOR_IPU_ROOT` / `IPU_SDK_ROOT` / `POPLAR_SDK_DIR` → `poplar/Poplar.hpp`+lib | clean FAIL `ipu-backend/CMakeLists.txt:33` |
| Cerebras (`CEREBRAS`) | `cerebras-backend` / `quant-tensor-cerebras` | `QUANT_TENSOR_CEREBRAS_ROOT` / `CEREBRAS_SDK_ROOT` → runtime header+lib | clean FAIL `cerebras-backend/CMakeLists.txt:31` |
| SambaNova (`SAMBANOVA`) | `sambanova-backend` / `quant-tensor-sambanova` | `QUANT_TENSOR_SAMBANOVA_ROOT` / `SAMBANOVA_SDK_ROOT` / `SAMBAFLOW_ROOT` → runtime header+lib | clean FAIL `sambanova-backend/CMakeLists.txt:32` |

Vendor caveats are stated in each `CMakeLists.txt`/TU: Gaudi = proprietary
SynapseAI graph compilation (fits tensor-op dispatch poorly);
Tenstorrent = TT-Metal device-kernel model (a kernel-porting project,
not a registration); IPU = proprietary Poplar graph toolchain;
Cerebras = whole-wafer compile-to-fabric appliance, not a host-attached
backend; SambaNova = proprietary SambaFlow dataflow stack. All five TUs
are `clang++ -fsyntax-only` clean (exit 0). GUIDs: 21 single-line
16-byte GUID blocks in the tree, all distinct (each new GUID prefix
occurs exactly once). (Count corrected by the quality audit: 21
single-line blocks at `105f98d`, recount method in
`docs/quality-audit-baseline.md`.) Wiring: `QUANT_TENSOR_<NAME>` options (default
OFF), `quant_tensor_add_backend(<Name>)`, reg include/register/
dynamic-load entries — same three spots as TPU/Groq.

### Full table (32 tensor dirs + DirectX disposition)

`Inference`/`Training` describe the tensor-core registration unless a
row says engine. Everything below that was host-blocked stays
host-blocked; only WebGPU's source verdict changed (above).

| Backend (tensor dir unless noted) | Origin | Status | Inference | Training |
|---|---|---|---|---|
| CPU (`cpu-backend`) | parity | `verified` (prior; rebuilt this wave, below) | verified | host-verified (CPU opt-step) |
| Vulkan (`vulkan-backend`) | parity | `verified` (prior) | verified | unverified stub port |
| RPC (`rpc-backend`) | parity | `verified` (prior) | verified (transport) | — (transport) |
| CUDA (`cuda-backend`) | parity | `source-complete-host-blocked` | host-blocked | host-blocked |
| HIP (`hip-backend`) | parity | `source-complete-host-blocked` | host-blocked | unsupported → CPU fallback |
| SYCL (`sycl-backend`) | parity | `source-complete-host-blocked` | host-blocked | unverified stub port |
| Metal (`metal-backend`) | parity | `source-complete-host-blocked` | host-blocked (needs macOS) | unverified stub port |
| OpenCL (`opencl-backend`) | parity | `source-complete-host-blocked` | host-blocked | unsupported → CPU fallback |
| WebGPU (`webgpu-backend`) | parity | `source-complete-host-blocked` (**gen. restored this wave**) | host-blocked (no Dawn) | unsupported |
| BLAS (`blas-backend`) | parity | `source-complete-host-blocked` | host-blocked (narrow SGEMM scope) | unsupported |
| CANN (`cann-backend`) | parity | `source-complete-host-blocked` | host-blocked | unsupported → CPU fallback |
| ZenDNN (`zendnn-backend`) | parity | `source-complete-host-blocked` | host-blocked | unsupported → CPU fallback |
| zDNN (`zdnn-backend`) | parity | `source-complete-host-blocked` | host-blocked | unsupported → CPU fallback |
| ET (`et-backend`) | parity | `source-complete-host-blocked` | host-blocked | unsupported → CPU fallback |
| Hexagon (`hexagon-backend`) | parity | `source-complete-host-blocked` | host-blocked | unsupported → CPU fallback |
| HRX (`hrx-backend`) | parity | `incomplete-source` (`experimental`; GET_ROWS added) | blocked (no SDK) | unsupported |
| OpenVINO (`openvino-backend`) | parity | `source-complete-host-blocked` | host-blocked | unsupported → CPU fallback |
| VirtGPU (`virtgpu-backend`) | parity | `source-complete-host-blocked` | host-blocked | unsupported → CPU fallback |
| MUSA (`musa-backend`) | parity | `source-complete-host-blocked` | host-blocked | unsupported → CPU fallback |
| TPU (`tpu-backend`) | prior wave | `stub-unverified` | **no — loud-fail by op name** | **no — loud-fail (`training=false`)** |
| Trainium (`trainium-backend`) | prior wave | `stub-unverified` | **no — loud-fail by op name** | **no — loud-fail (`training=false`)** |
| Graviton (`graviton-backend`) | prior wave | `host-blocked` on x86 / `unverified` aarch64 delegation | delegated-cpu (unverified) | delegated-cpu (unverified) |
| Nitro (`nitro-backend`) | prior wave | `stub-unverified`, **not a compute device** | **no — loud-fail by op name** | **no — loud-fail (`training=false`)** |
| Groq (`groq-backend`) | prior wave | `stub-unverified` | **no — loud-fail by op name** | **no — loud-fail (`training=false`)** |
| IGPU_SHARED (`igpu-shared-backend`) | prior wave | `thin-stub` (engine real) | tensor-core: no; engine: native Vulkan zero-copy | tensor-core: no |
| RAM_SWAP (`ram-swap-backend`) | prior wave | `thin-stub` strategy (engine real) | tensor-core: no; engine: native tiling strategy | tensor-core: no |
| DISTRIBUTED (`distributed-backend`) | prior wave | `thin-stub` strategy (engine real) | tensor-core: no; engine: local sharding only after `init` | tensor-core: no |
| Gaudi (`gaudi-backend`) | **new** | `stub-unverified` | **no — loud-fail by op name** | **no — loud-fail (`training=false`)** |
| Tenstorrent (`tenstorrent-backend`) | **new** | `stub-unverified` | **no — loud-fail by op name** | **no — loud-fail (`training=false`)** |
| Graphcore IPU (`ipu-backend`) | **new** | `stub-unverified` | **no — loud-fail by op name** | **no — loud-fail (`training=false`)** |
| Cerebras (`cerebras-backend`) | **new** | `stub-unverified` | **no — loud-fail by op name** | **no — loud-fail (`training=false`)** |
| SambaNova (`sambanova-backend`) | **new** | `stub-unverified` | **no — loud-fail by op name** | **no — loud-fail (`training=false`)** |
| GPU_DIRECTX (no tensor dir) | engine-only | `native` (engine; not re-verified this wave) | engine `DirectXCompute` path present | engine `ComputeBackend` path present |

**Union counts.** Tensor-core dirs: 27 + 5 = **32**. Engine
`BackendType` entries: **24** (unchanged). Distinct backend concepts:
**33** (32 tensor stems + `GPU_DIRECTX`, still the one engine-only
concept). Tensor dirs with no engine `BackendType` entry, both
directions listed, none silent: `blas-backend`, `et-backend`,
`hrx-backend`, `tpu-backend`, `trainium-backend`, `graviton-backend`,
`nitro-backend`, `groq-backend`, `gaudi-backend`, `tenstorrent-backend`,
`ipu-backend`, `cerebras-backend`, `sambanova-backend`. **Zero
unlisted names in the union.**

### CPU regression (registry changes safe)

Own build dir `.ztmp/build-backends3-cpu`, standalone tensor-core,
tests/examples OFF: configure OK (`Adding CPU backend variant
quant-tensor-cpu: -march=native`), `cmake --build --target
quant-tensor-cpu quant-tensor -j1` exit 0 (`quant_tensor_backend_reg.cpp`
with the new registration blocks compiled in). Throwaway registry
program in the build dir (not shipped), linked against the built libs,
printed `reg_name=CPU devs=1` / `cpu_init=<ptr> name=CPU`, exit 0. The
one build warning is the pre-existing untouched `quants.c`
keyword-macro warning from prior waves.

### Hardware-gated remainder (operator hardware required)

Verification of every SDK-blocked backend remains impossible on this
host and no status above claims otherwise. Still required, per name:
Dawn (WebGPU compile), `hrx`+`loomc` (HRX incl. the new GET_ROWS
kernel), SynapseAI (Gaudi), TT-Metal (Tenstorrent), Poplar (IPU),
Cerebras SDK (Cerebras), SambaFlow (SambaNova) — plus the prior wave's
list (CUDA toolkit, ROCm/HIP, oneAPI/SYCL, macOS SDKs, OpenCL SDK,
BLAS vendor lib, CANN toolkit, ZenDNN, zDNN, ET platform, Hexagon SDK,
OpenVINO toolkit, libdrm/virglrenderer, MUSA toolkit, libtpu/PJRT,
Neuron SDK, aarch64 Graviton host). Until a run exists on such a host,
the 5 new dirs stay `stub-unverified`, HRX stays
`experimental`/`unverified`, and WebGPU stays
`source-complete-host-blocked`.
