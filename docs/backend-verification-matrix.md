# Backend verification matrix — `third_party/tensor-core` (16 unverified backends)

- **Status tags retained:** all 16 backends below stay `unverified` after this
  pass. HRX stays `experimental`. Nothing in this matrix upgrades a backend to
  verified.
- **Base:** integrator `3d4b53d` (`fix(integration): complete post-rebase vendor
  dedupe wiring`), worktree branch `slice/backends-verify`, 2026-12-07.
- **Already verified (out of scope, unchanged):** CPU, Vulkan, RPC.
- **Verdict vocabulary:** `verified` / `builds-unrun` /
  `source-complete-host-blocked` / `incomplete-source`.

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
