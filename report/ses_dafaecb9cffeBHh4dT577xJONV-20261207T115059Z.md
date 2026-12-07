# Session report — backends verification (Fusion migration, slice/backends-verify)

- Session ID: `ses_dafaecb9cffeBHh4dT577xJONV`
- Time (UTC): 2026-12-07T11:50:59Z (report written at end of session work)
- Worktree: `.ztmp/wt-backends` (created from integrator `.ztmp/wt-slice-a` @ `3d4b53d`)
- Branch: `slice/backends-verify`
- Task: verify the 16 unverified `third_party/tensor-core` backends
  (CUDA, HIP, SYCL, Metal, OpenCL, WebGPU, BLAS, CANN, ZenDNN, zDNN, ET,
  Hexagon, HRX, OpenVINO, VirtGPU, MUSA) by inventory + honest host toolchain
  detection + targeted configure where a toolchain/SDK exists + smoke test if it
  builds; record verdicts in `docs/backend-verification-matrix.md`.
  Hard rules honoured: never ran grammar tests; builds `-j1` only (no build
  reached compilation, so no parallel build ran); no upstream `ggml` names
  introduced (verified 0 tokens in shipped backend dirs; Fusion
  `quant-tensor-*` naming kept); honest `unverified` tags retained (HRX stays
  `experimental`); work confined to the own worktree (build dirs under
  `%TEMP%\opencode\backends-verify`, deleted scratch scripts before commit).

## Inputs

- Parent task message (above) specifying setup command, hard rules, per-backend
  steps, verdict vocabulary, Conventional commit, no push/PR.
- Repo `AGENTS.md` in the worktree (Fusion Discipline v1 / D-33 summary and the
  D-55 session-report rule this file satisfies).
- Live tree at `3d4b53d`: `third_party/tensor-core/{CMakeLists.txt,cmake,include,src}`.

## Actions run (verified, with outputs)

1. Worktree setup: first `git -C .ztmp/wt-slice-a worktree add .ztmp/wt-backends …`
   created the worktree nested under `.ztmp/wt-slice-a/.ztmp/` (relative-path
   semantics); detected via `git worktree list`, removed it, deleted the empty
   branch, and recreated at the intended absolute path
   `C:\Users\thaku\Workspaces\fusion\.ztmp\wt-backends` on
   `slice/backends-verify` @ `3d4b53d`.
2. Inventory (pass 1): walked `third_party/tensor-core/src/` — file counts/sizes
   per backend dir and a token scan (distinct `QUANT_TENSOR_OP_*`, `todo`/
   `unsupported`/`not implemented` counts) recorded in the matrix.
3. Naming scan: 0 `ggml` tokens in `third_party/tensor-core/src/**`; backend
   CMake targets listed (`quant-tensor-cuda`, `-hip`, `-sycl`, `-metal`,
   `-opencl`, `-webgpu`, `-blas`, `-cann`, `-zendnn`, `-zdnn`, `-et`,
   `-hexagon`, `-hrx`, `-openvino`, `-virtgpu`, `-musa`).
4. Host probe: `nvcc`, `hipcc`, `amdclang++`, `icpx`, `dpcpp`, `xcrun`, `metal`,
   `emcc`, `pkg-config`, `wgpu` absent; `clang++` 22.1.7, `cl` (MSVC 19.51),
   CMake 4.3.1-msvc1, Ninja present; env `CUDA_PATH`/`ROCM_PATH`/`ONEAPI_ROOT`/
   `MUSA_PATH`/`ASCEND_*`/`ZENDNN_ROOT`/`OPENVINO_DIR`/`Hexagon_SDK_ROOT`/
   `EMSDK` unset; OpenCL runtime DLL present but no `CL/cl.h`; no BLAS/OpenVINO/
   Dawn/oneAPI/ROCm/CUDA/MUSA installs found in the probed locations.
5. Targeted single-backend configures (Ninja, Release, CPU/tests/examples OFF,
   `-j1` rule noted; no compile reached): CUDA, HIP, SYCL, Metal, OpenCL,
   WebGPU, BLAS, CANN, zDNN, ET, Hexagon, HRX, OpenVINO, VirtGPU, MUSA — **all
   15 failed at SDK/toolchain detection** with the exact CMake fatals quoted in
   `docs/backend-verification-matrix.md`. ZenDNN configure deliberately not run:
   with no `ZENDNN_ROOT` its CMake ExternalProject-downloads ZenDNN/oneDNN from
   GitHub (`zendnn-backend/CMakeLists.txt:17-55`) — no local SDK exists to target.
6. Referenced-file completeness (pass 3): ET — all 50 CMake-listed kernels exist
   in `et-kernels/src/`; Metal — all 42 `kernels/…` CMake references exist;
   `quant_tensor_cuda_fattn_instances` helper confirmed defined at
   `third_party/tensor-core/cmake/common.cmake:60` (used by CUDA/HIP/MUSA);
   WebGPU — `wgsl-shaders/embed_wgsl.py` referenced at
   `webgpu-backend/CMakeLists.txt:25,28` is **absent** tree-wide while
   `webgpu-backend-shader-lib.hpp:4` includes the header it would generate.
7. Post-configure cleanliness: `src/virtgpu-backend/include/` still contains only
   tracked `apir_hw.h` (VirtGPU's build-time `venus_hw.h` download never ran);
   scratch inventory/configure scripts deleted before commit.

## Results

- Ran: 15 targeted configures — 15 failed (SDK/toolchain detection), 0 reached
  compilation, 0 backend targets built, 0 smoke tests runnable/run.
  Skipped with recorded reason: ZenDNN configure (ExternalProject download path,
  no local SDK). Grammar tests: never run. `ctest`: never run.
- Passed: host detection probes are unambiguous; every failure is a clean
  CMake detection fatal (no partial compiles, no source-tree pollution).
- Verdicts (see matrix for per-backend evidence): `verified` 0,
  `builds-unrun` 0, `source-complete-host-blocked` 14, `incomplete-source` 2
  (WebGPU — missing `embed_wgsl.py`; HRX — 2-op experimental partial coverage).
  All 16 remain `unverified`; HRX remains `experimental`.
- Verified vs inferred: everything above is measured on this host (configure
  fatals quoted verbatim). "Source-complete" is an inventory judgment
  (entry TU + ops/kernels present, referenced files resolve) — it is **not** a
  claim that the sources compile; that remains unproven until a host with the
  named SDK builds them.

## Code changes

- Added `docs/backend-verification-matrix.md` (this task's deliverable).
- Added this report under `report/` (D-55).
- No shipped code changed: no compile break was reachable on this host, so none
  could be proven-and-fixed within the "small fixes only" rule. The 3
  optimization passes for code changes are therefore N/A; the three passes run
  were inventory, detection+configure, referenced-file check.

## Blockers

- This Windows host has none of the 16 backends' SDKs/toolchains (no CUDA/ROCm/
  oneAPI/Metal/OpenCL-headers/Dawn/BLAS/CANN/ZenDNN/zDNN/ET/Hexagon/HRX/
  OpenVINO/libdrm/MUSA). Metal is additionally impossible on a Windows host.
- WebGPU cannot build anywhere as vendored until `embed_wgsl.py` is restored.

## Left undone / next

- Per-backend builds + smoke tests on hosts carrying each SDK (list in matrix
  "What verified would take"); ZenDNN targeted configure once a `ZENDNN_ROOT`
  install exists; WebGPU generator-script restoration (needs a Dawn build to
  prove). No push/PR per task instruction; commit is Conventional on
  `slice/backends-verify` for the integrator to pick up.
- No secrets were touched or recorded. Nothing outside the own worktree was
  modified (temp build dirs only).
