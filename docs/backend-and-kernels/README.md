# Backends and Kernels (Engine)

Engine-depth index for the compute substrate: SIMD kernels, GPU
backends, the math library, GLE support code, and Inferno. Category
ruling, repeated at engine depth so no single-set reader can miss
it: **Inferno belongs to backends and kernels, not to training.**

## Record: `backend-verification-matrix.md`

Actual title: "Backend verification matrix — `third_party/tensor-core`
(16 unverified backends)". Headings read: Host and method; Summary;
Per-backend evidence notes; What "verified" would take (next
hosts/toolchains); Backends expansion (2026-12-07, slice record);
Backends completion (2026-12-07, slice record).

Reading discipline for this file:

- The title's 16-unverified state is the matrix's starting claim.
- The two dated 2026-12-07 sections are progression slices; the
  latest section states the latest claim, host-bound to its run.
- "Verified" in this matrix means evidence on a named host with a
  named toolchain — never file presence in `src/backend/`.

## Record: `quant-first-backends.md`

Quant-first backend ordering/adoption record, guarded by
`test_quant_first_backends`. Indexed as written; backend priority
claims must be re-checked against the live
`gpu_compute_<target>.cpp` list below before being quoted.

## Live kernels: `src/kernel/` (11 files)

| File | Role by name and engine record |
|---|---|
| `flash_attention.cpp` | Flash-attention kernel path |
| `kernel_gemm.cpp` | GEMM kernel |
| `kernel_production.cpp` | Production kernel set |
| `kernel_tl.cpp` | Tile-loop kernel lineage |
| `int8_quant.cpp` | INT8 quantized kernel support |
| `kernel_quant4.cpp` | 4-bit quantized kernel |
| `kernel_quant8.cpp` | 8-bit quantized kernel |
| `kernel_q3.cpp` | 3-bit tier kernel |
| `kernel_q6.cpp` | 6-bit tier kernel |
| `kernel_q12.cpp` | 12-bit tier kernel |
| `kernel_q24.cpp` | 24-bit tier kernel |

## Live backends: `src/backend/` (22 entries)

Core: `backend.cpp`, `gpu_compute.cpp`, `gpu_compute_full.cpp`,
`gpu_extras.cpp`, `igpu_zero_copy.cpp`, `vulkan_gemm_spirv.h`, and
the `shaders/` directory. One target file per device family:

`gpu_compute_cann.cpp`, `gpu_compute_cuda.cpp`,
`gpu_compute_hexagon.cpp`, `gpu_compute_hip.cpp`,
`gpu_compute_metal.cpp`, `gpu_compute_musa.cpp`,
`gpu_compute_opencl.cpp`, `gpu_compute_openvino.cpp`,
`gpu_compute_rpc.cpp`, `gpu_compute_sycl.cpp`,
`gpu_compute_virtgpu.cpp`, `gpu_compute_vulkan.cpp`,
`gpu_compute_webgpu.cpp`, `gpu_compute_zdnn.cpp`,
`gpu_compute_zendnn.cpp`.

Headers mirror the surface in `include/quant/` (`backend.h`,
`gpu_compute.h`, per-target `gpu_compute_*.h`, `igpu_zero_copy.h`).

## Live math: `src/math/` (6 files)

`math.cpp` (portable scalar), `simd_math.cpp`, `math_avx2.cpp`,
`math_avx2_vec.cpp`, `math_avx2_tiled.cpp`, `math_avx512.cpp`.
One numerics definition, several instruction-set realizations,
parity-tested so scalar and SIMD paths cannot silently diverge.

## Inferno (nested category)

Folder `inferno/` in this category indexes the five-file Inferno
surface and its canonical record `INFERNO.md`. See
`inferno/README.md` in this directory for the full treatment,
including the reconciliation between the record's self-title and
the category ruling.

## Honesty gates for this category

- Real-hardware-only capability reporting, fail-loud:
  `test_gpu_capability`, `test_backends_realonly`,
  `test_quant_first_backends`, `test_cuda_backend` where applicable.
- Kernel and math parity: `test_kernel`, `test_simd_math`,
  `test_math`, `test_math_tiled`, `test_inferno_pin`.
- No dead kernels: every kernel reachable from a caller or a test.
- Unverified backends are documented as unverified, per the matrix.

## Detailed annex: verification-matrix reading protocol

1. Read the title state (16 unverified tensor-core backends) as
   the matrix's starting claim, not its conclusion.
2. Read Host and method before any per-backend note.
3. Read the dated 2026-12-07 expansion section next.
4. Read the dated 2026-12-07 completion section last; it carries
   the latest state claim in the file.
5. Quote backend support only with host, toolchain, and section
   date attached.
6. Treat "verified would take" lists as the gap register for
   future hosts, not as defects to hide.

## Backend-family ownership table

| File family | Count of target files | Examples |
|---|---|---|
| NVIDIA/AMD desktop | 2 | cuda, hip |
| Apple | 1 | metal |
| Cross-vendor open standards | 3 | opencl, vulkan, sycl |
| Web | 1 | webgpu |
| Vendor runtimes | 5 | cann, hexagon, musa, zdnn, zendnn |
| Frameworks and abstraction | 3 | openvino, rpc, virtgpu |

Counts in this table describe the live `src/backend/` listing read
for this pass (22 entries including core files and the shaders
directory). Re-list before quoting in future changes.

## Kernel parity checklist

- [ ] Scalar reference result recorded for the kernel under test.
- [ ] SIMD result compared within the suite's tolerance.
- [ ] Bounds behavior tested at contract edges, loudly.
- [ ] Kernel reachable from a caller or a registered test.
- [ ] No new kernel file without header and test pairing.

## Cross-reference closure (expanded)

Inferno: `inferno/README.md` in this directory. Superproject
substrate: `fusion/docs/backend-and-kernels/README.md`. Engine
index: `../README.md`. Formats consuming kernels:
`../quant-formats-and-quality/README.md`.

## Detailed annex 2: backend-claim evidence form

| Field | Required content |
|---|---|
| Target file | Exact `gpu_compute_<target>.cpp` name |
| Host | Machine and GPU/driver identification |
| Toolchain | Compiler and SDK versions observed |
| Capability result | Guard test output by name |
| Matrix section | Latest dated section supporting the claim |

## Cross-reference closure (annex 2)

Inferno: `inferno/README.md` in this directory. Superproject
substrate: `fusion/docs/backend-and-kernels/README.md`. Engine
index: `../README.md`. Formats: `../quant-formats-and-quality/README.md`.
