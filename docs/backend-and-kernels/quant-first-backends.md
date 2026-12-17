# Quant-first backend audit (slice/quant-first, base b85d665)

## Type systems found

| Layer | Tensor type | Values | Quantized payloads |
|---|---|---|---|
| `.quant` container | `quant::Format` (uint8 wire byte) | 138 live formats, ids 0..179 (`include/quant/types.h`) | codebook indices (+codebook), decoded by `dequantize_block_all` (`src/codec/block_codec.cpp`) |
| Fusion native backend | `quant::Tensor` + `DType` | F32/F16/I32/I64/U8/U4/U16 (`include/quant/types.h:655`) | none — compute is F32-only; `.quant` weights arrive dequantized via `QuantReader::read_tensor` |
| tensor-core | `quant_tensor_type` | 44 GGUF wire codes (`third_party/tensor-core/include/quant_tensor.h:218`) | GGUF block types (Q4_0..F8_E4M3) only |

**Conclusion:** `.quant` Format codes and tensor-core types are different
namespaces with different byte layouts (codebook indices vs block
scale/quant). No backend kernel can interpret `.quant` payload bytes
directly; the correct bridge — already used for GGUF tensors
(`wire_dequant.h`, dequantize-on-load) — is dequantize-on-load to F32 via
the native codec, then execute F32 on any backend. This slice closes the
places where that bridge was missing or assumed CPU-host buffers.

## Fixes landed

1. **Executor backend selection** (`arch_executor.h/.cpp`): new
   `FusionExecutorBackend {Cpu, Vulkan}` run option. Vulkan requests fail
   loudly when tensor-core Vulkan is not compiled in — never silent CPU.
2. **Executor device-safe transfers** (`arch_executor.cpp`): pending
   copies, zero fills, owned fills, logits/embd readback, KV capture and
   state snapshots used direct `memcpy` on `t->data` (valid only for CPU
   host buffers; crashed 0xC0000005 on Vulkan). All now go through
   `quant_tensor_backend_tensor_set/get`. Strided KV capture on non-CPU
   backends fails loudly instead of reading device memory as host memory.
3. **CMake export** (`CMakeLists.txt`): `QUANT_TENSOR_VULKAN=ON` failed
   generate ("quant-tensor requires quant-tensor-vulkan not in any export
   set"). `quant-tensor-vulkan` added to the install/export list, and the
   executor link + `QUANT_TENSOR_HAS_VULKAN_BACKEND` define moved after
   `add_subdirectory(third_party/tensor-core)` (target does not exist at
   `quant_arch_models` definition time).
4. **Fusion Vulkan wrapper GEMM** (`src/backend/backend.cpp`):
   `GPUVulkanBackend::gemm` unconditionally threw "GEMM SPIR-V not
   implemented" (stale since 2026-09-08) while the underlying
   `gpu::VulkanBackend::gemm` dispatches real SPIR-V. Wrapper now does
   real alloc/upload/gemm/download gated on `is_available()`
   (compute_ready). gemv/softmax/norms stay loud-fail (no SPIR-V there;
   underlying CPU fallback is perf-invalid by design).
5. **Realonly expectation** (`tests/test_backends_realonly.cpp`):
   `GPU_VULKAN` removed from `always_throws_on_gemm` — live Vulkan must
   now pass the numeric GEMM check (it does: max-abs-err 2.38e-07).

## Numeric proof (this host: AMD Radeon iGPU, Vulkan 1.3.260)

`tests/test_quant_first_backends.cpp` (8 native formats: Q_32, Q_4, Q_G_4,
Q_8, Q_G_8, Q_2, Q_G_2, Q_6): real `.quant` container round-trip exact;
executor-CPU, executor-Vulkan, native-CPU, native-Vulkan GEMM/matvec vs
double-precision scalar reference from the dequantized payload.
All max_abs_err < 5e-3 (observed <= 5.4e-06), Vulkan profiles distinct
from CPU (real device execution, not fallback).

Gates (quoted from runs in this slice):
- `ctest -R '^(test_quant_first_backends|test_arch_executor|test_gpu)$'` PASS
- `test_backends_realonly` PASS with live Vulkan numeric check

## Per-backend disposition

### tensor-core (`third_party/tensor-core/src/*-backend`, 32 dirs)
All dispatch on `quant_tensor_type` (GGUF codes); `.quant` F32-dequantized
tensors take each backend's F32 paths. Verification:

| Backend | Disposition | Evidence |
|---|---|---|
| cpu-backend | EXECUTED | executor-cpu + native scalar numeric proof (test_quant_first_backends) |
| vulkan-backend | EXECUTED | executor-vulkan numeric proof on AMD Radeon iGPU (distinct err profile); built with QUANT_TENSOR_VULKAN=ON |
| rpc-backend | COMPILE-VERIFIED | built in build-qf (quant-tensor-rpc.lib); zero-size/graph-uid fixes from prior slices; no RPC server run this slice |
| cuda, hip, musa (cuda-backend shared) | HARDWARE-GATED | no nvcc/GPU on host; F32 paths exist in supports_op (cuda-backend.cu) |
| metal-backend | HARDWARE-GATED | Windows host, no Metal; F32 paths in metal-backend-ops.cpp |
| sycl-backend | HARDWARE-GATED | no icpx/SYCL device; top_k_mask/scale ports from prior slice compile-unverified here |
| hexagon-backend | HARDWARE-GATED | no Hexagon toolchain/device |
| webgpu-backend | HARDWARE-GATED | no WebGPU device/browser runtime exercised; cumsum/unary WGSL ports prior slice |
| opencl, cann, blas, virtgpu, igpu-shared, hrx, openvino, zdnn, zendnn, distributed, ram-swap | HARDWARE-GATED | SDKs/devices absent; not enabled in configure |
| cerebras, et, gaudi, graviton, groq, ipu, nitro, sambanova, tenstorrent, tpu, trainium | HARDWARE-GATED | no hardware/SDK; registration stubs only |

### Fusion native (`src/backend/`, 17 files)
All compile into `quant_gpu`/`quant_backend` in build-qf (COMPILE-VERIFIED
as a set). Compute contract is F32 `Tensor`; `.quant` arrives dequantized.

| File | Disposition |
|---|---|
| backend.cpp (CPU_SCALAR/AVX2 wrappers) | EXECUTED (native-cpu numeric proof) |
| gpu_compute_vulkan.cpp + backend.cpp GPU_VULKAN wrapper | EXECUTED (native-vulkan numeric proof, this slice) |
| gpu_compute_cuda.cpp / _hip.cpp | HARDWARE-GATED (no GPU/nvcc/hipcc; wrapper fails loud) |
| gpu_compute_metal.cpp | HARDWARE-GATED (no Apple device) |
| gpu_compute_sycl/opencl/cann/hexagon/musa/openvino/virtgpu/webgpu/zdnn/zendnn/rpc.cpp | HARDWARE-GATED (no device/SDK; wrappers fail loud when unavailable, per test_backends_realonly) |
| gpu_compute.cpp (DirectX12), gpu_compute_full.cpp, gpu_extras.cpp, igpu_zero_copy.cpp | HARDWARE-GATED / host-reference paths exercised by test_backends_realonly T4 |

## Gaps (honest)
- Server runtime container dispatcher still accepts only FTINY001/GGUF
  (`model_shim_runtime.cpp`); a `.quant` (QUA1) loader needs a
  native-name→wire-name manifest + vocab bridge (`.quant` config carries
  no tokenizer strings). That is a loader feature, not a backend-kernel
  defect; tracked here, not faked.
- tensor-core backends other than CPU/Vulkan/RPC are not compiled in the
  default configure (options OFF, SDKs absent) — "compile-verified" above
  applies only to the Fusion `src/backend` set and the three tensor-core
  backends actually built.
- `tensor_type_from_wire` (mock_gguf.cpp, test fixtures only) still
  defaults unknown wire codes to F32; production GGUF path sets
  manifest types explicitly (F32/I32 after dequantize-on-load).

## Documentation annex (added by the final documentation pass)

The original record above is preserved verbatim, including its
closing gaps list. This annex restates those gaps as handling
rules so index readers cannot miss them.

| Gap (from the original closing section) | Handling rule |
|---|---|
| Server runtime dispatcher accepts only FTINY001/GGUF; native `.quant` loader needs manifest plus vocab bridge | Tracked loader feature, not a backend defect; never faked |
| Tensor-core backends beyond CPU/Vulkan/RPC not compiled by default (SDKs absent) | "Compile-verified" applies only to named sets; quote scope exactly |
| Mock wire-type helper defaults unknown codes to F32 in fixtures | Test-fixture scope only; production path sets manifest types explicitly |

## Cross-references

Category index: `backend-and-kernels/README.md` in this folder.
Verification matrix: `backend-verification-matrix.md` (this
folder). Native format primacy: `quant-native-format.md` (this
folder). Guard test: `test_quant_first_backends`.

## Documentation annex 2: gap-handling rules

1. Loader gaps are stated as loader features, never as backend
   defects they are not.
2. Compile-verified scope is quoted with its exact backend set.
3. Fixture-only defaults are labeled fixture-only, always.
4. SDK-absent backends remain documented gaps until built and
   verified on a named host.
5. Manifest-explicit typing (F32/I32 after dequantize-on-load)
   is the production rule stated in the original closing text.

## Cross-reference closure (annex 2)

Category index: `backend-and-kernels/README.md` in this folder.
Matrix: `backend-verification-matrix.md` (this folder). Native
primacy: `quant-native-format.md` (this folder).
