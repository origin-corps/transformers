# TPU backend (PJRT/libtpu) — tensor-core

## Status

**Implemented, UNVERIFIED on hardware.** This backend has never run on a
TPU. It was written against the vendored PJRT C API header in this
directory (`pjrt_c_api.h`, OpenXLA, Apache-2.0, fetched 2026-12-16) and
compile-checked on Linux (syntax-only) and Windows (non-Linux path).
The first real build+run must happen on a TPU host (Colab TPU runtime,
GCP TPU VM, or Kaggle TPU) with `libtpu.so` present. Expect first-run
compile errors in the MHLO text or driver-version mismatches; every
failure path in this backend reports the PJRT error message or the
unsupported op by name instead of returning fake success.

## How it works

1. **Runtime loading (never linked).** `libtpu.so` is `dlopen`ed
   (search: `$QUANT_TENSOR_TPU_LIB`, `libtpu.so`, `/usr/lib/libtpu.so`,
   `libtpu.so.0`, `/usr/local/lib/libtpu.so`), `GetPjrtApi` is resolved,
   the PJRT major version is checked, `PJRT_Plugin_Initialize` runs, a
   `PJRT_Client` is created and **all** addressable devices are kept
   (index = logical device id, e.g. all 8 v5e-8 chips).
   The runtime is a process-lifetime singleton.
2. **Buffer type.** One flat U8 PJRT buffer backs all tensors of a graph
   allocation; the framework's linear allocator carves tensors out of
   it. `set_tensor`/`get_tensor` stage through host copies of the flat
   buffer. Correct, but slow — see Roadmap.
3. **Graph compute (multi-device segmented).** The quant_tensor graph
   is partitioned into contiguous segments balanced by output elements,
   one segment per addressable device (cycling when segments outnumber
   devices). Each segment is translated to an MHLO module (text format
   "mlir"), compiled with `PJRT_Client_Compile` (cached process-wide by
   module text, so decode does not recompile per token), executed on
   its device, and every compute-op result copied back through the flat
   staging buffer. Segments run sequentially in graph order — all
   chips are utilized across a run, but a single graph does not execute
   truly in parallel (SPMD sharding is roadmap step 4). Compute happens
   in F32; inputs/outputs are converted at the tensor boundary.
   Executor weight inputs must therefore be dequantized by the caller
   (the model server already feeds F32).

## Supported subset (v1)

Ops: `NONE` leaves, `VIEW`/`RESHAPE`, `CPY`/`CONT`, `ADD`/`SUB`/`MUL`/`DIV`,
`UNARY` (SILU, NEG, ABS, RELU), `SCALE`, `RMS_NORM`, `SOFT_MAX`, `MUL_MAT`
(float weights only). Element types: F32/F16/BF16/F64/I32/I64/I8/I16
(params/outputs), with float ops computed in F32.

Everything else — `PERMUTE`/`TRANSPOSE`, `ROPE`, attention ops,
`CONCAT`, `GET_ROWS`, `REPEAT`, `SUM`, quantized `MUL_MAT` weights,
non-contiguous tensors — fails loudly by op/tensor name **before**
any execution. The executor turns that into a named run error; there
is no silent CPU fallback.

## Building and running (Colab TPU)

```bash
bash scripts/build_colab_tpu.sh        # from the repo root, TPU runtime selected
FUSION_EXECUTOR_BACKEND=tpu ./build-tpu/fusion-model-server ...
```

`QUANT_TENSOR_TPU=ON` (implies `QUANT_TENSOR_CORE=ON`) also works
directly in CMake. Building needs only the vendored header; running
needs Linux + `libtpu.so` + a TPU device. On Windows/macOS the backend
compiles to a loud-fail runtime (`quant_tensor_backend_tpu_init`
returns NULL), so CPU/GPU builds are unaffected.

## Roadmap (in order)

1. First hardware bring-up on Colab TPU: fix MHLO dialect/syntax issues
   the compiler reports, verify CPU-vs-TPU logits parity on the tiny
   executor test graph.
2. Per-tensor typed PJRT buffers cached across runs (kill the flat
   staging copies); keep typed buffers resident for weights.
3. More ops: PERMUTE/TRANSPOSE (real permute semantics), ROPE, CONCAT,
   GET_ROWS, SUM/REPEAT, attention decompositions, quantized MUL_MAT
   (dequantize weights inside MHLO).
4. True parallel sharding (SPMD): segmented execution uses all chips
   sequentially (activations staged through host memory between
   segments). Simultaneous tensor-parallel execution via SPMD
   annotations + compile options, and cross-device activation copies
   without host staging, are the next step.
