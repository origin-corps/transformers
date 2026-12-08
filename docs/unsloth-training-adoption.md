# Unsloth training-side adoption review (clean-room C++20)

## Scope and provenance

Reference checkout `.ref/unsloth`, commit
`8fe88b79644f22ef2b040d914f90800cee4deed7`, remote
`https://github.com/unslothai/unsloth.git`. Verified repository `LICENSE`
(Apache License 2.0); repository `COPYING`; per-file notices still govern
individual files. **No Unsloth Python or Triton code was pasted or vendored.**
We read repository + documentation as evidence; implementations in Fusion are
independently authored C++20. `unsloth-zoo` is a separate dependency in
Unsloth (`unsloth_zoo>=2026.12.3`); its remote repository reports LGPL-3.0,
but no unsloth-zoo code was imported. We did not rely on private Unsloth
recipes.

Fusion files changed:

- `include/quant/autograd_functions.h`
- `src/model/autograd_functions.cpp`
- `tests/test_unsloth_training.cpp`
- `tests/CMakeLists.txt`

No format registration, `FORMAT_COUNT`, GGUF wire type, persistence, token,
grammar, seam, or inference format was added.

## Unsloth evidence reviewed

Pinned repo evidence:

- `unsloth/save.py` quantization inventory + checkpoint dispatch; `_gc_kwargs`
  exposes `gradient_checkpointing_enable(every_n_layers, offload)`, checkpoint
  scheduling every Nth layer, host-memory offload, and avoiding double
  offload. Note per-file SPDX `AGPL-3.0-only` on `_gc_kwargs.py`; repository
  top-level `LICENSE` alone must not erase per-file licenses. We did not copy
  it.
- `unsloth/bnb_shim` NF4/FP4 details are recorded separately in
  `docs/hf-quant-adapters.md`, including `LinearNF4`, `LinearFP4`, packed
  BNB `nf4` / `fp4`, quant maps, absmax, and double quant.
- Unsloth `unsloth_kernels` / generated-kernel patching, `_gc_passes`, and
  other training patches were inventoried; they are not pasted.
- `unsloth_zoo.tiled_mlp`, `_legacy_tiled_mlp`, `gradient_checkpointing`,
  `block_checkpointing`, `loss_utils`, `training_utils`, `tiled_mlp`,
  `compiler_replacements`, and `_gc_passes` are dependency targets in
  Unsloth; pinned `.ref/unsloth` does not vendor their source. We treat
  references as idea evidence only.

Public Unsloth docs fetched (Dynamic 3.0 + training-kernel pages discovered
from its `llms.txt`, plus query responses at
`https://unsloth.ai/docs/basics/dynamic-3.0-ggufs.md`):

- **Chunked fused cross-entropy.** Flattened-sequence chunks avoid
  materializing whole-sequence logits + loss; runtime VRAM-aware chunk size;
  optional F32 upcast; numerically safe accumulation; reported 60% VRAM /
  3.2x context in Unsloth's setup (not claimed for Fusion). Suggested first
  isolated prototype.
- **Fused Q+K RoPE.** One kernel for Q and K; shared caches; variable-length
  packing; in-place avoidance of clones + contiguous transposes; reported
  2.3x microbenchmark on longer contexts in Unsloth; Fusion implements a
  shared-cache CPU/C++ reference, not in-place or packed-variable-length.
- **Fused SwiGLU / GeGLU MLP.** Fuse gate + up + activation + elementwise
  multiply where model layout permits; `int32` normally, `int64` under
  `LONG_INDEXING` for long contexts in Unsloth. Fusion implements SwiGLU
  elementwise fusion only, not output projections / GeGLU / int32-int64
  kernel variants.
- **Tiled MLP with recomputation.** Split hidden states along sequence;
  discard/recompute intermediate activations; trade extra recomputation for
  memory; documented ~3 forward + 1 backward per MLP in nested checkpoint
  and ~1.3x step-time in one setup. Fusion already has per-node recompute;
  no new tiled-MLP wrapper added in this slice because no model-level
  profiling or checkpoint-boundary policy was requested.
- **Activation checkpointing memory.** Recompute in backward; optional
  CPU-RAM offload + CUDA streams; every-N-layer scheduling. Fusion has
  `CheckpointFn`, `AutogradEngine::set_checkpoint`, checkpoint recompute;
  we added correctness/recompute tests, not host-memory offload or
  every-N scheduling because Fusion's checkpoint granularity is per node,
  not Unsloth per layer, and no memory budget policy was specified.
- **FlexAttention-style masks / sliding windows / sinks.** Model-specific;
  not implemented. Exact mask/window semantics need a concrete model
  requirement. No dense mask or attention rewrite added.

## What was implemented (with tests)

### `FusedChunkedCrossEntropyFunction`

Location: `include/quant/autograd_functions.h`,
`src/model/autograd_functions.cpp`.

Contract:

```text
hidden:        [B,K] F32
output_weight: [V,K] F32   // bias-free output projection, hidden @ W^T
targets:       [B] F32 integer class ids, clamped like CrossEntropyFunction
output:        scalar mean cross entropy
grads:         d hidden [B,K], d output_weight [V,K]
```

- `chunk_rows` controls output-row chunks; invalid values clamp to 1 in C++.
- Full `[B,V]` logits and `[B,V]` logits-grad are **not** materialized.
  Only one `[V]` per-row logits scratch is allocated. Saved tensors are
  hidden + output weight + targets, not logits. Per-chunk output-row loop
  recomputes logits in backward; no whole-sequence logits retained.
- Numerics match `CrossEntropyFunction` on corresponding materialized logits:
  per-row stable `max`, `sum_exp`, `log_sum_exp`, target clamp, `1/B`,
  optional scalar `grad_output` scaling. It is chunk-size invariant within
  float tolerance; summation order can differ across chunk sizes.
- It does not itself choose VRAM-aware chunk size, upcast to F32 beyond F32
  inputs, tile output projection weights, offload, or replace every model
  caller. Existing `CrossEntropyFunction` remains unchanged.

Tests `test_fused_chunked_cross_entropy_matches_materialized`:

- Materialized-logits reference output, hidden grads, output-weight grads.
- Target clamping; scalar `grad_output=1.75`; grad-output scaling.
- `saved` contains 3 inputs, not logits.
- Chunk sizes 1,2,3,B+4 vs reference + invariance.
- Projection + loss + backward exactness within `1e-4` relative/absolute
  style tolerance (not bit-exact across summation order).

### `FusedSwiGLUFunction`

Contract `out = silu(gate) * up`, `silu(x)=x*sigmoid(x)`, matching shapes.
Forward saves only `gate`,`up`; it does not create + save separate
`silu(gate)`. Backward:

```text
dgate = grad_out * up * silu'(gate)
dup   = grad_out * silu(gate)
silu'(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x)))
```

Stable sigmoid. No output projections, GeGLU, bias, or separate SwiGLU +
matmul fusion. Test `test_fused_swiglu_matches_composed` compares output +
both grads against `SiLUFunction` + `MulFunction`, and checks saved count.

### `FusedRotaryQKFunction`

Contract Q `[B,Hq,S,D]`, K `[B,Hk,S,D]`; shared B/S/D; shared cos/sin
cache `[cache_rows,D/2]`; even D; Q/K heads may differ. Applies Fusion
`RotaryFunction` rotary formula to Q and K with shared `seq_start`, positive
clamp `pos<0 -> 0`, wraparound `pos %= cache_rows`, same cache position for
Q/K. `seq_len` constructor arg is retained for API compatibility but unused,
matching `RotaryFunction`. Backward returns Q/K grads. Empty cache returns
zero outputs/grads where supported.

It shares cache lookup and call fusion but is not in-place, not variable-
length packed, not a single hardware kernel, and no contiguous transpose is
introduced. Test `test_fused_rotary_qk_matches_two_rope_ops` checks output +
backward against two `RotaryFunction`s for Hq!=Hk, forward + backward,
plus cache shape checks in implementation.

### Gradient checkpointing (existing Fusion verified + tested; Unsloth extras not added)

Existing `CheckpointFn` contract: retain checkpoint inputs; run forward once;
on backward re-run forward from saved inputs to recover intermediate values;
then call backward. `AutogradEngine::set_checkpoint()` marks next registered
node checkpointed; `register_node` clears that node's `saved`; `backward`
calls `node->fn->forward(node->inputs)` when `saved` is empty, then
`node->fn->backward`. Existing `CheckpointFn` construction test was extended
by this slice's stronger independent test, not replaced.

New `test_gradient_checkpoint_recomputation_preserves_values_and_grads`:

- `AutogradEngine::silu_op` checkpointed vs baseline outputs + grads exact
  (forward) / `1e-6` grads; input restored.
- `CheckpointFn` forward called once + recomputed once in backward;
  `saved` contains inputs only, not fwd-computed intermediates.

Not implemented (honest limits): Unsloth `every_n_layers`, per-layer
checkpoint scheduling, activation CPU offload, CUDA streams, tiled MLP
recomputation, automatic memory-budget chunk selection, in-place RoPE,
GeGLU, FlexAttention, full output-projection + CE tiling. No claim is made
that Fusion checkpointing matches Unsloth's measured memory or step-time.

## Verification run

Build dir `.ztmp/build-hfquant`, Ninja Release clang, `-j1`, targeted only.

```text
test_unsloth_training
test_autograd
test_hf_quant_adapters
test_hf_converter
test_model_wire
test_hf_config
```

Never run grammar tests or `test_fusion_seams`. No push/PR.
