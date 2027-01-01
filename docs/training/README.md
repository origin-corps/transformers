# Training (Engine)

Engine-depth index for trainer adoption records and the live
trainer surface. The superproject-level treatment (trainer engines,
native low-bit pre-training, checkpoint format) lives at
`fusion/docs/training/`.

> **Inferno is not in this category.** By operator ruling for the
> whole documentation set, Inferno belongs to backends and kernels:
> `../backend-and-kernels/inferno/README.md`, canonical record
> `../INFERNO.md`. This page links to it and contains nothing of
> Inferno itself.

## Record in this category (headings read)

`../unsloth-training-adoption.md` — actual title: "Unsloth
training-side adoption review (clean-room C++20)". Sections: Scope
and provenance; Unsloth evidence reviewed; What was implemented
(with tests); Verification run.

Reading discipline for this record:

- "Adoption" here means clean-room C++20 reimplementation informed
  by reviewed evidence, not vendored third-party code.
- Implemented claims are backed by the record's own test section
  and by the live guard `test_unsloth_training`.
- The verification-run section is dated evidence; re-run before
  quoting its results as current.

## Live trainer engines

`engines/trainer/` splits by model kind:

| Subfolder | Scope |
|---|---|
| `dense/` | Dense transformer trainer engine |
| `moe/` | Mixture-of-experts trainer engine |
| `multimodal/` | Multimodal trainer engine |

## Live shared sources: `src/trainer/` (29 files)

| Concern | Files |
|---|---|
| Core loop | `trainer_core.cpp`, `trainer_data.cpp`, `training_utils.cpp`, `eval.cpp` |
| Native low-bit path | `native_trainer.cpp`, `native_weight.cpp`, `qckpt_optimizer_bridge.cpp` |
| Fine-tuning | `fine_tuning.cpp`, `finetune.cpp` |
| Reinforcement paths | `trainer_rl.cpp`, `trainer_rl_ops.cpp`, `reward.cpp`, `rollout_worker.cpp` |
| Distributed | `ddp.cpp`, `fsdp.cpp`, `pipeline.cpp`, `tensor_parallelism.cpp` |
| Memory-offload optimizers | `zero_optimizer_core.cpp`, `zero_optimizer_mem.cpp`, `zero_offload.cpp` |
| Optimization and scheduling | `optimizer.cpp`, `scheduler.cpp`, `hpo_nas.cpp` |
| Data streaming | `hf_streamer.cpp` |
| MoE training | `moe_trainer.cpp` |
| Continual and code generation | `continual_engine.cpp`, `code_gen.cpp` |
| Research | `research_eain.cpp` |

Public headers mirror this surface in `include/quant/`
(`trainer.h`, `native_trainer.h`, `native_weight.h`,
`fine_tuning.h`, `finetune.h`, `optimizer.h`, `scheduler.h`,
`ddp.h`, `fsdp.h`, `tensor_parallelism.h`, `zero_optimizer.h`,
`autograd.h`, `hf_streamer.h`).

## Native sparse MoE training reference

`native::NativeQuantMoEModel` takes token IDs and next-token targets. Set
`loop_groups` to partition the physical layers evenly and `passes_per_group`
to reuse each group before advancing. Each layer in this mode has a top-k
router and one shared expert. The default (`loop_groups = 0`) keeps the dense
trunk and final mixture. Only selected rows enter the routed expert FFNs.

`NativeMoEConfig::use_packed_ternary()` selects three native levels, **not**
the four-level wire format `Q_2`. Five indices fit in one byte. For each tensor
of n weights, `weight_bytes()` charges ceil(n/5) bytes plus four bytes per
128-weight scale block, including partial blocks. Check the actual total
against the 2 BPW budget: tiny tensors can exceed it. The native update changes
indices and scales, not an FP32 master. FP32 compute views, gradients and
activations still require additional memory. This is a CPU reference, not a
distributed GPU trainer or a checkpoint format.

`test_moe_training` checks the dense masked result and finite-difference
gradients. `test_native_quant_moe` checks packed replay, real updates and
the 128-layer, eight-group, two-pass schedule at reduced width. Those tests
do not establish convergence or throughput at full scale.

## Measuring training compute

Build `bench_training` in Release mode. Run it with `--weight-gradient`
to time the CPU product `dW = dYᵀ X` on a dense layer and both expert
projection shapes (32 routed rows, 8,192 × 16,384). The largest output
uses 512 MiB. This is a kernel timing, not a training-step estimate.
`--gradients` measures a dense forward, cross-entropy and backward pass,
including graph cleanup but excluding the optimizer. It checks for
finite, nonzero gradients in the first attention block and the output head.

The AVX2 kernel packs bounded panels instead of transposing the whole
upstream gradient. It preserves the token reduction order; `test_kernel`
checks both layouts and partial panels. `test_autograd` covers repeated
weights, frozen operands and checkpoint recomputation. These are FP32
products even with packed weights: neither operand of `dW` is a weight.
Compare time and held-out loss at equal token counts on the target
hardware before extrapolating any speedup.

## Checkpoint persistence seam

Training checkpoints persist through `.qckpt` so native low-bit
state survives restarts without a higher-precision round trip.
Record: `../qckpt-format.md` (decision D-63; 24-byte `QCK1` header,
named sections including `optimizer.adamw`, SHA-256 trailer with
generation semantics). Implementation:
`src/codec/qckpt_format.cpp`; optimizer bridge:
`src/trainer/qckpt_optimizer_bridge.cpp`; guard: `test_qckpt`.
The trainer's internal format id-space remains deliberately
separate from the wire ladder in `types.h`.

## Guard tests by live name

`test_trainer`, `test_trainer_core`, `test_trainer_engine`,
`test_trainer_moe_multimodal`, `test_unified_trainer`,
`test_training`, `test_training_features`, `test_native_quant`,
`test_native_weight`, `test_fine_tuning`, `test_grpo`,
`test_rll_e2e`, `test_optimizer`, `test_moe_training`,
`test_continual_anticollapse`, `test_unsloth_training`,
`test_code_gen`, `test_qckpt`.

## Detailed annex: adoption-record reading protocol

1. Read Scope and provenance before any implemented claim.
2. Read the evidence-reviewed section to know what was examined.
3. Read What was implemented (with tests) item by item; each item
   must name its test evidence in the record.
4. Read the Verification run section as dated evidence.
5. Re-run `test_unsloth_training` before quoting adoption state
   as current.
6. Never describe clean-room adoption as vendored upstream code;
   the record's own framing forbids that sentence.

## Distributed-surface ownership

| Capability | Files |
|---|---|
| Data parallelism | `ddp.cpp` |
| Fully sharded data parallel | `fsdp.cpp` |
| Pipeline parallelism | `pipeline.cpp` |
| Tensor parallelism | `tensor_parallelism.cpp` |
| Memory-offload optimization | `zero_optimizer_core.cpp`, `zero_optimizer_mem.cpp`, `zero_offload.cpp` |

## Checkpoint round-trip checklist

- [ ] Save through the `.qckpt` suffix path.
- [ ] Reload and verify SHA trailer behavior per record.
- [ ] Optimizer moments restored by parameter name.
- [ ] Unknown section or name mismatch fails loudly by name.
- [ ] Native low-bit blocks survive without FP master round-trip.

## Cross-reference closure (expanded)

Superproject training: `fusion/docs/training/README.md`.
Checkpoint record: `../qckpt-format.md`. Inferno boundary:
`../backend-and-kernels/inferno/README.md`. Engine index:
`../README.md`.

## Detailed annex 2: adoption-claim protocol

1. Quote implemented items only with their test evidence.
2. Re-run the adoption guard test before current-state claims.
3. State clean-room framing exactly as the record frames it.
4. Keep Inferno references as links to backends/kernels only.
5. Date every adoption-state sentence quoted elsewhere.

## Cross-reference closure (annex 2)

Superproject training: `fusion/docs/training/README.md`.
Checkpoint record: `../qckpt-format.md`. Inferno boundary:
`../backend-and-kernels/inferno/README.md`. Engine index:
`../README.md`.
