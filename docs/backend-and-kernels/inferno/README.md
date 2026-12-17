# Inferno (Engine)

**Category: backends and kernels — not training.** This placement is
an operator ruling for the whole documentation set, repeated here so
no reader of the engine documentation can mistake it. The canonical
engine record is `INFERNO.md`, indexed from this page without moving
or renaming it.

## The record's own identity (read, preserved honestly)

`INFERNO.md` titles itself: "Transformers-Fusion Training Engine
Specification". Its header block, read during this pass, records:

- Target device: AMD Radeon Vega 7 / 5600GT integrated GPU (iGPU),
  Windows x64.
- Compiler: Clang 22.1.7, C++20, Ninja, MSVC runtime.
- Build directory: `build/`, configured with
  `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++`.
- A document-internal line budget rule for its header files,
  quoted here as the record's self-description, not as a current
  claim about every header in the tree.

## Section map of the record (headings read)

| Section | Content |
|---|---|
| 0 | Executive mandate |
| 1 | Device specification (this host) |
| 2 | The 32x mandate |
| 3 | Architecture |
| 4 | Engine catalog — dense/ (`engines/trainer/dense/`) |
| 5 | Engine catalog — moe/ and multimodal/ |
| 6 | Training-system decisions |
| 7 | Feature parity checklist (PyTorch to engine) |
| 8 | Performance plan (how the 32x floor is met) |
| 9 | Device-coverage plan (every backend) |
| 10 | Verified fixes (bugs the tests found and corrected) |
| 11 | Modality matrix (all types trainable) |
| 12 | Test and verification |
| 13 | Conventions |
| 14 | Roadmap (next work) |
| 15 | Reference (file map) |
| 16 | Manifest |
| Appendices A–S | Dense function reference; training-loop pseudocode; measured benchmark reference (this host); backend probe matrix; modality encoder spec; test case index (75 CTest cases, historical); build and run reference; naming/glossary; session work log; subsystem glossary; line budget and integrity; engine configuration surface; decisions-model training system; MoE/multimodal detail; per-modality recipes; failure taxonomy; dependency map; 32x measurement methodology; maintenance rules |

## Reconciliation: self-title versus category ruling

The specification self-describes a training engine because its
engine catalogs sit over trainer-shaped workloads
(`engines/trainer/dense`, `moe`, `multimodal`). The documentation
category ruling files Inferno with the compute substrate because
scheduling, format-aware dispatch, simulation, and benchmarking
are kernel-layer technology consumed by trainers, inference, and
the codec alike. Both statements are preserved: the document keeps
its title, the category keeps its ruling, and neither is silently
rewritten to hide the other.

## Live code surface

`transformers/inferno/` (5 files): `inferno_scheduler.h`,
`inferno_scheduler.cpp`, `inferno_format_info.cpp`,
`inferno_training_sim.cpp`, `inferno_bench.cpp`. Public headers in
`include/quant/`: `inferno.h`, `inferno_kernel.h`,
`inferno_integration.h`. Guard test: `test_inferno_pin.cpp`.
Benchmark output obeys bench honesty without exception: measured
numbers only, never hardcoded values.

## Boundaries

- Training documentation links here and contains no Inferno content:
  `../../training/README.md`.
- Format-cost truth routes through `inferno_format_info` and the
  ladder registry in `types.h`, never through prose copies.
- Inferno audit scope stays open in the plan record until closed
  with evidence; open is reported as open.

## Cross-references

Category parent: `../README.md`. Canonical record:
`../../INFERNO.md`. Superproject page:
`fusion/docs/backend-and-kernels/inferno/README.md`.
Substrate context: `fusion/docs/backend-and-kernels/README.md`.

## Detailed annex: specification section usage guide

| Need | Read in the record |
|---|---|
| Host assumptions | Section 1 (device specification) plus header block |
| Performance expectations | Sections 2 and 8 (32x mandate and plan) |
| Engine catalogs | Sections 4–5 (dense, MoE, multimodal) |
| Parity claims | Section 7 checklist, item by item |
| Device support claims | Section 9 plus Appendix D probe matrix |
| Bug history | Section 10 verified fixes, with tests named |
| Modality coverage | Section 11 matrix plus Appendix E encoders |
| Verification state | Section 12 plus Appendix F test index (historical count) |
| Recipes | Appendix O per-modality recipes |
| Failure behavior | Appendix P failure taxonomy |
| Measurement honesty | Appendix R 32x methodology |

## Era markers inside the record

1. The 75-case test index in Appendix F describes its writing era.
2. Header line-budget statements describe the record's own
   header discipline.
3. Host benchmark appendices describe their host; re-measure on
   any new host before quoting.
4. Session-log appendices are chronology, not specification.

## Live-surface verification checklist

- [ ] Five source files present under `transformers/inferno/`.
- [ ] Three public headers present under `include/quant/`.
- [ ] `test_inferno_pin` passes in the registered suite run.
- [ ] Bench numbers quoted carry run provenance.
- [ ] Category stated as backends/kernels on every citing page.

## Cross-reference closure (expanded)

Category parent: `../README.md`. Training boundary:
`../../training/README.md`. Canonical record:
[`INFERNO.md`](INFERNO.md) in this folder. Superproject Inferno
page: `fusion/docs/backend-and-kernels/inferno/README.md`.

## Detailed annex 2: record-versus-live reconciliation

| Record element | Live counterpart | Handling |
|---|---|---|
| Engine catalogs (dense/MoE/multimodal) | `engines/trainer/` folders | Index both paths |
| 75-case test index | Live `tests/` listing (150 entries) | Historical count labeled |
| Host benchmark appendices | Fresh measured runs only | Date and host required |
| Device-coverage plan | `src/backend/` target files | Presence is not support |
| Session work log | Dated chronology appendix | Evidence, not specification |

## Cross-reference closure (annex 2)

Category parent: `../README.md`. Training boundary:
`../../training/README.md`. Canonical record:
[`INFERNO.md`](INFERNO.md) in this folder. Superproject Inferno
page: `fusion/docs/backend-and-kernels/inferno/README.md`.
