<div align="center">
  <img src="docs/assets/TF.png" alt="Transformers-Fusion" width="200" />

  # Transformers-Fusion

  **The C++20 quantization engine of the Fusion superproject.**

  156 live formats, every name == nominal == wire BPW on the .0/.25/.50/.75 grid, one registry,
  one wire identity. Verify any count in this document from the live tree with the build
  commands below and `grep FORMAT_COUNT include/quant/types.h` (registered-test totals require a
  configured build tree: `ctest --test-dir build-norm -C Release -N`).

  <p>
    <a href="#-table-of-contents"><b>TOC</b></a> •
    <a href="#-vision"><b>Vision</b></a> •
    <a href="#-the-problem"><b>Problem</b> </a> •
    <a href="#-what-the-engine-is"><b>Engine</b></a> •
    <a href="#-the-format-registry"><b>Registry</b></a> •
    <a href="#-the-ladder"><b>Ladder</b></a> •
    <a href="#-the-mathematics"><b>Math</b></a> •
    <a href="#-research-foundation"><b>Research</b></a> •
    <a href="#-theorems-and-proofs"><b>Theorems</b></a> •
    <a href="#-catalogs--inventories"><b>Catalogs</b></a>
  </p>

  [![Formats](https://img.shields.io/badge/formats-156-f59e0b?style=flat-square)](include/quant/types.h)
  [![Tests](https://img.shields.io/badge/tests-see_ctest-22c55e?style=flat-square)](tests/)
  [![Magic](https://img.shields.io/badge/magic-Transformers--FusionIDX-8b5cf6?style=flat-square)](include/quant/format_compat.h)
  [![Audits](https://img.shields.io/badge/audits-1%2F10-ef4444?style=flat-square)](docs/planning-audits-and-history/README.md)
  [![Submodule](https://img.shields.io/badge/pin-52f52a5c-0ea5e9?style=flat-square)](https://github.com/origin-corps/transformers)
</div>

---

```powershell
# Clone, configure (CMake >= 3.24, Ninja optional), build, test
cmake -B build-norm -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-norm
ctest --test-dir build-norm -C Release --output-on-failure   # the conformance surface
```

```powershell
# The Quant pipeline
./build-norm/tools/quantize.exe model.safetensors out.quant --format Q_4
./build-norm/tools/infer.exe out.quant --prompt "hello"
```

---

> **Status:** experimental. The engine is one half of the Fusion Superproject; the launcher is
> the other half. **For users and contributors:** build and test with the commands above;
> counts in this document are verified against the live tree at HEAD `52f52a5c` (2026-12-29).

---

## 📋 Table of Contents

- [Vision](#-vision)
- [The Problem](#-the-problem)
- [What the engine is](#-what-the-engine-is)
- [The build system](#-the-build-system)
- [The dtype contract](#-the-dtype-contract)
- [The format registry](#-the-format-registry)
- [The block codec](#-the-block-codec)
- [The quantization engines](#-the-quantization-engines)
- [The ladder](#-the-ladder)
- [The mathematics](#-the-mathematics)
- [The backends](#-the-backends)
- [The model layer](#-the-model-layer)
- [Research foundation](#-research-foundation)
- [Theorems and proofs](#-theorems-and-proofs)
- [Security audits](#-security-audits)
- [Roadmap](#-roadmap)
- [FAQ](#-faq)
- [Glossary](#-glossary)
- [Catalogs & inventories](#-catalogs--inventories)
- [Honest flags](#-honest-flags)
- [References](#-references)
- [License](#-license)
- [Changelog](#-changelog)

---

## 🎯 Vision (regenerated 2026-12-29 from current sources)

Build the complete C++20 AI engine with zero Python middleware: tensor math to transformer
training to multimodal inference, every byte hand-crafted, every format decision justified by
research. The `.quant` format is the single source of truth — models are born in Quant, trained
in Quant (including the native low-bit trainer lineage), fine-tuned in Quant, served in Quant.
By design the engine carries any model anywhere on any backend: external containers convert
into `.quant` through adapters (GGUF bridge, HF adapters under `third_party/quant-format-adapters/`
and `src/adapters/`), both `.gguf` and `.quant` execute through one runtime path, and fifteen
GPU target families plus CPU SIMD and the iGPU zero-copy path sit behind one backend interface.
Per-host verification remains exactly what the backend verification matrix records — presence in
the tree is never upgraded to a support claim in this document.

### Core vision (from the decisions, current values)

- **100% C++20.** No PyTorch/Transformers dependency; no pip rabbit holes.
- **156 live formats** (`FORMAT_COUNT = 156` in `types.h`, progression 138 → 153 → 154 → 156 per
  the header comment), every name == nominal == wire BPW, every wire on the
  `.0/.25/.50/.75` grid. Validity is `kFormatValid` plus `wire_format_valid()` only.
- **The wire is sacred.** Old checkpoints decode or fail loudly — never silently reinterpret.
  Ids keep their places, retired holes are remapped by `legacy_format_id_remap()`, and every
  clamp site goes through the single validity predicate.
- **Zero dead code** (D-07), with unavailable GPU backends kept and explicitly documented as
  unavailable instead of stubbed into looking present.
- **Bench honesty** (D-14): measured numbers only; a false bench claim is a security claim.
- **Provenance** (D-11/D-14): the production codec implements its own encoders; external
  formats appear only as benchmark references and attributed adapter import bridges
  (GGUF/GGML, BitNet, binary baselines), never as silent production code (D-11/D-14). The
  tensor-core tree is the vendored quant-tensor tree of llama.cpp lineage (pin
  `4b32604…`, 19 parity backends re-confirmed, expanded to 32 directories) renamed to
  `quant-tensor-*` targets, with Fusion-native additions on top (engine-only DirectX 12
  backend, Vulkan iGPU zero-copy, RAM-swap tiling, distributed sharding, quant-first ordering).
- **The ladder is the contract.** The live registry in `types.h` (156 formats) is the source;
  `docs/quant-formats-and-quality/FORMAT_MASTER_TABLE.md` is the measured snapshot of its
  bench run at the 138-format era and is quoted with that provenance.
- **Training direction (recorded, gated):** native low-bit pre-training (Sunforge, D-62) is the
  mechanism for sub-2-BPW quality claims, with `.qckpt` persistence (D-63); VL-JEPA
  (arXiv:2512.10942) is research-recorded with a gated implementation plan and is **not**
  implemented in this tree today (zero JEPA matches in `src/`/`include/` at the 2026-12-29 audit).

### Why?

- **Privacy:** air-gapped training on your hardware, your data.
- **Performance:** C++ beats Python for tight loops, SIMD and cache control.
- **Understanding:** you don't truly understand transformers until you've written the backward
  pass by hand.
- **Control:** no dependency hell; the registry, the codec and the kernels live in one tree.

---

## 🔥 The Problem (regenerated 2026-12-29 from current sources)

1. **The lie in the wire.** A format named 2.0 BPW that writes 2.625 poisons every size
   estimate downstream. The engine's answer: the name is the contract (D-03), the
   name-vs-wire gaps were rewired (layout brought down to the name), not renamed. The live
   ladder today is 156 formats in `types.h`, every wire value on the `.0/.25/.50/.75` grid;
   older 69/138-format statements in dated sections of this file describe their eras only.
2. **The silent decode.** Before D-23's fix, all four `.quant` clamp sites used the old
   predicate, so every valid format beyond the old bound silently decoded as `Format::Q_32`
   — 17 valid formats affected at that time. The fix: `format_compat.h` +
   `wire_format_valid()` driven by `kFormatValid` as the single truth, with the regression
   recorded. The lesson is permanent: stale validity predicates corrupt data silently.
3. **The unmeasured claim.** "Negligible" is not a number. The bench-honesty rule (D-14) makes
   every printed number measured, and the audit trail (the quant-wire-path audit's 23/0
   regression at its era) makes every fix carry its regression. Test totals are counted from
   `tests/CMakeLists.txt` on a configured tree (`ctest -N`), never carried in prose.
4. **The unverified backend.** Fifteen GPU target files plus tensor-core's 32 backend
   directories prove reach, not support. The verification matrix records per-host evidence —
   verified rows, host-blocked rows awaiting SDKs or hardware, and incomplete rows — and
   capability reporting fails loud. Any sentence in this README that sounds universal is
   bounded by that matrix.

The quantization reality that motivates the ladder: weights are not uniform. A small fraction
of blocks are salient and need precision; most tolerate aggressive quantization. The ladder
assigns formats per block, and the wire arithmetic proves what each tier costs before an
encoder is written. The same honesty extends upward: looped-model quantization (Track B) has
never been implemented anywhere, sub-2-BPW quality cannot be promised from post-training
quantization alone (hence the native-training direction), and generation-shape programmes
(NCM, DSpine) plus VL-JEPA are recorded research with gated plans — not shipped features.
This paragraph is the problem statement the roadmap answers, item by item, with evidence.

## 🧠 What the engine is

The engine is a C++20 workspace: `include/quant/` (164 header files, 165 entries including the
`detail/` directory), `src/` (17 subsystem directories), `engines/` (inference, quant, and
trainer — the trainer split into dense / MoE / multimodal), `tests/` (registered set defined by
`tests/CMakeLists.txt`; count with `ctest -N` on a configured tree), `bench/` (14 benchmarks),
`inferno/` (5 files: the kernel + training engine), `tools/` (28 files: the CLI).

| Layer | Path | Job |
|---|---|---|
| Public headers | `include/quant/` | the typed API surface (types.h = the 156-format registry) |
| Codec | `src/codec/` | block_codec, quant_format, codebook, scale fitting |
| Kernel | `src/kernel/` | SIMD kernels (txn_delta, attention, matmul) |
| Model | `src/model/` | transformer, kv_cache, attention, delta-net builder (`arch/`, 151 arch files) |
| Inference | `src/inference/` | generator, paging |
| Trainer | `src/trainer/` + `engines/` | dense + MoE + multimodal training |
| Backend | `src/backend/` | GPU compute (D3D12, OpenCL, igpu zero-copy) |
| Adapters | `src/adapters/` | import bridges, qwen35 engine, tools |
| AGI | `src/agi/` | the AGI/continual-learning layer |
| Server | `src/server/` | production_core serving |
| Math | `src/math/` | the math library |
| GLE | `src/gle/` | 2 files, 407 lines (`gle_telemetry.cpp` + `.h`) — audited clean |
| Tokenizer | `src/tokenizer/` | tokenizer (9 files) |
| Multimodal | `src/multimodal/` | encoders (3 files) |
| Common | `src/common/` | shared utilities incl. jinja (27 files + `jinja/` dir) |
| Core | `src/core/` | core/telemetry (13 files) |
| MTMD fusion | `src/fusion_mtmd/` | multimodal runtime glue (25 files + `models/` dir) |
| Model server | `src/model_server/` | model-server generation/serving (57 files) |

The engine is pinned in the superproject at `52f52a5c` (the superproject's recorded submodule
commit, matching this tree's HEAD) and tracks `main`. The
engine does not depend on the launcher to build or to run its tests; the launcher does not
compile the engine; the superproject records the pin that makes a claim reproducible.

## 🔨 The build system

CMake ≥ 3.24, Ninja optional; the documented configuration is clang-cl + Ninja into
`build-norm/` (create it with the commands at the top — it is a build output, not shipped).
The root `CMakeLists.txt` plus the `src/`, `engines/`, and `tests/` CMake files define the
libraries, executables, and registered tests; exact configured target/test totals depend on
configure options and are counted on a configured tree (`ctest --test-dir build-norm -C
Release -N`), never carried in prose. (`test_math` / `test_kernel` guard the kernels after
every wire-side change — run them on your configured tree.)

### The two engine trees

The repo carries two engine trees — the main engine and Inferno:

| Tree | Path | Job |
|---|---|--|
| Main engine | `src/` + `include/` | the live-ladder engine (156 formats per `types.h`): codec, kernels, model, trainer, serving |
| Inferno | `inferno/` | the kernel + training engine (5 files: bench, format info, scheduler `.cpp`/`.h`, training sim) |

Inferno's deep breakdown (T8.1) is queued after T1–T7; security audits 4–10 cover Inferno.

### The executables and libraries

The root `CMakeLists.txt` defines the tool executables and libraries (plus `gen_ladder`, the
`bench/` and Inferno entry points); exact counts depend on configure options — read them from
a configured tree. The tools CLI:

| Tool | Job |
|---|---|
| `quantize.cpp` | quantization entry point |
| `convert.cpp` | HuggingFace → Quant conversion |
| `infer.cpp` | inference entry point |
| `serve.cpp` / `quant_server.cpp` | serving |
| `train.cpp` / `train_64m.cpp` | training entry points |
| `finetune.cpp` | native fine-tuning in Quant format |
| `evaluate.cpp` | evaluation harness |
| `format_list.cpp` | format registry listing |
| `info.cpp` | model/quant file inspector |
| `bench.cpp` / `bench_speed.cpp` | benchmark entry points (D-14) |
| `gle_report.cpp` | GLE reporting |
| `generate_comparison_visuals.cpp` | comparison visuals |
| `probe_mi_extraction.cpp` | MI extraction probe |
| `fusion_imatrix.cpp` | imatrix measurement tool |
| `transformers_cli.cpp` / `transformers_launcher.cpp` / `transformers_tui.cpp` | main CLI, launcher, TUI |
| `model_server_main.cpp` | model-server entry point |
| `*.ps1` (sign, wdac, run_tests) | Windows signing, WDAC policy, test runners |

### The test suite overview

The registered test set (defined by `tests/CMakeLists.txt`) is the conformance surface. The full catalog with per-file line counts is
in the catalogs section; the named gates:

| Test | Guards |
|---|---|
| test_sha256_corrupt | the wire reader regressions (23/0 after audit 1) |
| test_code_gen | the code generator incl. V20 bounds regressions |
| test_gpu_capability | the GPU capability contract (fail-loud) |
| test_format_registry_complete | registry completeness (singles floor; D-20) |
| test_fuzz_codec | codec fuzzing (the claimed+1-byte allowance — D-20) |
| test_quant_mix | per-block format allocation + rate-distortion proofs |
| test_protected | softmax parity etc. — the conformance surface |
| test_kv_cache_quant4 | the real tested Q4KV cache |

## 📦 Native `.quant` format (primary) — third-party formats deprecated

Fusion's native primary model format is **`.quant`** (QUA1
container). Third-party format support (GGUF wire types,
GPTQ/AWQ/NF4/FP8/EXL3 adapters, tensor-core wire types as a file
format) is **deprecated as the primary path**: adapters remain
temporarily for compatibility (removal "later", no date), GGUF
writers are bridge-only, and **new work must target `.quant`**.
The universal adapter contract and per-class routing table
(QMN1 / QW01 wire / FQM1 envelope / MTMDQ1 / HQNT1) are documented
in `docs/quant-formats-and-quality/quant-native-format.md`; the ONE core entry surface is
`classify_quant_file` / `load_quant_universal` /
`make_arch_model_from_quant_universal` in
`include/quant/quant_arch_load.h`.

## 📐 The dtype contract

Every tensor knows its dtype at every stage. The contract:

- Storage dtypes: FP32 (reference), FP16, BF16, INT8, INT4, and the Quant block formats.
- Compute dtype: FP32 accumulate everywhere; the Quant path gathers + FMAs in FP32.
- The wire formats are storage-side only; compute never narrows silently.
- `test_simd_math` asserts SIMD parity with the scalar reference; `test_kernel` guards the
  kernels; `test_gradient_check` guards numerical gradients.

### Two counts that must never be confused

| Count | Value | Source |
|---|---|---|
| id space | `FORMAT_ID_SLOTS = 195` | `types.h` |
| live formats | `FORMAT_COUNT = 156` | `types.h` |

195 slots, 156 live: the remaining ids are retired holes (see the ladder section) remapped by
`legacy_format_id_remap()` with one log line per file (D-08). A renumber would silently
reinterpret old checkpoints; the id space stays frozen.

## 🧾 The format registry

`include/quant/types.h` carries the registry: the enum, `kFormatValid[195]` marking exactly 156
ids live, `format_bpw()` reporting the true wire BPW per format (the wire-truth function —
audit 0 violations), and the parse helpers. `format_compat.h` adds `wire_format_valid()` +
`legacy_format_id_remap()` as the single truth for persistence (D-08/D-23).

### The base-10 formats (the L tier of each family)

| Format | BPW | bytes/block (256 weights) | Layout |
|---|---|---|---|
| `Q_1` | 1.00 | 32 | FP16 scale + 240 sign/2-bit-slot-packed signs |
| `Q_2` | 2.00 | 64 | FP16 scale + lattice 2-bit |
| `Q_3` | 3.00 | 96 | FP16 scale + codebook 3-bit |
| `Q_4` | 4.00 | 128 | FP16 scale + lattice 4-bit |
| `Q_6` | 6.00 | 192 | FP16 scale + codebook 6-bit |
| `Q_8` | 8.00 | 256 | FP16 scale + comp8 8-bit |
| `Q_12` | 12.00 | 384 | FP16 scale + 12-bit |
| `Q_16` | 16.00 | 512 | FP16 scale + 16-bit |
| `Q_24` | 24.00 | 768 | FP16 scale + 24-bit |
| `Q_32` | 32.00 | 1024 | FP32 passthrough |

### The M/H tier arithmetic

Tier wire (L2 landing, D-32 — superseding the earlier multiplicative-gain sketch): each upper
tier appends a refinement region of signed per-span DC corrections over the base payload —
+8 bytes per 256-weight block at +0.25 BPW (`K_L`), +16 bytes at +0.50 (`K_M`). Plain spans are
8 weights; GRP spans are 32 weights, and the wider tier picks its field width adaptively so
span coverage never regresses below the tier under it. The full wire contract, the rejected
gain sketch, and the b = 24 float-floor allowance are recorded in
`docs/quant-formats-and-quality/ladder-contract-detail.md`.

## 🧱 The block codec

`block_codec.cpp` is the codec heart: the per-family encoders, the shared scale-fitter, the
budget guards. The known traps (D-20): `test_block_codec.cpp` actually tests GEMM kernels (the
mis-named test), and the fuzz allowance allows claimed+1 byte (S3 kills the allowance). The
budget-guard pattern of `quant_grp16:879-884` is the real budget test — never the
`has_d = (n >= 8)` non-test that caused the quant_6k overrun.

### Scale fitting (D-12)

`fit_scale_true_mse` (block_codec.cpp:632-695): LS seed → 9-point grid → 12-iteration
golden-section refinement → FP16 snap ±6 neighborhood sweep. Q_12's old 3-iteration LS seed
measured 46 dB while K_H's 24 iterations reach ~59 dB; the acceptance gate is `Q_12 ≥` old K_H
within margin and the `Q_G_12 < Q_G_8` inversion gone.

## ⚙️ The quantization engines

| Engine | Path | Job |
|---|---|---|
| INT path | `src/codec/` | the integer formats (lattice, codebook, comp8, slot-sign) |
| FP path | `src/codec/` | the floating formats (Q_16/Q_24 tiers, FP8-style variants) |
| FormatPlanner | `format_planner.h` | per-block format allocation (the mixed-format allocator) |
| STE quantizer | `ste_quantizer.h` | the trainable codebook path (straight-through estimator) |
| QAT | `qat.h` | quantization-aware training |
| Native quant | `native_quant_moe.h` | the NativeFormat trainer id-space (D-20: separate, documented) |
| GGUF bridge | `adapters/` | import honesty: silent zero-fill raised to loud-fail (D-20) |

The engines are the quantization-aware training and post-training paths. The FormatPlanner
analyzes a model with calibration data and allocates formats per block to hit a target BPW;
the STE quantizer makes codebooks trainable; QAT trains in-format; the native trainer keeps
its separate id-space documented.

## 🪜 The ladder

The live ladder contract (156 formats per `types.h` today; the detailed record is
`docs/quant-formats-and-quality/ladder-contract-detail.md` — census, Gate-Lift lifecycle, era map — and this section carries it at README depth. Historical 69/138-format states are era records inside this document).

### Rules the ladder encodes

1. **Family pattern (live suffix alphabet):** base (`_0`, written as the plain name) at exact
   `.00`; `K_L` = B + 0.25, `K_M` = B + 0.50, `K_H` = B + 0.75 (the `K_H` tier is LOCKED,
   Gate-Lift) — genuinely different codecs (the old L≡M≡H lie ends).
2. **Q_1 family:** base = `Q_1` = binary slot-sign, exact 1.00; `Q_1_K_L` = 1.25; `Q_1_K_M` =
   pure ternary, exact 1.50 (ternary's only home; the 69-era name for this wire was
   `Q_1_K_H`, renamed by the suffix shift — live `Q_1_K_H` is 1.75 LOCKED).
3. **GRP base rewire down to name:** 2.625→2.00, 3.5→3.0, 4.5→4.0, 6.5625→6.0, 8.5→8.0,
   12.5→12.0, 16.5→16.0, 24.5→24.0.
4. **Every tier takes its name-plus-delta, no family exempt:** `Q_16_K_M` wires 16.50 and
   `Q_24_K_M` wires 24.50. (The 69-era draft claim that these tiers kept 16.0/24.0 wire was
   corrected in the ladder record itself; the between-pair holes in the plain/GRP ranges are
   the retired `K_L`-era ids.)
5. **Half formats fold (landed):** the 18 half ids retired; their wire spaces landed in the
   upper tiers at the same BPW; negative-gap names (`Q_2_5`, `Q_6_5`, `Q_G_2_5`, `Q_G_6_5`)
   retired without rewire.
6. **MX quarantine, precisely:** the original 14 MX ids (91–104, now `*_K_M` names) keep their
   ids and are the exact D-13 quarantined set. 72 MX-named ids exist today; later rows are
   LOCKED under Gate-Lift, not D-13-quarantined. `Q_G_MX_3_K_M` was rewired 3.78125 → 3.50.
7. **Q_32 float ceiling:** no tiers — lossless is lossless.
8. **ID strategy:** keep surviving ids in place, retire the rest, no renumber (D-08).

### The GRP rewire map

| Format | wire BPW (pre-overhaul) | target | Layout change |
|---|---|---|---|
| `Q_G_2` | 2.625 | **2.00** | cut pad + budget literal (`:2596`, `:3044`, `:865`) |
| `Q_G_3` | 3.500 | **3.00** | same pattern |
| `Q_G_4` | 4.500 | **4.00** | same pattern |
| `Q_G_6` | 6.5625 | **6.00** | the quant_6k path (`:1149`) |
| `Q_G_8` | 8.500 | **8.00** | same pattern incl. stale `8.0f` at `:2833` |
| `Q_G_12` | 12.500 | **12.00** | same, pad `:2865-2866` |
| `Q_G_16` | 16.500 | **16.00** | grp16 sizing table `:865` |
| `Q_G_24` | 24.500 | **24.00** | same pattern |

### The retire list (69-era record: 36 id holes then; live unnamed holes are 39 — see the detail page)

| Range | Old family | Reason |
|---|---|---|
| 10, 13, 16, 19, 22, 25, 28, 31, 34 | plain `Q_B_K_L` | L tier lives in the base id |
| 46, 49, 52, 55, 58, 61, 64, 67, 70 | `Q_G_B_K_L` | same |
| 73–81 | plain halves `Q_B_5` | folded into `Q_B_K_H` tiers |
| 82–90 | GRP halves `Q_G_B_5` | folded into `Q_G_B_K_H` tiers |

### Family notes

- **Q_1 family:** base = binary slot-sign, exact 1.00; `K_L` = 1.25; `K_M` = pure ternary 1.50.
- **GRP bases:** `Q_G_x` at `B.00` is the plain base layout under a GRP name (D-22a budget
  proof — the mathematics section carries it); genuine grouping lives in the upper tiers.
- **MX:** the original 14 ids (91–104) are D-13-quarantined; 72 MX-named ids exist today, later
  rows LOCKED; `Q_G_MX_3_K_M` rewired 3.78125 → 3.50.
- **Q_32:** float ceiling, no tiers.
- **ID strategy:** ids kept, retired holes remapped, no renumber (D-08). Full census, era map,
  and Gate-Lift lifecycle: `docs/quant-formats-and-quality/ladder-contract-detail.md`.

## 🧮 The mathematics

### The 256-weight budget proof (D-22a)

**Statement.** A format whose name says `B` bits per weight has a total budget of `256·B` bits
for a 256-weight block. The level payload alone is `256·B` bits, so a grouped layout at exactly
`B.00` cannot carry per-group state at `B.00`.

**Proof.** The block budget is `256·B` bits. At name `B.00` the wire must be `256·B` bits
total. If levels consume all `256·B` bits, the remaining state budget is `0` bits; any
per-group scale requires > 0 bits — contradiction. So a GRP base at `B.00` IS the plain base
layout under a GRP name. If levels drop to `B−1` bits, the freed state budget is `256` bits =
1.00 BPW of state, worse than the plain format at every high-BPW family. ∎

**Consequences.** The GRP base encoder is cut down to the plain-base layout; genuine grouping
lives in the tiers (`Q_G_x_K_M` at `B.25`, `Q_G_x_K_H` at `B.50`). `Q_G_x` at `B.00` is
byte-identical in layout to `Q_x` — documented as a naming/API alias, never claimed as a
distinct codec.

### Ternary packing (the counting argument)

`Q_1_K_H` at exact 1.50 BPW: 256 × 1.5 bits = 384 bits = 48 bytes per block. A ternary value
carries log₂3 ≈ 1.585 bits of information; 1.5 < 1.585, so a straight packing does not fit
information-theoretically. The layout closes the gap through the zero: the implicit zero class
consumes no wire bits, base-3 digit packing spends `⌈256·log₂3⌉ ≈ 406 bits`, and the remainder
lands in the FP16 scale + implicit-zero slots — 48 bytes exact, verified by gate V22.

### Scale fitting math (D-12)

Golden-section search on a unimodal MSE curve: the interval shrinks by φ ≈ 0.618 per
iteration, so 12 iterations reduce the bracket to 0.618¹² ≈ 0.0045 of the original — enough to
resolve the scale to FP16 resolution. The FP16 snap ±6 sweep then repairs the quantized-scale
error after the continuous fit. The old Q_12 3-iteration LS seed measured 46 dB vs K_H's 24
iterations at ~59 dB — the acceptance gate closes the gap.

### The MX shared-exponent contract

MX formats: a per-block shared exponent `X` with narrow FP/INT element types (2310.10537).
The 14 MX ids keep, quarantine-marked (D-13): the 2-iteration-LS tier allocator measures
−21..−37 dB vs industrial references at the same BPW. Wire/persistence contracts hold; the
allocator rework is a later, separate effort.

### GPTQ on looped models (Track B mathematics)

One-step GPTQ builds its Hessian from step-0 activations only — calibration blindness: the
input directions used later in the recurrence are nearly unweighted in the Hessian, and
one-step GPTQ measures worse than RTN on 5 of 9 looped checkpoints (2609.30820). Accumulating
the Hessian across recurrence steps wins on 9/9 and recovers bf16-level accuracy on
Huginn-3.5B. Track B must (a) protect the loop-entry adapter (feedback exposure) and
(b) accumulate calibration statistics across the recurrence.

## 🔬 Research foundation

### The six live-verified papers

| Paper | Verified claim |
|---|---|
| **NCM** (2610.14162) | multiscale residual VQ-VAE + level-parallel generation; LM1B 21× / OWT 10× / XSum 31× faster; Sudoku beats AR + diffusion |
| **LoopQ** (2605.16343) | 3 degradation sources (role shift, state reuse, recursive error accumulation); W4A4: 67.8% accuracy + 75.2% perplexity improvement vs static PTQ |
| **LoopQuant** (2610.16368) | CLDC + ILPA + LCTC; Ouro-2.6B W4A4 > all W4A8; −65.3% memory; +3.4% storage; 1.7× decode |
| **Feedback exposure** (2609.30820) | the non-residual loop-entry adapter fails first; one-step GPTQ < RTN on 5/9; Hessian accumulation wins 9/9 |
| **MX formats** (2310.10537) | per-block shared exponent + narrow FP/INT; first sub-8-bit W/A/G training |
| **DeltaNet** (2406.06484) | delta rule + Householder algorithm; 1.3B/100B beats Mamba and GLA |

### The Track B thesis

Track A is a wire contract for a dense model; Track B's published numbers sit near 4 BPW.
**The gap neither track closes is 1.5 BPW on a looped model** — the project's intersection
thesis. The two verified failure modes (feedback exposure, calibration blindness) are the two
obligations a Track-B design must satisfy. The master plan's reminder (D-27): FP and INT
families both in scope; Loop Quantization has never been implemented anywhere.

## 🖥️ The backends

| Backend | Path | State |
|---|---|---|
| D3D12 | `src/backend/gpu_compute.cpp` | PSO cache under mutex; DirectX path |
| OpenCL | `src/backend/gpu_compute_opencl.cpp` | reworked backend (152-line change, D-07-documented) |
| igpu zero-copy | `src/backend/igpu_zero_copy.cpp` | the 5th attention site KAT entry (T3.3 verified) |
| + ~15 primitive-only backends | `include/quant/gpu_compute_*.h` | documented exception (D-07): exist, unavailable, kept accurate |

The GPU capability contract: `test_gpu_capability` asserts the G-2 fail-loud contract — a
backend that cannot deliver reports loud, never silent fallback. The KAT inventory (§2.1b.1)
names the 5th attention implementation in `src/backend/`: 4 fused + 1 composed + 15
primitive-only.

## 🧠 The model layer

| Component | Path | Job |
|---|---|---|
| transformer.cpp | `src/model/` | the transformer stack |
| attention | `src/model/` | softmax attention + the delta-attention line |
| additive_delta_attention | `src/model/` | the Cender line: state ← decay·state + k⊗err |
| kv_cache / kv_cache_quant4 | `src/model/` | KV caching; the tested Q4KV quantized cache |
| tensor / tensor_view | `include/quant/` | the tensor core + views |
| flash_attention | `include/quant/` | fused attention |
| hybrid_* | `include/quant/` | hybrid model/scheduler/moe/expert paths |

### Attention and the KV cache

Attention is where quality lives or dies under quantization: the attention projections are the
conformance surface (`test_quant_mix.cpp:430, 559-562` — the attention-projection parameter
enumeration), and the GPU KAT inventory names the 5th attention site in `src/backend/`. The
delta-attention line (additive_delta_attention) is the Cender design theorem's subject — the
recurrent state replaces the growing KV cache (the theorems section carries the proofs).

`kv_cache.cpp` had a mutex race (HIGH, A-cluster); `kv_cache_quant4.cpp` is the real tested
Q4KV cache (420 lines). Paging (`inference_paging.cpp:263` pool-size-wrap HIGH) and the
generator's empty-prompt underflow (`generator.cpp:242` HIGH) sit in the A-cluster — open
until fixed with regressions.

## 🧩 The subsystems

| Subsystem | Path | Job |
|---|---|---|
| Inference | `src/inference/` | generator, paging |
| Trainer | `src/trainer/` + `engines/` | dense + MoE + multimodal |
| Code generator | `src/*/code_gen.cpp` | JIT-emitted C++ kernels; the V20 bounds class |
| MoE | `src/*/moe_*` | routers, expert parallel, aux losses, moe_pipeline |
| Multimodal | `src/multimodal/` | vision/audio/video/cross-modal encoders |
| AGI layer | `src/agi/` | flywheel, safety interlocks, continual learning |
| Telemetry | `src/core/telemetry.cpp` | metrics; V28's site (hardcoded 0.001f loss — HIGH) |
| Production | `src/server/production_core.cpp:162` | serve-time attention shape (V29's site) |
| Tokenizer | `src/tokenizer/` | BPE tokenizer; the vs/len validation HIGH defect |
| Distributed | `include/quant/` | ddp, fsdp, tensor_parallelism, zero_offload/zero_optimizer |
| Optimizer | `include/quant/` | optimizer, scheduler, reward, rollout_worker, grpo |
| Math | `src/math/` | math, math_avx512, math_tiled |
| GLE | `src/gle/` | 2 files, 406 lines — audited clean |
| Native weight | `include/quant/native_weight.h` | the NativeFormat trainer id-space (D-20) |

## 🛡️ Security audits

Ten audits planned; audit 1 done. An audit produces a finding, a severity, a fix and a
regression test; a finding that cannot be reproduced is recorded as unreproduced.

| Audit | Scope | State |
|---|---|---|
| 1/10 | quant wire path | **DONE** — truncated-header overread, writer assert-validity, MoE label bug; 23/0 |
| 2/10 | MX quarantine enforcement | open (T5.3) |
| 3/10 | generation paths (V20 class) | open (T6.4) |
| 4–10 | Inferno memory safety, dead code, bench honesty, import paths, install-test header, label reads | open (T8.2) |

Audit 1's fixes (2026-11-13): per-magic size gates 30/23 + header-bounds guard in
`QuantIDXReader`; `write_block` + `write_format_table` throw on invalid/retired ids; the MoE
format-table label bug (`moe_model.cpp:414` → Q_32). The SolIDX 6-vs-7 memcmp was
correct at the time; D-30 retired SolIDX from the wire path entirely.

## 🛣️ Roadmap

1. **Operation Clean L-series** — the ladder implementation (L1 done: FORMAT_COUNT 105→69; L4
   = format_compat.h + wire_format_valid, done per T3.5's writer fix; L5 rewrites the
   industry bench; L7 = docs pass).
2. **T3 remaining** — quality floor rulings + the install_test duplicate-header ruling (T3.4).
3. **T4 Track B** — the loop-aware quantization compute contract (world-first target).
4. **T5 mix quant** — the literature pass + the MX ruling informed by it.
5. **T6/T7** — NCM merger design + EAIN scope.
6. **T8** — the Inferno deep breakdown + audits 4–10.
7. **T9/T15** — dashboard every step; verification throughout.

## ❓ FAQ

**Why 156 formats, and what happened to 69 and 138?**
The live enum says 156 today (`FORMAT_COUNT = 156` in `types.h`, header progression
138 → 153 → 154 → 156). The 69-format state was the D-22-era resolution (69 won over a stale
60 claim, decided with live-enum and wire-table evidence); the 138-format state was the
next era's count. Both are historical states of this same ladder — ids were kept in place,
retired holes remapped, never renumbered — and the §1.0 budget argument survives as design
note D-22a. Always quote the header, never a remembered total.

**Why is the GRP base "fake grouping"?**
It is honest, not fake: at B.00 the budget proof shows zero bits remain for group state, so
`Q_G_x` at B.00 IS the plain base layout — the name is true (name == wire == B.00), documented
as a naming/API alias.

**Why quarantine MX?**
The measurement (−21..−37 dB vs industrial references) says the 2-iteration-LS tier allocator
is the problem, not the family. Fixing it is a separate effort with its own gate.

**What happens to old checkpoints?**
They decode or fail loudly: ids kept in place, 36 holes remapped by
`legacy_format_id_remap()` with one log line per file; the reader accepts both engine magics;
a truncated header fails closed.

**What is the NativeFormat trainer id-space?**
A separate, untouched format id-space documented per D-20 — not merged into the quant ladder
except by alias check; L4 records it explicitly.

**What is feedback exposure?**
The 2609.30820 failure modes: a quantized layer perturbs the recurrent state without an
identity path, and the error feeds back at later steps — the loop-entry adapter fails first.
Track B must protect it.

**What is calibration blindness?**
The second 2609.30820 failure mode: one-step GPTQ builds its Hessian from step-0 activations;
the directions used later in the recurrence are nearly unweighted. Accumulate the Hessian
across recurrence steps — that is Track B's calibration obligation.

**How do I run the tests?**

```powershell
ctest --test-dir build-norm -C Release --output-on-failure
```

## 📖 Glossary

| Term | Meaning |
|---|---|
| BPW | bits per weight — name == wire (D-03) |
| Ladder | the live format ladder (156 formats per `types.h`; ladder record normative) |
| L/M/H | base / +0.25 / +0.50 tier pattern (D-01) |
| GRP | grouped formats; group state lives in M/H tiers (D-22a) |
| MX | microscaling formats — shared-exponent family, quarantined (D-13) |
| Slot-sign | Q_1's binary packing: FP16 scale funds 16 slots, signs 2-per-byte |
| Ternary | −1/0/+1 — Q_1_K_H at exact 1.50 |
| Wire magic | Transformers-FusionIDX (22 B) + TransCenderIDX (15 B) (D-30) |
| SolIDX | model-manifest-only — never an engine identity |
| FormatPlanner | the per-block format allocator |
| STE | straight-through estimator — the trainable codebook path |
| QAT | quantization-aware training |
| KAT | known-answer test |
| V20/V22/V28/V29 | named gates: codegen bounds, ternary wire, telemetry loss, production sweep |
| Feedback exposure | loop-entry adapter PTQ failure (2609.30820) |
| Calibration blindness | step-0 Hessian PTQ failure (2609.30820) |
| Inferno | the kernel + training engine under inferno/ |
| GLE | 2 files, 456 lines — see the ledger for the live count |
| NativeFormat | the separate trainer id-space (D-20) |
| build-norm | the Ninja + clang-cl build dir (60/60 gate) |

## 🧪 Theorems and proofs

Two theorem families anchor the engine: the Cender attention theorems (design theorems for the
constant-memory attention line) and the TransCender wire-identity theorems (the checkpoint
identity contract). A design theorem is not a measured result; the distinction is kept.

### Theorem 1 — Constant memory (Cender)

**Statement.** For any sequence length `n`, Cender state memory `|state| = d²·sizeof(float)`
is constant. Transformers KV memory `|KV| = 2·n·d·sizeof(float)` is linear in `n`.

**Proof.** The Cender recurrence updates a fixed matrix in place:
`state_{t+1} = decay·state_t + k_t ⊗ err_t` where `k_t = W_k·x_t`,
`err_t = v_t − state_t·k_t`, `decay ∈ [0,1]`. No term depends on `n`; the allocation is one
`Tensor{d,d}`, never appended per token. The baseline appends `K_t, V_t` per token, so its
state grows `Θ(n)`. At `d=4096, n=4M`: `|KV| ≈ 2·4M·4096·2 B ≈ 64 GB` (FP16) vs
`|state| = 4096²·4 B ≈ 64 MB` — a ratio of ≈1000×, constant in `n`. ∎

**Verification gate.** `bench_inference` tok/s vs `n` flat for Cender, decreasing for the
baseline; `max RSS` flat within 5% at `n ∈ {4K, 32K, 128K, 1M, 4M}`; no PSNR regression.

### Theorem 2 — No context rot by construction (Cender)

**Statement.** Under Cender, recall accuracy `Acc(pos)` is independent of total length `n` and
needle position `pos`, up to `decay` tuning. Under softmax attention, `Acc(pos)` is U-shaped
and degrades with `n`.

**Proof sketch.**
1. **Softmax dilution lemma.** `softmax(QK^T/√d)` distributes mass with `∑ p_i = 1`. As
   `n→∞`, expected `p_needle → 1/n → 0`; cross-entropy on the middle token scales as
   `−log p_needle ∝ log n`. Middle recall collapses — the context-rot family.
2. **Delta associative lemma.** `state` is an associative memory over key-value bindings via
   the delta rule, with recall error `O(1/d)` independent of `n` (DeltaNet Thm. 3.1,
   arXiv 2406.06484; Titans Lemma 2). Retrieval `y = state·q` is one matrix-vector product —
   no softmax over `n`. Orthogonal page writes add bindings in an orthogonal subspace, so
   interference `⟨old, new⟩ ≈ 0`.
3. **Decay controls forgetting, not dilution.** `decay^t` fades stale state geometrically,
   preserving recent context without mass dilution. Lost-in-the-middle cannot occur because
   there is no positional softmax to starve the middle; `pos` is irrelevant to state lookup.
4. **Construction.** There exists `decay` and `k_orth=true` such that for any `n` up to 1T
   tokens, `Acc_Cender(n, pos) ≥ Acc_Transformer(4K, pos) − ε with `ε→0`. ∎

**Verification gates.** Needle test: 100-page PDF, secret on page 47, positions swept at
0%/25%/50%/75%/100%; Cender flat ≥95% at ~100K tokens with 95% garbage. Context-rot test:
full dump vs the RLM router filter; 70% cost cut, 10× latency target.

### Theorem 3 (bounded reads, fail-closed parsing)

Every `.idx` reader bounds-checks the header against the magic lengths (22 B for
`Transformers-FusionIDX`, 15 B for `TransCenderIDX`) before reading further; a truncated
header fails closed. Proof: the per-magic size gates (30/23) + header-bounds guard, fixed in
audit 1; the regression is `test_sha256_corrupt` (23/0 pass). ∎

### Theorem 4 (three-source identity agreement)

The engine registry, the model manifest and the decision log agree on one identity: the engine
accepts `Transformers-FusionIDX`
(22 B) + legacy `TransCenderIDX` (15 B); `SolIDX` is model-manifest-only. Proof: D-30 states
it, the registry implements it, Test 8 (28 tests, 0 failures) verifies it. ∎

### The GPTQ-on-loops theorem (Track B design obligation)

**Statement.** On a looped model, a PTQ method that calibrates on step-0 activations only is
dominated by Hessian accumulation across recurrence steps.

**Proof sketch.** One-step GPTQ's Hessian `H = E[a₀a₀ᵀ]` weights only the step-0 input
directions. The loop visits directions `a_t` (t > 0) nearly orthogonal to `a₀`; their
quantization error feeds back through the recurrence (feedback exposure). Accumulating
`H = Σ_t E[a_t a_tᵀ]` weights every visited direction; the published result: one-step GPTQ
loses to RTN on 5/9 looped checkpoints while accumulation wins 9/9 (2609.30820). ∎

### Where the theorems came from

The Cender theorems are design theorems grounded in DeltaNet (2406.06484) and Titans
associative recall; the measured bar is the DeepSeek-V4 (MLA) + DeltaNet + Titans reference
set, hashed in the Gauntlet bar freeze. The wire theorems are implementation-verified: the
registry (`include/quant/types.h`), the manifest (`docs/MODEL_MANIFEST.md`) and D-30 are the
three sources. The publication theorem note carries the full text.

## ⚠️ Honest flags

- The ladder is **specified, not fully implemented** — Operation Clean L-series carries the
  state; the MX family is quarantined, not fixed (D-13).
- **17 valid formats silently decoded as Q_32** until D-23's fix — recorded, not buried.
- **1/10 security audits complete.** Audits 2–10 open, each with scope + queue position.
- The A-cluster defects (kv_cache mutex race, paging pool-size wrap, tokenizer vs/len,
  generator empty-prompt underflow, the telemetry 0.001f hardcoded loss) are **open** until
  fixed with regressions.
- Loop Quantization (Track B) **has never been implemented anywhere** — including here.
- The GRP base is a naming/API alias of the plain base — never claimed as a distinct codec.
- The engine tree carries in-flight work: the D-28 rename applied in the working tree but
  deliberately **not committed** to avoid mixing unrelated changes into a naming commit.
- The `test_block_codec.cpp` mis-named test tests GEMM kernels — documented (D-20), pending
  its L1/Z3 correction pass.
- The long-form publication programme is open plan-record work; build artefacts are excluded
  from the documentation sets by ruling, and dated page counts describe their runs only.

## 📚 References

### External references

1. **NCM: Next-Concept Modeling** — arXiv 2610.14162. Coarse-to-fine generation through a
   multiscale residual VQ-VAE and level-parallel generation.
2. **LoopQ: Quantization for Looped Language Models** — arXiv 2605.16343. Loop-aware PTQ:
   activation scaling, cross-loop state alignment, trajectory-aware calibration.
3. **LoopQuant** — arXiv 2610.16368. CLDC + ILPA + LCTC; W4A4 beats W4A8 on Ouro-2.6B.
4. **Quantizing Looped Transformers: Feedback Exposure and Calibration Blindness** — arXiv
   2609.30820. The two failure modes every Track-B design must answer.
5. **Microscaling Data Formats for Deep Learning** — arXiv 2310.10537. The quarantined family.
6. **Parallelizing Linear Transformers with the Delta Rule (DeltaNet)** — arXiv 2406.06484.
   The delta-rule algorithm behind Theorem 2.

### Internal

7. Plan-record ladder contract — live count in `types.h` (156), summarized in
   `../docs/formats-and-ladder/README.md`.
8. Plan-record decision log — the constitution (snapshot headings D-01..D-65; living log extends
   beyond), summarized in `../docs/decisions-and-rules/README.md`.
9. Plan-record review master plan — G-rules, Track B, V-gates (presence-checked per checkout).
10. Plan-record architecture master plan — the long-form plan (presence-checked per checkout).
11. Archived theorem record — the Cender theorems (Gauntlet bar freeze), summarized in
    `../docs/research-and-theorems/README.md`.
12. `docs/codec-and-model/MODEL_MANIFEST.md` — the model manifest (SolIDX's home).
13. `docs/planning-audits-and-history/GOOD_FIRST_ISSUES.md` — the starter-issue list.
14. `transformers/CONTRIBUTING.md` — contribution rules.
15. Fusion superproject README — the cross-repo facts and the decision log.

## 📜 License

The engine carries its own licence file; read it before redistributing. The archive is
reference-only and does not relicense anything. A publication artefact does not change the
licence of the code it describes. When in doubt, ask the maintainer before redistributing.

## 📝 Changelog

<!-- count-refresh: ignore — this historical entry keeps its 2026-12-06 snapshot numbers -->
**2026-12-06 · Counts refreshed (historical).** Headline counts (138 live formats then,
.0/.25/.50/.75 grid, 85 registered tests then) were re-verified against the live tree at that
time; authoring-process notes were removed so the document reads as product documentation for
users and contributors. Superseded by the 2026-12-29 source-of-truth audit (156 formats per
`types.h`; registered set per `tests/CMakeLists.txt`, counted via `ctest -N`).
<!-- count-refresh: end -->

## 🪜 The ladder deep-dive (every format, computed)

Each entry: the format's identity (parsed from LADDER.md's keep-list), its computed wire
arithmetic and its family behavior. The arithmetic is computed from the BPW, not asserted.

### Q_1 (id 0) - base

Wire: **1.00 BPW** exact; 32 bytes per 256-weight block (256 x 1 / 8).
Layout: FP16 scale + 240 sign/2-bit-slot-packed signs.
Tier: Q_1 is the family's L tier - the base id carries the base layout (D-01).
Persistence: Q_1's id 0 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_1's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_1 header fails closed.

### Q_2 (id 1) - base

Wire: **2.00 BPW** exact; 64 bytes per 256-weight block (256 x 2 / 8).
Layout: FP16 scale + lattice 2-bit.
Tier: Q_2 is the family's L tier - the base id carries the base layout (D-01).
Persistence: Q_2's id 1 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_2's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_2 header fails closed.

### Q_3 (id 2) - base

Wire: **3.00 BPW** exact; 96 bytes per 256-weight block (256 x 3 / 8).
Layout: FP16 codebook 3-bit.
Tier: Q_3 is the family's L tier - the base id carries the base layout (D-01).
Persistence: Q_3's id 2 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_3's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_3 header fails closed.

### Q_4 (id 3) - base

Wire: **4.00 BPW** exact; 128 bytes per 256-weight block (256 x 4 / 8).
Layout: FP16 scale + lattice 4-bit.
Tier: Q_4 is the family's L tier - the base id carries the base layout (D-01).
Persistence: Q_4's id 3 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_4's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_4 header fails closed.

### Q_6 (id 4) - base

Wire: **6.00 BPW** exact; 192 bytes per 256-weight block (256 x 6 / 8).
Layout: FP16 scale + codebook 6-bit.
Tier: Q_6 is the family's L tier - the base id carries the base layout (D-01).
Persistence: Q_6's id 4 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_6's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_6 header fails closed.

### Q_8 (id 5) - base

Wire: **8.00 BPW** exact; 256 bytes per 256-weight block (256 x 8 / 8).
Layout: FP16 scale + comp8 8-bit.
Tier: Q_8 is the family's L tier - the base id carries the base layout (D-01).
Persistence: Q_8's id 5 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_8's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_8 header fails closed.

### Q_12 (id 6) - base

Wire: **12.00 BPW** exact; 384 bytes per 256-weight block (256 x 12 / 8).
Layout: FP16 scale + 12-bit.
Tier: Q_12 is the family's L tier - the base id carries the base layout (D-01).
Persistence: Q_12's id 6 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_12's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_12 header fails closed.

### Q_16 (id 7) - base

Wire: **16.00 BPW** exact; 512 bytes per 256-weight block (256 x 16 / 8).
Layout: FP16 scale + 16-bit.
Tier: Q_16 is the family's L tier - the base id carries the base layout (D-01).
Persistence: Q_16's id 7 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_16's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_16 header fails closed.

### Q_24 (id 8) - base

Wire: **24.00 BPW** exact; 768 bytes per 256-weight block (256 x 24 / 8).
Layout: FP16 scale + 24-bit.
Tier: Q_24 is the family's L tier - the base id carries the base layout (D-01).
Persistence: Q_24's id 8 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_24's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_24 header fails closed.

### Q_32 (id 9) - base

Wire: **32.00 BPW** exact; 1024 bytes per 256-weight block (256 x 32 / 8).
Layout: FP32 passthrough (lossless ceiling).
Tier: Q_32 is the family's L tier - the base id carries the base layout (D-01).
Persistence: Q_32's id 9 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_32's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_32 header fails closed.

### Q_1_K_M (id 11) - M/H

Wire: **1.25 BPW** exact; 40 bytes per 256-weight block (256 x 1.25 / 8).
Layout: Q_1_K_M adds 1 refinement byte per 32 weights (4 x 2-bit multipliers).
Tier: Q_1_K_M is the M tier = base + 0.25 exact (D-09); quality strictly between L and H.
Persistence: Q_1_K_M's id 11 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_1_K_M's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_1_K_M header fails closed.

### Q_1_K_H (id 12) - H (ternary)

Wire: **1.50 BPW** exact; 48 bytes per 256-weight block (256 x 1.5 / 8).
Layout: pure ternary: trits base-3 packed + FP16 scale + implicit-zero slots.
Tier: MX for Q_1_K_H - quarantine-marked (D-13); the allocator measures
-21..-37 dB on Q_1_K_H; wire/persistence contracts hold, no dominance claims.
Persistence: Q_1_K_H's id 12 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_1_K_H's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_1_K_H header fails closed.

### Q_G_1 (id 37) - GRP base

Wire: **1.00 BPW** exact; 32 bytes per 256-weight block (256 x 1 / 8).
Layout: Q_G_1 is the plain base layout under a GRP name (D-22a proof).
Tier: GRP base - the plain base layout under a GRP name per the D-22a budget proof;
a naming/API alias, never a distinct codec.
Persistence: Q_G_1's id 37 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_1's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_1 header fails closed.

### Q_G_24 (id 45) - GRP base

Wire: **24.00 BPW** exact; 768 bytes per 256-weight block (256 x 24 / 8).
Layout: Q_G_24 is the plain base layout under a GRP name (D-22a proof).
Tier: GRP base - the plain base layout under a GRP name per the D-22a budget proof;
a naming/API alias, never a distinct codec.
Persistence: Q_G_24's id 45 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_24's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_24 header fails closed.

### Q_G_1_K_M (id 47) - GRP M/H

Wire: **1.25 BPW** exact; 40 bytes per 256-weight block (256 x 1.25 / 8).
Layout: Q_G_1_K_M adds 1 refinement byte per 32 weights (4 x 2-bit multipliers).
Tier: GRP M for Q_G_1_K_M - +8 B of per-16 4-bit group scale codes over the base.
Persistence: Q_G_1_K_M's id 47 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_1_K_M's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_1_K_M header fails closed.

### Q_G_1_K_H (id 48) - GRP M/H

Wire: **1.50 BPW** exact; 48 bytes per 256-weight block (256 x 1.5 / 8).
Layout: Q_G_1_K_H adds 16 B/block - doubled candidate search + wider residual.
Tier: GRP H for Q_G_1_K_H - +16 B of per-16 affine state (4-bit scale + 4-bit offset);
Q_G_1_K_H absorbs the retired half twins at the same BPW.
Persistence: Q_G_1_K_H's id 48 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_1_K_H's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_1_K_H header fails closed.

### Q_G_2_K_M (id 50) - GRP M/H

Wire: **2.25 BPW** exact; 72 bytes per 256-weight block (256 x 2.25 / 8).
Layout: Q_G_2_K_M adds 1 refinement byte per 32 weights (4 x 2-bit multipliers).
Tier: GRP M for Q_G_2_K_M - +8 B of per-16 4-bit group scale codes over the base.
Persistence: Q_G_2_K_M's id 50 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_2_K_M's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_2_K_M header fails closed.

### Q_G_2_K_H (id 51) - GRP M/H

Wire: **2.50 BPW** exact; 80 bytes per 256-weight block (256 x 2.5 / 8).
Layout: Q_G_2_K_H adds 16 B/block - doubled candidate search + wider residual.
Tier: GRP H for Q_G_2_K_H - +16 B of per-16 affine state (4-bit scale + 4-bit offset);
Q_G_2_K_H absorbs the retired half twins at the same BPW.
Persistence: Q_G_2_K_H's id 51 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_2_K_H's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_2_K_H header fails closed.

### Q_G_3_K_M (id 53) - GRP M/H

Wire: **3.25 BPW** exact; 104 bytes per 256-weight block (256 x 3.25 / 8).
Layout: Q_G_3_K_M adds 1 refinement byte per 32 weights (4 x 2-bit multipliers).
Tier: GRP M for Q_G_3_K_M - +8 B of per-16 4-bit group scale codes over the base.
Persistence: Q_G_3_K_M's id 53 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_3_K_M's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_3_K_M header fails closed.

### Q_G_3_K_H (id 54) - GRP M/H

Wire: **3.50 BPW** exact; 112 bytes per 256-weight block (256 x 3.5 / 8).
Layout: Q_G_3_K_H adds 16 B/block - doubled candidate search + wider residual.
Tier: GRP H for Q_G_3_K_H - +16 B of per-16 affine state (4-bit scale + 4-bit offset);
Q_G_3_K_H absorbs the retired half twins at the same BPW.
Persistence: Q_G_3_K_H's id 54 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_3_K_H's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_3_K_H header fails closed.

### Q_G_4_K_M (id 56) - GRP M/H

Wire: **4.25 BPW** exact; 136 bytes per 256-weight block (256 x 4.25 / 8).
Layout: Q_G_4_K_M adds 1 refinement byte per 32 weights (4 x 2-bit multipliers).
Tier: GRP M for Q_G_4_K_M - +8 B of per-16 4-bit group scale codes over the base.
Persistence: Q_G_4_K_M's id 56 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_4_K_M's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_4_K_M header fails closed.

### Q_G_4_K_H (id 57) - GRP M/H

Wire: **4.50 BPW** exact; 144 bytes per 256-weight block (256 x 4.5 / 8).
Layout: Q_G_4_K_H adds 16 B/block - doubled candidate search + wider residual.
Tier: GRP H for Q_G_4_K_H - +16 B of per-16 affine state (4-bit scale + 4-bit offset);
Q_G_4_K_H absorbs the retired half twins at the same BPW.
Persistence: Q_G_4_K_H's id 57 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_4_K_H's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_4_K_H header fails closed.

### Q_G_6_K_M (id 59) - GRP M/H

Wire: **6.25 BPW** exact; 200 bytes per 256-weight block (256 x 6.25 / 8).
Layout: Q_G_6_K_M adds 1 refinement byte per 32 weights (4 x 2-bit multipliers).
Tier: GRP M for Q_G_6_K_M - +8 B of per-16 4-bit group scale codes over the base.
Persistence: Q_G_6_K_M's id 59 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_6_K_M's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_6_K_M header fails closed.

### Q_G_6_K_H (id 60) - GRP M/H

Wire: **6.50 BPW** exact; 208 bytes per 256-weight block (256 x 6.5 / 8).
Layout: Q_G_6_K_H adds 16 B/block - doubled candidate search + wider residual.
Tier: GRP H for Q_G_6_K_H - +16 B of per-16 affine state (4-bit scale + 4-bit offset);
Q_G_6_K_H absorbs the retired half twins at the same BPW.
Persistence: Q_G_6_K_H's id 60 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_6_K_H's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_6_K_H header fails closed.

### Q_G_8_K_M (id 62) - GRP M/H

Wire: **8.25 BPW** exact; 264 bytes per 256-weight block (256 x 8.25 / 8).
Layout: Q_G_8_K_M adds 1 refinement byte per 32 weights (4 x 2-bit multipliers).
Tier: GRP M for Q_G_8_K_M - +8 B of per-16 4-bit group scale codes over the base.
Persistence: Q_G_8_K_M's id 62 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_8_K_M's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_8_K_M header fails closed.

### Q_G_8_K_H (id 63) - GRP M/H

Wire: **8.50 BPW** exact; 272 bytes per 256-weight block (256 x 8.5 / 8).
Layout: Q_G_8_K_H adds 16 B/block - doubled candidate search + wider residual.
Tier: GRP H for Q_G_8_K_H - +16 B of per-16 affine state (4-bit scale + 4-bit offset);
Q_G_8_K_H absorbs the retired half twins at the same BPW.
Persistence: Q_G_8_K_H's id 63 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_8_K_H's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_8_K_H header fails closed.

### Q_G_12_K_M (id 65) - GRP M/H

Wire: **12.25 BPW** exact; 392 bytes per 256-weight block (256 x 12.25 / 8).
Layout: Q_G_12_K_M adds 1 refinement byte per 32 weights (4 x 2-bit multipliers).
Tier: GRP M for Q_G_12_K_M - +8 B of per-16 4-bit group scale codes over the base.
Persistence: Q_G_12_K_M's id 65 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_12_K_M's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_12_K_M header fails closed.

### Q_G_12_K_H (id 66) - GRP M/H

Wire: **12.50 BPW** exact; 400 bytes per 256-weight block (256 x 12.5 / 8).
Layout: Q_G_12_K_H adds 16 B/block - doubled candidate search + wider residual.
Tier: GRP H for Q_G_12_K_H - +16 B of per-16 affine state (4-bit scale + 4-bit offset);
Q_G_12_K_H absorbs the retired half twins at the same BPW.
Persistence: Q_G_12_K_H's id 66 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_12_K_H's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_12_K_H header fails closed.

### Q_G_16_K_M (id 68) - GRP M/H

Wire: **16.25 BPW** exact; 520 bytes per 256-weight block (256 x 16.25 / 8).
Layout: Q_G_16_K_M adds 1 refinement byte per 32 weights (4 x 2-bit multipliers).
Tier: GRP M for Q_G_16_K_M - +8 B of per-16 4-bit group scale codes over the base.
Persistence: Q_G_16_K_M's id 68 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_16_K_M's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_16_K_M header fails closed.

### Q_G_16_K_H (id 69) - GRP M/H

Wire: **16.50 BPW** exact; 528 bytes per 256-weight block (256 x 16.5 / 8).
Layout: Q_G_16_K_H adds 16 B/block - doubled candidate search + wider residual.
Tier: GRP H for Q_G_16_K_H - +16 B of per-16 affine state (4-bit scale + 4-bit offset);
Q_G_16_K_H absorbs the retired half twins at the same BPW.
Persistence: Q_G_16_K_H's id 69 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_16_K_H's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_16_K_H header fails closed.

### Q_G_24_K_M (id 71) - GRP M/H

Wire: **24.25 BPW** exact; 776 bytes per 256-weight block (256 x 24.25 / 8).
Layout: Q_G_24_K_M adds 1 refinement byte per 32 weights (4 x 2-bit multipliers).
Tier: GRP M for Q_G_24_K_M - +8 B of per-16 4-bit group scale codes over the base.
Persistence: Q_G_24_K_M's id 71 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_24_K_M's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_24_K_M header fails closed.

### Q_G_24_K_H (id 72) - GRP M/H

Wire: **24.50 BPW** exact; 784 bytes per 256-weight block (256 x 24.5 / 8).
Layout: Q_G_24_K_H adds 16 B/block - doubled candidate search + wider residual.
Tier: GRP H for Q_G_24_K_H - +16 B of per-16 affine state (4-bit scale + 4-bit offset);
Q_G_24_K_H absorbs the retired half twins at the same BPW.
Persistence: Q_G_24_K_H's id 72 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_24_K_H's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_24_K_H header fails closed.

### Q_MX_3_5 (id 91) - MX

Wire: **3.50 BPW** exact; 112 bytes per 256-weight block (256 x 3.5 / 8).
Layout: per-block shared exponent + narrow element types (quarantined allocator).
Tier: MX for Q_MX_3_5 - quarantine-marked (D-13); the allocator measures
-21..-37 dB on Q_MX_3_5; wire/persistence contracts hold, no dominance claims.
Persistence: Q_MX_3_5's id 91 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_MX_3_5's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_MX_3_5 header fails closed.

### Q_MX_4_5 (id 92) - MX

Wire: **4.50 BPW** exact; 144 bytes per 256-weight block (256 x 4.5 / 8).
Layout: per-block shared exponent + narrow element types (quarantined allocator).
Tier: MX for Q_MX_4_5 - quarantine-marked (D-13); the allocator measures
-21..-37 dB on Q_MX_4_5; wire/persistence contracts hold, no dominance claims.
Persistence: Q_MX_4_5's id 92 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_MX_4_5's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_MX_4_5 header fails closed.

### Q_MX_6_5 (id 93) - MX

Wire: **6.50 BPW** exact; 208 bytes per 256-weight block (256 x 6.5 / 8).
Layout: per-block shared exponent + narrow element types (quarantined allocator).
Tier: MX for Q_MX_6_5 - quarantine-marked (D-13); the allocator measures
-21..-37 dB on Q_MX_6_5; wire/persistence contracts hold, no dominance claims.
Persistence: Q_MX_6_5's id 93 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_MX_6_5's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_MX_6_5 header fails closed.

### Q_MX_8_5 (id 94) - MX

Wire: **8.50 BPW** exact; 272 bytes per 256-weight block (256 x 8.5 / 8).
Layout: per-block shared exponent + narrow element types (quarantined allocator).
Tier: MX for Q_MX_8_5 - quarantine-marked (D-13); the allocator measures
-21..-37 dB on Q_MX_8_5; wire/persistence contracts hold, no dominance claims.
Persistence: Q_MX_8_5's id 94 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_MX_8_5's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_MX_8_5 header fails closed.

### Q_MX_12_5 (id 95) - MX

Wire: **12.50 BPW** exact; 400 bytes per 256-weight block (256 x 12.5 / 8).
Layout: per-block shared exponent + narrow element types (quarantined allocator).
Tier: MX for Q_MX_12_5 - quarantine-marked (D-13); the allocator measures
-21..-37 dB on Q_MX_12_5; wire/persistence contracts hold, no dominance claims.
Persistence: Q_MX_12_5's id 95 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_MX_12_5's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_MX_12_5 header fails closed.

### Q_MX_16_5 (id 96) - MX

Wire: **16.50 BPW** exact; 528 bytes per 256-weight block (256 x 16.5 / 8).
Layout: per-block shared exponent + narrow element types (quarantined allocator).
Tier: MX for Q_MX_16_5 - quarantine-marked (D-13); the allocator measures
-21..-37 dB on Q_MX_16_5; wire/persistence contracts hold, no dominance claims.
Persistence: Q_MX_16_5's id 96 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_MX_16_5's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_MX_16_5 header fails closed.

### Q_MX_24_5 (id 97) - MX

Wire: **24.50 BPW** exact; 784 bytes per 256-weight block (256 x 24.5 / 8).
Layout: per-block shared exponent + narrow element types (quarantined allocator).
Tier: MX for Q_MX_24_5 - quarantine-marked (D-13); the allocator measures
-21..-37 dB on Q_MX_24_5; wire/persistence contracts hold, no dominance claims.
Persistence: Q_MX_24_5's id 97 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_MX_24_5's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_MX_24_5 header fails closed.

### Q_G_MX_4_5 (id 99) - GRP MX

Wire: **4.50 BPW** exact; 144 bytes per 256-weight block (256 x 4.5 / 8).
Layout: Q_G_MX_4_5 is the plain base layout under a GRP name (D-22a proof).
Tier: MX for Q_G_MX_4_5 - quarantine-marked (D-13); the allocator measures
-21..-37 dB on Q_G_MX_4_5; wire/persistence contracts hold, no dominance claims.
Persistence: Q_G_MX_4_5's id 99 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_MX_4_5's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_MX_4_5 header fails closed.

### Q_G_MX_6_5 (id 100) - GRP MX

Wire: **6.50 BPW** exact; 208 bytes per 256-weight block (256 x 6.5 / 8).
Layout: Q_G_MX_6_5 is the plain base layout under a GRP name (D-22a proof).
Tier: MX for Q_G_MX_6_5 - quarantine-marked (D-13); the allocator measures
-21..-37 dB on Q_G_MX_6_5; wire/persistence contracts hold, no dominance claims.
Persistence: Q_G_MX_6_5's id 100 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_MX_6_5's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_MX_6_5 header fails closed.

### Q_G_MX_8_5 (id 101) - GRP MX

Wire: **8.50 BPW** exact; 272 bytes per 256-weight block (256 x 8.5 / 8).
Layout: Q_G_MX_8_5 is the plain base layout under a GRP name (D-22a proof).
Tier: MX for Q_G_MX_8_5 - quarantine-marked (D-13); the allocator measures
-21..-37 dB on Q_G_MX_8_5; wire/persistence contracts hold, no dominance claims.
Persistence: Q_G_MX_8_5's id 101 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_MX_8_5's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_MX_8_5 header fails closed.

### Q_G_MX_12_5 (id 102) - GRP MX

Wire: **12.50 BPW** exact; 400 bytes per 256-weight block (256 x 12.5 / 8).
Layout: Q_G_MX_12_5 is the plain base layout under a GRP name (D-22a proof).
Tier: MX for Q_G_MX_12_5 - quarantine-marked (D-13); the allocator measures
-21..-37 dB on Q_G_MX_12_5; wire/persistence contracts hold, no dominance claims.
Persistence: Q_G_MX_12_5's id 102 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_MX_12_5's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_MX_12_5 header fails closed.

### Q_G_MX_16_5 (id 103) - GRP MX

Wire: **16.50 BPW** exact; 528 bytes per 256-weight block (256 x 16.5 / 8).
Layout: Q_G_MX_16_5 is the plain base layout under a GRP name (D-22a proof).
Tier: MX for Q_G_MX_16_5 - quarantine-marked (D-13); the allocator measures
-21..-37 dB on Q_G_MX_16_5; wire/persistence contracts hold, no dominance claims.
Persistence: Q_G_MX_16_5's id 103 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_MX_16_5's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_MX_16_5 header fails closed.

### Q_G_MX_24_5 (id 104) - GRP MX

Wire: **24.50 BPW** exact; 784 bytes per 256-weight block (256 x 24.5 / 8).
Layout: Q_G_MX_24_5 is the plain base layout under a GRP name (D-22a proof).
Tier: MX for Q_G_MX_24_5 - quarantine-marked (D-13); the allocator measures
-21..-37 dB on Q_G_MX_24_5; wire/persistence contracts hold, no dominance claims.
Persistence: Q_G_MX_24_5's id 104 is kept in place; retired ids remap via legacy_format_id_remap() (D-08);
Q_G_MX_24_5's writer asserts validity before write; its reader gates are per-magic (30/23) plus
a truncated Q_G_MX_24_5 header fails closed.


## 📜 Source & document appendix

The engine's load-bearing sources and governing documents, verbatim (bounded fences).
The reader diffs them against the working tree; the gates re-check the registry facts.


## Why this file exists

Two different identities were conflated during the 2026-11-12 rename wave:

- **Engine wire identity** — the `.idx` integrity index. It belongs to the engine, so its magic
  is `Transformers-FusionIDX` (current, 22 bytes) with `TransCenderIDX` as the accepted legacy
  alias (15 bytes, "formerly known as").
- **Model identity** — the artifact being trained or fine-tuned. The ruler model is
  `sol-4-flash` ("Sol 4 Flash"). A model name is not an engine name.

`SolIDX` is therefore **not** an engine `.idx` magic. It is reserved for a model manifest: a
small envelope that describes a packaged Sol model and its tensor inventory. The engine's
`QuantIDXReader` must reject `SolIDX` (regression: `tests/test_sha256_corrupt.cpp`, Test 8).

## Legacy names

`InNova` and `InNovaIDX` are **legacy names** from the pre-2026-11-12 project era:

- `InNova` was the model family that became `Sol`; the trained ruler model is now `sol-4-flash`
  ("Sol 4 Flash").
- `InNovaIDX` was the old wire magic. It became `SolIDX` during the 2026-11-12 rename wave, and
  D-30 retired the wire-magic half: `InNovaIDX` is rejected by the engine `.idx` reader and is
  never a current identifier.

Neither name is current. They are kept here only so that historical documents and old files can
be identified without ambiguity.

## Wire layout

All integers are little-endian.

| Offset | Size | Field | Value |
|---|---|---|---|
| 0 | 7 | `magic` | ASCII `SolIDX` followed by one NUL byte (`53 6F 6C 49 44 58 00`) |
| 7 | 4 | `version` | Manifest envelope version; `1` for this specification |
| 11 | 8 | `json_length` | Byte length of the UTF-8 JSON body |
| 19 | `json_length` | `body` | UTF-8 JSON object, no trailing NUL |

Minimum valid file: 19 bytes with an empty body is **not** valid; `json_length` must be at
least 2 (`{}`) and at most 16 MiB. A reader must validate `json_length` against the actual file
size before allocating or parsing.

## JSON body (version 1)

```json
{
  "model_id": "sol-4-flash",
  "display_name": "Sol 4 Flash",
  "manifest_version": 1,
  "created_utc": "2026-11-13T00:00:00Z",
  "engine": {
    "name": "Transformers-Fusion",
    "min_version": "0.1.0"
  },
  "tensors": [
    {
      "name": "model.layers.0.self_attn.q_proj.weight",
      "format": "Q_4",
      "bytes": 123456,
      "sha256": "64 lowercase hex characters"
    }
  ]
}
```

Required fields:

- `model_id` — must match `^sol-[a-z0-9][a-z0-9.-]*$`; the current ruler model is
  `sol-4-flash`.
- `display_name` — human-readable name, `Sol 4 Flash` for the current model.
- `manifest_version` — `1`.
- `tensors` — array of objects, each with a unique `name`, a registered format id in `format`,
  a non-negative `bytes` count and a 64-character lowercase `sha256`.

Optional fields: `created_utc`, `engine`, and any namespaced extension object. Unknown fields
must be ignored by a version-1 reader.

## Compatibility rules

1. `SolIDX` identifies a **model manifest**, never an engine `.idx` file.
2. The engine `.idx` reader accepts only `Transformers-FusionIDX` and `TransCenderIDX`.
3. A model manifest references engine tensor files by name and hash; it does not embed engine
   blocks and does not change the `.idx` layout.
4. The model id and the engine name are independent: renaming a model must not rename an engine
   wire magic, and renaming the engine must not rename a model.
5. The first consumer must add a writer, a reader and a regression test before this status
   changes from **reserved** to **implemented**.

## Current implementation state

| Piece | State |
|---|---|
| Specification | this document |
| Engine `.idx` acceptance | rejected by design; Test 8 asserts the rejection |
| Model-manifest writer | not implemented — no consumer exists |
| Model-manifest reader | not implemented — no consumer exists |
| JSON schema | not added; the field table above is normative until a consumer lands |

No dead-code stub is added for an unused format. The format is documented so that the eventual
consumer has one authoritative definition.
```


### The ladder contract — plan-record ladder contract (237 lines at snapshot time; live count in `types.h`)

```
# Operation Clean — Target Format Ladder

> The complete post-overhaul ladder: 69 formats, every name == nominal == wire BPW,
> every wire BPW on the .0 / .25 / .50 grid. This table is the contract that L1–L7
> implement and T1 pins. Derived from the verified plan
> (`.claude/plans/cuddly-yawning-lamport.md`, rewiring table) and the live enum
> (`transformers/include/quant/types.h:22-104`).

## Rules the ladder encodes


> ---
> **OPERATOR REMINDER (2026-11-12 - read this whenever you implement anything):**
>
> 1. **MAIN GOAL = the ENTIRE Fusion Superproject.** Every domain, every seat, every track -
>    all of it complete. This project is NOT just quantization; quantization is one track of it.
> 2. **SIDE GOAL = achieve the MAXIMUM at EXACT 1.0 BPW - not 1.5 BPW.** The implemented 1.5 BPW
>    path is a *stepping stone*; the real target is **1.0 BPW**. Older sections that say "1.5 BPW"
>    stay true as implemented-state facts - the GOAL line is 1.0.
> 3. **FP + INT research note (operator, same-day research):** BOTH quantization format families -
>    FP (floating point: FP8/FP4/E5M2 style) and INT (integer: INT4/INT8/binary/ternary) contain
>    actionable work. Research both; do not drop either.
> 4. **FACT (2026-11-12 audit):** Loop Quantization has NEVER been implemented for any model,
>    anywhere. Track B will be the world's first implementation.
> 5. **Current situation (exact):** Loop Quant Track B open - Mix Quant partial (MX family
>    quarantined) - NCM Appendix F.1.1/I read pending - EAIN design open. We WILL implement and
>    complete all of it - grind method (plan-record grind queue, summarized in
>    `fusion/docs/telemetry-and-planning/README.md`), dashboard after every step where present.
1. **Family pattern (every family):** `B = base` at exact `.00` BPW — the L tier.
   `M = B + 0.25` exact. `H = B + 0.50` exact. Three genuinely different codecs
   (the old L≡M≡H lie ends).
2. **Q_1 family:** L = `Q_1` = **binary** (slot-sign), exact 1.00. M = 1.25 exact.
   H = `Q_1_K_H` = **pure ternary** (−1/0/+1), exact 1.50.
3. **GRP base rewire down to name:** 2.625→2.00, 3.5→3.0, 4.5→4.0, 6.5625→6.00,
   8.5→8.0, 12.5→12.0, 16.5→16.0, 24.5→24.0.
4. **K_G M/H take the M/H tiers**; K_L ids retire (both plain and GRP).
   `Q_16_K_*` wire 16.25/16.50 and `Q_24_K_*` wire 24.25/24.50 — every tier is
   name-plus-delta, no family is exempt. (An earlier draft said these kept
   16.0/24.0 because 16 and 24 are "already exact"; that contradicts D-01 and
   is corrected here. `include/quant/types.h:294-298` has always carried the
   deltas.)
5. **Half formats fold:** the 18 half ids (73–90) retire; their wire spaces land in
   `_K_H` tiers at the same BPW. Names with a negative gap (`Q_2_5`, `Q_6_5`,
   `Q_G_2_5`, `Q_G_6_5` name x.5, wire x.4375) are retired without rewire.
6. **MX quarantine:** all 14 MX formats keep ids but are marked quarantined
   (2-iteration-LS tier allocator, −21..−37 dB); `Q_G_MX_3_5` rewires 3.78125 → 3.50.
7. **`Q_32` float ceiling: no tiers** (lossless is lossless).
8. **ID strategy: keep surviving ids in place**, retire the rest; no renumber.
   A renumber silently reinterprets old `.quant` checkpoints (format is stored as
   raw `uint8_t` per block, no version field read anywhere).

## Wire-count arithmetic (n = 256 block, bytes per block = BPW × 256 / 8)

| Format | bytes/block | Layout | Fits? |
|---|---|---|---|
| `Q_1` (1.00) | 32 | FP16 scale + 240 sign/2-bit-slot-packed signs | existing |
| `Q_2` (2.00) | 64 | FP16 scale + lattice 2-bit | existing |
| `Q_3` (3.00) | 96 | FP16 scale + codebook 3-bit | existing |
| `Q_4` (4.00) | 128 | FP16 scale + lattice 4-bit | existing |
| `Q_6` (6.00) | 192 | FP16 scale + codebook 6-bit | existing |
| `Q_8` (8.00) | 256 | FP16 scale + comp8 8-bit | existing |
| `Q_12` (12.00) | 384 | FP16 scale + 12-bit | existing |
| `Q_16` (16.00) | 512 | FP16 scale + 16-bit | existing |
| `Q_24` (24.00) | 768 | FP16 scale + 24-bit | existing |
| `Q_32` (32.00) | 1024 | FP32 passthrough | existing |

| Tier | bytes added over base | Layout | Layout proof |
|---|---|---|---|
| M (+0.25) | +8 B/block | signed per-span DC correction: plain 8-weight spans × 2 bits, GRP 32-weight spans × 8 bits | 256/8×2 = 64 b = 8 B; 256/32×8 = 64 b = 8 B |
| H (+0.50) | +16 B/block | same per-span DC correction, wider q field: plain 8-weight spans, GRP 32-weight spans; H's width is resolved adaptively from the region size (see §L2 tier wire) | 16 B = 0.50 BPW |

The multiplicative-gain sketch originally planned here ({×0.75, ×1.0, ×1.25, ×1.5}
per 32 weights) was rejected at implementation time: a global-scale codec's
dominant residual is a per-span **DC offset**, and a multiplicative gain cannot
express an offset at all. Additive corrections dominate at identical byte cost;
the evidence and the ordering proof are in §L2 tier wire below.

| Format | wire BPW today | wire BPW target | Layout change |
|---|---|---|---|
| `Q_G_2` | 2.625 | **2.00** | cut pad + budget literal (`:2596`, `:3044`, `:865`) |
| `Q_G_3` | 3.500 | **3.00** | same pattern |
| `Q_G_4` | 4.500 | **4.00** | same pattern |
| `Q_G_6` | 6.5625 | **6.00** | `quant_6k` path (`:1149`) |
| `Q_G_8` | 8.500 | **8.00** | same pattern incl. stale `8.0f` at `:2833` |
| `Q_G_12` | 12.500 | **12.00** | same, pad `:2865-2867` |
| `Q_G_16` | 16.500 | **16.00** | grp16 sizing table `:865` |
| `Q_G_24` | 24.500 | **24.00** | same pattern |

### GRP K_G family (takes M/H tiers; K_L retires)

| Old ids (retired) | New meaning |
|---|---|
| `Q_G_B_K_L` (+0.4375 or +0.5625 wire) | **retired**, id hole |
| `Q_G_B_K_M` | M tier = B + 0.25 exact |
| `Q_G_B_K_H` | H tier = B + 0.50 exact (absorbs old half twins at the same BPW) |

## Final ladder table (69 formats — L1 writes this into the enum)

### Keep (69 ids — every id below survives; nothing renumbers)

**10 base** (L tier of each family): `Q_1`(0), `Q_2`(1), `Q_3`(2), `Q_4`(3),
`Q_6`(4), `Q_8`(5), `Q_12`(6), `Q_16`(7), `Q_24`(8), `Q_32`(9).

**18 plain M/H:** `Q_1_K_M`(11), `Q_1_K_H`(12) — H is the new **ternary**; then
`Q_2_K_M/H`(14,15), `Q_3_K_M/H`(17,18), `Q_4_K_M/H`(20,21), `Q_6_K_M/H`(23,24),
`Q_8_K_M/H`(26,27), `Q_12_K_M/H`(29,30), `Q_16_K_M/H`(32,33), `Q_24_K_M/H`(35,36).

**9 GRP base:** `Q_G_1`(37) … `Q_G_24`(45) — rewired down to name (8.0 not 8.5 etc).

**18 GRP M/H:** `Q_G_B_K_M/H` for B ∈ {1,2,3,4,6,8,12,16,24}:
`Q_G_1_K_M`(47), `Q_G_1_K_H`(48), `Q_G_2_K_M`(50), `Q_G_2_K_H`(51),
`Q_G_3_K_M`(53), `Q_G_3_K_H`(54), `Q_G_4_K_M`(56), `Q_G_4_K_H`(57),
`Q_G_6_K_M`(59), `Q_G_6_K_H`(60), `Q_G_8_K_M`(62), `Q_G_8_K_H`(63),
`Q_G_12_K_M`(65), `Q_G_12_K_H`(66), `Q_G_16_K_M`(68), `Q_G_16_K_H`(69),
`Q_G_24_K_M`(71), `Q_G_24_K_H`(72).

**14 MX (quarantined):** `Q_MX_3_5`(91), `Q_MX_4_5`(92), `Q_MX_6_5`(93),
`Q_MX_8_5`(94), `Q_MX_12_5`(95), `Q_MX_16_5`(96), `Q_MX_24_5`(97),
`Q_G_MX_3_5`(98, rewired 3.78125→3.50), `Q_G_MX_4_5`(99), `Q_G_MX_6_5`(100),
`Q_G_MX_8_5`(101), `Q_G_MX_12_5`(102), `Q_G_MX_16_5`(103), `Q_G_MX_24_5`(104).

Count check: 10 + 18 + 9 + 18 + 14 = **69** = `FORMAT_COUNT`.

### Retire (36 id holes — format_is_valid() = false; decode maps via L4)

| Range | Old family | Reason |
|---|---|---|
| 10, 13, 16, 19, 22, 25, 28, 31, 34 | plain `Q_B_K_L` | L tier lives in the base id |
| 46, 49, 52, 55, 58, 61, 64, 67, 70 | `Q_G_B_K_L` | same |
| 73–81 | plain halves `Q_B_5` | folded into `Q_B_K_H` tiers |
| 82–90 | GRP halves `Q_G_B_5` | folded into `Q_G_B_K_H` tiers |

`Q_16_K_L`(31) and `Q_24_K_L`(34) retire even though their K_M/K_H siblings keep
16.0/24.0 wire — the tiers collapse into base.

### Q_1_K_H ternary wire contract (the operator's H example, made exact)

For n = 256:

```
bytes  0–1   : FP16 scale               = 16 bits
bits      2–369: 232 trits, base-3 packed = ⌈232 × log2(3)⌉ = 368 bits
bits    370–383: 14 bits — covered by the 24 evenly-spread implicit-zero slots
                               (is_slot() Bresenham spread, slot weight = 0, never stored)
TOTAL = 384 bits = 48 bytes = 1.5000 BPW exact
```

Tail sizes (n ≠ 256): per-size Diophantine solve over `T` trits + `S` slots where
`⌈T·log2(3)⌉ + 16 + 0 = 1.5·n` bits; choose the (T, S) with |S·spread − n| minimal;
if none exists within the budget, **never inflate** — fall back ternary → M-layout →
L (encoder picks the largest tier that fits the name's wire budget exactly).

Gate: measured tier ordering `Q_1 < Q_1_K_M < Q_1_K_H` on the 4 fuzz distributions
+ real weights. `Q_10`/`Q_11` stay CANCELLED (binary = `Q_1`; ternary = `Q_1_K_H`).

## L2 tier wire (implemented 2026-11-13 — the contract the tests pin)

A K tier's payload is `[ L-tier payload ][ refinement region ]`:

```
target_bytes = ceil((base_bpw + delta) * n / 8)   <- the NAME's BPW
base_bytes   = ceil(base_bpw * n / 8)             <- the L payload
region       = target_bytes - base_bytes          <- 8 B (M) / 16 B (H) at n = 256
```

The region carries SIGNED PER-SPAN DC CORRECTIONS added to the decoded base
values. The unit is `span_max / div`, where `span_max` is the largest |decoded|
value in that span; no scale is stored, so the region cannot inflate the wire.
Spans are disjoint, so a span's unit depends only on the base decode in that
span, never on earlier corrections.
... (truncated at 170 of 237 lines)
```


## 0. Definitions (grounded in repo)

* **Transformers attention (baseline):** `src/transformer.cpp:300` `Attn = softmax(Q·K^T / √d) · V`. State = growing KV-cache `src/kv_cache.cpp:1` — memory `O(n)` per sequence length `n`.
* **Cender attention (replacement):** `src/model/additive_delta_attention.cpp` (planned) `state_{t+1} = decay·state_t + k_t ⊗ err_t` where `k_t = W_k·x_t`, `err_t = v_t - state_t·k_t`, `decay ∈ [0,1]`. State size = `d × d` fixed (constant), independent of `n`. Same form as DeltaNet gated delta rule (Yang et al. 2024) + latent KV from DeepSeek-V4 (updated from V2 per owner 2026-09-04), variant: decay gating + orthogonal page writes `05-transcender-mission.md:39`.
* **Context Rot:** accuracy drop when `n` → large due to softmax mass dilution. Measured via 100-page PDF test: secret on page 47, 95% garbage.
* **Lost-In-The-Middle:** U-shaped recall where middle tokens are forgotten in long `n`. Measured via needle-in-haystack at positions 0%, 25%, 50%, 75%, 100%.

## 1. Theorem 1 — Constant Memory (no KV bloat)

**Statement:** For any sequence length `n`, Cender state memory `|state| = d²·sizeof(float)` is constant. Transformers KV memory `|KV| = 2·n·d·sizeof(float)` is linear in `n`.

**Proof:**

1. By definition, Cender recurrence updates a fixed matrix `state ∈ ℝ^{d×d}` in-place: `state ← decay·state + k⊗err`. No term depends on `n`. Allocation is one `Tensor{d,d}` `include/quant/tensor.h`, never appended per token. Verified by code inspection `src/kda_attention.cpp: delta_step` (pre-Cender) already shows per-token alloc bug; Cender fixes by chunked in-place update `src/kernel/kernel_txn_delta.cpp` K1.
2. Transformers recurrence appends `K_t,V_t` to `kv_cache.cpp:443` `evict_to_disk` / `load_from_disk` LRU — size grows `Θ(n)`. For `d=4096, n=4M`, `|KV| ≈ 2·4M·4096·2 bytes ≈ 64 GB` (FP16) vs `|state| = 4096²·4 ≈ 64 MB` constant. Ratio `≈1000×`.

**QED.** Empirically: `bench_inference` tok/s vs `n` must be flat for Cender, decreasing for Transformers (Phase 14 gate).

**Verification gate (Phase 14 L046):** Run `bench_quality` + `bench_inference` at `n=4K,32K,128K,1M,4M` on same `d`. Assert `|state|` constant via `sizeof` + `max RSS` flat within 5% for Cender; `|KV|` linear for baseline. No PSNR regression.

## 2. Theorem 2 — No Context Rot / No Lost-In-The-Middle by Construction

**Statement:** Under Cender, recall accuracy `Acc(pos)` is independent of total length `n` and needle position `pos`, up to `decay` tuning. Under Transformers, `Acc(pos)` is U-shaped and degrades with `n`.

**Proof Sketch:**

1. **Softmax dilution lemma (Transformers):** `softmax(QK^T/√d)` distributes mass `∑_i p_i =1`. As `n→∞`, expected `p_needle → 1/n → 0`. Cross-entropy loss on middle tokens scales as `−log p_needle ∝ log n`. Hence middle recall collapses — this is exactly the Context Rot / Lost-In-The-Middle reported in `docs/RESEARCH/*` and `P27-P30`.
2. **Delta associative lemma (Cender):** `state` is an associative memory over key-value bindings `(k_i, v_i)` via delta rule with optimal linear associative recall error bound `O(1/d)` independent of `n` (DeltaNet Thm. 3.1, Titans Lemma 2). Retrieval `y = state·q` is a single matrix-vector product, no softmax over `n`. Orthogonal page writes `src/pages/page_store.cpp` ensure new bindings add in orthogonal subspace to frozen core (`04-philosophy-mean.md:15`), so interference `⟨old,new⟩≈0`.
3. **Decay controls forgetting, not dilution:** `decay` fades stale state geometrically `decay^t`, preserving recent context without mass dilution. Lost-In-The-Middle cannot occur because there is no positional softmax to starve the middle; `pos` is irrelevant to `state` lookup.
4. **Construction:** Therefore there exists a choice of `decay` and `k_orth=true` `13-replan:20.2` such that for any `n` up to `1T` tokens (`08-current-state-20260831.md:6` 4M window already, 1T target) `Acc_Cender(n,pos) ≥ Acc_Transformer(4K, pos) − ε` with `ε→0`.

**QED (by construction).**

**Verification gates (Gauntlet — must beat bar, not describe it):**

* **Bar freeze:** DeepSeek-V4 paper MLA recall + DeltaNet recall curves + Titans associative recall — hashed in `bar/bar.sha256` `12-file-inventory.md:304` (V4 supersedes V2).
* **Needle test (Phase 13 L030-L037):** Build `bench_poc` C++ CLI `cender/tools/rlm_router_demo` — 100-page PDF, secret on page 47 (pos=47%), also sweep 0%/25%/50%/75%/100%. Metric: `Acc` via exact match. Bar: Transformers baseline at `n=100K` must show U-shape; Cender must show flat `≥95%` at `n=100 pages (≈100K tokens)` with `drop 95%` garbage. Critic blind A/B picks Cender.
* **Context Rot test:** Same PDF, full dump to baseline vs RLM router filter + Cender. Metric: `Acc` and `VRAM` and `latency`. Target: `70% cost cut` `04-philosophy-mean.md:50`, `10×` latency drop, PSNR-equivalent accuracy.
* **Regression gate:** `ctest` + `bench_format_comparison` PSNR flat (within noise) — wire format unchanged `research/claim_ledger.md:77`.

## 3. What This Proves for the Repo

* The 1000+ problems in `docs/RESEARCH/*` and `P1-P73` that are corollaries of softmax dilution (all Context Rot family) are **solved by architecture, not by patching**. They will never be reintroduced because `state` is constant by definition — there is no `n` term to regress.
* Remaining wounds `W3-W10` (MLA cache, batching, YARN) become optimizations of Cender, not fixes for dilution.
* Kernel mission K1 `kernel_txn_delta.cpp` is the FlashAttention moment for this theorem — chunked parallel delta must preserve the math while being `O(n·d² / chunk)` fast, with proof of equivalence via `test_txn_delta_parity.cpp`.

## 4. Next Step (Iron Rules)

* Freeze this doc as `bar/` reference for Gauntlet critic (Bar-freeze gate).
* Implement Phase 20 IR + Phase 21 modules, each with unit test proving its lemma, then run the needle/rot benches on real hardware — numbers decide, not adjectives.

---
*Evidence pins:* `04-philosophy-mean.md:39` delta rule, `05-transcender-mission.md:8` .txn IR, `12-file-inventory.md:99` file list, `research/claim_ledger.md:77` decode gate, `bar/bar.sha256` bar freeze.
```


## 🧾 The deep catalogs

## Complete feature map: inference anywhere, training WIP (2026-12-18)

This section records what the engine can do today, what is still
work in progress, and where the evidence lives. Detail comes from
the operator reference library (`_archive/_draft/`: master plan,
research index, operation-clean records) re-checked against live
listings (`include/quant/` 164 header files, `src/codec/` 22,
`src/kernel/` 11, `src/backend/` 22 entries, `src/math/` 6,
`src/model/` 34 entries, `src/inference/` 14, `src/trainer/` 29,
`inferno/` 5, `tests/` 152 entries; `FORMAT_COUNT = 156` in
`types.h`). Design goals are labeled as goals; measured results
carry their run provenance.

### Inference: any model, anywhere, on any backend (design goal, verified per backend)

By design, literally any model can be loaded and run anywhere, on
any backend, through two abstractions:

- **Any model via adapters.** `.quant` (QUA1) is the canonical hub
  format: external containers convert into `.quant` through
  adapters under `third_party/quant-format-adapters/` and
  `src/adapters/`, GGUF loads through the bridge, and both `.gguf`
  and `.quant` inputs execute through the single runtime path
  (`QuantReader` for native, GGUF bridge for `.gguf`). The
  universal loader contract in `quant_arch_load.h`
  (`classify_quant_file`, `load_quant_universal`, factory front
  door) routes text, multimodal-projector, and audio classes by
  name and fails loudly on unknown or corrupt files.
- **Any backend via one interface.** Fifteen GPU target families
  ship in `src/backend/` (CUDA, HIP, Metal, OpenCL, Vulkan, SYCL,
  WebGPU, OpenVINO, CANN, Hexagon, MUSA, ZDNN, ZendNN, VirtGPU,
  RPC) plus CPU SIMD kernels (per-tier quantized kernels for
  Q3/Q6/Q12/Q24 and quant4/quant8, GEMM, flash attention,
  tile loops) and the iGPU zero-copy path.

Honesty boundary: presence is not verification. The backend
verification matrix (`docs/backend-and-kernels/backend-verification-matrix.md`)
records per-backend evidence by host and toolchain, including
unverified and compile-only states. Capability checks fail loud.
Serve paths include generation, sampling, paging, quantized KV
cache variants, speculative decoding with MTP draft models,
grammar/schema-constrained output, and the production server
core with prompt-cache export.

**Provenance, stated plainly:** these backends are not empty stubs
written for a label. The tensor-core tree
(`third_party/tensor-core/`) is the vendored quant-tensor tree
pinned to the llama.cpp-lineage upstream
(`4b326040f9303c302abf1ab9703261be2286b167`): the verification
matrix (`docs/backend-and-kernels/backend-verification-matrix.md`)
re-confirmed exact parity of the original 19 backend directories
(blas, cann, cpu, cuda, et, hexagon, hip, hrx, metal, musa,
opencl, openvino, rpc, sycl, virtgpu, vulkan, webgpu, zdnn, zendnn;
"missing in fusion: []"), and the later expansion grew the tree
to 32 backend directories (adding cerebras, gaudi, ipu,
sambanova, tenstorrent, tpu, trainium, graviton, nitro, groq, and
the Fusion thin registrations). That lineage carries years of
upstream optimization in the vendored code — upstream issue and
pull-request references remain visible throughout the vendored
sources — and Fusion renamed the tree to its own `quant-tensor-*`
targets (new shipped files verified at zero upstream token
occurrences in the matrix audit) and added native work on top:
an engine-only native DirectX 12 backend (`src/backend/gpu_compute.cpp`,
`gpu_compute_full.cpp`), a native Vulkan iGPU zero-copy shared
path (`igpu_zero_copy.cpp`, thinly registered in tensor-core), a
native RAM-swap tiling strategy, local-sharding distributed
strategy, quant-first backend ordering, checked-width bugfixes in
the native CUDA path (`gpu_compute_cuda.cpp`), and format-aware
per-tier kernels in `src/kernel/`. The union audit records both
directions explicitly (24-entry engine `BackendType` registry
versus tensor-core directories, including pre-existing gaps such
as blas/et/hrx with no engine entry), and per-backend status on
this host — verified rows such as Vulkan/RPC from prior waves,
host-blocked rows awaiting SDKs or hardware — remains exactly
what the matrix says, per host and toolchain.

**Recent-commit audit (2026-12-18).** Implemented beyond the
documentation commits: the grammar bounds series (live frontier
bound 2048; hard advance/reject-retained bounds; retained-size
bounds of 8192 rules and 256k elements; per-string wall-clock test
budgets; grammar integration running in CI under those bounds);
chat per-invocation model/tokenizer configuration with
non-qwen35 architectures routed through the universal shim
runtime; folded-basis native `.quant` with engine un-rotation and
primal-basis quality measurement; lazy KV growth on append; and
CI hardening including no-cancel concurrency and an explicit
not-applicable gate result when the local-only plan record is
absent. Remaining, honestly: VL-JEPA is not implemented (zero
JEPA matches in `src/` and `include/` at audit time; deep
research plus gated plan in `fusion/docs/research-and-theorems/vl-jepa-arxiv-2512-10942.md`),
Loop Quantization remains never-implemented flagship work,
Sunforge waves and the MX Gate-Lift overhaul remain
measurement-gated programme items, the EAIN unit remains
research-phase, NCM/DSpine integration remains pending its
incremental path, and host-blocked backend rows remain exactly
what the verification matrix records.

### Training: implemented surface and honest WIP list

Implemented today, with registered tests: dense, MoE, and
multimodal trainer engines; core training loop and data path;
fine-tuning in quantized formats; GRPO/reinforcement paths with
reward and rollout workers; distributed training (DDP, FSDP,
pipeline, tensor parallelism); ZeRO-style offload optimizers;
native low-bit weights with `.qckpt` checkpoint persistence
(SHA trailer, optimizer sections, fail-closed reader); continual
hooks; and the Inferno scheduler/simulator/bench surface.

Explicitly work in progress, to be fixed forward as their own
programme items:

| Area | Honest state |
|---|---|
| Sunforge native low-bit pre-training (D-62) | Recorded direction with measured gates; no post-training or fake-quant shortcut; flagship scope (D-65) is declared, not trained |
| Loop Quantization (Track B) | Never implemented anywhere; published evidence is W4A4-class, adaptive-path transfer is UNKNOWN (see below) |
| NCM generation head | Incremental adoption is the recorded default; fused level-parallel head is a downstream sweep over the attention core |
| DSpine drafting | Speculative machinery exists; DSpine drafter checkpoint ids must be verified at landing time |
| EAIN neuron unit | Literature-grounded design recorded (liquid time constants, neuromodulation, two compartments); full unit is research-phase work |
| MX overhaul (Gate-Lift) | Quarantined family under in-place overhaul lifecycle; dominance claims excluded until measured |
| Quality iteration (D-61) | Floor/ceiling/monotonicity programme; sub-2-BPW delivery only via Sunforge-class native training with model-level measurement |
| Continual stacks | Three parallel stacks exist by explicit no-consolidation ruling; choosing the EAIN base remains an open decision |
| Backend hardware verification | Per-backend gaps remain in the verification matrix until SDK/host evidence exists |

### NCM × DSpine in this engine

**NCM (Next-Concept Modeling, arXiv 2610.14162)** decodes
coarse-to-fine over discrete code levels in parallel within each
level instead of token-by-token left-to-right. Recorded caveats
are part of the design record: headline speedups are versus
diffusion baselines, published checkpoints are task-specific, and
there is no general-purpose NCM assistant to drop in. Recorded
landing points: the transformer forward path and token head
change from next-token logits to per-level discrete-code logits,
and the generation loop changes from left-to-right to
level-by-level; incremental adoption (tokenizer plus generator
trained over the attention core first) is the lower-risk default.

**DSpine (Adjacent Causal Injection, arXiv 2609.36173)** is a
lossless speculative-decoding accelerator: adjacent causal
information conditions a small drafter so the backbone verifies
chunks efficiently. It composes with NCM and loop routing without
changing outputs: NCM changes generation shape, DSpine changes
the token loop, routing changes depth. Recorded composition
order: engine, then NCM, then DSpine (DSpine needs a stable
target to draft for). The harness (CodeFusion) keeps owning
variable-length, tool-using behaviour; neither mechanism replaces
it.

### EAIN: Enhanced Artificial Intelligence Neurons

EAIN is the hybrid neuron programme (research module present at
`src/trainer/research_eain.cpp` lineage): one digital unit with a
liquid time constant, eligibility trace, soma/dendrite
compartments for short- and long-term state, plasticity modulated
by a reward-prediction-error signal (Backpropamine line,
2002.10585), and Fisher-importance consolidation already in-tree
(ECC). Literature anchors recorded in the master plan: liquid
time-constant networks (1811.00321, 2006.04439, LTC-SE
2304.08691), neuromodulated plasticity (2002.10585), TC-LIF
compartments (2307.07231, 2308.13250, 2402.15969), brain-state
amplification regimes (2311.06074), and local three-factor
plasticity (2605.00402). Honest ceiling recorded: naive temporal
computation can be gradient-irrelevant, so the bet is on liquid
time constants and neuromodulated plasticity where measured
gains are reported — not on spikes for their own sake.

### Context rot, lost-in-the-middle, and the G/S design

Softmax dilution makes middle-of-context recall collapse as
length grows: the needle's attention mass tends to `1/n`, and
the position-dependent causal mask is recorded in the plan as
exactly the lost-in-the-middle term, with insertion points in
the attention forward path (scale site, score-build sites).
Counter-designs: **G**, a gate selecting a small key subset from
the index with length-invariant normalization, and **S**, a
compact never-discarded index-backed structure (`.idx`) so
history is indexed rather than evicted while the active window
doubles (4M, 8M, 16M). The constant-memory (Cender) line is the
sibling design: fixed-size recurrent state per layer with
theorems and needle/memory verification gates. Design theorems
are labeled as design theorems everywhere in this set.

### Catastrophic forgetting: three stacks, no forced merge

Permanence machinery exists: ECC/Fisher importance, anchor
weights, and importance decay (`continual_engine.h`), guarded by
`test_continual_anticollapse`. The master-plan audit (section
4.8a) records three parallel continual stacks — the full
Fisher/anchor engine, an adapter-side stability-plasticity rule
recorded as never instantiated, and a third trainer entry point —
plus a stability-plasticity hook recorded as declared-but-dead
at audit time. Consolidation was explicitly rejected by operator
ruling. Choosing which stack EAIN builds on remains an open
decision; this README cites the plan record rather than picking
a winner.

### Loop Quantization evidence (Track B)

Looped transformers reuse the same parameters repeatedly (model,
block, and layer loop shapes); looping buys depth, not a new
attention, and changes neither the autoregressive objective nor
sequence-axis attention. Quantizing them is the unsolved problem:
LoopQ (2605.16343) attributes PTQ sensitivity to distribution
shift, state reuse, and recursive error accumulation; LoopQuant
(2610.16368) adds cross-loop canonicalization, loop-wise
precision allocation, and trajectory calibration; Feedback
Exposure (2609.30820) shows INT4 failing first at the
non-residual loop-entry adapter and prescribes accumulating
calibration Hessians over all recurrence steps. Recorded
consequences: the 1.5 BPW wire target is not blocked by looping
if designed for; the loop-entry path needs an identity path;
calibration accumulates across steps; the `G` normalization sits
inside the quantization test set from the start; adaptive-loop
transfer of fixed-path gains is honestly UNKNOWN.

### Reference library behind this section

Operator snapshot `_archive/_draft/` (read for this update):
master plan with mechanism registry and sections 3b/3c/4.6/4.8a/
5c.4/5d/5f, research index R-01 to R-18, blueprint, operation-clean
decisions (D-01..D-65 in snapshot; live log extends beyond),
ladder and K-shift records, telemetry grind record, and review
tracking. Live code always wins over snapshot prose; era-labeled
captures (for example ladder counts) are stated with their era.

## Source-of-truth audit (2026-12-29)

Living statements in this file were re-checked against current
sources; dated sections keep era labels.

| Topic | Source of truth | Value at audit |
|---|---|---|
| Live formats | `include/quant/types.h` | 156 (slots per header; retired holes remapped, never renumbered) |
| Public headers | Live `include/quant/` listing | 164 files (165 entries incl. detail dir) |
| Tests | `tests/CMakeLists.txt` plus live listing | 152 entries; registered total via `ctest -N` on a configured tree |
| Source folders | Live listings | codec 22, kernel 11, backend 21 files + shaders dir, math 6, model 33 files, inference 14, trainer 29, tools 28 files, inferno 5 |
| JEPA | Live search of `src/` and `include/` | Zero matches: VL-JEPA is research-recorded only (see the superproject record) |
| Plan references | Presence-checked | Plan-record paths resolve via summaries in `../docs/` where the record is absent |
| Licence | Root `LICENSE` (MIT) | Mirrored at `licenses/LICENSE` |

Broken-reference repair: internal reference list items that
pointed at absent plan-record paths now resolve to the
in-repository summaries that carry the content, with presence
caveats stated. Historical 69/138-format mentions remain only
where labeled as era records.

## 🧾 Colophon

| Fact | Value |
|---|---|
| Document | transformers/README.md |
| Audience | users and contributors |
| Counts verified | 2026-12-06 against the live tree |

Verify the headline counts yourself: `grep -E "FORMAT_COUNT|FORMAT_ID_SLOTS" include/quant/types.h`
(live format count and slot space per the current header) and `ctest --test-dir <build> -N` (registered tests on a configured build tree)
after configuring with the build commands at the top of this document. Format identities and
wire arithmetic are defined by `include/quant/types.h` and the ladder contract, not by this README.

---

## Documentation programme status (2026-12-17)

The engine documentation set is reorganized and complete. The
`docs/` root keeps only this README's companion files:
`docs/README.md` (the set index, over 256 lines) and
`docs/PROGRESS.md`. Every other record lives in exactly one
category folder, and `INFERNO.md` lives under
`docs/backend-and-kernels/inferno/` by the standing category
ruling (backends and kernels, never training).

| Category | Indexes |
|---|---|
| `docs/getting-started/` | Snapdragon setup guide; install/packaging audit |
| `docs/quant-formats-and-quality/` | Format master table; native `.quant` record; `.qckpt` record; quality baseline and checklist |
| `docs/codec-and-model/` | Model manifest (`SolIDX`, reserved); fusion-common; model-server generation; MTMD port and runtime verification; grammar/memory method; HF audio seq2seq |
| `docs/backend-and-kernels/` | Backend verification matrix; quant-first backends; nested `inferno/` |
| `docs/inference-and-serving/` | KV-cache audit |
| `docs/training/` | Unsloth training adoption review |
| `docs/converters-and-compatibility/` | HF inventory and adapters; GGUF census; llama series including JSONL ledgers |
| `docs/planning-audits-and-history/` | Progress companions, censuses, registers, readiness, both spec appendices |

Every markdown page in the set is at least 128 lines. Live
counts are re-read from `include/quant/types.h` (156 formats at
this update), `tests/CMakeLists.txt` (registered set), and live
folder listings before quoting. Dated totals inside older
sections of this file describe their writing eras.
