# Transformers-Fusion

**Transformers-Fusion** is the C++20 quantization and inference engine of the Fusion superproject. It provides quantized wire formats, a codec, SIMD math, the Inferno training engine, GGUF and `.quant` runtime loading, model conversion, and server tools. `.quant` (magic `QUA1`) is the canonical hub format: external containers are converted into `.quant` by adapters under `third_party/quant-format-adapters/`, and the engine always runs the native `.quant` representation.

## Documentation in this repository

| Document | Purpose |
|---|---|
| `docs/FORMAT_MASTER_TABLE.md` | Measured format registry: live format count, slots, caps, and proven status |
| `docs/SPEC_APPENDIX3.md` | Quantization specification appendix |
| `docs/codec-and-model/MODEL_MANIFEST.md` | Model container manifest format |
| `docs/GOOD_FIRST_ISSUES.md` | Starter tasks suitable for new contributors |
| `README.md` | Project overview, build commands, and feature summary |
| `INFERNO.md` | Inferno training engine reference |
| `PROGRESS.md` | Engineering progress record |

## Build and test

```powershell
cmake -B build-norm -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-norm
ctest --test-dir build-norm -C Release --output-on-failure
```

## Inference with GGUF and `.quant`

The engine loads both containers through a single runtime path. `.gguf` input is read by the GGUF bridge; `.quant` input is read by the native `QuantReader`. Example commands:

```powershell
./build-norm/tools/quant_chat.exe --model models\model.gguf --raw --temp 0
./build-norm/tools/quant_chat.exe --model models\model.quant --tokenizer-dir models --raw --temp 0
./build-norm/tools/quantize.exe model.safetensors out.quant --format Q_4
```

## Honest status

- Live formats on `main`: see `docs/FORMAT_MASTER_TABLE.md` (measured values only).
- Verified behavior is limited to executed tests. Compile-only components are described as implemented-but-unverified in measured tables.
- The telemetry gate is expected to remain red until the measured staircase sweep (real weights plus WikiText-2) is executed on suitable GPU/TPU hardware.

## Category map of the documentation set

| Folder | What it indexes |
|---|---|
| `getting-started/` | Snapdragon setup guide and the install/packaging audit |
| `quant-formats-and-quality/` | `FORMAT_MASTER_TABLE.md`, `quant-native-format.md`, `qckpt-format.md`, quality audit baseline, quality final checklist |
| `codec-and-model/` | `MODEL_MANIFEST.md`, `fusion-common.md`, `fusion-model-server-generation.md`, `fusion-mtmd-port.md`, `mtmd-runtime-verification.md`, `grammar-integration-memory-method.md`, `hf-audio-seq2seq.md` |
| `backend-and-kernels/` | `backend-verification-matrix.md`, `quant-first-backends.md`, and the nested `inferno/` index for `INFERNO.md` |
| `inference-and-serving/` | `kv-cache-audit.md` |
| `training/` | `unsloth-training-adoption.md` |
| `converters-and-compatibility/` | HF inventory, HF quant adapters, GGUF census, and the llama-series records including two JSONL data files |
| `planning-audits-and-history/` | `PROGRESS.md`, `GOOD_FIRST_ISSUES.md`, censuses, registers, readiness, and both spec appendices |

## Preservation rule for legacy records

All pre-existing files in this folder keep their original paths
and text. Category pages index them; nothing is moved, deleted,
or rewritten to look current. Historical records (verdicts,
censuses, ledgers, appendices) stay as dated evidence.

## Live counts (re-read before quoting)

| Surface | Live listing |
|---|---|
| `include/quant/` public headers | Re-list before quoting |
| `FORMAT_COUNT` in `types.h` | Quote the header line, never memory |
| `tests/` directory | Registered subset is defined by `tests/CMakeLists.txt` |
| `src/codec/`, `src/model/`, `src/inference/`, `src/trainer/` | Re-list folders before quoting counts |

## Binding placements for readers

- Component documentation folders in the superproject set are
  named exactly `transformers-engine/` and `code-launcher/`.
- Inferno is categorized under backends and kernels in this set
  and in the superproject set, never under training. Training
  pages link to it and contain no Inferno content.
- Publication build material (PDF logs, TeX sources, sidecars,
  generated renders) is excluded from the documentation sets.

## Honest-status reading rules

1. Live format counts come from `types.h`; measured tables are
   bench-run records with their own era stated.
2. Compile-only components are described as
   implemented-but-unverified, per the honest-status section above.
3. Expected-red gates are reported red until executed evidence
   on suitable hardware exists, per the same section.
4. `.quant` (QUA1) is the canonical hub format; external
   containers convert into it through adapters, and the engine
   runs the native representation.

## Cross-references

Superproject index: `fusion/docs/README.md`. Engine deep map:
`fusion/docs/transformers-engine/README.md`. Formats:
`fusion/docs/formats-and-ladder/README.md`. Substrate and Inferno:
`fusion/docs/backend-and-kernels/README.md`.

## Documentation annex 2: index-maintenance rules

1. New engine records are indexed in their category page in the
   same change that adds them.
2. Category pages state scope from headings read, never from
   filename guesses presented as fact.
3. Counts in this index are re-listed live before reuse.
4. Legacy records keep their paths; moves need link repair plus
   a recorded test run.
5. Inferno stays under backends/kernels in every citing line.

## Cross-reference closure (annex 2)

Superproject index: `fusion/docs/README.md`. Engine map:
`fusion/docs/transformers-engine/README.md`. Formats:
`fusion/docs/formats-and-ladder/README.md`. Substrate:
`fusion/docs/backend-and-kernels/README.md`.

## Documentation annex 3: index-audit summary

| Audit | Pass condition |
|---|---|
| Paths preserved | Legacy files unmoved, unrewritten |
| Counts labeled | Header quotes separate from table eras |
| Placements stated | Inferno under backends/kernels |
| Exclusions held | No publication build material indexed |

## Cross-reference closure (annex 3)

Index: `fusion/docs/README.md`. Map:
`fusion/docs/transformers-engine/README.md`. Formats:
`fusion/docs/formats-and-ladder/README.md`. Substrate:
`fusion/docs/backend-and-kernels/README.md`.

## Final detailed index (256-line edition)

This section is the authoritative index of the engine
documentation set after the final restructuring pass. It
supersedes any flat-structure description above it. The engine
root `README.md` is the front door; this documentation index is
the deep map underneath it.

## Root layout after restructuring (exact)

The `transformers/docs/` root now contains exactly two files:

| File | Role |
|---|---|
| `README.md` | This index (front door of the deep set) |
| `PROGRESS.md` | Engine progress log, kept at the root by rule |

Everything else lives in one of eight category folders. No legacy
record sits loose at the root any longer, and no record was
deleted or rewritten in the restructuring: files were moved to
their owning category with links repaired in the same change.

## The eight categories, file by file

### `getting-started/`

| File | Scope |
|---|---|
| `snapdragon-setup-guide.md` | Device setup guide for Snapdragon targets, with backend notes for CPU, Adreno/OpenCL, and Hexagon |
| `install-audit.md` | Install/packaging and public-API audit with verdict, inventories, external-consumer proof, and dated addendum |

### `quant-formats-and-quality/`

| File | Scope |
|---|---|
| `FORMAT_MASTER_TABLE.md` | Measured format registry table from its bench run (262 rows, gaussian plus real) |
| `quant-native-format.md` | Native `.quant` primary-path record; third-party formats deprecated as primary |
| `qckpt-format.md` | `.qckpt` training checkpoint format, decision D-63 wire record |
| `quality-audit-baseline.md` | Quality audit baseline measurements |
| `quality-final-checklist.md` | Quality final acceptance checklist |

### `codec-and-model/`

| File | Scope |
|---|---|
| `MODEL_MANIFEST.md` | `SolIDX` reserved model-manifest specification, documented but not implemented |
| `fusion-common.md` | Shared fusion model-code record |
| `fusion-model-server-generation.md` | Model-server generation path record |
| `fusion-mtmd-port.md` | MTMD port notes (L4 slice), wire invariance, 73-projector table |
| `mtmd-runtime-verification.md` | MTMD runtime verification record |
| `grammar-integration-memory-method.md` | Grammar integration and memory-method record |
| `hf-audio-seq2seq.md` | HF audio plus seq2seq final-wave slice with per-family verdicts |

### `backend-and-kernels/`

| File | Scope |
|---|---|
| `backend-verification-matrix.md` | Per-backend verification matrix with dated expansion sections |
| `quant-first-backends.md` | Quant-first backend ordering record with honest gaps list |
| `inferno/INFERNO.md` | Inferno training-engine specification, categorized under backends/kernels by ruling |
| `inferno/README.md` | Inferno category index reconciling record title with placement |

### `inference-and-serving/`

| File | Scope |
|---|---|
| `kv-cache-audit.md` | KV-cache audit record with findings and additive-test statement |

### `training/`

| File | Scope |
|---|---|
| `unsloth-training-adoption.md` | Clean-room C++20 adoption review with implemented-with-tests evidence |

Inferno is deliberately absent from this category. It lives under
`backend-and-kernels/inferno/` in this set and under
`backend-and-kernels/inferno/` in the superproject set.

### `converters-and-compatibility/`

| File | Scope |
|---|---|
| `hf-transformers-inventory.md` | HF Transformers inventory mapping register with GAP analysis |
| `hf-quant-adapters.md` | HF checkpoint format adapters, source-to-target mapping, native output container |
| `ggml-todo-census.md` | GGUF/ggml to-do census (dated) |
| `llama-converters-examples-triage.md` | Converter examples triage record |
| `llama-latest-verdicts-7c02357a.md` | Commit-stamped verdict record for one commit |
| `llama-migration-baseline.md` | Migration baseline record |
| `llama-patch-agent.md` | Patch-agent record with dated merge ledger |
| `llama-todo-ledger-summary.md` | Human-readable ledger summary |
| `llama-todo-ledger.jsonl` | Machine-readable ledger data rows |
| `llama-vendor-register.jsonl` | Machine-readable vendor register data rows (50 rows) |

### `planning-audits-and-history/`

| File | Scope |
|---|---|
| `GOOD_FIRST_ISSUES.md` | Starter tasks suitable for new contributors |
| `engine-todo-census.md` | Engine to-do census (dated snapshot) |
| `final-wave-8-parts.md` | Final-wave eight-part record with operator-gated list |
| `alternatives-ideas-closure.md` | Alternatives closure record with three-pass self-review |
| `proven-blocked-register.md` | Proven-blocked register with evidence rules |
| `pr-readiness.md` | PR-readiness record for its slice |
| `.spec_appendix.md` | Appendices T/U/V/W: tensor conventions, units, inventory snapshot, command cheat sheet |
| `SPEC_APPENDIX3.md` | Third specification appendix record |

## Reading rules for this index

1. Live counts come from headers and listings, re-read in the
   quoting change. Never quote a count from this page as current
   without re-reading its stated source.
2. Measured tables are bench-run records. Quote rows with run
   identity; never patch rows by hand.
3. Dated records (verdicts, censuses) describe their moment.
   Regenerate equivalents before acting on them.
4. Compile-only or unverified components are labeled as such.
   Expected-red gates stay red in prose until executed evidence
   exists on suitable hardware.
5. `.quant` (QUA1) is the canonical hub format. External
   containers convert into it through adapters; the engine runs
   the native representation.

## Maintenance protocol for this index

| Change | Required updates |
|---|---|
| New record added | Category page index plus this table |
| Record moved | Links repaired set-wide in the same change |
| Record superseded | Status note added; text preserved |
| Count source moves | This page plus owning category page |
| Category renamed | Every citing page in all three sets updated |

## Cross-reference closure (final edition)

Superproject index: `fusion/docs/README.md`. Engine deep map:
`fusion/docs/transformers-engine/README.md`. Formats:
`fusion/docs/formats-and-ladder/README.md`. Substrate and Inferno:
`fusion/docs/backend-and-kernels/README.md`. Launcher set:
`code/docs/README.md`.
