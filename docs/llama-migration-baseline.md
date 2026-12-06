# llama.cpp / quant-tensor Migration — Baseline (Slice A foundation)

Status: execution started on operator "Go." (2026-12-06); discussion closed.
Branch `feat/llama-provenance-foundation` (base `origin/main` @ `6c00b58`;
foundation + vendor commits landed locally, unpushed).
Operator decisions and full discussion record:
`report/llama-migration-discussion-2026-12-06.md` in the Fusion
superproject (Decisions D-a…D-j, ND resolutions, Turns 12-23).

## Pinned bases

| Component | Pin |
|---|---|
| llama.cpp | `4f96610ea3b7f35e27e16664dd5f3ece21cde843` (2026-12-06, reference `_ref/llama.cpp`) |
| upstream tensor library (standalone, synced into llama.cpp pin) | `4b326040f9303c302abf1ab9703261be2286b167` (reference clone in superproject `_ref/`) |
| Transformers-Fusion base for this slice | `origin/main` @ `6c00b58b5302935aff414f900fe912c048f3000f` |

Standalone tensor library @ pin builds on this host (Ninja+clang, Release) —
smoke evidence from the foundation session. Fusion-tree wiring
(`QUANT_TENSOR_CORE` option) added and parent build verified 2026-12-06
(see Slice B status below).

## TODO ledger recount at pin (2026-12-06)

Reproducible recount (whole-word regex over the pinned tree, excluding
`vendor(s)/3rdparty`, `*.md`/`*.rst`, CI `*.yml`/`*.yaml`, `*.json`/`*.lock`,
and non-CMake `.txt`):

- **992 markers in 324 files** — TODO 898, FIXME 86, XXX 6, HACK 2.
- By top dir: quant-tensor 393, src 210, tools 151, common 72, tests 49,
  conversion 34, gguf-py 23, examples 15, include 12, ci 9, scripts 6, ui 3.
- Largest: `quant-tensor-opencl/ops/mul_mat.cpp` 38, `tools/server/server-context.cpp` 34,
  `src/llama-context.cpp` 30, `quant-tensor-cpu/ops.cpp` 23, `src/llama-kv-cache.cpp` 22.

The operator-supplied upstream auto-report counted 900/313 at the previous
pin `2ed8d09`; the delta is pin drift plus counting-method breadth (this
recount includes `.github`/`.devops`/nix/script files the report groups
under "other"). The ledger baseline for migration work is THIS recount at
`4f96610`. Completion rule (D-i): every marker in imported scope is
triaged fix / implement+measure / implement-or-tagged-defer /
resolve-or-wontfix-with-reason; none is "complete" by copying.

## Scope rules (binding summaries)

- Fusion filenames/layout only — never upstream `quant-tensor/`/`llama-*` naming.
- Native C++20 only, Day 1; upstream Python converts to C++20.
- Inference in full; training optimized where backend/hardware exists,
  absent-hardware training optimizations stubbed (marked, link-safe).
- All backends/variants in scope (19 upstream technologies + our 24
  BackendType entries; 14 x86 ISA variants + ARM/Android/Apple/PowerPC/
  s390x/RISC-V ladders + our scalar/AVX2/AVX512/NEON buckets).
  Verification = host or CI run evidence, else `unverified` tag.
- Upstream tensor optimizer module (`quant_tensor_opt_*` surface):
  necessity-filtered uptake (families actually used by taken training
  paths) + optimized; core ops taken in full.
- Fusion-native backends DirectX/IGPU_SHARED kept. Upstream-only BLAS/ET/HRX
  taken too: BLAS/ET `unverified` until host/CI evidence, HRX
  `experimental` + `unverified`.
- CPU decision: keep separate `BackendType` CPU entries (no enum/dir merge
  during import; consolidation only as a later dedicated refactor).
  Variant mechanism = hybrid (upstream dynamic variant loading under the
  retained facade); compiler baseline = clang-class (MSVC ships the
  labelled 9/14 x86 subset, never claimed as full).
- Inferno note: Inferno is the backend-routing kernel layer (best-backend
  routing + FLOPS-derived metric + scheduler/bench) plus a training
  simulation tool — not a standalone trainer. Training optimizations follow
  hardware/backend presence per the inference/training rule above.
- Python surface (all converts to C++20 Day 1): per-arch converters,
  gguf-py, server Python tests, mtmd legacy surgery scripts, bench and
  snapdragon scripts.
- Open by design: the measurable performance baseline (named model +
  hardware + protocol) is the LAST discussion item, still undecided;
  optimization claims meanwhile require same-commit A/B evidence only.
- Models/vocab/grammar/server/mtmd (audio+video), tests (112 files in
  `tests/` tree at pin `4f96610` — 111 excluding `.gitignore`; same 112
  at the previous pin), benches, `ci/`, `examples/`,
  `common/`, `media`, `pocs`, tools incl. perplexity/llama-bench/imatrix:
  maximum uptake, stabilized slice by slice.
- Triage/label complex: issue/PR label templates + `labeler.yml` +
  CI test auto-select (CTest labels, `ctest -L`, per-backend exclusions)
  adapted into Fusion equivalents. NOTE: `.github/labels.yml` does not
  exist at this base (it lives only in the pre-existing dirty working
  tree of the main checkout) — formalizing the label registry is its own
  reviewed step; upstream templates have no repo `labels.yml` either
  (definitions live in GitHub settings).
- UI: excluded from this repo (pure C++20). Upstream UI only via a future
  separate repo.
- Alternatives: ideas only, reimplemented in C++20 and optimized;
  no wholesale code paste (see `THIRD_PARTY_NOTICES.md`).
- Patches to the vendored quant-tensor/llama base go through the dedicated patch
  agent process in `docs/llama-patch-agent.md`.

## Slice A acceptance checklist

- [x] This baseline doc + `THIRD_PARTY_NOTICES.md` + patch-agent doc present.
- [x] Pins recorded; quant-tensor standalone smoke build passed (reference tree).
- [x] TODO recount at new pin recorded above (992/324, method stated).
- [ ] Sub-licence inventory closed for every component before its import slice.
- [ ] Label registry formalization (labels.yml) reviewed step — not in this slice.
- [ ] Canonical decision entries (DECISIONS.md / rules index / AGENTS.md)
      via their own reviewed PR slices - not edited directly on main.

## Slice B status (2026-12-06): tensor-core vendored, CPU build + smoke verified

- Upstream tensor library vendored at `third_party/tensor-core/` under
  Fusion naming: headers `quant_tensor_*.h` / `quant_gguf.h`, sources
  `quant_tensor_*`, backend dirs `<name>-backend/`, CMake targets
  `quant-tensor` / `quant-tensor-base` / `quant-tensor-cpu`, options
  `QUANT_TENSOR_*`, API symbols `quant_tensor_*` / `QUANT_TENSOR_*`.
- Zero-hit rule verified by case-insensitive grep over
  `third_party/tensor-core/`: the only remaining hit is the MIT copyright
  holder line in its `LICENSE` (licence-condition attribution, kept
  verbatim — see `THIRD_PARTY_NOTICES.md`).
- Build verified on this host: Ninja+clang Release, targets
  `quant-tensor-base.dll`, `quant-tensor-cpu.dll`, `quant-tensor.dll`.
  Smoke program (add-op graph on CPU backend) prints correct sums.
- Transitional debts carried explicitly (not hidden): CMake target names
  for non-CPU backends are built dynamically upstream and convert per
  backend wave; backend-internal filenames beyond depth-1 keep upstream
  stems where generic (ops/vec/repack); symbol rename is complete but a
  C++ facade over the C API is a later slice.

## Naming mapping artefact (G6)

Per-area upstream -> Fusion naming tables are recorded at import time in
the superproject session-report designs (models/vocab/server/mtmd/tests
slices, 2026-12-06) and land per wave as follows: tensor-core DONE
(`third_party/tensor-core/`, `quant_tensor_*`); models
(`include/quant/arch_catalog.h`, `src/model/arch/<stem>.cpp`, factory in
`src/model/arch_factory.cpp`); vocab/grammar
(`include/quant/{vocab,grammar,text_unicode,schema_grammar}.h`,
`src/tokenizer/`, `src/inference/grammar.cpp`); server
(`src/model_server/model_*.cpp`, exe `fusion-model-server`); mtmd
(`include/quant/fusion_mtmd*.h`, `src/fusion_mtmd/`); tests/CI/triage
per the tests-wave design (CTest label tokens preserved verbatim).

## Execution division (operator-decided 2026-12-06, Turn 28)

Rule for every slice: whatever file is taken is translated WHOLE into
pure C++20 under Fusion naming — no scaffolding, no half files. Backend
inference implementations are full; backend training optimizations stay
marked stubs for now ("filhaal"), except where a slice proves hardware
evidence. Every agent runs three labelled optimization passes on its own
output (correctness, performance, simplification) before handoff.

| Agent | Owns (entire field, nothing sliced thinner) |
|---|---|
| G1 Tensor library | `third_party/tensor-core/` complete: core, all 19 backend dirs, all CPU variants (x86 14 + ARM/Android/Apple/PowerPC/s390x/RISC-V), optimizer module (necessity-filtered + optimized), build matrix, zero-upstream-name gate |
| L1 Models | all 184 architectures (W0 catalog done; W1 bases → W8 closeout) |
| L2 Vocab+grammar | vocab, both unicode units + generated tables, grammar, schema-to-grammar, trie; GGUF tokenizer DTO |
| L3 Server | full model server (context/http/models/slots/tools/mcp/realtime), UI severance stub |
| L4 MTMD | mtmd core + all 73 projector models + media decode (image/audio/video) |
| L5 Common | shared common layer: chat/Jinja, JSON wrapper decision, sampling, speculative, args/log/download/preset/fit |
| L6 Tests/CI/triage | all 111+ tests, benches, ci run/selection, workflows, labeler + issue/PR label templates adapted to our registry |
| L7 Tools | every tool dir except server/mtmd: measuring tools (perplexity, llama-bench, imatrix, batched-bench, fit-params, tuning) + quantize/tokenize/gguf-split/export-lora/cvector/tts/completion/cli/connect/rpc/results |
| L8 Converters/examples | per-arch converters + gguf-py equivalent (C++20), examples, pocs, scripts, media/models data; TODO-ledger execution office for cross-slice rows |

Self (integrator): branch/worktree protocol per agent (own branch,
merge sequentially with parent build + tests after each), patch ledger,
TODO ledger gates, final verification. Launch happens only on the
operator's next word after this decision record.
