# llama.cpp / quant-tensor Migration — Baseline (Slice A foundation)

Status: foundation slice on branch `feat/llama-provenance-foundation`
(base: `origin/main` @ `6c00b58`). No upstream code imported yet.
Operator decisions and full discussion record:
`report/llama-migration-discussion-2026-12-06.md` in the Fusion
superproject (Decisions D-a…D-j, ND resolutions, Turns 12-23).

## Pinned bases

| Component | Pin |
|---|---|
| llama.cpp | `4f96610ea3b7f35e27e16664dd5f3ece21cde843` (2026-12-06, reference `_ref/llama.cpp`) |
| quant-tensor (standalone, synced into llama.cpp pin) | `4b326040f9303c302abf1ab9703261be2286b167` (reference `_ref/quant-tensor`) |
| Transformers-Fusion base for this slice | `origin/main` @ `6c00b58b5302935aff414f900fe912c048f3000f` |

Standalone quant-tensor @ pin builds on this host (Ninja+clang, Release, target
`quant-tensor`: `quant-tensor-base`/`quant-tensor-cpu`/`quant-tensor` shared libs linked) — smoke evidence
from the foundation session; Fusion-tree integration has not started.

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
- Models/vocab/grammar/server/mtmd (audio+video), tests (111 in `tests/` tree
  at `2ed8d09`, recount pending at new pin), benches, `ci/`, `examples/`,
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
