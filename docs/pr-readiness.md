# Push/PR readiness — feat/llama-provenance-foundation (integrator) + slices

Status of the integrator branch and its slices for a future push to `main`
and PR. Prepared by the `slice/final-closure` slice (final wave part 8,
closure + final-phase readiness pack) on base `ed940df`. This updates and
supersedes the earlier `slice/context-seam` snapshot at `3d4b53d` (41 ahead
of `origin/main` then). Nothing here was pushed; no PR was created. All
statements below are from local git/test evidence recorded in this slice,
not from a push.

## Branch state

- This slice's base: integrator commit `ed940df` ("merge(backends): 8 new
  honest registrations + 28-concept union matrix (zero unlisted)").
- `ed940df` vs `origin/main`: **77 commits ahead**
  (`git rev-list --count origin/main..ed940df`).
  `git diff --shortstat origin/main...ed940df` →
  2162 files changed, 997260 insertions(+), 198 deletions(-).
- Integrator branch `feat/llama-provenance-foundation` (worktree
  `.ztmp/wt-slice-a`) is **3 commits ahead of `ed940df`** at `a79dba6`
  tip lineage: `a79dba6 docs(final): divide all remaining work into 8
  parts` plus the hf-wave merge `e22dd58`/`053a944` (shared HF
  config/tokenizer spec readers). Those commits are not in this slice's
  base and were not used as evidence for ledger closures here.
- This slice: worktree `.ztmp/wt-final`, branch `slice/final-closure`
  from `ed940df`, one Conventional Commit on top (see "This slice").
  Build dir: `.ztmp/build-final` (Ninja, Release, clang/clang++,
  `QUANT_TENSOR_CORE=ON`, `QUANT_BUILD_ADAPTERS=ON`,
  `QUANT_FUSION_MTMD=ON`, `-j1` builds only).

## This slice (slice/final-closure) — deliverables

1. **Ledger wave 2** (`docs/llama-todo-ledger.jsonl`,
   `docs/llama-todo-ledger-summary.md`, `scripts/llama_todo_ledger.py`):
   all 992 rows rechecked against the `ed940df` tree (marker-index scan
   over the Fusion tree, docs excluded; 429 open rows matched to carried
   TODO text at a current file:line, the rest rechecked against the
   landed `3d4b53d..ed940df` diff). Every non-null closure now carries
   `wave` + `checked_at_commit=ed940df` provenance (enforced by
   `--check`). Counts after wave 2:
   - C1 `closed_verified`: **6** (unchanged count; the 2 vocab C1 rows
     had their evidence pointers refreshed to current line numbers)
   - C2 `implemented_unverified` (still open): **8** (was 5)
   - C3 `open_pending`: **967** (was 974)
   - C4 `wontfix`: **11** (was 7)
   - Closures executed (C1+C4): **17**; still open (C2+C3): **975**
   Status changes executed this wave (9 rows):
   - C3→C2 (implemented, verification missing/banned): `L8-0554`
     (SPM/BPE common parts now share one Vocab dispatch),
     `L8-0601`/`L8-0602` (common per-layer functionality exists as the
     Fusion dense backbone), `L8-0960` (test_grammar_parser no longer
     includes libllama sources; execution unverified under grammar ban).
   - C2→C3 (correction): `L8-0794` — its TODO text is still carried
     verbatim at `src/model_server/model_context.cpp:4696` in the
     `ret < -1` error branch; the slot-state update it asks for is not
     implemented at that site.
   - C3→C4 (fixture/payload strings, wave-1 precedent): `L8-0928`–`L8-0931`
     (todo-tool payload labels in upstream
     `scripts/server-test-parallel-tc.py`).
   Cluster rechecks with **no status change** (evidence refreshed, work
   genuinely still open — not closures): sampler leaves (7 leaves now
   pinned by `test_fusion_sampler_numerics` at `c2fcfd7`, but
   min-p/typical/infill remain flagged at
   `fusion_core_seam_bindings.cpp:10-11`, so `L8-0553` stays C2);
   vocab sessions (UGM still ignores `metaspace_prepend_scheme`,
   `vocab.cpp:11-12,995-998`, so `L8-0564` stays C3; SPM honors it at
   `:1618-1644` with no scheme-specific test, so `L8-0563` stays C2);
   executor ops (gated relu_sqr still loud-fails at `arch_graph.cpp:647`,
   so `L8-0464` stays C3; KV/recurrent cache files still not ported
   whole — the parallel KV slice is not merged and is not evidence);
   context seam (`test_fusion_context_path` passes, but FusionContext
   is single-position, `fusion_context.h:10-14`; upstream
   `llama_context`/`llama.h` items stay open); tools gaps (RPC backend
   TODOs still carried in `rpc-backend.cpp:1011,1189,2864,2954,3095`;
   server TTS TODO still at `model_context.cpp:2075`); grammar rows
   (memory caps landed in `aa7f820` are engine bounds, not schema
   semantics — `exclusiveMinimum`/`uniqueItems` rows stay C3, static
   evidence only).
   Gate: `scripts/llama_todo_ledger.py --check` → exit 0 ("check OK:
   summary reconciles with JSONL; every closure carries
   evidence+reason"), `--refresh-summary` regenerated the summary.
   Optimization passes on the ledger tooling: (1) correctness —
   `--check` now requires `wave`+`checked_at_commit` on every closure;
   (2) performance — seed `scan()` skips marker-free files with one
   whole-text marker search before line splitting (fixture-verified
   equivalent); (3) simplification — one `closure_counts()` helper
   shared by summary rendering and check/report.
2. **Final-phase grammar runner (prepared, NOT executed)**:
   `scripts/grammar_final_run.ps1` (PowerShell; tracked via a
   `.gitignore` `!scripts/grammar_final_run.ps1` exception, following
   the `check_regression.ps1` precedent — operator to confirm at push).
   Implements `docs/grammar-integration-memory-method.md` §6: verifies
   the `RESOURCE_LOCK "grammar_mem"` registration
   (`tests/CMakeLists.txt:219`), builds `-j1`, runs parser+portable
   canaries first, integration last, with Job Object
   (`JOB_OBJECT_LIMIT_PROCESS_MEMORY` + kill-on-close) attempted first
   and the §6 polling monitor-and-kill as fallback, peak-working-set
   capture, per-step timeout, and halt-on-first-failure.
   **Default mode invokes no build and no grammar test** (plan/list
   only, exit 0 — dry-verified). Execution requires
   `-Execute -AcknowledgeBanLifted`; `-Execute` alone exits 2 having
   run nothing (dry-verified); `-WhatIf` prints every command and runs
   nothing (dry-verified). No grammar test was executed by this slice.
3. **This readiness pack** (this file) + telemetry record below.

Targeted build/test evidence for this slice (`.ztmp/build-final`,
`-j1`, direct binary runs; no grammar tests, no `test_fusion_seams`):

- `test_fusion_sampler_numerics` → ALL OK (exit 0)
- `test_vocab_sessions` → all checks passed (exit 0)
- `test_vocab_synthetic` → all checks passed (exit 0)
- `test_fusion_context_path` → ALL OK (exit 0)
- `test_arch_executor` → ALL OK (exit 0; incl. rope/attn/ssm/recurrent/MoE cases)
- `test_arch_models` → all checks passed (exit 0)
- `test_hf_converter` → all checks passed (exit 0)

## Telemetry gate (superproject, recorded honestly)

- Present at fusion root: `.plan/telemetry/gen_dashboard.py` — ran from
  the superproject root (`C:\Users\thaku\Workspaces\fusion`), exit 0,
  writing `.plan/telemetry/DASHBOARD.md`. The generated dashboard file
  was then restored (`git checkout`) so this slice leaves no
  superproject changes; the gate result recorded here is from that run:
- **Gate: RED** — 7 of 8 plan verifiers PASS (`verify_step1`,
  `step2_fix2`, `step3`, `step3_subanchors`, `verify_step5`,
  `step6_audit`, `arxiv_recheck`); `staircheck.py` FAILs (exit 1,
  "no fake PPL; no claim; run full sweep on real weights + WikiText-2…").
  The staircheck failure is a superproject quality-ladder verdict (needs
  a real-weights sweep), not a failure of this slice's transformers
  worktree diff; it is recorded RED, not waived.

## Full-ctest (excluding grammar) result

- **Not run by this slice.** The slice gate was targeted builds/runs
  only (above), and the hard rules forbid executing `test_fusion_seams`
  and all grammar tests this wave.
- Earlier integrator evidence (read, not re-run; from the context-seam
  snapshot): `.ztmp/build-full-ctest/` logs dated 2026-12-07 17:05 IST
  were internally inconsistent (`LastTestsFailed.log` named
  `test_adapter_bridges` while `LastTest.log` tail showed it passing).
- Blocker unchanged: before any push, the integrator must produce one
  clean recorded full-ctest-excl-grammar/seams summary and reconcile
  the `test_adapter_bridges` log discrepancy.

## Operator rule: exclude *.py from the main push

Operator rule: exclude `*.py` when pushing to `main`. Tracked `.py`
files on the branch at `ed940df` (`git ls-files '*.py'`):

- `scripts/llama_todo_ledger.py` (`.gitignore` exception `!`)
- `ci/gen_ctest_exclusions.py` (`.gitignore` exception `!`)
- `tests/model_server_smoke.py`
- `tests/model_server_generation_smoke.py` (new since the `3d4b53d` snapshot, `5c11b17`)
- `tests/model_server_gguf_generation_smoke.py` (new since the `3d4b53d` snapshot, `1719c66`)

Note: `.gitignore` globally ignores `*.py`/`*.ps1` with `!` exceptions
for the ledger/ctest-exclusions scripts; the three `tests/*.py` files
are tracked despite the ignore. This slice adds one tracked `.ps1`
(`scripts/grammar_final_run.ps1`, `!` exception added). Open decision
for the operator/integrator before push: whether "exclude *.py" means
all five `.py` files repo-wide (and whether the new `.ps1` runner is
also excluded), and by what mechanism (drop from the push range vs.
remove from the tree). No `.py` file was removed by this slice; the
ledger script gained only the wave-2 passes listed above.

## Remaining operator-gated items (verbatim-honest)

1. **Grammar final lift.** The operator ban on grammar-test execution
   is still in force for this wave. This slice prepared and dry-tested
   `scripts/grammar_final_run.ps1` only. Final-phase execution
   requires the operator to lift the ban and run
   `-Execute -AcknowledgeBanLifted`; until then `test_grammar_integration`
   has not been run at `ed940df` and no grammar row is claimed verified
   by execution (grammar ledger rows carry static evidence only).
2. **mmproj files / real weights.** MTMD real-weights verification and
   fusion-tts real-voice output remain gated on real backbone + mmproj
   weights (synthetic/harness evidence only at `ed940df`;
   `docs/mtmd-runtime-verification.md`, `tools/fusion/tts.cpp` header).
3. **Backend SDKs/hardware.** 14 tensor-core backends are
   `source-complete-host-blocked` and WebGPU/HRX `incomplete-source`
   on this host (`docs/backend-verification-matrix.md`); the 8 new
   registrations (`d34e616`) are unverified on hardware. Verification
   needs the respective SDK/GPU hosts.
4. **Push order.** No push, PR, label, or remote change has been made
   by this slice (explicitly forbidden this wave). Push requires an
   explicit operator order, the `*.py` exclusion decision above, and
   the integrator's merge order below.
5. **Clean full-suite evidence.** One clean full-ctest aggregate
   (excluding grammar and `test_fusion_seams` per wave rules) recorded
   by the integrator, reconciling the `test_adapter_bridges` logs.
6. **Superproject telemetry Gate: RED** (staircheck, see above) —
   remains the superproject owner's gate to clear with a real-weights
   sweep; not cleared by this slice.
7. Fusion-root D-55 session-report filing is the integrator/session
   owner's step; this slice was constrained to its own worktree and
   reports through the parent session.

## Merge-order map for the integrator (parallel slices)

Merged into `ed940df` already (wave 1+2, do not re-merge): sampler
numerics (`c2fcfd7`), ledger closures wave 1 (`3963e75`), backends
verification matrix (`2fde202`), vocab sessions (`6b29315`), context
seam (`cd2de26`), grammar-mem caps (`aa7f820`), mtmd runtime harness
(`0020654`), tools gaps (`f616340`), executor ops (`ce1321f`),
converters + archs (`3f49f95`, `26c811f`, `f4292b7`, `2db2f26`),
server generation + loader (`5c11b17`, `1719c66`), mtmd text glue
(`ba267dc`), backends expansion (`d34e616`).

On the integrator branch but **not** in `ed940df`:
`feat/llama-provenance-foundation` tip `a79dba6` lineage (+3: final-wave
parts doc + hf-wave merge `e22dd58` of `053a944`). This slice's
`slice/final-closure` branches from `ed940df`; merge it onto the
integrator tip (docs/tooling-only diff: ledger JSONL+summary, ledger
script passes, grammar runner `.ps1`, this file, `.gitignore`
exception — low conflict expected, but ledger JSONL will conflict if
another slice also edits closure rows).

Parallel final-wave slices branched at/after `ed940df` (in flight at
pack time; their eventual commits are not evidence in this pack):

| Branch | Tip / ahead of `ed940df` | Base | Note |
|---|---|---|---|
| `slice/final-closure` (this slice) | `ed940df` +1 | `ed940df` | ledger wave-2 + grammar runner + this pack |
| `slice/hf-wave` | `053a944`, +1 | `ed940df` | already merged into integrator feat tip (`e22dd58`); verify, don't re-merge |
| `slice/ggml-todos` | `a79dba6`, +1 | `ed940df` | tip is the final-wave parts doc so far |
| `slice/kv-cache-full` | `a79dba6`, +1 | `ed940df` | KV work; tip is the parts doc so far |
| `slice/quality-audit` | `a79dba6`, +1 | `ed940df` | tip is the parts doc so far |
| `slice/alternatives-tools` | `ed940df`, +0 | `ed940df` | branch created, no commits yet |
| `slice/mtmd-complete` | `ed940df`, +0 | `ed940df` | branch created, no commits yet |

Older branches needing an explicit integrator decision (not part of
the final-wave merge unless revived): `ci/fix-p1-avx512-ci-p1`
(+3, based on old `0e8cdbd`, 127 behind `ed940df` — math/CI fixes that
need a rebase), `slice/g1-tensor` (+8, 91 behind), `slice/l1-models`
through `slice/l8-convert` (+7..+12 each, 91 behind — largely
superseded by the wave merges above).

Suggested order (integrator decides; nothing here was executed):
1. `slice/final-closure` onto integrator tip (ledger/runner/docs).
2. Confirm `slice/hf-wave` content via the existing `e22dd58` merge.
3. The remaining final slices (`ggml-todos`, `kv-cache-full`,
   `quality-audit`, `alternatives-tools`, `mtmd-complete`) as they
   land, each merged/cherry-picked onto the integrator tip with its
   own gate evidence; re-run ledger `--check` after any slice that
   touches ledger rows, and targeted (non-grammar) tests for code.
4. `ci/fix-p1-avx512-ci-p1` only after rebase onto the merged tip.
5. Push/PR only on explicit operator order, after the `*.py`
   decision, the clean full-ctest aggregate, and (if the operator
   wants grammar evidence in the same push) the final-phase capped
   grammar run.
