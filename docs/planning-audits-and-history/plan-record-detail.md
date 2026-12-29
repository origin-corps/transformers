# Plan Record — Detailed Record (Grind Method, Defects, Review Flow)

> **Provenance.** Regenerated 2026-12-29 as a faithful distillation of the
> snapshot-mirror planning records: the grind to-do tree (508 lines), the
> master execution plan (268 lines), and the defect tracker (337 lines),
> re-checked against the live tree at HEAD `52f52a5c`. **Live code wins.**
> Every status below carries its snapshot date; a status recorded in
> November or early December is that era's record, not today's claim.
> Re-verify live before acting on any item marked with an era date.

## 1. The grind method (standing rules, distilled faithfully)

Recorded operator rules for execution work:

| Rule | Statement |
|---|---|
| One to-do to 100% | Take one specific to-do, break it into sub-to-dos, and grind that single task until nothing in it is left — research, bugs, problems, security audits, fixes, all of it — before shifting. |
| No subagents for grind steps | The grind queue was executed directly, one step at a time. (Documentation regeneration may delegate; grind execution may not.) |
| Dashboard after every step | Regenerate the telemetry dashboard after every step; the gate must print ALL GREEN before the next step proceeds. A red gate is left red honestly, never hidden. |
| Never weaken a test | A failing test is fixed at the root cause or left failing with evidence; budgets and assertions are never loosened to make a run green. |
| Every claim carries evidence | Command + output + file:line. A claim without a runnable check is recorded as unverified, not as done. |
| Loop ≠ Loop Quantization | Loop Transformers (architecture) and Loop Quantization (Track B quantization) are different things; records must never conflate them. |

Operator reminder recorded with the queue (2026-11-12): the main goal is
the entire Fusion superproject, not quantization alone; the side goal is
maximum quality at exact 1.0 BPW (the implemented 1.5 BPW path is a stepping
stone, and older sections saying "1.5 BPW" are implemented-state facts, not
the goal line); both FP and INT quantization families carry actionable work;
loop quantization had never been implemented anywhere at audit time.

## 2. Session-status snapshots (era records)

### 2026-11-14 session snapshot

| # | Item | Snapshot status |
|---|---|---|
| 1 | L2 codec rewire (69 formats wire-exact, GRP aliases per D-22a) | DONE |
| 2 | L2b M-tier encoder + strict L < M < H ordering | DONE |
| 3 | L2c `Q_1_K_H` pure-ternary tail at exact 1.50 BPW (69-era name; live name `Q_1_K_M`) | DONE |
| 4 | L2d half-format retirement invariants (36 retired / 69 live, 69-era counts) | DONE |
| 5 | T1.2–T1.4 decision memos | PENDING at snapshot |
| 6 | T6.1 NCM appendix read | PENDING at snapshot |
| 7 | README batch 2 line target | Recorded with an exact-at-the-time line count (era artifact) |
| 8 | Archive mining + cross-links | PENDING at snapshot |
| 9 | PDF completeness audit | PENDING at snapshot |
| 10 | Dashboard after every step | DONE that session; standing rule thereafter |

Era gate evidence recorded that day: a full `ctest` run in a dedicated gate
build tree passed every registered test (78/78 in the then-current tree).
That total describes the November tree only; today's registered set is
defined by `tests/CMakeLists.txt` and counted with `ctest -N` on a
configured tree — never carried in prose.

### 2026-11-29 design session snapshot

Decisions D-34..D-50 were recorded in one design day: naming cluster
complete, research cluster complete, implementation wave queued.

| # | Item | Snapshot status |
|---|---|---|
| 1 | Naming: initiative / category / transformer types / Mixture of Extensives / suffix alphabet | DECIDED |
| 2 | ExoSpanFormats 5-bit family | DECIDED |
| 3 | Gate-Lift lifecycle for MX | DECIDED |
| 4 | MX full grid + FP8 pair + mixed 1.75 target | DECIDED (design target count is an era number; live count is in `types.h`) |
| 5 | Hybrid Edge-Seeking Adaptive Allocator | DECIDED |
| 6 | Staircase Contract + cached staircheck | DECIDED |
| 7 | Dominance bar: device classes + zone baselines | DECIDED |
| 8 | `.quant` integrity tag + sparse-outlier design note | DECIDED |
| 9 | Research cluster (7 tasks + NCM appendix) | DONE that session |
| 10 | Implementation wave T-KS1..T-KS8 | PENDING at snapshot (later landed; see ladder detail page for live outcome) |
| 11 | Grill design track | OPEN at snapshot |
| 12 | Research-open ledger | OPEN (permanent by ruling) |

## 3. Track structure (T1..T15, distilled)

| Track | Scope | Snapshot-era notes |
|---|---|---|
| T1 | Loop Transformers research close-out (G/S design note, exit policy, depth-axis picks) | G/S design note DONE 2026-11-13; decision memos pending at snapshot |
| T2 | Traditional Transformers baseline side (market refresh, bench spec) | Open at snapshot |
| T3 | Traditional Quantization / Track A (the ladder) | Wire-magic ruling resolved; 5th-attention KAT verified; security audit 1/10 done; L2 close-out done (all 2026-11-13/14 era records) |
| T4 | Loop Quantization / Track B compute contract | Open; never implemented anywhere (recorded fact, still the honest framing) |
| T5 | Mix Quantization (literature pass + MX ruling) | Open at snapshot |
| T6 | DSpine × NCM merger | Open at snapshot; appendix read pending then |
| T7 | EAIN neuron unit | Research-phase at snapshot |
| T8 | Inferno deep breakdown | Queued after T1–T7 |
| T9 | Cross-cutting (dashboard, verification throughout) | Standing |
| T10 | READMEs to publishable depth | Era line targets recorded under D-31; treat exact-line goals as era records, not live gates |
| T11 | Archive mining into the plan record | Pending at snapshot |
| T12 | Publication completeness audit | Pending at snapshot |
| T13 | Publishable research package | Operator-led |
| T14 | Repository hygiene | Standing |
| T15 | Documentation verification + telemetry | Standing |

The queue's own discipline matters more than any single row: items move to
DONE only with landed code plus a green gate plus evidence, and PENDING
items stay visible in the tree. Nothing is silently dropped.

## 4. Master execution plan — standing rules (G/F/Z/NEW)

Distilled from the master plan's binding-rules table:

| Rule | Statement |
|---|---|
| G-1 | `Q_1` = binary, exact 1.00 BPW. Permanent. |
| G-2 | Ternary lives only in the Q_1 family's +0.50 tier, exact 1.50 BPW, wire == name. (69-era name `Q_1_K_H`; live name `Q_1_K_M` after the suffix shift.) |
| G-3 | `K_L` tier = exact base + 0.25, strictly between base and `K_M`. (69-era wording called these M/H.) |
| G-4 | GRP families follow the identical tier rule. |
| G-5 | Zero BPW violations project-wide: rewire the layout to match the name, never rename the ruler. |
| F-0 | Cancelled work stays cancelled (standalone ternary format; bench rewrite as a format). |
| F-2 | Format count is earned, not padded. |
| Z-0 | Zero dead code / stubs after the operation, except documented-incomplete GPU backends kept honest. |
| NEW-1 | Every format must at least match its industrial counterpart at the same BPW before any dominance claim. |
| NEW-2/3 | Benchmark reference model and ruler-model naming (era record; model names are not engine identity). |

Execution order recorded in the plan: baseline gate → workflow-data
extraction → ladder/registry work (L1..L5) → test migration (T1) → quality
and bench-honesty work (Q1/Q2) → dead-code and casing sweeps (Z1/Z2) →
documentation truthfulness (Z3) → final verification (V1). The shape to
copy is the gating, not the era task IDs.

## 5. Defect flow — how a finding becomes a closed defect

1. **Capture.** Review findings are recorded with severity and source
   location; unverified findings are labeled unverified, never promoted.
2. **Verify.** Each finding is reproduced or source-checked before it is
   called confirmed. The snapshot reconciliation (2026-12-08 era record)
   landed at 44 confirmed findings (6 critical / 13 high / 25 medium) plus
   21 unverified-low items that were explicitly *not* defects.
3. **Revalidate live.** Transformers-side findings were re-checked against
   the December tree: fixed items cite the live site and regression test;
   retired-path items (sibling-workspace sources no longer in the shipped
   tree) are marked retired with the reason, not silently deleted.
4. **Fix + regression.** A fix lands with the test that would have caught
   it. "Fixed" without a regression is recorded as unverified.
5. **Leave honest remainders visible.** Items not yet fixed stay in the
   tracker with severity order. Silence is treated as a defect in the
   process itself.

## 6. A-cluster defects — live-verified state at this page's audit

These five were repeatedly described in older documents as open. The
snapshot tracker's 2026-12-08 revalidation recorded them fixed, and the
live sources confirm the fixes (re-checked 2026-12-29):

| Defect | Live evidence today |
|---|---|
| KV-cache mutex race (`kv_cache.cpp`) | Append path validates layer + K/V shapes/head counts (`validate_layer_locked`/`validate_kv`); async disk flush holds `async_mtx_` through the locked flush |
| Paging pool-size wrap (`inference_paging.cpp`) | Constructor throws `invalid_argument`/`overflow_error` on bad block/pool sizes (around line 269) |
| Generator empty-prompt underflow (`generator.cpp`) | Fail-closed guard at the top of the forward path: empty input returns empty output before any shape math |
| Tokenizer vs/len validation (`bpe_tokenizer_bpe.cpp`) | `UnigramTokenizer::load` bounds-checks header, vocab size, piece length/fields and throws on corrupt files |
| Telemetry hardcoded loss (`core/telemetry.cpp`) | Still present **as an estimate function**: `KVCacheQuantizer::estimated_quality_loss()` returns `0.001f` (around line 284). It is a documented estimate accessor, not a training loss — related reporting must not present it as measured. |

Any document still calling the first four "open" is stale; the fifth must
be quoted precisely (an honest constant in an estimator, not a silent
substitute for a measured loss).

## 7. Quality-defect ledger (B-series, distilled with era dates)

| ID | Defect (snapshot wording, condensed) | Recorded outcome |
|---|---|---|
| Q-1..Q-3 | Plain Q_12/Q_6/Q_3 scale fits suboptimal | Fixed by the shared true-MSE scale search (D-12); measured improvements recorded 2026-12-08 (era measurements) |
| Q-4 | Q_G_12 budget formula suspicion | Verified exact-budget across sizes; no violation |
| Q-5 | Q_12 K-tier quality | Fixed by the same fit class; adjacent-pair significance remains owned by the staircase verifier — no claim made here |
| Q-6/Q-9 | MX mixes behind plain at matched BPW; MX inversions | Resolved by ruling: D-13 quarantine (14 ids), no competitive claim; overhaul is gated programme work |
| Q-7 | Q_G_12 worse than Q_G_8 (inversion) | Fixed; inversion gone in the 2026-12-08 real-weight measurements (era record) |
| Q-8 | Q_G_16_K_* name/wire disagreement | Fixed: name == nominal == wire at every live point |
| Q-10 | Comparison bench printed hardcoded victory text | Fixed: verdicts are data-driven from measured BPW |
| Q-11 | Ternary wire delivery | Delivered as `Q_1_K_M` at exact 1.50 (live name); measured wins vs the b1.58 reference recorded 2026-12-08 (era measurements) |
| Q-12 | Q_1 vs 1-bit reference | Measured win recorded 2026-12-08 (era measurement) |

Snapshot-open remainders recorded in the tracker (re-verify live before
acting): an MSVC compiler-flag definition item, and a per-forward FP8
requantization performance item whose safe caching needs weight versioning.

## 8. Security-audit flow (1/10 era record)

Ten audits were planned; audit 1 (quant wire path) is recorded DONE with
fixes: per-magic size gates plus a header-bounds guard in the `.idx`
reader, writer validity asserts (`write_block`/`write_format_table` throw
on invalid/retired ids), and a MoE format-table label correction. The
regression gate for that audit is the wire-corruption test suite. Audits
2–10 (MX enforcement, generation paths, Inferno memory safety, dead code,
bench honesty, import paths, install-header, label reads) were open at
snapshot time with queue positions — the honest count today is "1 of 10
complete" unless a later audit record says otherwise; check the audit
register before quoting progress.

## 9. Verification gates (shape, updated to today's commands)

```powershell
cmake -B build-norm -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-norm
ctest --test-dir build-norm -C Release --output-on-failure
ctest --test-dir build-norm -C Release -N   # registered total lives here, never in prose
```

Strict-budget rule carried from the master plan: tail blocks get zero
alignment slack; byte allowances that hide overruns are defects, not
conveniences. Dashboard gate: after every grind step, regenerate and
require ALL GREEN (or report the red gate honestly with its evidence).

## 10. How to use this record

- **Acting on an old item?** Re-derive its live site first; line anchors in
  snapshot records drift (this page's A-cluster table is the worked example).
- **Closing an item?** Land code + regression + gate evidence, then update
  the tracker row — never the reverse order.
- **Quoting a number?** Attach its era and its command. A number without a
  datum is an anecdote.
- **Conflict between this page and live code?** Live code wins; fix this
  page in the same change.
