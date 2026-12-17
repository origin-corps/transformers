# PROGRESS — transformers (TF scope; formerly transformers-fusion)

> Session: **Fusion Smash**. Scope: `transformers/` + `review-tracking/` (TF hissa).
> Rules: SOLO only (no subagent/Workflow). Every claim carries proof: command + output + file:line.
> Companion docs: `docs/operation-clean/{PLAN,LADDER,DECISIONS,WORKING-TREE}.md`, `review-tracking/DEFECTS.md`.
> Append-only. "Done" = test passed AND logged with evidence.

## Goal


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
>    complete all of it - grind method (`.plan/telemetry/TODO-TREE.md`), dashboard after every
>    step (`.plan/telemetry/DASHBOARD.md`).
Operation Clean on transformers-fusion: 69-format quantization ladder (name == nominal == wire BPW
on the .0/.25/.50 grid), zero memory-safety bugs, zero dead code, honest benches — then the
TF-side review findings (R1-R3) fixed to 100%.

## Done

- **Master-plan Step 1 — uncovered-source coverage audit (2026-11-10).** Read the 8 documents this
  project had never reconciled: `SPEC-INFERNO.md`, `review-tracking/{DEFECTS,MASTER_PLAN}.md`,
  `docs/operation-clean/{PLAN,LADDER,DECISIONS,WORKING-TREE}.md`, `transformers/PROGRESS.md`.
  Wrote **§10X** into the architecture master plan — a **117-row coverage map** (one row per source
  heading, machine-checked) + a **13-item gap list**; corrected the plan's stale **§9b.1**; added
  **§9b.2 "both quant tracks"** (the implemented ladder vs loop-aware PTQ) and **7 new Phase-0 to-dos**.
  Check: `.rea-tmp/verify_step1.py` → **ALL CHECKS PASSED** (117/117 headings, 13/13 gaps, 0 orphans).
  **Also corrected two stale records in this file** (L4 is fixed; the 60-vs-69 conflict is answered).
  Plan: 227,725 → **265,955 bytes**, 1,958 → **2,246 lines**.

- **Master-plan Step 2 — KAT inventory re-derived from disk + a 7th CRITICAL defect (2026-11-10).**
  Rebuilt **§2.1b.1** by scanning the tree (`.rea-tmp/step2_kat_scan.py`, `step2_kat_classify.py`,
  `step2_read_sites.py`). **Three of the plan's own claims were wrong:** (a) `src/code_gen/` does not
  exist — the JIT generator is one file, `src/trainer/code_gen.cpp` (1,255 lines); (b) *"18 of 20 GPU
  backends"* — `src/backend/` has **20 files** but only **4** carry a fused attention implementation
  (`gpu_compute_cuda.cpp:296`, `gpu_compute_hip.cpp:187`, `gpu_compute_vulkan.cpp:1578`,
  `gpu_compute_full.cpp:318`), and the Vulkan one is an **honest CPU fallback**, not a GPU kernel
  (`:1585` *"SPIR-V not implemented (REAL ONLY): CPU fallback, perf-invalid"*); (c) `src/math/math.cpp:232`
  is a **generic elementwise softmax**, relabelled CORE -> SUPPORTING. **NEW CRITICAL (7th):** the
  JIT-emitted `quant_attention` **overflows a stack buffer** for `seq_len > 2048` — the generated buffer
  is `float scores[min(seq_len, 2048)]` (`code_gen.cpp:236`) but three loops run `j < seq_len`
  (`:237`/`:263`/`:267`) and write `scores[j]` (`:258`/`:264`/`:267`); the only caller (`:825`) passes
  `spec.M` **unclamped** and `tests/test_code_gen.cpp:43` only ever uses `seq_len=8` => **the overflow
  path is untested**. It is a **memory-safety defect**, not a capability cap (gate **V20**).
  Check: `.rea-tmp/step2_fix2_verify.py` -> **STEP 2 ALL CHECKS PASSED**.

- **Master-plan Step 3 — every line anchor re-verified against disk (2026-11-12).**
  Resolved **153 unique `file:line` anchors + 79 bare `:NN` continuation references** against disk
  (multi-root index: `transformers/`, the archived CodeFusion monorepo, the workspace).
  **153/153 and 79/79 resolve.** **Eight claims were wrong and are now fixed:** `transformer.h:116-118`
  -> `:119-122`; `gpu_compute_vulkan.cpp:1799` -> `:1578`; `session-query/.../extraction.ts` ->
  `packages/session-query/session-query/src/extraction.ts`; `src/code_gen/` ->
  `src/trainer/code_gen.cpp` (twice); `run_with_timeout` `:1434` -> `:1437`; `serve.cpp:118` ->
  `src/server/http_server.cpp:367`; `god-runtime.ts` -> `packages/cf/src/mad/core/god-runtime.ts`;
  `types.ts:1222` -> `packages/cf/src/mad/types.ts:1222`. Check: `.rea-tmp/step3_verify.py` ->
  **0 problems**; `.rea-tmp/step3_subanchors.py` -> **0 out of range**.

- **Master-plan model identity + full rename wave — user ruling, 2026-11-12.** **Benchmark model =
  DeepSeek V4.1 Flash** (`deepseek-v4.1-flash`; the machine-readable block still said `qwen-3.8-27b` —
  fixed). **The ruler model we train = `sol-4-flash` ("Sol 4 Flash")** — rename chain
  `innova-x-1.1-4b` → `klawde-5-sol-4b` → `sol-5-flash-4b` → `sol-4-flash`, applied across **all 10** plan sites **and**
  in `review-tracking/MASTER_PLAN.md` (**NEW-3** and **M2**). **Both legacy strings were renamed in
  that wave** (user: *"Sab rename hoyega!"*): **`SolIDX`** ← `InNovaIDX` (the `.idx` legacy magic —
  `include/quant/quant_format.h:206`, `src/codec/quant_format.cpp:640/680/687`; the reader branch
  matched `SolIDX`, 7 B incl. NUL — old 10-byte `InNovaIDX` files no longer parsed; pre-rename code
  in `fusion/.plan/.rea-tmp/`) and **`tracesol`** ← `traceInnovas`
  (`scripts/plot_comparison_charts.py:149`). The live writer magic `Transformers-FusionIDX` (22 B) was
  **untouched**. **The wire-magic half of this wave was superseded on 2026-11-13 by D-30** — see the
  correction bullet below; `tracesol` stays as a cosmetic Plotly series name.

- **Wire-magic identity correction — D-30 (2026-11-13).** The 2026-11-12 rename of the legacy
  `.idx` magic to `SolIDX` is **reverted**. A model name is not an engine wire identity. The engine
  `.idx` reader now accepts only **`Transformers-FusionIDX`** (22 B, current) and
  **`TransCenderIDX`** (15 B, the engine's former name — "formerly known as"), and rejects
  `SolIDX` and `InNovaIDX`. `SolIDX` (7 B incl. NUL) is documented as a **reserved model-manifest
  magic** in `docs/codec-and-model/MODEL_MANIFEST.md`; no engine consumer accepts it. The reader's minimum size is
  **23 B** (15 B legacy magic + 8 B header), and every early return after ownership transfer now
  nulls `data_` as well as `mapped_file_`. `tests/test_sha256_corrupt.cpp` gained Test 8:
  `TransCenderIDX` decodes, `SolIDX`/`InNovaIDX` are rejected. `InNova` (the pre-rename model
  family, now `Sol` / `sol-4-flash`) and `InNovaIDX` (the pre-rename wire magic, now retired) are
  documented **legacy names**, never current identifiers. Proof:
  `build-norm/tests/test_sha256_corrupt.exe` -> **28 tests, 0 failures, exit 0**;
  `SHA256_TEST_LOG.md` regenerated.

- **Master-plan Step 4 — the seven remaining trees audited (2026-11-12).**
  Wrote **§10Y** (10Y.1-10Y.8) with the grep command and its output for every path. **Clean (0 hits):**
  `src/gle/` (2 files / 406 lines), `inferno/` (5 / 1,324), `scripts/` (9 / 1,098), and the **CodeFusion
  monorepo** — 2,713 source files, **0** implementation-shaped hits (its 5,183 raw grep hits are base64
  hashes in `package-lock.json`, minified CSS and LaTeX prose). **Not clean:** `src/core/telemetry.cpp`
  holds a `KVCacheQuantizer` whose `estimated_quality_loss()` returns a **hardcoded `0.001f`** and is
  **printed** at `:321` — a constant presented as a measurement (**new high-severity defect**, gate
  **V28**), and a duplicate of the real, tested `Q4KVCache` (`src/model/kv_cache_quant4.cpp`, 420
  lines). **New sweep site:** `src/server/production_core.cpp:162` (serve-time attention shape).
  `tests/` is **not** clean and should not be — 435 hits over 40 of 77 files: it is the **conformance
  surface** (`test_protected.cpp:134`, `test_simd_math.cpp:110-124` softmax parity,
  `test_gpu_capability.cpp:29/300` the **fail-loud** contract, and the attention-projection parameter
  enumeration in `test_quant_mix.cpp` / `test_trainer.cpp` / `test_training.cpp` = the **Track-A** test
  surface). Also promoted the dangling **§10M** (9 references, no such section in this plan or in
  DEFECTS.md) into a **real defect register**. New gates **V28**, **V29**.

- **Master-plan Step 5 — the eight open decision gates closed (2026-11-12).**
  Wrote **§6.1** with **D-1 … D-8**, each with the evidence that decided it: the 32× speed bar
  (**D-1** -> §7 #8 + **V30**), the 24-backend fail-loud contract (**D-2** -> §7 #9 + **V31**), the
  training-engine scope (**D-3**), the two missed sweep sites (**D-4**), MTP-vs-DSpine (**D-5**,
  sequenced: MTP Phase 6, DSpine Phase 6c), the decisions model (**D-6**), the modality matrix
  (**D-7**), and the Operation Clean quality gates (**D-8** -> **V28**/**V32**/**V33**). Also **split the
  colliding id namespaces**: Operation Clean's rules are now **`OC-G-1..OC-G-6`**, this plan's audit
  gaps **`GAP-1..GAP-13`** — *"G-5"* used to mean both *"zero BPW violations"* and *"MTP is absent"*.
  Check: `.rea-tmp/verify_step5.py` -> **STEP 5 ALL CHECKS PASSED (62 checks)**.

- **Master-plan Step 6 — final whole-plan verification, and the master-plan loop CLOSES (2026-11-12).**
  **Corruption scan clean:** 0 U+FFFD, 0 mojibake sequences, 0 control characters, 0 double-encoded
  sequences, 0 corruption markers. **Phase-0 audit: 0 untagged bullets** — all **33** now carry an
  explicit status tag (**12 RESOLVED / 15 OPEN-DECISION / 2 OPEN-RESEARCH / 1 OPEN-DESIGN / 2
  OPEN-UNKNOWN / 1 OPEN-ACTION**) and a **Phase-0 status ledger** table was added to the plan's §11, so
  nothing is silently open. **arXiv: 67/67 ids live-re-resolve** (HTTP `HEAD` on `arxiv.org/abs/<id>`;
  the arXiv *API* was returning HTTP 429 from this host). **Structural:** H2 sequence contiguous and
  complete, backticks balanced, §10M / §10X / §10Y / §6.1 / §16 all present.
  Checks: `.rea-tmp/verify_step1.py` **ALL CHECKS PASSED** · `step2_fix2_verify.py` **STEP 2 ALL CHECKS
  PASSED** · `step3_verify.py` **154/154 anchors, 0 problems** · `step3_subanchors.py` **79/79, 0 out of
  range** · `verify_step5.py` **STEP 5 ALL CHECKS PASSED (62 checks)** · `step6_audit.py` **STEP 6 AUDIT
  PASSED**. The master plan is now **implementation-ready**: §6.1 decisions **D-1…D-8**, §7 proof targets
  **1-9**, §14 gates **V1-V33**, §10M defect register, §10Y tree audits, §10X 117-row coverage map.
  **No implementation code was touched — the "Go." gate stays closed.**
- **2026-11-12 — post-loop audit (MCode session `mvs_022061eb8f2c428697f43df4a5fd8d9f`).** The session
  died without answering its final instruction, and re-running *its own* verifiers found four things
  claimed but not landed. **(1)** `verify_step5.py` was **red**, not green — it still expected
  `klawde-5-sol-4b` and the pre-move `fusion/review-tracking/MASTER_PLAN.md`; its repair script was saved
  to the **old** `fusion/.rea-tmp/` and never executed. Re-pointed, made name-agnostic
  (`TRAIN_ID`/`TRAIN_DN` constants), now **65 checks green**. **(2)** The ruler model is renamed **again**
  — exact name **`Sol 4 Flash` / `sol-4-flash`**, no `4B`/`4b` in the id or the display name (user
  ruling 2026-11-12 14:23). Applied to the master plan, `review-tracking/MASTER_PLAN.md` **NEW-3 + M2**
  and this file; the earlier *Sol 5 Flash* name is recorded as superseded, and the verbatim user quote
  is annotated rather than rewritten. Parameter-count statements (`4B parameters, 1.5 BPW`) stay — they
  are facts, not names. **(3)** `src/backend/igpu_zero_copy.cpp:1127`
  `IGPUZeroCopyTrainer::forward_attention` **is** an attention implementation (inline max/`exp`/`sum`
  softmax) — the plan's "the other 16 are primitive-only" was **false**; the split is
  **4 fused + 1 composed + 15 primitive-only**, and **D-4**/**GAP-4** now carry the third missed site.
  **(4)** The `InNovaIDX -> SolIDX` rename had missed `install_test/include/quant/quant_format.h` and had
  left *"10 = legacy SolIDX"* in both headers (`SolIDX` is 6 chars + NUL = **7**); comments corrected and
  the reader's legacy minimum size fixed (**18 -> 15**, it was sized for the old 10-byte magic) at
  `src/codec/quant_format.cpp:686`. *(Superseded 2026-11-13 by D-30: the `SolIDX` wire alias is
  retired; `TransCenderIDX` is the only accepted legacy engine alias and the minimum size is 23 B.)*
  **arXiv re-verified two ways:** in-app browser, **9/9** render with
  matching titles (all `2611.*` + the `2610.*` loop/quant ids), and `urllib` HEAD, **67/67 HTTP 200**.
  All verifiers re-run green: `verify_step1` ALL PASSED · `step2` ALL PASSED · `step3_verify`
  **156/156 anchors, 0 problems** · `step3_subanchors` **85/85** · `verify_step5` **65 checks** ·
  `step6_audit` PASSED. Nothing deleted; 7 stray artefacts moved from `fusion/.rea-tmp/` into
  `fusion/.plan/.rea-tmp/`.

- **2026-11-12 — workspace rename sweep + deleted-docs archive + full re-verification
  (merged from both DeepAI threads).** Folders renamed `code-fusion/` → `code/` and
  `transformers-fusion/` → `transformers/`; remotes now `origin-corps/{code,transformers}.git`.
  **Path-shaped references swept across 93 live files** (verbatim quotes / alias-vocabulary table /
  historical evidence dumps untouched; backup `.plan/.rea-tmp/rename-sweep-backup-20261112-182006/`).
  `.plan/_archive/` populated (288 files, reference-only; `InNova.png` stays deleted per ruling).
  All 7 plan verifiers re-run exit 0: step1 **117/117 · 13/13 gaps** · step2 **PASSED** ·
  step3 **156/156 anchors, 0 problems** · subanchors **85/85, 0 unresolved** · step5 **65 checks** ·
  step6 **PASSED** · arxiv **67/67**. Sonar/Zenix effort-slider decisions parked
  (DECISIONS.md D-24…D-26). **No implementation code touched.**

- **2026-11-14 — L2 codec track COMPLETE (L2 + L2b + L2c + L2d).** All 69 live formats are
  wire-exact; GRP bases `Q_G_2..Q_G_24` are byte-identical aliases of plain `Q_2..Q_24` (D-22a;
  `Q_G_1` keeps its binary slot codec). K-tier wire is `[L payload][signed per-span DC
  corrections]`, with H's q width resolved adaptively from the region size. Two real ordering
  bugs found and fixed: the GRP correction quantum (span-32 probe `nz=0/8`, 0.000% gain →
  `2^(B+3)` gives 0.689%) and the `n=48, b=1` H-span coverage bug (H was 17.785% worse; adaptive
  width `[9,16]` now always funds M's span count). New tests: `test_tier_order.cpp` (433 lines;
  strict `L<M<H`, `4/66` allowed b=24 float-floor ties, aggregate strict everywhere) and
  `test_ternary_tail.cpp` (348 lines; exact `ceil(1.5n/8)` bytes for n=1..512, n=256 = 48 B with
  232 trits + 24 slots, prefix-identical `Q_1` fallback below n=12, truncation-safe). L2d pinned in
  `test_format.cpp` (exactly 36 invalid ids of 105, exact retired set, `format_is_half` false).
  Gate: **`ctest --test-dir build-gate -j 4` → 78/78 passed, 0 failed, 97.00 s**; fuzz
  **69/10052/693588/0**; audit **BPW violations: 0**. Full record:
  `.plan/docs/operation-clean/L2-CLOSEOUT.md`, ruling D-32, contract LADDER.md §L2 tier wire.

## Next

| # | Step | State |
|---|---|---|
| 0 | Build reality check | **done** — cmake 4.3.1-msvc1, ninja 1.13.2, clang 22.1.7, HEAD f73ba4d |
| 1 | P0.1 findings reconcile | pending |
| 2 | S1 sc_f[256] overflow | pending |
| 3 | S2 quant_6k tail overrun | pending |
| 4 | S3 kill +1 allowance | pending |
| — | **L4** | **FIXED — verified 2026-11-10** (all four clamp sites now call `wire_format_valid()` / `legacy_format_id_remap()`; the old predicate survives only in comments). **Do NOT redo it.** |
| — | L1 | **ALREADY DONE by another session** (types.h:146-166) — verify, don't redo |
| — | **L2** | **DONE 2026-11-14** — wire rewire + M/H tier encoders + ternary `Q_1_K_H` landed; `test_tier_order` / `test_ternary_tail` new and green; full record `.plan/docs/operation-clean/L2-CLOSEOUT.md`, ruling D-32. **Do NOT redo it.** |
| — | L3 | partially done (format_registry.h/.cpp modified) — verify |
| — | **Master-plan Step 2** | **done 2026-11-10** — KAT inventory rebuilt from disk; 7th CRITICAL (JIT stack overflow) found; §16 reconciled (gap G-12) |
| — | **Master-plan Step 3** | **done 2026-11-12** — 153/153 anchors + 79/79 continuation refs resolve; 8 drifted citations fixed |
| — | **Master-plan Step 4** | **done 2026-11-12** — §10Y written for all 7 trees; new defect (fabricated quality metric) + gates V28/V29 |
| — | **Master-plan Step 5** | **done 2026-11-12** — §6.1 decisions D-1..D-8; GAP-/OC-G- namespace split; gates V30-V33 |
| — | **Master-plan Step 6** | **done 2026-11-12** — final whole-plan verification; 67/67 arXiv live; 33/33 Phase-0 bullets explicitly tagged + status ledger added; **the master-plan loop is COMPLETE** |

**Superproject queue — explicitly PENDING (not started):** T1.2–T1.4 decision memos ·
T6.1 NCM Appendix F.1.1/I read · T11.1–T11.3 `_archive` mining + cross-links ·
T12.1–T12.4 PDF completeness audit. Canonical status:
`fusion/.plan/telemetry/TODO-TREE.md` §SESSION STATUS — 2026-11-14. T10.3c README batch 2 is
**already complete** (`wc -l transformers/README.md` = 6144), so the queue entry was stale.

## Key facts (verified with evidence)

| Fact | Evidence |
|---|---|
| Toolchain present | `cmake --version` → 4.3.1-msvc1; `ninja --version` → 1.13.2; `clang++ --version` → 22.1.7 |
| HEAD | `git log --oneline -1` → `f73ba4d audit: genuine L/M/H K-tiers (min-MSE keep, wire-identical), wire-truth BPW for Q_2_5/Q_6_5 halves, halves-to-nearest-single regformat map` |
| `build-eng2` EXISTS (Prime's report said absent) | `ls build-eng2` → CMakeCache.txt, build.ninja, *.exe present; dir mtime 2026-10-29T11:41Z |
| Working tree is 24 modified + 90 untracked (Prime's report said 12) | `git status --porcelain \| awk '{print $1}' \| sort \| uniq -c` → `90 ??` / `24 M` |
| **L1 already implemented** | `include/quant/types.h:146` `FORMAT_COUNT = 69`; `:145` `FORMAT_ID_SLOTS = 105`; `:151` `kFormatValid[FORMAT_ID_SLOTS]`; `:164` `format_is_valid(Format)`; `:48` `Q_1_K_H = 12 // 1.5` with header comment "Q_1_K_H = PURE TERNARY at exact 1.50 - ternary's only home (G-2)" |
| **L4 is FIXED — the clamp is gone** | **Re-verified 2026-11-10.** All four sites now call the new helpers: `src/codec/quant_format.cpp:460` and `:616`, `src/adapters/tools/qwen35_engine.cpp:33` and `:146` use `wire_format_valid(wire_fmt) ? (Format)wire_fmt : legacy_format_id_remap(wire_fmt)`. `include/quant/format_compat.h` (3,444 bytes) defines `wire_format_valid` (`:35`) and `legacy_format_id_remap` (`:46`). The old `wire_fmt < FORMAT_COUNT && wire_fmt != 19` survives **only in comments**. `docs/operation-clean/DECISIONS.md` D-23 still records this as a "LIVE DEFECT" — **it is stale**. |
| How many formats *were* corrupted by that clamp | Parsed `kFormatValid` from types.h: live ids = 69; ids ≥ 69 = **17** → `69,71,72,91,92,93,94,95,96,97,98,99,100,101,102,103,104` (all `Q_G_16_K_M`, `Q_G_24_K_M/H`, and all 14 MX formats) — **the clamp no longer applies** |
| L2 rewire NOT done | `grep` in `src/codec/block_codec.cpp` → 23 hits on old literals; e.g. `:1149` `std::ceil(6.5625 * n / 8.0)`, `:2606` `quant_affine(..., 2.625f, ...)`, `:2782`/`:2786`/`:2792`/`:2793` `3.4375f` |
| `k_tier` still parses the NAME string | `src/codec/block_codec.cpp:2457` comment "k_tier() reads the L/M/H suffix"; `:2464` definition; used `:2633`, `:2637` |
| MASTER_PLAN vs PLAN/LADDER ladder conflict | **RESOLVED 2026-11-10** — `docs/operation-clean/DECISIONS.md` **D-22 (2026-11-01)** froze the count at **69** with six pieces of evidence; live `types.h:146-147` confirms `FORMAT_ID_SLOTS = 105`, `FORMAT_COUNT = 69`. `review-tracking/MASTER_PLAN.md:29` ("60 formats") is **stale** — any future "60" claim is stale. |
| **The 55 + 14 split (answers Open Question 1)** | The **69** live ids break down as **55 non-MX + 14 MX**: the ids that the removed clamp would have corrupted were `69,71,72,91..104` = the `Q_G_16_K_M` / `Q_G_24_K_M` / `Q_G_24_K_H` families **and all 14 MX formats**. So MASTER_PLAN's "60" was **not** "69 minus quarantined" — the MX quarantine (D-13) removes **14** of the 69, leaving **55**, and the retired list is a **separate** set. **The ladder count is 69 (D-22); the MX family stays quarantined (D-13); the split is 55 + 14.** |
| **Master-plan coverage audit (Step 1, 2026-11-10)** | The architecture master plan (`~/.claude/plans/pasted-content-id-43ed-ye-aur-melodic-puddle.md`) gained **§10X** — a 117-row coverage map over the 8 sources it had never read (incl. `SPEC-INFERNO.md`, 0 prior mentions) — plus **13 gaps**, a corrected §9b.1 (`Q_1_K_H` = 1.5f at `types.h:295`; `Q_1_5`/`Q_G_1_5` are **retired ids**) and **§9b.2 "both quant tracks"**. Check: `.rea-tmp/verify_step1.py` → ALL CHECKS PASSED (117/117 rows, 13/13 gaps, 0 orphans). |

## Open questions

1. ~~**60 vs 69 ladder** — which is authoritative?~~ **ANSWERED 2026-11-10/12 — 69 wins (D-22, 2026-11-01), and the split is 55 + 14.**
   The live enum has `FORMAT_COUNT = 69` with a 69-entry `kFormatValid` table; `types.h:23` references the MASTER_PLAN rule id (now cited as **OC-G-2**).
   The 69 live ids split **55 non-MX + 14 MX**. The MX family stays **quarantined** (D-13, gate **V32**);
   the retired list is a separate set. Any future "60" claim is stale.
2. **Who owns the 24 modified files?** Another session (or an earlier run) already landed L1/L3 partially.
   Prime Orchestrator was notified (2026-10-28) — awaiting a scope ruling before touching
   `types.h` / `block_codec.cpp` / `format_registry.*` again.
3. `install_test/` tree — stale byte-copies of `types.h`/`constants.h` carrying `FORMAT_COUNT = 105`.
   Delete or regenerate? (audit task P0.3 in PLAN.md).

## Rules I am holding myself to

- SOLO. No `Agent`, no `Workflow`, no fan-out.
- Never weaken/skip/loosen a test to make it pass (ds-verify-loop golden rule).
- Every "done" needs: command + actual output + file:line.
- `block_codec.cpp` is touched by S1, S2, L2, Q1, Z1, Z2 → strictly serial.
- Do not touch `code/` (Code Swing + Dev Sprint own it).
