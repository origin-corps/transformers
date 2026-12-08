# Final full-tree audit checklist

Standing quality-gate checklist. Prepared 2026-12-07 at merged tip
`5ded1a3` (rounds 1-2 merged; round-2 delta re-verified warning-free +
gate tests PASS) on branch `slice/quality-audit`. Run the full battery
below when the integrator says **everything is merged**; record
results per item with file:line evidence. Verdicts: PASS / ISSUES.

Hard rules for this audit: mechanical issues are fixed in
`slice/quality-audit` only (Conventional Commits); substantive issues
are reported file:line, not rewritten; **never** run grammar tests or
`test_fusion_seams`; builds `-j1` targeted; nothing pushed; no PR.

--------------------------------------------------------------------------------

## 0. Preconditions

- [ ] `git status --porcelain` clean on `slice/quality-audit`; audit
      branch reset/merged to final integrator tip (merge check:
      `git rev-parse 5ded1a3...`; verify
      `git diff HEAD 5ded1a3...` scope vs auditor commits;
      `git rev-list --parents -n 1 <tip>`).
- [ ] Integrator tree `.ztmp/wt-slice-a` read-only; verify it stays at
      merged tip; verify `git diff <my-tip-parent> <merged-tip>` shows
      nothing outside my commits (nothing smuggled in).
- [ ] Build dir `.ztmp/build-quality` (Ninja Release, clang++,
      tensor-core/MTMD/server/tests ON); no concurrent builds in same
      dir; say which limit (no push/PR, no grammar/seams, -j1) held.
- [ ] Baselines pinned: `docs/quality-audit-baseline.md` (rounds 1-2),
      `.ztmp/build-quality-r2force.log` (round-2 warning-free),
      `docs/ggml-todo-census.md`, `docs/llama-todo-ledger-summary.md`.

## 1. Complete-tree warning census

Goal: classify **every** compiler warning emitted by a full rebuild;
count before/after vs previous census; fix only mechanical.

### 1.1 Procedure

```powershell
cd .ztmp/wt-quality
# force recompile of all shipped sources, then full -j1 rebuild
Get-ChildItem -Recurse -File src,include,third_party/tensor-core/src,
    third_party/tensor-core/include -Include *.cpp,*.c,*.cc,*.h,*.hpp |
    ForEach-Object { $_.LastWriteTime = Get-Date }
cmake --build C:\Users\thaku\Workspaces\fusion\.ztmp\build-quality `
    -j 1 *>&1 | Tee-Object full-warnings.log
# census
$w = Select-String -Path full-warnings.log -Pattern 'warning:'
$w.Count                                   # total
$w.Line | Sort-Object -Unique              # unique sites/messages
$w.Line | Group-Object { ($_ -split ':')[0] } | Sort-Object Count -Desc
```

- [ ] Capture `FULL_REBUILD_EXIT`. Warnings ≠ failures; grep `error:`.
- [ ] **Classify** each warning: (a) project vs vendored
      (`third_party/*`, vendored upstream tensor-core backends) vs
      (b) pre-existing vs wave/delta-introduced (git blame +
      origin/main ancestor check, see round-1 §1.1) vs (c) baselined
      table below. Re-run census on parent tip and diff.
- [ ] Specifically confirm my round-2 removals hold on final tip
      (0 occurrences in rebuild log; verified warning-free at `5ded1a3`
      + forced recompile of touched TUs):
      - `src/tokenizer/text_unicode.cpp` bitwise `|`→`||`, 22 warnings
      - `src/inference/grammar.cpp` `-Wmismatched-tags`, 2
      - `src/fusion_mtmd/fusion_mtmd_graph.h` +
        `models/{ling3vl,qwen3vl,soprano}.cpp`
        `-Wdeprecated-enum-enum-conversion`, repeated per unity TU
      - `src/model_server/model_shim_runtime.cpp`
        `-Wswitch` `fusion_model_vocab_type`, 1
      - `src/fusion_mtmd/fusion_mtmd_cli.cpp` `-Wformat`, 1
        (fixed round 1, `fix(mtmd)`)
      - `src/common/fusion_common.cpp` `-Winfinite-recursion`, 1
        (fixed round 1; real bug)
- [ ] Confirm baseline-pre-existing set is unchanged (not newly
      introduced); list deltas introduced/fixed per merged tip.

### 1.2 Known baselined inventory (do not re-fix; attribute honestly)

Project-origin baselined (from round-1 §1.1; re-check blame):
- `src/core/tensor.cpp:217` `-Wswitch` (U16); pre-existing
- `src/codec/block_codec.cpp:308` set-but-unused; pre-existing
- `include/quant/autograd_functions.h:92,169,171`; `include/quant/mmap_dataloader.h:70`;
  `include/quant/bpe_tokenizer.h:161`; `include/quant/dataset.h:194`
  unused-private-field; pre-existing
- `src/inference/inference_speculative.cpp:155`; origin-hardening, pre-existing
- `src/inference/inference_opt.h:99` `head_dim_` unused; root-commit field,
  kv slices only added `layer_pos_`/`block_len_`; pre-existing

Vendored baselined: `third_party/cpp-httplib/httplib.h`,
`third_party/subprocess`, tensor-core verbatim vendored backend
GNU-extension / deprecated-API warnings, `quant_tensor_common.h`,
`rpc-backend/transport.cpp`; inherited, baselined.

### 1.3 Current evidence at `5ded1a3`

- Round-2 forced rebuild (`-j1`, touched TUs + targets
  `test_text_unicode`, `fusion_mtmd_text_glue`, `test_arch_models`):
  **0 warnings**; log `.ztmp/build-quality-r2force.log`.
- Four fixed TU groups + rename compile warning-free after
  `c169cd6`, `625fb78`, `91e4fae`, `136d2b4`, `4b5df33`.
- Complete-tree census: [RUN AT FINAL TIP; attach `full-warnings.log`
  totals + classification]. Pending final-merge run.

## 2. Marker census

Scope: `src/`, `include/`, `third_party/tensor-core/src`,
`third_party/tensor-core/include`.

### 2.1 Procedure

```powershell
# word-bounded, case-sensitive; classify TODO/FIXME/XXX/HACK (+STUB/
# PLACEHOLDER + honest STUB-UNVERIFIED/HONESTY markers separately)
rg -n '\bTODO\b|\bFIXME\b|\bXXX\b|\bHACK\b' src include `
    third_party/tensor-core/src third_party/tensor-core/include
rg -n '\bTODO\b|\bFIXME\b|\bXXX\b|\bHACK\b' src include `
    third_party/tensor-core/src third_party/tensor-core/include |
    Measure-Object
# per-directory, per-marker table; diff against previous census
# tracking-URL check: lines containing http(s) on same line
# newly-introduced check per merged tip:
git diff <prev-tip> <merged-tip> -U0 | Select-String '\+.*(TODO|FIXME|XXX|HACK|STUB)'
```

- [ ] Any newly introduced bare marker in a merged tip = ISSUES;
      mechanical removal only if trivially safe, else report
      file:line. No test-weakening; no silently dropped TODOs.
- [ ] Honest stubs (`STUB-UNVERIFIED`, `HONESTY`, `STUB`,
      `IMPLEMENTED (graceful)`, `QT-UNVERIFIED-GPU`, `QT-HW-GATED`,
      loud-fail stub backends e.g. `groq-backend`, `cerebras`,
      `distributed`) are dispositioned separately, not silently
      counted as defects; cross-check `docs/ggml-todo-census.md`
      disposition table + `docs/llama-todo-ledger.jsonl`.
- [ ] Ledger reconciliation: `python scripts/llama_todo_ledger.py
      --check` exit 0.

### 2.2 Current evidence at `5ded1a3` (+auditor comment fixes)

- TODO/FIXME/XXX/HACK totals: **140** (src **133**, include **7**,
  tensor-core **0**); per-marker src+include: TODO 129 + FIXME 10 +
  XXX 1 = ~140; only **2** lines carry a URL on same line;
  nothing introduced by recent deltas (baseline snapshot said 140 at
  `122fb35`; re-measure at final tip). Full per-marker + per-directory
  table recorded at run time.
- tensor-core scope cleared historically; repo verify command passes
  **0 hits**: `rg -n "\b(TODO|FIXME|XXX|HACK)\b"
  third_party/tensor-core/src third_party/tensor-core/include
  src/backend`; `docs/ggml-todo-census.md` claim holds
  (992-ledger is separate population, see §4). **Note** tensor-core
  does contain 24 `STUB` + 42 `STUB-UNVERIFIED`/`HONESTY`
  honesty-stub markers (e.g. `groq-backend`, `cerebras`, `distributed`
  registration stubs); those are dispositions, not bare TODO/FIXME.
- Ledger `--check` at `5ded1a3`: **check OK; 992 rows; 50 vendor
  rows; disjoint populations; every closure carries evidence+reason.**
  Superseded by wave-3 at `79eae3c`: still check OK, closures now
  C1 58 / C2 14 / C3 906 / C4 14 (re-run by auditor).

## 3. Naming census + compatibility analysis

### 3.1 Procedure

```powershell
# shipped-code scope src + include + tensor-core src/include
# token census (word-bounded, case-insensitive): llama|ggml + quoted
# wire strings; distinct count; per-directory; track renames:
git log --follow --name-status <tip-range> -- <path>
rg -n '\bFusionDenseLlamaModel\b' src include          # must be 0
rg -n 'arch/llama\.cpp' CMakeLists.txt src include    # must be 0
rg -n '\bllama\.cpp\b' src include CMakeLists.txt     # review each
rg -n 'LLAMA_ARG_[A-Z_]+' src include                 # key census
rg -n 'llamacpp:[^:]' src include                     # metric series
```

- [ ] Full per-name disposition table (renamed / retained + reason /
      reported + owner) for every shipped-code name carrying
      `llama`/`ggml` (stems + camel + screaming + snake + CLI flags +
      env keys + wire strings + metric names + filenames), per the
      round-2 census; re-run at final tip; diff delta vs `5ded1a3`.
- [ ] GGUF wire-format names, `tokenizer.ggml.*` keys, `\"llama\"`
      arch wire strings, `QuantArch::*`, `FUSION_*`/`fusion_*` shim
      names: **compatibility identifiers, do not rename**; note any
      future rename as breaking wire/CLI/preset/metric change with
      migration plan, not mechanical.
- [ ] Naming in newly merged tips checked (integrator diff review):
      honest stubs, Fusion vs vendored naming, no re-introduction of
      renamed identifiers; no test-weakening renames.

### 3.2 Applied (round-2 `4b5df33`, merged `5ded1a3`)

- File `src/model/arch/llama.cpp` → `src/model/arch/llama_arch.cpp`
  (`git mv`; `CMakeLists.txt` source list updated; verified rebuild;
  `git diff` rename detection 93%). Provenance comment
  `src/models/llama.cpp` (Apache change notice, `llama_arch.cpp:3`)
  retained.
- Symbol `FusionDenseLlamaModel`(+`Graph`) →
  `FusionDenseArchModelOne`(+`Graph`): decision rule met — **12 refs,
  all inside `src/model/` + `include/quant/arch_models.h`, <30**;
  migrated `include/quant/arch_models.h`, `src/model/arch_factory.cpp`,
  `src/model/arch/llama_arch.cpp`. Zero old references; arch tests
  pass. `QuantArch::Llama` + `\"llama\"` wire unchanged.
- **Not renamed:** `LLAMA_ARG_*`, `llamacpp:`, `llamacpp::`,
  `LLaMA`/`Llama*` pre-existing adapter/arch symbols, `GGML`/`ggml`,
  wire keys.

### 3.3 `LLAMA_ARG_*` compat analysis (not renamed; operator decision)

- Measured at `5ded1a3`: **213 lines, 120 distinct `LLAMA_ARG_[A-Z_]+`
  keys, 5 files** (`src/common/fusion_arg.cpp`, `fusion_preset.cpp`;
  `src/model_server/model_shim_arg.cpp`, `model_shim_arg.h`,
  `model_models.cpp`); plus runtime-constructed negation keys
  `LLAMA_ARG_NO_*` (`string_replace_all(neg_env, \"LLAMA_ARG_\",
  \"LLAMA_ARG_NO_\")`, `fusion_arg.cpp:103,121,208`); e.g.
  `LLAMA_ARG_MODEL`, `LLAMA_ARG_HOST`, `LLAMA_ARG_FLASH_ATTN`.
- Contract evidence: shim header itself states *"env keys keep their
  pinned upstream spellings, e.g. LLAMA_ARG_HOST, because preset files
  and the environment are formats"* (`src/model_server/model_shim_arg.h:5-7`;
  `.env`/`.ini` preset keys `model_shim_arg.h:27`; `set_env(...)` e.g.
  `fusion_arg.cpp:1051`, `:1103`).
- Impact of rename: breaks every existing preset INI/JSON file,
  deployment environment variable, shell/CI secret key, docs, external
  tooling reading/writing these keys; negation `LLAMA_ARG_NO_*`
  derivation would need alias handling. Safe migration requires
  **dual-read alias period** (accept old + new, emit new; document
  deprecation; migration note for preset files; check CORS/secret
  keys `LLAMA_ARG_API_KEY`, `LLAMA_ARG_API_KEY_FILE` exposure),
  i.e. product-level compatibility work, **not mechanical**.
- Final checklist: confirm no *new* `LLAMA_ARG_*` key added in merged
  tips without registry + preset + doc + test registration; confirm no
  renamed keys in diffs.

### 3.4 `llamacpp:` metric-prefix compat analysis (not renamed)

- Measured at `5ded1a3`: **6 lines** in
  `src/model_server/model_task.cpp:1661-1676` emitting Prometheus
  series `llamacpp:<name>`, `llamacpp:<name>_total`, plus explicit
  `llamacpp:spec_decode_num_accepted_tokens_per_pos_total`
  (`# HELP`/`# TYPE` + sample); exposed on `/metrics`. Separately,
  **8 lines** in `src/adapters/tools/bench_ollama_comparison.cpp` use a
  `llamacpp::` C++ namespace (tools-internal, mechanically renamable by
  tools owner) — distinct from metrics. Sample series names (prefix +
  registry `item.name`s + `spec_decode_num_accepted_tokens_per_pos`):
  verify series list at runtime vs recorded baseline at final tip.
- Impact of rename: orphans existing dashboards, alerts, PromQL
  recording rules, SLOs keyed on `llamacpp:*` series; breaks
  compatibility promised to operators. Safe path: **dual-emit** both
  prefixes for a deprecation window, then drop `llamacpp:`; update
  docs; operator/observability decision.
- Final checklist: confirm prefix unchanged; list any *added* series
  in merged tips with prefix check; no silent renames.

## 4. Counts vs docs

Automated recount + reconciliation with printed/documented claims;
mismatch = mechanical doc fix if trivially correctable, else ISSUES
with file:line. Historical snapshots in `docs/quality-audit-baseline.md`
must say which tip they measured; stale current claims must match live.

- [ ] **Format ladder:** `include/quant/types.h` `FORMAT_COUNT`
      (currently **138**; `FORMAT_ID_SLOTS=180`;
      `kFormatValid[FORMAT_ID_SLOTS]`, **138 true + 42 retired**);
      `FORMAT_COUNT == kFormatValid trues`; repo claims rechecked;
      `test_wire_budgets` (`checked == FORMAT_COUNT`,
      `retired == FORMAT_ID_SLOTS - FORMAT_COUNT`); `test_fuzz_codec`
      prints 138; **stale "69 live formats"** references corrected
      (round-2 scan; my comment-accuracy commits in `block_codec.h`,
      `test_fuzz_codec.cpp`); `docs-69 stale` notes vs live count;
      `FORMAT_COUNT=69` historical notes correctly labeled; verify no
      doc hardcodes 69 as currently-live.
- [ ] **Quality floors (FINDING at `5ded1a3`, substantive, not
      mechanical):** `tests/test_wire_budgets.cpp` `kPsnrFloors[]`
      (:103) has **69 entries** covering the original 69 formats;
      `FORMAT_COUNT=138`. Running `test_wire_budgets` prints **138
      FAIL lines** at test_wire_budgets.cpp:297 "no PSNR floor
      registered — add one to kPsnrFloors", i.e. **69 formats**
      (Q_5*, Q_*_K_H, Q_MX_*, Q_G_*, Q_F8_E4M3/E5M2, ...) have no
      registered PSNR floor, ×2 distributions. Strict **budget**
      contract passes for all 138 (`budget_failures == 0`;
      `name==nominal==wire`; 8280 combinations checked); fuzz budget
      passes 138 formats; **but** `main` (test_wire_budgets.cpp:443-451)
      discards `TEST_REPORT()` return and **always `return 0`**, so
      the printed failures do not fail the process (not a silent
      check: FAIL lines print, but no gating); contract comments at
      `include/quant/block_codec.h` cite this test as enforcement.
      Required (owner): add measured PSNR floors for the 69 formats
      or record explicit honest exclusion; return `TEST_REPORT()`-style
      non-zero on failure; re-run. **Not changed** (mechanical-only
      scope; cannot invent floor values).
- [ ] **GGML todo ledger:** `docs/llama-todo-ledger.jsonl` **992**
      rows + **50** vendor rows (disjoint); closures at `5ded1a3`
      **C1 6 / C2 8 / C3 967 / C4 11**, superseded at `79eae3c` by
      wave-3 to **C1 58 / C2 14 / C3 906 / C4 14**;
      `scripts/llama_todo_ledger.py --check` exit 0;
      summary `docs/llama-todo-ledger-summary.md` matches; doc
      historical snapshots labeled with tip. (Baseline §1.5 snapshot
      at `a79dba6` shows older counts; current section shows match.)
- [ ] **Markers counts** in `docs/ggml-todo-census.md` hold (0 bare
      TODO/FIXME/XXX/HACK in tensor-core + `src/backend`; historical
      "before" counts labeled pre-slice `a79dba6`); current src+include
      **140**; verify no count drift in docs after final merges.
- [ ] **Architecture registry:** `is_implemented_arch` cases;
      `src/model/arch/*.cpp` count incl. `llama_arch.cpp` renamed;
      `arch_factory` wiring vs docs claims (baseline said 27 implemented
      archs + backbone sharing at `a79dba6`; re-measure; my scan note:
      `case QuantArch::` grep includes non-is_implemented hits, use
      baseline scripted count); QuantArch vs wire-arch registry vs
      `arch_wire_names.inc`; verify no references to old
      `FusionDenseLlamaModel` / `arch/llama.cpp`.
- [ ] **Converters:** 54 `spec.id` blocks / 50 distinct `wire_arch`
      (doc `docs/llama-converters-examples-triage.md:156-159`; baseline
      verified at `122fb35`; re-run recount at final tip); converter
      register rows recount CONVERTER + CATALOG-BUILDER + CATALOG-PENDING
      = mapped; GAP + seq2seq + meta totals vs
      `docs/hf-transformers-inventory.md`; every CONVERTER row's wire in
      converter code; every CATALOG row's wire in `arch_wire_names.inc`.
- [ ] **Backends:** tensor-core `*-backend` dirs **32** (was 27 at
      `a79dba6`; doc `docs/backend-verification-matrix.md:25` says
      27→32; union concepts 28→33 incl. engine-only GPU_DIRECTX;
      "5 candidate-accelerator registration stubs added" Gaudi,
      Tenstorrent, IPU, Cerebras, SambaNova; nothing upgraded to
      `verified`); matrix rows reconcile claimed/honest status;
      `docs/backend-verification-matrix.md` WGSL/GUID counts (GUID
      blocks **21**; corrected round-1); recount printed counts in
      every touched doc.
- [ ] **Fusion core:** test-printed checks (e.g. `test_hf_config` 133;
      `fusion_mtmd_text_glue` **358**; `test_kv_cache_full` **236**;
      `test_kv_server_lifecycle` **41**; `test_arch_*`; `test_block_codec`;
      `test_fuzz_codec` 138 formats; `test_wire_budgets` **518 tests,
      currently 138 printed failures** see Quality-floors finding;
      `test_kv_cache_full`, `test_server_kv_paging`, `test_wire_edge_cases`,
      `test_hf_converter`, `test_hf_config`, `test_model_wire`, etc.)
      re-run and compare against doc claims; printed counts must match
      doc claims; no check counting itself.
- [ ] **Session/report accounting:** `docs/quality-audit-baseline.md`
      round-1 + round-2 addendum + per-session `report/` D-55 file;
      every PASS/ISSUES verdict has evidence; what-ran/passed/failed/
      skipped honest; nothing silently dropped; append-only artifacts.

## 5. Claims spot-check matrix

Sample representative shipped claims per area; verify independently
(read code/tests; run where cheap; mark VERIFIED / REFUTED /
UNVERIFIED with file:line + evidence); sample every newly merged tip's
printed claims; no trust of slice reports; label inference vs reading.

| Area | Sample claim source | Check | Result |
|---|---|---|---|
| Build health | slice "warning-free"; round-2 printed counts | full rebuild census §1; before/after counts | pending final run; round-2 verified at `5ded1a3` |
| KV cache | kv-cache-full claims (KVCache/Paged/Q4/Compressed real+verified; seq lifecycle intervals) | `test_kv_cache_full`, `test_kv_server_lifecycle`, `test_arch_executor`, `test_server_kv_paging`, `test_kv_server_lifecycle` logits bitwise equality; read seq interval helpers + callers | kv `080aa72` PASS re-verified; re-run at final tip |
| KV server lifecycle | "3-request logits bitwise == req1" | run test, check output line | verified round-2 at `080aa72`; re-run |
| Vocab / tokenizer | session routing claims in `vocab.cpp`; my `fusion_model_vocab_type` mapping | read `Vocab::tokenize` dispatch; run `test_text_unicode`, `test_unicode_portable`, vocab tests, GGUF smoke incl. `hybriddna` etc.; printed "supported tokenizer model" list vs enum | my mapping verified + GGUF smoke PASS at `5ded1a3`; re-run |
| Shim vocab type | `FUSION_MODEL_VOCAB_TYPE_*` enum | exhaustive `-Wswitch`; map vs `VocabType`; no silent fallthrough; `FUSION_MODEL_VOCAB_TYPE_TEST`/`PLAMO3` appended value check; consumers reading `fusion_model_vocab_type` (`model_context.cpp`) | my `136d2b4` verified; check consumers at final tip |
| MTMD scaling | `DEFAULT_INTERPOLATION_MODE` bitmask; scale-mode/flag enums | read `quant_tensor.h` scale mode/flag; verify `1\|1<<8=257`, `1\|1<<9=513`; call-site parity; `fusion_mtmd_text_glue` + MTMD ctests | verified my `91e4fae`; re-run |
| Grammar | grammar claims (no grammar tests permitted) | code read; `-Wmismatched-tags` fix; **no grammar tests run** honestly recorded | tag fix verified by warning-free rebuild; tests not run |
| Unicode | 22-warning claim; `\|\|` equivalence | verify predicates pure const; run `test_text_unicode`, `test_unicode_portable`; diff outputs pre/post | verified my `c169cd6`; re-run |
| Naming rename | `llama_arch.cpp`, `FusionDenseArchModelOne` | zero old refs; CMake; wire-string stability; rebuild; tests | verified my `4b5df33`; re-run |
| Format ladder | FORMAT_COUNT claims | §4 format checks; `test_wire_budgets` budget parts; `test_fuzz_codec`; `test_block_codec`; doc scan | budget verified; PSNR-floor finding recorded |
| Converters | converter counts + per-arch verification | §4 converter checks; `test_hf_converter`, `test_hf_config`, `test_model_wire`, printed counts | baseline verified; re-run at final |
| Backends | backend-complete claims; stub honesty | matrix reconcile; `STUB-UNVERIFIED`/loud-fail checks; nothing claimed `verified` without evidence | matrix says 27→32 dirs; verify final |
| Fusion mtmd | WGSL/golden claims; size/hash claims; smoke claims | recompute hash/size; run mtmd smokes; check printed totals | baseline `31169A16...`, 1,526,727 bytes; `fusion_mtmd_text_glue` 358 PASS; re-run |
| Fusion server | GGUF smoke, Q4_K, tokenizer/arch/magic fail-loud, server props, metrics | `model_server_gguf_generation_smoke.py` incl. Q4_K + bad tokenizer/arch/magic; `/metrics` `llamacpp:` series; `test_server_kv_paging`, `test_wire_edge_cases` | GGUF smoke PASS on rebuilt `5ded1a3` server; re-run |
| Docs accuracy | printed claims in edited docs; stale counts | re-run evidence commands for every number in `docs/quality-*`, `docs/ggml-todo-census.md`, `docs/backend-verification-matrix.md`, `docs/llama-*`; correct mechanical drift; report substantive | my stale-comment fixes committed; verify final diffs |

## 6. Mechanical vs substantive triage

- **Mechanical (fix in `slice/quality-audit`, Conventional Commits,
  verify rebuild + tests, note in report):** compiler warnings
  (incl. `-Wswitch`, mismatched tags, enum conversions,
  bitwise-vs-logical, `-Wformat`, unused); doc/registry drift vs live
  code; stale counts with correct recount; comment accuracy; renames
  satisfying the contained <30-ref rule; printf/census rows.
- **Substantive (report file:line; do not rewrite):** anything
  requiring behavior change, test weakening, inventing measured
  values, API/wire renames, PSNR-floor registration, removing
  intentional honest-stubs, fixing test `return 0`, KV/cache
  correctness, grammar correctness (also grammar tests banned).
- **Verified findings this session:** FINDING — 69 formats lack
  PSNR-floor registration + `test_wire_budgets` always returns 0
  (test_wire_budgets.cpp:297 + kPsnrFloors[] + main). MECHANICAL FIX
  APPLIED — stale "69 live formats" comments (`include/quant/block_codec.h`;
  `tests/test_fuzz_codec.cpp`). [Update at final run.]

## 7. Final report format

Verdict PASS / ISSUES. Sections: (0) tip + merge verification;
(1) warnings before/after counts + remaining + baselined + mine;
(2) marker totals + delta-new + ledger; (3) naming table + LLAMA_ARG_*
+ llamacpp: + retained + compat; (4) counts table doc-vs-live +
my corrections; (5) claims spot-check results; (6) fixes committed
(hashes); (7) issues file:line + owner; (8) what ran / passed /
failed / skipped (grammar + seams ban honoured); (9) blockers;
(10) left-undone + next. D-55 session report in `report/`. No push,
no PR. Honesty: nothing claimed run that wasn't; inference vs
verified marked.
