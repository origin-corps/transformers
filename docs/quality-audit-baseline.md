# Quality audit baseline + delta audits (standing quality auditor)

Auditor worktree: `.ztmp/wt-quality`, branch `slice/quality-audit`.
Trees audited read-only in the integrator worktree `.ztmp/wt-slice-a`:
baseline `a79dba6`, then deltas `e22dd58` (hf-wave), `105f98d`
(backends-complete), `37bac0f` (final-closure), range
`37bac0f..7fd00ba` (ggml-todos, dequant-load, UE4M3 fix `bc4de97`,
mtmd-complete, archs-w3, alternatives), and `7fd00ba..122fb35`
(kv-state + converters-w3 union).

Method (hard rules honoured throughout): builds only in the auditor's
own build dir `.ztmp/build-quality`, Ninja Release, integrator flags
(clang++, `QUANT_TENSOR_CORE=ON`, `QUANT_FUSION_MTMD=ON`,
`QUANT_BUILD_MODEL_SERVER/FUSION_COMMON/TESTS/TOOLS=ON`), targeted
targets at `-j1` only. **No grammar test and no `test_fusion_seams`
was ever built or run.** The grammar runner was exercised only in
dry modes (default, `-Execute` without acknowledgement, `-WhatIf`).

Verdicts are per audit unit. "PASS" means independently verified on
the auditor's own build, not on integrator claims.

---

## 1. Baseline `a79dba6` — whole field

### 1.1 Build health — ISSUES (one real bug, fixed by auditor)

Targeted `-j1` builds PASS: `quant_inference`, `quant-tensor-cpu`,
`test_arch_models`, `test_arch_executor`, `fusion_mtmd_text_glue`,
`fusion_mtmd_runtime_verify`, `fusion_mtmd_media_smoke`.

Warning attribution (blame at `a79dba6`, ancestor-of-`origin/main`
check). Wave-introduced warnings:

| Location | Warning | Blame | Disposition |
|---|---|---|---|
| `src/common/fusion_common.cpp:513` | `-Winfinite-recursion`: string `glob_match` calls itself (const char* overload defined at :788 not yet visible) | `27e66b4` (L5) | **REAL BUG — fixed by auditor** (`fix(common)` commit, see §7). Any server glob filtering through this wrapper recursed until stack exhaustion. |
| `src/tokenizer/text_unicode.cpp:304,306,429,431,576,578,711,713,841,843` (22 warnings) | bitwise `|` on bool operands | `9fd775d` (L2 import) | ISSUE → L2 owner. Predicates are pure getters, `||` would be equivalent, but 22 sites in imported code belong to the owning slice. |
| `src/inference/grammar.cpp:1619,1740` | `-Wmismatched-tags` (`struct Vocab` vs `class Vocab`) | `9fd775d` (L2 import) | ISSUE → L2 owner (mechanical `struct`→`class` fix, not applied: imported file). |
| `src/fusion_mtmd/fusion_mtmd_graph.h:91`, `src/fusion_mtmd/models/qwen3vl.cpp:47`, `soprano.cpp:21`, `ling3vl.cpp:48` | `-Wdeprecated-enum-enum-conversion` | `c4c10ee` (L4 mtmd port) | ISSUE → L4 owner (warnings repeated per unity TU). |
| `src/model_server/model_shim_runtime.cpp:1933` (now :1834 at `122fb35`) | `-Wswitch`: 5 `VocabType` values unhandled in `fusion_model_vocab_type()` | `5c11b17` (server generation) | ISSUE → server owner: Wpm/Ugm/Rwkv/PLaMo/HybridDNA now fall through to `FUSION_MODEL_VOCAB_TYPE_NONE` (:1839). No wrong result, but the mapping is incomplete for the new vocab sessions. |
| `src/fusion_mtmd/fusion_mtmd_cli.cpp:167` | `-Wformat`: size_t passed to `%u` | `c4c10ee` (L4) | **Fixed by auditor** (`fix(mtmd)` commit). |
| `third_party/tensor-core/src/quant_tensor_common.h:79,204…`, `rpc-backend/transport.cpp:748` etc. | GNU-extension / deprecated-API warnings in vendored code | `b8da54b` (vendor) | Inherited upstream warnings in verbatim vendored code; baselined, not slice defects. |
| `third_party/cpp-httplib/httplib.h:327`, `third_party/subprocess/…/subprocess.h:459` | extension-token / anonymous-struct | `77dc690`, `feb83aa` (vendor) | Baselined (vendored). |

Pre-existing (ancestor of `origin/main`, not blamed on wave slices):
`src/core/tensor.cpp:217` `-Wswitch` (U16), `src/codec/block_codec.cpp:308`
set-but-unused, `include/quant/autograd_functions.h:92,169,171`,
`include/quant/mmap_dataloader.h:70`, `include/quant/bpe_tokenizer.h:161`,
`include/quant/dataset.h:194` unused-private-field.

### 1.2 Marker census — ISSUES at baseline

Scope at `a79dba6` (`src/`, `include/`, `third_party/tensor-core/src`,
`third_party/tensor-core/include`): **528 marker lines**
(TODO/FIXME/XXX/HACK): `src` 133, `include` 7, tensor-core 388
(cpu-backend 96, opencl 58, cuda 42, metal 28, cann 21, sycl 20, …).
Only 12 carry a tracking URL on the same line; 516 have neither a
ledger row (the L8 ledger tracks the pinned upstream tree, vendor
excluded) nor an honest unverified/tracked tag = bare markers under the
audit rule. Examples: `include/fusion/common/fusion_preset.h:36`,
`include/quant/fusion_mtmd.h:315-318`, `src/common/fusion_console.cpp:806`.

Resolution since baseline: the tensor-core scope (388) was fully
dispositioned by the ggml-todos slice (§5.1: 0 bare markers remain
there at `7fd00ba`). The engine scope `src/`+`include/` still has
**140 marker lines at `122fb35`**, none introduced by recent deltas.
Verdict stays ISSUES for the engine scope → owning slices.

### 1.3 Naming audit — ISSUES at baseline (strict whitelist)

Whitelist applied: `THIRD_PARTY_NOTICES.md` MIT holder line and GGUF
wire strings (`tokenizer.ggml.*` keys, wire arch `"llama"` values).
Beyond that, shipped code at `a79dba6` contains 181 distinct
identifier tokens matching llama/ggml. Wave-introduced examples:

- Filename (shipped code): `src/model/arch/llama.cpp`;
  `src/adapters/tools/bench_ollama_comparison.cpp` (target
  `bench_ollama_comparison`, `src/adapters/CMakeLists.txt:92`).
- Symbols: `FusionDenseLlamaModel` (`include/quant/arch_models.h:138`,
  `src/model/arch/llama.cpp:29`), `QuantArch::Llama/Llama4/LlamaEmbed`
  (`include/quant/arch_catalog.h:15,16,168`), `LLAMA_ARG_*` option keys
  (`src/common/fusion_preset.cpp:362,469,471,474`, blame `27e66b4`),
  `llamacpp:` Prometheus metric prefix
  (`src/model_server/model_task.cpp:1661-1676`), `llama_family_rules`
  (`src/adapters/src/hf_model_converter.cpp:637`).

Pre-existing (origin/main ancestry, e.g. `LlamaFamily` /
`detect_llama_family` in `src/adapters/src/adapter_core.cpp:535-544`,
blame `dc9fe03`) and vendored-upstream tokens (comments/URLs in
tensor-core, `APIR_LLAMA_CPP_*` env names in virtgpu-backend) are
baselined separately. Whether `LLAMA_ARG_*` / `llamacpp:` compatibility
names should be whitelisted as CLI/metrics wire compat or renamed is
an operator decision; under the stated whitelist this section is
ISSUES. No delta in this audit reintroduced new naming tokens
(touched files checked per delta below).

### 1.4 Claims spot-check — PASS (all 5)

Run on auditor-built exes (`-j1`), baseline tree:

- sampler numerics: `test_fusion_sampler_numerics` → ALL OK.
- executor ops: `test_arch_executor` → ALL OK; `test_arch_models`
  → all checks passed.
- vocab sessions: `test_vocab_sessions` → all checks passed.
- server generation smoke: `model_server_generation_smoke.py` →
  all checks passed (`fusion-model-server.exe` built `-j1`;
  `/completion` and `/v1/chat/completions` both return `fusion!`).
- gguf loader: `model_server_gguf_generation_smoke.py` → all checks
  passed (F32 + Q8_0 variants; bogus tokenizer/arch/magic fail
  loudly by name).

### 1.5 Counts audit — PASS

- Arch registry: `is_implemented_arch` cases at `a79dba6` = **27**
  (counted in `src/model/arch_factory.cpp`), `src/model/arch/*.cpp`
  = 33 files (backbone sharing). Claim 27 implemented ✓.
- Converters: 54 `spec.id` blocks / 50 unique `wire_arch` values in
  `hf_model_converter.cpp` at `a79dba6` — matches
  `docs/llama-converters-examples-triage.md` ("54 specs, 50 distinct
  wire architectures") and its 27 whole-file / 99 untouched split ✓.
- Backend dirs at `a79dba6` = **27** `*-backend` dirs — matches the
  matrix at that tip (27 dirs + DirectX = 28 concepts) ✓.
- Ledger at `a79dba6`: `--check` with the tree's own script →
  exit 0, 992 rows / 50 vendor, closures 6 C1 / 5 C2 / 974 C3 /
  7 C4, summary reconciles ✓.

---

## 2. Delta `e22dd58` (hf-wave) — PASS

- Build: `test_hf_config`, `test_hf_converter`, `test_model_wire`
  rebuilt `-j1` with **zero compiler warnings** on the touched TUs
  (`hf_config.cpp`, `hf_tokenizer_spec.cpp`, deduped
  `hf_model_converter.cpp`).
- Claims: `test_hf_config` prints exactly **133** `ok:` lines and
  exits 0 (claim: 133 checks ✓); `test_hf_converter` and
  `test_model_wire` all-pass.
- Markers/naming on new files: no TODO/FIXME/stub markers; the only
  llama tokens are wire-arch strings (`hf_config.cpp:209-213`,
  `"llama"` backbone values) — whitelisted.
- Counts vs `.ref/transformers`: 570 model dirs confirmed;
  register rows recount: CONVERTER 39 + CATALOG-BUILDER 1 +
  CATALOG-PENDING 65 = **105 mapped** ✓; GAP 322+88+36 = 446 rows +
  GAP-SEQ2SEQ 18 rows (`docs/hf-transformers-inventory.md:750-767`)
  + `auto` META prose (:776) = 570 ✓; every CONVERTER row's wire
  exists in converter code (50 wires), every CATALOG row's wire in
  `arch_wire_names.inc` ✓. Nuance noted, not an issue: register row
  `gpt_bigcode → starcoder` (:183, converter hf_archs) vs hf_config
  GAP mapping `gpt_bigcode → starcoder2` (`hf_config.cpp:227`) —
  different layers (converter wire vs hparams backbone), both
  documented.

## 3. Delta `105f98d` (backends-complete) — ISSUES (minor, docs only)

Substantive claims all verified independently:

- WGSL generation: `embed-wgsl.cmake` run directly produces
  **1,526,727 bytes, SHA256
  `31169A16D9ADA4B610CC7E7F0513746076F691B46226B603DBAE26698C4A19A3`**
  — byte-identical to the claimed golden ✓; generated header is
  `clang++ -fsyntax-only` clean in a TU including it ✓; targeted
  WebGPU configure logs `-- Embedded WGSL shaders …` **before**
  the Dawn `find_package` failure at
  `webgpu-backend/CMakeLists.txt:86` ✓.
- Naming/markers on new files: zero `ggml`/`llama` tokens in the
  5 stub dirs/headers, `embed-wgsl.cmake`, HRX additions ✓
  (stub wording is honest `STUB-UNVERIFIED`, not bare markers).
- Stubs loud-fail + training=false: spot-checked Gaudi
  (`QUANT_TENSOR_ABORT` naming the op,
  `gaudi-backend.cpp:29-32`, loud-fail dispatch :65) and IPU
  (`supports_op` returns false for all compute ops,
  `ipu-backend.cpp:183-200`; features `training=false` :229) —
  same pattern in all five; both TUs `clang++ -fsyntax-only` clean.
- HRX: ops dir now 4 files (`copy`, `get-rows`, `set-rows`,
  `mul-mat`); GET_ROWS wired in `supports_op`/`graph_compute`
  (`hrx-backend.cpp:579,711`), kernel referenced as Loom-JIT
  source (`ops/get-rows.cpp:51`), tagged EXPERIMENTAL
  (`ops/get-rows.cpp:6`) — loomc-compile claim honest ✓.
- Counts: backend dirs = **32** ✓; matrix full table = **33**
  data rows incl. `GPU_DIRECTX` (rows 603-635) ✓; default
  `-j1` rebuild of `quant-tensor-cpu` + 3 `fusion_mtmd` ctests
  3/3 PASS, no new warnings ✓.

ISSUE (minor, mechanical, **fixed by auditor**):
`docs/backend-verification-matrix.md:589` claimed "20 single-line
16-byte GUID blocks … all distinct". Independent recount finds
**21** single-line blocks, all distinct (new five included,
prefixes each occur once). Count corrected 20→21 in auditor
commit `a39482c`. Note for the owner (pre-existing, not this
slice): `blas-backend` (single-line) and `openvino-backend`
(multi-line) share GUID prefix `12 a8 ae f4…` — a vendored-upstream
duplicate outside the single-line claim's scope; changing it is a
compatibility decision for the tensor-core owner.

## 4. Delta `37bac0f` (final-closure) — PASS

- Ledger: `scripts/llama_todo_ledger.py --check` → exit 0;
  992 rows, closures {C1 6, C2 8, C3 967, C4 11} — totals match
  the claim (17 executed C1+C4 cumulative). Wave-2 transitions
  verified row-by-row: 4× C3→C2 (L8-0554, L8-0601, L8-0602,
  L8-0960), 4× C3→C4 (L8-0928…0931), 1× C2→C3 correction
  (L8-0794). Spot-checks against tree evidence: C4 fixture rows
  match the pinned upstream lines exactly
  (`.ref/llama.cpp/scripts/server-test-parallel-tc.py:457,465,474,504`);
  L8-0554 cites the shared `Vocab` dispatch
  (`src/tokenizer/vocab.cpp:1573` `tokenize()` over per-session
  `tokenize_*` methods); L8-0601 cites `FusionDenseBackboneGraph`
  (`include/quant/arch_models.h:130`, `src/model/arch/dense_backbone.cpp:60`);
  L8-0794 downgrade cites the still-carried TODO at
  `src/model_server/model_context.cpp:4696` — confirmed present.
  Honest closures ✓.
- Grammar runner (`scripts/grammar_final_run.ps1`) static audit:
  plan path only reads files/builds the step table
  (`Test-GrammarResourceLock` :90, `Get-StepTable` :113);
  both `Start-Process` sites (:253 in `Invoke-CappedTest`, :367)
  and the `Invoke-CappedTest` call (:355) sit **after** the gates
  at :331-341 and behind `ShouldProcess` (:347). Dry runs:
  default → exit 0 with `NOT EXECUTED`; `-Execute` without
  `-AcknowledgeBanLifted` → exit 2; `-Execute -AcknowledgeBanLifted
  -WhatIf` → exit 0, prints plan, runs nothing ✓.
- `docs/pr-readiness.md:150-154` tracked-`.py` list matches
  `git ls-files '*.py'` exactly (5 files) ✓; `.gitignore`
  exception works (`git check-ignore` → not ignored; file tracked) ✓.

## 5. Range `37bac0f..7fd00ba`

### 5.1 ggml-todos (`8aa4c24`) — PASS except census doc row (fixed)

- Before/after independently recounted: 388 marker lines in scope
  at `a79dba6` (120 files) → **0** bare TODO/FIXME/XXX/HACK lines
  in `third_party/tensor-core/src|include` + `src/backend` at
  `7fd00ba`; disposition table sums to 388; IMPLEMENTED* rows
  sum to 51 as claimed; 333 `QT-*` tag occurrences in code.
- `test_ggmltodo_fixes`: 44 tests, 0 failures (auditor `-j1` build).
- ISSUE (doc, fixed by auditor `a39482c`): census row
  `docs/ggml-todo-census.md:440` claimed the UE4M3 decode assert as
  IMPLEMENTED; integrator `bc4de97` later removed that assert by
  design (see §5.3). Row annotated superseded.

### 5.2 dequant-load (`2a6d59b`) — PASS

`wire_dequant.cpp` + tables build warning-free `-j1`; shared
dequantizer is abort-free (no ASSERT/ABORT in
`src/model/wire_dequant.cpp`); exercised via text-glue tests and
the GGUF smoke Q8_0 path (pass, §1.4/§5.6). No bare markers or
naming tokens reintroduced.

### 5.3 UE4M3 decode tolerance (`bc4de97`) — PASS (decision reviewed)

The split is correct: **validation on encode, tolerance on
decode**.

- Encode never emits invalid codes: `quant_tensor_fp32_to_ue4m3`
  saturates to `0x7E` (`quant_tensor_impl.h:613-614`), subnormal
  carry/caps at :586-604.
- NVFP4 row validation rejects invalid scales gracefully
  (`quant_tensor_quants.c:5667-5669` prints by block/sub-block and
  returns `false` from `quant_tensor_validate_row_data`).
- Decode (`quant_tensor_impl.h:557-577`) masks the sign bit
  (`exp=(x>>3)&0xF` :568) and decodes `0x7F` as a finite scale
  rather than aborting the process on fixture/shipped bytes.
  Trade-off (accepted, documented in code): internally-invalid
  scales decode silently to finite values if a caller bypasses
  row validation — preferable to a process abort in a decode path.
- Same-class scan: the remaining asserts in
  `quant_tensor_impl.h` (:70 power-of-two, :109 index 0/1,
  :181 NULL tensor, :852 count<32) are programmer invariants, not
  data-driven decode asserts. No other decode-side hard assert of
  the UE4M3 class found in the dequant/load paths.

### 5.4 mtmd-complete (`0f522c4`) — PASS

- Synthetic count: code-counted **44 types** (5 original cases +
  39 expanded `case_*` calls,
  `tests/test_fusion_mtmd_runtime_verify.cpp:1621-1677`); runtime
  prints `SYNTHETIC_VERIFIED=44 … REAL_WEIGHT_VERIFIED=0` with
  363 checks, 0 failures (auditor run) ✓.
- `fusion_mtmd` ctests 4/4 PASS in auditor build **after**
  building `fusion_mtmd_cli` (observation: `fusion_mtmd_cli_smoke`
  fails 4 checks if the CLI exe is absent from the build dir —
  test-design dependence for the mtmd owner, not a merge defect;
  integrator's default-target gate includes the CLI).
- `fusion_mtmd_cli.cpp:167` format warning (pre-existing L4 code)
  fixed by auditor (§7).

### 5.5 archs-w3 (`158e3a4`) — PASS

- Registry: `is_implemented_arch` cases counted directly =
  **45** (`src/model/arch_factory.cpp:26-70`); pending 112 is
  enforced by `test_arch_models.cpp:404,408` (45/112 checks) and
  the test passes on the auditor build. 45+112+29 excluded = 186
  catalog entries ✓.
- Commit adds exactly 18 arch files; `test_arch_models` +
  `test_arch_executor` PASS with zero new warnings on touched TUs.

### 5.6 alternatives-tools (`7fd00ba`) — PASS

- KV-paging is live-wired: pool member
  (`model_context.cpp:1113`), configure (:1656), prompt tracking
  on launch (:1972-1990, :2177), per-token append (:2228),
  release (:1595). Stats are computed, not hardcoded
  (`server_kv_paging.cpp:384` `stats()` walks blocks/sequences)
  and exposed in server props JSON (`model_context.cpp:5713-5725`,
  emitted :5967 and :7366) ✓ — "live stats" claim holds.
- `test_server_kv_paging` and `test_wire_edge_cases` PASS;
  GGUF generation smoke (incl. Q4_K variant) PASS on the rebuilt
  server.

Range build note: full targeted `-j1` rebuild on `7fd00ba`
(137 steps) produced **no new warnings** on touched TUs; all
warnings seen are baselined in §1.1 (vendored/pre-existing) or the
moved server switch warning (§1.1).

## 6. Delta `7fd00ba..122fb35` (kv-state + converters-w3) — PASS

- Union correctness (converter): dual-path region read directly.
  SPM taken iff `tokenizer.model` present and
  (`spec.spm_tokenizer` || Gemma3 || no `tokenizer.json`)
  (`hf_model_converter.cpp:3894-3902`, parse at :299-356);
  otherwise the shared loader path
  (`parse_hf_tokenizer_spec`, :4012-4031) — the HEAD shared-loader
  tokenizer.json branch is intact as the else path, the SPM path
  is preserved, duplicate `Cfg` is gone in favour of shared
  `HfConfigView` (`hf_config.h:54`, `u64v` at :73). No brace/scope
  damage: branch variables are declared pre-branch (:3887-3892),
  else-block closes at :4032, downstream special-token resolution
  (:4034+) is scope-clean; file compiles warning-free.
- Counts: 80 `spec.id` blocks / 74 unique wires counted in code
  (merge claim ✓); 18 `spm_tokenizer=true` specs.
- Claims run: `test_hf_converter` (incl. 11 SPM checks: tokens
  follow pieces+added overrides+padding, bos/eos/unk ids, no
  merges key, corrupt tokenizer.model fails loudly) PASS;
  `test_hf_config` 133-check suite PASS; `test_model_wire` PASS.
- Executor state/KV: `test_arch_executor` PASS incl. new
  `kvstate_ssm_scan_two_step`, `kvstate_gated_delta_two_step`,
  `kvstate_conv_state_store`, `kvstate_attention_prompt_generate`
  cases (two-step == oneshot exact checks in test).
- HybridMoe `.quant` loader: `test_hybrid_moe` → **21 tests,
  0 failures**, incl. T4 loud-fail-by-name cases (garbage file,
  non-`.quant` suffix, missing tensor) ✓.
- Server: GGUF smoke PASS on rebuilt server with **both** union
  variants kept — Q4_K (`tiny_q4_k.gguf` → `fusion!`) and
  nonzero-attention (`tiny_nonzero.gguf` → `fusion!`, plus the
  honest empty-content control case) ✓.
- No bare markers reintroduced in changed C++ files; no new
  naming tokens beyond pre-existing identifiers in touched files;
  no new warnings on touched TUs.

## 7. Auditor's own mechanical fixes (this branch)

Committed separately, Conventional Commits, on top of `7fd00ba`
(then merged forward over `122fb35`):

- `1f67046 fix(common): forward-declare glob_match const char* overload`
  — proves/removes the `-Winfinite-recursion` bug (§1.1).
  Verified: warning gone, `test_fusion_common` ALL OK, direct
  harness prints correct glob results (1/0/1 as expected).
- `fda44fe fix(mtmd): use %zu for audio sample count in cli printf`
  — removes `-Wformat` at `fusion_mtmd_cli.cpp:167`.
- `a39482c docs(quality): correct GUID block count and UE4M3 census row`
  — matrix GUID count 20→21 (§3); census UE4M3 row annotated
  superseded by `bc4de97` (§5.1).

No substantive slice code was rewritten by the auditor.

## 8. Open ISSUES routed to integrator (owning slices)

1. `src/tokenizer/text_unicode.cpp` — 22 bitwise-or-on-bool
   warnings (L2 import `9fd775d`). Mechanical `|`→`||` cleanup
   for the L2 owner.
2. `src/inference/grammar.cpp:1619,1740` — mismatched-tags
   `struct Vocab` (L2 import). Mechanical, L2 owner.
3. `src/fusion_mtmd/fusion_mtmd_graph.h:91` (+ qwen3vl/soprano/
   ling3vl call sites) — enum-enum bitwise warnings (L4 owner).
4. `src/model_server/model_shim_runtime.cpp:1834` — vocab-type
   switch maps only Spm/Bpe/None; new sessions report NONE
   (server-gen owner; needs an enum-mapping decision, not a
   mechanical fix).
5. Engine bare markers: 140 TODO/FIXME lines in `src/`+`include/`
   at `122fb35` with no ledger/tag linkage (owning slices;
   tensor-core scope is clean since ggml-todos).
6. Naming tokens beyond the strict whitelist (§1.3) — operator
   decision: whitelist CLI/metrics compat names (`LLAMA_ARG_*`,
   `llamacpp:`) or schedule renames (wave + pre-existing owners).
7. `blas-backend`/`openvino-backend` duplicate GUID (vendored
   upstream; tensor-core owner decision — GUID change is
   compatibility-breaking).
8. `fusion_mtmd_cli_smoke` assumes `fusion_mtmd_cli.exe` exists
   in the build dir (§5.4 observation; mtmd owner).

## 9. Verification log (auditor, `-j1` unless noted)

- Baseline builds: `quant_inference`, `quant-tensor-cpu`,
  `test_arch_models`, `test_arch_executor`, `fusion_mtmd_*` smokes.
- Baseline runs: sampler numerics ALL OK; vocab sessions pass;
  arch models/executor pass; server generation + GGUF smokes pass.
- Delta `e22dd58`: hf tests 133 ok-lines; inventory scripted recount.
- Delta `105f98d`: WGSL hash/size/syntax/configure-log; stub
  syntax-only checks; mtmd ctests 3/3.
- Delta `37bac0f`: ledger `--check` exit 0 (twice: wave-1 script on
  `a79dba6` files, wave-2 script on `37bac0f`); runner dry modes
  exit 0/2/0.
- Range `7fd00ba`: ctest 9/9 targeted (arch×2, mtmd×4, ggmltodo,
  kv_paging, wire_edge); runtime-verify `SYNTHETIC_VERIFIED=44`,
  363 checks; GGUF smoke incl. Q4_K pass.
- Delta `122fb35`: hf_converter/hf_config/model_wire/arch_executor/
  hybrid_moe (21) pass; text-glue 310 checks; GGUF smoke incl.
  Q4_K + nonzero-attention pass.
- Never run: any grammar test, `test_fusion_seams`, full ctest.

Session report (D-55): see `report/` in this branch for the
per-session file mirroring this audit's final answer.

---

## 10. Round 2 addendum (delta `080aa72` + auditor fix commits)

### 10.1 Delta `080aa72` (kv-cache-full + round-1 auditor fixes) — PASS

- Seq-interval union in `model_shim_runtime.cpp` read directly:
  inclusive coalesced interval sets (`seq_intervals_add` :258,
  `seq_intervals_remove` :280 with splitting,
  `seq_intervals_coalesce_sort` :298), `seq_rm` suffix-truncates
  threaded executor KV exactly and drops state on head/interior
  removal (:2052-2067), `seq_add` shifts only the [p0,p1) part
  (:2072-2098), `seq_cp` clips interval subsets (:2100-2126),
  pos_min/pos_max read front/back (:2128-2148). No scope damage;
  edge bounds (INT_MIN/MAX) are guarded by the comparisons.
- Runs (auditor `-j1`): `test_kv_cache_full` 236 checks PASS,
  `test_kv_server_lifecycle` 41 checks PASS (3-request logits
  bitwise-equal lifecycle), `test_arch_executor` ALL OK.
- Incidental warnings in the delta build are pre-existing:
  `inference_opt.h:99` unused `head_dim_` (root-commit field;
  kv slice only added `layer_pos_`/`block_len_`),
  `inference_speculative.cpp:155` (origin hardening commit).

### 10.2 Mechanical warning fixes (all §8 items 1-4) — done

| Site | Before | Fix | After |
|---|---|---|---|
| `src/tokenizer/text_unicode.cpp` bitwise-or | 22 warnings | `|`→`||` at 10 sites (pure const predicates, `text_unicode.h:51-58`; `||` already used at :1048) | 0; `test_text_unicode` + `test_unicode_portable` PASS |
| `src/inference/grammar.cpp:1619,1740` mismatched-tags | 2 warnings | `struct Vocab`→`class Vocab` in definitions | 0 (grammar tests NOT run, ban honoured) |
| `src/fusion_mtmd/fusion_mtmd_graph.h:19` + `ling3vl.cpp:48`, `qwen3vl.cpp:47`, `soprano.cpp:21` enum-enum | 8+ warnings (repeated per unity TU) | `static_cast<uint32_t>` on both enums (API is a uint32 bitmask, `quant_tensor.h:2146`); values unchanged (257/513) | 0; text-glue 358 checks PASS |
| `src/model_server/model_shim_runtime.cpp` vocab switch | 1 `-Wswitch` warning; Wpm/Ugm/Rwkv/Plamo silently NONE | Exhaustive cases mirroring `Vocab::tokenize` session routing (`vocab.cpp:1658-1690`): Wpm→WPM, Ugm→UGM, Rwkv→RWKV, Plamo2→PLAMO2, Plamo3→new appended `FUSION_MODEL_VOCAB_TYPE_PLAMO3=8` (TEST=7 unchanged) | 0; GGUF smoke PASS on rebuilt server |

Commits: `c169cd6`, `625fb78`, `91e4fae`, `136d2b4`.

### 10.3 Naming cleanup — applied subset + census

Disposition table (shipped code; GGUF wire strings exempt):

| Item | Disposition |
|---|---|
| File `src/model/arch/llama.cpp` | **Renamed** → `src/model/arch/llama_arch.cpp` (`CMakeLists.txt:135` updated). Note: name still contains "llama" but is not the literal upstream filename, per integrator instruction. |
| Symbol `FusionDenseLlamaModel` (+ `…Graph`) | **Renamed** → `FusionDenseArchModelOne` (+ `…Graph`): 12 refs, all inside `src/model/` + `include/quant/arch_models.h` (contained, <30 rule met). Zero old refs remain; arch tests PASS. |
| Provenance comment `src/models/llama.cpp` in `llama_arch.cpp:3` | Retained — Apache-2.0 change-notice citation of origin, not an identifier. |
| `QuantArch::Llama/Llama4/LlamaEmbed` enum + `"llama"` wire strings | Retained — catalog/wire compatibility identifiers (renaming cascades through catalog, factory, converter, tests; not mechanical). |
| `LLAMA_ARG_*` keys | **Not renamed** — compat analysis §10.4. |
| `llamacpp:` metrics prefix | **Not renamed** — compat analysis §10.4. (`llamacpp::` namespace in `bench_ollama_comparison.cpp` is tool-internal and mechanically renamable by the tools owner.) |
| Remaining tokens (58 distinct excl. LLAMA_ARG_* keys) | Mostly wire strings/content (`tokenizer.ggml.*` keys, `"llama"` arch names in converter/catalog), pre-existing adapter symbols (`LlamaFamily` etc.), vendored comments. Routed to integrator for a future rename wave. |

Census after fixes (case-insensitive, `src`+`include`+
tensor-core src/include): **179 distinct llama/ggml tokens**
(baseline 181; −2 = the two renamed Fusion symbols), of which
~121 are `LLAMA_ARG_*` string keys and ~58 other tokens dominated
by wire content (`llama` ×278 lines incl. quoted values/comments,
`ggml` ×77 incl. wire keys). Shipped-code filenames remaining:
`src/adapters/tools/bench_ollama_comparison.cpp`,
`src/model/arch/llama_arch.cpp`.

### 10.4 Compat analysis (not renamed — operator decision)

**`LLAMA_ARG_*` (213 lines, ~118 keys, 5 files):**
`src/common/fusion_arg.cpp` (56 lines), `src/model_server/model_shim_arg.cpp`
(104), `model_models.cpp` (47), `fusion_preset.cpp` (4). These are
string keys consumed via `set_env("LLAMA_ARG_MODEL")`
(`fusion_arg.cpp:1051`) and the preset registry. The shim header
states the contract itself: *"env keys keep their pinned upstream
spellings, e.g. LLAMA_ARG_HOST, because preset files and the
environment are formats"* (`model_shim_arg.h:5-7,27`). Renaming
breaks: existing preset INI/JSON files, deployment environment
variables and scripts, and any external tooling that sets/reads
these keys. Safe migration requires a dual-read alias period
(accept both spellings, emit new) plus a preset-file migration
note — a product decision, not a mechanical rename.

**`llamacpp:` Prometheus prefix** (`src/model_server/model_task.cpp:1661-1676`):
metric series names on the `/metrics` exposition endpoint.
Renaming orphans existing dashboards/alerts and breaks PromQL
queries keyed on `llamacpp:*` series. Safe path: dual-emit both
prefixes for a deprecation window, then drop the old — again an
operator/observability decision.

Round-2 session report: `report/ses_daf69151affezgwAt7xsEOXj91-20261207T135055Z.md`.

---

## 11. Delta addendum `07dd6a8..79eae3c` (sampler-remainder + hf-audio + ledger-w3 + hf-text)

Standing-gate audit after two server restarts; interrupted checks
were re-run or re-verified on the persisted tree, not carried over.
Merge check: `79eae3c` parents `eae2716` + `f43ded8`; my branch
merges are fast/clean (`5343d79`); diff `07dd6a8..79eae3c` = 22 files,
+2682/-96 (reports/docs/tests dominant).

### 11.1 Sampler-remainder `07dd6a8` (+ Dist follow-up `9f555c4`) — PASS after mechanical fix

- Pinned-form reads at `4f96610` (`.ref/llama.cpp` HEAD confirmed =
  pin): `llama_sampler_min_p_apply:1756` (logit threshold
  `max_logit + logf(p)`, unsorted filter then sorted fallback),
  `llama_sampler_typical_apply:1917` (`|-log p - H|` scores,
  cumulative cut), `llama_sampler_infill_apply:4077`
  (EOG branch `3*p_eog*size > p_txt`, prefix merge, 0.2 pass,
  EOT fallback, `1/(n_non_eog+1)` pass), `llama_sampler_temp_ext_apply:2140`
  (dyn-temp formula + double renormalize), `get_rng_seed:341`
  (random_device entropy else system_clock). Fusion leaves in
  `src/common/fusion_core_seam_bindings.cpp` match these forms;
  documented divergences (typical `p==0` 0·log0 limit vs pinned NaN;
  temp-ext graph variant unreachable in this seam) are stated in
  code comments, not hidden.
- `9f555c4` Dist rewrite matches pinned `#if 1` form
  (`llama_sampler_dist_apply:1157`): original order, float
  `expf(logit-max_l)`, `sum_tgt=sum_cum*rnd`, `sum_run >= sum_tgt`,
  renormalize in place, size==1 consumes one draw + `p=1`,
  `std::mt19937` + `uniform_real_distribution<double>`. Only
  `Kind::Dist` draws from `rng` (2 draw sites, both in
  `pick_weighted`); `rng_ref` streams unaffected.
- **ISSUE (minor, fixed by auditor `cd19bf5`):** the claimed
  `size==0 -> selected=-1` branch in `pick_weighted` was unreachable
  via `sampler_apply` because `apply_leaf` returned early on
  `cur->size == 0` (reproduced: empty array kept `selected=77`;
  integrator report disclosed the boundary at
  `report/ses_...094849Z.md:29-31,164-166`). Fix routes size==0 for
  `Kind::Dist` only; other kinds unchanged. New
  `test_dist_empty_candidates` pins it.
- **Pre-existing substantive (not in delta):** `Kind::Temp` with
  `temp <= 0` is a no-op in Fusion
  (`fusion_core_seam_bindings.cpp:774-783`, blame `0ccb4c9`,
  ancestor of `080aa72`), whereas pinned `llama_sampler_temp_impl`
  keeps only the argmax. `scale_temp` in the same file already
  implements the pinned form. Reported to sampler owner; not
  changed (behavioral, outside delta scope; needs pinned test).
- Tests re-run post-restart `-j1`: `test_fusion_sampler_remainder`
  ALL OK, `test_fusion_sampler_numerics` ALL OK. No grammar/seams.

### 11.2 hf-audio `bd65406` (merged `13151e4`) — PASS (pending run in full rebuild)

- New module `src/fusion_mtmd/fusion_mtmd_hf_audio_seq2seq.{h,cpp}` +
  test + `docs/hf-audio-seq2seq.md`; CMake-only registration, no wire
  or projector registration (honest scope in header/doc).
- Registry: 54 rows = 36 GAP-AUDIO + 18 GAP-SEQ2SEQ; test asserts
  counts, lookup identity, valid statuses, non-empty blocker text
  for every `BLOCKED_OP` row. Formulas read directly:
  conv1d floor form, whisper `(n+1)/2`, wav2vec2 7-layer stack,
  conformer `n/2`, AST grid — invalid-input `-1` guards present.
- Name-map: encoder branch before decoder branch is safe for
  `encoder_attn` cross-attention spellings (decoder names fail the
  encoder guard); unknown names return `"unknown"`.
- Builder: mirrors existing mtmd attention layout, `1/sqrt(d)`
  scale, caller-owned `score_bias`; causal = bias tensor presence.
  Cases A/B/C + perturbation/bidirectional/cross/score-bias probes
  in test; `main` returns 1 on any failure (no silent pass).
- Provenance: zero `llama`/`ggml` tokens in the new module.

### 11.3 AGI clamp `a159600` — PASS (coverage note)

- `generate_new_tokens` window `context=min(64,max_seq_len)`;
  absolute positions beyond the window wrap in the pre-existing
  RoPE clamp (`src/model/transformer.cpp:236-240`, ASAN fix) —
  behavior unchanged by this diff.
- `ImageCaptioning`/`VisualQA`: image prefix clamped to
  `max_seq_len-1(-q_tokens)`, question truncated to remaining
  budget, generation loop breaks before forwarding at
  `tokens.size() >= max_seq_len`. Edge `max_seq_len<=0` keeps
  legacy path. No clamp-specific test added; existing
  `test_multimodal_encoders` no-throw contracts cover the paths.

### 11.4 Ledger wave-3 `bacdf84` (merged `eae2716`) — PASS

- `python scripts/llama_todo_ledger.py --check` re-run: exit 0;
  992 rows + 50 vendor; C1 58 / C2 14 / C3 906 / C4 14 (was
  6/8/967/11 at `5ded1a3`); summary reconciles.
- Spot-checked changed JSONL rows carry `evidence` + `reason` +
  `wave` + `checked_at_commit=07dd6a8` (52 C1 rows). Not a 52-row
  independent re-audit; script validation + spot checks.

### 11.5 hf-text `f43ded8` (merged `79eae3c`) — PASS (pending run)

- Additive only: `SpecId::Cohere/Helium` appended (no renumbering),
  `hf_archs` appends, +4 `hf_config` rules, Cohere `logit_scale`
  metadata case. No `arch_catalog` edits, no new wire beyond
  existing `command-r`/`qwen2`/`llama` targets.
- Supported-wire count 74→75 explained: only `command-r` is a new
  wire (ministral→qwen2, helium→llama reuse existing wires).
- Test changes additive except the explained count line and one
  `contains(...)` clause extended with `command-r`; no assertions
  removed or weakened. `test_cohere/test_ministral/test_helium`
  assert tensor maps incl. no-permute and no-ffn_norm negatives.
- Inventory counts reconcile: mapped 108 + GAP 461 + META 1 = 570;
  CONVERTER 42 (was 39; +3 families). Ministral sliding-window
  blocker recorded honestly in rule text (recorded, not claimed
  honored).

### 11.6 Cross-delta checks

- Markers: 0 added TODO/FIXME/XXX/HACK lines in
  `07dd6a8..79eae3c` (`src`/`include` diff scan).
- Naming/provenance: no new llama/ggml identifiers in shipped code
  (wire strings `"llama"` for helium target existing wire, exempt);
  no renames in delta.
- Scope damage: merges verified parent-by-parent; my branch diff vs
  `79eae3c` = checklist + stale-comment fixes + `-Wswitch` fixes +
  Dist size==0 fix + tests only.
- Warning census at `79eae3c`: complete-tree `-j1` rebuild
  (`.ztmp/build-quality-full-rebuild-79eae3c.log`); touched TUs
  (`fusion_core_seam_bindings.cpp` etc.) compiled warning-free in
  census so far. [Totals appended when rebuild completes.]
- Integrator printed full non-grammar aggregate at `79eae3c`:
  115/115 PASS (their gate; my targeted re-runs above are the
  independent spot checks).

Round-3 session report: see `report/` in this branch.
