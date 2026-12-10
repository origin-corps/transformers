# Engine TODO/FIXME/XXX/HACK census — completion slice

Slice: `slice/ggml-todos`, base commit `080aa72`. Scope: shipped engine `src/**` +
`include/**`; full scan adds `third_party/tensor-core` (root `CMakeLists.txt`,
`third_party/tensor-core/src/**`, `third_party/tensor-core/include/**`).
Marker regex: `\b(TODO|FIXME|XXX|HACK)\b`. Scan command:
`rg -n "\b(TODO|FIXME|XXX|HACK)\b" src include third_party/tensor-core` (no hits after).

## Reconciliation: why prior `After: 0` did not contradict 142

`docs/ggml-todo-census.md` `After: 0` applies only to `third_party/tensor-core/src/**`,
`third_party/tensor-core/include/**`, `src/backend/**` (its stated scope); it never
covered Fusion `src/**` + `include/**`, which is what this slice dispositions, nor root
`third_party/tensor-core/CMakeLists.txt`. Full-scope re-scan on `HEAD`: **142 markers**.
On this working tree after this slice: **0**.

## Counts

**Before (engine): 140** = TODO 129, FIXME 10, XXX 1; `src/` 133 + `include/` 7.
Matches `docs/quality-audit-baseline.md` §1.2 (auditor claim at `122fb35`); verified at
slice base `080aa72`. Source totals: **142** incl. **+2** in root
`third_party/tensor-core/CMakeLists.txt`. **After: 0.**

| Disposition | Count |
|---|---:|
| IMPLEMENTED (code + test evidence) | 17 |
| REMOVED-JUSTIFIED | 7 |
| TRACKED (loud `NOT-IMPLEMENTED-TRACKED[E-###]`, this census row; NOT implemented) | 118 |
| **Total** | **142** |

Engine split (140): IMPLEMENTED 15, REMOVED-JUSTIFIED 7, TRACKED 118.
Tensor-core root CMakeLists (+2): IMPLEMENTED 2 (details below).

### Conventions

- **Baseline ids** `B-###` are this census's per-marker ids, assigned in scan order to all
  140 engine baseline markers; `B-001..B-140`. (`B-133` = `src/tokenizer/vocab.cpp`
  quoted in-comment marker.) **In-place ids** `E-###` replace formerly bare markers for
  TRACKED items. **Ledger** = matching `docs/llama-todo-ledger.jsonl` row ids (992 rows;
  read-only; matching on verbatim marker + tail phrase; `—` = no match; final-closure
  owns ledger edits). 
- **Tracked form:** `TODO/FIXME/XXX/HACK` rewritten in place to
  `NOT-IMPLEMENTED-TRACKED[E-###]`, preserving attribution + original remainder. Loud,
  not implemented, not test-weakened, not silently dropped. Each tracked id has a row
  below. 

## IMPLEMENTED (code + test evidence)

| Base id | Marker | Baseline location | Original | Ledger | Evidence / disposition |
|---|---|---|---|---|---|
| B-006 | TODO | src/common/fusion_preset.cpp:376 (baseline) | // TODO @ngxson: handle "eagle3-" when it's supported by fusion_speculative_types_from_gguf() | L8-0668 | IMPLEMENTED. `eagle3` GGUF architecture now auto-detects `FUSION_SPECULATIVE_TYPE_DRAFT_EAGLE3` in `src/common/fusion_speculative.cpp` `fusion_speculative_types_from_gguf()`; `eagle3-` added to `draft_prefixes` in `src/common/fusion_preset.cpp`. Proof: `tests/test_speculative_eagle3.cpp` (3 checks: eagle3 -> DRAFT_EAGLE3, dflash control, unknown-arch control). |
| B-008 | TODO | src/common/jinja/runtime.cpp:300 (baseline) | // TODO: support array/tuple repetition (e.g., [1, 2] * 3 → [1, 2, 1, 2, 1, 2]) | L8-0648 | IMPLEMENTED. Array/tuple repetition for `*` in `src/common/jinja/runtime.cpp`, repetition count in [0, 16M], overflow guard. Proof: `tests/test_jinja_fixes.cpp`. |
| B-009 | FIXME | src/common/jinja/runtime.cpp:568 (baseline) | // FIXME: byte-based iteration splits UTF-8 codepoints in multibyte strings | L8-0649 | IMPLEMENTED. String for-loop iteration in `src/common/jinja/runtime.cpp` iterates per UTF-8 codepoint via `fusion_parse_utf8_codepoint`, not bytes. Proof: `tests/test_jinja_fixes.cpp`. |
| B-010 | FIXME | src/common/jinja/runtime.cpp:992 (baseline) | // FIXME: byte-based indexing splits UTF-8 codepoints in multibyte strings | L8-0650 | IMPLEMENTED. String index access in `src/common/jinja/runtime.cpp` indexes per UTF-8 codepoint (positive/negative, clamped). Proof: `tests/test_jinja_fixes.cpp`. |
| B-013 | FIXME | src/common/jinja/value.cpp:828 (baseline) | // FIXME: Support non-specified delimiter (split on consecutive (no leading or trailing) whitespace) | L8-0654, L8-0655 | IMPLEMENTED. `split()` in `src/common/jinja/value.cpp`: no/undefined/`none` separator splits on whitespace runs (Python `str.split()`); `maxsplit` honored; explicit empty-string separator still throws. Proof: `tests/test_jinja_fixes.cpp`. |
| B-014 | FIXME | src/common/jinja/value.cpp:855 (baseline) | // FIXME: Support non-specified delimiter (split on consecutive (no leading or trailing) whitespace) | L8-0654, L8-0655 | IMPLEMENTED. `rsplit()` in `src/common/jinja/value.cpp`: no/undefined/`none` separator splits on whitespace runs from the right; `maxsplit` honored. Proof: `tests/test_jinja_fixes.cpp`. |
| B-015 | FIXME | src/common/jinja/value.cpp:1018 (baseline) | // FIXME: byte-based slicing splits UTF-8 codepoints in multibyte strings | L8-0656 | IMPLEMENTED. String `.slice()` in `src/common/jinja/value.cpp` slices per UTF-8 codepoint; `step==0` throws. Bonus fix (pre-existing): `.slice` arg mapping read past arity; `ensure_vals` rejected in-range args; arity-2 `stop` mapping; `value_undefined::as_int()` `std::terminate`. Proof: `tests/test_jinja_fixes.cpp`. |
| B-016 | FIXME | src/common/jinja/value.cpp:1293 (baseline) | // FIXME: sorting is currently always case sensitive | L8-0657, L8-0661 | IMPLEMENTED. `sort` filter honors `case_sensitive` kwarg (default false, per Jinja2); `folded_cmp_value` helper ASCII-lowercases via `std::tolower`; original values returned. Proof: `tests/test_jinja_fixes.cpp`. |
| B-017 | FIXME | src/common/jinja/value.cpp:1321 (baseline) | // FIXME: min is currently always case sensitive | L8-0658 | IMPLEMENTED. `min` filter honors `case_sensitive` kwarg (default false); ordering uses `folded_cmp_value`. Proof: `tests/test_jinja_fixes.cpp`. |
| B-018 | FIXME | src/common/jinja/value.cpp:1347 (baseline) | // FIXME: max is currently always case sensitive | L8-0659 | IMPLEMENTED. `max` filter honors `case_sensitive` kwarg (default false); ordering uses `folded_cmp_value`. Proof: `tests/test_jinja_fixes.cpp`. |
| B-019 | FIXME | src/common/jinja/value.cpp:1374 (baseline) | // FIXME: unique is currently always case sensitive | L8-0660 | IMPLEMENTED. `unique` filter honors `case_sensitive` kwarg (default false); duplicate check uses `folded_cmp_value`. Proof: `tests/test_jinja_fixes.cpp`. |
| B-020 | FIXME | src/common/jinja/value.cpp:1492 (baseline) | // FIXME: sorting is currently always case sensitive | L8-0657, L8-0661 | IMPLEMENTED. `dictsort` filter honors `case_sensitive` kwarg (default false); ordering uses `folded_cmp_value` on key or value per `by`. Proof: `tests/test_jinja_fixes.cpp`. |
| B-023 | TODO | src/common/jinja/value.cpp:1891 (baseline) | // TODO: avoid circular references | L8-0663, L8-0664 | IMPLEMENTED. `value_to_string_repr()` in `src/common/jinja/value.cpp` bounded by `FUSION_JINJA_RECURSIVE_LIMIT` with thread-local depth guard; self-referential values throw `std::runtime_error` instead of unbounded recursion. `value_to_json_internal`, `gather_string_parts_recursive`, fusion-chat render path already bounded/rethrow. Proof: `tests/test_jinja_fixes.cpp`. |
| B-118 | TODO | src/model_server/model_schema.cpp:79 (baseline) | // TODO: implement t_max_prompt_ms | L8-0813 | IMPLEMENTED. `t_max_prompt_ms` (int64, default -1, hard range [-1, INT64_MAX]) registered in `src/model_server/model_schema.cpp`. Enforcement in `src/model_server/model_context.cpp` prompt-filling loop: when `t_max_prompt_ms > 0` and elapsed ms since `slot.stats.t_start` exceeds it, log + `send_error(FUSION_SERVER_ERROR_TYPE_SERVER)` + `fusion_server_release()`, mirroring `t_max_predict_ms`. Proof: `tests/test_model_schema_tmaxprompt.cpp`. NOTE full request-level timeout against a live model NOT run (no model); schema + wiring tested; `t_start` readiness marked UNVERIFIED in Limits. |
| B-129 | TODO | src/model_server/model_task.h:100 (baseline) | int64_t t_max_prompt_ms  = -1; // TODO: implement | L8-0823 | IMPLEMENTED. `fusion_server_task_params::t_max_prompt_ms`, int64 default -1, formerly `TODO: implement`; now documented + honored; schema registration `t_max_prompt_ms`. Proof: `tests/test_model_schema_tmaxprompt.cpp`. |

### Tensor-core root CMakeLists (+2; earlier wave scope did not include root)

1. `third_party/tensor-core/CMakeLists.txt` standalone `# TODO` under `# configure project version`
   -> IMPLEMENTED. Standalone branch calls
   `project(quant-tensor VERSION "${QUANT_TENSOR_VERSION}" LANGUAGES C CXX ASM)`.
   Verified standalone `cmake -S third_party/tensor-core -B <tmp>` configure+generate;
   full project re-configure + build. CMake package output not tested beyond
   configure/generate.
2. `third_party/tensor-core/CMakeLists.txt` `# TODO: mark all options as advanced when not QUANT_TENSOR_STANDALONE`
   -> IMPLEMENTED. `if (NOT QUANT_TENSOR_STANDALONE) ... mark_as_advanced(...)` over
   cached vars at end. Verified full project re-configure + build; cache-visibility itself
   not asserted by test.

### Bonus pre-existing bugs fixed while implementing (not separate baseline markers)

- `src/common/jinja/lexer.cpp` `lstrip_blocks` scan tested `current == 1` (absolute)
  instead of `current == start`, trimming leading chunks / dropping content before the
  first block in short templates. Fixed; covered by `tests/test_jinja_fixes.cpp`. (Found
  while verifying B-007.)
- `.slice` arity/arg mapping + `ensure_vals` bugs (see B-015).
- `NOT-IMPLEMENTED-TRACKED` introduced no new marker tokens; `value_to_json_internal`
  marker was stale (recursion already bounded) reworded; `runtime.h` value_none
  rendering marker (E-tracked) retained.

## REMOVED-JUSTIFIED

| Base id | Marker | Baseline location | Original | Ledger | Reason |
|---|---|---|---|---|---|
| B-007 | TODO | src/common/jinja/lexer.cpp:237 (baseline) | // TODO: handle lstrip/rstrip for comments? (not important for now) | L8-0647 | REMOVED-JUSTIFIED. Stale marker replaced with explanation. `{#-` / `-#}` comment whitespace-control already handled by generic block logic (`is_lstrip_block` / `is_rstrip_block`, `lstrip_blocks` / `trim_blocks`, `#` included); comments produce no output. Proof: `tests/test_jinja_fixes.cpp`. |
| B-022 | TODO | src/common/jinja/value.cpp:1793 (baseline) | // TODO: avoid circular references | L8-0663, L8-0664 | REMOVED-JUSTIFIED. Stale marker in `value_to_json_internal`: circular references already bounded by `curr_lvl >= FUSION_JINJA_RECURSIVE_LIMIT` which throws `raised_exception`. Comment reworded; no behavior change. |
| B-111 | TODO | src/model_server/model_http.cpp:274 (baseline) | // srv->set_logger(log_server_request); // TODO @ngxson : this is too spamy, no very useful; improv… | L8-0806 | REMOVED-JUSTIFIED. Commented-out `srv->set_logger(log_server_request);` removed; it referenced a non-existent `log_server_request`. The only referencing call was commented; helper `fusion_server_log_server_request` (filters noisy endpoints + TRC/DBG) referenced nowhere else; deleted. Original note said too spammy / not useful. No logging behavior added. |
| B-124 | TODO | src/model_server/model_task.cpp:75 (baseline) | {"n_predict",                 n_predict}, // TODO: deduplicate? | L8-0818, L8-0819 | REMOVED-JUSTIFIED. `n_predict` + `max_tokens` intentional alias keys emitting same value (legacy + OpenAI naming); `TODO: deduplicate?` replaced. Both keys emitted; behavior unchanged. |
| B-125 | TODO | src/model_server/model_task.cpp:129 (baseline) | {"n_predict",                 n_predict}, // TODO: deduplicate? | L8-0818, L8-0819 | REMOVED-JUSTIFIED. Second serializer `n_predict` + `max_tokens` intentional alias pair; `TODO: deduplicate?` replaced. |
| B-126 | XXX | src/model_server/model_task.cpp:1344 (baseline) | // only the parsed content is the transcript, e.g. the "language XXX" prefix of Qwen3-ASR is reason… | L8-0820 | REMOVED-JUSTIFIED. Original was prose, not work item: `"language XXX"` inside comment example (Qwen3-ASR emits e.g. `"language English"`, itself reasoning output); reworded to `language-name`. No code change. |
| B-133 | TODO | src/tokenizer/vocab.cpp:12 (baseline) | // ignored exactly as upstream ("TODO: honor metaspace_prepend_scheme"); | L8-0564, L8-0563 | REMOVED-JUSTIFIED (original was a quoted in-comment marker, not a Fusion work item; verbatim upstream note). `src/tokenizer/vocab.cpp` header comment reworded; underlying gap separately documented + tracked: ledger `L8-0564` (`metaspace_prepend_scheme` not honored for UGM / other non-SPM vocab types, `open_pending`); ledger `L8-0563` (SPM honors `MetaspacePrependScheme::First`; scheme-specific verification missing, `implemented_unverified`); `docs/pr-readiness.md`. Original marker inside upstream TODO `metaspace_prepend_scheme` reworded. No new `NOT-IMPLEMENTED-TRACKED[E-###]` inserted at this line; see ledger + Limits. |

## TRACKED (not implemented; loud tag + this census; original preserved)

| Base id | Marker | Baseline location | Original | In-place | Rewritten | Ledger | Reason / status |
|---|---|---|---|---|---|---|---|
| B-001 | TODO | src/common/fusion_console.cpp:806 (baseline) | // TODO?: Display all candidates | E-008 | // NOT-IMPLEMENTED-TRACKED[E-008]: Display all candidates | L8-0643 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-002 | TODO | src/common/fusion_console.cpp:809 (baseline) | // TODO: Move cursor to new byte_pos | E-009 | // NOT-IMPLEMENTED-TRACKED[E-009]: Move cursor to new byte_pos | L8-0644 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-003 | TODO | src/common/fusion_console.cpp:1043 (baseline) | // TODO: maybe support multiline history entries? | E-010 | // NOT-IMPLEMENTED-TRACKED[E-010]: maybe support multiline history entries? | L8-0645 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-004 | TODO | src/common/fusion_download.cpp:1001 (baseline) | // TODO: cache the manifest response so that it appears in the model list | E-011 | // NOT-IMPLEMENTED-TRACKED[E-011]: cache the manifest response so that it appears in the model list | L8-0646 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-005 | TODO | src/common/fusion_preset.cpp:66 (baseline) | // TODO: maybe throw an error instead? | E-012 | // NOT-IMPLEMENTED-TRACKED[E-012]: maybe throw an error instead? | L8-0667 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-011 | TODO | src/common/jinja/value.cpp:439 (baseline) | // TODO: make sure this is the same behavior as Python's strftime | E-013 | // NOT-IMPLEMENTED-TRACKED[E-013]: make sure this is the same behavior as Python's strftime | L8-0652 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-012 | TODO | src/common/jinja/value.cpp:660 (baseline) | // TODO: Refactor filters so this coercion can be done automatically | E-014 | // NOT-IMPLEMENTED-TRACKED[E-014]: Refactor filters so this coercion can be done automatically | L8-0653 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-021 | TODO | src/common/jinja/value.cpp:1640 (baseline) | // TODO: not sure if this is the right behavior | E-015 | // NOT-IMPLEMENTED-TRACKED[E-015]: not sure if this is the right behavior | L8-0662 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-024 | TODO | src/fusion_mtmd/fusion_mtmd.cpp:310 (baseline) | // TODO: simplify this by repeating the last frame until it fits the temporal merge | E-016 | // NOT-IMPLEMENTED-TRACKED[E-016]: simplify this by repeating the last frame until it fits the temp… | L8-0734 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-025 | TODO | src/fusion_mtmd/fusion_mtmd.cpp:480 (baseline) | // TODO: allow batching audio chunks of the same size | E-017 | // NOT-IMPLEMENTED-TRACKED[E-017]: allow batching audio chunks of the same size | L8-0735 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-026 | TODO | src/fusion_mtmd/fusion_mtmd.cpp:901 (baseline) | // TODO @ngxson : add timings | E-018 | // NOT-IMPLEMENTED-TRACKED[E-018] @ngxson : add timings | L8-0736 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-027 | TODO | src/fusion_mtmd/fusion_mtmd.cpp:1633 (baseline) | // TODO @ngxson : this case is currently hit by fusion_mtmd_get_memory_usage | E-019 | // NOT-IMPLEMENTED-TRACKED[E-019] @ngxson : this case is currently hit by fusion_mtmd_get_memory_us… | — | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-028 | TODO | src/fusion_mtmd/fusion_mtmd.cpp:1709 (baseline) | std::vector<fusion_mtmd::bitmap> bm_from_lazy; // TODO @ngxson : refactor, free bm_from_lazy progre… | E-020 | std::vector<fusion_mtmd::bitmap> bm_from_lazy; // NOT-IMPLEMENTED-TRACKED[E-020] @ngxson : refactor… | L8-0738 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-029 | TODO | src/fusion_mtmd/fusion_mtmd.cpp:1969 (baseline) | // TODO @ngxson : this is quite hacky because preprocessor only support batch with one single eleme… | E-021 | // NOT-IMPLEMENTED-TRACKED[E-021] @ngxson : this is quite hacky because preprocessor only support b… | L8-0739 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-030 | TODO | src/fusion_mtmd/fusion_mtmd.cpp:2110 (baseline) | // TODO @ngxson : maybe refactor this in the future | E-022 | // NOT-IMPLEMENTED-TRACKED[E-022] @ngxson : maybe refactor this in the future | L8-0740 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-031 | TODO | src/fusion_mtmd/fusion_mtmd.cpp:2226 (baseline) | // TODO @ngxson : skip underlay processing if bitmap is placeholder | E-023 | // NOT-IMPLEMENTED-TRACKED[E-023] @ngxson : skip underlay processing if bitmap is placeholder | L8-0741 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-032 | TODO | src/fusion_mtmd/fusion_mtmd.cpp:2289 (baseline) | // TODO: maybe support batching, but this may come with memory cost | E-024 | // NOT-IMPLEMENTED-TRACKED[E-024]: maybe support batching, but this may come with memory cost | L8-0742 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-033 | TODO | src/fusion_mtmd/fusion_mtmd.cpp:3381 (baseline) | inp.temp  = 0.9f; // TODO: handle this on graph | E-025 | inp.temp  = 0.9f; // NOT-IMPLEMENTED-TRACKED[E-025]: handle this on graph | L8-0743 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-034 | TODO | src/fusion_mtmd/fusion_mtmd.cpp:4607 (baseline) | // TODO @ngxson : some models in the future may require hidden-state input, need to update this cod… | E-026 | // NOT-IMPLEMENTED-TRACKED[E-026] @ngxson : some models in the future may require hidden-state inpu… | L8-0744 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-035 | TODO | src/fusion_mtmd/fusion_mtmd.cpp:5450 (baseline) | // TODO: better way to dump entry content? | E-027 | // NOT-IMPLEMENTED-TRACKED[E-027]: better way to dump entry content? | L8-0745 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-036 | TODO | src/fusion_mtmd/fusion_mtmd_audio.cpp:407 (baseline) | // TODO: Handle short audio differently or return error | E-028 | // NOT-IMPLEMENTED-TRACKED[E-028]: Handle short audio differently or return error | L8-0709 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-037 | TODO | src/fusion_mtmd/fusion_mtmd_audio.cpp:431 (baseline) | // TODO: probably unnecessary here? (or better doing it in g_cache?) | E-029 | // NOT-IMPLEMENTED-TRACKED[E-029]: probably unnecessary here? (or better doing it in g_cache?) | L8-0710 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-038 | TODO | src/fusion_mtmd/fusion_mtmd_graph.cpp:611 (baseline) | // TODO: this most likely requires QUANT_TENSOR_PREC_BF16, but will enable it later to avoid scope-… | E-030 | // NOT-IMPLEMENTED-TRACKED[E-030]: this most likely requires QUANT_TENSOR_PREC_BF16, but will enabl… | — | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-039 | TODO | src/fusion_mtmd/fusion_mtmd_graph.cpp:1195 (baseline) | // TODO [QWEN_VIDEO]: improve this in the future | E-031 | // NOT-IMPLEMENTED-TRACKED[E-031] [QWEN_VIDEO]: improve this in the future | L8-0713, L8-0716 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-040 | TODO | src/fusion_mtmd/fusion_mtmd_graph.h:23 (baseline) | // TODO @ngxson : merge attn_mask and attn_mask_layers into one call | E-032 | // NOT-IMPLEMENTED-TRACKED[E-032] @ngxson : merge attn_mask and attn_mask_layers into one call | L8-0714 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-041 | TODO | src/fusion_mtmd/fusion_mtmd_graph.h:52 (baseline) | float kq_scale; // TODO: maybe move this to hparams | E-033 | float kq_scale; // NOT-IMPLEMENTED-TRACKED[E-033]: maybe move this to hparams | L8-0715 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-042 | TODO | src/fusion_mtmd/fusion_mtmd_graph.h:55 (baseline) | // TODO [QWEN_VIDEO]: improve this in the future | E-034 | // NOT-IMPLEMENTED-TRACKED[E-034] [QWEN_VIDEO]: improve this in the future | L8-0713, L8-0716 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-043 | TODO | src/fusion_mtmd/fusion_mtmd_graph.h:73 (baseline) | // TODO: build_mm(w, b, x) to support bias | E-035 | // NOT-IMPLEMENTED-TRACKED[E-035]: build_mm(w, b, x) to support bias | L8-0717 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-044 | TODO | src/fusion_mtmd/fusion_mtmd_helper.cpp:99 (baseline) | // TODO @ngxson : need to make sure only one image is processed at a time, and n_ubatch must be eno… | E-036 | // NOT-IMPLEMENTED-TRACKED[E-036] @ngxson : need to make sure only one image is processed at a time… | L8-0719 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-045 | TODO | src/fusion_mtmd/fusion_mtmd_helper_gen.cpp:2235 (baseline) | // TODO: reuse the samplers of common (top-k, temperature, penalties) instead of this one | E-037 | // NOT-IMPLEMENTED-TRACKED[E-037]: reuse the samplers of common (top-k, temperature, penalties) ins… | L8-0718 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-046 | TODO | src/fusion_mtmd/fusion_mtmd_model.cpp:485 (baseline) | // TODO: verify the image_min_tokens | E-038 | // NOT-IMPLEMENTED-TRACKED[E-038]: verify the image_min_tokens | L8-0721 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-047 | TODO | src/fusion_mtmd/fusion_mtmd_model.cpp:555 (baseline) | // TODO: check kimivl preprocessor for exact values | E-039 | // NOT-IMPLEMENTED-TRACKED[E-039]: check kimivl preprocessor for exact values | L8-0722 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-048 | TODO | src/fusion_mtmd/fusion_mtmd_model.cpp:1074 (baseline) | // TODO: CUDA has no flash attention kernel for the depthformer head dim 32, enable it once it does | E-040 | // NOT-IMPLEMENTED-TRACKED[E-040]: CUDA has no flash attention kernel for the depthformer head dim … | L8-0723 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-049 | TODO | src/fusion_mtmd/fusion_mtmd_model.cpp:1104 (baseline) | // TODO: hardcoded for now, read from code_predictor_config instead | E-041 | // NOT-IMPLEMENTED-TRACKED[E-041]: hardcoded for now, read from code_predictor_config instead | L8-0724 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-050 | TODO | src/fusion_mtmd/fusion_mtmd_model.cpp:1540 (baseline) | // TODO @ngxson : support both audio and video in the future | E-042 | // NOT-IMPLEMENTED-TRACKED[E-042] @ngxson : support both audio and video in the future | L8-0725 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-051 | TODO | src/fusion_mtmd/fusion_mtmd_model.cpp:1965 (baseline) | // TODO: this is a hack to support Yi-type llava | E-043 | // NOT-IMPLEMENTED-TRACKED[E-043]: this is a hack to support Yi-type llava | L8-0726 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-052 | TODO | src/fusion_mtmd/fusion_mtmd_model.cpp:4712 (baseline) | // TODO: we don't support audio for Gemma 3N, but GGUF contains audio tensors | E-044 | // NOT-IMPLEMENTED-TRACKED[E-044]: we don't support audio for Gemma 3N, but GGUF contains audio ten… | L8-0727 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-053 | TODO | src/fusion_mtmd/fusion_mtmd_model.cpp:5401 (baseline) | // TODO @ngxson : this is no longer correct with fusion_mtmd_batch API | E-045 | // NOT-IMPLEMENTED-TRACKED[E-045] @ngxson : this is no longer correct with fusion_mtmd_batch API | — | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-054 | TODO | src/fusion_mtmd/fusion_mtmd_model.h:1619 (baseline) | // TODO @ngxson : this is no longer correct with fusion_mtmd_batch API | E-046 | // NOT-IMPLEMENTED-TRACKED[E-046] @ngxson : this is no longer correct with fusion_mtmd_batch API | — | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-055 | TODO | src/fusion_mtmd/fusion_mtmd_subcontext.cpp:122 (baseline) | // TODO: this is a stopgap: no single input is the worst case of every node (e.g. wide vs tall imag… | E-047 | // NOT-IMPLEMENTED-TRACKED[E-047]: this is a stopgap: no single input is the worst case of every no… | L8-0730 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-056 | TODO | src/fusion_mtmd/fusion_mtmd_subcontext.cpp:125 (baseline) | //       then the warmup can reserve a few extreme shapes (see also the n_seqs > 1 TODO in fusion_m… | E-048 | //       then the warmup can reserve a few extreme shapes (see also the n_seqs > 1 NOT-IMPLEMENTED-… | — | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-057 | TODO | src/fusion_mtmd/fusion_mtmd_subcontext.cpp:213 (baseline) | // TODO: improve this, move to per-model impl | E-049 | // NOT-IMPLEMENTED-TRACKED[E-049]: improve this, move to per-model impl | L8-0732 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-058 | TODO | src/fusion_mtmd/fusion_mtmd_subcontext.h:225 (baseline) | // TODO: remove encode_image() and always use batched version | E-050 | // NOT-IMPLEMENTED-TRACKED[E-050]: remove encode_image() and always use batched version | L8-0733 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-059 | TODO | src/fusion_mtmd/models/conformer.cpp:105 (baseline) | // TODO @ngxson : some cont can/should be removed when quant_tensor_mul_mat support these cases | E-051 | // NOT-IMPLEMENTED-TRACKED[E-051] @ngxson : some cont can/should be removed when quant_tensor_mul_m… | — | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-060 | TODO | src/fusion_mtmd/models/conformer.cpp:171 (baseline) | // TODO @ngxson : support this ops in quant_tensor | E-052 | // NOT-IMPLEMENTED-TRACKED[E-052] @ngxson : support this ops in quant_tensor | — | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-061 | TODO | src/fusion_mtmd/models/conformer.cpp:202 (baseline) | FFN_SILU, il);  // TODO(tarek): read activation for ffn from hparams | E-053 | FFN_SILU, il);  // NOT-IMPLEMENTED-TRACKED[E-053](tarek): read activation for ffn from hparams | L8-0707 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-062 | TODO | src/fusion_mtmd/models/fish-s2-spkenc.cpp:40 (baseline) | // TODO @ngxson: on Metal, residual codes match the reference less often than on CPU (89-98% vs 99%… | E-054 | // NOT-IMPLEMENTED-TRACKED[E-054] @ngxson: on Metal, residual codes match the reference less often … | L8-0708 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-063 | TODO | src/model_server/model_chat.cpp:732 (baseline) | // TODO @ngxson : this function may need to be improved in the future | E-055 | // NOT-IMPLEMENTED-TRACKED[E-055] @ngxson : this function may need to be improved in the future | L8-0758 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-064 | TODO | src/model_server/model_common.cpp:370 (baseline) | // base64 utils (TODO: use the base64::decode from base64.hpp) | E-056 | // base64 utils (NOT-IMPLEMENTED-TRACKED[E-056]: use the base64::decode from base64.hpp) | L8-0759 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-065 | TODO | src/model_server/model_common.cpp:1446 (baseline) | // TODO @ngxson : maybe make these params configurable | E-057 | // NOT-IMPLEMENTED-TRACKED[E-057] @ngxson : maybe make these params configurable | L8-0760 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-066 | TODO | src/model_server/model_common.cpp:1802 (baseline) | // TODO: The response format of this option is not yet OAI-compatible, but seems like no one really… | E-058 | // NOT-IMPLEMENTED-TRACKED[E-058]: The response format of this option is not yet OAI-compatible, bu… | L8-0761 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-067 | TODO | src/model_server/model_common.cpp:1988 (baseline) | // TODO: reuse fusion_model_detokenize | E-059 | // NOT-IMPLEMENTED-TRACKED[E-059]: reuse fusion_model_detokenize | — | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-068 | TODO | src/model_server/model_common.cpp:2130 (baseline) | // TODO: optimize this block by reducing memory allocations and movement | E-060 | // NOT-IMPLEMENTED-TRACKED[E-060]: optimize this block by reducing memory allocations and movement | L8-0763 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-069 | TODO | src/model_server/model_common.cpp:2151 (baseline) | // TODO: make project name an input | E-061 | // NOT-IMPLEMENTED-TRACKED[E-061]: make project name an input | L8-0764 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-070 | TODO | src/model_server/model_common.cpp:2180 (baseline) | // TODO: current filename | E-062 | // NOT-IMPLEMENTED-TRACKED[E-062]: current filename | L8-0765 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-071 | TODO | src/model_server/model_common.cpp:2187 (baseline) | // for now pick FIM context to fit in a batch (ratio prefix:suffix = 3:1, TODO: configurable?) | E-063 | // for now pick FIM context to fit in a batch (ratio prefix:suffix = 3:1, NOT-IMPLEMENTED-TRACKED[E… | L8-0766 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-072 | TODO | src/model_server/model_common.h:212 (baseline) | // TODO: server_tokens should be copyable - remove this: | E-064 | // NOT-IMPLEMENTED-TRACKED[E-064]: server_tokens should be copyable - remove this: | L8-0767 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-073 | TODO | src/model_server/model_common.h:437 (baseline) | // TODO: move it to server-task.cpp | E-065 | // NOT-IMPLEMENTED-TRACKED[E-065]: move it to server-task.cpp | L8-0768, L8-0769 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-074 | TODO | src/model_server/model_common.h:444 (baseline) | // TODO: move it to server-task.cpp | E-066 | // NOT-IMPLEMENTED-TRACKED[E-066]: move it to server-task.cpp | L8-0768, L8-0769 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-075 | TODO | src/model_server/model_common.h:634 (baseline) | // TODO: move these to server-task.cpp | E-067 | // NOT-IMPLEMENTED-TRACKED[E-067]: move these to server-task.cpp | L8-0770 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-076 | TODO | src/model_server/model_context.cpp:324 (baseline) | // TODO: move members that belong to the task (such as `generated`, `has_new_line`) to task_results… | E-068 | // NOT-IMPLEMENTED-TRACKED[E-068]: move members that belong to the task (such as `generated`, `has_… | L8-0771 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-077 | TODO | src/model_server/model_context.cpp:575 (baseline) | // TODO: batch them along the sequence dimension, this needs ubatches of sequences with unequal len… | E-069 | // NOT-IMPLEMENTED-TRACKED[E-069]: batch them along the sequence dimension, this needs ubatches of … | L8-0772 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-078 | TODO | src/model_server/model_context.cpp:934 (baseline) | // TODO @ngxson : move this log line to debug when it become more stable | E-070 | // NOT-IMPLEMENTED-TRACKED[E-070] @ngxson : move this log line to debug when it become more stable | L8-0773 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-079 | TODO | src/model_server/model_context.cpp:1920 (baseline) | // TODO: improve logic | E-071 | // NOT-IMPLEMENTED-TRACKED[E-071]: improve logic | L8-0774 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-080 | TODO | src/model_server/model_context.cpp:2013 (baseline) | // TODO: This will error out if a user requests two aloras, but only | E-072 | // NOT-IMPLEMENTED-TRACKED[E-072]: This will error out if a user requests two aloras, but only | L8-0775 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-081 | TODO | src/model_server/model_context.cpp:2116 (baseline) | // TODO: getting pre sampling logits is not yet supported with backend sampling | E-073 | // NOT-IMPLEMENTED-TRACKED[E-073]: getting pre sampling logits is not yet supported with backend sa… | L8-0776 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-082 | TODO | src/model_server/model_context.cpp:2119 (baseline) | // TODO: check verify if this actually works with TTS | E-074 | // NOT-IMPLEMENTED-TRACKED[E-074]: check verify if this actually works with TTS | L8-0777 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-083 | TODO | src/model_server/model_context.cpp:2122 (baseline) | // TODO: tmp until backend sampling is fully implemented | E-075 | // NOT-IMPLEMENTED-TRACKED[E-075]: tmp until backend sampling is fully implemented | L8-0778 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-084 | TODO | src/model_server/model_context.cpp:2261 (baseline) | // TODO: improve by not doing it more than once for each new line | E-076 | // NOT-IMPLEMENTED-TRACKED[E-076]: improve by not doing it more than once for each new line | L8-0779 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-085 | TODO | src/model_server/model_context.cpp:2819 (baseline) | // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max]… | E-077 | // NOT-IMPLEMENTED-TRACKED[E-077]: here we incorrectly deterimne that the saved checkpoint data cov… | L8-0780 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-086 | TODO | src/model_server/model_context.cpp:3419 (baseline) | // TODO @ngxson : make lora_adapters a dedicated member of server_context | E-078 | // NOT-IMPLEMENTED-TRACKED[E-078] @ngxson : make lora_adapters a dedicated member of server_context | L8-0781, L8-0782 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-087 | TODO | src/model_server/model_context.cpp:3450 (baseline) | // TODO @ngxson : make lora_adapters a dedicated member of server_context | E-079 | // NOT-IMPLEMENTED-TRACKED[E-079] @ngxson : make lora_adapters a dedicated member of server_context | L8-0781, L8-0782 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-088 | TODO | src/model_server/model_context.cpp:3668 (baseline) | // TODO @ngxson : alora handling is too messy, need to refactor it to be more clear and maintainable | E-080 | // NOT-IMPLEMENTED-TRACKED[E-080] @ngxson : alora handling is too messy, need to refactor it to be … | L8-0783 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-089 | TODO | src/model_server/model_context.cpp:3688 (baseline) | // TODO @ngxson : maybe handle n_batch == 1 here instead of inside decode() | E-081 | // NOT-IMPLEMENTED-TRACKED[E-081] @ngxson : maybe handle n_batch == 1 here instead of inside decode… | L8-0784 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-090 | TODO | src/model_server/model_context.cpp:3815 (baseline) | // TODO: simplify and improve | E-082 | // NOT-IMPLEMENTED-TRACKED[E-082]: simplify and improve | L8-0785 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-091 | TODO | src/model_server/model_context.cpp:3977 (baseline) | // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TA… | E-083 | // NOT-IMPLEMENTED-TRACKED[E-083]: avoid restoring the draft context and re-evaluating the drafted … | L8-0786, L8-0796 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-092 | TODO | src/model_server/model_context.cpp:4067 (baseline) | // TODO: maybe move branch to outside of this loop in the future | E-084 | // NOT-IMPLEMENTED-TRACKED[E-084]: maybe move branch to outside of this loop in the future | L8-0787 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-093 | TODO | src/model_server/model_context.cpp:4103 (baseline) | // TODO: support memory-less logits computation | E-085 | // NOT-IMPLEMENTED-TRACKED[E-085]: support memory-less logits computation | L8-0788 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-094 | TODO | src/model_server/model_context.cpp:4436 (baseline) | // TODO: do the same for all models, then remove process_mtmd_chunk() | E-086 | // NOT-IMPLEMENTED-TRACKED[E-086]: do the same for all models, then remove process_mtmd_chunk() | L8-0789 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-095 | TODO | src/model_server/model_context.cpp:4602 (baseline) | // TODO: is this check needed? | E-087 | // NOT-IMPLEMENTED-TRACKED[E-087]: is this check needed? | L8-0677, L8-0790 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-096 | TODO | src/model_server/model_context.cpp:4632 (baseline) | // TODO @ngxson : maybe remove this once we use "mixed" batch everywhere | E-088 | // NOT-IMPLEMENTED-TRACKED[E-088] @ngxson : maybe remove this once we use "mixed" batch everywhere | L8-0791 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-097 | TODO | src/model_server/model_context.cpp:4706 (baseline) | // TODO @ngxson : dft model may have different n_embd than the tgt model, so we check & reject if t… | E-089 | // NOT-IMPLEMENTED-TRACKED[E-089] @ngxson : dft model may have different n_embd than the tgt model,… | L8-0792 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-098 | TODO | src/model_server/model_context.cpp:4735 (baseline) | // TODO: try to terminate only the largest active slot/sequence and continue with the rest | E-090 | // NOT-IMPLEMENTED-TRACKED[E-090]: try to terminate only the largest active slot/sequence and conti… | L8-0793 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-099 | TODO | src/model_server/model_context.cpp:4745 (baseline) | // TODO: update slot state based on fusion_model_memory_seq_pos_min() and fusion_model_memory_seq_p… | E-091 | // NOT-IMPLEMENTED-TRACKED[E-091]: update slot state based on fusion_model_memory_seq_pos_min() and… | — | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-100 | TODO | src/model_server/model_context.cpp:4749 (baseline) | // TODO: handle ret == 2 (abort) when we start aborting | E-092 | // NOT-IMPLEMENTED-TRACKED[E-092]: handle ret == 2 (abort) when we start aborting | L8-0795 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-101 | TODO | src/model_server/model_context.cpp:4783 (baseline) | // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TA… | E-093 | // NOT-IMPLEMENTED-TRACKED[E-093]: avoid restoring the draft context and re-evaluating the drafted … | L8-0786, L8-0796 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-102 | TODO | src/model_server/model_context.cpp:4795 (baseline) | // TODO: handle error | E-094 | // NOT-IMPLEMENTED-TRACKED[E-094]: handle error | L8-0797 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-103 | TODO | src/model_server/model_context.cpp:4834 (baseline) | // TODO @ngxson : it's tricky to make sub-batch compatible with common_sampler_sample_and_accept_n, | E-095 | // NOT-IMPLEMENTED-TRACKED[E-095] @ngxson : it's tricky to make sub-batch compatible with common_sa… | L8-0798 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-104 | TODO | src/model_server/model_context.cpp:4930 (baseline) | result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs | E-096 | result.prob         = 1.0f; // NOT-IMPLEMENTED-TRACKED[E-096]: set it here instead of doing inside … | L8-0799 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-105 | TODO | src/model_server/model_context.cpp:5378 (baseline) | // TODO: this log can become very long, put it behind a flag or think about a more compact format | E-097 | // NOT-IMPLEMENTED-TRACKED[E-097]: this log can become very long, put it behind a flag or think abo… | L8-0800 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-106 | TODO | src/model_server/model_context.cpp:5398 (baseline) | // OAI compatible path with MTMD and a raw prompt string. TODO It can be moved to the path below. | E-098 | // OAI compatible path with MTMD and a raw prompt string. NOT-IMPLEMENTED-TRACKED[E-098] It can be … | L8-0801 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-107 | TODO | src/model_server/model_context.cpp:5405 (baseline) | // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks | E-099 | // tasks.reserve(inputs.size()); // NOT-IMPLEMENTED-TRACKED[E-099]: this is inaccurate due to child… | L8-0802 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-108 | TODO | src/model_server/model_context.cpp:6051 (baseline) | tokenized_prompts[0].fusion_server_get_tokens() // TODO: this could maybe be multimodal. | E-100 | tokenized_prompts[0].fusion_server_get_tokens() // NOT-IMPLEMENTED-TRACKED[E-100]: this could maybe… | L8-0803 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-109 | TODO | src/model_server/model_context.cpp:7343 (baseline) | // TODO @ngxson : refactor this code block, move this to server-common and reuse it in other places | E-101 | // NOT-IMPLEMENTED-TRACKED[E-101] @ngxson : refactor this code block, move this to server-common an… | L8-0804 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-110 | TODO | src/model_server/model_decision.cpp:1502 (baseline) | // TODO: pack spoken questions | E-102 | // NOT-IMPLEMENTED-TRACKED[E-102]: pack spoken questions | L8-0805 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-112 | TODO | src/model_server/model_models.cpp:21 (baseline) | #include <cpp-httplib/httplib.h> // TODO: remove this once we use HTTP client from download.h | E-103 | #include <cpp-httplib/httplib.h> // NOT-IMPLEMENTED-TRACKED[E-103]: remove this once we use HTTP cl… | L8-0807 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-113 | TODO | src/model_server/model_models.cpp:346 (baseline) | // TODO: maybe validate preset before rendering ? | E-104 | // NOT-IMPLEMENTED-TRACKED[E-104]: maybe validate preset before rendering ? | L8-0808 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-114 | TODO | src/model_server/model_models.cpp:2113 (baseline) | // TODO: add support for this in Fusion Chat | E-105 | // NOT-IMPLEMENTED-TRACKED[E-105]: add support for this in Fusion Chat | — | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-115 | TODO | src/model_server/model_models.cpp:2266 (baseline) | // TODO: add other fields from the GGUF metadata | E-106 | // NOT-IMPLEMENTED-TRACKED[E-106]: add other fields from the GGUF metadata | L8-0810 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-116 | TODO | src/model_server/model_models.h:42 (baseline) | // TODO: also add downloading state when the logic is added | E-107 | // NOT-IMPLEMENTED-TRACKED[E-107]: also add downloading state when the logic is added | L8-0811 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-117 | TODO | src/model_server/model_models.h:403 (baseline) | //     state = loading     -> payload = {} (TODO: add progress info) | E-108 | //     state = loading     -> payload = {} (NOT-IMPLEMENTED-TRACKED[E-108]: add progress info) | L8-0812 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-119 | TODO | src/model_server/model_schema.cpp:206 (baseline) | // TODO: to keep things simple, we disable speculative parameter adjustments for now | E-109 | // NOT-IMPLEMENTED-TRACKED[E-109]: to keep things simple, we disable speculative parameter adjustme… | L8-0814 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-120 | TODO | src/model_server/model_schema.cpp:208 (baseline) | // TODO: for now, be able to adjust only the draft-model based speculative parameters | E-110 | // NOT-IMPLEMENTED-TRACKED[E-110]: for now, be able to adjust only the draft-model based speculativ… | L8-0815 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-121 | TODO | src/model_server/model_schema.cpp:595 (baseline) | // TODO @ngxson : change the default values based on model | E-111 | // NOT-IMPLEMENTED-TRACKED[E-111] @ngxson : change the default values based on model | L8-0816 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-122 | TODO | src/model_server/model_server.cpp:518 (baseline) | // TODO: mmproj is not in fusion_model_get_memory_breakdown, a multimodal model is underestimated | E-112 | // NOT-IMPLEMENTED-TRACKED[E-112]: mmproj is not in fusion_model_get_memory_breakdown, a multimodal… | — | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-123 | TODO | src/model_server/model_slot_sched.h:34 (baseline) | // TODO: slot files do not store it | E-113 | // NOT-IMPLEMENTED-TRACKED[E-113]: slot files do not store it | L8-0817 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-127 | TODO | src/model_server/model_task.h:17 (baseline) | // TODO: prevent including the whole server-common.h as we only use server_tokens | E-114 | // NOT-IMPLEMENTED-TRACKED[E-114]: prevent including the whole server-common.h as we only use serve… | L8-0821 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-128 | TODO | src/model_server/model_task.h:43 (baseline) | // TODO: change this to more generic "response_format" to replace the "format_response_*" in server… | E-115 | // NOT-IMPLEMENTED-TRACKED[E-115]: change this to more generic "response_format" to replace the "fo… | L8-0822 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-130 | TODO | src/model_server/model_task.h:175 (baseline) | // TODO @ngxson : remove this field and implement a mapping task_id -> idx in the response_reader | E-116 | // NOT-IMPLEMENTED-TRACKED[E-116] @ngxson : remove this field and implement a mapping task_id -> id… | L8-0824, L8-0825 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-131 | TODO | src/model_server/model_task.h:373 (baseline) | // TODO @ngxson : remove this field and implement a mapping task_id -> idx in the response_reader | E-117 | // NOT-IMPLEMENTED-TRACKED[E-117] @ngxson : remove this field and implement a mapping task_id -> id… | L8-0824, L8-0825 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-132 | TODO | src/tokenizer/text_unicode.cpp:1409 (baseline) | // TODO: Revisit this regex, in case there are any subtle tokenization differences with the origina… | E-118 | // NOT-IMPLEMENTED-TRACKED[E-118]: Revisit this regex, in case there are any subtle tokenization di… | L8-0614 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-134 | TODO | include/fusion/common/fusion_preset.h:36 (baseline) | // TODO: maybe implement to_env() if needed | E-001 | // NOT-IMPLEMENTED-TRACKED[E-001]: maybe implement to_env() if needed | L8-0669 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-135 | TODO | include/fusion/common/jinja/runtime.h:784 (baseline) | // TODO: probably allow print value_none as "None" string? currently this breaks some templates | E-002 | // NOT-IMPLEMENTED-TRACKED[E-002]: probably allow print value_none as "None" string? currently this… | L8-0651 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-136 | TODO | include/fusion/common/jinja/value.h:173 (baseline) | // TODO: C++20 <=> operator | E-003 | // NOT-IMPLEMENTED-TRACKED[E-003]: C++20 <=> operator | L8-0665 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-137 | TODO | include/quant/fusion_mtmd.h:315 (baseline) | FUSION_MTMD_API size_t       fusion_mtmd_image_tokens_get_n_tokens(const fusion_mtmd_image_tokens *… | E-004 | FUSION_MTMD_API size_t       fusion_mtmd_image_tokens_get_n_tokens(const fusion_mtmd_image_tokens *… | — | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-138 | TODO | include/quant/fusion_mtmd.h:316 (baseline) | FUSION_MTMD_API const char * fusion_mtmd_image_tokens_get_id      (const fusion_mtmd_image_tokens *… | E-005 | FUSION_MTMD_API const char * fusion_mtmd_image_tokens_get_id      (const fusion_mtmd_image_tokens *… | — | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-139 | TODO | include/quant/fusion_mtmd.h:318 (baseline) | FUSION_MTMD_API fusion_mtmd_text_pos    fusion_mtmd_image_tokens_get_n_pos   (const fusion_mtmd_ima… | E-006 | FUSION_MTMD_API fusion_mtmd_text_pos    fusion_mtmd_image_tokens_get_n_pos   (const fusion_mtmd_ima… | — | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |
| B-140 | TODO | include/quant/fusion_mtmd_helper.h:67 (baseline) | // TODO @ngxson : allow "placeholder" bitmap output for counting tokens | E-007 | // NOT-IMPLEMENTED-TRACKED[E-007] @ngxson : allow "placeholder" bitmap output for counting tokens | L8-0720 | Not implemented; loud in-place `NOT-IMPLEMENTED-TRACKED[E-id]`; original comment retained; no claim made; ledger cross-reference where a matching row exists; no verification performed. |

## Verification performed

- Full project `cmake --build .ztmp/build-ggmltodo -j1`; targeted `-j1` rebuilds + runs:
  `test_jinja_fixes` (32 checks, 0 failures), `test_speculative_eagle3` (3 checks,
  0 failures), `test_model_schema_tmaxprompt` (6 checks, 0 failures),
  `test_ggmltodo_fixes` (44 checks, 0 failures), plus full build. Standalone tensor-core
  `cmake` configure.
  **Never** ran `test_grammar*` or `test_fusion_seams`. No `test_grammar` /
  `test_grammar_integration` / `test_grammar_parser` / `test_json_schema_to_grammar`
  (grammar) or `test_fusion_seams`.
- Re-grep: `rg -n "\b(TODO|FIXME|XXX|HACK)\b" src include third_party/tensor-core`
  -> no hits. Also `rg -n "\b(TODO|FIXME|XXX|HACK)\b" src include
  -g '!third_party/tensor-core/**'` -> no hits.
- Build warnings in unrelated `src/inference/grammar.cpp` (mismatched-tags) pre-existing.
- No push/PR; no ledger edits; scratch files removed.

## Limits / UNVERIFIED

- Tracked items recorded, not implemented; no claim. Full disposition correctness for
  upstream TODOs relies on original comment + ledger match; no per-item verification of
  whether a future upstream release has implemented them.
- **Case folding:** `folded_cmp_value` applies `std::tolower` per byte; only ASCII
  letter case is folded. Parity with Jinja/Python `.lower()` case-insensitivity for
  **non-ASCII** UTF-8 is UNVERIFIED (and likely not folded); ASCII test coverage only.
  UTF-8 codepoint (not grapheme-cluster) semantics match upstream Jinja; no
  combining-sequence test.
- **Cycle detection** for `value_to_string_repr` (+ `value_to_json_internal`,
  `gather_string_parts_recursive`) is *recursion-depth* bounding
  (`FUSION_JINJA_RECURSIVE_LIMIT`), not per-object visited-set; a true self-referential
  cycle throws; shared acyclic references at sibling branches are fine. Other render
  paths rely on existing shared depth checks.
- **t_max_prompt_ms:** no live-model request test (no model assets in environment).
  Schema range [-1, INT64_MAX]; `-1` = unlimited; enforcement only when value `> 0`;
  `0` accepted by schema but is not a positive limit. `slot.stats.t_start` readiness for
  first check on freshly loaded slots is UNVERIFIED at runtime; `t_start > 0` guard
  means no limit check if not set. Error type `FUSION_SERVER_ERROR_TYPE_SERVER`; slot
  released; error `send_error("prompt processing time limit exceeded", ...)`. Measurement
  `(fusion_tensor_time_us() - slot.stats.t_start) / 1000 > t_max_prompt_ms`, matching
  `t_max_predict_ms` pattern. Whether shared-prefix (`wait_shared`) / cached-prompt slots
  set `t_start` to prompt-processing start vs full-slot start UNVERIFIED. Prompt
  processing *start* stamping itself unchanged. t_start_prompt_* renames not attempted.
- Comment whitespace control tested for comment lstrip/rstrip markers;
  statement lstrip/rstrip markers share lexer logic but tests target comments.
- `slice` slicing = UTF-8 codepoint, not byte, not grapheme. `slice(1,3)`, `slice(0,2)`
  on `a` + U+00E9 + U+4E2D + `b` verified; negative step / clamping rely on existing
  `slice()` helper, not re-tested.
- `split` / `rsplit` operate on byte-level whitespace? Python `str.split()` splits Unicode
  whitespace; this implementation splits `std::isspace` ASCII whitespace. UNVERIFIED for
  non-ASCII whitespace runs. (Original FIXME only requested unspecified-delimiter
  behavior; ASCII tested.)

## Round 2 (rebase onto `d56c944`; tracked 118 -> 104, bare 1 -> 0)

Branch reset onto integrator tip `d56c944` (round-1 slice already integrated
there; tree-verified identical census/tests, with `src/common/jinja/value.cpp`
and `src/model_server/model_context.cpp` carrying newer upstream fixes; old tip
kept as local backup branch `slice/ggml-todos-pre-d56-backup`). The rebase
surfaced 1 new bare marker from upstream (`src/model/arch/grovemoe.cpp:10`,
quoted prose "upstream TODO notes ..." -> reworded; bare now 0).

Implemented (9) — tags removed, code + test evidence:

- **E-001** `fusion_preset::to_env()` (`include/fusion/common/fusion_preset.h`,
  `src/common/fusion_preset.cpp`): env-name -> value map; options without an
  env name omitted. Proof: `tests/test_preset_env.cpp` (4 checks).
- **E-004/E-005/E-006** `fusion_mtmd_image_tokens_get_n_tokens/_id/_n_pos`
  marked `DEPRECATED(...)` in `include/quant/fusion_mtmd.h` with chunk-API
  hints (mirrors the existing `get_nx`/`get_ny` deprecations); internal
  callers migrated (`fusion_mtmd.cpp` chunk getters via direct member +
  shared `fusion_mtmd_image_tokens_n_pos_impl`, `fusion_mtmd_helper.cpp` via
  chunk API; one internal-only site keeps a diagnostic-suppressed call with
  rationale). Proof: full build (no deprecation warnings) +
  `fusion_mtmd_runtime_verify` (538 checks, 0 failures) +
  `fusion_mtmd_media_smoke` OK.
- **E-056** hand-rolled base64 decoder in `src/model_server/model_common.cpp`
  replaced by `fusion_base64::decode` (`fusion/common/fusion_base64.hpp`,
  loose + whitespace-stripped to preserve media call-site tolerance; invalid
  characters now throw `fusion_base64_error` instead of silently truncating).
  Proof: `tests/test_server_base64_tokens.cpp` (10 checks incl. tokens copy).
- **E-109** (+ E-110 draft subset): `speculative.n_max` / `n_min` / `p_min` /
  `type` schema fields enabled in `src/model_server/model_schema.cpp`
  (also fixed a latent missing-paren typo in the never-compiled `#if 0`
  block). Ngram lookup fields remain disabled under `E-110`. Proof:
  `tests/test_model_schema_specfields.cpp` (10 checks).
- **E-064** `fusion_server_tokens` made copyable via deep clone (media
  chunks are `unique_ptr`-owned: copy ctor/assign delegate to the existing
  `clone()`/`fusion_mtmd_input_chunk_copy` path in `model_common.cpp`;
  a defaulted copy was tried first and correctly failed to compile).
  Proof: `tests/test_server_base64_tokens.cpp`.
- **E-035** `fusion_mtmd_graph::build_mm(w, b, x)` bias overload
  (`fusion_mtmd_graph.h/.cpp`); `build_ffn` up/gate/down bias adds now go
  through it (tensor naming/trace order preserved). Proof: full build +
  mtmd runtime verify (above).
- **E-053** conformer encoder FFN activation read from `hparams.ffn_op`
  (both encoder FFNs); loader sets `FFN_SILU` for the conformer-audio
  projectors (`LFM2A`/`D1OMNI_A`) in `fusion_mtmd_model.cpp`. Proof: full
  build + mtmd runtime verify (synthetic); no real-weight conformer run.

Removed-justified (5 tracked + 1 new bare):

- **E-107** `DOWNLOADING` state already exists and is actively used
  (`model_models.cpp` sets/checks it); stale comment removed.
- **E-070** mtmd-batch log line already trace-gated (`FUSION_SLT_TRC`,
  below debug); reworded — moving it to debug would raise verbosity.
- **E-099** dead commented-out `tasks.reserve(...)` line deleted.
- **E-028** short-audio case already fails loudly (`return false` from
  `log_mel_spectrogram`, propagated by callers); comment now states why.
- **E-087** checkpoint guard verified necessary: `pos_min < 0` means the
  sequence has no KV range (`fusion_model_memory_seq_pos_min() == -1`), so
  checkpointing would record an invalid range; comment now says so.
- `src/model/arch/grovemoe.cpp:10` quoted-prose marker reworded (above).

Attempted, reverted (still tracked): **E-114** — extracting
`fusion_server_tokens` into `model_tokens.h` cascades: `model_task.h` also
needs `fusion_server_slot_stats`, `fusion_server_error_type`,
`fusion_server_metrics`, chat types, and the `fusion_server_json` /
`fusion_server_raw_buffer` aliases from `model_common.h`. A tokens-only
extraction does not remove the include; reverted cleanly, E-114 stays
tracked (whole-include removal needs a broader common-header split).

Round-2 counts: bare **1 -> 0**; tracked **118 -> 104** (9 implemented +
5 removed-justified; E-110 partial — draft subset implemented, ngram
remainder still tagged). Tests run `-j1`: new `test_preset_env`,
`test_model_schema_specfields`, `test_server_base64_tokens` + regressions
`test_jinja_fixes` (32), `test_model_schema_tmaxprompt` (6),
`test_ggmltodo_fixes` (44), `test_speculative_eagle3` (3),
`fusion_mtmd_runtime_verify` (538), `fusion_mtmd_media_smoke` — all pass.
Never built/ran: `test_grammar*`, `test_fusion_seams`. No push/PR.

## Round 4 (rebase onto `8c93ba2`; tracked 94 -> 78, bare 0 -> 0)

Branch reset onto integrator tip `8c93ba2` (round-3 integrated there; old
tip kept as local `slice/ggml-todos-pre-8c93-backup`). Live rescan at tip:
bare 0, tracked 94. After: bare 0, tracked 78 (16 resolved).

Implemented (12) — tags removed:

- **E-002** `gather_string_parts_recursive` renders `value_none` as `"None"`
  (`include/fusion/common/jinja/runtime.h`); previously dropped silently.
  Proof: `tests/test_jinja_fixes.cpp` (38 checks).
- **E-008/E-009** console tab-completion displays all candidates on their
  own line before applying the first, and moves the cursor to the
  candidate byte position for a single exact match
  (`src/common/fusion_console.cpp`). Proof: build (interactive path).
- **E-025** Qwen3TTS generation defaults moved to hparams
  (`gen_temp`/`gen_top_k`/`gen_top_p`, loader sets 0.9/50/1.0; gen switch
  reads hparams like LFM3A). Proof: mtmd runtime verify.
- **E-061/E-062/E-063** FIM infill formatting inputs: project name,
  current filename, and prefix:suffix ratio are parameters of
  `fusion_server_format_prompt_infill` (defaults preserve prior behavior);
  the infill handler passes optional `fim_project_name` /
  `fim_current_filename` / `fim_prefix_ratio` request fields.
- **E-071** `try_clear_idle_slots()` now purges the idle slot with the
  longest retained prompt (most KV freed per purge) instead of the first.
- **E-076** indentation scan resumes from a per-slot cache
  (`indent_scan_*`) instead of recounting the line prefix every token.
- **E-104** `fusion_preset::to_args()` validates: arg-less options throw
  (previously `args.back()` UB); preset-only options still skip. Proof:
  `tests/test_preset_env.cpp` (9 checks).
- **E-108** loading progress is now emitted: child sends
  `{stages, current, value}` -> router stores `meta.progress` -> `/models`
  `model_info["progress"]` when non-null (`model_models.cpp`).
- **E-065/E-066/E-067** definitions of the four response-format functions
  (embeddings oaicompat, rerank response, infill prompt, rerank template)
  moved from `model_common.cpp` to `model_task.cpp`; declarations unchanged.

Removed-justified (2) — deliberate semantics documented in code:

- **E-014** the string-coercion filter list in `apply_filter_by_name` IS
  the central automatic mechanism; comment now states the contract
  (`src/common/jinja/value.cpp`).
- **E-015** string/number comparisons deliberately coerce numbers by
  string representation (templates rely on it; Python would raise);
  comment now states the semantics.

Tightened loud markers (still tracked, blocker evidence added):

- **E-041** `rope_theta` stays hardcoded 1e6: no GGUF key for
  `code_predictor_config.rope_theta` is read anywhere in the loader (only
  audio-rope dims keys exist); per-checkpoint override needs a new GGUF
  key + converter support (`fusion_mtmd_model.cpp`).
- **E-059** cannot blindly reuse `fusion_model_detokenize`: it renders via
  `vocab.token_to_piece` with a remove-special switch, while
  `fusion_common_token_to_piece` honors the special-token unparse flag;
  needs a shim detokenize variant with matching semantics first
  (`model_common.cpp`).

Round-4 counts (live grep): bare **0 -> 0**; tracked **94 -> 78**.
Tests `-j1`: `test_jinja_fixes` (38), `test_preset_env` (9),
`test_model_schema_specfields` (10), `test_server_base64_tokens` (10),
`fusion_mtmd_runtime_verify` (670 checks), `fusion_mtmd_media_smoke` —
all pass; full build clean. Never built/ran: `test_grammar*`,
`test_fusion_seams`. No push/PR. Session report filed outside the branch
(`C:\Users\thaku\Workspaces\fusion\report\`) per round-4 rules.

## Final verification pass 2 (tip `718a0b8`; tracked 51, bare 0)

Re-verified against tip `718a0b8` (rounds' census integrated upstream as
`077eb18`): bare 0, tracked 51 — unchanged. New-surface probes:

- Executor `.quant` load + speculative detect + QW01 peek were already
  accounted (E-119/E-121/E-122 closed); no additional item becomes
  implementable from them.
- `fusion_model_n_rs_seq()` still returns 0
  (model_shim_runtime.cpp:2455) → E-083/E-093 hold.
- GLU enum still has no SIGLU (quant_tensor.h:468-475) → E-052 holds.
- `equal_seqs()` ubatch requirement stands (lfm_base.cpp:27,
  mamba_base.cpp:38/135) → E-069 holds.
- `fusion_common_measure_memory` still throws (model_shim_misc.cpp:381)
  → E-112 holds; breakdown covers weights only (no mmproj row).
- No `task_results_state` type exists → E-068 holds; no
  `code_predictor_config` GGUF key read anywhere → E-041 holds.
- No websocket/streaming surface in download params → E-103 holds;
  speculative process still bool-only → E-094 holds.

Conclusion unchanged: all 51 proven-blocked with verified evidence.

## Final verification pass (tip `1fc6b54`; tracked 51, bare 0)

Per-item live re-verification of all 51 remaining tracked markers
(`rg -n "NOT-IMPLEMENTED-TRACKED" src include third_party/tensor-core`
→ 51 lines, listed in the session report). Every marker is still loud
at its site; blocker evidence re-checked live this pass:

- `fusion_model_n_rs_seq()` still returns 0 (model_shim_runtime.cpp:2455)
  → E-083/E-093 blocked as recorded.
- GLU enum has no SIGLU op (quant_tensor.h:468-475) → E-052 blocked.
- Executor requires equal-length ubatch sequences
  (`ubatch().equal_seqs()`, lfm_base.cpp:27, mamba_base.cpp:38/135)
  → E-069 blocked as recorded.
- `fusion_remote_params` has no websocket/streaming surface
  (fusion_download.h:34-43) → E-103 blocked as recorded.
- Speculative process returns bool only → E-094 blocked as recorded.
- No newly-landed surface makes any of the 51 implementable today;
  nothing was changed this pass except this appendix.

E-119/E-121/E-122 final states (verified live at this tip):

- **E-119 IMPLEMENTED** (this bucket, round 8):
  `load_quant_arch_manifest_from_bytes` +
  `make_arch_model_from_quant_bytes` (quant_arch_load.cpp:931/966);
  `make_arch_model_from_bytes` sniffs QUA1 and dispatches
  (arch_factory.cpp:569).
- **E-121 CLOSED upstream**: QUA1 sniff branch in
  `fusion_speculative_types_from_gguf` (fusion_speculative.cpp:184),
  detection tail carries dflash/eagle3/MTP like the GGUF walk.
- **E-122 CLOSED upstream**: `quant_peek_info` falls through to
  `quant_wire_peek_info` (model_shim_runtime.cpp:1210).

Final counts (live grep): bare **0**; tracked **51** (all
proven-blocked with verified exact evidence above/classified in
Round 16).

## Round 16 (tracked 51 -> 51, bare 0 -> 0; proven-blocked audit)

Full re-audit of the remaining 51 tracked items against live code.
Every item now carries an exact blocker at its site; classification:

- **Stub/missing API surface**: E-077 (no covered-range from state save),
  E-083/E-093 (`fusion_model_n_rs_seq()` shim stub returns 0,
  model_shim_runtime.cpp), E-090 (no batch token-removal API),
  E-091 (no processed-count error surface), E-094 (bool-only
  speculative-process result), E-095 (no per-sub-batch sampler API),
  E-037 (sampler API is context-bound), E-059 (detokenize special-token
  semantics mismatch), E-060 (no streaming tokenize API), E-069
  (unequal-length ubatches absent in executor), E-085 (batch render does
  not request logits without memory), E-103 (download.h lacks
  websocket/streaming surface), E-112 (measure-memory shim throws),
  E-114 (header-split cascade), E-057 (no media-limit params fields).
- **Missing metadata/spec**: E-038/E-039 (upstream preprocessor configs
  not vendored), E-041 (no GGUF code_predictor_config key), E-043
  (converter proj-type metadata key), E-045/E-046/E-016 (merge-frames
  batch API + tokenize/graph agreement), E-102 (LFM3-D1 packing format
  unspecified), E-105 (Fusion Chat props contract undefined),
  E-115 (coordinated res_type rename), E-010 (continuation-line input
  mode), E-055 (transcription request spec), E-042 (merged loader table).
- **Tensor-core capability absent**: E-052 (no SIGLU glu op), E-051
  (mul_mat permuted operands unsupported).
- **Hardware/platform**: E-040 (CUDA depthformer head-dim-32 FA kernel),
  E-054 (Metal fast-math numerics).
- **Design decisions pending**: E-068 (task_results_state type absent),
  E-072 (aLoRA keep-last vs reject), E-073/E-075 (backend sampling
  completeness), E-074 (TTS backend sampling unverified), E-081
  (decode split would duplicate ret-code handling), E-084 (admission vs
  transition split), E-086/E-088 (mixed-batch-everywhere precondition),
  E-092 (abort producer absent), E-098 (OAI files path differs),
  E-020 (per-part consumption audit), E-023 (placeholder entry audit),
  E-026 (closed round 15), E-031/E-034 (QWEN_VIDEO graph work),
  E-044 (Gemma3N audio graph missing), E-048 (sched_reserve shapes),
  E-049 (per-model warmup hooks absent).

Round-16 counts (live grep): bare **0 -> 0**; tracked **51 -> 51**
(no item safely implementable without its named surface; all blockers
re-verified against live code this round).

## Round 15 (tracked 52 -> 51, bare 0 -> 0; documented placeholders)

Removed-justified (1):

- **E-026**: the gen_wav batch placeholder entry is the current contract
  (no hidden-state input); future hidden-state models thread real embd
  via `inp->embd` like the sibling entry. Comment now states this.

Tightened (still tracked, exact blockers): E-039 (upstream KimiVL
preprocessor config not vendored).

Round-15 counts (live grep): bare **0 -> 0**; tracked **52 -> 51**.
Tests `-j1`: `fusion_mtmd_runtime_verify` (1041 checks, 0 failures) —
pass. Never built/ran: `test_grammar*`, `test_fusion_seams`. No push/PR.

## Round 14 (tracked 54 -> 52, bare 0 -> 0; batch preprocess + lead-pad helper)

Implemented (2):

- **E-021**: `fusion_mtmd_image_preprocessor::preprocess_batch()` batch
  entry (default loops the single-image path, preserving grid/overview
  semantics for size-1 batches); the tokenizer now preprocesses
  contiguous still runs in one batch call (video frames keep their
  per-frame entry point; input order preserved).
- **E-022**: DeepSeek4V lead-pad alignment extracted to
  `fusion_mtmd_deepseek4v_lead_pad()`.

Tightened (still tracked, exact blockers): E-031/E-034 (QWEN_VIDEO graph
work), E-049 (per-model warmup hooks absent), E-051 (mul_mat permuted
operands unsupported in tensor-core).

Round-14 counts (live grep): bare **0 -> 0**; tracked **54 -> 52**
(base reconciled: tip carried extra tracked items vs parked branch).
Tests `-j1`: `fusion_mtmd_runtime_verify` (1041 checks),
`fusion_mtmd_media_smoke`, `test_arch_models` — all pass. Never
built/ran: `test_grammar*`, `test_fusion_seams`. No push/PR.

## Round 13 (tracked 55 -> 53, bare 0 -> 0; graph-sig set + tightening)

Implemented (1):

- **E-081/E-047 pair note**: E-047 implemented — `alloc_graph` keeps every
  reserved graph signature (`reserved_graph_sigs` set) instead of only
  the last one, so alternating wide/tall shapes of one topology no
  longer re-reserve on every switch; `reserve_step`/
  `reserve_compute_meta` clear the set. Scheduler layout growth for
  genuinely bigger graphs is unchanged.

Count note (corrected on resume onto `d1145e6`): E-048 marker verified
intact at its sched_reserve site (subcontext.cpp:124). Live recount
after replaying rounds 11-13 onto `d1145e6`: bare 0, tracked 61 (tip
carried additional upstream tracked items beyond the parked branch's
54). E-081 remains tracked (tightened only).

Tightened (still tracked, exact blockers): E-042 (merged loader table
needed), E-043 (proj-type metadata key from converter), E-044 (Gemma3N
audio graph missing), E-048 (`sched_reserve` still one shape per
signature set), E-081 (decode ret-code duplication).

Round-13 counts (live grep): bare **0 -> 0**; tracked **55 -> 53**.
Tests `-j1`: `test_kv_server_lifecycle` (41 checks),
`test_arch_models` (all checks passed), `fusion_mtmd_runtime_verify`
(963 checks), `fusion_mtmd_media_smoke` — all pass. Never built/ran:
`test_grammar*`, `test_fusion_seams`. No push/PR.

## Round 12 (tracked 56 -> 55, bare 0 -> 0; digit-grouping pin)

Verified (1) — semantics pinned by test:

- **E-118**: `unicode_regex_split_custom_afmoe`
  (`\d{1,3}(?=(?:\d{3})*\b)`) pinned in `tests/test_text_unicode.cpp`:
  pure digits group 3-from-right (`1234567 -> 1|234|567`); in mixed text
  the leading partial group merges with the preceding non-digit run
  (`abc1234567xyz -> abc1|234|567|xyz`, the regex's actual behavior).
  Marker replaced by the pin reference.

Tightened (still tracked, exact blockers): E-010 (continuation-line input
mode absent), E-105 (Fusion Chat router-props contract undefined),
E-115 (coordinated res_type rename).

Round-12 counts (live grep): bare **0 -> 0**; tracked **56 -> 55**.
Tests `-j1`: `test_text_unicode` (exit 0), `test_arch_models` (all checks
passed), `test_kv_server_lifecycle` (41 checks) — pass. Never built/ran:
`test_grammar*`, `test_fusion_seams`. No push/PR.

## Round 11 (tracked 58 -> 56, bare 0 -> 0; task/result index removal)

Implemented (2) — fields removed, reader owns batch positions:

- **E-116**: `fusion_server_task::index` removed. The response reader
  keeps `idx_by_task_id` (task_id -> idx) populated in
  `fusion_server_post_task` / `post_tasks` (incl. child tasks); tasks no
  longer carry a copied position.
- **E-117**: `fusion_server_task_result::index` is now stamped by the
  reader at receipt (`fusion_server_next` resolves id -> idx before
  `states[idx]` update; `fusion_server_wait_for_all` placement reads the
  stamped value). All seven producer `res->index = slot.task->index`
  writes and the realtime slot's index member/ctor param deleted.

Round-11 counts (live grep): bare **0 -> 0**; tracked **58 -> 56**.
Tests `-j1`: `test_kv_server_lifecycle` (41 checks),
`test_arch_models` (all checks passed), `fusion_mtmd_runtime_verify`
(963 checks), full build — all pass. Never built/ran: `test_grammar*`,
`test_fusion_seams`. No push/PR.

## Round 10 (tracked 59 -> 58, bare 0 -> 0; ctx-shift extract)

Implemented (1):

- **E-082**: slot context-shift extracted from `pre_decode()` into
  `fusion_server_slot_apply_ctx_shift()` (model_context.cpp); behavior
  unchanged (same n_keep/n_discard math, seq_rm/seq_add, token-list sync).

Tightened (still tracked, exact blockers): E-037 (logits-array sampler
entry point missing), E-057 (no server params fields for media limits),
E-060 (no streaming tokenize API), E-085 (batch render does not request
logits without memory), E-103 (download.h has no websocket/streaming
surface; httplib needed directly).

Round-10 counts (live grep): bare **0 -> 0**; tracked **59 -> 58**.
Tests `-j1`: `test_kv_server_lifecycle` (41 checks),
`test_arch_models` (all checks passed), `fusion_mtmd_runtime_verify`
(963 checks) — all pass. Never built/ran: `test_grammar*`,
`test_fusion_seams`. No push/PR.

## Round 9 (tracked 60 -> 59, bare 0 -> 0; verified-semantics batch)

Removed-justified (1):

- **E-111**: TTS schema defaults (top_k=0/top_p=0/temp=-1 sentinels) are
  correct by construction — "not given" lets the backbone keep
  `params_base` sampling and the audio side use the model's own
  `gen_temp`/`gen_top_k` hparams defaults downstream
  (`fusion_mtmd.cpp` gen defaults). Per-model defaults already apply;
  comment now states this (`model_schema.cpp`).

Tightened (still tracked, exact blockers): E-045/E-046 (merge-frames vs
batching split blocked on a merge-frames batch API entry + E-016
tokenize/graph agreement), E-055 (transcription improvement needs a
request-spec decision), E-069 (unequal-length ubatches missing in
executor), E-092 (abort path inert until a producer returns ret==2),
E-095 (sampler per-sub-batch API missing).

Round-9 counts (live grep): bare **0 -> 0**; tracked **60 -> 59**.
Tests `-j1`: `test_arch_models` (all checks passed),
`test_docker_cache_list` (3), `test_kv_server_lifecycle` (41 checks),
`fusion_mtmd_runtime_verify` (963 checks) — all pass. Never built/ran:
`test_grammar*`, `test_fusion_seams`. No push/PR.

## Round 8 (rebase onto `f7be668`; tracked 66 -> 60, bare 0 -> 0)

Branch reset onto `f7be668` carrying the uncommitted round-8 batch across
(conflict in `quant_arch_load.cpp` resolved by rebasing the bytes-generic
wire parse onto upstream's payloads-carrying signature). Live rescan at
tip: bare 0, tracked 66. After: bare 0, tracked 60 (6 resolved).

E-119/E-121/E-122 resolutions (operator-ordered):

- **E-119 IMPLEMENTED:** in-memory .quant-BYTES factory entry.
  `load_quant_arch_manifest_from_bytes` + `make_arch_model_from_quant_bytes`
  in `src/model/quant_arch_load.cpp` (+ header); the wire-section parse
  was generalized to bytes (`load_wire_section_manifest_from_bytes`);
  `make_arch_model_from_bytes` sniffs QUA1 magic and dispatches.
  QMN1 bytes skip the tensor-table cross-check (documented, same trust
  as the GGUF mock-bytes path). Proof: `tests/test_arch_models.cpp`
  (.quant write -> bytes file -> factory creates model).
- **E-121 CLOSED upstream (runtime agent):** `.quant` draft detection
  landed in `src/common/fusion_speculative.cpp` (`QUA1` sniff ->
  wire-section scan, same shortcuts). Marker gone from source at tip;
  census row closed here. This slice did not edit that file.
- **E-122 CLOSED upstream:** QW01 peek landed (`quant_wire_peek_info` in
  `model_shim_runtime.cpp`: arch/context/chat-template from wire
  metadata, FQM1 envelope first, bare-flat fallback). Marker gone;
  census row closed here.

Implemented (3, this round's own batch):

- **E-011** docker manifest sidecar: `fusion_docker_resolve_model` caches
  `<model>.gguf.docker.json` (repo/tag/manifest);
  `fusion_list_cached_models()` lists sidecar-backed docker models
  offline; `fusion_download_resolve_path()` falls back to the flat cache
  file. Proof: `tests/test_docker_cache_list.cpp` (3 checks).
- **E-101** count-tokens block extracted to
  `fusion_server_count_chat_tokens()` in `model_common.cpp/.h`.
- **E-080** aLoRA disable/re-enable state encapsulated on
  `fusion_server_batch` (`alora_disable`/`alora_is_disabled`/
  `alora_reenable`); call sites migrated, behavior unchanged.

Removed-justified (1):

- **E-024**: per-entry audio chunks are deliberate (batching of same-size
  audio is supported at the batch API via E-017; merging here would
  change slot media-map identity for no token benefit). Comment now
  states this.

Tightened (still tracked, exact blockers): E-020 (per-part consumption
audit needed), E-068 (no task_results_state type exists), E-084
(admission vs transition split), E-086/E-088 (mixed-batch-everywhere
precondition), E-098 (OAI files path differs), E-112 (measure-memory
shim throws; real impl needed in fusion-common).

Round-8 counts (live grep): bare **0 -> 0**; tracked **66 -> 60**.
Tests `-j1`: `test_arch_models` (all checks passed),
`test_docker_cache_list` (3), `test_gguf_peek_info` (6),
`test_model_schema_specfields` (17), `test_server_base64_tokens` (10),
`test_kv_server_lifecycle` (41 checks), `fusion_mtmd_runtime_verify`
(963 checks), `fusion_mtmd_media_smoke` — all pass; full build clean.
Never built/ran: `test_grammar*`, `test_fusion_seams`. No push/PR.

## Round 7 (rebase onto `3534208`; tracked 69 -> 67, bare 0 -> 0)

Branch reset onto `3534208` (r6 integrated; live rescan: bare 0,
tracked 69 — one below r6's 70 because E-120's marker was already removed
upstream, see below). After: bare 0, tracked 67 (2 implemented).

GGUF census resolutions (operator-ordered):

- **E-120 CLOSED (implemented upstream, hf-vision):** native .quant
  (QUA1) mmproj loader landed in `src/fusion_mtmd/fusion_mtmd_model.cpp`
  (manifest-synthesized GGUF view, MTMDQ1/HQNT1 conventions); the marker
  is gone from source. Census row closed here.
- **E-119 retargeted (still tracked, narrower):** `.quant` factory entry
  by path exists (`make_arch_model_from_quant`,
  `src/model/quant_arch_load.cpp`); the remaining gap is only the
  in-memory bytes entry (`make_arch_model_from_bytes` still GGUF-wire
  only). Marker text updated to say exactly that.
- **E-122 verified tightened upstream (still tracked):** peek now covers
  .quant `n_ctx_train` via the QUA1 header (`quant_peek_info`); arch wire
  + chat template for .quant stay pending a QW01 wire-section peek.
  Marker text already states this accurately; no change.
- **E-121** speculative GGUF-only detection: unchanged, still tracked.

Implemented (2) — tags removed:

- **E-007** placeholder video frames for token counting:
  `fusion_mtmd_helper_video_init_params::placeholder` (default false,
  shim copy synced) flows into `fusion_mtmd_helper_video_seq` and
  `read_next_frame()` returns dims-only bitmaps when set; still-image
  placeholder path unchanged. Proof: build + `fusion_mtmd_media_smoke`
  (placeholder default/init checks added) + runtime verify. Real-video
  placeholder tokenization is UNVERIFIED (no video fixture on this host).
- **E-030** non-flash attention KQ multiply now permits BF16 accumulation
  (`quant_tensor_prec_set_acc(kq, QUANT_TENSOR_PREC_BF16)`, permissive:
  backends may still accumulate F32). Proof: mtmd runtime verify green
  at this tip (753 checks / 94 synthetic).

Round-7 counts (live grep): bare **0 -> 0**; tracked **69 -> 67**.
Tests `-j1`: `test_gguf_peek_info` (6), `test_model_schema_specfields` (17),
`fusion_mtmd_runtime_verify` (753 checks), `fusion_mtmd_media_smoke` —
all pass; full build clean. Never built/ran: `test_grammar*`,
`test_fusion_seams`. No push/PR.

## Round 6 (rebase onto `b85d665`; tracked 71 -> 70, bare 0 -> 0)

Branch reset onto feat tip `b85d665` (wt-slice-a), where rounds 1-4 were
integrated under replayed hashes but round 5 was not an ancestor; the
round-5 patch was cherry-picked cleanly (tracked back to 71), then this
round's batch applied. Live rescan after replay: bare 0, tracked 71.
After: bare 0, tracked 70 (5 implemented, 4 new GGUF census markers).

Implemented (5) — tags removed:

- **E-106** GGUF metadata in server model listing: the header peek now
  also returns `general.architecture` and `tokenizer.chat_template`
  presence; `fusion_common_gguf_info` gained `architecture_wire`;
  `fusion_server_model_meta` carries it and `/models` emits
  `architecture_wire` when known. (Also fixes two latent peek bugs:
  `has_chat_tmpl` was hardcoded false, and the `.context_length` suffix
  test compared a 16-char substring against the 15-char literal, so
  GGUF `n_ctx_train` was always 0.) Proof: `tests/test_gguf_peek_info.cpp`
  (6 checks, minimal synthetic GGUF).
- **E-110** ngram lookup schema fields enabled (`speculative.ngram_size_n` /
  `size_m` / `min_hits`), completing the draft-subset enablement from
  round 2. Proof: `tests/test_model_schema_specfields.cpp` (12 checks).
- **E-113** slot files store the prompt LoRA config: additive `SLOR`
  appendix section (path/scale/task/prefix per adapter) written after the
  draft section; restore re-resolves adapter pointers by path against
  loaded adapters, dropping unmatched entries with a warning. Pre-E-113
  files (no section) restore with an empty LoRA config, unchanged.
- **E-027** mtmd debug preprocess dump now logs per-entry content stats
  (n, min, max, mean, first values) instead of dimensions only.
- **E-019** (removed-justified): vocab-less `lookup_token` returning NULL
  is the documented contract for memory-sizing-only contexts; comment now
  states it instead of a wish.

### GGUF-only assumption census (core paths; new markers E-119..E-122)

Audited `src/model`, `src/inference`, executor/factory, mtmd loader, and
server load paths for GGUF-only assumptions not covered by the .quant
wave. The native .quant loaders (`DenseModel`/`HybridMoeModel`/
`MoeModel::load`) already reject non-.quant paths loudly with conversion
guidance — covered by design, no marker needed. Server caps peek covers
GGUF + FTINY001. New loud markers where a GGUF-only assumption is NOT
already documented at the site:

- **E-119** `src/model/arch_factory.cpp` `make_arch_model_from_bytes`:
  parses GGUF wire layout only (`parse_mock_gguf`); no .quant-bytes
  factory path exists.
- **E-120** `src/fusion_mtmd/fusion_mtmd_model.cpp` mmproj load:
  `gguf_init_from_file` only; no .quant projector loader.
- **E-121** `src/common/fusion_speculative.cpp`
  `fusion_speculative_types_from_gguf`: hand-rolled GGUF reader only;
  .quant draft models get no auto-detection.
- **E-122** `src/model_server/model_shim_runtime.cpp`
  `fusion_model_tiny_peek_info`: GGUF + FTINY001 only; .quant files peek
  as unknown (`n_ctx_train=0`, no chat template in server caps).

Round-6 counts (live grep): bare **0 -> 0**; tracked **71 -> 70**.
Tests `-j1`: `test_gguf_peek_info` (6), `test_model_schema_specfields` (12),
`test_jinja_fixes` (38), `test_preset_env` (9),
`test_server_base64_tokens` (10), `test_kv_server_lifecycle` (41 checks),
`fusion_mtmd_runtime_verify` (692 checks), `fusion_mtmd_media_smoke` —
all pass; full build clean. Never built/ran: `test_grammar*`,
`test_fusion_seams`. No push/PR.

## Round 5 (rebase onto `2c229b9`; tracked 78 -> 71, bare 0 -> 0)

Branch reset onto `2c229b9` (round-4 integrated there; mtmd-47 types since
verified — runtime verify at this tip: 692 checks / 90 synthetic; live
mtmd markers were re-checked before touching). Live rescan at tip:
bare 0, tracked 78. After: bare 0, tracked 71 (7 implemented).

Implemented (7) — tags removed:

- **E-017** audio chunks of identical size now batch: `can_batch_with`
  (audio: equal `n_tokens`, equal per-entry mel shapes, source/track
  excluded) + batch-encode sums `n_tokens` over merged entries
  (`fusion_mtmd.cpp`; the sum is required because the merged chunk's
  scalar `n_tokens` otherwise undersizes the output).
- **E-018** mtmd encode timings: context records last/total encode ms +
  call count, logged under `print_timings` from
  `fusion_mtmd_encode_chunk` and `fusion_mtmd_batch_encode`.
- **E-032** attention mask unified: `build_vit_opts::attn_mask` +
  `attn_mask_layers` replaced by one `attn_mask_for_layer(il)` callback;
  all four setters migrated (mimo-audio, muse-glimmer, music3-gen,
  deepseekocr2).
- **E-033** `kq_scale` moved to `fusion_mtmd_hparams` (0 = derive
  1/sqrt(d_head) in the graph ctor); gemma4v's post-construction override
  became the loader-set `hparams.kq_scale = 1.0f`.
- **E-078/E-079** `lora_adapters` is a dedicated server-context member,
  seeded from `params_base.lora_adapters` at load; GET/SET_LORA and
  `construct_lora_list` use it (base params no longer mutated at runtime).
- **E-096** sampled-token probability is set at the result sites via new
  `fusion_server_token_prob()`; `populate_token_probs` now only fills the
  top-probs list (precomputed candidate list passed through, no double
  softmax). Both non-spec and speculative sites migrated.

Cross-checks (operator-ordered): E-077/E-083/E-093/E-090/E-091/E-094/E-072
re-inspected against live code — none is safely implementable today; each
marker was tightened with the exact blocker (stubbed
`fusion_model_n_rs_seq()` returning 0 in `model_shim_runtime.cpp`;
state-save API returning no covered-range; no batch token-removal API;
no processed-count error surface; bool-only speculative-process result;
aLoRA keep-last vs reject product decision). Likewise tightened: E-016
(tokenize/graph padding agreement), E-023 (placeholder entry fabrication
audit), E-038 (upstream pixtral config not vendored), E-052 (no SIGLU op
in quant_tensor_glu enum). All remain loud at their sites.

Round-5 counts (live grep): bare **0 -> 0**; tracked **78 -> 71**.
Tests `-j1`: `test_jinja_fixes` (38), `test_preset_env` (9),
`test_model_schema_specfields` (10), `test_server_base64_tokens` (10),
`test_kv_server_lifecycle` (41 checks), `fusion_mtmd_runtime_verify`
(692 checks), `fusion_mtmd_media_smoke` — all pass; full build clean.
Never built/ran: `test_grammar*`, `test_fusion_seams`. No push/PR.

## Round 3 (rebase onto `698df31`; tracked 104 -> 94, bare 0 -> 0)

Branch reset onto integrator tip `698df31` (round-2 already integrated
there; old tip kept as local `slice/ggml-todos-pre-698-backup`). Live rescan
at tip confirmed the starting point: bare 0, tracked 104.

Implemented (4) — tags removed, code + test evidence:

- **E-013** `strftime_now` (`src/common/jinja/value.cpp`): output buffer now
  grows on demand (was a fixed 100-byte buffer rejecting long formats);
  empty format returns empty; null `localtime` throws. Documented limit:
  specifier coverage follows the platform CRT (as with CPython on the same
  platform; `%`-flag extensions not emulated). Proof: fixed-epoch checks in
  `tests/test_jinja_fixes.cpp` (36 checks total).
- **E-050** removed `fusion_mtmd_subcontext::encode_image()` (single-image
  wrapper); sole caller (debug encode in `fusion_mtmd.cpp`) now builds a
  one-entry batch and calls `encode_batch()`. Proof: full build +
  `fusion_mtmd_runtime_verify` (611 checks, 0 failures) + media smoke OK.
- **E-029** Hann window padding for mel spectrograms is precomputed into
  `fusion_mtmd_audio_cache::hann_window_padded` at preprocessor init
  (8 init sites; `fill_hann_window_padded(audio_n_fft)`) and reused by
  `log_mel_spectrogram`, with the previous local-padding path kept as
  fallback when no precomputed window matches. Numerics unchanged.
- **E-100** infill endpoint now rejects multimodal prompts loudly
  (`FUSION_SERVER_ERROR_TYPE_NOT_SUPPORTED`) instead of splicing media
  placeholder tokens into the FIM prompt (`model_context.cpp` post_infill).

Removed-justified (6) — deliberate/documented decisions, tags removed:

- **E-097** dead commented-out prompt log line deleted (prompt logging to
  file behind `path_prompts_log_dir` already exists in the same handler).
- **E-036** non-causal scope preconditions verified enforced by construction:
  sole caller processes one chunk and sub-batches by `n_batch`; comment now
  states the contract (`fusion_mtmd_helper.cpp`).
- **E-058** OAI logprobs shape already implemented downstream
  (`{content: [{token, bytes, logprob, top_logprobs}]}` in the oaicompat
  final/partial/chat builders, `model_task.cpp`); request-side note updated.
- **E-012** falsey preset flag without a negative arg is deliberately
  skipped silently (shared presets; throwing would reject valid presets);
  behavior pinned by new checks in `tests/test_preset_env.cpp` (7 checks).
- **E-003** C++20 `<=>` deliberately not provided: `==` (equivalent) and
  `!=` (strict nonequal) are asymmetric by design and cross-kind ordering
  is undefined in Jinja semantics; ordering stays with `value_compare()`
  (`include/fusion/common/jinja/value.h`).
- **E-089** draft/target `n_embd_inp` mismatch in speculative embedding
  batches is deliberately rejected loudly; comment now states the
  limitation instead of a wish (`model_context.cpp`).

Deliberately kept tracked this round (genuinely blocked / unsafe blind):
E-077 (SWA checkpoint range semantics), E-072 (multi-aLoRA activation
semantics), E-090/E-091 (slot termination/state on decode errors),
E-094 (speculative-process error handling design), E-106 (GGUF metadata
extension through shim parser+meta+JSON), E-057 (media download limits
need params plumbing), E-114 (common-header split cascade, round 2).

Round-3 counts: bare **0 -> 0**; tracked **104 -> 94** (4 implemented +
6 removed-justified). Tests run `-j1`: `test_jinja_fixes` (36),
`test_preset_env` (7), `test_model_schema_specfields` (10),
`test_server_base64_tokens` (10), `fusion_mtmd_runtime_verify` (611),
`fusion_mtmd_media_smoke` — all pass; full project build clean. Never
built/ran: `test_grammar*`, `test_fusion_seams`. No push/PR.
