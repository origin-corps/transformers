# Session report - ses_daf6914f6ffeLuyjSW4f4M7gYw (2026-12-08T10:57:17Z)

Role: engine-marker census completion slice. Worktree `.ztmp/wt-ggmltodo`,
branch `slice/ggml-todos`, base `080aa72`. No push/PR made. Grammar tests
(`test_grammar*`) and `test_fusion_seams` never built or run. All builds `-j1`
targeted in `.ztmp/build-ggmltodo` (Ninja Release).

## Reconciliation (stale `After: 0` vs live 142)

`docs/ggml-todo-census.md` `After: 0` is scoped only to
`third_party/tensor-core/src/**`, `third_party/tensor-core/include/**`,
`src/backend/**`; it never covered Fusion `src/**` + `include/**` nor root
`third_party/tensor-core/CMakeLists.txt`. Live re-scan (stash to `HEAD`, then
restore) confirmed: HEAD total **142** (`src` 133 + `include` 7 + tensor-core 2);
working tree after this slice: **0** bare markers
(`rg -n "\b(TODO|FIXME|XXX|HACK)\b" src include third_party/tensor-core`,
exit 1 / no hits). One substring token hit remains by design: format string
`"XXXXXX"` (mkstemp template) in `third_party/tensor-core/src/openvino-backend/`
— not a marker.

## Before / after + dispositions

Before: **142** (engine TODO 129, FIXME 10, XXX 1; src 133 + include 7; plus 2
tensor-core root CMakeLists). After: **0 bare**.

| Disposition | Count |
|---|---:|
| IMPLEMENTED (code + test evidence) | 17 (15 engine + 2 tensor-core CMake) |
| REMOVED-JUSTIFIED | 7 |
| TRACKED (`NOT-IMPLEMENTED-TRACKED[E-###]` in place + census row; not implemented) | 118 |
| Total | 142 |

Per-marker rows (baseline `B-001..B-140`, ledger ids, evidence/reason): `docs/engine-todo-census.md`;
full-scope link added to `docs/ggml-todo-census.md`. Ledger `docs/llama-todo-ledger.jsonl` untouched.

Implemented clusters: jinja UTF-8 codepoint iteration/index/slice, whitespace
split/rsplit, `case_sensitive` sort/min/max/unique/dictsort, array/tuple
repetition, comment whitespace control, circular-ref depth guard, `eagle3`
GGUF auto-detect + `eagle3-` draft prefix, `t_max_prompt_ms` schema +
prompt-loop enforcement, tensor-core standalone `project(VERSION ...)` +
non-standalone `mark_as_advanced`. Bonus pre-existing fixes found while
verifying: lexer `lstrip_blocks` absolute-index bug; jinja `.slice` arity
arg-mapping overrun. Tests added: `tests/test_jinja_fixes.cpp`,
`tests/test_speculative_eagle3.cpp`, `tests/test_model_schema_tmaxprompt.cpp`.

## Ran / passed / failed / skipped

- Full project `cmake --build .ztmp/build-ggmltodo -j1`: clean (no `error:`/`FAILED:`).
- `test_jinja_fixes`: 32 tests, 0 failures, exit 0.
- `test_speculative_eagle3`: 3 tests, 0 failures, exit 0.
- `test_model_schema_tmaxprompt`: 6 tests, 0 failures, exit 0.
- `test_ggmltodo_fixes`: 44 tests, 0 failures, exit 0.
- Standalone tensor-core `cmake -S third_party/tensor-core` configure+generate: OK.
- Skipped by order: all `test_grammar*`, `test_fusion_seams` (never built/run).
- Skipped/unverified: live-model request-level `t_max_prompt_ms` timeout (no model
  assets); non-ASCII case-fold parity (impl folds ASCII via `std::tolower`);
  grapheme-cluster slicing (slicing is per UTF-8 codepoint by design).
  Details in census "Limits / UNVERIFIED".

## Changes / commits

Two Conventional commits on `slice/ggml-todos` (this report rides the docs commit):
`feat(engine): ...` (code+tests+CMake) and `docs(census): ...` (census + link + this report).
No push/PR. Scratch helpers (`*.py`, census intermediates) deleted/ignored, not committed.

## Left undone / next

118 TRACKED items remain explicitly unimplemented (loud tags + census rows; owners are
the original `@ngxson`-style attributions preserved in place). Next: integrator review
and merge decision; ledger closure is final-closure's, not this slice's.
