# L8 TODO ledger — summary (generated)

- Pinned upstream commit: `4f96610ea3b7f35e27e16664dd5f3ece21cde843`
- Generator: `scripts/llama_todo_ledger.py` (seed mode rescans the pinned tree; `--refresh-summary` regenerates from the existing JSONL preserving closures; `--check` is the read-only reconcile gate). Counts below are computed, not hand-written.
- Ledger rows: 992 (`docs/llama-todo-ledger.jsonl`)
- Vendor register rows: 50 (`docs/llama-vendor-register.jsonl`, separate file; vendor tree is excluded from the census scan, so 992 + 50 are disjoint populations)

## Totals by marker

- TODO: 898
- FIXME: 86
- XXX: 6
- HACK: 2

## Batches (W0-W6 order)

- W0: 393
- W1: 222
- W2: 72
- W3: 151
- W4: 64
- W5: 79
- W6: 11

## Rows by top-level directory

- ggml: 393
- src: 210
- tools: 151
- common: 72
- tests: 49
- conversion: 34
- gguf-py: 23
- examples: 15
- include: 12
- ci: 9
- scripts: 6
- convert_lora_to_gguf.py: 4
- convert_hf_to_gguf_update.py: 3
- ui: 3
- .devops: 2
- .github: 2
- CMakeLists.txt: 2
- flake.nix: 2

## Triage state

- Seeded states: TODO rows `UNTRIAGED`; non-TODO rows (FIXME/XXX/HACK) `CONTEXT_READ` (exact marker line stored in row `text`). Closure waves replace these per row; `closure: null` means no closure wave has triaged the row yet.
- Current triage_state counts: {'CLOSED_VERIFIED': 132, 'IMPLEMENTED_UNVERIFIED': 10, 'OPEN_PENDING': 817, 'WONTFIX': 33}

## Closure execution (C1-C4)

- C1 `closed_verified`: implemented in the Fusion tree AND verified (named test/commit evidence in the row `closure.evidence`). Never closed on assertion alone.
- C2 `implemented_unverified`: tagged, still open (verification missing).
- C3 `open_pending`: genuinely pending — carried TODO text found in the Fusion tree, or no Fusion equivalent landed; row `closure.reason` states which, with evidence pointer.
- C4 `wontfix`: closed with recorded rationale (scope exclusion / not applicable / fixture string).
- Grammar-related rows: static evidence only; grammar tests are never run by ledger waves.

- closed_verified (C1): 132
- implemented_unverified (C2, still open): 10
- open_pending (C3): 817
- wontfix (C4): 33
- untriaged (closure null): 0
- Closures executed (C1+C4): 165
- Still open (C2+C3+untriaged): 827

| batch | closed_verified | implemented_unverified | open_pending | wontfix | untriaged |
|---|---|---|---|---|---|
| W0 | 60 | 0 | 329 | 4 | 0 |
| W1 | 6 | 5 | 211 | 0 | 0 |
| W2 | 19 | 1 | 47 | 5 | 0 |
| W3 | 38 | 3 | 97 | 13 | 0 |
| W4 | 1 | 0 | 62 | 1 | 0 |
| W5 | 0 | 1 | 71 | 7 | 0 |
| W6 | 0 | 0 | 8 | 3 | 0 |

## Pattern-collapse candidates (exact-text grouping)

- Distinct normalized texts occurring >= 2 times: 82 groups, covering 260 rows.
- These are candidates for collapse only; identical wording does not prove identical work, so no group is merged or closed here.

| pattern_group | rows | normalized text |
|---|---|---|
| PG-0072 | 43 | ggml_assert(false && ": unknown gpu") |
| PG-0038 | 13 | : refactor [tag_kv_cache_share_cells] |
| PG-0019 | 7 | : extract in a common llm_graph_context::build_inp_embd_h() |
| PG-0036 | 6 | : optimize |
| PG-0066 | 5 | case 128: { break; } |
| PG-0067 | 5 | case 512: { break; } |
| PG-0065 | 5 | case 1024: { break; } |
| PG-0031 | 5 | : make static using `ggml_build_forward_select()` |
| PG-0001 | 5 | "cache_prompt": false, # : remove this once test_cache_vs_nocache_prompt is fixed |
| PG-0022 | 4 | : handle transposed/permuted matrices |
| PG-0029 | 4 | : is this optimal ? |
| PG-0020 | 4 | : fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [tag_llama_seq_id_neg] |
| PG-0025 | 4 | : implement |
| PG-0058 | 3 | : when we start computing gradient, make a copy instead of view |
| PG-0007 | 3 | : add support for explicit memory order |

## Vendor register

- Rows: 50 in `docs/llama-vendor-register.jsonl` (separate population, excluded from the 992 census).
- By marker: {'FIXME': 1, 'HACK': 8, 'TODO': 41}
- All vendor rows are `UNTRIAGED`; vendored code is tracked for provenance, not fixed in place.

## Documentation annex (added by the final documentation pass)

The original summary above is preserved verbatim, including its
census tables. This annex explains how to read the summary
beside its two JSONL companions.

| Artifact | Role |
|---|---|
| `llama-todo-ledger-summary.md` (this file) | Human-readable summary, dated census |
| `llama-todo-ledger.jsonl` | Machine-readable ledger rows behind the summary |
| `llama-vendor-register.jsonl` | Separate vendor population (50 rows in this summary) |

## Reading rules

1. Summary numbers are generation-time counts; regenerate from
   the JSONL companions before acting on them.
2. Vendor rows are a separate population, excluded from the
   headline census number stated in this file.
3. Marker tallies in the vendor section are provenance
   accounting, not a fix queue.
4. `UNTRIAGED` vendor rows are tracked for provenance and are
   not fixed in place, per the closing line of the original.

## Cross-references

Category index: `converters-and-compatibility/README.md`.
Ledger data: `llama-todo-ledger.jsonl` (this folder).
Vendor data: `llama-vendor-register.jsonl` (this folder).
