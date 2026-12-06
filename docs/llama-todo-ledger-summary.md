# L8 TODO ledger — summary (generated)

- Pinned upstream commit: `4f96610ea3b7f35e27e16664dd5f3ece21cde843`
- Generator: `scripts/llama_todo_ledger.py` (rerun to regenerate; counts below are computed, not hand-written).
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

- Non-TODO rows (FIXME/XXX/HACK): `CONTEXT_READ` — the exact marker line is stored in the row `text` field as context evidence.
- TODO rows: `UNTRIAGED` — no semantic class is claimed in this slice; class totals beyond the marker counts would be fabricated.
- No row carries a closure claim (`closure: null` everywhere); closure requires evidence references added by later slices.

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
