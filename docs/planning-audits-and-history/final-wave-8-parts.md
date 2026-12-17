# Final Wave — 8-Part Division (operator order, 2026-12-07)

Everything remaining from every `.ref` project, divided into exactly 8 parts.
Base: `ed940df`. Rule (operator): agents do not stop at limitations — they
implement; only proven hardware/file gates may remain, with evidence.
Grammar test execution stays banned until the final phase (operator rule);
Part 8 prepares the capped runner, execution waits for the final phase.

## Part 1 — Archs completion (llama.cpp models)
Catalog: 27 implemented / 130 pending / 27 upstream-excluded / 1 gptj.
Owner: wave-3 `slice/archs-w3` (SmallThinker + OpenAI-MoE first, then clusters).

## Part 2 — Converters completion (llama.cpp converters + gguf-py)
50 wire archs / 27 whole-file / 8 partial / 99 untouched of 132.
Owner: wave-3 `slice/converters-w3` (SPM fixture + next batch).

## Part 3 — Runtime core completion
Executor state write-back, KV/multi-token decode, dequantize-on-load
(all wire types, mtmd glue + server loader), .quant HybridMoe loader.
Owners: wave-3 `slice/kv-state` + `slice/dequant-load`.

## Part 4 — MTMD completion
73 projectors: synthetic-verify all (5 done), CLI generation loop, audio/video.
Owner: `slice/mtmd-complete`. Real weights: operator-gated (files).

## Part 5 — Backends completion
27 tensor dirs + native DirectX (28 concepts). WebGPU WGSL embed fix,
HRX op expansion, candidate stubs (Gaudi/Tenstorrent/IPU/Cerebras/SambaNova).
Owner: `slice/backends-complete`. Hardware verification: operator-hardware-gated.

## Part 6 — HF Transformers (`.ref/transformers`)
Inventory of modeling families vs Fusion catalog, config/generation_config
C++20 parsers, tokenizer.json spec loader, GAP archs that fit backbones.
Owner: `slice/hf-wave`.

## Part 7 — Alternatives ideas + tools/tests/examples
ExLlamaV3/MLX/MLX-LM/Lemonade implementable ideas (licence-barred excluded
with evidence), gguf-py test equivalents, server python-test ports, examples.
Owner: `slice/alternatives-tools`.

## Part 8 — Final closure
Ledger wave-2 closures (979 open), telemetry gate, capped grammar runner
(prepared, not executed), PR-readiness pack (.py exclusion list), merge map.
Owner: `slice/final-closure`. Push/PR: operator order only.

## Operator-gated (cannot be iterated past by agents)
- Real mmproj verification (0/73): needs matched publisher GGUF pair outside repo.
- Backend hardware verification: needs SDKs/GPUs/TPU/Mac on host.
- Grammar integration execution: final phase per operator rule (runner Part 8).
- Push/PR: explicit operator order; `*.py` excluded on main push.

## Documentation annex (added by the final documentation pass)

The original eight-part record above is preserved verbatim,
including its operator-gated list. This annex explains how to
read it without overstating any part.

| Part element | Reading rule |
|---|---|
| Owner slice names | Historical ownership labels for that wave |
| Closure ledger numbers | Dated counts from that wave's run |
| Prepared-but-not-executed items | Exactly that: prepared, never executed |
| Operator-gated list | Hard gates; agents must not iterate past them |

## Operator-gated items restated as handling rules

1. Real mmproj verification needs a matched publisher GGUF pair
   outside the repository (recorded state 0/73 in this record).
2. Backend hardware verification needs the named SDKs and devices
   on the host; absence of hardware is a stated gap, not a pass.
3. Grammar integration execution sits in the final phase per the
   recorded operator rule; its runner was prepared in Part 8.
4. Push and pull-request actions require explicit operator order.
5. Python-file exclusion on the recorded main push is a wave-era
   instruction, quoted here as history; current work follows
   current operator orders and repository rules.

## Wave-record reading rules

1. Owner slice names are historical assignments.
2. Closure counts are that wave's run outputs.
3. Prepared items are not executed items.
4. Exclusion instructions in the record are wave-era history;
   current orders govern current work.

## Cross-references

Category index: `planning-audits-and-history/README.md`.
Closeout companions in this folder: `pr-readiness.md`,
`proven-blocked-register.md`, `engine-todo-census.md`.
Engine index: `README.md` in this folder.

## Documentation annex 2: gated-item audit

| Gate | Evidence needed to open |
|---|---|
| Publisher pair (mmproj) | Matched pair present outside the repository |
| Hardware verification | Named SDKs and devices present on host |
| Grammar execution | Final-phase rule satisfied by operator order |
| Push/PR actions | Explicit operator order recorded |

## Wave-record audit

- [ ] Original eight-part text preserved verbatim above.
- [ ] Closure counts quoted only as dated wave outputs.
- [ ] Prepared items never described as executed.
- [ ] Exclusion instructions quoted as wave-era history.

## Cross-reference closure (annex 2)

Category: `planning-audits-and-history/README.md`. Companions:
`pr-readiness.md`, `proven-blocked-register.md`. Index:
`README.md` in this folder.

## Documentation annex 3: gate audit

| Gate | Evidence needed to open |
|---|---|
| Publisher pair | Matched pair present outside repo |
| Hardware verification | Named SDKs and devices on host |
| Grammar execution | Final-phase rule satisfied |
| Push/PR | Explicit operator order recorded |

## Cross-reference closure (annex 3)

Category: `planning-audits-and-history/README.md`. Companions:
`pr-readiness.md`, `proven-blocked-register.md`. Index:
`README.md` in this folder.
