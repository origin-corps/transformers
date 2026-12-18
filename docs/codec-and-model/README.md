# Codec and Model

Engine-depth index for the codec/model surface: model identity and
manifest, shared fusion model code, the MTMD (multimodal) port and
its runtime verification, the grammar/memory integration method,
and the HF audio sequence-to-sequence path. Headings and first
sections below were read from the actual files during this pass.

## Record: `MODEL_MANIFEST.md` (`SolIDX` reserved specification)

Actual title: "Model manifest (`SolIDX`) — reserved format
specification". Opening status, quoted in substance: **reserved,
documented, not implemented.** No engine reader or writer consumes
this format yet. The magic is specified so that the first
model-packaging consumer implements one format instead of inventing
a second meaning for the engine `.idx` magic.

Identity physics stated in the file:

- **Engine wire identity** is the `.idx` integrity index. Its magic
  is `Transformers-FusionIDX` (22 bytes) with `TransCenderIDX` as
  the accepted legacy alias (15 bytes).
- **Model identity** is the artifact being trained; the ruler model
  is `sol-4-flash`. A model name is not an engine name.
- `SolIDX` is not an engine `.idx` magic. It is reserved for a model
  manifest envelope describing a packaged model and its tensor
  inventory. The engine reader must reject `SolIDX`; the regression
  is `test_sha256_corrupt`, Test 8.
- Legacy names `InNova` and `InNovaIDX` are retired: kept in the
  file only so historical documents remain identifiable. Neither is
  a current identifier.

Wire layout as specified (all integers little-endian):

| Offset | Size | Field |
|---|---|---|
| 0 | 7 | Magic `SolIDX` plus one NUL byte |
| 7 | 4 | Version (1 for this specification) |
| 11 | 8 | JSON body length in bytes |
| 19 | json_length | UTF-8 JSON body, no trailing NUL |

## Record: `fusion-mtmd-port.md` (L4 slice notes)

Headings read: Layout; Wire invariance (verified mechanically);
GAP-L4-TEXT-01 filled for the landed scope; Media paths; Dropped
(recorded); Optimization passes; Build and smoke evidence (this
host); Per-model table (73 projector files); Unknowns and
follow-ups for the integrator. Dropped items are recorded in the
file rather than silently omitted — the correct pattern for scope
cuts.

## Record: `hf-audio-seq2seq.md` (final-wave slice)

Headings read: implemented this slice; NOT implemented (exact op
requirements flagged to the integrator); synthetic verification
evidence; native `.quant` audio loading slice; verified versus
inferred; per-family verdicts GAP-AUDIO (36) and GAP-SEQ2SEQ (18).
The explicit verified-versus-inferred section is the honesty model
for slice records in this category.

## Remaining records (indexed as written)

| File | Scope |
|---|---|
| `fusion-common.md` | Shared fusion model-code record |
| `fusion-model-server-generation.md` | Model-server generation path record |
| `mtmd-runtime-verification.md` | MTMD runtime verification record |
| `grammar-integration-memory-method.md` | Grammar integration and memory-method record |

## Live code this category describes

`src/codec/` (22 files: block codec, registry and planner, codebook
family, split quant engines, STE/QAT, MX hardware-aware path,
imatrix/outlier, hash digest, qckpt format, staircheck);
`src/model/` (34 entries: transformer and arch factory/executor/
graph, KV cache and quantized KV cache, MoE and hybrid families,
autograd trio, wire dequantization with tables);
`src/multimodal/` and `src/fusion_mtmd/`; `src/tokenizer/`;
`src/model_server/`.

## Guard tests by live name

`test_fusion_mtmd_cli_smoke`, `test_fusion_mtmd_hf_audio_seq2seq`,
`test_fusion_mtmd_media`, `test_fusion_mtmd_quant_audio`,
`test_fusion_mtmd_runtime_verify`, `test_fusion_mtmd_text_glue`,
`test_grammar_integration`, `test_grammar_parser`,
`test_grammar_portable`, `test_kv_cache_full`,
`test_kv_cache_quant4`, `test_model_wire`,
`test_sha256_corrupt` (Test 8: `SolIDX` rejection).

## Identity rule (final)

Three sources must agree: registry (`types.h`), manifest (this
category), decision log (wire-magic ruling). Today the agreement
for `SolIDX` is rejection discipline — reserved, specified, and
refused by the engine reader — and any change to that state is a
wire-format change requiring bounded reads, fail-closed parsing,
and a regression test.

## Detailed annex: manifest layout restated for implementers

| Offset | Size | Field | Rule |
|---|---|---|---|
| 0 | 7 | Magic `SolIDX` plus NUL | ASCII bytes `53 6F 6C 49 44 58 00` |
| 7 | 4 | Version | 1 for this specification |
| 11 | 8 | JSON length | Byte length of the UTF-8 body |
| 19 | json_length | Body | UTF-8 JSON object, no trailing NUL |

Minimum-size and empty-body validity rules are stated in the
record itself and govern any future implementation; this annex
does not extend them.

## MTMD port reading order

1. Layout section of `fusion-mtmd-port.md`.
2. Wire-invariance section (mechanically verified claim).
3. Media paths and dropped-items record.
4. Per-model projector table (73 files) for scope.
5. Runtime-verification record in this category.
6. Unknowns/follow-ups before quoting completeness.

## HF audio slice reading order

1. Implemented-this-slice section for landed scope.
2. NOT-implemented section for exact op requirements.
3. Synthetic verification evidence for proof shape.
4. Native `.quant` audio loading slice note.
5. Verified-versus-inferred section before any claim.
6. Per-family verdict tables (GAP-AUDIO 36, GAP-SEQ2SEQ 18).

## Cross-reference closure (expanded)

Quant records: `../quant-formats-and-quality/README.md`.
Serving consumption: `../inference-and-serving/README.md`.
Wire identity theorems: `fusion/docs/research-and-theorems/README.md`.

## Detailed annex 2: identity-change protocol

1. Any manifest-state change is a wire-format change.
2. Bounded reads and fail-closed parsing are mandatory.
3. A regression test lands in the same change.
4. Registry, manifest record, and decision log are updated
   together or the disagreement is stated as a blocker.
5. Legacy names stay labeled legacy wherever they remain.

## Cross-reference closure (annex 2)

Quant records: `../quant-formats-and-quality/README.md`. Serving:
`../inference-and-serving/README.md`. Theorems:
`fusion/docs/research-and-theorems/README.md`. Engine index:
`../README.md`.
Engine index: `../README.md`.

## Recorded external programme: VL-JEPA (arXiv:2512.10942)

Full deep-research documentation:
[`../../../docs/research-and-theorems/vl-jepa-arxiv-2512-10942.md`](../../../docs/research-and-theorems/vl-jepa-arxiv-2512-10942.md)
(superproject research set). Status: research recorded
2026-12-18; implementation later under the gated Phase 0-6 plan
(contract reproduction on the multimodal stack first, controlled
comparison before any superiority claim). Engine landing points
recorded there: frozen vision encoder adapter over
`src/multimodal/` and `src/fusion_mtmd/`, bidirectional predictor
in the transformer attention path, text-embedding Y-encoder
behind an adapter, selective decoding in the inference stream,
quantized predictor export through the ladder, and ECC-aware
SFT replay against catastrophic forgetting.
