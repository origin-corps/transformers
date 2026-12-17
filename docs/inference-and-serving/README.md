# Inference and Serving (Engine)

Engine-depth index for generation, paging, KV-cache behavior, and
the production serving path. The superproject-level treatment lives
at `fusion/docs/inference-and-serving/`; this page owns the engine
record and the live file map.

## Record in this category

| File | Scope |
|---|---|
| `../kv-cache-audit.md` | KV-cache audit record. An audit is dated evidence: re-run the checks it names before acting on its verdicts, and quote its findings with its date and host context. |

## Live inference sources: `src/inference/` (14 files)

| Concern | Files |
|---|---|
| Generation core | `generator.cpp` |
| Sampling | `sampler.cpp` |
| Attention path | `inference_attention.cpp` |
| KV and paging | `inference_kv.cpp`, `inference_paging.cpp` |
| Optimization and low precision | `inference_opt.cpp`, `inference_lowprec.cpp` |
| Serving entry | `inference_serve.cpp` |
| Speculative decoding | `inference_speculative.cpp`, `speculative_decoder.cpp`, `mtp_draft_model.cpp` |
| Grammar-constrained output | `grammar.cpp`, `json_schema.cpp`, `json_schema_to_grammar.cpp` |

Headers mirror the surface in `include/quant/`: `generator.h`,
`inference_opt.h`, `sampler.h`, `speculative_decoder.h`,
`mtp_draft_model.h`, `grammar.h`, `json_schema.h`,
`json_schema_to_grammar.h`, `server_kv_paging.h`, `kv_cache.h`,
`kv_cache_quant4.h`.

## KV cache and paging semantics

Standard attention pays KV cache linear in sequence length
(`src/model/kv_cache.cpp`, with `kv_cache_quant4.cpp` as the
quantized-cache variant). Paging manages blocks for sequences in
flight and prompt-cache reuse on the server side. Cache behavior is
a correctness surface, not only a performance surface: a cache bug
produces wrong tokens, so cache changes ship with their regression
tests named below.

The constant-memory attention line (fixed-size recurrent state) is
the recorded alternative whose memory does not depend on sequence
length. Its design theorems and verification gates are documented
in the superproject research page; design theorem and measured
result are kept distinct there, and the same distinction applies
whenever this category references it.

## Speculative and draft paths

`speculative_decoder.cpp` and `mtp_draft_model.cpp` implement
draft-model speculation in the MTP lineage. Grammar-constrained
decoding (`grammar.cpp`, `json_schema_to_grammar.cpp`) bounds output
by schema-derived grammars. Both paths are guarded by the dedicated
tests listed below; capability claims for either path cite those
tests, not intentions.

## Serving layers

| Layer | Live home |
|---|---|
| Model server | `src/model_server/` (manifest consumption, generation lifecycle) |
| Production core | `src/server/` (`production` lineage; prompt-cache export; base64 token path) |
| Engine-level inference | `engines/inference/` |

## Guard tests by live name

`test_kv_cache_full`, `test_kv_cache_quant4`, `test_server_kv_paging`,
`test_server_prompt_cache_export`, `test_server_quant_serving`,
`test_server_contract`, `test_server_base64_tokens`,
`test_inference_batch`, `test_inference_opt`, `test_inference_pool`,
`test_speculative_eagle3`, `test_mtp_draft_model`,
`test_fusion_sampler_numerics`, `test_fusion_sampler_remainder`,
`test_sampler`, `test_sampling_portable`, `test_grammar_integration`,
`test_grammar_parser`, `test_grammar_portable`, `test_json_schema`,
`test_json_schema_to_grammar`, `test_production`,
`test_streaming_empty_prompt`, and `paged_kv_4m_test.cpp`.

## Identity at serve time

Serving consumes the three-source identity agreement (registry,
manifest, decision log). Checkpoint bytes decode exactly as named;
no format translation sits between training output and serving
input, because the wire contract guarantees the meaning of the
bytes. See `../codec-and-model/README.md` for the manifest side.

## Detailed annex: serving-path reading order

1. `generator.cpp` and `sampler.cpp` for the decode loop shape.
2. `inference_kv.cpp` and `inference_paging.cpp` for cache state.
3. `inference_attention.cpp` for attention variants in the path.
4. `speculative_decoder.cpp` and `mtp_draft_model.cpp` for draft
   speculation and its acceptance semantics.
5. `grammar.cpp` and `json_schema_to_grammar.cpp` for constrained
   output bounds.
6. `inference_serve.cpp` plus `src/server/` for production entry.
7. `src/model_server/` for manifest consumption and lifecycle.

## Cache-claims discipline

| Claim kind | Evidence required |
|---|---|
| Cache correctness | `test_kv_cache_full` / `test_kv_cache_quant4` names |
| Paging behavior at scale | `test_server_kv_paging`, `paged_kv_4m_test.cpp` |
| Prompt-cache reuse | `test_server_prompt_cache_export` |
| Batch throughput | `test_inference_batch` measured output |
| Speculation speedup | Guard tests plus measured runs, never extrapolation |

## Cross-reference closure (expanded)

Engine index: `../README.md`. Codec/model: `../codec-and-model/README.md`.
Superproject inference: `fusion/docs/inference-and-serving/README.md`.
Formats: `../quant-formats-and-quality/README.md`. Audit record:
`../kv-cache-audit.md` (indexed, in place).

## Detailed annex 2: audit-record handling

1. Read the audit's date and scope before any finding.
2. Re-run the named checks before acting on a verdict.
3. Quote findings with the audit's provenance attached.
4. Supersede findings with newer dated evidence, appended.
5. Never edit the audit record to match a newer tree state.

## Cross-reference closure (annex 2)

Engine index: `../README.md`. Codec/model:
`../codec-and-model/README.md`. Superproject inference:
`fusion/docs/inference-and-serving/README.md`. Formats:
`../quant-formats-and-quality/README.md`.
