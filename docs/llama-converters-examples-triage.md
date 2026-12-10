# L8 triage — converters / examples / pocs / scripts / data field

Pinned upstream: `4f96610ea3b7f35e27e16664dd5f3ece21cde843` (read-only).
Fusion placement justification: the wire-format library and HF converter
core live under `src/adapters/` beside the pre-existing bridge loaders
(`gguf_bridge`, `safetensors_bridge`). `src/tokenizer/` holds BPE
tokenization only, so a file-format concern does not belong there.
Adapted files carry translation notices naming the pinned source; wire
strings (magic, metadata keys, tensor names, architecture names) are kept
byte-identical because the on-disk format requires them, while all
identifiers are Fusion-native.

## 1. Wire-format library + HF converter (delivered)

| Deliverable | Path | Provenance |
|---|---|---|
| Wire reader/writer (v2/v3 read, v2/v3 stamp write, all metadata kinds, exact-length tensors for verified types) | `src/adapters/include/adapters/model_wire.h`, `src/adapters/src/model_wire.cpp` | Translated from pinned `gguf-py` reader/writer logic + pinned `ggml/include/gguf.h` layout |
| HF converter core (80 specs, 74 distinct wire architectures) | `src/adapters/include/adapters/hf_model_converter.h`, `src/adapters/src/hf_model_converter.cpp` | Translated from pinned `conversion/*.py` classes, the shared `gguf-py` tensor-mapping table, `tokenizer.json` vocab export, and the sentencepiece `tokenizer.model` proto layout; per-arch coverage in section 4 |
| Converter CLI | `src/adapters/tools/hf_to_model_wire.cpp` (`hf_to_model_wire`) | Fusion-native front-end |
| Hash/dump example (translated) | `examples/model_wire_dump/model_wire_dump.cpp` (`model_wire_dump`) | Translated from pinned `examples/gguf/gguf.cpp` |
| Tests | `tests/test_model_wire.cpp`, `tests/test_hf_converter.cpp` | Synthetic fixtures written by the tests themselves (no downloaded weights) |

Converter scope limits, stated honestly (tracked follow-ups, not silent gaps):

- Architectures: 80 registry specs emitting 74 distinct wire
  architectures — the wave-1/2 set (llama incl. dense Mistral/Mixtral,
  internlm3 via wire arch "llama", qwen2/qwen3/qwen/qwen2moe/qwen3moe,
  granite, granite_swa, gemma/gemma2/gemma3, phi2/phi3/phimoe, internlm2,
  baichuan, bitnet, stablelm, exaone, olmo, olmo2, olmoe, seed_oss,
  gptneox, falcon, bloom, gpt2 incl. RuGPT3XL, orion, maincoder, nanbeige,
  arcee, xverse, minicpm, mpt, refact, openelm, apertus, afmoe, kolibri1,
  codeshell, starcoder, starcoder2, dream, dots1, maple, flint, domynedge,
  pangu-embedded, smollm3, llama-embed) plus the wave-3 set: llada,
  llada-moe, smallthinker, mellum, grovemoe, k2-horizon, laguna,
  bailingmoe, bailingmoe2 (incl. SarvamMoE), spark2_5, arctic, ernie4_5,
  ernie4_5-moe, plm, ricursive, hrm_text, talkie, jais, jais2, granitemoe,
  exaone4, exaone-moe, minicpm3, minicpm5_moe. Per-file
  done/partial/deferred status is registered in section 4; every other
  architecture in pinned `conversion/` remains a tracked follow-up.
- Input: single-file **or sharded** `model.safetensors`
  (`model.safetensors.index.json` weight_map) + `config.json` + either a
  `tokenizer.json` vocab export or a SentencePiece `tokenizer.model`
  binary, dtypes F32/F16/BF16. The sentencepiece path (wave 3) parses the
  ModelProto piece/score/type triples directly (no protobuf dependency),
  pads to the config vocab size with `[PADi]`/UNUSED/-10000 entries,
  applies `added_tokens.json` and `added_tokens_decoder` overrides with
  the pinned base-builder semantics (Arctic's variant included), and
  emits `tokenizer.ggml.pre`/`scores`/`token_type`. Special-token ids on
  that path follow pinned `SpecialVocab`: `tokenizer.json` added-token
  lookups when a `tokenizer.json` is present, otherwise numeric
  `config.json` `{bos,eos,unk,sep,pad,mask}_token_id` values. Corrupt
  `tokenizer.model` bytes fail the conversion loudly. PyTorch `.bin`,
  LoRA (`convert_lora_to_gguf.py`), merged/split output shards, and
  big-endian wire output remain follow-ups; the converter errors loudly
  instead of approximating them.
- Metadata: the legacy llama/qwen2 emission (including the L8
  `{arch}.attention.bias` key, which the pinned writer does not emit) is
  preserved byte-for-byte for those two architectures; all newer specs
  follow the pinned per-class metadata writers.
- Unmapped tensors fail the conversion and are named in the report
  unless the caller explicitly passes allow-unmapped. Tensors the pinned
  class filters out (multimodal parts, gemma `lm_head`, gpt2 attention
  buffers) are recorded in `report.skipped_tensors`.

## 2. Examples inventory (pinned `examples/`, 29 directories + 2 files)

Final-wave-2 re-audit (rebase onto integrator `d56c944`): the 18
RUNTIME-BLOCKED rows below were rechecked against the current tree. No
`llama.h`-compatible public API exists (`include/` has no `llama.h`; the
`fusion_model_*` decode surface lives in server-internal
`src/model_server/model_shim_runtime.h`, not a public example SDK), and
server speculative state remains a stub (rechecked unchanged on `698df31`: still no `llama.h` public API and no HTTPS client surface - vendored cpp-httplib still built without `CPPHTTPLIB_OPENSSL_SUPPORT`, so the remote-registry pull bound also stands validated)
(`fusion_common_speculative_get_state` returns false in
`model_shim_misc.cpp`). The rows therefore stand unchanged; user-visible
behaviour is covered by the server/tools equivalents named per row.

Final-wave disposition (slice/server-tests): every upstream example now has
an explicit row below — TRANSLATED (built + tested here), RUNTIME-BLOCKED
with the named missing Fusion surface (no fake `llama.h` runtime is
invented to force a translation), HARNESS (platform/packaging shell, no
C++ translation target), or CONVERT follow-up (legacy converter queue).
Nothing is silently dropped.

### Translated and buildable here

| Upstream | Fusion result | Status |
|---|---|---|
| `examples/gguf/` | `examples/model_wire_dump/` (target `model_wire_dump`) | TRANSLATED, builds and runs against `quant_model_wire` |
| `examples/gguf-hash/` | `examples/gguf_hash/` (target `gguf_hash`) | TRANSLATED (final wave): per-tensor + chained model digests (xxh64/sha1/sha256/uuidv5) + manifest verification against Fusion's wire reader. xxh64/sha1 are the new in-tree spec-derived ports (`include/quant/hash_digest.h`, `test_hash_digest` known-answer suite); sha256 reuses `fusion_mtmd_hash`; UUIDv5 uses a documented Fusion namespace (output differs from upstream by construction). Construction test: `test_gguf_hash`. Live-verified: generation round-trip + tampered-manifest exit 1. |

### Buildable upstream, blocked on the Fusion inference runtime API (N/A with reason)

These are C++ programs written against upstream `llama.h` / `ggml` APIs.
Fusion's runtime surface is the executor/common shim stack, which does not
present a `llama.h`-compatible API; translating these programs whole-file
would require inventing a fake runtime, which this project forbids. Each
row names the exact missing surface. Fusion's own equivalents (tools +
server endpoints) already cover the user-visible behaviour where noted.

| Upstream | Missing Fusion surface | Fusion equivalent today |
|---|---|---|
| `examples/simple/` | `llama_new_context_with_model` + decode loop API | `fusion-model-server`, CLI infer tools |
| `examples/simple-chat/` | `llama_chat` template/apply API | server `/v1/chat/completions`, `/apply-template` |
| `examples/batched/` | batched decode (`llama_batch`) | server continuous batching (kv_paging scheduler) |
| `examples/embedding/` | `llama_get_embeddings` | server `/embedding` + `/v1/embeddings` |
| `examples/eval-callback/` | eval-callback registration API | none (debug hook) |
| `examples/idle/` | idle/sleep loop API | server sleep (`--sleep-idle-seconds`, compat smoke) |
| `examples/lookahead/` | lookahead-context API | speculative scheduler structures (server_kv_paging) |
| `examples/lookup/` | lookup decoding API | n-gram cache structures |
| `examples/parallel/` | parallel slots API | server `--parallel` slots |
| `examples/passkey/` | passkey retrieval harness (needs long-context model) | none (needs real long-context weights) |
| `examples/retrieval/` | retrieval embedding harness | server embeddings |
| `examples/speculative/` | speculative decoding program API | server speculative bounds (compat smoke) |
| `examples/speculative-simple/` | simple speculative program API | same as above |
| `examples/debug/` | debug embed/decode dump API | `model_wire_dump` example |
| `examples/llama-eval/` | eval harness API | `quant_evaluate` tool |
| `examples/diffusion/` | diffusion model API | none (diffusion arch runtime not present) |
| `examples/training/` | training loop API | Inferno training engine tools |
| `examples/model-conversion/` | conversion harness over remaining architectures | converter field (section 4); `hf_to_model_wire` CLI |

### Platform / packaging harnesses (convert-or-harness: harness)

| Upstream | Classification | Reason |
|---|---|---|
| `examples/batched.swift`, `examples/llama.swiftui/`, `examples/llama.android/` | HARNESS / N/A | Swift/Android platform shells; no C++ translation target |
| `examples/sycl/` | HARNESS / N/A | SYCL backend shell; backend field owns it |
| `examples/simple-cmake-pkg/`, `examples/test-cmake/` | HARNESS / N/A | CMake packaging tests for downstream consumers |
| `examples/deprecation-warning/` | HARNESS / N/A | API-retirement probe against upstream headers |
| `examples/gen-docs/` | HARNESS / N/A | Docs generator tied to upstream source layout |
| `examples/convert-llama2c-to-ggml/` | CONVERT (follow-up) | Legacy checkpoint converter; belongs with the converter field after llama/qwen2, needs llama2c input fixtures |
| `examples/convert_legacy_llama.py` | CONVERT (follow-up) | Legacy llama checkpoint converter, same queue |
| `examples/CMakeLists.txt` | HARNESS / N/A | Upstream build wiring, replaced by Fusion `CMakeLists.txt` targets |

## 3. pocs/ and scripts/

### `pocs/` (pinned: `vdot/` only)

| Upstream | Classification | Reason |
|---|---|---|
| `pocs/vdot/vdot.cpp`, `pocs/vdot/q8dot.cpp` | RUNTIME-BLOCKED follow-up | ggml dot-product kernel PoCs; translation keyed to the kernel field, not the converter field |

### `scripts/` — Python (15 files)

| File | Class | Reason |
|---|---|---|
| `gen-unicode-data.py` | CONVERT | Generates unicode tables consumed by tokenizer code; port when tokenizer field lands |
| `get_chat_template.py` | CONVERT | Extracts chat templates from HF repos; belongs with tokenizer/template field |
| `create_ops_docs.py` | CONVERT | Docs generation from op registry; kernel/docs field |
| `sync_vendor.py` | HARNESS | Synchronizes vendored copies from upstream; process tool, provenance stays recorded in the vendor register |
| `verify-checksum-models.py` | HARNESS | Verifies downloaded model checksums; external-data harness |
| `compare-llama-bench.py`, `compare-logprobs.py`, `server-bench.py`, `tool_bench.py`, `moe-cache-tune.py` | HARNESS | Benchmark/comparison harnesses against a built runtime |
| `server-test-function-call.py`, `server-test-model.py`, `server-test-parallel-tc.py`, `server-test-structured.py` | HARNESS | Server integration tests; server field owns equivalents |
| `chat_tts_norm.py` | HARNESS | TTS text normalization niche script |

### `scripts/` — shell/other (38 files)

All classified **HARNESS**: CI/release plumbing (`release.sh`,
`ci-status.sh`, `make-release-*.sh`, `git-bisect*.sh`, `pr2wt.sh`,
`wc2wt.sh`), build helpers (`build-*.sh`, `get-flags.mk`,
`ccache-clear.sh`, `install-oneapi.bat`), dataset fetchers
(`get-hellaswag.sh`, `get-pg.sh`, `get-wikitext-2.sh`,
`get-winogrande.sh`, `hf.sh`), and one-off utilities
(`check-*.sh`, `compare-commits.sh`, `debug-test.sh`, `gen-authors.sh`,
`get-pg.sh`, `serve-static.js`, `sync-ggml*.sh/.last`, `tool_bench.sh`,
`ui-assets.cmake`, `connect-download.cmake`). Reasons: they operate on
the upstream repo/CI environment, not on Fusion artifacts; translating
them without their environment would produce dead scripts. Dataset
fetchers additionally download external data, which needs its own
provenance review before any Fusion harness adopts them.

## 4. Converter coverage per architecture (pinned `conversion/`, 135 files)

Delivered in the L8 slice: the shared base logic exercised by
`conversion/llama.py` and `conversion/qwen.py` (the Qwen2 class) —
name mapping, dimension reversal, llama q/k permutation, vocab export.

Delivered in the converters-132 slice: a spec-driven
registry in `hf_model_converter.cpp` translating the pinned classes
below. Each implemented architecture is verified by a synthetic
round-trip test in `tests/test_hf_converter.cpp` (synthetic config ->
GGUF wire -> read back: tensor names/dims/values and metadata equality
for the keys that architecture's pinned writer emits).

Delivered in the converters wave 2 slice: 19 further specs (54 total,
50 distinct wire architectures) — whole-file completions of
`apertus.py` (incl. per-layer xIELU scalar arrays and the 1.5 class's
added-token eot/eom + `vocab_size_out`), `afmoe.py`, `kolibri1.py`,
`codeshell.py`, `starcoder.py`, `dream.py`, `dots1.py`, `maple.py`,
`flint.py`, `domynedge.py`, `pangu.py`; partial completions of
`olmo.py` (Olmo v1 + SeedOss, now whole-file) and `gpt2.py`
(RuGPT3XL separate-qkv fusion, now whole-file); and further classes in
`granite.py` (GraniteSWA incl. sinks) and `llama.py` (SmolLM3,
LlamaEmbedNemotron — file remains partial). The same wave also landed
the pinned base buffer skips (`.rotary_emb.inv_freq`,
`.attention.bias`, `.attention.masked_bias`) for every architecture,
recorded in `skipped_tensors` like the other pinned filters.

Delivered in the converters wave 3 slice: SentencePiece `tokenizer.model`
parsing (direct ModelProto wire reader; synthetic hand-built protobuf
fixture verified end-to-end in `test_spm_tokenizer`, incl. corrupt-input
loud failure) plus 26 further specs (80 total, 74 distinct wire
architectures) — whole-file completions of `llada.py` (dense + MoE),
`smallthinker.py`, `spark2_5.py`, `arctic.py`, `plm.py`, `ricursive.py`,
`hrm_text.py`, `talkie.py`, `jais.py` (Jais + Jais2), `mellum.py`,
`grovemoe.py`, `k2_horizon.py`, `laguna.py`, `bailingmoe.py` (v1 fused
query_key_value split, v2, SarvamMoE zero-mean expert bias); partial
completions of `ernie.py` (Ernie4.5 dense + MoE text classes; PaddleOCR
vision remains), `granite.py` (+ GraniteMoe, GraniteMoeSWA),
`exaone.py` (+ Exaone4, ExaoneMoE incl. MTP remapping), and
`minicpm.py` (+ MiniCPM3, MiniCPM5MoE). The same wave also landed:
pinned-writer metadata overwrite semantics (arch overrides replace base
emissions instead of duplicating keys), `sep`/`pad`/`mask` special-id
emission, and config-numeric special-id fallback on the sentencepiece
path. Known simplification carried over from earlier waves: BPE
(`tokenizer.json`) vocab types/scores are not emitted (tokens + merges
only, as before); the sentencepiece path emits scores/token_type because
the pinned sentencepiece runtime consumes them.

Delivered in the converters wave 4 slice: 4 further specs (84 total,
78 distinct wire architectures) — whole-file completions of `dbrx.py`
(stacked 3D experts v1/w1 passthrough + per-expert w2 inner transpose,
`.weight` suffix append; fused attn_qkv; router; `norm_1`/`norm_2`;
`attn_output_norm`; clamp_kqv; `max_seq_len`; nested `attn_config`
(`kv_n_heads`, `rope_theta`, `clip_qkv`) / `ffn_config`
(`ffn_hidden_size`, `moe_num_experts`, `moe_top_k`); custom DBRX
metadata incl. hardcoded `attention.layer_norm_epsilon=1e-5`),
`chameleon.py` (LlamaModel q/k permute; `_reverse_hf_permute`
view(2,k).t + per-head repeat-interleave on q/k `norm` weight+bias;
`chameleon.swin_norm`; `model.vqmodel` filter; gpt2 vocab),
`grok.py` (Grok-1 `transformer.decoder_layer.*` + Grok-2 `model.layers`
`block_sparse_moe` layouts; per-expert stacking `linear`/`linear_1`/
`linear_v` + `w1`/`w2`/`w3`; per-projection chunk concatenation across
shards (pinned `_cur_expert`, cat dims 0/1/0; directory shard scan
instead of a name->one-shard weight_map which cannot express repeated
chunks); `attn_logit_softcapping`, `router_logit_softcapping`,
`final_logit_softcapping`, `expert_feed_forward_length`, yarn/original
rope scaling keys, `attention.temperature_length`, `attention.output_scale`
(default rope_dim^-0.5), `embedding_scale`, `logit_scale`; sentencepiece
when `tokenizer.model`, GPT2-style otherwise); partial completion of
`nemotron.py` (`NemotronModel`; remaining classes listed above).

Delivered in the converters wave 5 slice (rebased onto integrator tip
`d56c944`, which already unioned wave 4 as `d2d1aad` plus Cohere/Helium):
4 further specs (90 total, 83 distinct wire architectures) — whole-file
completions of `deci.py` (per-layer head-count arrays from
`block_configs`/`num_key_value_heads_per_layer` incl. linear-attention
kv=0 layers and `self_attn.linear_attn` -> attn_output; per-layer q/k
permute; `ffn_mult` -> per-layer `feed_forward_length` array; llama3
rope_freqs; GPT2 vs llama vocab by 128256 branch), `jamba.py` (hybrid
mamba+attention: SSM rules, conv1d squeeze, `A_log` -> `-exp`, per-layer
kv array from attn offset/period, `.moe.`->`.feed_forward.` rename,
non-MoE dense rename, expert stacking, SSM metadata, sentencepiece /
llama_hf vocab + `add_space_prefix=false`), and `limite.py` (loud
expected-config gate; per-tensor scale folding (qkv/o/post_lambda),
rope pair swap, gate column padding, XSA tanh, resid scales, value
embeddings reshape/pad/scale, mudd generated tensors, sigmoid capping,
sliding-window pattern, tied embeddings) — plus partial completion of
`command_r.py` (Cohere via integrator + Cohere2 dense here: zero-bias
loud drop, tied lm_head, logit_scale/sliding_window/vocab/rope-dim;
Cohere2Moe + Cohere2Vision deferred, listed below).

Delivered in the converters wave 6 slice (rebased onto integrator tip
`698df31`): 4 further specs (94 total on that base; 88 distinct wire
architectures after the integrator union) —
whole-file completions of `gpt_oss.py` (MXFP4 expert blocks/scales
repacked to wire type 39 via the pinned nibble-layout transform, gate_up
even/odd slicing, `*_blocks_blocks` name normalization, sinks; dense
non-MXFP4 transpose/split path; bias splits; sliding-window + expert
feed-forward metadata), `ergo.py` (MXFP4 `*_proj_scale` repack via the
pinned compressed-tensors block layout or BF16 transpose paths;
residual-gate merged post norms/scales; leading-dense + shared-expert
metadata; sliding-window pattern; sentencepiece vocab with
`add_dummy_prefix` -> `add_space_prefix`), and `chatglm.py`
(`transformer.` strip, fused query_key_value, custom metadata incl.
partial-rotary dimension count and `add_bos_token=false`; GPT2 vocab
branch with `<|endoftext|>`/`<|user|>` special overrides; chatglm3 SPM
branch with pinned id renames, zero scores past the SPM vocab, and
`chatglm-spm` pre-tokenizer) — plus Cohere2Moe completion in
`command_r.py` (leading-dense count, shared experts, sliding pattern,
nextn block count + `nextn_predict_layers`; Cohere2Vision remains
deferred as Mmproj).

Delivered in the converters wave 7 slice (rebased onto integrator tip
`8c93ba2`): 4 further specs (98 total, 92 distinct wire architectures) —
whole-file completions of `mamba.py` (Mamba + Mamba2: backbone SSM rules,
`A_log` -> `-exp`, conv1d squeeze, Mamba2 A/D unsqueeze + per-group norm
reshape, Codestral name stripping, `dt_bias` rename, tied-output drop,
padded-vocab token lists; builtin-vocab fallback without tokenizer files
fails loudly), `falcon_h1.py` (hybrid Mamba2 + Llama attention permute;
per-tensor multiplier scaling incl. in_proj row bands; mamba.-prefixed
hparams), and partial completion of `step3.py` (Step35 text class:
norm+1, attn gate, routed+shared experts, per-layer head/kv arrays,
sliding pattern, swiglu clamps, MTP nextn layers; Step3VLVision Mmproj
and Step3VLText remain with the vision/Qwen3.5 classes).

Delivered in the converters wave 8 slice: 3 further specs (101 total,
95 distinct wire architectures) — `deepseek.py` DeepseekModel +
DeepseekV2Model + DeepseekV32Model text classes (MLA latent attention
with fused kv_b split/k_b transpose, routed+shared experts, q/k permute
for v1, MTP skip for V2, NextN+DSA indexer for V3.2; OCR/KimiVL vision
variants remain vision-owned, so `deepseek.py` is partial below).

Delivered in the converters wave 9 slice: 4 further specs (105 total,
98 distinct wire architectures) — `glm.py` Glm4Model (+GlmOCR nextn),
Glm4MoeModel (+SolarOpenModel vocab branch), GlmMoeDsaModel (wire
`glm-dsa`, DeepseekV2 MLA base + DSA indexer + NextN), and
Glm4MoeLiteModel (wire `deepseek2`, NextN kept); Glm5Next (KDA linear
attention + nope-only MLA) remains deferred, so `glm.py` is partial below.

Delivered in the converters wave 10 slice: 4 further specs (109 total,
102 distinct wire architectures) — `hunyuan.py` HunYuanModel (dense) +
HunYuanMoEModel text classes (q/k layernorms, dynamic NTK rope,
uniform-array asserts, tied lm_head; HYV3 + VL classes remain deferred,
so `hunyuan.py` is partial below) and `minimax.py` MiniMaxText01Model
(+M1; suppress tokens from zero embedding rows, residual scale,
rotary_dim) + MiniMaxM2Model (w1/w2/w3 stacking, e_score_correction;
M3/DSpark/Vision remain deferred, `minimax.py` partial below).

Delivered in the converters wave 11 slice: 3 further specs (112 total,
105 distinct wire architectures) — whole-file completion of `plamo.py`
(PlamoModel GQA row shuffles with pinned 5120 asserts + sentencepiece
vocab; Plamo2Model hybrid mamba/attention with jsonl vocab, norm shifts,
per-layer head arrays; Plamo3Model jsonl vocab with tag eot, yarn-from-
flat-keys rope params).

Delivered in the converters wave 12 slice: 1 further spec (113 total,
106 distinct wire architectures) — `mimo.py` MimoV2Model text class
(fused qkv split at distinct v head dim, hybrid SWA pattern, attention
sinks, expert stacking, MXFP4 expert repack, MTP remap with pinned
hardcoded nextn=3; TP-sharded FP8 qkv fails loudly; VisionAudio Mmproj
deferred, so `mimo.py` is partial below).

Delivered in the converters wave 13 slice: 1 further spec (114 total,
107 distinct wire architectures) — whole-file completion of `zaya1.py`
(delayed-v concat onto v_proj_current, residual-scale folding into
hs/resid weights+bias, token_embd vocab crop, conv squeeze, grouped-conv
permute, balancing biases, gemma4 tokenizer export).

Delivered in the converters wave 14 slice: 3 further specs (117 total,
109 distinct wire architectures) — `sarashina2.py` text class (wire
`llama`, `llm.` strip + `norm.` drop; vision class deferred, file
partial), `xing.py` Xing4_0Model whole file (DeepseekV2 MLA base + mHC
tensors + NextN kept + SPM vocab + hyper-connection metadata), and
`dots3.py` Dots3NoteModel text class (per-kind SWA MLA geometry, lora
rescale folding, DSA indexer, MTP embed remap; Mmproj deferred, file
partial).

Delivered in the converters wave 15 slice: 1 further spec (118 total,
110 distinct wire architectures) — whole-file completion of `hy_v4.py`
HYV4Model (DeepseekV2 MLA base, iHC tensors, learnable sink, linear
gate, fused stacked gate_up split, DSA indexer, derived leading-dense
with agreement assert; HY_V4_FLASH engram/per-layer tensors remain
deferred in `hy_v4_flash.py`).

Delivered in the converters wave 16 slice: 1 further spec (120 total
live SpecId/push_back count, 111 distinct wire architectures) —
`bailingmoe3.py` BailingMoeV3Model
text class (hybrid KDA/MLA layers with branch-dependent f/g routing,
conv views, expert stacking, NextN kept; BailingMoeV3VL vision classes
deferred, file partial below).

Delivered in the converters wave 17 slice (rebased onto integrator tip
`3534208`, live union 122 specs / 112 wires before this batch): 4 further
specs (126 total live, 116 distinct wire architectures) — whole-file
completions of `beam.py` (NoPE/SWA validation, temperature keys,
leading-dense MoE, `<|return|>` eot) and `clover.py` (Qwen3Next base +
V-head tiled reorder, `bd_*` drops); `llama.py` Llama4Model text class
(gate_up transpose-split pre-pass, down transpose, interleave step);
`qwen.py` Qwen3NextModel (in_proj_qkvz split, recurrent array,
norm+1 exceptions); `qwen.py` Qwen3_5Text/Qwen3_5MoeText (V-head tiled
reorder, shared-input merges, MTP remap, default mrope sections).
`llama.py`/`qwen.py` remain partial (Llama4 vision, Qwen VL vision,
draft/decision-head classes deferred below).

Delivered in the converters wave 18 slice: 1 further spec (127 total
live, 117 distinct wire architectures) — whole-file completion of
`metis.py` Metis16Model (Sinkhorn-generated hyper-connection
mix/read/write tensors + depth-memory entry bias computed from
controller/pass/anchor tensors, folded tensor drops, feature splits
for route/continuation, pass-gate tanh with bf16 rounding, expanded
pass block count metadata).

Delivered in the converters wave 19 slice: 1 further spec (128 total
live, 118 distinct wire architectures) — whole-file completion of
`raon1_mini.py` (RDA/MLA hybrid routing with loud partition validation,
mHC part concatenation into fn/base/scale, kv_b split, branch-dependent
g_proj routing, conv views, KDA/situ/hyper-connection metadata).

Delivered in the converters wave 20 slice: 1 further spec (129 total
live, 119 distinct wire architectures) — whole-file completion of
`kimi_linear.py` (hybrid MLA+KDA: per-layer kv array from
full_attn_layers, conv views, kv_b split, block_sparse_moe stacking).

Delivered in the converters wave 21 slice: 3 further specs (132 total
live, 122 distinct wire architectures) — `lfm2.py` text classes
(LFM2Model + D1Model decision branch, LFM2MoeModel; ColBERT/OMNI/audio/
VL classes remain vision-owned, file partial below) and `lfm3.py`
LFM3Model text class (partial-rope freqs generation, sliding pattern,
media-prefix drops; VL/Omni/Audio classes remain deferred).

Delivered in the converters wave 22 slice (rebased onto `f7be668`):
granite.py GraniteHybridModel completion on the existing granitehybrid
spec (SSM dt/A/D/norm rules, per-layer kv array, Bamba finetuned flag,
mamba.-prefixed hparams incl. sub-object) and GraniteSwitchModel
(dense granite + stacked per-token LoRA slices with zero slot,
adapter metadata, derived weighted-layer block count).

**Whole files delivered** (every class in the file, on the
tokenizer.json and/or sentencepiece + safetensors path): `baichuan.py`,
`bitnet.py`, `stablelm.py`, `internlm.py` (InternLM2 + InternLM3),
`gptneox.py`, `falcon.py`, `bloom.py`, `mpt.py`, `refact.py`,
`openelm.py`, `nanbeige.py`, `maincoder.py`, `orion.py`, `xverse.py`,
`apertus.py`, `afmoe.py`, `kolibri1.py`, `codeshell.py`, `starcoder.py`,
`dream.py`, `dots1.py`, `maple.py`, `flint.py`, `domynedge.py`,
`pangu.py`, `olmo.py`, `gpt2.py`, `llada.py`, `smallthinker.py`,
`spark2_5.py`, `arctic.py`, `plm.py`, `ricursive.py`, `hrm_text.py`,
`talkie.py`, `jais.py`, `mellum.py`, `grovemoe.py`, `k2_horizon.py`,
`laguna.py`, `bailingmoe.py`, `dbrx.py`, `chameleon.py`, `grok.py`,
`deci.py`, `jamba.py`, `limite.py`, `gpt_oss.py`, `ergo.py`,
`chatglm.py`, `mamba.py`, `falcon_h1.py`, `plamo.py`, `zaya1.py`, `xing.py`, `hy_v4.py`, `beam.py`, `clover.py`, `metis.py`, `raon1_mini.py`, `kimi_linear.py` — 62 files.
Sentencepiece-tokenizer architectures among these (baichuan, bitnet,
orion, internlm2/3, apertus, pangu-embedded, gemma-family and phi-family
specs in partial files, ernie, arctic, minicpm3) now also convert from a
`tokenizer.model` binary when one is present (see section 1).

**Partially delivered files** (named classes done; the rest tracked):

| File | Done | Deferred in that file |
|---|---|---|
| `llama.py` | LlamaModel (llama, dense Mistral, Mixtral incl. expert stacking), Arcee, SmolLM3, LlamaEmbedNemotron | Llama4, Eagle3 draft handling (exact blocker: no `eagle3` arch builder at integrator tip in `src/model/arch` — builder exists only on unintegrated `slice/archs-w4a`/`archs-w4b`; pinned conversion also requires `--target-model-dir` for target config + tokenizer, and `HfConversionOptions` takes a single input dir); FP8 checkpoints go through the existing fp8 checkpoint adapter; NVFP4 compressed-tensors repack is an exact blocker (no adapter repack machinery; see category-(c)) |
| `qwen.py` | Qwen, Qwen2, Qwen2Moe, Qwen3, Qwen3Moe, Qwen3Next, Qwen3.5 dense+MoE (V-head tiled reorder, shared-input merges, MTP remap, default mrope sections) | Qwen VL vision, DFlash draft, RND1 bidirectional, MiniCPM-OCR/OpenJev decision heads (classifier/decision metadata family), Qwen3.5 sentence-transformers pooling checkpoints (loud-fail by name) |
| `gemma.py` | Gemma, Gemma2, Gemma3 text | Gemma3 vision/mmproj, Gemma3n, Gemma4 family, EmbeddingGemma |
| `phi.py` | Phi2, Phi3, PhiMoE | Phi4 vision mmproj |
| `granite.py` | Granite dense, GraniteSWA (incl. sinks), GraniteMoe, GraniteMoeSWA, GraniteHybrid/Bamba, GraniteSwitch | Granite speech + Granite4 vision mmproj |
| `exaone.py` | Exaone (v1), Exaone4, ExaoneMoE (incl. MTP remapping) | Exaone4.5 vision |
| `minicpm.py` | MiniCPM dense, MiniCPM3, MiniCPM5MoE | MiniCPM-V 4.6/4.7 + OCR text towers (Qwen3.5 linear attention) and all MiniCPM vision mmproj classes |
| `mistral.py` | dense MistralForCausalLM via the llama wire arch; MistralMoe HF-format (deepseek2 wire, MLA/MoE tensors, mistral renames + yarn metadata) | mistral-format consolidated checkpoints (`params.json`/`consolidated.*` shards: checkpoint reader has no consolidated shard loading — exact blocker) |
| `ernie.py` | Ernie4.5 dense, Ernie4.5-MoE (text; SPM vocab, fused qkv/up_gate splits) | PaddleOCR text+vision classes |
| `nemotron.py` | NemotronModel (layernorm1p norm shift; partial RoPE `rope.dimension_count`; linear/none rope scaling; `layer_norm_epsilon`; `vocab_size`; sentencepiece `pad`=0/`unknown`=1 + GPT2 vocab selection) + NemotronH/NemotronH-MoE (backbone rules, SSM transforms, MTP remap) | NemotronHPuzzle, NemotronTranscribe, NemotronNanoV2VL/NemotronOmni vision+audio, LiLiCorr draft, SPM-style BPE `<0xXX>` byte retype |
| `command_r.py` | CommandR2Model/Cohere (integrator) + Cohere2 dense (zero-bias loud drop; tied lm_head; logit_scale/sliding_window/vocab/rope-dim; rope scaling none) + Cohere2Moe (expert stacking; shared experts; leading-dense; sliding pattern; nextn block count) | Cohere2Vision Mmproj |
| `step3.py` | Step35 text (norm+1; attn gate; routed+shared experts; per-layer head/kv arrays; sliding pattern; swiglu clamps; MTP nextn) | Step3VLVision Mmproj, Step3VLText (Qwen3.5 linear attention) |
| `deepseek.py` | DeepseekModel (v1), DeepseekV2Model (MLA kv_b split, experts, MTP skip), DeepseekV32Model (indexer + NextN kept) | DeepseekOCR/OCR2/UnlimitedOCR vision towers, DeepseekV4 + DSpark + V4FlashVision, KimiVL/YoutuVL conditional-generation variants |
| `glm.py` | Glm4Model + GlmOCR (nextn), Glm4MoeModel + SolarOpenModel, Glm4MoeLiteModel (deepseek2 wire), GlmMoeDsaModel (glm-dsa wire) | Glm5Next (KDA linear attention + nope-only MLA) |
| `hunyuan.py` | HunYuanModel (dense; dynamic rope), HunYuanMoEModel (stacking, shared_mlp) | HYV3Model, HunyuanVL vision/text classes |
| `minimax.py` | MiniMaxText01Model + MiniMaxM1 (suppress tokens, residual scale), MiniMaxM2Model (w1/w2/w3 stacking), MiniMaxM3Model (norm+1, sparse indexer, shared experts) | DSpark draft, M3 vision Mmproj |
| `mimo.py` | MimoV2Model text (qkv split, SWA pattern, sinks, MXFP4 experts, MTP remap) | MiMoV2VisionAudio Mmproj; TP-sharded FP8 qkv loud-fails |
| `sarashina2.py` | Sarashina2VLTextModel (llm. strip, norm. drop, wire llama) | Sarashina2VLVision Mmproj |
| `dots3.py` | Dots3NoteModel text (SWA MLA geometry, lora rescale, indexer, MTP embed remap) | Dots3NoteMmproj |
| `bailingmoe3.py` | BailingMoeV3Model text (KDA/MLA hybrid routing, conv views, stacking, NextN) | BailingMoeV3VL + vision tower classes |
| `lfm2.py` | LFM2Model + D1Model (decision type) + LFM2MoeModel text classes | LFM2ColBert/Embedding, D1Omni, VL/Audio mmproj classes |
| `lfm3.py` | LFM3Model text (partial-rope freqs, sliding pattern, media drops) | LFM3 VL/Omni/Audio mmproj classes, D1 variants |

Remaining bucket, split by termination category:

(a) Vision/audio/mmproj-owned (named exactly; text classes already
converted above): `llama4.py` vision, `qwen3vl.py`, `qwenvl.py`,
`gemma.py` vision classes, `phi.py` Phi4 vision, `minicpm.py` V/OCR
classes, `ernie.py` PaddleOCR, `deepseek.py` OCR/V4-vision,
`minimax.py` M3 vision, `mimo.py` VisionAudio, `hunyuan.py` VL,
`glm.py` Glm4v variants, `sarashina2.py` vision, `dots3.py` Mmproj,
`bailingmoe3.py` VL classes, `step3.py` VL vision, `command_r.py`
Cohere2Vision, plus `chatterbox.py`, `cogvlm.py`, `dotsocr.py`,
`drama3.py`, `fish_s2.py`, `higgs_audio.py`, `januspro.py`, `kokoro.py`,
`lighton_ocr.py`, `llava.py`, `magevl.py`, `minimax_music3.py`,
`moshi.py`, `muse_glimmer.py`/`muse_spark.py` vision+audio variants,
`pixtral.py`, `pockettts.py`, `qwen3tts.py`, `sensenova_u1.py` vision,
`smolvlm.py`, `tiny_voca.py`, `ultravox.py`, `vibevoice_asr.py`,
`voxcpm.py`, `wavtokenizer.py`, `youtuvl.py`, `yue2.py`, `zonos3.py`,
`soprano.py`, `h2o_lightning.py` vision class, `mistral3.py`/
`mistral4.py` vision classes, `lfm2.py`/`lfm3.py` VL/audio classes,
`deepseek41.py`/`hy_v4_flash.py` vision classes, `kimivl.py`, `rwkv.py`
(audio-adjacent classes remain with their field owners).

(b) Non-causal encoder/seq2seq with no causal wire (grep-proven):
`bert.py` (BertModel), `t5.py` (T5Model encoder-decoder) — no causal
Fusion wire exists in this converter; documented, not half-built.

(c) Text-causal classes with exact proven blockers (re-verified at
slice base `d1145e6` + `slice/archs-w4a`/`archs-w4b`): `deepseek41.py`
DeepseekV41 + DeepseekV4/DSpark in `deepseek.py` (catalog `Deepseek4`/
`Deepseek41` + wire names exist; no `deepseek4*.cpp` arch builder on
any branch — compressed-attention semantics unbuilt); `hy_v4_flash.py`
engram/per-layer families (catalog `HyV4Flash` exists; no builder);
`kimi_k3.py` latent-MoE K3 (`KimiK3` exists; no builder);
`glm.py` Glm5Next KDA/nope-MLA (`Glm5Next` exists; no glm5 builder);
`lfm2.py`/`lfm3.py` remaining ColBERT/OMNI/VL/audio variants (text
classes done in wave 21; those classes are category-(a) vision/audio);
`granite.py` speech/Granite4 vision (category-(a));
`llama.py` Eagle3 (exact blocker in row above); NVFP4
compressed-tensors checkpoints (checkpoint adapter rejects
`quant_method: compressed-tensors` — no `_nvfp4_pack` equivalent in
`src/adapters`; wire type 40 exists but repack/sidecar machinery
absent; FP8 adapter path exists); `mistral.py` consolidated-checkpoint
handling only (`params.json` + `consolidated.*` shard loading absent
from checkpoint reader; HF-format MistralMoe done);
`vllm_d3.py`/`vllm_decision2.py`/`pplx_decider.py`/`lev.py`/
`inkling2.py` (decision/draft-head wire families outside the causal
text family).

**Remaining**: of the 132 enumerated files below, 62 are whole-file
done, 20 are partial (above, excluding llama.py/qwen.py which L8 already
counted as delivered-partial), and **50 files are untouched** — each a
tracked follow-up, one architecture (or one file group) per future
slice, never partially merged. Exact enumeration (132 files under
pinned conversion/, excluding llama.py, qwen.py and __init__.py):
`afmoe.py`, `apertus.py`, `arctic.py`, `baichuan.py`, `bailingmoe.py`, `bailingmoe3.py`, `base.py`, `beam.py`, `bert.py`, `bitnet.py`, `bloom.py`, `chameleon.py`, `chatglm.py`, `chatterbox.py`, `clef.py`, `clover.py`, `codeshell.py`, `cogvlm.py`, `command_r.py`, `dbrx.py`, `deci.py`, `deepseek.py`, `deepseek41.py`, `domynedge.py`, `dots1.py`, `dots3.py`, `dotsocr.py`, `drama3.py`, `dream.py`, `ergo.py`, `ernie.py`, `exaone.py`, `falcon.py`, `falcon_h1.py`, `fish_s2.py`, `flint.py`, `gemma.py`, `glm.py`, `gpt2.py`, `gpt_oss.py`, `gptneox.py`, `granite.py`, `grok.py`, `grovemoe.py`, `h2o_lightning.py`, `higgs_audio.py`, `hrm_text.py`, `hunyuan.py`, `hy_v4.py`, `hy_v4_flash.py`, `inkling2.py`, `internlm.py`, `internvl.py`, `jais.py`, `jamba.py`, `januspro.py`, `k2_horizon.py`, `kimi_k3.py`, `kimi_linear.py`, `kimivl.py`, `kokoro.py`, `kolibri1.py`, `laguna.py`, `lev.py`, `lfm2.py`, `lfm3.py`, `lighton_ocr.py`, `limite.py`, `llada.py`, `llama4.py`, `llava.py`, `magevl.py`, `maincoder.py`, `mamba.py`, `maple.py`, `mellum.py`, `metis.py`, `mimo.py`, `minicpm.py`, `minimax.py`, `minimax_music3.py`, `mistral.py`, `mistral3.py`, `mistral4.py`, `moshi.py`, `mpt.py`, `muse_glimmer.py`, `muse_spark.py`, `nanbeige.py`, `nemotron.py`, `olmo.py`, `openelm.py`, `orion.py`, `pangu.py`, `phi.py`, `pixtral.py`, `plamo.py`, `plm.py`, `pockettts.py`, `pplx_decider.py`, `qwen3tts.py`, `qwen3vl.py`, `qwen4exp.py`, `qwenvl.py`, `raon1_mini.py`, `refact.py`, `ricursive.py`, `rwkv.py`, `sarashina2.py`, `sensenova_u1.py`, `smallthinker.py`, `smolvlm.py`, `soprano.py`, `spark2_5.py`, `stablelm.py`, `starcoder.py`, `step3.py`, `t5.py`, `talkie.py`, `tiny_voca.py`, `ultravox.py`, `vibevoice_asr.py`, `vllm_d3.py`, `vllm_decision2.py`, `voxcpm.py`, `wavtokenizer.py`, `xing.py`, `xverse.py`, `youtuvl.py`, `yue2.py`, `zaya1.py`, `zonos3.py`.
Root-level follow-ups: convert_hf_to_gguf.py (CLI harness),
convert_hf_to_gguf_update.py, convert_lora_to_gguf.py,
convert_llama_ggml_to_gguf.py. Within the delivered architectures,
nothing is half-translated: every spec either converts its pinned
tensor set whole-file (with filters/transforms as the pinned class
defines them) or fails loudly naming the unmapped tensors.

## 5. Data field — provenance rows (nothing copied blind)

No binary or media data was copied into this slice. Rows below record
provenance for future, deliberate adoption; copying requires a
per-artifact provenance/license decision in the adopting slice.

| Population (pinned path) | Count | Provenance | Fusion disposition |
|---|---|---|---|
| `models/ggml-vocab-*.gguf` | 19 | Pinned commit `4f96610...` vocab-only wire files | NOT COPIED — tokenizer test fixtures; adopt per-file with license check |
| `models/*.inp` / `*.out` | 15 + 15 files | Pinned commit; tokenizer encode/decode expectations paired with the vocab files | NOT COPIED — same queue |
| `media/matmul.png`, `media/matmul.svg` | 2 | Pinned commit; documentation images | NOT COPIED — docs only |
| `grammars/*.gbnf` (+ README) | 9 | Pinned commit; grammar test data | NOT COPIED — grammar field owns adoption |
| `vendor/**` | 28 files / 50 marker rows | Pinned commit; third-party vendored sources | NOT COPIED here — tracked in `docs/llama-vendor-register.jsonl`; adoption per-library with its LICENSE file |
| `models/.editorconfig` | 1 | Pinned commit | NOT COPIED — no Fusion need |

## 6. Ledger office (delivered)

- `docs/llama-todo-ledger.jsonl` — 992 rows seeded by
  `scripts/llama_todo_ledger.py` from the pinned tree, reconciled
  against the census (`total=992`, TODO 898 / FIXME 86 / XXX 6 /
  HACK 2). TODO rows are `UNTRIAGED`; the 94 non-TODO rows are
  `CONTEXT_READ` with the marker line stored as evidence; exact-text
  pattern-collapse candidates are marked, no semantic classes invented,
  no row claims closure.
- `docs/llama-todo-ledger-summary.md` — generated counts.
- `docs/llama-vendor-register.jsonl` — separate 50-row register for
  the vendor tree (excluded from the census population).
