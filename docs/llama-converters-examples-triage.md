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
| HF converter core (54 specs, 50 distinct wire architectures) | `src/adapters/include/adapters/hf_model_converter.h`, `src/adapters/src/hf_model_converter.cpp` | Translated from pinned `conversion/*.py` classes, the shared `gguf-py` tensor-mapping table, and `tokenizer.json` vocab export; per-arch coverage in section 4 |
| Converter CLI | `src/adapters/tools/hf_to_model_wire.cpp` (`hf_to_model_wire`) | Fusion-native front-end |
| Hash/dump example (translated) | `examples/model_wire_dump/model_wire_dump.cpp` (`model_wire_dump`) | Translated from pinned `examples/gguf/gguf.cpp` |
| Tests | `tests/test_model_wire.cpp`, `tests/test_hf_converter.cpp` | Synthetic fixtures written by the tests themselves (no downloaded weights) |

Converter scope limits, stated honestly (tracked follow-ups, not silent gaps):

- Architectures: 54 registry specs emitting 50 distinct wire
  architectures — llama (incl. dense Mistral and Mixtral, which the pinned
  registry routes through the llama class), qwen2, qwen3, qwen2moe,
  qwen3moe, granite, granite_swa, gemma, gemma2, gemma3, phi2, phi3, phimoe, internlm2,
  internlm3 (wire arch "llama"), baichuan, bitnet, stablelm, exaone,
  olmo, olmo2, olmoe, seed_oss, gptneox, falcon, bloom, gpt2 (incl.
  RuGPT3XL), qwen, orion, maincoder, nanbeige, arcee, xverse, minicpm, mpt,
  refact, openelm, apertus, afmoe, kolibri1, codeshell, starcoder,
  starcoder2, dream, dots1, maple, flint, domynedge, pangu-embedded,
  smollm3, llama-embed. Per-file
  done/partial/deferred status is registered in section 4; every other
  architecture in pinned `conversion/` remains a tracked follow-up.
- Input: single-file **or sharded** `model.safetensors`
  (`model.safetensors.index.json` weight_map) + `config.json` +
  `tokenizer.json` vocab export, dtypes F32/F16/BF16. Sentencepiece
  `tokenizer.model` binaries are **not** supported yet: architectures
  whose pinned vocab path is sentencepiece (gemma, gemma2, phi3, phimoe,
  internlm2, internlm3, baichuan, bitnet, orion, minicpm, openelm, apertus,
  pangu-embedded) fail
  loudly when only `tokenizer.model` is present, and convert on the
  `tokenizer.json` path when one is supplied. PyTorch `.bin`, LoRA
  (`convert_lora_to_gguf.py`), merged/split output shards, and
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

### Translated and buildable here

| Upstream | Fusion result | Status |
|---|---|---|
| `examples/gguf/` | `examples/model_wire_dump/` (target `model_wire_dump`) | TRANSLATED, builds and runs against `quant_model_wire` |

### Buildable upstream, blocked on other fields (listed, not dropped)

These are C++ programs against the upstream runtime API (`llama.h` /
`ggml`). Fusion's equivalent runtime is built by sibling slices; until
that API exists here they cannot be translated whole-file without
inventing a fake runtime. Each is a tracked follow-up keyed to the
runtime field, in expected order of dependency:

- `examples/gguf-hash/` — needs only the wire reader, but also the
  vendored hash ports (xxh64/sha256/sha1) from the vendor field
  (`vendor/hash/**`, see the vendor register). Blocked on vendor-hash
  whole-file ports, then a whole-file translation.
- `examples/simple/`, `examples/simple-chat/`, `examples/batched/`,
  `examples/embedding/`, `examples/eval-callback/`, `examples/idle/`,
  `examples/lookahead/`, `examples/lookup/`, `examples/parallel/`,
  `examples/passkey/`, `examples/retrieval/`,
  `examples/speculative/`, `examples/speculative-simple/`,
  `examples/debug/`, `examples/llama-eval/`, `examples/diffusion/`,
  `examples/training/` — blocked on the Fusion inference runtime API.
- `examples/model-conversion/` — model-conversion harness; blocked on
  the converter field completing remaining architectures (section 4).

### Platform / packaging harnesses (convert-or-harness: harness)

| Upstream | Classification | Reason |
|---|---|---|
| `examples/batched.swift`, `examples/llama.swiftui/`, `examples/llama.android/` | HARNESS | Swift/Android platform shells; no C++ translation target in this slice |
| `examples/sycl/` | HARNESS | SYCL backend shell; backend field owns it |
| `examples/simple-cmake-pkg/`, `examples/test-cmake/` | HARNESS | CMake packaging tests for downstream consumers |
| `examples/deprecation-warning/` | HARNESS | API-retirement probe against upstream headers |
| `examples/gen-docs/` | HARNESS | Docs generator tied to upstream source layout |
| `examples/convert-llama2c-to-ggml/` | CONVERT (follow-up) | Legacy checkpoint converter; belongs with the converter field after llama/qwen2, needs llama2c input fixtures |
| `examples/convert_legacy_llama.py` | CONVERT (follow-up) | Legacy llama checkpoint converter, same queue |
| `examples/CMakeLists.txt` | HARNESS | Upstream build wiring, replaced by Fusion `CMakeLists.txt` targets |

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
recorded in `skipped_tensors` like the other pinned filters. Sentencepiece
`tokenizer.model` binaries remain loudly unsupported everywhere (see
section 1); no SPM-binary parsing was added where it could not be
verified end-to-end with a synthetic fixture, so those families keep
their loud deferral and convert only on a supplied `tokenizer.json`.

**Whole files delivered** (every class in the file, on the
tokenizer.json + safetensors path): `baichuan.py`, `bitnet.py`,
`stablelm.py`, `internlm.py` (InternLM2 + InternLM3), `gptneox.py`,
`falcon.py`, `bloom.py`, `mpt.py`, `refact.py`, `openelm.py`,
`nanbeige.py`, `maincoder.py`, `orion.py`, `xverse.py`, `apertus.py`,
`afmoe.py`, `kolibri1.py`, `codeshell.py`, `starcoder.py`, `dream.py`,
`dots1.py`, `maple.py`, `flint.py`, `domynedge.py`, `pangu.py`,
`olmo.py`, `gpt2.py` — 27 files.
Sentencepiece-tokenizer architectures among these (baichuan, bitnet,
orion, internlm2/3, apertus, pangu-embedded) still require a
`tokenizer.json` export; the SPM
binary path is a tracked follow-up (see section 1).

**Partially delivered files** (named classes done; the rest tracked):

| File | Done | Deferred in that file |
|---|---|---|
| `llama.py` | LlamaModel (llama, dense Mistral, Mixtral incl. expert stacking), Arcee, SmolLM3, LlamaEmbedNemotron | Llama4, Eagle3 draft handling, FP8/NVFP4 repack paths |
| `qwen.py` | Qwen, Qwen2, Qwen2Moe, Qwen3, Qwen3Moe | Qwen3Next/Qwen3.5 linear attention + MTP, Qwen VL vision, DFlash |
| `gemma.py` | Gemma, Gemma2, Gemma3 text | Gemma3 vision/mmproj, Gemma3n, Gemma4 family, EmbeddingGemma |
| `phi.py` | Phi2, Phi3, PhiMoE | Phi4 vision mmproj |
| `granite.py` | Granite dense, GraniteSWA (incl. sinks) | GraniteMoe/SWA/Switch/Hybrid, speech mmproj |
| `exaone.py` | Exaone (v1) | Exaone4, ExaoneMoE, Exaone4.5 vision |
| `minicpm.py` | MiniCPM dense | MiniCPM3, MiniCPM5MoE, MiniCPM vision models |
| `mistral.py` | dense MistralForCausalLM via the llama wire arch | mistral-format consolidated checkpoints, MistralMoe (deepseek2 arch) |

**Remaining**: of the 132 enumerated files below, 27 are whole-file
done, 6 are partial (above, excluding llama.py/qwen.py which L8 already
counted as delivered-partial), and **99 files are untouched** — each a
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
