# HF Transformers inventory - Fusion mapping register

Generated for the FINAL WAVE HF slice (`slice/hf-wave`, base
`ed940dffb9688b005b7fddeea85f0fd5b97009f3` of the Transformers-Fusion
submodule). This register enumerates every modeling family directory in
the pinned reference checkout and maps it against Fusion's arch catalog
(186 entries in `include/quant/arch_catalog.h`, incl. the `Unknown`
sentinel) and the HF converter specs in
`src/adapters/src/hf_model_converter.cpp` (123 spec blocks, **112 unique
wire architectures**).

## Provenance / pin evidence

- Reference checkout: superproject `.ref/transformers` (plain directory,
  **no `.git` of its own** - `git -C .ref/transformers` resolves to the
  Fusion superproject, so no upstream commit hash can be honestly
  recorded from VCS metadata; none is invented here).
- Version evidence: `src/transformers/__init__.py` contains
  `__version__ = "5.27.0.dev0"`.
- Licence evidence: repo-root `LICENSE` in that checkout is the Apache
  License 2.0 text headed "Copyright 2018- The Hugging Face team".
  Spec-derived material actually used this wave (config field semantics,
  generation defaults, tokenizer.json shapes) is recorded in
  `THIRD_PARTY_NOTICES.md` (HF Transformers section). No endorsement is
  claimed; no upstream Python code is copied.
- Family enumeration: `570` subdirectories of
  `.ref/transformers/src/transformers/models/` at inventory time
  (including the `auto` boilerplate directory, counted as META).

## Classification method (precedence order)

1. `CONVERTER` - the HF directory resolves to a wire architecture with a
   converter spec in `hf_model_converter.cpp` (direct norm match, a
   converter `hf_archs` class/model_type name, or a documented alias:
   mistral/internlm3/mixtral -> `llama`, olmo3 -> `olmo2`, ...).
2. `CATALOG-BUILDER` - catalog wire with an implemented Fusion arch
   builder (`is_implemented_arch` in `src/model/arch_factory.cpp`,
   27 wires) but no converter spec.
3. `CATALOG-PENDING` - catalog wire exists (186-entry enum) but no
   finished builder/converter for it yet.
4. `GAP-*` - no catalog wire and no converter spec. Sub-reason by name
   heuristic: `GAP-AUDIO`, `GAP-VISION/MM`, `GAP-SEQ2SEQ`, `GAP-TEXT`.

Wire names are llama.cpp/Fusion wire strings; catalog wires with no HF
family directory at all (llama.cpp-only archs) are listed separately
below and are not counted as mapped HF families.

## Counts

| Category | HF family dirs |
|---|---:|
| CONVERTER (wire has HF->wire converter spec) | 89 |
| CATALOG-BUILDER (implemented builder, no converter spec) | 10 |
| CATALOG-PENDING (catalog wire only) | 29 |
| **Mapped subtotal** | **128** |
| GAP-TEXT | 299 |
| GAP-VISION/MM | 88 |
| GAP-AUDIO | 36 |
| GAP-SEQ2SEQ | 18 |
| **GAP subtotal** | **441** |
| META (`auto` boilerplate) | 1 |
| **Total dirs** | **570** |

Wire-level (distinct from dir-level): 112 unique converter wires (of 123
spec blocks; `llama` carries mistral/internlm3/mixtral specs); 106
implemented archs in the registry (`test_arch_models` count); 99
distinct catalog wires are matched by at least one HF directory.

## Implemented this wave (spec extraction -> C++20)

In `src/adapters/` (library `quant_model_wire`), deduping the
converter's former private parser/view/tokenizer blocks:

- `adapters/hf_json.h` - the single shared JSON DOM/parser (moved
  verbatim in semantics from `hf_model_converter.cpp`).
- `adapters/hf_config.h/.cpp` - `HfConfigView` (the former converter
  `Cfg`, now shared), owning `HfPretrainedConfig` /
  `HfGenerationConfig` readers (`config.json`, `generation_config.json`,
  bundle loader), and `hf_config_to_arch_hparams()` mapping HF configs
  to `FusionArchHyperparams`. GAP text-decoder families newly mapped:
  `mistral`->llama, `mixtral`->llama-MoE, `internlm3`->llama,
  `olmo3`->olmo2, `phi`->phi2, `gpt_bigcode`->starcoder2 (plus the
  already-converted text families through the same generic extraction);
  this slice adds `cohere`->command-r, `ministral`->qwen2,
  `helium`->llama; the hf-text-gap continuation adds
  `granitemoeshared`->granitemoe, `sarvam_moe`->bailingmoe2;
  batch 3 adds `granitemoe_swa`->granite_swa (MoE branch),
  `granitemoehybrid`->granitehybrid.
  Sliding-window/weight-tying values with no Fusion hyperparameter slot
  are reported in the mapping result, not dropped.
- `adapters/hf_tokenizer_spec.h/.cpp` - `tokenizer.json` loader
  (BPE / Unigram / WordPiece, normalizer/pre-tokenizer/decoder/
  post-processor structures, added tokens) and mapping to Fusion
  `VocabConfig` sessions (Bpe/Wpm/Ugm). WordPiece `##` continuations
  are translated to the Fusion escaped-space surface form; the
  SentencePiece precompiled charmap is reported as an honest note, not
  converted. The HF converter's tokenizer block now calls this loader.
- Tests: `tests/test_hf_config.cpp` (synthetic fixtures; WordPiece and
  Unigram tokenize-equivalence vs hand-built sessions; mistral/mixtral/
  internlm3 mock graphs via the `test_arch_models` pattern).

## GAP analysis - what remains and why

### Text-only GAP families that fit existing Fusion backbones (next candidates)

These are causal text decoders whose config->hparams extraction is
generic, but whose *tensor-name mapping / builder* work is not in this
slice (parallel archs agent owns catalog/builder files; no catalog
edits were made here). Each needs a converter `ArchSpec` (tensor name
rules in the `llama_family_rules` style) before it can convert, even
though `hf_config_to_arch_hparams` already yields builder-ready
hyperparameters for the six families listed above.

### Vision / multimodal GAP (next-wave graph requirements)

Representative families below (`aimv2`, `blip`, `llava`-style,
`qwen2_vl`, `qwen3_vl`, `siglip`, ...) need, as exact graph additions
none of which the current text backbones provide:

1. a vision tower: patch/convolution embedding, 2-D position handling
   and (family-dependent) windowed attention - i.e. new `FusionTensor`
   ingest ops beyond text `build_inp_embd`;
2. a projector/merger mapping vision features into the text embedding
   space (linear/MLP + pixel-shuffle/merging variants);
3. interleaved token streams: image tokens spliced into the text
   sequence with modality positions (mRoPE for Qwen-VL-style families),
   which the current single-stream `FusionUbatch` text graph does not
   model.

Implementing only the text tower (what the converter already does for
`gemma3`/`qwen2vl` text_config) is recorded as CATALOG-PENDING, not as
vision support.

Verified against live code at integrator `d56c944` (hf-vision wave 2):
`gemma3` is CONVERTER (spec in `hf_model_converter.cpp` with
`Gemma3ForConditionalGeneration`, wire `gemma3`; text tower only);
`clip`, `gemma3n`, `hunyuan_vl`, `qwen2vl`, `qwen3vl`, `qwen3vlmoe`
are CATALOG-PENDING (wires present in `src/model/arch_wire_names.inc`,
no `hf_archs` converter spec, not in `is_implemented_arch` in
`arch_factory.cpp`). The 88 GAP-VISION/MM families have no catalog
wire in the 186-wire catalog by construction, so there is no existing
wire to map them onto; closing them needs a catalog-wire + builder +
converter wave. The separate `fusion_mtmd` projector graphs for these
families' multimodal towers are synthetic-verified in
`docs/mtmd-runtime-verification.md` (73 types) - projector coverage is
not quant-arch catalog coverage.

### Audio GAP (next-wave graph requirements)

`whisper`-style and TTS/ASR families need a log-mel (or codec)
front-end, an encoder stack, cross-attention from decoder to encoder
outputs, and duration/alignment modelling for TTS. The Fusion text
backbone has no cross-attention path and no audio ingest, so these are
documented next-wave items, not mapped approximations.

### Encoder-only / seq2seq GAP

BERT-family encoders not in the catalog (`albert`, `roberta`,
`electra`, ...), encoder-decoder families (`bart`, `t5` is catalogued but
builder-pending, `mt5`, `pegasus`, ...) and classification/regression
heads need encoder graphs (bidirectional attention, pooling heads) or
full encoder-decoder graphs with cross-attention. The absent
*builder* is the blocker; catalog presence alone (`bert`, `t5`) is
recorded as CATALOG-PENDING above.

### GAP-TEXT remainder

The long GAP-TEXT tail is mostly encoder-only variants, small
specialised models (time-series, retrieval, ranking), and decoders
whose tensor layouts differ enough to need their own converter spec.
They are enumerated per-directory below; none was silently claimed as
mapped.

## Catalog wires with no HF family directory

These Fusion catalog wires (llama.cpp-derived) have no matching
directory under `models/` in the pinned HF checkout (renamed, removed,
or llama.cpp-only families). They are **not** HF mappings:

`(unknown)`, `arctic`, `arwkv7`, `baichuan`, `bailingmoe`, `bailingmoe2`, `bailingmoe3`, `chatglm`, `clef`, `clef-omni`, `clover_moe`, `codeshell`, `cogvlm`, `command-r`, `deci`, `deepseek`, `deepseek2-ocr`, `deepseek4`, `deepseek41`, `dflash`, `domynedge`, `dream`, `eagle3`, `gemma-embedding`, `gemma-embedding2`, `glm-dsa`, `granitehybrid`, `graniteswitch`, `grok`, `grovemoe`, `hunyuan-dense`, `hunyuan-moe`, `hy_v4_flash`, `internlm2`, `jais`, `jina-bert-v2`, `jina-bert-v3`, `k2-horizon`, `kimi-k3`, `kimi-k31`, `kokoro`, `limite`, `llada`, `llada-moe`, `llama-embed`, `maincoder`, `maion-coder`, `maple`, `metis16`, `mimo2`, `minicpm`, `minimax-01`, `minimax-m3`, `nanbeige`, `nemotron_h_moe`, `neo-bert`, `nomic-bert-moe`, `openelm`, `orion`, `paddleocr`, `pangu-embedded`, `plamo`, `plamo2`, `plamo3`, `plm`, `qwen`, `qwen3tts`, `raon1`, `refact`, `ricursive`, `rnd1`, `rwkv6`, `rwkv6qwen2`, `rwkv7`, `sensenova_u1`, `smallthinker`, `spark2_5`, `step35`, `t5encoder`, `talkie`, `tiny-voca`, `vllm-decision2`, `wavtokenizer-dec`, `xing4_0`, `xverse`, `zaya1`, `zonos3`

## Full per-family register

### CONVERTER

| HF family (`src/transformers/models/<dir>`) | Category | Fusion wire | Mapping basis |
|---|---|---|---|
| `afmoe` | CONVERTER | `afmoe` | dir norm == wire norm |
| `apertus` | CONVERTER | `apertus` | dir norm == wire norm |
| `apertus1p5` | CONVERTER | `apertus` | converter hf_archs |
| `arcee` | CONVERTER | `arcee` | dir norm == wire norm |
| `bitnet` | CONVERTER | `bitnet` | dir norm == wire norm |
| `bloom` | CONVERTER | `bloom` | dir norm == wire norm |
| `dots1` | CONVERTER | `dots1` | dir norm == wire norm |
| `exaone` | CONVERTER | `exaone` | dir norm == wire norm |
| `falcon` | CONVERTER | `falcon` | dir norm == wire norm |
| `flint` | CONVERTER | `flint` | dir norm == wire norm |
| `gemma` | CONVERTER | `gemma` | dir norm == wire norm |
| `gemma2` | CONVERTER | `gemma2` | dir norm == wire norm |
| `gemma3` | CONVERTER | `gemma3` | dir norm == wire norm |
| `gpt2` | CONVERTER | `gpt2` | dir norm == wire norm |
| `gpt_bigcode` | CONVERTER | `starcoder` | converter hf_archs |
| `gpt_neox` | CONVERTER | `gptneox` | dir norm == wire norm |
| `granite` | CONVERTER | `granite` | dir norm == wire norm |
| `granite_swa` | CONVERTER | `granite_swa` | dir norm == wire norm |
| `internlm3` | CONVERTER | `llama` | documented alias |
| `kolibri1` | CONVERTER | `kolibri1` | dir norm == wire norm |
| `llama` | CONVERTER | `llama` | dir norm == wire norm |
| `mistral` | CONVERTER | `llama` | documented alias |
| `mixtral` | CONVERTER | `llama` | converter hf_archs |
| `mpt` | CONVERTER | `mpt` | dir norm == wire norm |
| `olmo` | CONVERTER | `olmo` | dir norm == wire norm |
| `olmo2` | CONVERTER | `olmo2` | dir norm == wire norm |
| `olmo3` | CONVERTER | `olmo2` | documented alias |
| `olmoe` | CONVERTER | `olmoe` | dir norm == wire norm |
| `phi` | CONVERTER | `phi2` | converter hf_archs |
| `phi3` | CONVERTER | `phi3` | dir norm == wire norm |
| `phimoe` | CONVERTER | `phimoe` | dir norm == wire norm |
| `qwen2` | CONVERTER | `qwen2` | dir norm == wire norm |
| `qwen2_moe` | CONVERTER | `qwen2moe` | dir norm == wire norm |
| `qwen3` | CONVERTER | `qwen3` | dir norm == wire norm |
| `qwen3_moe` | CONVERTER | `qwen3moe` | dir norm == wire norm |
| `seed_oss` | CONVERTER | `seed_oss` | dir norm == wire norm |
| `smollm3` | CONVERTER | `smollm3` | dir norm == wire norm |
| `stablelm` | CONVERTER | `stablelm` | dir norm == wire norm |
| `starcoder2` | CONVERTER | `starcoder2` | dir norm == wire norm |

### CATALOG-BUILDER

| HF family (`src/transformers/models/<dir>`) | Category | Fusion wire | Mapping basis |
|---|---|---|---|
| `granitemoe` | CATALOG-BUILDER | `granitemoe` | dir norm == wire norm |

### CATALOG-PENDING

| HF family (`src/transformers/models/<dir>`) | Category | Fusion wire | Mapping basis |
|---|---|---|---|
| `beam` | CATALOG-BUILDER | `beam` | builder implemented; converter spec not yet landed (named follow-up for converters agent) |
| `bert` | CATALOG-PENDING | `bert` | dir norm == wire norm |
| `chameleon` | CATALOG-PENDING | `chameleon` | dir norm == wire norm |
| `clip` | CATALOG-PENDING | `clip` | dir norm == wire norm |
| `cohere2` | CONVERTER | `cohere2` | converter spec landed; builder implemented |
| `cohere2_moe` | CONVERTER | `cohere2moe` | converter spec landed; builder implemented |
| `dbrx` | CONVERTER | `dbrx` | converter spec landed; builder implemented |
| `deepseek_v2` | CONVERTER | `deepseek2` | converter spec landed (deepseek2 wire); builder implemented |
| `deepseek_v3` | CONVERTER | `deepseek2` | converter spec landed (deepseek2 wire, DeepseekV3ForCausalLM alias); builder implemented |
| `deepseek_v32` | CONVERTER | `deepseek32` | converter spec landed (deepseek32 wire); builder pending |
| `dots3_note` | CATALOG-PENDING | `dots3note` | dir norm == wire norm |
| `ergo` | CONVERTER | `ergo` | converter spec landed; builder implemented |
| `ernie4_5` | CONVERTER | `ernie4_5` | converter spec landed; builder implemented |
| `ernie4_5_moe` | CONVERTER | `ernie4_5-moe` | converter spec landed; builder implemented |
| `eurobert` | CATALOG-PENDING | `eurobert` | dir norm == wire norm |
| `exaone4` | CONVERTER | `exaone4` | converter spec landed; builder implemented |
| `exaone_moe` | CONVERTER | `exaone-moe` | converter spec landed; builder implemented |
| `falcon_h1` | CONVERTER | `falcon-h1` | converter spec landed; builder implemented |
| `gemma3n` | CATALOG-PENDING | `gemma3n` | dir norm == wire norm |
| `gemma4` | CATALOG-PENDING | `gemma4` | dir norm == wire norm |
| `gemma4_assistant` | CATALOG-PENDING | `gemma4-assistant` | dir norm == wire norm |
| `glm4` | CONVERTER | `glm4` | converter spec landed; builder implemented |
| `glm4_moe` | CONVERTER | `glm4moe` | converter spec landed; builder implemented |
| `glm5_next` | CATALOG-PENDING | `glm5-next` | dir norm == wire norm |
| `gpt_oss` | CONVERTER | `gpt-oss` | converter spec landed; builder implemented |
| `gptj` | CATALOG-PENDING | `gptj` | dir norm == wire norm |
| `hrm_text` | CONVERTER | `hrm_text` | converter spec landed; builder pending |
| `hunyuan_vl` | CATALOG-PENDING | `hunyuan_vl` | dir norm == wire norm |
| `hy_v3` | CATALOG-BUILDER | `hy_v3` | builder implemented; converter spec not yet landed (named follow-up for converters agent) |
| `hy_v4` | CONVERTER | `hy_v4` | converter spec landed; builder pending |
| `inkling2` | CATALOG-PENDING | `inkling2` | dir norm == wire norm |
| `inkling2_loop` | CATALOG-PENDING | `inkling2_loop` | dir norm == wire norm |
| `jais2` | CONVERTER | `jais2` | converter spec landed; builder implemented |
| `jamba` | CONVERTER | `jamba` | converter spec landed; builder implemented |
| `kimi_linear` | CATALOG-BUILDER | `kimi-linear` | builder implemented (segment-5 KDA+MLA hybrid); converter spec not yet landed - named follow-up for converters agent |
| `laguna` | CONVERTER | `laguna` | converter spec landed; builder implemented |
| `lfm2` | CATALOG-BUILDER | `lfm2` | builder implemented; converter spec not yet landed (named follow-up for converters agent) |
| `lfm2_moe` | CATALOG-BUILDER | `lfm2moe` | builder implemented; converter spec not yet landed (named follow-up for converters agent) |
| `lfm3` | CATALOG-BUILDER | `lfm3` | builder implemented; converter spec not yet landed (named follow-up for converters agent) |
| `llama4` | CATALOG-PENDING | `llama4` | dir norm == wire norm |
| `mamba` | CONVERTER | `mamba` | converter spec landed; builder implemented |
| `mamba2` | CONVERTER | `mamba2` | converter spec landed; builder implemented |
| `mellum` | CONVERTER | `mellum` | converter spec landed; builder implemented |
| `minicpm3` | CONVERTER | `minicpm3` | converter spec landed; builder implemented |
| `minicpm5_moe` | CONVERTER | `minicpm5_moe` | converter spec landed (class alias MiniCPM5MoeForCausalLM fixed this wave); builder implemented |
| `minimax_m2` | CONVERTER | `minimax-m2` | converter spec landed; builder implemented |
| `mistral3` | CATALOG-PENDING | `mistral3` | dir norm == wire norm |
| `mistral4` | CATALOG-PENDING | `mistral4` | dir norm == wire norm |
| `mistral_large4` | CATALOG-PENDING | `mistral-large4` | dir norm == wire norm |
| `modernbert` | CATALOG-PENDING | `modern-bert` | dir norm == wire norm |
| `moshi` | CATALOG-PENDING | `moshi` | dir norm == wire norm |
| `muse_glimmer` | CATALOG-PENDING | `muse-glimmer` | dir norm == wire norm |
| `muse_spark` | CATALOG-BUILDER | `muse-spark` | builder implemented (segment-5 latent-MoE); converter spec not yet landed - named follow-up for converters agent |
| `nemotron` | CONVERTER | `nemotron` | converter spec landed; builder implemented |
| `nemotron_h` | CATALOG-BUILDER | `nemotron_h` | builder implemented; converter spec not yet landed (named follow-up for converters agent) |
| `nomic_bert` | CATALOG-PENDING | `nomic-bert` | dir norm == wire norm |
| `pocket_tts` | CATALOG-PENDING | `pockettts` | dir norm == wire norm |
| `qwen2_vl` | CATALOG-PENDING | `qwen2vl` | dir norm == wire norm |
| `qwen3_5` | CATALOG-PENDING | `qwen35` | dir norm == wire norm |
| `qwen3_5_moe` | CATALOG-PENDING | `qwen35moe` | dir norm == wire norm |
| `qwen3_next` | CATALOG-BUILDER | `qwen3next` | builder implemented (segment-5 gated-delta hybrid); converter spec not yet landed - named follow-up for converters agent |
| `qwen3_vl` | CATALOG-PENDING | `qwen3vl` | dir norm == wire norm |
| `qwen3_vl_moe` | CATALOG-PENDING | `qwen3vlmoe` | dir norm == wire norm |
| `qwen4_exp` | CATALOG-PENDING | `qwen4exp` | dir norm == wire norm |
| `t5` | CATALOG-PENDING | `t5` | dir norm == wire norm |

### GAP-TEXT

| HF family (`src/transformers/models/<dir>`) | Category | Fusion wire | Mapping basis |
|---|---|---|---|
| `albert` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `autoformer` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `axk1` | GAP-TEXT | `-` | proven blocker: MLA (DeepseekV3 lineage) plus extra `post_mlp_layernorm` in the MoE block and yarn mscale attention scaling; `deepseek2` builder has no post-mlp norm slot |
| `axk2` | GAP-TEXT | `-` | proven blocker: DeepseekV32 MLA variant with fused `q_gate_proj` (qk+v head dims), gated RMSNorm input norm (fc1/fc2 tensors), sparse-indexer keys (`index_topk`); no matching builder |
| `bailing_hybrid` | GAP-TEXT | `-` | proven blocker (rechecked at 98036ea): gated-delta linear attention with SEPARATE q/k/v projections + depthwise conv over concatenated qkv + forget gate/b_proj/o_norm gated norm; bailingmoe3 spec/builder target the KDA layout (fused f/g projections) - tensor layouts differ, needs own spec |
| `bamba` | CONVERTER | `granitehybrid` | converter `BambaForCausalLM` shares the GraniteHybrid conversion (pinned llama.cpp `GraniteHybridModel` registers both); dense `feed_forward.*` MLP + `pre_ff_layernorm` + `final_layernorm` rules added; recurrent pattern from `layers_block_type` (`linear_attention`/`full_attention`); hf_config `bamba`->granitehybrid |
| `bert_generation` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `bert_japanese` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `bertweet` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `big_bird` | GAP-TEXT | `-` | proven blocker: sparse-attention encoder (`BigBirdForCausalLM` is encoder LM-head), not a standard causal decoder |
| `biogpt` | CONVERTER | `gpt2` | converter `BioGptForCausalLM` on `gpt2` (BART-derived decoder: separate q/k/v fused on load like rugpt3xl, learned `embed_positions`, scaled word embedding via `embedding_scale` metadata read by gpt2 builder); hf_config `biogpt`->gpt2 |
| `bit` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `blenderbot` | GAP-TEXT | `-` | proven blocker: encoder-decoder seq2seq dialogue model, cross-attention required |
| `blenderbot_small` | GAP-TEXT | `-` | proven blocker: encoder-decoder seq2seq dialogue model (small), cross-attention required |
| `blt` | GAP-TEXT | `-` | proven blocker: byte-latent composite (local encoder + patcher + global transformer with cross-attention decoder layers); not a single causal text decoder on any existing wire |
| `bridgetower` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `bros` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `camembert` | GAP-TEXT | `-` | proven blocker: encoder-only RoBERTa-family (French), MLM head not causal LM |
| `canine` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `chmv2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `clap` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `clvp` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `code_llama` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `codegen` | GAP-TEXT | `-` | proven blocker: GPT-J lineage (parallel-residual block, fused `qkv_proj`, partial rotary_dim split q/k, `fc_in/fc_out` MLP with biases, `transformer.wte/h/ln_f` names); `gptj` wire has no implemented Fusion builder |
| `cohere` | CONVERTER | `command-r` | converter `CohereForCausalLM` + converter-side SpecId `Cohere`; Cohere v1 (`use_qk_norm=false`) parallel-residual LN llama layout, interleaved rope, no ffn_norm, output tied; `logit_scale`, `attention.layer_norm_epsilon`; qk-norm/`Cohere2` + `use_qk_norm=true` variants are proven blockers |
| `cohere_asr` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `cohere_compass` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `colmodernvbert` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `colqwen2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `convbert` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `convnext` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `convnextv2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `cosmos3_edge` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `cosmos3_omni` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `cpm` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `cpmant` | GAP-TEXT | `-` | proven blocker: CPM-Ant abbreviation/infilling model (encoder-style objectives), no standard causal tensor layout in dir |
| `csm` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `ctrl` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `cvt` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `cwm` | CONVERTER | `llama` | converter `CwmForCausalLM`/`CwmModel`/`cwm` aliases on `llama` (llama already generates llama3 `rope_freqs`, now emitted per-layer `blk.{i}.rope_freqs.weight` for builder binding); sliding window/`layer_types` recorded but no Fusion SWA slot (mistral precedent) |
| `d_fine` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `dac` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `data2vec` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `deberta` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `deberta_v2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `decision_transformer` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `deepseek_ocr2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `deepseek_v4` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `deimv2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `deprecated` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `depth_anything` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `depth_pro` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `dia` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `diffllama` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `diffusion_gemma` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `dinat` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `dinov2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `dinov2_with_registers` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `dinov3_convnext` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `distilbert` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `doge` | GAP-TEXT | `-` | proven blocker: CDMoE codebook experts (`down_embed`/`up_embed` embeddings + 2D router gate) plus per-element residual scale parameters and attention A/dt_proj params; no builder represents codebook-MoE |
| `dory` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `dpr` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `dpt` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `edgetam` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `edgetam_video` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `efficientloftr` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `efficientnet` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `electra` | GAP-TEXT | `-` | proven blocker: encoder-only discriminator architecture, not a causal decoder |
| `embedding_gemma2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `encoder_decoder` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `eomt` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `eomt_dinov3` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `ernie` | GAP-TEXT | `-` | proven blocker: encoder LM-head family (`ErnieModel`/`BertLMHeadModel` lineage), bidirectional encoder not a causal decoder |
| `esm` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `esmc` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `esmfold2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `evolla` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `exaone4_5` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `falcon_mamba` | CONVERTER | `mamba` | converter `FalconMambaForCausalLM` on mamba spec (dt_layernorm -> ssm_dt_norm, ssm.dt_b_c_rms metadata); mamba builder implemented with dt/b/c RMS support; hf_config N/A (SSM config has no attention-head fields) |
| `flaubert` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `flava` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `flex_olmo` | GAP-TEXT | `-` | proven blocker: post-norm decoder (only `post_attention_layernorm`/`post_feedforward_layernorm`, no input norm) with full-width qk norms on projections and fused `experts.gate_up_proj`; `olmoe` builder is pre-norm with separate expert tensors - norm placement differs semantically |
| `fnet` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `focalnet` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `fsmt` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `fun_asr_nano` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `funnel` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `gemma4_unified` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `gemma4_unified_assistant` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `git` | GAP-TEXT | `-` | proven blocker: vision-language GIT (vision encoder + causal decoder conditioned on image features); whole dir is multimodal, text tower alone is not the family |
| `glm` | CONVERTER | `chatglm` | modern HF `glm` modeling (`model.*` names, separate q/k/v+bias, fused `gate_up_proj`) rules merged into the ChatGlm converter spec on wire `chatglm` (disjoint from legacy ChatGLM names); metadata fallbacks for `max_position_embeddings`/`rms_norm_eps`/`rope_theta`; hf_config `glm`->chatglm (partial rotary 0.5) |
| `glm46v` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `glm4_moe_lite` | CONVERTER | `deepseek2` | converter `Glm4MoeLiteForCausalLM` spec landed (DeepseekV2 MLA lineage, wire deepseek2, NextN kept); deepseek2 builder implemented; hf_config `glm4_moe_lite`->deepseek2 |
| `glm4v` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `glm4v_moe` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `glm_moe_dsa` | CONVERTER | `glm-dsa` | converter `GlmMoeDsaForCausalLM` spec landed (DeepseekV32 MLA + DSA indexer, wire glm-dsa); builder pending (no factory registration at tip) - archs agent named follow-up; hf_config `glm_moe_dsa`->glm-dsa |
| `glm_ocr` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `glmasr` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `glmga` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `glpn` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `got_ocr2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `gpt_neo` | GAP-TEXT | `-` | proven blocker: parallel-residual blocks with alternating local/global attention windows per layer (`attention_layers` pattern); gptneox builder is serial rotary - no genuine match |
| `gpt_neox_japanese` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `gpt_sw3` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `granite_docling` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `granitemoe_swa` | CONVERTER | `granite_swa` | converter `GraniteMoeSWAForCausalLM` on `granite_swa` MoE branch (builder extension: `expert_count > 0` routed experts + plain shared expert, dense path unchanged); converter splits fused `gate_up_proj`/shared `input_linear` like GraniteMoe; sinks + sliding-window pattern retained; hf_config `granitemoe_swa`->granite_swa |
| `granitemoehybrid` | CONVERTER | `granitehybrid` | converter `GraniteMoeHybridForCausalLM` on `granitehybrid`: Mamba2 mixer rules (`in_proj`/`conv1d` squeeze/`A_log`/`D`/`dt_bias`/`norm` reshapes/`out_proj`) + fused-expert splits + `ssm.*` metadata + `attention.recurrent_layers` from `layer_types`; hf_config `granitemoehybrid`->granitehybrid |
| `granitemoeshared` | CONVERTER | `granitemoe` | converter `GraniteMoeSharedForCausalLM` on `granitemoe`; current-HF fused `experts.gate_up_proj` split + `experts.down_proj` + `router.weight` + shared_mlp handlers; hf_config `granitemoeshared`->granitemoe (`shared_intermediate_size`); older JetMoe `input_linear` naming also supported |
| `grounding_dino` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `gte` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `helium` | CONVERTER | `llama` | converter `HeliumForCausalLM` + converter-side SpecId `Helium`; plain llama backbone, checkpoint q/k already interleaved-rope ordered (no permute_qk), RMSNorm no +1, untied output, no biases, silu |
| `herbert` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `hgnet_v2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `hiera` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `hunyuan_v1_dense` | CONVERTER | `hunyuan-dense` | converter `HunYuanDenseV1ForCausalLM` spec landed (llama names + q/k layernorms, dynamic rope); hunyuan-dense builder implemented; hf_config `hunyuan_v1_dense`->hunyuan-dense |
| `hunyuan_v1_moe` | CONVERTER | `hunyuan-moe` | converter `HunYuanMoEV1ForCausalLM` spec landed (routed+shared experts, wg router, uniform per-layer arrays); hunyuan-moe builder implemented; hf_config `hunyuan_v1_moe`->hunyuan-moe |
| `hyperclovax` | CONVERTER | `granite` | converter `HyperCLOVAXForCausalLM` on `granite` (peri-layer `post_norm1`/`post_norm2` rules; granite builder probes post-norm presence additively); granite scales metadata reused; hf_config `hyperclovax`->granite |
| `ibert` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `ijepa` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `informer` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `inkling` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `iquestcoder` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `janus` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `jetmoe` | GAP-TEXT | `-` | proven blocker: MoA attention (query routed through experts) + fused `kv_proj` + MoE `bias` parameter + `self_attention` (not `self_attn`) naming; no builder represents query-routing attention |
| `jev` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `jina_embeddings_v3` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `kimi_k25` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `kolibri1_1` | GAP-TEXT | `-` | proven blocker: indexed attention every 5th layer (`indexer` modules) + KV-sharing modes + four norms/layer (`post_self_attn`/`post_mlp` extra) + sliding window; `kolibri1` spec/builder has none of these |
| `lara_mini` | GAP-TEXT | `-` | proven blocker (rechecked at 98036ea): Qwen3Next-parent hybrid with shared experts + qk norms; qwen3next builder now implemented but no converter spec covers lara_mini tensors - named follow-up for converters agent |
| `lasr` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `layoutlm` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `layoutlmv2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `layoutlmv3` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `layoutxlm` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `lightglue` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `lighton_ocr` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `lilt` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `liquid_codec` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `longcat_flash` | GAP-TEXT | `-` | proven blocker: two MLA sublayers per decoder layer (`self_attn`/`mlps` ModuleLists) plus zero-expert identity routing in the MoE block; no builder represents dual-subblock layers |
| `longformer` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `luke` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `lxmert` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `m2m_100` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `markuplm` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `maskformer` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `megatron_bert` | GAP-TEXT | `-` | proven blocker: encoder-only Megatron-BERT (MLM), not a causal decoder |
| `mgp_str` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `mimi` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `mimo_v2_flash` | CONVERTER | `mimo2` | converter `MiMoV2FlashForCausalLM` spec landed (hybrid SWA, sinks, routed experts, MTP remap from model.mtp.*); mimo2 builder now implemented (segment-5), builder-pending caveat cleared; hf_config `mimo_v2_flash`->mimo2 |
| `minicpm_ocr` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `minicpmv4_6` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `minicpmv4_7` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `minimax` | GAP-TEXT | `-` | proven blocker (rechecked at 98036ea): HF minimax dir is the lightning-attention hybrid (fused qkv_proj lightning layers + separate q/k/v full-attention layers + alpha/beta residual factors + fused gate_up experts); minimax-01 spec/builder target the different MiniMaxText01/M1 checkpoint layout (feed_forward.experts.w1/w2/w3 stacking) - names do not match |
| `ministral` | CONVERTER | `qwen2` | converter `MinistralForCausalLM` + `MinistralModel` aliases on `qwen2`; qwen2 dense llama layout; sliding window / `layer_types` recorded but no Fusion SWA slot; no attention bias in HF checkpoints |
| `ministral3` | CONVERTER | `mistral3` | converter `Ministral3ForCausalLM` on `mistral3` (temperature-scale IR landed at tip: builder records beta + yarn orig ctx, executor applies per-token log-form scale to Q - HF applies to Q only, exact match); yarn metadata (loader-aligned keys) + sliding pattern emitted; mistral3 builder additively reads `attention.sliding_window`; hf_config `ministral3`->mistral3 |
| `mlcd` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `mllama` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `mluke` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `mm_grounding_dino` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `mobilebert` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `mobilenet_v1` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `mobilenet_v2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `modernbert_decoder` | GAP-TEXT | `-` | proven blocker: ModernBERT encoder tokens with alternating local/global attention, no causal-decoder wire/builder match (encoder backbone, MLM lineage) |
| `modernvbert` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `moonshine` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `moonshine_streaming` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `moss_transcribe_diarize` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `mpnet` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `mra` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `muse_glimmer_assistant` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `musicflamingo` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `mvp` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `nanochat` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `nemotron3_5_asr` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `nemotron3_5_transcribe` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `nemotron3_diarization` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `nemotron_asr_streaming` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `nemotron_h_omni` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `neomme` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `neucodec` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `nllb` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `nllb_moe` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `nougat` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `nystromformer` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `olmo_hybrid` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `omdet_turbo` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `omniasr` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `omniasr_ctc` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `oneformer` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `openai` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `openai_privacy_filter` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `opt` | GAP-TEXT | `-` | proven blocker: learned positions with +2 offset (OPTDecoder embed_positions shift), `do_layer_norm_before` pre/post-norm variant flag, pre-proj q scaling; no opt wire/builder |
| `ovis2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `ovis2_5` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `parakeet` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `param2moe` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `patchtsmixer` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `patchtst` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pe_video` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `perceiver` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `perception_lm` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `persimmon` | GAP-TEXT | `-` | proven blocker: LayerNorm (not RMS) norms throughout, fused biased `query_key_value` + per-head LayerNorm q/k, biased `dense` output proj, relu2 `dense_h_to_4h` MLP; no persimmon wire/builder and no pinned llama.cpp registration |
| `phi4_multimodal` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `phobert` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pi0` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pi05` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pix2struct` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pixio` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `poolformer` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pop2piano` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pp_chart2table` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pp_doclayout_v2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pp_doclayout_v3` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pp_doclayout_v4` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pp_formulanet` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pp_lcnet` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pp_lcnet_v3` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pp_lcnet_v4` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pp_ocrv5_mobile_det` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pp_ocrv5_mobile_rec` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pp_ocrv5_server_det` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pp_ocrv5_server_rec` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pp_ocrv6_medium_det` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pp_ocrv6_small_det` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pp_ocrv6_small_rec` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pp_ocrv6_tiny_rec` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `prompt_depth_anything` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pvt` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `pvt_v2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `qianfan_ocr` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `qwen2_5_omni` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `qwen3_asr` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `qwen3_omni_moe` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `qwen4` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `qwen4_moe` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `radio` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `rag` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `recurrent_gemma` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `reformer` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `regnet` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `rembert` | GAP-TEXT | `-` | proven blocker: encoder-only ReMarkupable BERT, not a causal decoder |
| `resnet` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `roberta` | GAP-TEXT | `-` | proven blocker: encoder-only (`RobertaForCausalLM` is an MLM-head on the bidirectional encoder), not a causal decoder |
| `roberta_prelayernorm` | GAP-TEXT | `-` | proven blocker: encoder-only RoBERTa pre-LN variant, not a causal decoder |
| `roc_bert` | GAP-TEXT | `-` | proven blocker: encoder-only Chinese BERT variant, not a causal decoder |
| `roformer` | GAP-TEXT | `-` | proven blocker: encoder-only RoBERTa with rotary embeddings (MLM), not a causal decoder |
| `rwkv` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `sam` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `sam2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `sam2_video` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `sam3` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `sam3_lite_text` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `sam3_tracker` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `sam3_tracker_video` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `sam3_video` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `sam_hq` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `sapiens2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `sarvam_mla` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `sarvam_moe` | CONVERTER | `bailingmoe2` | converter `SarvamMoEForCausalLM`/`sarvam_moe` shares `bailingmoe2` wire (pinned llama.cpp `SarvamMoEModel(BailingMoeV2Model)`); full rotary (no partial factor) + expert-bias zero-mean normalization handled per-spec in converter; hf_config `sarvam_moe`->bailingmoe2 (`n_routed_experts`) |
| `seamless_m4t` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `seamless_m4t_v2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `seggpt` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `shieldgemma2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `slanet` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `slanext` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `solar_open` | CONVERTER | `glm4moe` | converter `SolarOpenForCausalLM` on glm4moe spec (tensor-identical to GLM4_MOE); builder caveat: glm4moe builder rope_mode still interleaved vs GLM4_MOE NEOX + sections/MTP excluded - conversion correct, builder numerics pending arch fix |
| `splinter` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `squeezebert` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `step3p7` | GAP-TEXT | `-` | proven blocker (rechecked at 98036ea): multimodal Step3p7 dir (vision model + projector + language model); step35 spec covers text-only Step3p5 checkpoints (Step3p5ForCausalLM), whole dir is not a text decoder |
| `superglue` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `superpoint` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `swiftformer` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `switch_transformers` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `table_transformer` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `tapas` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `textnet` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `time_series_transformer` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `timesfm` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `timesfm2_5` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `timesformer` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `timm_backbone` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `timm_wrapper` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `tipsv2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `tipsv2_dpt` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `tvp` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `udop` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `ultrabert` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `ultravbert` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `univnet` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `unlimited_ocr` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `upernet` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `uvdoc` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `vaultgemma` | CONVERTER | `gemma2` | converter `VaultGemmaForCausalLM` on `gemma2` (gemma2-norm rules fit its 2-norm layers; gemma2 builder post norms now probe-optional); metadata adds `attention.scale` from `query_pre_attn_scalar` + u32 sliding pattern from `layer_types`; hf_config `vaultgemma`->gemma2 |
| `vibevoice` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `vibevoice_acoustic_tokenizer` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `vibevoice_asr` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `video_llama_3` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `videomae` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `videomt` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `videoprism` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `vilt` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `visual_bert` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `vjepa2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `voxtral` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `voxtral_realtime` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `weathernext2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `xcodec` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `xcodec2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `xglm` | GAP-TEXT | `-` | proven blocker: sinusoidal positions computed in-graph (no position tensor for learned-pos builders) plus encoder_attn modules in decoder layers; no xglm wire/builder |
| `xlm` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `xlm_roberta` | GAP-TEXT | `-` | proven blocker: encoder-only multilingual BERT (MLM head variants), not a causal decoder |
| `xlm_roberta_xl` | GAP-TEXT | `-` | proven blocker: encoder-only XLM-RoBERTa-XL, not a causal decoder |
| `xlnet` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `xlstm` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `xmod` | GAP-TEXT | `-` | proven blocker: encoder-only mBERT-family with language embeddings, not a causal decoder |
| `yoso` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `youtu` | CONVERTER | `deepseek2` | converter `YoutuForCausalLM` alias on deepseek2 spec (MLA latent attention); deepseek2 builder implemented; hf_config `youtu`->deepseek2 |
| `zamba` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `zamba2` | GAP-TEXT | `-` | no catalog wire / no converter spec |
| `zaya` | CONVERTER | `zaya1` | converter `ZayaForCausalLM` spec landed (CCA qkv sub-projections, conv permute, residual-scale folding, router MLP); zaya1 builder pending; hf_config `zaya`->zaya1 |
| `zoedepth` | GAP-TEXT | `-` | no catalog wire / no converter spec |

### GAP-VISION/MM

| HF family (`src/transformers/models/<dir>`) | Category | Fusion wire | Mapping basis |
|---|---|---|---|
| `aimv2` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `align` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `altclip` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `aria` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `aya_vision` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `beit` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `blip` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `blip_2` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `chinese_clip` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `clipseg` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `cohere2_vision` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `colpali` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `conditional_detr` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `dab_detr` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `deepseek_vl` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `deepseek_vl_hybrid` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `deformable_detr` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `deit` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `detr` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `dinov3_vit` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `donut` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `emu3` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `ernie4_5_vl_moe` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `fast_vlm` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `florence2` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `fuyu` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `glm_image` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `granite4_vision` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `groupvit` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `hy_v4_vl` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `hyperclovax_vision_v2` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `idefics` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `idefics2` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `idefics3` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `imagegpt` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `instructblip` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `instructblipvideo` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `internvl` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `kosmos2` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `kosmos2_5` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `levit` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `lfm2_vl` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `lfm3_vl` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `llava` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `llava_next` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `llava_next_video` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `llava_onevision` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `llava_onevision1_5` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `lw_detr` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `marian` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `mask2former` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `metaclip_2` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `minimax_m3_vl` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `mobilevit` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `mobilevitv2` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `molmo2` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `molmo3` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `owlv2` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `owlvit` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `paddleocr_vl` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `paligemma` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `pixtral` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `qwen2_5_vl` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `rf_detr` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `rt_detr` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `rt_detr_v2` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `segformer` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `siglip` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `siglip2` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `smolvlm` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `swin` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `swin2sr` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `swinv2` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `trocr` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `video_llava` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `vipllava` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `vision_encoder_decoder` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `vision_text_dual_encoder` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `vit` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `vit_mae` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `vit_msn` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `vitdet` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `vitmatte` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `vitpose` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `vitpose_backbone` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `vivit` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `x_clip` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |
| `yolos` | GAP-VISION/MM | `-` | no catalog wire / no converter spec |

### GAP-AUDIO

| HF family (`src/transformers/models/<dir>`) | Category | Fusion wire | Mapping basis |
|---|---|---|---|
| `audio_spectrogram_transformer` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `audioflamingo3` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `bark` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `canary` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `encodec` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `fastspeech2_conformer` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `gradium_phonon_tts` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `granite_speech` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `granite_speech5` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `granite_speech_plus` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `higgs_audio_v2` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `higgs_audio_v2_tokenizer` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `hubert` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `kyutai_speech_to_text` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `musicgen` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `musicgen_melody` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `pe_audio` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `pe_audio_video` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `pocket_tts_audio_tokenizer` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `qwen2_audio` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `sew` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `sew_d` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `speech_encoder_decoder` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `speech_to_text` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `speecht5` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `unispeech` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `unispeech_sat` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `vits` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `wav2vec2` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `wav2vec2_bert` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `wav2vec2_conformer` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `wav2vec2_phoneme` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `wav2vec2_with_lm` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `wavlm` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `wavtokenizer` | GAP-AUDIO | `-` | no catalog wire / no converter spec |
| `whisper` | GAP-AUDIO | `-` | no catalog wire / no converter spec |

### GAP-SEQ2SEQ

| HF family (`src/transformers/models/<dir>`) | Category | Fusion wire | Mapping basis |
|---|---|---|---|
| `bart` | GAP-SEQ2SEQ | `-` | no catalog wire / no converter spec |
| `barthez` | GAP-SEQ2SEQ | `-` | no catalog wire / no converter spec |
| `bartpho` | GAP-SEQ2SEQ | `-` | no catalog wire / no converter spec |
| `bigbird_pegasus` | GAP-SEQ2SEQ | `-` | no catalog wire / no converter spec |
| `byt5` | GAP-SEQ2SEQ | `-` | no catalog wire / no converter spec |
| `led` | GAP-SEQ2SEQ | `-` | no catalog wire / no converter spec |
| `longt5` | GAP-SEQ2SEQ | `-` | no catalog wire / no converter spec |
| `mbart` | GAP-SEQ2SEQ | `-` | no catalog wire / no converter spec |
| `mbart50` | GAP-SEQ2SEQ | `-` | no catalog wire / no converter spec |
| `mt5` | GAP-SEQ2SEQ | `-` | no catalog wire / no converter spec |
| `myt5` | GAP-SEQ2SEQ | `-` | no catalog wire / no converter spec |
| `pegasus` | GAP-SEQ2SEQ | `-` | no catalog wire / no converter spec |
| `pegasus_x` | GAP-SEQ2SEQ | `-` | no catalog wire / no converter spec |
| `plbart` | GAP-SEQ2SEQ | `-` | no catalog wire / no converter spec |
| `prophetnet` | GAP-SEQ2SEQ | `-` | no catalog wire / no converter spec |
| `t5gemma` | GAP-SEQ2SEQ | `-` | no catalog wire / no converter spec |
| `t5gemma2` | GAP-SEQ2SEQ | `-` | no catalog wire / no converter spec |
| `umt5` | GAP-SEQ2SEQ | `-` | no catalog wire / no converter spec |

## Notes on method limits

- Name-norm matching can miss a family whose HF dir name diverged from
  both its `model_type` and the Fusion wire (e.g. `deepseek_v4` vs the
  catalog's `deepseek4`): such rows stay GAP rather than being claimed
  mapped on a guess. Alias rows are only used where the converter's own
  `hf_archs` table or the catalog wire itself evidences the mapping.
- `auto` is the transformers auto-mapping boilerplate directory, not a
  model family.
