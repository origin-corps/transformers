# fusion_mtmd runtime verification

Status: verification path built on `slice/mtmd-runtime` (base integrator
`3d4b53d`), with the GAP-L4-TEXT-01 text glue implemented on
`slice/text-glue` (base `5c707c0`), and expanded on `slice/mtmd-complete`
(final wave part 4: 44 projector types synthetic-executed, CLI generation
loop implemented, WAV/video-frame media embeddings smoked). mtmd-47 adds
mtmd-47 + hf-vision dedupe union: 66 synthetic-executed types (520 checks). This document
distinguishes, per area, what is **verified**, what is verified only with
**synthetic weights**, and what is still **unverified**. No real-weight
pass is claimed anywhere below: there are no mmproj weight files on this
host, and none are committed. `REAL_WEIGHT_VERIFIED=0` everywhere.

## Summary counts

| Area | Count | Status |
|---|---|---|
| Projector model source files compiled into `fusion_mtmd` | 73 | compiled (pre-existing) |
| Projector graphs executed end-to-end (synthetic weights) | 79 types in 56 files | **synthetic-verified** |
| Projector files neither synthetic-executed nor real-executed | 17 files | **blocked-by-name** (per-file table below) |
| Projector graphs executed end-to-end (synthetic weights) | 83 types in 61 files | **synthetic-verified** |
| Projector graphs executed end-to-end (synthetic weights) | 94 types in 72 files | **synthetic-verified** |
| Projector files neither synthetic-executed nor real-executed | 1 file | **blocked-by-name** (per-file table below) |
| Projector types with token-count formula checked | 94 of 100 | **shape-verified** (formula level) |
| Projector name-map entries round-tripped | 99 of 99 | **verified** |
| Real mmproj weight files executed | 0 | **unverified** (blocked: no real weights on host) |
| Text-model glue (`fusion_mtmd_text_*`) real backend | 1 tiny GGUF path | **synthetic-verified** (GAP-L4-TEXT-01 filled; F32/I32 and quantized files in the 20 implemented archs dequantize on load; see below) |
| `fusion_mtmd_cli` generation loop | 1 | **synthetic-verified** end-to-end (tiny text + tiny MLP mmproj + BMP, twice, byte-identical stdout) |

Harness: `tests/test_fusion_mtmd_runtime_verify.cpp` ->
exe `fusion_mtmd_runtime_verify` (CTest `fusion_mtmd_runtime_verify`),
wired in `src/fusion_mtmd/CMakeLists.txt` next to the media smoke test.
`FUSION_MTMD_VERIFY_ONLY=<substring>` runs only matching cases (graph
builder asserts abort the process, so single-case runs bisect
provisioning gaps); unset runs everything.

## What the synthetic harness actually proves

Synthetic tensors are generated deterministically in-test (seeded xorshift
fill, tiny dims: patch 16, vision width 32, 1 layer, text width 24) and
allocated exactly like loader-owned weights (no-alloc tensor context +
backend buffer). Execution goes through the real paths:
`fusion_mtmd_get_graph_builder` -> `fusion_mtmd_subcontext::encode` ->
tensor-core CPU scheduler. Per executed graph the harness checks:

- output element count == `n_mmproj_embd * n_output_tokens(img)`
  (the subcontext itself also aborts if the graph token count disagrees
  with `n_output_tokens`, so graph shape and formula shape agree inside
  the real encode path, not just in the test);
- all outputs finite;
- two identical encodes are bitwise identical;
- **perturbation propagation**: a targeted change to the final projector
  tensor moves the output exactly as the topology predicts — `+0.5` on
  the final bias shifts every output by `+0.5` (observed max err 6e-08),
  and `x2` on a final bias-free projection weight doubles the output
  (observed rel err 0). This proves synthetic weights really flow through
  the graph ops; the outputs are not shape-only scaffolding.

| Projector type | Graph file | Path exercised | Graph nodes | Perturbation |
|---|---|---|---|---|
| MLP | `models/llava.cpp` | patch conv2d + pos rows + 1 ViT layer loop + GELU MLP projector | 47 | final bias +0.5 |
| GEMMA3 | `models/siglip.cpp` | `build_vit` + 2x2 avg pool + soft-emb norm + input projection | 52 | final weight x2 |
| IDEFICS3 | `models/siglip.cpp` | `build_vit` + pixel shuffle + fc | 48 | final weight x2 |
| QWEN2VL | `models/qwen2vl.cpp` | temporal-merge patch convs + M-RoPE ViT layer + merger FFN | 59 | final bias +0.5 |
| VOXTRAL (audio) | `models/whisper-enc.cpp` | conv1d stem (stride 1+2) + `build_vit` + frame stack + GELU-erf FFN projector | 60 | final bias +0.5 |

The remaining 1 model file is compiled only, neither
synthetic-executed nor real-executed; per-file blockers are named in the
table below (from each builder's required inputs in
`fusion_mtmd_get_graph_builder` + builder bodies; gen-state builders need
`params->gen_process/codes/feats` + `gen_*` tensors plus a gen-specific
codes/audio output contract that the embedding-based harness tail does
not cover; TTS vocoders emit spectra/audio, not embeddings).
Synthetic-executed coverage: 87 types (670 checks).
10 mtmd-47 continuation additions on the integrator tip (69 types):
Synthetic-executed coverage: 94 types in 72 files (714 checks); sole remaining file pockettts-seanet.cpp has no standalone dispatch (build() aborts by design).
mtmd-47 continuation additions on the integrator tip (69 types):
VOXCPM2_SPKENC, POCKETTTS_SPKENC, QWEN3TTS_SPKENC, FISH_S2_SPKENC,
CHATTERBOX_SPKENC, GEMMA4A, GRANITE_SPEECH, LFM3A, NEMOTRON_TRANSCRIBE,
ZONOS3_SPKENC, DOTS3NOTE_A, FISH_S2_GEN, DRAMA3_GEN, SOPRANO, TINY_VOCA
(added types; remaining 1 file stays blocked-by-name with exact contract in the table).

mtmd-47 additions (same finite + bitwise-deterministic +
perturbation contract per type; scope limits stated per row in the
per-file table): CONFORMER/LFM2A, GEMMA4UA, KIMIK25, MIMOVL, MINICPMV,
MINIMAX_M3, MUSE_GLIMMER, PARAKEET, QWEN3A, VOXTRAL_RT, YASA2, YOUTUVL.

Original 44-type synthetic verification:
- siglip family: COHERE2V, JANUS_PRO, PHI4, LFM2, D1OMNI_V (5)
- whisper-enc family: ULTRAVOX, QWEN2A, MUSIC_FLAMINGO, HIGGS_AUDIO,
  MERALION, GLMA (6; GLMA's check is bookend-aware: projected rows shift,
  boi/eoi rows must not move)
- vision encoders: QWEN25VL, MLP_NORM, PIXTRAL, LIGHTONOCR, INTERNVL,
  QWEN3VL, DOTS_OCR, DOTS3NOTE_V, KIMIVL, PADDLEOCR, HUNYUANVL, COGVLM,
  META4, NEMOTRON_V2_VL, NEMOTRON_OMNI, LING3VL, EXAONE4_5, GLM4V, GLM5V,
  GEMMA4V, MAGEVL, SENSENOVA_U1, STEP3VL, INKLING2V (24)
- unified/sentinel encoders: GEMMA4UV, DEEPSEEK4V, DEEPSEEK41V,
  HY_V4_FLASH (4)
- original five: MLP, GEMMA3, IDEFICS3, QWEN2VL, VOXTRAL (5)

Token-count formulas for remaining types are still shape-verified at
formula level (94 types, below); shape verification is not a claim that
a synthetic graph was executed.

Last run on this host (mtmd-47): `458 checks, 0 failures`,
`SYNTHETIC_VERIFIED=56 SHAPE_TYPES=94 NAME_MAP=99 REAL_WEIGHT_VERIFIED=0`,
HF-VISION wave (slice/hf-vision): +16 type additions across 12 files
on the same contract (KIMIK25, KIMIK31, MINIMAX_M3, MUSE_GLIMMER,
YOUTUVL, LFM3VL, MIMOVL, GRANITE4_VISION, DEEPSEEKOCR, DEEPSEEKOCR2,
GEMMA3NV, YASA2, MINICPMV, MINICPMV4_6, MINICPMV4_7, MINICPM_OCR_1_0;
files: kimik25, minimax-m3, muse-glimmer, youtuvl, lfm3vl, mimovl,
granite4-vision, deepseekocr, deepseekocr2, mobilenetv5, yasa2,
minicpmv - note 16 types / 12 files). Perturbation per type recorded
per case in the harness; several cases pin finite+deterministic only
(KIMIK31, GEMMA3NV, MINICPMV, MINICPMV4_6/4_7, MINICPM_OCR_1_0,
DEEPSEEKOCR, DEEPSEEKOCR2, GRANITE4_VISION) because a uniform
bias-delta/scale-x2 expectation is mathematically wrong; other cases
use final bias +0.5 (MINIMAX_M3, YOUTUVL, LFM3VL, KIMIK25, YASA2),
final projection x2 (MUSE_GLIMMER, MIMOVL), or bias-free projection
x2. Honest scope notes per type are recorded in the per-file table;
several cases exercise a minimal-but-real subset; no claim of
full-option coverage; no real-weight claim.

The remaining 27 model files are neither synthetic-executed nor
The remaining 1 model file is neither synthetic-executed nor
real-executed (per-file table below).
Audio follow-up wave (same slice): +4 types (QWEN3A bias-delta,
MUSE_SPARK_AUDIO, VIBEVOICE_ASR, MIMO_AUDIO finite+deterministic)
across 4 files (qwen3a, muse-spark-audio, vibevoice-asr, mimo-audio).
Remaining blocked files are gen/streaming/speaker builders plus the
bespoke conformer stacks (conformer.cpp LFM2A/D1OMNI_A pre-encode conv
arrays + rel-pos bias layers; gemma4a.cpp streaming KV-state conformer;
parakeet.cpp FastConformer; granite-speech.cpp conformer+qformer),
each named per file below.

The remaining 31 model files are neither synthetic-executed nor
The remaining 1 model file is neither synthetic-executed nor
real-executed. Their blockers are named per file in the table below
(named from each builder's required inputs in the
`fusion_mtmd_get_graph_builder` dispatch and the builder bodies —
gen-state builders need `params->gen_process/codes/feats` plus `gen_*`
tensors, speaker/codec encoders need bespoke tensor sets, and the
remaining vision/audio encoders need per-builder provisioning that this
wave did not write). Token-count formulas for their types are still
shape-verified at formula level (94 types, below).

Last run on this host (union): `520 checks, 0 failures`,
`SYNTHETIC_VERIFIED=66 SHAPE_TYPES=94 NAME_MAP=99 REAL_WEIGHT_VERIFIED=0`,

.quant round-trip (Pass G): MLP, GEMMA3 and QWEN2A provisioned tensor sets are
serialized through adapters/quant_wire.h (QUA1 + QW01 wire section), read back
bitwise (metadata + every tensor), rebuilt from read-back bytes, and re-encoded
with embeddings bitwise equal to the direct encode. Counted separately
(QUANT_ROUNDTRIP=3) so SYNTHETIC_VERIFIED is not double-counted. The mtmd
loader also consumes native `.quant` mmproj files directly (QUA1 detect +
MTMDQ1 manifest in `fusion_mtmd_model.cpp`, hf-vision slice): the QUANT_MLP
harness case proves `.quant` embeddings bitwise identical to the GGUF path
through the real loader. Union run after both slices: `753 checks, 0 failures`,
`SYNTHETIC_VERIFIED=94 SHAPE_TYPES=94 NAME_MAP=99 REAL_WEIGHT_VERIFIED=0`.


.quant file-load (Pass H): VOXCPM2_GEN, KOKORO, MUSIC3_GEN and CHATTERBOX_GEN
provisioned tensor sets are written as native .quant files (MTMDQ1 manifest in
the config blob, Q_32 blocks) plus GGUF twins with identical tensors/metadata,
loaded through the real fusion_mtmd_model_load path (init_quant manifest
synthesis), and re-encoded with outputs bitwise equal to both the direct synth
encode and the GGUF twin. Counted separately (QUANT_LOAD=4). The HQNT1 audio
bridge (fusion_mtmd_hf_audio_seq2seq) is the seq2seq convention, not used by
these gen projector types; pockettts-seanet remains blocked-by-name.

Last run on this host: `499 checks, 0 failures`,
`SYNTHETIC_VERIFIED=64 SHAPE_TYPES=94 NAME_MAP=99 REAL_WEIGHT_VERIFIED=0`,
Last run on this host (hf-vision on integrator `d56c944` +4):
`566 checks, 0 failures`,
`SYNTHETIC_VERIFIED=73 SHAPE_TYPES=94 NAME_MAP=99 REAL_WEIGHT_VERIFIED=0`,
Last run on this host (batch 3 on integrator `698df31`):
`670 checks, 0 failures`,
`SYNTHETIC_VERIFIED=87 SHAPE_TYPES=94 NAME_MAP=99 REAL_WEIGHT_VERIFIED=0`,
Last run on this host (quant-first slice on feat tip `b85d665`):
`704 checks, 0 failures`,
`SYNTHETIC_VERIFIED=90 SHAPE_TYPES=94 NAME_MAP=99 REAL_WEIGHT_VERIFIED=0`,
Last run on this host (quant-first batch 2 on integrator `3534208`):
`774 checks, 0 failures`,
`SYNTHETIC_VERIFIED=94 SHAPE_TYPES=94 NAME_MAP=99 REAL_WEIGHT_VERIFIED=0`,
Last run on this host (quant-first batch 3 on integrator `98036ea`):
`827 checks, 0 failures`,
`SYNTHETIC_VERIFIED=94 SHAPE_TYPES=94 NAME_MAP=99 REAL_WEIGHT_VERIFIED=0`,
Last run on this host (quant-first batch 4 on integrator `dd78451`):
`963 checks, 0 failures`,
`SYNTHETIC_VERIFIED=94 SHAPE_TYPES=94 NAME_MAP=99 REAL_WEIGHT_VERIFIED=0`,
plus `fusion_mtmd_media_smoke`, `fusion_mtmd_text_glue` and the new
`fusion_mtmd_cli_smoke` passing.
Last run on this host (mtmd-47 on `4e1b272` + LFM3A_GEN file-load fix):
`1056 checks, 0 failures`,
`SYNTHETIC_VERIFIED=94 SHAPE_TYPES=94 NAME_MAP=99 REAL_WEIGHT_VERIFIED=0`,
`.quant file-load types: 21`, `.quant round-trip types: 3` (3 consecutive
identical full runs).
Last run on this host (mtmd-47, remaining gen talkers QWEN3TTS_GEN,
POCKETTTS_GEN, MOSHI_GEN, ZONOS3_GEN file-load added):
`1076 checks, 0 failures`,
`SYNTHETIC_VERIFIED=94 SHAPE_TYPES=94 NAME_MAP=99 REAL_WEIGHT_VERIFIED=0`,
`.quant file-load types: 25`, `.quant round-trip types: 3` (3 consecutive
identical full runs).
Last run on this host (mtmd-47, streaming encoders LFM3A,
NEMOTRON_TRANSCRIBE, MOSHI file-load added):
`1091 checks, 0 failures`,
`SYNTHETIC_VERIFIED=94 SHAPE_TYPES=94 NAME_MAP=99 REAL_WEIGHT_VERIFIED=0`,
`.quant file-load types: 28`, `.quant round-trip types: 3` (3 consecutive
identical full runs).
Last run on this host (mtmd-47, PIXTRAL + LIGHTONOCR file-load added):
`1103 checks, 0 failures`,
`SYNTHETIC_VERIFIED=94 SHAPE_TYPES=94 NAME_MAP=99 REAL_WEIGHT_VERIFIED=0`,
`.quant file-load types: 30`, `.quant round-trip types: 3` (3 consecutive
identical full runs).
Last run on this host (mtmd-47, all six speaker encoders file-load added):
`1133 checks, 0 failures`,
`SYNTHETIC_VERIFIED=94 SHAPE_TYPES=94 NAME_MAP=99 REAL_WEIGHT_VERIFIED=0`,
`.quant file-load types: 36`, `.quant round-trip types: 3` (3 consecutive
identical full runs).
Last run on this host (mtmd-47, QWEN25VL/QWEN3VL, GLM4V/GLM5V, LING3VL,
EXAONE4_5, MAGEVL, SENSENOVA_U1, STEP3VL, INKLING2V file-load added):
`1193 checks, 0 failures`,
`SYNTHETIC_VERIFIED=94 SHAPE_TYPES=94 NAME_MAP=99 REAL_WEIGHT_VERIFIED=0`,
`.quant file-load types: 46`, `.quant round-trip types: 3` (3 consecutive
identical full runs).
Last run on this host (mtmd-fix batches A-C on `734efce`: 17 bespoke
vision + 8 bespoke audio + LDP/LDPV2/GLM_EDGE/D1OMNI_A synthetic and
file-load proofs added):
`1385 checks, 0 failures`,
`SYNTHETIC_VERIFIED=98 SHAPE_TYPES=94 NAME_MAP=99 REAL_WEIGHT_VERIFIED=0`,
`.quant file-load types: 75`, `.quant round-trip types: 3` (2 consecutive
identical full runs).

## Native `.quant` mmproj loading (quant-first slice)

`fusion_mtmd_model_load` (and therefore `fusion_mtmd_init_from_file`)
accepts a native QUA1 `.quant` projector/vision file directly; GGUF
remains the adapter bridge for files without a manifest. A QUA1 tensor
table is flat (names + blocks, no shapes/KV), so shapes and `clip.*`
hparams travel in the header **config blob** as an `MTMDQ1` manifest
(`src/fusion_mtmd/fusion_mtmd_quant_manifest.h`): gguf_type-tagged KV
entries replayed into a synthesized gguf context, plus tensor entries
(name, ndims, dims, quant_tensor_type). Tensor payloads dequantize by
name via `QuantReader`; every GGUF-era `get_*` helper then works
unchanged. Honest limits:

- Only F32 tensors load natively; a non-F32 manifest tensor fails loud
  by tensor name ("use the GGUF adapter bridge").
- Owned-text sections are unsupported on `.quant` and fail loud by
  section name: yue2 NAR, voxcpm2 residual LM, tiny-voca
  prosody/acoustic stacks (their loaders read raw GGUF offsets).
- Corrupt/missing manifest entries fail loud by name (verified in the
  harness); `verify_integrity()` (D-45 SHA256 tag) is enforced.
- Bitwise equality vs GGUF is claimed only for lossless (Q32) storage;
  low-bit `.quant` payloads dequantize to different values by design.

Harness proof (`QUANT_MLP` case): the same synthetic MLP projector
written as GGUF and as `.quant` loads through both paths and produces
**bitwise-identical embeddings**; loud-fail subchecks cover a manifest
tensor missing from the tensor table and a corrupt manifest magic.

## Per-file synthetic-vs-real table (all 73 projector files)

Real column is `0` for every row: no real mmproj file exists on this
host (`REAL_WEIGHT_VERIFIED=0` per file, not just in aggregate). The
env-gated real-weight probe in the harness stays as-is (see bottom).

| # | Model file | Synthetic | Real weights |
|---|---|---|---|
| 1 | `chatterbox-gen.cpp` | verified (CHATTERBOX_GEN TOKENIZE s3-tokenizer over whole cbx speech table; fsq codes deterministic + in base-3 range; TTS/TTS_VOCODE reserve graphs build) | 0 |
| 2 | `chatterbox-spkenc.cpp` | verified (CHATTERBOX_SPKENC; CAMPPlus FCM + CAM blocks; finite+deterministic pinned) | 0 |
| 3 | `cogvlm.cpp` | verified (COGVLM) | 0 |
| 4 | `conformer.cpp` | verified (CONFORMER / LFM2A; D1OMNI_A extra mm_4..mm_6 block not exercised) | 0 |
| 5 | `deepseek4v.cpp` | verified (DEEPSEEK4V, DEEPSEEK41V; finite+det) | 0 |
| 6 | `deepseekocr.cpp` | verified (DEEPSEEKOCR; SAM encoder + view-separator tiling exercised in overview mode) | 0 |
| 7 | `deepseekocr2.cpp` | verified (DEEPSEEKOCR2; SAM + Qwen2 resampler query tokens; local-tile 144-token shape) | 0 |
| 8 | `dots3note.cpp` | verified (DOTS3NOTE_A; conv stem + 1 ViT layer; root cause of earlier all-NaN was harness provisioning: rope_theta unset (0) fed builder NEOX rope) | 0 |
| 9 | `dotsocr.cpp` | verified (DOTS_OCR, DOTS3NOTE_V) | 0 |
| 10 | `drama3-gen.cpp` | verified (DRAMA3_GEN GEN_CODE tower, seeded sampling; codes deterministic + in-range across fresh gen states; +0.5 on E_lm shifts output by 0.5/sqrt(2)) | 0 |
| 11 | `exaone4_5.cpp` | verified (EXAONE4_5) | 0 |
| 12 | `fish-s2-gen.cpp` | verified (FISH_S2_GEN GEN_CODE fast-AR, greedy; codes deterministic + in-range across fresh gen states; +0.5 on code embeddings shifts output by 0.5*n_cb/sqrt(n_cb+1)) | 0 |
| 13 | `fish-s2-spkenc.cpp` | verified (FISH_S2_SPKENC; DAC encoder + transformer + RVQ; finite+deterministic pinned, codes from argmax) | 0 |
| 14 | `gemma4a.cpp` | verified (GEMMA4A; SSCP + 1 conformer layer; zero enc_state cold start) | 0 |
| 15 | `gemma4ua.cpp` | verified (GEMMA4UA) | 0 |
| 16 | `gemma4uv.cpp` | verified (GEMMA4UV, n_merge=1 synthetic dims) | 0 |
| 17 | `gemma4v.cpp` | verified (GEMMA4V) | 0 |
| 18 | `glm4v.cpp` | verified (GLM4V, GLM5V) | 0 |
| 19 | `granite-speech.cpp` | verified (GRANITE_SPEECH; 2 conformer layers + CTC branch + 1 QFormer block) | 0 |
| 20 | `granite4-vision.cpp` | verified (GRANITE4_VISION; WindowQFormer block + qf_proj tensors; anyres assembly not exercised) | 0 |
| 21 | `hunyuanvl.cpp` | verified (HUNYUANVL; finite+det) | 0 |
| 22 | `hy-v4.cpp` | verified (HY_V4_FLASH; finite+det) | 0 |
| 23 | `inkling2v.cpp` | verified (INKLING2V) | 0 |
| 24 | `internvl.cpp` | verified (INTERNVL) | 0 |
| 25 | `kimik25.cpp` | verified (KIMIK25; KIMIK31 not exercised) | 0 |
| 26 | `kimivl.cpp` | verified (KIMIVL) | 0 |
| 27 | `kokoro.cpp` | verified (KOKORO encode_kokoro TEXT/F0N/DEC + host prosody/har_source/ISTFT at hardcoded width 512; PCM finite + bitwise deterministic across fresh seeded gen states + nonzero; no exact PCM perturbation exists through host ISTFT) | 0 |
| 28 | `lfm3a-gen.cpp` | verified (LFM3A_GEN GEN_CODE all-known feedback + masked logits branch finite; +0.5 on out-embd table shifts feedback by +0.5*n_cb) | 0 |
| 29 | `lfm3a.cpp` | verified (LFM3A; conv downsampler + conv/attention layers; zero enc_state cold start) | 0 |
| 30 | `lfm3vl.cpp` | verified (LFM3VL; attention-layer ViT + projector MLP; conv2d hybrid layers not provisioned) | 0 |
| 31 | `ling3vl.cpp` | verified (LING3VL) | 0 |
| 32 | `llava.cpp` | verified (MLP, MLP_NORM) | 0 |
| 33 | `magevl.cpp` | verified (MAGEVL) | 0 |
| 34 | `meta4.cpp` | verified (META4) | 0 |
| 35 | `mimo-audio.cpp` | verified (MIMO_AUDIO) | 0 |
| 36 | `mimovl.cpp` | verified (MIMOVL) | 0 |
| 37 | `minicpmv.cpp` | verified (MINICPMV resampler; ViT-merger 4.6/4.7/OCR not exercised) | 0 |
| 38 | `minimax-m3.cpp` | verified (MINIMAX_M3) | 0 |
| 39 | `mobilenetv5.cpp` | verified (GEMMA3NV / MobileNetV5 stem) | 0 |
| 40 | `moshi.cpp` | verified (MOSHI_GEN GEN_CODE feedback via depformer reserve graphs; MOSHI encoder type not exercised; +0.5 on out-embd table shifts feedback by +0.5*n_q) | 0 |
| 41 | `muse-glimmer.cpp` | verified (MUSE_GLIMMER) | 0 |
| 42 | `muse-spark-audio.cpp` | verified (MUSE_SPARK_AUDIO; causal conv pyramid, 2 stages x 1 block; finite+deterministic pinned, terminal RMS post-norm) | 0 |
| 43 | `music3-gen.cpp` | verified (MINIMAX_MUSIC3_GEN GEN_CODE depth greedy, B=2 guidance rows; codes deterministic/in-range across fresh gen states; +0.5 on last codebook page shifts output by 0.5/sqrt(n_cb+1)) | 0 |
| 44 | `nemotron-omni.cpp` | verified (NEMOTRON_OMNI) | 0 |
| 45 | `nemotron-transcribe.cpp` | verified (NEMOTRON_TRANSCRIBE; ASR + speaker experts; fresh enc_state cold start, single window) | 0 |
| 46 | `nemotron-v2-vl.cpp` | verified (NEMOTRON_V2_VL) | 0 |
| 47 | `paddleocr.cpp` | verified (PADDLEOCR) | 0 |
| 48 | `parakeet.cpp` | verified (PARAKEET) | 0 |
| 49 | `pixtral.cpp` | verified (PIXTRAL, LIGHTONOCR) | 0 |
| 50 | `pockettts-gen.cpp` | verified (POCKETTTS_GEN GEN_CODE flow at temp=0; latent finite/deterministic across fresh gen states; x2 on gen_input_lin_w doubles output, latent unchanged) | 0 |
| 51 | `pockettts-seanet.cpp` | blocked: no standalone encode entry - dispatch never constructs fusion_mtmd_graph_pockettts_seanet (fusion_mtmd_graph.cpp has no such case) and its build() unconditionally aborts at fusion_mtmd_models.h:586 ("call encode()/decode() instead"); encoder direction synthetic-verified via POCKETTTS_SPKENC, decoder direction via POCKETTTS_GEN/MOSHI_GEN GEN_WAV reserve graphs | 0 |
| 52 | `pockettts-spkenc.cpp` | verified (POCKETTTS_SPKENC; SEANet 3 stages ratios 8/5/3 + 1 mimi transformer layer; fresh cold state) | 0 |
| 53 | `qwen2vl.cpp` | verified (QWEN2VL, QWEN25VL) | 0 |
| 54 | `qwen3a.cpp` | verified (QWEN3A) | 0 |
| 55 | `qwen3tts-gen.cpp` | verified (QWEN3TTS_GEN GEN_CODE; sampled codes deterministic across fresh seeded gen states + in-range; +0.5 on last codebook page shifts output by +0.5, codes unchanged) | 0 |
| 56 | `qwen3tts-spkenc.cpp` | verified (QWEN3TTS_SPKENC; SE-Res2Net 3 blocks + attentive stats pooling) | 0 |
| 57 | `qwen3vl.cpp` | verified (QWEN3VL) | 0 |
| 58 | `sensenova-u1.cpp` | verified (SENSENOVA_U1) | 0 |
| 59 | `siglip.cpp` | verified (GEMMA3, IDEFICS3, COHERE2V, JANUS_PRO, PHI4, LFM2, D1OMNI_V) | 0 |
| 60 | `snake-vae.cpp` | verified via YUE2_GEN GEN_WAV (build_snake_vae executed end-to-end; no standalone dispatch) | 0 |
| 61 | `soprano.cpp` | verified (SOPRANO GEN_WAV vocoder spectrum; finite/deterministic, magnitudes within builder clamp; +0.5 on log-mag bias scales spectrum by exp(0.5)) | 0 |
| 62 | `step3vl.cpp` | verified (STEP3VL) | 0 |
| 63 | `tiny-voca.cpp` | verified (TINY_VOCA LATENT_OUT; +0.5 on harm bias shifts harmonic rows only) | 0 |
| 64 | `vibevoice-asr.cpp` | verified (VIBEVOICE_ASR; dual ConvNeXt pyramids + connectors; 1 stage x 1 block per encoder; finite+deterministic pinned) | 0 |
| 65 | `voxcpm2-gen.cpp` | verified (VOXCPM2_GEN RES_INP text row via out_feats; finite/deterministic; +0.5 on fusion bias shifts residual rows only) | 0 |
| 66 | `voxcpm2-spkenc.cpp` | verified (VOXCPM2_SPKENC; AudioVAE encoder, 1 block x 3 residual units; finite+deterministic pinned) | 0 |
| 67 | `voxtral-rt.cpp` | verified (VOXTRAL_RT; fresh enc_state cold-start; streaming-window reuse not exercised) | 0 |
| 68 | `whisper-enc.cpp` | verified (VOXTRAL, ULTRAVOX, QWEN2A, MUSIC_FLAMINGO, HIGGS_AUDIO, MERALION, GLMA) | 0 |
| 69 | `yasa2.cpp` | verified (YASA2; one ConvNeXtV2 stage + block; multi-stage/downsample not exercised) | 0 |
| 70 | `youtuvl.cpp` | verified (YOUTUVL; full-attention; window-attention mode not exercised) | 0 |
| 71 | `yue2-gen.cpp` | verified via gen contract (YUE2_GEN LATENT_IN/OUT + GEN_WAV snake_vae; finite+deterministic) | 0 |
| 72 | `zonos3-gen.cpp` | verified (ZONOS3_GEN GEN_CODE feedback + no-codes logits softcap branch; +0.5 on out-embd table shifts feedback by +0.5*n_codebooks) | 0 |
| 73 | `zonos3-spkenc.cpp` | verified (ZONOS3_SPKENC; MECT-B2/ASTP over map tensors; 4 stages) | 0 |

Synthetic-verified: 72 files / 94 types. Blocked-by-name: 1 file.
Synthetic-verified: 61 files / 87 types. Blocked-by-name: 12 files.
Synthetic-verified: 61 files / 84 types. Blocked-by-name: 12 files.
Shape-verified (formula level, all 73 files' types where a formula
exists): 94 types (see next section).

## Wire-shape invariance (all projector types)

`n_output_tokens` is checked for every projector type that has an
upstream formula: **94 types**. The test recomputes the expected token
count independently per upstream category at standardized dims
(`nx=ny=128`, patch 16, merge 2, `image_size` 256, stack factor 2,
subsampling 2, audio fold 4 from patch sizes {2,2}, local group 2,
proj window/downsample 4/2, mimi downsample 1, MiniCPM-V query num 64,
no optional bookend tensors, no suffix rows) and compares against the
ported `fusion_mtmd_model::n_output_tokens`. Categories cover plain
patches, merge-square division, dynamic-resolution patching, DEEPSEEK
block layouts, whisper conv/stack/avgpool chains, audio fold/subsample
chains, fixed single-vector (speaker/gen) outputs, and the
GRANITE4-Vision query-window formula.

6 enum types have **no** upstream token-count formula (the upstream
switch falls through to its default abort for them, and the port
preserves that): GEMMA3NA, QWEN25O, KOKORO, SOPRANO, TINY_VOCA, and the
CHATTERBOX generation type. They are excluded from the shape check on
purpose — calling the function would abort the test process — and are
recorded here so the exclusion is explicit, not silent.

Projector name map: 99 entries round-trip string->type with no
duplicates; MLP_NORM stays string-less exactly as upstream; unknown
strings map to UNKNOWN. Additionally, a mechanical comparison run this
session over the pinned upstream tree vs the ported tree found the 99
name strings identical in order (99/99), matching the earlier port
evidence in `docs/fusion-mtmd-port.md`.

Note the boundary of this check: it verifies token-count *formulas* and
name-map *strings*. Graph execution coverage is the 44 synthetic-verified
types in the table above; the other types' graphs are not executed here.

## Optimization passes applied to the verification path

1. **Shared backend/scheduler**: one `fusion_mtmd_backends` serves all
   cases; the subcontext graph-signature cache reuses the reserved
   compute buffer for same-shape graphs. Observed: 0 unexpected
   reallocs across all 44 cases * 3 encodes.
2. **Tiny dims, single layer**: patch 16 / width 32 / 1 layer keeps every
   graph at 47-60 nodes and each encode at millisecond scale, instead of
   real widths (the numerics checks are width-independent).
3. **Cheap deterministic fill + pre-sized outputs**: one xorshift stream
   per tensor (O(n), no per-element RNG construction) and the output
   vector is pre-sized to `n_mmproj_embd * n_tokens` before encode, which
   is the subcontext contract for copying embeddings out (an empty
   output vector would silently skip the copy).
4. **Generic provisioning + env-filtered bisection** (final wave): the
   expanded cases share `provision_layer` / `provision_layer_qkv` /
   `provision_whisper_base` / `provision_patch_pos` helpers and one
   `run_case_tail` (token check + 2 deterministic encodes + perturbation),
   so a new type is ~15 lines of tensor declarations.
   `FUSION_MTMD_VERIFY_ONLY=<substring>` runs a single case during
   development (builder asserts abort the process; full runs stay the
   gate).
5. **Shared synthetic-file writer**: `tests/fusion_mtmd_synth_files.h`
   builds the tiny text GGUF, tiny MLP mmproj, tiny VOXTRAL mmproj, BMP
   and WAV once, reused by the CLI smoke and media smoke tests instead
   of three divergent copies of GGUF-writing code.

(The library-level passes from the original port — unity batching of the
73 projector TUs, single-TU vendored decoders, up-front batch reserve —
are unchanged; see `docs/fusion-mtmd-port.md`.)

## GAP-L4-TEXT-01: filled for the landed scope (wave 2, `slice/text-glue`)

The assessment below was made at `3d4b53d`, when the executor lacked
attention/rope execution and the vocab had no GGUF loader. Both landed
since: the executor runs attention/rope/SSM ops
(`src/model/arch_executor.cpp`), vocab sessions load GGUF metadata
(`src/tokenizer/vocab.cpp`, `quant::Vocab::from_metadata`), and the
FusionContext seam path is proven (`tests/test_fusion_context_path.cpp`).
`src/fusion_mtmd/fusion_mtmd_text_glue.cpp` now implements the contract:

- **Load**: tensor-core GGUF reader -> `FusionFileManifest` for the arch
  factory (20 implemented architectures) + `MetadataCapture` for
  `quant::Vocab` + dequantized F32/I32 payloads (shared
  `quant/wire_dequant.h`). `init_from_user` takes a
  `gguf_context` and fills tensors through the caller callback (with a
  synthesized zero `token_embd.weight` when the synthetic context omits
  it, matching the callback neutral-fill convention). Other architectures,
  missing files, and files with removed/unknown wire tensor types fail
  cleanly (null).
- **Process**: per sequence the full position history is replayed through
  the recorded arch graph on `quant::FusionExecutor` (replay stands in for
  the KV cache the landed graph IR does not have; builders record
  single-ubatch attention). Builders are recorded with the new
  `cparams.inp_embd` mode, so token rows are gathered from the embedding
  matrix in the glue and embedding rows pass through — mixed token+embd
  batches run in one graph, bit-identical to the token-gather path for
  token positions. The last logits row feeds `fusion_context_set_logits`.
  Executor gained an optional embeddings output (same run, no second
  pass) and a per-graph causal override (`cparams.causal_attn`) so
  `fusion_mtmd_text_set_causal_attn` does not mutate shared model state.
- **Memory/state**: sequence histories back `seq_rm` / `seq_pos_max` /
  state get/set (documented host-endian scratch format).

Proof (`tests/test_fusion_mtmd_text_glue.cpp`, exe `fusion_mtmd_text_glue`,
310 checks): synthetic tiny qwen3 GGUF built in-test (1 layer, F32
payloads, SPM vocab incl. byte tokens) -> load + vocab queries +
tokenize/token_to_piece sizing protocols -> finite logits/embeddings,
bitwise-deterministic repeat, incremental decode == batched decode,
perturbation propagation (changed embedding row moves logits; `output.weight`
x2 doubles logits), multi-row embedding batches, mixed token+embd batch,
state round-trip, embeddings-disabled gating, `init_from_user` parity with
the file path, and clean-failure edges.

Quantized tensor files now load: dequantize-on-load landed via the
shared `quant/wire_dequant.h` decoder (every live wire type;
`tests/test_fusion_mtmd_text_glue.cpp` proves Q3_K/Q4_K/Q5_K/Q6_K/Q8_K
tiny models bitwise-equal to their F32 references, and cross-checks
every block type against the pinned tensor-core kernels). Real
publisher-weight files remain unverified on this host (no weights).

Still **not** claimed (named limits, all clean-failing):
- M-RoPE section positions beyond `pos[0]` (builders record
  single-section rope; `rope_type` never reports M-RoPE for landed archs).
- recurrent/SSM arch graphs beyond what the executor accepts, and
  `init_from_user` contexts whose required tensors cannot be completed
  from the manifest (partial owned-text contexts fail cleanly).
- KV-cache efficiency: replay is O(n^2) per sequence by design here.

Downstream re-check (this wave): `fusion-tts --synthetic` passes;
`fusion-tts -m <tiny.gguf>` now gets past text load/context and fails at
the missing mmproj (exit 1) — glue-fixed vs weights-missing are distinct;
a missing backbone still exits 2 at load. `fusion_mtmd_cli` with a
missing mmproj still fails honestly at projector load (exit 1).

## `fusion_mtmd_cli` generation loop + audio/video media paths (final wave)

`fusion_mtmd_cli` (`src/fusion_mtmd/fusion_mtmd_cli.cpp`) no longer exits
2 after loading. The implemented flow is: decode `--image`/`--audio`
files to bitmaps through `fusion_mtmd_helper_bitmap_init_from_file`
(stb_image / miniaudio), stream `--video` through the lazy helper video
decoder (`fusion_mtmd_bitmap_init_lazy` over
`fusion_mtmd_helper_video_read_next`), tokenize prompt+media
(`fusion_mtmd_tokenize` when the prompt carries matching media markers,
else `fusion_mtmd_tokenize_from_parts` with the prompt text first),
eval via `fusion_mtmd_helper_eval_chunks` (projector encode -> embedding
decode on the text context), then greedy-generate: argmax over the last
logits row, print the piece to stdout, feed the token back at the next
position until EOS or `-n` tokens. Failures stay clean and named
(tokenize/encode/decode errors exit 1; text load failure exits 2).

Proof (`tests/test_fusion_mtmd_cli_smoke.cpp`, exe `fusion_mtmd_cli_smoke`,
26 checks, SYNTHETIC weights only): builds a tiny text GGUF + tiny MLP
mmproj (output width 16, matching the text model) + 64x64 BMP in-test,
proves the in-process public path (bitmap -> tokenize -> encode x2
finite+deterministic -> `helper_eval_chunks` -> finite greedy logits),
then runs the real `fusion_mtmd_cli` binary twice as a subprocess
(`-m <text> --mmproj <mmproj> --image <bmp> -p hello -n 4`): both exit 0
with byte-identical stdout (4 generated tokens on fixed synthetic
weights). No real weights are involved or claimed.

Media paths (`tests/test_fusion_mtmd_media.cpp`, extended in this wave):
WAV (1 s, 16 kHz) -> helper bitmap through a synthetic VOXTRAL-audio
mmproj context -> tokenize (in-library mel preprocessing) -> audio
chunk encode: finite + bitwise deterministic (750 tokens for the 30 s
padded chunk). Video frames: two mergeable `is_video` frame bitmaps ->
tokenize -> per-chunk encode, finite + deterministic; plus the honest
gate that `fusion_mtmd_helper_video_init` on a missing file returns
nullptr cleanly (ffmpeg presence is probed at runtime, never faked).
Dependency note: quantized tensor files still fail cleanly at text load
(dequantize-on-load is owned by the parallel `slice/dequant-load` wave;
this wave consumes the F32 path and does not duplicate dequant formulas).

## What real-mmproj verification still needs (exact)

Everything below is operator-supplied, outside the repo, never committed:

1. **A matched pair of GGUF files from the model publisher**: the text
   model and its mmproj (projector) file. Headers/shapes are read from
   the mmproj's own `clip.*` metadata at load (`clip.projector_type` or
   `clip.vision/audio.projector_type`, `clip.<arch>.embedding_length`,
   `...feed_forward_length`, `...block_count`, `...attention.head_count`,
   `clip.vision.patch_size`, `clip.vision.projector.scale_factor`, audio
   `clip.audio.*` keys, etc.), and tensors are bound by the `TN_*` wire
   names — so the file must be a genuine publisher mmproj, not a renamed
   text checkpoint. The text model's vocab/embedding width must match
   the projector's output width (`n_mmproj_embd`).
2. **A drop location outside the repo**, e.g. `C:\weights\<model>\`
   containing both files. Weights are never copied into the worktree.
3. **A loadable text backbone**: the glue is real (above) and
   quantized publisher checkpoints now dequantize on load through the
   shared wire decoder; a real file still needs verification against
   operator weights (synthetic-only proof so far), which is the
   remaining text-side step for real files.

The harness already has the env-gated probe for step 2/3:
`FUSION_MTMD_TEST_MMPROJ=<mmproj path>` and
`FUSION_MTMD_TEST_TEXT_MODEL=<text model path>`. With dummy paths it
reports the load failure honestly and `REAL_WEIGHT_VERIFIED=0`; with real
loadable files the probe performs `fusion_mtmd_init_from_file` plus
support/sample-rate queries. The remaining step after that is
encode-level golden comparison: tokenize a fixed synthetic bitmap
through the public API, encode it, and compare embeddings against
reference values produced by the pinned upstream build from the same
file+input (stored outside the repo, or in test data with provenance).
That golden step is **not** implemented yet and is not claimed.

Per executed-synthetic type, the real file needed is the corresponding
publisher mmproj for that projector type (MLP llava, GEMMA3 SigLIP,
QWEN2VL merger, VOXTRAL audio, etc. — see the per-file table), each
paired with its matching text checkpoint. Shapes need no separate
specification: they come from the files' own `clip.*` keys at load
time, and the loader rejects mismatches. None of the 44 synthetic
passes upgrades any row to real-verified: `REAL_WEIGHT_VERIFIED=0`
until a matched real pair is dropped outside the repo and the
env-gated probe (plus a golden encode comparison) actually runs.

## How to run (this host, -j1)

```
cmake -S <wt> -B <build> -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_SHARED_LIBS=OFF -DQUANT_TENSOR_CORE=ON \
      -DQUANT_TENSOR_BUILD_TESTS=OFF -DQUANT_TENSOR_BUILD_EXAMPLES=OFF \
      -DQUANT_BUILD_ADAPTERS=ON -DQUANT_FUSION_MTMD=ON
cmake --build <build> --target fusion_mtmd_runtime_verify fusion_mtmd_text_glue fusion_mtmd_media_smoke fusion_mtmd_cli_smoke fusion_mtmd_cli -j1
ctest --test-dir <build> -C Release -R fusion_mtmd --output-on-failure
```

Last run (wave 2): `fusion_mtmd_media_smoke`, `fusion_mtmd_runtime_verify`
(59 checks) and `fusion_mtmd_text_glue` (115 checks) pass (3/3), plus
`test_arch_executor` / `test_arch_models` regressions for the shared
executor/graph changes. No grammar tests were run.

Dequantize-on-load run (slice/dequant-load): `fusion_mtmd_text_glue`
(310 checks, incl. Q3_K/Q4_K/Q5_K/Q6_K/Q8_K bitwise-vs-F32-reference and
init_from_user quantized parity, plus the shared-decoder cross-check
against the pinned tensor-core kernels) and
`fusion_mtmd_runtime_verify` (59 checks) pass; server
`model_server_gguf_generation_smoke.py` passes incl. the new Q4_K
greedy `/completion` variant. No grammar tests were run.

Last run (final wave, `slice/mtmd-complete`): `fusion_mtmd_media_smoke`,
`fusion_mtmd_runtime_verify` (774 checks, `SYNTHETIC_VERIFIED=94 SHAPE_TYPES=94 NAME_MAP=99 REAL_WEIGHT_VERIFIED=0`, `QUANT_ROUNDTRIP=3`, `QUANT_LOAD=4`),
`fusion_mtmd_text_glue` (115 checks) and `fusion_mtmd_cli_smoke`
(26 checks) pass (4/4). No grammar tests were run, and
`test_fusion_seams` was not run (per wave rules).

Last run (mtmd-47, `slice/mtmd-47`): `fusion_mtmd_runtime_verify`
(458 checks, `SYNTHETIC_VERIFIED=56 SHAPE_TYPES=94 NAME_MAP=99
REAL_WEIGHT_VERIFIED=0`); full `fusion_mtmd*` CTest set to re-run
3x per mtmd-47 gate. No grammar tests were run, and `test_fusion_seams`
was not run (per wave rules). `REAL_WEIGHT_VERIFIED=0`.

## File-level `.quant` loader proof disposition (quant-first batches 1-4 + mtmd-fix batches A-C)

Loader-path cases (`fusion_mtmd_model_load` on real `.quant` files,
bitwise vs GGUF twins; types already counted in-memory, never
double-counted): MLP, MLP_NORM, GEMMA3, QWEN2VL, JANUS_PRO, COHERE2V,
PHI4, IDEFICS3, INTERNVL, NEMOTRON_V2_VL, META4, LFM2, D1OMNI_V,
KIMIVL, PADDLEOCR, KIMIK25, KIMIK31, DOTS_OCR, DOTS3NOTE_V, MINICPMV,
MINICPMV4_6, DEEPSEEKOCR, GRANITE4_VISION (23 types), plus Pass H
file-load cases VOXCPM2_GEN, KOKORO, MUSIC3_GEN, CHATTERBOX_GEN,
QWEN2A, VIBEVOICE_ASR, SOPRANO, TINY_VOCA, YUE2_GEN (QUANTLOAD_*),
and the full whisper family VOXTRAL, ULTRAVOX, MUSIC_FLAMINGO,
HIGGS_AUDIO, MERALION, GLMA, QWEN3A, VOXTRAL_RT, MIMO_AUDIO,
plus gen talkers FISH_S2_GEN, DRAMA3_GEN, LFM3A_GEN, QWEN3TTS_GEN,
POCKETTTS_GEN, MOSHI_GEN, ZONOS3_GEN, plus streaming encoders
LFM3A, NEMOTRON_TRANSCRIBE, MOSHI, PIXTRAL, LIGHTONOCR, plus all six
speaker encoders POCKETTTS_SPKENC, QWEN3TTS_SPKENC, VOXCPM2_SPKENC,
FISH_S2_SPKENC, CHATTERBOX_SPKENC, ZONOS3_SPKENC, plus bespoke vision
QWEN25VL, QWEN3VL, GLM4V, GLM5V, LING3VL, EXAONE4_5, MAGEVL,
SENSENOVA_U1, STEP3VL, INKLING2V, plus mtmd-fix batches A-C:
GEMMA4V, GEMMA4UV, COGVLM, HUNYUANVL, DEEPSEEK4V, DEEPSEEK41V,
HY_V4_FLASH, MUSE_GLIMMER, YOUTUVL, LFM3VL, MIMOVL, MINIMAX_M3,
GEMMA3NV, YASA2, NEMOTRON_OMNI, MINICPMV4_7, MINICPM_OCR_1_0,
CONFORMER (LFM2A), PARAKEET, GEMMA4A, GEMMA4UA, GRANITE_SPEECH,
DOTS3NOTE_A, MUSE_SPARK_AUDIO, DEEPSEEKOCR2, LDP, LDPV2, GLM_EDGE,
D1OMNI_A (QUANTLOAD types total 75; QUANT_ROUNDTRIP=3 separate;
SYNTHETIC_VERIFIED=98 of 100 enum types).
Loud-fail asserts (named): F16 + BF16 non-F32 tensors; tiny-voca,
yue2 (NAR) and voxcpm2 (residual-LM) owned-text sections.

Remaining harness types without a file-level proof, by exact blocker:

- Gen-contract talkers without file-load cases: none. All 11
  gen-contract talkers (VOXCPM2_GEN, KOKORO, MUSIC3_GEN,
  CHATTERBOX_GEN, FISH_S2_GEN, DRAMA3_GEN, LFM3A_GEN, QWEN3TTS_GEN,
  POCKETTTS_GEN, MOSHI_GEN, ZONOS3_GEN) are file-load proven by
  QUANTLOAD cases above (owned-text sections asserted loud in
  QUANT_LOUD_FAIL). POCKETTTS here is the flow talker only;
  the pockettts-seanet builder remains proven-blocked by name.
- Streaming-state encoders without file-load cases: none.
  NEMOTRON_TRANSCRIBE, MOSHI and LFM3A are proven by QUANTLOAD cases
  with fresh enc_state per encode (VOXTRAL_RT likewise).
- Bespoke per-family file provisioning not yet written (loader path
  shared; missing piece named): QWEN3A/DOTS3NOTE_A (conv-stem KV sets),
  GEMMA4V/GEMMA4UV (patch-norm stacks), DEEPSEEK4V/DEEPSEEK41V
  (sentinel rows), HY_V4_FLASH (newline rows), KIMIK25-class done,
  MINIMAX_M3 (merger fc1/fc2 + rope theta KV), MUSE_GLIMMER
  (sparse_factor KV + perm inputs are subcontext-side),
  YOUTUVL (wa_layer_indexes KV), LFM3VL (conv-layer tensors in
  addition to attention layers), MIMOVL (wa_pattern_mode KV +
  attn_sinks), GEMMA3NV (MobileNetV5 block arrays), YASA2
  (ConvNeXt stage arrays), MINICPMV4_7/MINICPM_OCR_1_0 (ViT-merger
  tensors at n_merge=4 + insert_layer_id), DEEPSEEKOCR2 (768px
  query tensors), COGVLM (gate/h-to-4h head), audio:
  CONFORMER/PARAKEET (pre-encode conv arrays),
  GEMMA4A (SSCP streaming conformer), GRANITE_SPEECH (qformer
  cross-attn), GEMMA4UA (unified embedder), MUSE_SPARK_AUDIO /
  VIBEVOICE_ASR / MIMO_AUDIO (audio-pyramid hparams arrays;
  loader section exists, file provisioning unwritten),
  speaker encoders FISH_S2_SPKENC/CHATTERBOX_SPKENC/ZONOS3_SPKENC
  (codec/CAMPPlus/MECT tensor maps; QWEN3TTS/POCKETTTS/VOXCPM2
  spkenc proven in-memory only).
  cross-attn), GEMMA4UA (unified embedder), MUSE_SPARK_AUDIO
  (audio-pyramid hparams arrays; loader section exists, file
  provisioning unwritten).
- Speaker encoders without file-load cases: none. All six
  (POCKETTTS/QWEN3TTS/VOXCPM2/FISH_S2/CHATTERBOX/ZONOS3 SPKENC)
  are file-load proven by QUANTLOAD cases above.
Remaining without a file-level proof, by exact blocker:

- Gen-contract talkers: none. All 11 gen-contract talkers
  (VOXCPM2_GEN, KOKORO, MUSIC3_GEN, CHATTERBOX_GEN, FISH_S2_GEN,
  DRAMA3_GEN, LFM3A_GEN, QWEN3TTS_GEN, POCKETTTS_GEN, MOSHI_GEN,
  ZONOS3_GEN) are file-load proven by QUANTLOAD cases above
  (owned-text sections asserted loud in QUANT_LOUD_FAIL).
  POCKETTTS here is the flow talker only; the pockettts-seanet
  builder remains proven-blocked by name (below).
- Streaming-state encoders: none. NEMOTRON_TRANSCRIBE, MOSHI and
  LFM3A are proven by QUANTLOAD cases with fresh enc_state per
  encode (VOXTRAL_RT likewise).
- Bespoke per-family file provisioning: none outstanding. Every
  formerly-listed family (QWEN3A/DOTS3NOTE_A conv stems,
  GEMMA4V/GEMMA4UV patch-norm stacks, DEEPSEEK4V/41V sentinel rows,
  HY_V4_FLASH newline rows, MINIMAX_M3 merger, MUSE_GLIMMER,
  YOUTUVL, LFM3VL, MIMOVL, GEMMA3NV MobileNetV5 arrays, YASA2,
  MINICPMV4_7/MINICPM_OCR_1_0 ViT merger, DEEPSEEKOCR2 query
  tensors, COGVLM gate head, CONFORMER/PARAKEET pre-encode convs,
  GEMMA4A SSCP, GRANITE_SPEECH qformer, GEMMA4UA, MUSE_SPARK_AUDIO
  pyramid arrays) is proven by the mtmd-fix batch A-C cases above.
- Speaker encoders: none. All six (POCKETTTS/QWEN3TTS/VOXCPM2/
  FISH_S2/CHATTERBOX/ZONOS3 SPKENC) are file-load proven.
- Never-executed enum types (2, excluded from SYNTHETIC_VERIFIED):
  GEMMA3NA (`gemma3na`) and QWEN25O (`qwen2.5o`) have no graph
  builder and no upstream token-count formula (the upstream switch
  falls through to its default abort for both; the port preserves
  that, and the loader rewrites QWEN25O to QWEN25VL/QWEN2A by
  modality before dispatch). They cannot be file-load proven
  because no graph executes for them; calling `n_output_tokens`
  on either aborts the process, so the harness excludes them by
  design (documented in the wire-shape section).
- `pockettts-seanet.cpp` (1 file, proven-blocked): no standalone
  encode entry. Dispatch never constructs
  `fusion_mtmd_graph_pockettts_seanet` (`fusion_mtmd_graph.cpp`
  has no such case) and its `build()` unconditionally aborts at
  `fusion_mtmd_models.h:586` ("call encode()/decode() instead").
  Encoder direction is synthetic-verified via POCKETTTS_SPKENC;
  decoder direction via POCKETTTS_GEN/MOSHI_GEN GEN_WAV reserve
  graphs. No new entry surface exists in tree.
