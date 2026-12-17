# Proven-Blocked Register — exact-to-exact

Date: 2026-12-08. Branch tip at census time: `530f0c2` (+ quality dedupe pending).
This document is the complete, exact-to-exact list of everything that could
**not** be implemented in this wave, with evidence. Nothing here is silently
dropped: every row names the blocker, the evidence file:line (or the search
that came up empty), and the loud-failure surface in shipped code.

## 1. Checkpoint-format adapters (input-side; `third_party/quant-format-adapters/`)

These formats are **input-side adapters**, not Fusion formats. On failure the
converter rejects loudly by name (never guessed values).

| Format | What it is | Why blocked (evidence) | Loud surface |
|---|---|---|---|
| **EXL2** | ExLlamaV3 2-bit trellis-packed checkpoint quant | `.ref/exllamav3` provides no complete scalar CPU reader/spec for trellis packing, codebooks and scales sufficient for exact clean-room decode. | Converter recognizes EXL2 in `quantization_config` and fails loudly by name (`docs/hf-quant-adapters.md`). |
| **EXL3** | ExLlamaV3 3-bit quant | Decode exists only as CUDA tensor-core fragment kernels (`reconstruct.cu`, `exl3_dq.cuh`) with embedded codebooks/layout — no scalar CPU spec. | `.trellis` tensors detected and rejected loudly by name. |
| **QTIP** | QuIP# trellis/lattice quant | Pinned references contain no codec spec for tensor layout, codebook or inverse transform. | Converter recognizes QTIP names, fails loudly by name. |
| **AWQ `gemv`** (submode) | AWQ GEMV kernel layout variant | No packed `gemv` layout spec found in pinned references (only `gemm` implemented). | Named loud rejection. |
| **bitsandbytes 8-bit** (submode) | BNB 8-bit optimizer/weight quant | No implemented 8-bit adapter; no spec proof claimed in this slice. | Named loud rejection. |

Implemented (for contrast, all with exact synthetic tests): GPTQ 2/3/4/8-bit,
AWQ `gemm` 2/3/4-bit, bitsandbytes NF4 + FP4 (incl. double-quant), FP8 E4M3FN /
E5M2 in all 5 scale modes. New native formats: **0**. New GGUF wire codes: **0**.

## 2. MTMD projector files blocked-by-name (27 of 73)

Synthetic-verified: 46 files / 69 types. Real-weight verified: **0** (no mmproj
files on this host; env-gated probe stays off). Blocked rows (exact missing
surface; per-file table in `docs/mtmd-runtime-verification.md`):

- **Gen-state builders** needing `params->gen_process/codes/feats` + `gen_*`
  tensors: `chatterbox-gen`, `drama3-gen`, `fish-s2-gen`, `lfm3a-gen`,
  `music3-gen`, `pockettts-gen`, `qwen3tts-gen`, `voxcpm2-gen`, `yue2-gen`,
  `zonos3-gen` (codebooks+codes).
- **Speaker/codec bespoke sets** not provisioned: `chatterbox-spkenc`,
  `fish-s2-spkenc`, `pockettts-seanet`, `pockettts-spkenc`, `qwen3tts-spkenc`,
  `snake-vae` (helper, no standalone dispatch).
- **TTS/vocoder io**: `kokoro` (`params->kokoro`), `soprano`
  (`params->feats` + `projection_dim`), `tiny-voca` (gen_process/feats),
  `moshi` (`mm_a_code_embd` + gen).
- **Vision/audio encoders not yet provisioned**: `gemma4a` (streaming KV-state
  conformer), `granite-speech` (conformer+qformer), `lfm3a`, `nemotron-transcribe`
  (`enc_state` + speaker), `dots3note` (audio pyramid-MoE; attempted, produced
  all-NaN, removed honestly).

## 3. HF audio/seq2seq families — `F` (formula-only, 22) and `X` (blocked-op, 17)

Registry: 54 families (GAP-AUDIO 36 + GAP-SEQ2SEQ 18). `V`/`E` verified this
wave; the rows below remain. Full per-family table: `docs/hf-audio-seq2seq.md`.

- **`F` (22): wire provisioning only** — AST patch/cls layout, Canary FastConformer
  8x subsampling, granite_speech(5/+) Shaw-RPE + QFormer, HuBERT/WavLM/UniSpeech/
  SEW wav2vec frontends (CNN conv1d stride + group-norm provisioning), wav2vec2
  family + host CTC/LM, PE audio/video, speech_to_text / encoder_decoder
  frontends, kyutai Mimi/Depformer, pocket_tts SEANet. Builder + formula verified;
  tensor provisioning + per-family wire registration pending.
- **`X` (17): exact missing op/step** — RVQ nearest-codebook lookup (encodec,
  higgs tokenizer, musicgen/melody + delay-pattern/chroma, bark, wavtokenizer),
  attention-logit softcap + sliding window (t5gemma/2), block-sparse attention
  (bigbird_pegasus), Longformer local+global routing (led, longt5), ProphetNet
  ngram head, FastSpeech2 length regulator + variance adaptor, HiFiGAN
  conv-transpose vocoders (speecht5, vits flow), FastConformer/AF3 subsampling,
  gradium phoneme TTS decoder.

## 4. Architectures pending (84) — hard gates named

Implemented 73 / pending 84 / excluded 27 / no-impl 1 / sentinel 1 (=186).
Pending clusters (named, not silent):

- **Sequential (gate-less) MoE**: NemotronH/HMoe — `build_moe_ffn`/`ensure_node`
  and executor `kMulMatId` require gate tensors; needs graph+executor seq-MoE support.
- **New gating op**: `SQRT_SOFTPLUS` (wire 4) has no Fusion IR op; fails loudly at load.
- **MLA/KDA hybrids**: Bailingmoe3, Deepseek2+, Qwen3next, KimiLinear, Zaya1,
  CloverMoe remain pending.
- **SWA families** in w4b territory (Cohere2moe, ExaoneMoe, Lfm3, Laguna).
- w4a deferred named: Apertus (xIELU op wiring), Plamo2 (hybrid Mamba),
  Minicpm3 (MLA LoRA), Nanbeige (looped weights), Spark2-5 (attention gate),
  Talkie (embedding-skip), Deci (per-layer arrays/free layers),
  Gemma3n/vision variants.
- Cohere2 *builder* absent (converter half for untied lm_head present via
  command-r; builder N/A-DIVERGED in the 65-commit sweep).

## 5. Source markers tracked-loud (118)

142 bare markers at HEAD census -> **0 bare** after the marker wave:
17 implemented (code+test), 7 removed-justified, **118 tracked** as
`NOT-IMPLEMENTED-TRACKED[E-###]` with census rows in `docs/engine-todo-census.md`
(140 `B-###` rows). Tracked means recorded and loud, **not** implemented.
Known limits: live-model `t_max_prompt_ms` timeout unverified (no model assets;
schema+wiring tested), non-ASCII case-fold parity (ASCII only), grapheme-cluster
slicing (codepoint by design).

## 6. Runtime / execution bounds (proven, documented in code)

- **Speculative decoding**: core engine entry points intentionally not
  implemented (`fusion_speculative.h:7-11`, `DEFERRED-CORE` in
  `fusion_speculative.cpp:9-11`); shim returns `false`; server fails loudly if a
  spec context exists; `can_seq_rm` stays honest `NO`. State prerequisites
  (per-seq snapshots) are proven; the engine itself is the missing piece.
- **Slot state save/load files**: in-memory get/set is real; file persistence
  reports unsupported by name.
- **ENCODE** op: `missing op: encode graph` (runtime-blockers doc).
- **Graph-backend temp-ext**: no graph op exists in the seam; CPU leaf verified,
  graph variant is a proven bound by source reading (documented divergences).
- **Default-seed value**: intentionally non-reproducible (matches upstream
  `get_rng_seed` source); fixed-seed replay verified, default value not numeric.
- **Real-GGUF infill**: synthetic pinned-vocab verified; no real checkpoint run.

## 7. llama.cpp 65-commit sweep — N/A buckets (38 of 65)

Implemented 26 + already-present 1. N/A with evidence (full table:
`docs/llama-latest-verdicts-7c02357a.md`):

- **UI (9)**: upstream web-UI commits; Fusion ships no frontend (`model_ui_stub`).
- **Hardware-only (19)**: 10 Metal commits (Windows host, no Metal), CUDA
  inkling2/GDN/sparse-FA/id=-1 (no GPU, no nvcc), Vulkan scalar IQ4_NL MMQ
  (already covered via cm1 pipelines) and FA split_k (diverged shader variant),
  Hexagon mixed-quants (no toolchain).
- **Diverged (7)**: grovemoe adjugate (converter spec only, no builder),
  moe-cache pinning x2 (no moe-cache impl), qwen3-coder parser (absent),
  SYCL XMX-compat (present in different structure), MSVC mtmd test (no equivalent).
- **Scope (5)**: Docker `tools.sh`, SYCL example scripts, HRX dev-doc, docs typo.

## 8. Wave-gated (operator last-phase — excluded from completion by order)

1. Real mmproj/text weights (`REAL_WEIGHT_VERIFIED=0`) — needs operator files.
2. Backend hardware/SDK verification (CUDA/HIP/oneAPI/Metal/OpenCL/Dawn/BLAS/
   CANN/ZenDNN/zDNN/ET/Hexagon/HRX/OpenVINO/libdrm/MUSA/libtpu/Neuron) — no SDKs on host.
3. Grammar test execution — operator ban; runner ready, needs
   `-Execute -AcknowledgeBanLifted`.
4. Push/PR — needs explicit operator order; `*.py` excluded on push.
5. Rebase onto `origin/main` — in progress at time of writing (see Turn 82).

## 9. Telemetry

`Gate: RED` on superproject telemetry remains honest: `staircheck.py` is
`NOT_VERIFIED / NO_DATA` (no real measured PPL artifact; D-64). Not faked green.

---

*Evidence: agent reports linked above; every blocked row fails loudly by name
in shipped code. Nothing in this register is claimed implemented.*
