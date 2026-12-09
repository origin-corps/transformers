# FINAL WAVE hf-audio — HF audio (GAP-AUDIO 36) + seq2seq (GAP-SEQ2SEQ 18)

Slice `slice/hf-audio`, base `080aa72`. Synthetic-verified additions only; no
real checkpoint is loaded, no wire format is changed, no projector type is
registered. The inventory rows classified `GAP-AUDIO` / `GAP-SEQ2SEQ` in
`docs/hf-transformers-inventory.md` are reclassified per family below against
what this tree actually contains (**live code wins over inventory**).

Status values:
- `VERIFIED_GENERIC_BUILDER` — this slice's real graph builder was executed
  synthetically (seeded fill, tiny dims, 2 layers) with output **finite**,
  **bitwise deterministic**, shape checks, and **perturbation** checks
  (input sensitivity + score-bias injection); per-family HF configuration
  mapping (norm kind / activation / relative-position source) is noted but
  checkpoint-specific wire provisioning is not claimed.
- `VERIFIED_EXISTING_GRAPH` — an already-landed graph builder for the family's
  projector head + shared trunk was executed synthetically by
  `fusion_mtmd_runtime_verify` (incl. `check_case_common`:
  finite + bitwise-deterministic + perturbation + shape; which trunk and what
  remains uncovered is noted in the "evidence / blocker" column).
- `FORMULA_NAME_ONLY` — token-shape formula + HF tensor-name mapping is in
  place and unit-tested; the graph trunk or wire provisioning named in the
  blocker column is still missing.
- `BLOCKED_OP` — proven blocker: the exact missing tensor op (or bounded
  extension) named in the blocker column; implementing it would change
  shared executor territory ("executor-gaps") or is unbounded; flagged to
  integrator. Nothing is silently dropped.

## What was implemented (this slice)

New bounded module `src/fusion_mtmd/fusion_mtmd_hf_audio_seq2seq.{h,cpp}`:

1. **Family registry** — every GAP-AUDIO (36) + GAP-SEQ2SEQ (18) HF dir with
   category, covering graph path, status, exact blocker. Counts pinned in
   tests (54 rows; per-status split printed by the test).
2. **Token-shape formulas** (pure, unit-tested incl. invalid inputs):
   - `fusion_mtmd_hf_conv1d_out_len(in, k, stride, pad)` = floor((in+2p-k)/s)+1;
   - `fusion_mtmd_hf_whisper_tokens(n_mel_frames)` = `(n + 1) / 2`
     (whisper-enc.cpp `conv_1d_ph(...,2,1)`, kernel 3, pad 1, stride 2);
   - `fusion_mtmd_hf_wav2vec2_frames(n_samples)` — HF Wav2Vec2 7 conv layers
     kernel [10,3,3,3,3,2,2], stride [5,2,2,2,2,2,2], pad 0 (same shape as
     HuBERT/WavLM/SEW/UniSpeech feature extractor); 16000 samples -> 49
     frames, 160000 -> 499 (independently checked);
   - `fusion_mtmd_hf_conformer_tokens(n_frames)` = `n_frames / 2`
     (conformer.cpp `n_pos`);
   - `fusion_mtmd_hf_ast_tokens(n_mel, n_frames, patch)` — AST patch grid,
     `(n_mel/patch)*(n_frames/patch)`, `cls`/distill token counted separately
     by the checkpoint, not in this formula;
   - `fusion_mtmd_hf_seq2seq_{src,tgt}_tokens` passthrough.
3. **HF name -> role map** `fusion_mtmd_hf_tensor_role` (case-insensitive):
   embed tokens / shared / `lm_head`, learned + absolute pos embd, T5
   `block.*.layer.*.{SelfAttention,EncDecAttention,DenseReluDense}`,
   BART `layers.*.{self_attn,encoder_attn,fc1,fc2}`, `q/k/v/o_proj`,
   `out_proj`, `wi_0`/`wi_1`(gated) + `wo`, `relative_attention_bias`, norms.
   Canonical outputs e.g. `encoder.layer.self_attn.q`,
   `decoder.layer.cross_attn.k`, `decoder.layer.ffn.up`, `relative_bias`.
4. **Generic seq2seq graph builder** (existing tensor ops only; no new op):
   - `fusion_mtmd_hf_build_attention(q_in, kv_in)` — Q from `q_in`,
     K/V from `kv_in` (`n_q != n_kv` is cross-attention); optional additive
     `score_bias`/mask tensor passed to `quant_tensor_soft_max_ext`
     (layout `[n_kv, n_q, n_head]`, broadcast per tensor-core rules; relative
     position bias / causal mask / padding mask are caller-owned);
     `mask == nullptr` = bidirectional. Scale `1/sqrt(d_head)`.
   - `fusion_mtmd_hf_build_encoder_layer` / `..._stack` — self-attention +
     FFN; `LN_POST` (BART/mBART/PLBart...), `LN_PRE` (Pegasus...),
     `RMS_PRE` (T5/mT5/uMT5/ByT5...); FFN ReLU / GELU-ERF / SiLU + optional
     gating (`gate_w`); optional `pos_embd` add; optional final norm.
   - `fusion_mtmd_hf_build_decoder_layer` / `..._stack` — masked (causal
     mask passed in `score_bias`) self-attention, then cross-attention to
     encoder output, then FFN; same norm kinds; `pos_embd` add; final norm.
   - Bias-free and bias variants both; MHA (n_head == n_head_kv; GQA is a
     caller-side K/V repeat, no op needed) — see blocked notes per family.
   - Optional per-head Q/K RMSNorm (`q_norm_w`/`k_norm_w`, Gemma style) and
     attention-logit softcap (`cfg.softcap`: `cap * tanh(scale*scores/cap)`
     before softmax, existing `tanh`/`scale` ops) — executed in case E.
6. **Wire provisioning registration** — every registry row now carries a
   `wire` field naming the tensors/inputs a GGUF wire for that family must
   supply (derived from the landed graph files + `fusion_mtmd_model.cpp`
   loaders, e.g. granite-speech `TN_INP_PROJ`/`TN_CTC_OUT`/`TN_QF_PROJ_*` +
   Shaw-RPE `TN_ATTN_REL_POS_EMB` + run inputs `attn_dists`/`attn_mask`;
   whisper `conv1d_1/2` + `position_embeddings`). Non-empty for all 54 rows
   (test-pinned); this is a provisioning spec, not a shipped converter.
7. **RVQ lookup + length-regulator expand helpers** (existing ops only):
   `fusion_mtmd_hf_rvq_lookup(x, codebook, code_bias)` = `mul_mat` scores
   (minus caller `-0.5||c||^2` bias) → `argmax` → `get_rows` (exact nearest
   code selection + flip-on-perturbation + determinism tested); residual
   chaining is caller-side `sub`. `fusion_mtmd_hf_expand_by_indices(x, idx)`
   = `get_rows` with caller I32 indices (durations `[2,1,3]` repeat test).
   These close the lookup/expand *parts* of the RVQ-codec and FastSpeech2
   rows; the surrounding stacks remain blocked per-family (below).
8. **Batch-2 front-end builders** (existing ops only, synthetic-tested):
   `fusion_mtmd_hf_build_wav2vec_frontend` — conv1d stride stack + group-norm
   + GELU (HuBERT/WavLM/UniSpeech/SEW/Wav2Vec2 feature extractor; output
   length equals `fusion_mtmd_hf_wav2vec2_frames` on the HF 7-layer stack);
   `fusion_mtmd_hf_build_ast_patch` — conv2d patchify + optional cls/distill
   concat (token count == `fusion_mtmd_hf_ast_tokens` + specials);
   `fusion_mtmd_hf_ngram_shift_head` — ProphetNet future-shift primitive
   (caller indices + shared LM head); `fusion_mtmd_hf_conv_transpose1d` —
   HiFiGAN upsample primitive (tensor-core pad must be 0; see header).
   Granite-speech synthetic *execution* remains a named blocker (Shaw-RPE
   `ssm_conv` provisioning; wire spec in the registry/elaborated below) —
   not claimed here.
5. **Audio front-end reuse** (tests prove; no reimplementation):
   `fusion_mtmd_audio_cache::fill_hann_window`, `fill_mel_filterbank_matrix`
   (slaney-norm mel filterbank, `n_mel x (n_fft/2+1)`, monotonic argmax,
   sr/fmax/fmin args), `fill_sin_cos_table`, `fusion_mtmd_audio_log_mel_frame`
   (power-mel + `log10(max(sum,1e-10))`, correct frequency ordering,
   deterministic; synthetic 1 kHz vs 4 kHz placement checks), and the real
   `fusion_mtmd_audio_preprocessor_whisper::process` shape-only path
   (1 s 16 kHz -> padded `n_mel=80 x n_frames=3000`, tokens
   `n_output_tokens = 1500`, matching `fusion_mtmd_hf_whisper_tokens(3000)`).
   Existing full mel variants in `fusion_mtmd_audio.{h,cpp}` (conformer,
   granite_speech, qwen3a, parakeet, ...) are reused where a family row says
   so; mel tokenization itself was NOT re-implemented.
   Additional audio graph trunks already landed: `whisper-enc.cpp`
   (encoder + projectors), `models/conformer.cpp`, `models/granite-speech.cpp`
   (registered `FUSION_MTMD_PROJECTOR_TYPE_GRANITE_SPEECH`), `models/parakeet.cpp`,
   `models/moshi.cpp`, `models/pockettts-seanet.cpp`, `models/mimo-audio.cpp`,
   `models/chatterbox-spkenc.cpp`, `models/qwen3tts-spkenc.cpp`, etc.
   **NOTE:** the inventory `GAP-AUDIO` label means "no catalog wire /
   converter spec", not "no graph file"; live code has projector types for
   some GAP rows (e.g. `granite_speech`, `moshi`, `parakeet`, `mimo_audio`)
   whose name-normalization matching in the inventory missed them. See
   "Method limits" in `docs/hf-transformers-inventory.md`.

## What was NOT implemented (exact op requirements, flagged to integrator)

No new tensor-core op was added. The following proven blockers need ops in
shared executor territory ("executor-gaps"); per instructions they are named
precisely rather than half-built:

- `RVQ codec stacks` — the nearest-codebook lookup itself is now provided
  (`fusion_mtmd_hf_rvq_lookup`, multi-stage chaining caller-side) —
  EnCodec, HiggsAudioV2Tokenizer, WavTokenizer, MusicGen(+Melody; plus
  delay-pattern per-codebook embeddings + chroma conditioning for Melody),
  Bark token conditioning still need their SEANet/DAC conv encoder/decoder
  provisioning + multi-stage wiring + ISTFT. Moshi/Mimi paths in landed
  `moshi`/`pockettts` graphs keep RVQ host-side.
- `attention-logit softcap` — now provided in the builder (`cfg.softcap`,
  case E probes on/off divergence). Remaining for T5Gemma/T5Gemma2:
  sliding-window *sparse/ring* execution (dense additive-mask semantics via
  `score_bias` are verified in case E; ring-buffer execution is not
  claimed) + wire provisioning.
- `sparse attention` routing: BigBirdPegasus (block/random/sliding +
  first/last-global block index tables), LED + LongT5 (Longformer-style
  local windows + global-token routing / transient local+global scores) —
  dense additive-mask *semantics* for band/local patterns are verified
  (cases E/F: out-of-window perturbations bitwise invisible, in-window
  perturbations move outputs); remaining is the sparse execution op
  (index routing without dense K/V materialization) — executor-gaps. 
- `T5 relative-position bucketing` — NOT a blocked op: pure integer
  bucketing (`relative_position_bucket`); caller computes `rel_pos` +
  `score_bias = emb(bucketed_rel_pos)` per layer/head and passes it in.
  Named here because no builder in this slice computes buckets. UMT5 keeps
  per-layer (not shared) relative embeddings.
- `length regulator` + `variance adaptor` (duration predictor + `expand`
  repetition + pitch/energy prediction/injection) — FastSpeech2; the
  expand step with host-supplied indices is now provided
  (`fusion_mtmd_hf_expand_by_indices`); remaining is the in-graph
  duration→indices expansion op + variance adaptor conv predictors.
- `vocoder` stacks: HiFiGAN (SpeechT5, VITS, FastSpeech2 tail),
  conv-transpose + weight-norm conv + leaky-ReLU + MRF / NSF vocoder heads;
  the single conv-transpose upsample primitive is now provided
  (`fusion_mtmd_hf_conv_transpose1d`, tensor-core pad==0 limitation);
  remaining is the full ResBlock/MRF stack + weight-norm folding +
  conditioning/sampling. `fusion_mtmd_audio_streaming_istft` +
  `fusion_mtmd_audio_zonos3_synth` cover bounded ISTFT cases, not these;
  Bark spectrogram decoder + coarse/fine autoregressive sampling;
  SpeechT5 speaker-embedding conditioning.
- `flow / stochastic-duration` modules (VITS stochastic duration posterior +
  normalizing-flow decoder; SpeechT5? no; FastSpeech2 variance adaptor
  covered above); `Dia`-style? n/a.
- `ProphetNet future-ngram` decoder prediction head + relative-position bias
  stream; the shift-gather + shared-head primitive is now provided
  (`fusion_mtmd_hf_ngram_shift_head`, shift-1 exactness tested); remaining
  is per-shift head wiring + ngram embedding tables + rel-pos stream.
- `MusicGen delay pattern` per-codebook shifted embedding + per-codebook
  autoregressive sampling; EnCodec codes inside MusicGen.
- `FastConformer subsampling` (Canary, AudioFlamingo3, NemotronTranscribe
  variants): conv2d stride stack differs from `models/conformer.cpp`
  parakeet-style provisioning; ops exist (`conv_2d`, `conv_2d_dw_direct`,
  `conv_2d_direct`) but bounded provisioning for the family's layout + the
  required conv-bn rewrite is integrator work.
- `Mimi/DAC tokenizer` conv codec (SEANet + RVQ); partial SEANet exists
  (`pockettts-seanet`, `snake-vae`, `pockettts`) but not this provisioning.

## Synthetic verification evidence (this slice's test)

`tests/test_fusion_mtmd_hf_audio_seq2seq.cpp`
(`fusion_mtmd_hf_audio_seq2seq` ctest): 79 checks, 0 failures at `bd65406`;
89 checks after the `LN_PRE` case-D follow-up; 119 after softcap/qk-norm/
RVQ/expand on integrator tip `d56c944`; **137 checks, 0 failures** after
batch-2 frontends on tip `698df31` (registry split unchanged:
generic=15 existing=2 formula=22 blocked=15 — batch-2 helpers refine
blockers, they do not upgrade F/X rows).

Family registry counts; formula tables incl. invalid inputs; name-map cases;
mel checks; **case A BART-style `LN_POST` + GELU + biases + learned pos**;
**case B T5-style `RMS_PRE` + ReLU + score_bias relative-bias surrogate**;
**case C uMT5-style `RMS_PRE` + gated-GELU**;
**case D Pegasus-style `LN_PRE` + GELU + biases + learned pos** (added after
`bd65406` merge at integrator `13151e4` to execute the `LN_PRE` branch the
`pegasus`/`pegasus_x` registry rows claim);
**case E T5Gemma-style `RMS_PRE` + gated-GELU + qk-norm + softcap +
causal sliding-window mask** (softcap on/off divergence under amplified Q;
window locality: token-0 perturbation leaves position 3 bitwise unchanged,
moves position 1);
**case F encoder band-mask semantics** (band ±1 over both layers: token-0
perturbation leaves position 4 bitwise unchanged, moves position 1);
**batch-2 frontends** — wav2vec2 CNN (output len == conv formula,
finite/deterministic/perturbation), AST patch (tokens == formula+cls+
distill), ProphetNet shift-1 head (exact shifted output), HiFiGAN
conv-transpose primitive (shape/finite/deterministic/perturbation);
**RVQ lookup** (exact nearest-code selection, determinism, flip on
perturbation) + **expand_by_indices** (durations `[2,1,3]` repeats,
determinism); per case: build+compute,
shape `[n_embd, n_tgt]`, outputs finite, repeat **bitwise** deterministic;
**causal** — perturbing last target token leaves earlier decoder outputs
bitwise unchanged (max diff 0) while the perturbed position moves;
**bidirectional** — perturbing first source token moves last encoder output;
**cross-attention** — source-token perturbation moves decoder outputs;
**score-bias injection** — zero vs injected additive bias in cross-attention
and encoder (relative-position surrogate) moves outputs; separate probes for
`score_bias`, `causal` mask presence, `score_bias == nullptr` bidirectional.

Existing suites re-run in this slice (all pass, `-j1`):
`fusion_mtmd_media_smoke`, `fusion_mtmd_runtime_verify`,
`fusion_mtmd_text_glue`, `fusion_mtmd_cli_smoke`, plus this test
(`ctest -R fusion_mtmd -j1`, 5/5).

## Native `.quant` audio loading (`.quant`-first slice, on tip `b85d665`)

Audio mmproj files in native `.quant` form (QUA1) load through the landed
audio path (`fusion_mtmd_init_from_file` → `fusion_mtmd_model_load`) with
output bitwise equal to the GGUF path. Mechanism
(`fusion_mtmd_hf_quant_build_gguf_buffer` in the hf module): QuantReader
payloads (flat, dequantized) + an `HQNT1` config blob (verbatim GGUF KV
section + per-tensor shape table + alignment) are bridged into an
in-memory GGUF v3 image (F32 tensors) parsed by
`gguf_init_from_buffer`; `load_tensors` reads tensor bytes from the
bridged buffer (not the `.quant` file — offsets refer to the bridged
image). The same bridge serves the owned-text audio sub-loaders
(yue2 NAR / tiny-voca stacks via `fusion_mtmd_owned_text_load`, voxcpm2
residual shape probe) in `fusion_mtmd.cpp`. Only F32 tensors are bridged;
any other tensor type, bad magic, truncation, missing tensor, shape
mismatch, SHA256 failure, or alignment disagreement fails loudly by name
(`fusion_mtmd_hf_quant: '<path>': ... '<tensor>' ...`). A `.quant` suffix
without QUA1 magic is likewise rejected by name in both loaders. The
text-model loader (`fusion_mtmd_text_model_load_from_file`) does **not**
accept `.quant` and fails loudly by name on stderr (returns nullptr).

Converter for tests/integrator: `fusion_mtmd_hf_quant_write_from_gguf`
(F32 GGUF → `.quant` Q_32 blocks + HQNT1 config; non-F32 tensors fail by
name). Evidence (`tests/test_fusion_mtmd_quant_audio.cpp`, synthetic
only): suffix/magic detection; conversion; bridged tensor bytes bitwise
equal to source (all 20 tensors); public encode finite + bitwise equal;
subcontext graph execution via `fusion_mtmd_model_load` for both files —
bitwise equal outputs plus input-perturbation sensitivity on both paths
(max diff 0.00169; synth fixture mm payloads are all-zero in both paths —
pre-existing fixture quirk — so seeded nonzero mm weights are used for
the sensitivity proof and documented in-test); loud-fails: GGUF-as-.quant
(bridge + ctx), truncated .quant, missing file, text-loader refusal,
converter refusal. Limits: F32-only bridging (quantized GGUF tensor
types must be dequantized by the converter/integrator first, failing by
name today); HQNT1 is this slice's audio-.quant config convention
(integrator-owned converter must emit it); no real checkpoint claimed.

## Verified vs inferred

- **Verified (executed here):** everything listed above; no real weights.
- **Inferred (from live code reading, not re-run):** per-family HF config
  claims (norm kind / activation / relative-position details) for the
  `VERIFIED_GENERIC_BUILDER` rows are checked against installed
  `transformers` modeling sources where available; exact checkpoint-specific
  wire names in `fusion_mtmd_hf_tensor_role` cover T5+BART spellings tested;
  untested HF name variants return `"unknown"` rather than a guess.
- **Not done:** no `hf_streamer`/converter wiring, no GGUF tensor provisioning,
  no projector type registration, no CLI exposure, no real checkpoint
  inference; no grammar / `seams`; no pushed commits, no PR.

## Per-family verdicts — GAP-AUDIO (36)

Columns: family | status | covering graph / verification | evidence / blocker.

| HF family | Status | Covering graph / verification | Evidence / blocker |
|---|---|---|---|
| `audio_spectrogram_transformer` | FORMULA_NAME_ONLY | fusion_mtmd_graph::build_vit (mel patch ViT) | patch helper provided (fusion_mtmd_hf_build_ast_patch, cls/distill concat, synthetic); remaining: build_vit trunk wiring + projector registration + cls/distill checkpoint tensors |
| `audioflamingo3` | BLOCKED_OP | generic seq2seq decoder stack (encoder side pending) | AF3 audio encoder variant: FastConformer-family subsampling + adapter synthetic provisioning absent |
| `bark` | BLOCKED_OP | fusion_mtmd_audio_streaming_istft (vocoder primitive only) | RVQ/semantic-token lookup helper provided; remaining: bark coarse/fine autoregressive conditioning graph + spectrogram decoder head (vocoder stack); no bark wire |
| `canary` | FORMULA_NAME_ONLY | conformer.cpp (parakeet layout) + generic decoder stack | remaining: NeMo FastConformer Conv2dSubsampling (8x) provisioning for the Canary wire + T5 decoder wiring; conformer.cpp covers parakeet layout only |
| `encodec` | BLOCKED_OP | none | RVQ lookup op now provided (fusion_mtmd_hf_rvq_lookup); remaining: SEANet encoder/decoder provisioning + multi-stage RVQ wiring + ISTFT |
| `fastspeech2_conformer` | BLOCKED_OP | generic encoder stack (frontend only) | expand_by_indices helper provided (host indices); remaining: in-graph duration -> indices expansion op + variance adaptor (pitch/energy) ops |
| `gradium_phonon_tts` | BLOCKED_OP | none | phoneme-input TTS decoder + vocoder head graph |
| `granite_speech` | FORMULA_NAME_ONLY | models/granite-speech.cpp (FUSION_MTMD_PROJECTOR_TYPE_GRANITE_SPEECH registered, name 'granite_speech') | synthetic provisioning case absent (Shaw-RPE Conformer + QFormer provisioning, attn_dists/attn_mask inputs, inventory name-norm miss in docs); wire pending |
| `granite_speech5` | FORMULA_NAME_ONLY | models/granite-speech.cpp | synthetic provisioning case for granite-speech.cpp absent from fusion_mtmd_runtime_verify (graph file exists) |
| `granite_speech_plus` | FORMULA_NAME_ONLY | models/granite-speech.cpp | synthetic provisioning case for granite-speech.cpp absent from fusion_mtmd_runtime_verify (graph file exists) |
| `higgs_audio_v2` | VERIFIED_EXISTING_GRAPH | whisper-enc.cpp HIGGS_AUDIO projector head | audio tokenizer codec (DAC-style RVQ) not covered by the projector head verification |
| `higgs_audio_v2_tokenizer` | BLOCKED_OP | none | RVQ lookup op now provided (fusion_mtmd_hf_rvq_lookup); remaining: DAC-style conv codec provisioning |
| `hubert` | FORMULA_NAME_ONLY | fusion_mtmd_hf_build_encoder_stack + wav2vec2-style CNN frontend formula | frontend builder provided (fusion_mtmd_hf_build_wav2vec_frontend, conv1d stride stack + group-norm, synthetic); remaining: wire provisioning + pos-conv emb encoder wiring |
| `kyutai_speech_to_text` | FORMULA_NAME_ONLY | models/moshi.cpp (streaming trunk exists) | RVQ lookup helper provided; remaining: Mimi SEANet+RVQ + Depformer synthetic provisioning (models/moshi.cpp trunk exists, streaming case absent) |
| `musicgen` | BLOCKED_OP | generic seq2seq stack (T5 encoder side only) | RVQ lookup provided; remaining: EnCodec provisioning + delay-pattern autoregressive embedding/sampling (per-codebook delay) op |
| `musicgen_melody` | BLOCKED_OP | generic seq2seq stack (T5 encoder side only) | RVQ lookup provided; remaining: EnCodec provisioning + delay-pattern decoder + chroma conditioning input |
| `pe_audio` | FORMULA_NAME_ONLY | fusion_mtmd_hf_build_encoder_stack | AST-style patch helper applicable (fusion_mtmd_hf_build_ast_patch); remaining: PE audio wire provisioning (patch frontend + encoder names) |
| `pe_audio_video` | FORMULA_NAME_ONLY | fusion_mtmd_hf_build_encoder_stack | AST-style patch helper applicable; remaining: PE audio-video wire provisioning |
| `pocket_tts_audio_tokenizer` | FORMULA_NAME_ONLY | models/pockettts-seanet.cpp | Mimi/SEANet synthetic provisioning absent from fusion_mtmd_runtime_verify (graph file exists); RVQ lookup stays host-side |
| `qwen2_audio` | VERIFIED_EXISTING_GRAPH | whisper-enc.cpp QWEN2A projector head | — |
| `sew` | FORMULA_NAME_ONLY | fusion_mtmd_hf_build_encoder_stack + wav2vec2-style CNN frontend formula | frontend builder provided with reduced-stride config support (fusion_mtmd_hf_build_wav2vec_frontend); remaining: SEW wire provisioning |
| `sew_d` | FORMULA_NAME_ONLY | fusion_mtmd_hf_build_encoder_stack + wav2vec2-style CNN frontend formula | frontend builder provided with SEW-D stride config support; remaining: sliced-frontend wire provisioning |
| `speech_encoder_decoder` | FORMULA_NAME_ONLY | fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack | frontend + generic enc/dec builders provided; remaining: concrete frontend wire provisioning |
| `speech_to_text` | FORMULA_NAME_ONLY | fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack | frontend builder provided (wav2vec frontend); remaining: concrete checkpoint wire provisioning |
| `speecht5` | BLOCKED_OP | generic seq2seq stack (encoder side only) | conv_transpose upsample primitive provided (fusion_mtmd_hf_conv_transpose1d); remaining: full HiFiGAN vocoder stack (ResBlocks/MRF/weight-norm) + speaker conditioning |
| `unispeech` | FORMULA_NAME_ONLY | fusion_mtmd_hf_build_encoder_stack + wav2vec2-style CNN frontend formula | frontend builder provided (fusion_mtmd_hf_build_wav2vec_frontend); remaining: wire provisioning (+ CTC head) |
| `unispeech_sat` | FORMULA_NAME_ONLY | fusion_mtmd_hf_build_encoder_stack + wav2vec2-style CNN frontend formula | frontend builder provided (fusion_mtmd_hf_build_wav2vec_frontend); remaining: wire provisioning (+ speaker adapter) |
| `vits` | BLOCKED_OP | none | conv_transpose upsample primitive provided; remaining: flow decoder + stochastic duration posterior + full HiFiGAN vocoder stack |
| `wav2vec2` | FORMULA_NAME_ONLY | fusion_mtmd_hf_build_encoder_stack + wav2vec2-style CNN frontend formula | frontend builder provided (fusion_mtmd_hf_build_wav2vec_frontend == wav2vec2_frames); remaining: wire provisioning + relative conv positional emb + CTC head |
| `wav2vec2_bert` | FORMULA_NAME_ONLY | fusion_mtmd_hf_build_encoder_stack + shared CNN frontend formula | frontend builder provided (shared CNN frontend); remaining: wire provisioning + BERT encoder wiring |
| `wav2vec2_conformer` | FORMULA_NAME_ONLY | fusion_mtmd_hf_build_encoder_stack (bidirectional) + conformer.cpp layout reference | frontend builder provided; remaining: conformer wire provisioning (rel-pos attention per conformer.cpp) + pos-conv emb |
| `wav2vec2_phoneme` | FORMULA_NAME_ONLY | fusion_mtmd_hf_build_encoder_stack + wav2vec2-style CNN frontend formula | frontend builder provided; remaining: wire provisioning + phoneme CTC head |
| `wav2vec2_with_lm` | FORMULA_NAME_ONLY | fusion_mtmd_hf_build_encoder_stack + wav2vec2-style CNN frontend formula | frontend builder provided; remaining: wire provisioning + host-side CTC/n-gram LM beam search (not a graph op) |
| `wavlm` | FORMULA_NAME_ONLY | fusion_mtmd_hf_build_encoder_stack + wav2vec2-style CNN frontend formula | frontend builder provided (fusion_mtmd_hf_build_wav2vec_frontend); remaining: wire provisioning + rel-pos encoder wiring |
| `wavtokenizer` | BLOCKED_OP | none | RVQ lookup provided; remaining: ISTFT decoder conditioning provisioning |
| `whisper` | VERIFIED_GENERIC_BUILDER | whisper-enc.cpp encoder trunk (VERIFIED_EXISTING_GRAPH) + fusion_mtmd_hf_build_decoder_stack | clip-whisper wire provisioning (tensor-name mapping into GGUF) pending at integrator; both graph halves synthetic-verified |
## Per-family verdicts — GAP-SEQ2SEQ (18)

Columns: family | status | covering graph / verification | evidence / blocker.

| HF family | Status | Covering graph / verification | Evidence / blocker |
|---|---|---|---|
| `bart` | VERIFIED_GENERIC_BUILDER | fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (LN_POST/GELU config) | wire provisioning pending at integrator (learned positional embeddings are caller-added inputs) |
| `barthez` | VERIFIED_GENERIC_BUILDER | fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (LN_POST/GELU config) | wire provisioning pending at integrator (learned positional embeddings are caller-added inputs) |
| `bartpho` | VERIFIED_GENERIC_BUILDER | fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (LN_POST/GELU config) | wire provisioning pending at integrator (learned positional embeddings are caller-added inputs) |
| `bigbird_pegasus` | BLOCKED_OP | generic seq2seq stack (dense-attention approximation only) | dense-mask semantics verified (band cases E/F); remaining: block-sparse attention op (block/random/sliding/first-last block index routing) -- executor-gaps territory, flagged to integrator |
| `byt5` | VERIFIED_GENERIC_BUILDER | fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (RMS_PRE/ReLU config) | T5 relative-position bucketing must be precomputed by the caller into score_bias (no bucketing op); wire provisioning pending |
| `led` | BLOCKED_OP | generic seq2seq stack (dense-attention approximation only) | dense-mask semantics verified (band cases E/F); remaining: sparse local+global attention op (index routing, no dense K/V materialization) -- executor-gaps territory, flagged to integrator |
| `longt5` | BLOCKED_OP | generic seq2seq stack (dense-attention approximation only) | dense-mask semantics verified (band cases E/F); remaining: transient local+global attention op -- executor-gaps territory, flagged to integrator |
| `mbart` | VERIFIED_GENERIC_BUILDER | fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (LN_POST/GELU config) | wire provisioning pending at integrator (learned positional embeddings are caller-added inputs) |
| `mbart50` | VERIFIED_GENERIC_BUILDER | fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (LN_POST/GELU config) | wire provisioning pending at integrator (learned positional embeddings are caller-added inputs) |
| `mt5` | VERIFIED_GENERIC_BUILDER | fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (RMS_PRE/ReLU config) | T5 relative-position bucketing must be precomputed by the caller into score_bias (no bucketing op); wire provisioning pending |
| `myt5` | VERIFIED_GENERIC_BUILDER | fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (RMS_PRE/ReLU config) | T5 relative-position bucketing must be precomputed by the caller into score_bias (no bucketing op); wire provisioning pending |
| `pegasus` | VERIFIED_GENERIC_BUILDER | fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (LN_PRE/GELU config) | learned-position provisioning pending at integrator; pos_embd caller-added input |
| `pegasus_x` | VERIFIED_GENERIC_BUILDER | fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (LN_PRE/GELU config) | learned-position provisioning pending at integrator; pos_embd caller-added input; extra attention blocks per checkpoint |
| `plbart` | VERIFIED_GENERIC_BUILDER | fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (LN_POST/GELU config) | wire provisioning pending at integrator (learned positional embeddings are caller-added inputs) |
| `prophetnet` | BLOCKED_OP | generic seq2seq stack (decoder core only) | ngram shift-head helper provided (fusion_mtmd_hf_ngram_shift_head); remaining: future-ngram wiring (per-shift heads + relative-position stream + ngram embedding tables) |
| `t5gemma` | VERIFIED_GENERIC_BUILDER | fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (RMS_PRE/gated-GELU + qk-norm + softcap + window-mask config) | wire provisioning pending at integrator; sliding-window semantics verified via dense additive mask, sparse/ring execution not claimed |
| `t5gemma2` | VERIFIED_GENERIC_BUILDER | fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (RMS_PRE/gated-GELU + qk-norm + softcap + window-mask config) | wire provisioning pending at integrator; sliding-window semantics verified via dense additive mask, sparse/ring execution not claimed |
| `umt5` | VERIFIED_GENERIC_BUILDER | fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (RMS_PRE/gated-GELU config) | T5 relative-position bucketing must be precomputed by the caller into score_bias (no bucketing op); per-layer bias in UMT5; wire provisioning pending |

