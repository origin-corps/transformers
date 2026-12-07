# fusion_mtmd port notes (L4 slice)

Status: whole multimodal field ported from the pinned upstream tree
`tools/mtmd/**` @ `4f96610ea3b7f35e27e16664dd5f3ece21cde843` (MIT) into
Transformers-Fusion on branch `slice/l4-mtmd` (base
`feat/llama-provenance-foundation` @ `003c624`). Local commits only;
nothing pushed.

## Layout

| Area | Fusion path |
|---|---|
| Public C API | `include/quant/fusion_mtmd.h` (all public names `fusion_mtmd_*` / `FUSION_MTMD_*`) |
| Public helper API | `include/quant/fusion_mtmd_helper.h` |
| Text-model glue contract | `include/quant/fusion_mtmd_text.h` (see GAP-L4-TEXT-01 below) |
| Core sources | `src/fusion_mtmd/fusion_mtmd*.cpp|h` (context, model loader, subcontext, graph base, image/audio preprocessing, helpers, helper-gen, debug-API header) |
| Projector graphs (73) | `src/fusion_mtmd/models/*.cpp` + `fusion_mtmd_models.h` |
| CLI tool | `src/fusion_mtmd/fusion_mtmd_cli.cpp` -> exe `fusion_mtmd_cli` |
| Build | `src/fusion_mtmd/CMakeLists.txt`, root option `QUANT_FUSION_MTMD` (requires `QUANT_TENSOR_CORE=ON`), video gate `FUSION_MTMD_VIDEO` (default ON) |
| Smoke test | `tests/test_fusion_mtmd_media.cpp` -> exe `fusion_mtmd_media_smoke` (CTest `fusion_mtmd_media_smoke`) |

Every ported file carries a change notice (upstream path + pin + summary).
Renames: `mtmd_*`->`fusion_mtmd_*`, `MTMD_*`->`FUSION_MTMD_*`,
`ggml_*`->`quant_tensor_*`, `GGML_*`->`QUANT_TENSOR_*` (tensor-core API in
`third_party/tensor-core`), `llama_*`->`fusion_mtmd_text_*` /
`LLAMA_*`->`FUSION_MTMD_TEXT_*` (glue below), `llm_*`/`LLM_*`->
`fusion_mtmd_text_*`/`FUSION_MTMD_TEXT_*`, projector enum
`PROJECTOR_TYPE_*`->`FUSION_MTMD_PROJECTOR_TYPE_*` (the `..._LLAMA4` value
is `..._META4`; file `llama4.cpp` -> `meta4.cpp`). `gguf_*` identifiers are
kept: they are the tensor-core public API (`quant_gguf.h`), unchanged there.

## Wire invariance (verified mechanically)

Verified by script over ported tree vs pinned tree:

- `clip.*` GGUF key strings: 76/76 byte-identical, none added/lost.
- Projector name strings (`PROJECTOR_TYPE_NAMES` values): 99/99 identical, same order.
- Tensor-name format strings (`TN_*` macros): 333/333 identical.
- `PROJECTOR_TYPE_MLP_NORM` stays string-less upstream (no entry in the
  name map; unreachable via `projector_type_from_string`) -- preserved
  exactly (`FUSION_MTMD_PROJECTOR_TYPE_MLP_NORM`, no name entry), documented here.
- Serialization version numbers unchanged (identifiers renamed only).
- Proc-address strings renamed to the tensor-core registrations
  (`quant_tensor_backend_set_n_threads`, `quant_tensor_threadpool_new/free`,
  `quant_tensor_backend_cpu_set_threadpool`) -- these must match the
  tensor-core backend registry, not the wire format.
- Env var `MTMD_DEBUG_GRAPH` -> `FUSION_MTMD_DEBUG_GRAPH` (our own knob, not wire).

Exempt upstream-name occurrences in ported code (complete list):
(1) per-file change-notice lines naming the upstream path (attribution,
Apache-2.0 s4(b)); (2) wire strings above, incl. projector name `"llama4"`;
(3) `gguf_*` tensor-core API names. Identifier-level grep for
`ggml_`/`llama_`/`mtmd_` prefixed tokens outside notices: zero hits.
Cosmetic note: a few upstream reference URLs in comments/logs were
mangled by token renaming (e.g. `quant_tensor-org/...`); log-string URLs
were replaced with the word `upstream`. Comment-only HF URLs in a few
projector files keep mangled path segments (no functional effect).

## GAP-L4-TEXT-01 (text-model dependency) -- filled for the landed scope

The multimodal code needs text-model services (tokenize, vocab queries,
batch processing, model/context lifetime) owned by the L1/L2 slices.
Per slice orders, no upstream `src/` files were copied. Instead:

- `include/quant/fusion_mtmd_text.h` declares the exact contract the
  ported code uses (`fusion_mtmd_text_*` functions, opaque
  model/vocab/context/memory handles, batch container struct).
- `src/fusion_mtmd/fusion_mtmd_text_glue.cpp` originally shipped as a
  clean-fail stub (null handles, `INT32_MIN` tokenize, -1 process, real
  batch container). Wave 2 (`slice/text-glue`, base `5c707c0`) replaced
  the stub bodies behind the same declarations with the real backend:
  GGUF load via the tensor-core reader into the arch factory (20
  implemented architectures) + `quant::Vocab`; decode via recorded arch
  graphs on `quant::FusionExecutor` (full-history replay per sequence --
  the landed graph IR has no KV cache), embedding rows fed through the
  new `cparams.inp_embd` graph mode so mixed token+embd batches run in
  one graph; logits fed to the `fusion_context` seam; sequence memory +
  state serialization over the replay histories. Proof:
  `tests/test_fusion_mtmd_text_glue.cpp` (310 checks, synthetic tiny
  qwen3 GGUF built in-test). Full evidence + limits:
  `docs/mtmd-runtime-verification.md`.
- The one place real values are needed for wire correctness --
  `fusion_mtmd_text_arch_kv_name` for the three synthetic architectures
  (`qwen3`, `tiny-voca`, `granite`) -- is implemented with the exact
  GGUF key strings (unchanged by wave 2).
- Remaining honest limits (clean failures, named): quantized tensor
  files load via the shared dequantize-on-load decoder
  (`quant/wire_dequant.h`, synthetic-proven for the K-block types);
  M-RoPE sections beyond `pos[0]` are not consumed by the
  landed builders; partial synthetic `init_from_user` contexts whose
  required tensors cannot be completed from the manifest fail cleanly.
  Real mmproj verification still needs operator files.
- One deliberate hardening vs upstream: `fusion_mtmd_get_audio_sample_rate`
  tolerates a null context (upstream dereferences it); documented at the site.
- Runtime-verification follow-up (`slice/mtmd-runtime`): see
  `docs/mtmd-runtime-verification.md`. The gap was re-assessed against the
  landed L1/L2 APIs at `3d4b53d` and was not fillable from them at that
  base (mock manifest loaders, subset executor, no GGUF vocab loader);
  executor attention/rope and GGUF vocab sessions have since landed,
  which is what wave 2 fills the gap from.

## Media paths

- Image: vendored `stb_image` (`third_party/stb_image`), implementation in
  `fusion_mtmd_helper.cpp` only. Smoke-verified: generated 4x3 BMP ->
  bitmap 4x3 + 64-hex SHA-256 id (stable across decodes).
- Audio: vendored `miniaudio` (`third_party/miniaudio`), implementation in
  the same TU (`MA_NO_DEVICE_IO` etc.). Magic gate unchanged: audio iff
  RIFF/WAVE, MP3 (`ID3` or MPEG sync), or `fLaC` -- not widened. Smoke:
  generated WAV -> meta AUDIO/16000 Hz/0.1 s via miniaudio; RIFX rejected;
  full PCM bitmap decode requires a projector ctx with audio support
  (asserted refusal with null ctx).
- Video/WebP stills: `fusion_mtmd_helper_video_ffmpeg.cpp` drives external
  `ffmpeg`/`ffprobe` binaries through the vendored sheredom `subprocess`
  header; a custom decoder can be injected via
  `fusion_mtmd_helper_video_init_params.decoder` (vtable preserved).
  Gate: `FUSION_MTMD_VIDEO` (CMake option, default ON; PUBLIC define).
  WebP: stb cannot decode it, so it goes through the video/still path --
  unchanged from upstream. Evidence on this host (ffmpeg/ffprobe present
  via WinGet): env-gated smoke check with the pinned sample mp4 reports
  VIDEO 854x358, 240 frames, 10.02 s via ffprobe. Frame-by-frame decode
  into a projector context: unverified (needs mmproj + text glue).
- Hash: vendored public-domain `sha256` + MIT `rotate-bits` header +
  renamed wrapper (`third_party/fusion_mtmd_hash`,
  `fusion_mtmd_hash_sha256_hex`) used for bitmap ids.

## Dropped (recorded)

- Deprecation-warning stub executables (upstream `deprecation-warning.cpp`
  tools): dropped, not ported.
- `legacy-models/*.py` surgery/converter scripts: dropped from this slice
  (Python->C++ conversion of legacy surgery is a separate wave; recorded here).
- `debug/mtmd-debug.cpp` tool exe: dropped (depends on common/arg layer);
  the debug encode/preprocess API functions inside the core stay ported
  (`fusion_mtmd_debug.h`).
- Upstream `tests.sh` / sample media binaries: not imported (smoke test
  generates its own buffers; the pinned sample mp4 was used read-only for
  the ffprobe evidence run, not committed).

## Optimization passes

1. Build time: unity batching (batch 16) for the 73 projector TUs, core
   TUs excluded from unity (mirrors upstream layout); count asserted = 73
   at configure.
2. Link/code size: single-TU implementations for stb_image, miniaudio and
   subprocess (no duplicate decoder instances); static `fusion_mtmd` lib.
3. Runtime (glue): `fusion_mtmd_text_batch_ext_init` reserves batch
   capacity up front from the context batch size, avoiding per-entry
   reallocation while chunk batches are built. (Media hot paths are
   upstream's already-optimized preprocessing; no algorithmic change.)
   Wave-2 text-glue passes: (a) executor weight-input map built once at
   load and seeded once per context (per-call only `inp_embd`/`inp_pos`
   entries repoint); (b) recorded graphs cached per (n_tokens, causal) in
   the context; (c) scratch input/output buffers reused across process()
   calls (grow-to-largest, no per-step allocation). Replay-from-history
   is the deliberate correctness trade for the KV-cache-free graph IR.

## Build + smoke evidence (this host)

Configure: Ninja + clang 22, Release,
`-DQUANT_TENSOR_CORE=ON -DQUANT_FUSION_MTMD=ON -DQUANT_BUILD_TOOLS=OFF`.
Build `-j2` (host OOMs at -j8 with parallel agents; tensor-core is the
memory hog): `fusion_mtmd` lib + `fusion_mtmd_cli` +
`fusion_mtmd_media_smoke` all build. Run with `build-l4/bin` on PATH
(tensor-core DLLs): smoke prints `FUSION_MTMD_SMOKE_OK` (BMP/WAV/meta/
magic-gate/video-gate checks all ok; env-gated mp4 check: VIDEO
854x358/240f/10.02s). CLI: `--version` ok (video built-in). Wave 2
re-check: `-m <tiny.gguf>` now loads through the real glue and fails
honestly at projector load (exit 1); missing text model exits 2 at load.
The CLI generation loop itself remains unimplemented in the front-end.

Note: parent project is C++-only, so the mtmd block calls
`enable_language(C)` (tensor-core + sha256.c need it); without it
generation fails with missing `CMAKE_C_COMPILE_OBJECT`.

## Per-model table (73 projector files)

Compiled = translation unit builds into `fusion_mtmd`. Runtime = needs
real mmproj weights (+ text glue for most) -- none available in this
slice, so every projector graph is runtime-unverified here.

| # | Upstream | Fusion | Status |
|---|---|---|---|
| 1 | `tools/mtmd/models/chatterbox-gen.cpp` | `src/fusion_mtmd/models/chatterbox-gen.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 2 | `tools/mtmd/models/chatterbox-spkenc.cpp` | `src/fusion_mtmd/models/chatterbox-spkenc.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 3 | `tools/mtmd/models/cogvlm.cpp` | `src/fusion_mtmd/models/cogvlm.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 4 | `tools/mtmd/models/conformer.cpp` | `src/fusion_mtmd/models/conformer.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 5 | `tools/mtmd/models/deepseek4v.cpp` | `src/fusion_mtmd/models/deepseek4v.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 6 | `tools/mtmd/models/deepseekocr.cpp` | `src/fusion_mtmd/models/deepseekocr.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 7 | `tools/mtmd/models/deepseekocr2.cpp` | `src/fusion_mtmd/models/deepseekocr2.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 8 | `tools/mtmd/models/dots3note.cpp` | `src/fusion_mtmd/models/dots3note.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 9 | `tools/mtmd/models/dotsocr.cpp` | `src/fusion_mtmd/models/dotsocr.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 10 | `tools/mtmd/models/drama3-gen.cpp` | `src/fusion_mtmd/models/drama3-gen.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 11 | `tools/mtmd/models/exaone4_5.cpp` | `src/fusion_mtmd/models/exaone4_5.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 12 | `tools/mtmd/models/fish-s2-gen.cpp` | `src/fusion_mtmd/models/fish-s2-gen.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 13 | `tools/mtmd/models/fish-s2-spkenc.cpp` | `src/fusion_mtmd/models/fish-s2-spkenc.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 14 | `tools/mtmd/models/gemma4a.cpp` | `src/fusion_mtmd/models/gemma4a.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 15 | `tools/mtmd/models/gemma4ua.cpp` | `src/fusion_mtmd/models/gemma4ua.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 16 | `tools/mtmd/models/gemma4uv.cpp` | `src/fusion_mtmd/models/gemma4uv.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 17 | `tools/mtmd/models/gemma4v.cpp` | `src/fusion_mtmd/models/gemma4v.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 18 | `tools/mtmd/models/glm4v.cpp` | `src/fusion_mtmd/models/glm4v.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 19 | `tools/mtmd/models/granite-speech.cpp` | `src/fusion_mtmd/models/granite-speech.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 20 | `tools/mtmd/models/granite4-vision.cpp` | `src/fusion_mtmd/models/granite4-vision.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 21 | `tools/mtmd/models/hunyuanvl.cpp` | `src/fusion_mtmd/models/hunyuanvl.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 22 | `tools/mtmd/models/hy-v4.cpp` | `src/fusion_mtmd/models/hy-v4.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 23 | `tools/mtmd/models/inkling2v.cpp` | `src/fusion_mtmd/models/inkling2v.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 24 | `tools/mtmd/models/internvl.cpp` | `src/fusion_mtmd/models/internvl.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 25 | `tools/mtmd/models/kimik25.cpp` | `src/fusion_mtmd/models/kimik25.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 26 | `tools/mtmd/models/kimivl.cpp` | `src/fusion_mtmd/models/kimivl.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 27 | `tools/mtmd/models/kokoro.cpp` | `src/fusion_mtmd/models/kokoro.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 28 | `tools/mtmd/models/lfm3a-gen.cpp` | `src/fusion_mtmd/models/lfm3a-gen.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 29 | `tools/mtmd/models/lfm3a.cpp` | `src/fusion_mtmd/models/lfm3a.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 30 | `tools/mtmd/models/lfm3vl.cpp` | `src/fusion_mtmd/models/lfm3vl.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 31 | `tools/mtmd/models/ling3vl.cpp` | `src/fusion_mtmd/models/ling3vl.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 32 | `tools/mtmd/models/llava.cpp` | `src/fusion_mtmd/models/llava.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 33 | `tools/mtmd/models/magevl.cpp` | `src/fusion_mtmd/models/magevl.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 34 | `tools/mtmd/models/llama4.cpp` | `src/fusion_mtmd/models/meta4.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 35 | `tools/mtmd/models/mimo-audio.cpp` | `src/fusion_mtmd/models/mimo-audio.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 36 | `tools/mtmd/models/mimovl.cpp` | `src/fusion_mtmd/models/mimovl.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 37 | `tools/mtmd/models/minicpmv.cpp` | `src/fusion_mtmd/models/minicpmv.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 38 | `tools/mtmd/models/minimax-m3.cpp` | `src/fusion_mtmd/models/minimax-m3.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 39 | `tools/mtmd/models/mobilenetv5.cpp` | `src/fusion_mtmd/models/mobilenetv5.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 40 | `tools/mtmd/models/moshi.cpp` | `src/fusion_mtmd/models/moshi.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 41 | `tools/mtmd/models/muse-glimmer.cpp` | `src/fusion_mtmd/models/muse-glimmer.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 42 | `tools/mtmd/models/muse-spark-audio.cpp` | `src/fusion_mtmd/models/muse-spark-audio.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 43 | `tools/mtmd/models/music3-gen.cpp` | `src/fusion_mtmd/models/music3-gen.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 44 | `tools/mtmd/models/nemotron-omni.cpp` | `src/fusion_mtmd/models/nemotron-omni.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 45 | `tools/mtmd/models/nemotron-transcribe.cpp` | `src/fusion_mtmd/models/nemotron-transcribe.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 46 | `tools/mtmd/models/nemotron-v2-vl.cpp` | `src/fusion_mtmd/models/nemotron-v2-vl.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 47 | `tools/mtmd/models/paddleocr.cpp` | `src/fusion_mtmd/models/paddleocr.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 48 | `tools/mtmd/models/parakeet.cpp` | `src/fusion_mtmd/models/parakeet.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 49 | `tools/mtmd/models/pixtral.cpp` | `src/fusion_mtmd/models/pixtral.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 50 | `tools/mtmd/models/pockettts-gen.cpp` | `src/fusion_mtmd/models/pockettts-gen.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 51 | `tools/mtmd/models/pockettts-seanet.cpp` | `src/fusion_mtmd/models/pockettts-seanet.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 52 | `tools/mtmd/models/pockettts-spkenc.cpp` | `src/fusion_mtmd/models/pockettts-spkenc.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 53 | `tools/mtmd/models/qwen2vl.cpp` | `src/fusion_mtmd/models/qwen2vl.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 54 | `tools/mtmd/models/qwen3a.cpp` | `src/fusion_mtmd/models/qwen3a.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 55 | `tools/mtmd/models/qwen3tts-gen.cpp` | `src/fusion_mtmd/models/qwen3tts-gen.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 56 | `tools/mtmd/models/qwen3tts-spkenc.cpp` | `src/fusion_mtmd/models/qwen3tts-spkenc.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 57 | `tools/mtmd/models/qwen3vl.cpp` | `src/fusion_mtmd/models/qwen3vl.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 58 | `tools/mtmd/models/sensenova-u1.cpp` | `src/fusion_mtmd/models/sensenova-u1.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 59 | `tools/mtmd/models/siglip.cpp` | `src/fusion_mtmd/models/siglip.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 60 | `tools/mtmd/models/snake-vae.cpp` | `src/fusion_mtmd/models/snake-vae.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 61 | `tools/mtmd/models/soprano.cpp` | `src/fusion_mtmd/models/soprano.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 62 | `tools/mtmd/models/step3vl.cpp` | `src/fusion_mtmd/models/step3vl.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 63 | `tools/mtmd/models/tiny-voca.cpp` | `src/fusion_mtmd/models/tiny-voca.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 64 | `tools/mtmd/models/vibevoice-asr.cpp` | `src/fusion_mtmd/models/vibevoice-asr.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 65 | `tools/mtmd/models/voxcpm2-gen.cpp` | `src/fusion_mtmd/models/voxcpm2-gen.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 66 | `tools/mtmd/models/voxcpm2-spkenc.cpp` | `src/fusion_mtmd/models/voxcpm2-spkenc.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 67 | `tools/mtmd/models/voxtral-rt.cpp` | `src/fusion_mtmd/models/voxtral-rt.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 68 | `tools/mtmd/models/whisper-enc.cpp` | `src/fusion_mtmd/models/whisper-enc.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 69 | `tools/mtmd/models/yasa2.cpp` | `src/fusion_mtmd/models/yasa2.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 70 | `tools/mtmd/models/youtuvl.cpp` | `src/fusion_mtmd/models/youtuvl.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 71 | `tools/mtmd/models/yue2-gen.cpp` | `src/fusion_mtmd/models/yue2-gen.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 72 | `tools/mtmd/models/zonos3-gen.cpp` | `src/fusion_mtmd/models/zonos3-gen.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |
| 73 | `tools/mtmd/models/zonos3-spkenc.cpp` | `src/fusion_mtmd/models/zonos3-spkenc.cpp` | compiled into `fusion_mtmd` lib; runtime unverified (no mmproj weights in this slice) |

## Unknowns / follow-ups for integrator

- Text glue: real backend landed in wave 2 (same header). Remaining:
  dequantize-on-load for quantized publisher files, then a real mmproj
  load test with operator files.
- `fusion_mtmd_text_batch_ext` layout is ours; if L1 defines the real
  batch type, reconcile field-for-field (callers only use the free
  functions + opaque pointer today).
- CLI is a faithful-flow rewrite, not a line-by-line translation of the
  upstream common/-based tool; port the chat-template/sampling layer
  when L2/common lands if full parity is wanted.
- Legacy `legacy-models/*.py` C++ conversion: separate wave (dropped above).
- Unity build: worked on this host/clang; watch memory on smaller hosts
  (tensor-core TUs are the OOM risk, not mtmd).
