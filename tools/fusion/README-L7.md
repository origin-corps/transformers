# L7 tools slice — Fusion tool suite (`tools/fusion/`)

Branch `slice/l7-tools`, base commit `003c624`.
Reference implementations: pinned upstream tree at `4f96610`
(its `tools/**` directory, read-only). Server and mtmd tools are out of
scope here (L3/L4 slices).

## Build

```bash
# Full suite (tensor-core tools included):
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DQUANT_BUILD_TESTS=OFF -DQUANT_BUILD_BENCHMARKS=OFF \
      -DQUANT_BUILD_TOOLS=ON -DQUANT_TENSOR_CORE=ON
cmake --build build -j8

# Without tensor-core: measuring subset + tokenize/completion/cli only
# (imatrix/quantize/gguf-split/export-lora/cvector-generator/results/rpc
# are skipped with a STATUS message, not silently).
```

Root `CMakeLists.txt` change (scoped, documented inline): tensor-core is
entered with `BUILD_SHARED_LIBS=OFF` and `QUANT_TENSOR_RPC=ON` forced only
for its subtree, then restored. Without this, tensor-core's
`option(BUILD_SHARED_LIBS)` cache entry turns every Fusion library into a
DLL on the next configure (quant_math then fails to link: Tensor symbols
are not dllexported), and the RPC server symbol is not compiled at all.

Executables are named `fusion-*` (CMake targets match). The root
`install(TARGETS ...)` list was **not** extended for these tools —
integrator decision.

## Per-tool status

### Measuring category (priority 1)

| Tool | Status | Notes / exact gaps |
|---|---|---|
| `fusion-perplexity` | **Landed** | Sliding-window PPL over native `.quant` + Fusion tokenizer; multiple-choice (HellaSwag-style TSV) and WinoGrande-style CSV modes; `--json`. KL-divergence mode **not ported** (follow-up; needs dual-model chunk passes — base APIs allow it, no code written yet). |
| `fusion-bench` | **Landed** | PP/TG sweep (--pp/--tg lists, reps, warmup, md/csv/json/jsonl). Device/backend selection flags of the reference tool are **not offered** (no Fusion base equivalent; L2). |
| `fusion-batched-bench` | **Landed, TG caveat** | PP is a true batched forward `[pl, pp]`. TG measures batched single-token forwards because the base KV cache is batch-1 (Attention ignores cache for B>1) — batched GEMM token rate is real, KV-attention growth is not captured. True batched decode needs L2. |
| `fusion-imatrix` | **Landed** | Per-input-channel mean-square activations captured via exact manual forward (`fusion_common.h`); written as GGUF (tensor + `.imatrix`), `fusion-quantize --imatrix` consumes it; `--show` prints stats. o_proj input not captured (internal head concat, no hook in base). Reference chunked save/resume + legacy format not ported. |
| `fusion-fit-params` | **Landed** | Explicit Fusion estimator (file bytes + F32 KV/token + activation + logits buffers); prints `-c <n>` like the reference, `--print` breakdown. No `-ngl/-ts/-ot` (no device split in native format). Estimator constants are documented in-code, not calibrated against RSS. |
| `fusion-tuning` | **Landed (CPU)** | Sweeps Fusion GEMM kernels vs scalar reference (correctness gate + reps + warmup), emits best-per-size rows (text/`--json`). Reference Metal fa-vec tuner **not landed**: no Metal backend in base on this platform. |

### Remaining tools (priority 2)

| Tool | Status | Notes / exact gaps |
|---|---|---|
| `fusion-quantize` | **Landed** (GGUF→GGUF) | Via tensor-core `quant_tensor_quantize_chunk`; 1-D tensors stay FP; `--dry-run`, `--allow-requantize`, `--leave-output-tensor`, `--imatrix`. Per-architecture tensor rules (attn_v/output special-casing) **not ported** — that mapping is the L1 QuantArch layer. `--threads` accepted but chunking is serial. |
| `fusion-tokenize` | **Landed** | `-p/-f/--stdin`, `--ids`, `--show-count`; tokenizer from `--model-dir` (Qwen35 `tokenizer.json` or BPE `tokenizer.bin`). |
| `fusion-gguf-split` | **Landed** | Split by payload MiB (parts keep full KV + `general.split.*`), `--merge`, `--no-split <tensor>`. |
| `fusion-export-lora` | **Landed (delta form)** | Base-vs-tuned `.quant` delta per projection, full-rank or `--rank r` truncated SVD (deflated power iteration), GGUF `*.delta` / `*.lora_A` / `*.lora_B`. The reference adapter-file format does not exist at base (`adapters.h` forwards to not-yet-migrated `src/adapters`), so no adapter input is accepted — this is the honest equivalent, documented in the file header. |
| `fusion-cvector-generator` | **Landed** | Last-token hidden states via manual forward; mean-diff or PCA1 (power iteration, sign-oriented); GGUF `control_vector`. |
| `fusion-results` | **Landed** | Store prompt tokens+logits in GGUF; `--check` recomputes and reports NMSE (`mse(a,b)/mse(a,0)`) vs `--threshold`; model-path mismatch is a hard error (reference asserts). |
| `fusion-completion` | **Landed (reduced)** | stdin-line / `-p` greedy completion. Reference TUI, streaming UI and sampler/config surface need L5 — not ported; decoding is greedy argmax (documented in `--help`). |
| `fusion-cli` | **Landed (reduced)** | Single-process chat REPL (`/exit`, `/reset`); Qwen35 chat template when that tokenizer is loaded. Reference client/server split needs L3/L5 — not ported. |
| `fusion-rpc` | **Landed (server + client probe)** | tensor-core RPC server (`quant_tensor_backend_rpc_start_server`, proto 11.0.0) with enumerated devices, plus `--probe <endpoint>` client mode: remote allocation, data copy to server, remote add-graph compute, result verified locally (shared impl `rpc_client.h`). Round-trip tested two-process and via `fusion_rpc_roundtrip_test` (CTest `fusion-rpc-roundtrip`). See tools-gaps closure below. |
| `fusion-connect` | **Not landed (diagnostic only)** | Pinned tree `tools/connect/` contains **only** `CMakeLists.txt`: the tool is developed in a separate repo and only a prebuilt binary is downloaded at build time (opt-in, off by default). No source/protocol/tests exist to port; inventing one would fake interop. `fusion-connect` ships as a diagnostic that prints this evidence and refuses connection attempts (exit 2). Full file evidence below. |
| `fusion-tts` | **Landed (path wired; real voice blocked)** | Full real path wired through the landed `fusion_mtmd` audio/helper-gen APIs (voice/speaker selection, prompt decode, frame loop, WAV out) plus `--synthetic` smoke and `--caps` header probe. Real speech is **blocked by GAP-L4-TEXT-01**: the text-model runtime behind `fusion_mtmd_text` is still a clean-fail stub at this base, so the real path exits 2 and writes no audio. Real-voice verification pending that runtime + TTS weights. See below. |

## Naming rules obeyed

- Zero upstream library name in code, comments, or identifiers
  (verified by grep; the one initial violation in a header comment was
  fixed in the simplification pass).
- Tool executables are `fusion-*`; internal helpers live in
  `fusion_common.h` / `fusion_gguf.h`.
- **Wire-format exemptions** (container/protocol identifiers, unavoidable
  and functional): GGUF magic and `gguf_*` / `quant_tensor_*` tensor-core
  API names; KV keys `general.split.count`, `general.split.index`,
  `path_model`, `prompt`; tensor names `tokens`, `logits_calc`,
  `control_vector`, `output.weight`, `*.imatrix`, `*.delta`, `*.lora_A`,
  `*.lora_B`; tensor-core type names (`Q8_0`, `Q4_K`, `IQ2_XXS`, …);
  `RPC_PROTO_*` macros. All other strings are Fusion-authored.

## Exact missing dependencies (by slice)

- **L1 (runtime/model loading):** GGUF→`DenseModel` loading (would let
  `fusion-quantize` output feed measuring tools directly, and enable
  per-arch tensor rules via QuantArch); reference-tool `--model *.gguf`
  inputs throughout.
- **L2 (backend/batch runtime):** batched KV decode (batched-bench TG
  caveat), device selection for `fusion-bench`, RPC client.
- **L3 (server):** `fusion-cli` client/server split, `fusion-connect`
  replacement if ever adopted.
- **L4 (mtmd):** `fusion-tts` (audio models), any multimodal completion.
- **L5 (common):** shared arg parsing/logging/TUI that the reference
  tools all use; `fusion-completion`/`fusion-cli` TUIs and streaming.

No fake stubs were landed: every tool above either builds and runs
against base APIs, or is listed here as not landed with the reason.

## Smoke evidence (this slice, tiny local fixture, no downloads)

Fixture: locally generated 1-layer DenseModel (27,264 params, vocab 256)
+ trained BPE tokenizer, generated with a throwaway harness deleted
before commit.

- `fusion-perplexity -f calib.txt -c 64` → 1020 tokens, 1019 scored,
  PPL 663.24 (random-init weights; worse-than-uniform is expected),
  `--json` variant OK; `--mc`/`--winogrande` paths built (not value-tested
  on the random fixture beyond compilation).
- `fusion-bench --pp 32,64 --tg 16` → md/csv rows; `fusion-batched-bench`
  → table + jsonl; `fusion-fit-params --memory-mib 16` → `-c 512` clamped
  correctly, `--ctx-min` > max_seq_len error path verified.
- `fusion-tuning --sizes 32,64` → AVX2 kernels win, correctness-gated.
- `fusion-imatrix` write + `--show` round-trip (3 tensors, sane means);
  `fusion-quantize` dry-run and Q8_0 conversion (40960→10880 B on the
  delta fixture), requantize-without-flag refusal verified.
- `fusion-export-lora` rank 0 and rank 2 (nonzero delta) outputs read
  back via `fusion-imatrix --show`.
- `fusion-gguf-split` 7-part split → `--merge` → `--show` round-trip.
- `fusion-results` store + `--check` NMSE=0 pass; wrong-model check
  refused.
- `fusion-cvector-generator` PCA1 write (dim 32) read back.
- `fusion-tokenize --ids/--show-count`; `fusion-completion -p`;
  `fusion-cli` piped stdin.
- `fusion-rpc` starts and listens (1 CPU device, proto 11.0.0), killed
  after 3 s.

## Optimization passes

1. **Correctness** (commits `4fc63e7`, `69df62d`): build + smoke-run
   every tool; fixed along the way — perplexity last-token scoring
   off-by-one, fit-params ctx clamp, GGUF tensor-name stamping, F32
   traits identity conversion, tensor-core CMake cache scoping.
2. **Perf / measurement-code quality** (commit `d547678`): hoisted
   single-token buffers out of timed loops; imatrix capture path feeds
   the already-computed FFN hidden into `down_proj` (no duplicate GEMMs);
   perplexity bit-identical before/after.
3. **Simplification** (this pass): removed no-op `--temp-note` flag,
   dead plain-mode history code, unused tuning variable; fixed the one
   upstream-name leak in a comment; added this README.

## Tools-gaps closure (`slice/tools-gaps`, base `3d4b53d`)

Three gaps from the table above, investigated against the pinned upstream
tree `4f96610ea3b7f35e27e16664dd5f3ece21cde843` (read-only at `.ref/llama.cpp`
in the integrator checkout; HEAD verified `4f96610e`).

### 1. `fusion-connect` — investigated, not implementable from the pinned tree

File evidence (pinned tree):

- `tools/connect/` contains **exactly one file**: `CMakeLists.txt`
  (3302 bytes). No `.cpp`/`.h`, no protocol header, no test, no README.
- `tools/connect/CMakeLists.txt:1-2`: "developed in a separate repo,
  nothing is compiled here, we only download the prebuilt binary".
- `tools/connect/CMakeLists.txt:6-7,64-76`: the download is a CMake
  custom target running `scripts/connect-download.cmake` with repo
  `ggml-org/llama-connect`, tag cache var default `latest`, platform asset
  mapping (win-x64/linux-x64/linux-arm64/macos-arm64), and the server
  target optionally depends on the downloaded binary.
- `scripts/connect-download.cmake`: downloads a release asset
  (`.zip` on Windows, `.tar.gz` elsewhere) from
  `github.com/<repo>/releases/...`, retries 3x, skips if present.
- Root `CMakeLists.txt:139`: the option defaults **OFF**.

Conclusion: there is no source surface to translate to C++20. Writing a
client/relay from scratch would invent a wire protocol for an unseen
prebuilt binary — a fake capability. `fusion-connect` therefore ships as
**diagnostic only** (`connect.cpp`, no deps): `--help`/`--version`/
`--explain` print the evidence summary above (exit 0); any other argument
is refused with exit 2 and no network activity. Revisit only if the
external project's source is vendored into a future pin with a shippable
license. Loopback serving needs no relay: `fusion-rpc` + the model server
already cover it.

Smoke (this slice): `--explain` exit 0 with the evidence text;
`--server 127.0.0.1:9999` refused, exit 2; `--version` exit 0.

### 2. `fusion-tts` — path wired through landed `fusion_mtmd` audio APIs; real voice blocked, labelled

New `tools/fusion/tts.cpp` (target `fusion-tts`, needs `QUANT_FUSION_MTMD=ON`):

- **Real path** mirrors the reference TTS stage flow
  (`tools/tts/tts.cpp` @4f96610): require prompt + mmproj + backbone;
  `fusion_mtmd_gen_audio_get_info` must not be `NONE`; predefined-voice
  selection via `fusion_mtmd_gen_audio_voice_name/get_voice` (first voice
  default with warning, unknown voice lists options) or speaker cloning
  via `fusion_mtmd_helper_bitmap_init_from_file`; then
  `fusion_mtmd_helper_gen_audio` init/set_input/step_prompt/step_gen loop
  (server TTS-loop shape: copy prompt hidden state, sample backbone token
  with pipeline logit bias applied), `get_output` WAV write. Local sampler
  (greedy, or temp/top-k/top-p) replaces the missing shared sampler.
- **Honest blocker:** `fusion_mtmd_text_model_load_from_file` /
  `fusion_mtmd_text_init_from_model` are the L4 clean-fail stub
  (GAP-L4-TEXT-01, `src/fusion_mtmd/fusion_mtmd_text_glue.cpp` returns
  null) — the same contract `fusion_mtmd_cli` already fails with.
  `fusion-tts` therefore exits **2**, names GAP-L4-TEXT-01, and writes
  **no audio**. No chat-template layer exists in the tools yet, so `-p`
  is passed verbatim (pipelines needing a rendered "tts" template reject
  it via `set_input`). Real-voice verification is pending the L1/L2
  text runtime **and** real TTS weights; nothing here claims speech.
- **`--synthetic` smoke** (works today, no weights): deterministic sine
  PCM -> `fusion_mtmd_bitmap_init_from_audio` shape/flag checks, WAV16
  write, `fusion_mtmd_helper_get_media_meta` recognition of the written
  bytes, `fusion_mtmd_helper_resampler` 24k->16k output check. Output is
  a tone, explicitly labelled NOT speech / NOT model output.
- **`--caps <mmproj>`**: header-only `fusion_mtmd_get_cap_from_file`
  probe (vision/audio-in/audio-gen flags); missing files report all-zero
  with a warning, exit 0 as a diagnostic.

Smoke (this slice, `-j1`): `--synthetic --seconds 0.5 --rate 24000` PASS
(12000 samples, 24044-byte WAV, bitmap/meta/resampler verified); real path
with dummy model/mmproj files exit 2 with the GAP message and **no WAV
written** (verified absent); `--caps` on a missing file reports
`vision=0 audio_in=0 audio_gen=0` + warning.

### 3. RPC client — probe mode + round-trip test (was untested)

- `tools/fusion/rpc_client.h`: shared client probe. `rpc_init` -> device
  memory + buffer-type queries -> tensors allocated in **server** memory ->
  input copies to server -> add graph computed **on the server** ->
  result copied back and compared to the local expectation (tolerance
  1e-5; observed max err 0). Framed steps name the exact failure point.
- `fusion-rpc --probe <endpoint> [--probe-n N]`: client mode in the same
  tool binary; exit 0 only on a verified round-trip.
- `tests/test_fusion_rpc_roundtrip.cpp` (`fusion_rpc_roundtrip_test`,
  CTest `fusion-rpc-roundtrip`): starts the real tensor-core RPC server on
  a thread (127.0.0.1:50123, same entry point/devices as `fusion-rpc`),
  then runs the shared probe with bind retries.

Evidence (this slice, `-j1`): in-process test PASS (`free=4150247424
total=14917443584 n=64 max_abs_err=0 proto=11.0.0 devices=1`); two-process
run — `fusion-rpc` server on 127.0.0.1:50152 + separate
`fusion-rpc --probe` process PASS (`max_abs_err=0`), server log shows the
accepted client connection; probe against a dead endpoint
(`127.0.0.1:59999`) correctly FAILs at `rpc_init`, exit 1. Baseline
server-only smoke unchanged (1 CPU device, proto 11.0.0).

### Optimization passes (this closure)

1. **Correctness:** upstream-surface investigation first (connect file
   census + download script; TTS stage flow; RPC backend client API in
   `quant_tensor_rpc.h`), then build+run all three smokes; dead-endpoint
   and no-fake-WAV failure modes verified, not just happy paths.
2. **Perf:** TTS sampler exponentiates once per candidate and reuses the
   stored weights for top-p filtering and the weighted draw (was 3x
   `exp()`); logits copy buffer and hidden-state buffer are reused across
   frames; RPC probe does single-allocation copies.
3. **Simplification:** speaker `video_ctx` freed right after `set_input`
   consumes the reference; unused includes removed; no upstream tool
   filenames/library names in new code (grep-verified); this section
   replaces the stale "untested / not landed" claims in the table above.

Gate (this slice): configure `Ninja Release, QUANT_BUILD_TESTS=OFF,
QUANT_BUILD_TOOLS=ON, QUANT_TENSOR_CORE=ON, QUANT_FUSION_MTMD=ON`
(clang/clang++), build `-j1` targets `fusion-rpc fusion-connect
fusion-tts fusion_rpc_roundtrip_test`; run the three smokes above +
`ctest -R fusion-rpc-roundtrip` (1/1 passed). Grammar tests never run.

## Unknowns / integrator notes

- `fusion-batched-bench` TG numbers will change meaning once L2 batched
  KV decode lands — revisit then.
- `fusion-imatrix` output naming uses Fusion tensor names
  (`layers.N.…`); `fusion-quantize --imatrix` matches by GGUF tensor
  name, so GGUF models from other producers need their importance tensors
  named `<tensor>.imatrix` to line up.
- Fit-params estimator is a formula, not a measurement; calibrate
  constants against real RSS before trusting `-c` for large models.
- RPC client interop is now verified client<->server (tools-gaps closure
  above); cross-version protocol interop against other releases is not.
- `fusion-tts` real-voice output stays unverified until GAP-L4-TEXT-01
  lands with real TTS weights; the wired real path is compile- and
  contract-checked only until then.
