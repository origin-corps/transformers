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
| `fusion-rpc` | **Landed (server)** | tensor-core RPC server (`quant_tensor_backend_rpc_start_server`, proto 11.0.0) with enumerated devices. Client interop untested (no client tool in base). |
| `fusion-connect` | **Not landed** | The reference `connect` tool has **no source in the pinned tree** — it is an externally developed prebuilt binary downloaded at build time (see its CMakeLists). Nothing to translate; adoption is a product decision, not a port. |
| `fusion-tts` | **Not landed** | Needs mtmd audio models (L4 slice) plus the L1 runtime to load them. Exact missing deps: L4 mtmd audio encoders/decoders, L1 model loading. |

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

## Unknowns / integrator notes

- `fusion-batched-bench` TG numbers will change meaning once L2 batched
  KV decode lands — revisit then.
- `fusion-imatrix` output naming uses Fusion tensor names
  (`layers.N.…`); `fusion-quantize --imatrix` matches by GGUF tensor
  name, so GGUF models from other producers need their importance tensors
  named `<tensor>.imatrix` to line up.
- Fit-params estimator is a formula, not a measurement; calibrate
  constants against real RSS before trusting `-c` for large models.
- RPC client interop against a real client is unverified (server-only
  smoke).
