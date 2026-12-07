# fusion_mtmd runtime verification

Status: verification path built on `slice/mtmd-runtime` (base integrator
`3d4b53d`), with the GAP-L4-TEXT-01 text glue implemented on
`slice/text-glue` (base `5c707c0`). This document distinguishes, per area,
what is **verified**, what is verified only with **synthetic weights**, and
what is still **unverified**. No real-weight pass is claimed anywhere
below: there are no mmproj weight files on this host, and none are
committed.

## Summary counts

| Area | Count | Status |
|---|---|---|
| Projector model source files compiled into `fusion_mtmd` | 73 | compiled (pre-existing) |
| Projector graphs executed end-to-end (synthetic weights) | 5 types in 4 files | **synthetic-verified** |
| Projector types with token-count formula checked | 94 of 100 | **shape-verified** (formula level) |
| Projector name-map entries round-tripped | 99 of 99 | **verified** |
| Real mmproj weight files executed | 0 | **unverified** (blocked, see below) |
| Text-model glue (`fusion_mtmd_text_*`) real backend | 1 tiny GGUF path | **synthetic-verified** (GAP-L4-TEXT-01 filled; F32/I32 and quantized files in the 20 implemented archs dequantize on load; see below) |

Harness: `tests/test_fusion_mtmd_runtime_verify.cpp` ->
exe `fusion_mtmd_runtime_verify` (CTest `fusion_mtmd_runtime_verify`),
wired in `src/fusion_mtmd/CMakeLists.txt` next to the media smoke test.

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

The other 69 model files (73 total minus the 4 files exercised above)
are **compiled only** — neither synthetic-executed nor real-executed. Extending coverage means adding a
provisioning case per graph family to the same harness (the generic
layer/patch provisioning helpers already cover the common ViT shapes;
bespoke graphs need their extra tensors provisioned).

Last run on this host: `59 checks, 0 failures`,
`SYNTHETIC_VERIFIED=5 SHAPE_TYPES=94 NAME_MAP=99 REAL_WEIGHT_VERIFIED=0`,
plus the pre-existing `fusion_mtmd_media_smoke` still passing.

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
name-map *strings*. It does not execute the other 94-5 types' graphs.

## Optimization passes applied to the verification path

1. **Shared backend/scheduler**: one `fusion_mtmd_backends` serves all
   cases; the subcontext graph-signature cache reuses the reserved
   compute buffer for same-shape graphs. Observed: 0 unexpected
   reallocs across the 5 cases * 3 encodes.
2. **Tiny dims, single layer**: patch 16 / width 32 / 1 layer keeps every
   graph at 47-60 nodes and each encode at millisecond scale, instead of
   real widths (the numerics checks are width-independent).
3. **Cheap deterministic fill + pre-sized outputs**: one xorshift stream
   per tensor (O(n), no per-element RNG construction) and the output
   vector is pre-sized to `n_mmproj_embd * n_tokens` before encode, which
   is the subcontext contract for copying embeddings out (an empty
   output vector would silently skip the copy).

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
a missing backbone still exits 2 at load. `fusion_mtmd_cli` likewise
loads the tiny text model and fails honestly at projector load (exit 1);
its generation loop remains unimplemented in the front-end (named, not
a glue gap).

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
publisher mmproj: an MLP-projector CLIP mmproj (llava graph), a GEMMA3
SigLIP mmproj, an IDEFICS3 mmproj, a QWEN2VL merger mmproj, and a
VOXTRAL audio mmproj — each paired with its matching text checkpoint.
Shapes need no separate specification: they come from the files' own
`clip.*` keys at load time, and the loader rejects mismatches.

## How to run (this host, -j1)

```
cmake -S <wt> -B <build> -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_SHARED_LIBS=OFF -DQUANT_TENSOR_CORE=ON \
      -DQUANT_TENSOR_BUILD_TESTS=OFF -DQUANT_TENSOR_BUILD_EXAMPLES=OFF \
      -DQUANT_BUILD_ADAPTERS=ON -DQUANT_FUSION_MTMD=ON
cmake --build <build> --target fusion_mtmd_runtime_verify fusion_mtmd_text_glue -j1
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
