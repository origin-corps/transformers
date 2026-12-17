# Fusion model server — generation wiring (slice/server-generation + slice/server-loader + slice/kv-state)

Status: **generation works end-to-end for tiny FTINY001 test models,
for real GGUF text containers, and for native `.quant` (QUA1) containers
carrying the FQM1 metadata envelope** through the general loader.
`/completion` and `/v1/chat/completions` return real tokens produced by
the recorded graph on `quant::FusionExecutor`, sampled by the
fusion-common sampler over the seam context. Router mode is unchanged.
Unsupported containers/archs/tokenizer types/tensor wire types fail
loudly by name; no logits are ever fabricated.

## Wiring map (what changed)

| Server surface | Real engine behind it |
|---|---|
| `fusion_model_load_tiny()` (`model_shim_runtime.cpp`, legacy entry name) | Container dispatcher on magic: FTINY001 parser, `fusion_model_load_gguf()`, or `fusion_model_load_quant()` below |
| `fusion_model_load_quant()` (`model_shim_runtime.cpp`) | Native `.quant` loader: `quant::QuantReader` tensors (GGUF-named, dequantized F32) + FQM1 envelope (arch/tokenizer KV + wire dims) in the config blob → same `ModelWireFile` arch path as GGUF. Converter-written `.quant` files (`config_size=0`, flat, no metadata/vocab) fail loudly naming the missing envelope — they cannot boot a server context honestly. Proof: `test_server_quant_serving` (boot/tokenize/detokenize/greedy/checkpoint/state-seq on `.quant`) |
| Converter `.quant` via `quant_wire` writer (QW01 wire section, `src/adapters/quant_wire.*`) | **RESOLVED (integrator tip `98036ea`)**: `load_quant_container` dispatches QW01 wire-section files through `read_quant_wire_file` → `load_from_model_wire`; `quant_peek_info` reads arch/context/chat-template from wire metadata. Proof: `test_server_quant_serving` 40/40 (writer round-trip, peek arch/chat, boot, tokenize, greedy decode, checkpoint/state-seq on converter `.quant`) + live `fusion-model-server` binary probe on both fixtures: `/health` ok, `/completion` → `"fusion!"`, `/tokenize` → `229,153,132,107,108`, `/detokenize` → `"hi"`, slot save/erase/restore HTTP 200 (250740 bytes both), `/v1/chat/completions` → `"fusion!"` |
| `fusion_model_load_gguf()` (`model_shim_runtime.cpp`) | GGUF wire reader (`src/adapters/src/model_wire.cpp`) → `FusionFileManifest` + `MetadataCapture`; arch resolved via catalog/registry (`make_arch_model`); `quant::Vocab::from_metadata`; tensor payloads decoded to F32/I32 at load |
| `fusion_model_create_context()` GGUF | Landed arch builder graph recorded once with single-position ubatch (`n_tokens=1`); every named weight input validated against decoded buffers at startup |
| `fusion_model_process()` DECODE (tiny) | Recorded tiny graph on `quant::FusionExecutor` (`src/model/arch_executor.cpp`): `logits = scale(silu(rms_norm(mul_mat(out_w, tok_embd[token]))))` |
| `fusion_model_process()` DECODE (GGUF) | Per-sequence sequential single-position loop on `FusionExecutor` (slice/kv-state + slice/runtime-blockers): every position runs with `inp_embd` row (gathered `tok_embd` or caller embd) and `inp_pos=[absolute pos]`, prebuilt weight inputs, and per-seq KV cache + named state maps threaded in place with per-position snapshots for suffix rewind; logits stored only for output-flagged positions; position gaps still fail loudly by name |
| Executor state (slice/kv-state) | `FusionExecutorRunOptions` (`include/quant/arch_executor.h`): `state_in`/`state_out` named F32/I32 tensors (mutated inputs snapshotted after compute) and `kv_in`/`kv_out` per-`kAttn`-node K/V rows prepended/appended inside the executor |
| Executor → sampler feed | `fusion_context_set_logits()` (`include/context/fusion_context.h`, defined in `src/common/fusion_core_seam_bindings.cpp`) |
| `fusion_common_sampler_*` (`model_shim_sampling.cpp`) | `fusion_sampler_*` (`src/common/fusion_sampling.cpp`) over `fusion_core_seam_sampler_ops()`; shim params converted to `fusion_params_sampling` once per slot task |
| `fusion_common_tokenize/detokenize/token_to_piece` (`model_shim_common.cpp`) | `fusion_core_seam_vocab_ops()` (same bindings TU) over `quant::Vocab` |
| `fusion_common_init_from_params()` | Tiny loader + context factory; owns model/context in the init-result impl |
| `fusion_common_batch::get_sub_batch()` | Renders real token/pos/logits/seq arrays into the owned `fusion_model_batch_ext` stores |
| `fusion_mtmd_helper_get_capabilities` (shim) | Reports `chat`/`text_gen` for a loaded text model (was all-false, which made every completion endpoint return 501) |
| `fusion_common_chat_templates_get_caps` (shim) | Full honest caps object for the plain-transcript renderer (missing keys previously threw `out_of_range` on chat requests and on load) |

Linkage (`CMakeLists.txt`, server section): `quant_model_server` now
links `fusion-common`, `quant_inference` (seam bindings TU),
`quant_model_wire` (GGUF wire reader) and `quant_arch_models` (arch
catalog/factory/builders always; executor when
`QUANT_TENSOR_CORE=ON`). Without tensor core the server still builds
and GGUF models still load; decode then fails loudly naming the
missing executor. `QUANT_BUILD_FUSION_COMMON=ON` (default) is required.

Duplicate definitions removed from `model_shim_common.cpp`:
`glob_match`, `fs_validate_filename`, `fs_is_directory`,
`fs_write_atomic` and (on Windows) `wstring_to_utf8` are now provided
solely by fusion-common, which the server links.

## FTINY001 tiny container

All integers little-endian. Layout (also in `model_shim_runtime.h` and
generated by `tests/model_server_generation_smoke.py`):

```
char[8]  magic "FTINY001"
uint32   n_vocab, n_embd, n_ctx_train
uint32   bos_id, eos_id, eot_id (0xFFFFFFFF = none)
float    norm_eps, logits_scale
per token: uint32 text_len, text bytes, uint32 attr_bits
float[n_vocab*n_embd] tok_embd   (row per token)
float[n_vocab*n_embd] out_w      (row per output token)
```

The loader validates magic, header ranges, token-table bounds and
matrix finiteness; every rejection names the exact field. Vocab
semantics are `quant::Vocab` SPM: byte tokens (`<0xXX>` with the byte
attr) cover arbitrary prompt bytes, spaces tokenize through the SPM
metaspace escape. The smoke model uses identity embeddings and a
bigram `out_w`, so greedy generation is fully deterministic.

## GGUF general loader (slice/server-loader)

`fusion_model_load_tiny()` (legacy name kept for callers) dispatches on
magic: `FTINY001` → tiny loader, `GGUF` → `fusion_model_load_gguf()`,
anything else fails with `unsupported model container ... bad magic
(expected FTINY001 tiny test container or GGUF)`. The GGUF path:

1. Parses metadata + tensor table with the landed wire reader
   (`read_model_wire_file`, versions 2/3). Bad magic/version/truncation
   fails naming the rejected invariant.
2. Builds both loader views from the wire metadata: a
   `FusionFileManifest` for the arch loaders and a `MetadataCapture`
   for the vocab loader (integer token arrays stay i32-shaped there).
3. Decodes every tensor payload once to F32 (or I32): wire types
   F32(0), F16(1), Q4_0(2), Q4_1(3), Q5_0(6), Q5_1(7), Q8_0(8),
   Q8_1(9), Q2_K(10), Q6_K(14), BF16(30), I32(26). Any other wire type
   fails at load naming the tensor and wire type code (missing op:
   server-loader dequantizer). Decoded non-finite values also fail.
   The manifest records the *decoded* types so arch weight nodes are
   F32/I32, matching the executor's named-input contract.
4. Resolves `general.architecture` through the arch catalog
   (`arch_from_wire_name`, then `make_arch_model`). Unknown wire names
   and catalogued-but-unimplemented archs fail naming the arch (with
   registry status/wave/test-tag for the latter — the 20 implemented
   text archs load; the rest fail loudly, never a fake model).
5. Builds the vocab with `quant::Vocab::from_metadata`. Missing/none
   tokenizer models fail by name before that call; unsupported
   tokenizer models and pre-tokenizer families throw by name inside
   it. Vocab size must match the arch `vocab_size`/token list.
6. Exposes GGUF metadata on the `meta_*` surface (ordered stringified
   scalar/string entries; arrays stringify to empty) and
   `tokenizer.chat_template` (plus `.<name>` variants) through
   `fusion_model_model_chat_template`.

Decode honesty bound: the graph is still recorded with
`FusionUbatch{n_tokens=1, n_seq_tokens=1, n_seqs=1}` (the IR has no
KV-cache tensor), but since slice/kv-state each position is one
executor run (`inp_tokens`, `inp_pos` absolute position, prebuilt
weight inputs) with sequence history threaded explicitly: past K/V
rows are prepended at every `kAttn` node from the context KV cache
(appended back after the run), and named state inputs (zero-initialized
at context creation) are snapshotted from mutated inputs
(state_store/cpy write-backs) and fed back on the next run. Every
prompt position runs — output-flagged or not — because prompt
positions fold K/V and recurrent state into the sequence; only
logits storage stays output-only. Numerics: executor tests prove
step-loop == one-shot bitwise for SSM scan, gated delta net, conv
state_store, and causal attention with RoPE (see Evidence).
Multi-sequence batches run as sequential per-sequence loops on the
single-position graph (slice/runtime-blockers): per-seq KV cache +
named recurrent state + position count are keyed by `seq_id`, batch
positions group per sequence preserving per-sequence order, and
interleaved 2-seq outputs are bitwise identical to separate per-seq
runs (`tests/test_runtime_blockers.cpp`). Per-position snapshots of
(KV, named state, length) are kept per sequence: a suffix `seq_rm`
restores `snapshot[p0]` exactly (bitwise re-fold), full removal resets
the sequence, and head/interior removal returns false rather than
silently clearing state (recurrent state cannot be re-derived).
`fusion_model_state_seq_get/set_data_ext` + `..._get_size_ext`
serialize the snapshot list (FSQ1 little-endian blob) with a bitwise
round trip. Position gaps still fail loudly by name
(`missing op: KV/state rewind or gap`), as do no-cache attn nodes in a
single-position graph and `kWeight` inputs with no decoded buffer.
Graphs are recorded with `FusionArchCparams.inp_embd=true`: token
batches render gathered `tok_embd` rows and caller-supplied embd
batches (`batch->embd`, `token==nullptr`) feed raw rows — both bitwise
equal (`missing op: embd input` is resolved for GGUF; the tiny runtime
still rejects embd batches). `can_seq_rm` stays NO: see the
speculative proven bound below. The MTMD text glue keeps its
full-history replay path unchanged (it records multi-token ubatches
and passes no KV/state options).

## Optimization passes

- **OPT-SRVGEN-1 (graph/executor reuse):** the tiny graph is recorded
  once per context and one `FusionExecutor` is reused for every decode;
  only the `x` embedding row changes per token. Previously the runtime
  was a stub; a naive wiring would have re-recorded per token.
- **OPT-SRVGEN-2 (output-only execution + one-shot batch render):**
  `get_sub_batch()` renders token/pos/logits/seq arrays once per
  sub-batch into owned stores, and decode runs the executor only for
  positions flagged `output` — prompt positions that need no logits
  cost no executor run.
- **OPT-SRVGEN-3 (sampler built once):** the fusion-common sampler
  chain is constructed once per slot task and reused for every
  generated token (chain leaves, grammar state and penalty history
  persist on the real sampler, not rebuilt per sample).
- **OPT-SRVLOAD-1 (decode once at load):** GGUF payloads are decoded
  to flat F32/I32 buffers keyed by wire tensor name exactly once, in
  a single pass; the raw wire bytes are then released with the
  `ModelWireFile`. Decode hands the executor pointers into those
  buffers — weight data is never copied or re-decoded per token.
- **OPT-SRVLOAD-2 (graph + input map built once):** per context, the
  arch graph is recorded once and every referenced weight input is
  resolved (name, type, element count) into a prebuilt
  `gguf_weight_inputs` map at startup; unsupported graph inputs fail
  there, not mid-generation.
- **OPT-SRVLOAD-3 (single-position runs, output-only):** each decode
  copies only the small input map and updates two scalar slots
  (`inp_tokens`, `inp_pos`); non-output prompt positions never touch
  the executor, same output-only rule as OPT-SRVGEN-2.
  (Superseded for GGUF by OPT-KVSTATE-1 below; the FTINY001 tiny
  graph keeps OPT-SRVGEN-2.)
- **OPT-KVSTATE-1 (one recorded graph, per-position loop):** prompt
  ingestion and generation share the single recorded single-position
  graph and one executor per context; per position only the
  `inp_tokens`/`inp_pos` scalar slots change. Logits for prompt
  positions are computed by the run but discarded without seam/store
  work when the output flag is clear.
- **OPT-KVSTATE-2 (in-place aliased threading):** the context passes
  the same KV-cache/state-map objects as both `kv_in`/`kv_out` and
  `state_in`/`state_out`, so a step appends only the current
  position's K/V rows and writes back only mutated state tensors —
  no cache or state copies between tokens.
- **OPT-KVSTATE-3 (dirty-only snapshot):** the executor snapshots
  only named inputs that were actually cpy/state_store destinations
  (destination-pointer containment), never the weight inputs, so
  per-token state write-back costs proportional to state size, not
  model size. The tensor-context size estimate grows only by the
  past-K/V bytes actually threaded.

## Evidence

Build (Ninja, clang, Release, `-j1`, targeted target only):

```
cmake --build .ztmp/build-srvload --target fusion-model-server -j1   # PASS
```

FTINY001 generation smoke (`python tests/model_server_generation_smoke.py`)
— unchanged, still green:

```
[PASS] /health responds 200 in single-model mode
[PASS] GET / is still the UI-severed JSON error (404)
[PASS] POST /tokenize maps 'hi' to byte tokens h,i
[PASS] POST /completion returns real generated content 'fusion!'
[PASS] POST /v1/chat/completions returns real generated content 'fusion!'
generation smoke: all checks passed
```

GGUF generation smoke (`python tests/model_server_gguf_generation_smoke.py`,
new): builds a tiny synthetic GGUF text model in-test (single dense
layer, byte SPM vocab, zero attention-output/FFN-down weights so the
executed graph is exact, bigram `output.weight`), then:

```
[PASS] /health responds 200 in GGUF single-model mode
[PASS] GET / is still the UI-severed JSON error (404)
[PASS] POST /tokenize maps 'hi' to byte tokens h,i (BOS prefix optional)
[PASS] POST /completion returns real GGUF-generated content 'fusion!'
[PASS] POST /v1/chat/completions returns real GGUF-generated content 'fusion!'
[PASS] Q8_0 GGUF: greedy content is exactly 'fusion!'   (same weights Q8_0-encoded)
[PASS] unsupported tokenizer model fails loudly by name
[PASS] unknown arch wire name fails loudly by name
[PASS] bad container magic fails loudly by name
gguf generation smoke: all checks passed
```

(`/completion` evidence: `"content":"fusion!"`, `tokens_predicted:8`
= 7 chars + EOS, on both containers.)

Executor KV/state proofs (`tests/test_arch_executor.cpp`, slice/kv-state;
all comparisons bitwise `==`, tolerance 0):

```
case kvstate_ssm_scan_two_step ...      (two 1-token steps == one-shot 2-token scan; state_out == packed tail per step)
case kvstate_gated_delta_two_step ...   (two steps == one-shot 2-token run {28,80,20}; final state 20)
case kvstate_conv_state_store ...       (state_out snapshot == in-run state; step2 stores its last cols from fed-back state)
case kvstate_attention_prompt_generate ...  (4-token prompt + 4 greedy-generated tokens, RoPE absolute pos)
kvstate_attention generated sequence: 0 1 2 1 1 1 1 1
case kvstate_attention_oneshot8 ...     (step rows == one-shot 8-token causal rows, all 24 logits bitwise)
test_arch_executor: ALL OK
```

Nonzero-attention GGUF smoke (same script, `nonzero_history=True`
variant appended): identity q/k/v/output attention and gate/up/down
FFN; first generated token 'f' is keyed to prompt-history token 'y'
(weight 16), bigram chain weight 8, ':'->EOS fallback 0.01.
Expectations verified beforehand by an independent Python simulation
of the graph math (first-step margin 2x, later steps >100, control
EOS uniquely positive):

```
[PASS] nonzero-attention GGUF: greedy content is exactly 'fusion!'
[PASS] nonzero-attention GGUF control (no history trigger): greedy content is exactly ''
gguf generation smoke: all checks passed
```

MTMD glue regression (unchanged replay path): `fusion_mtmd_text_glue`
115 checks, 0 failures; `fusion_mtmd_runtime_verify` 59 checks,
0 failures (synthetic weights; real-weight probe env-gated/skipped).

Router smoke (`python tests/model_server_smoke.py --exe <build>`) —
9/9 PASS, unchanged behavior (`/health`, `/props`, `/models`, UI 404,
`/sw.js`, `/tokenize` error-without-model).

Negative paths (server exits 1, message names the rejection):

```
fusion_model_load_tiny: unsupported model container in '<path>': bad magic
  (expected FTINY001 tiny test container or GGUF)
fusion_model_load_gguf: GGUF tokenizer in '<path>': Vocab: unsupported tokenizer model '<name>' (...)
fusion_model_load_gguf: GGUF arch '<wire>' in '<path>': unknown architecture wire name (not in the arch catalog)
```

## Precise blockers (what is still NOT wired)

Resolved (kv-state wave + runtime-blockers): executor state write-back
(`FusionExecutorRunOptions` state map + KV cache), multi-token server
decode (sequential per-position loop threading KV/state, prompt
positions included), and per-sequence multi-seq decode with snapshot
rewind are wired — see the honesty bound and Evidence above.
Remaining blockers:

1. **Tensor wire types.** Every live GGUF wire type code decodes at
   load through the shared `quant/wire_dequant.h` decoder (F32, F16,
   BF16, I32, I8, I16, I64, F64, F8_E4M3, Q1_0, Q2_0, Q4_0, Q4_1,
   Q5_0, Q5_1, Q8_0, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, the
   IQ family, TQ1_0/TQ2_0, MXFP4, NVFP4), with arithmetic faithful to
   the pinned dequantize kernels (cross-checked in
   `tests/test_fusion_mtmd_text_glue.cpp`). Only the removed codes
   (4, 5, 31, 32, 33, 36, 37, 38 — block size 0 in the pinned type
   table) and out-of-range codes fail at load, naming the tensor and
   wire type code. Multimodal extra-tower tensors: TEXT models only
   through this loader regardless of wire type.
2. **Executor op gaps.** Ops outside the subset documented in
   `include/quant/arch_executor.h` fail loudly by name (`executor:
   unsupported op '<op name>' at node N`); recorded rope scaling,
   flash-attention head_dim alignment and state_store rollback
   replay (`n_rs_seq != 0`) likewise fail by name.
3. **Embedding-input batches (resolved, slice/runtime-blockers).**
   GGUF graphs record with `inp_embd=true`; `batch->embd` rows (raw or
   rendered by `fusion_common_batch::get_sub_batch` for homogeneous
   embd batches) and gathered `tok_embd` token rows both feed the
   executor, bitwise equal. The tiny FTINY001 runtime still rejects
   embd batches by name.
4. **ENCODE batches (proven bound, rechecked on integrator tip
   `698df31`).** Fail loudly (`missing op: encode graph`). No server
   route issues ENCODE batches in this tree, and there is no encode
   recording surface in the server runtime: graphs record as
   single-position *causal* decode (`FusionArchCparams` has no encode
   mode; builders do set `t_embd`, and the MTMD glue records
   multi-token non-causal graphs for media chunks, but the server
   ENCODE contract — non-causal multi-token recording plus pooling
   (`fusion_model_get_pooling_type` is NONE here) and embedding
   storage — has no implementation or consumer to wire to. A
   causal single-position pass relabelled ENCODE would fake the
   semantics, so it is not shipped.
5. **Speculative decoding (proven bound, rechecked on `698df31`);
   prompt checkpoints (resolved).** State prerequisites now exist and
   are proven bitwise (per-seq snapshot suffix rewind; FSQ1
   `state_seq_get/set_data_ext` round trip; slot state *files* below),
   but the speculative engine itself is still DEFERRED-CORE in
   fusion-common (`include/fusion/common/fusion_speculative.h`,
   `src/common/fusion_speculative.cpp` — `fusion_speculative_process`
   is not implemented there at all): the shim's
   `fusion_common_speculative_process` returns false, so advertising
   PART/FULL from `fusion_common_context_can_seq_rm` would create a
   spec context whose every decode throws
   `failed to process speculative batch`. It stays honest NO (warns
   and runs non-speculatively) until the core engine lands.
   Prompt checkpoints are fully wired on GGUF contexts:
   `fusion_common_prompt_checkpoint::update_tgt/update_dft` capture
   FSQ1 blobs and `load_tgt/load_dft` now install them via
   `state_seq_set_data_ext` (null draft loads trivially; tampered
   blobs are rejected without mutating the context) — checkpoint
   restore after load, cross-context, is bitwise
   (`tests/test_runtime_blockers.cpp` §7). Slot state save/load
   *files* are implemented (arch containers GGUF/.quant): FSQF header +
   packed tokens + FSQ1 blob, returning the payload end offset the
   server uses to seek checkpoint appendices; continuation after a
   file restore is bitwise equal to the original run
   (`tests/test_runtime_blockers.cpp` §6). Tiny/other runtimes still
   report unsupported by name.
6. **Chat templates (resolved for Jinja, slice/runtime-blockers).**
   When the model ships `tokenizer.chat_template` or an explicit
   override is given, `model_shim_chat.cpp` renders through the real
   fusion-common Jinja engine (`fusion_chat_templates_init/apply` in
   `src/common/fusion_chat.cpp`), with caps converted
   `fusion_json -> fusion_common_json`; template-less models keep the
   plain `role: content` fallback unchanged. Legacy non-Jinja
   templates remain deferred to the chat-parse slice (`--no-jinja`
   falls back to the plain transcript in the shim).
7. **Adapters (resolved, slice/runtime-blockers).** LoRA loads GGUF
   (`<target>.lora_a`/`.lora_b`) and minimal F32 safetensors adapters
   and applies merged weights `W' = W + scale * B@A` as per-context
   patched copies; unknown targets/shape mismatches fail loudly by
   name, and any adapter change clears per-seq KV/recurrent state.
   Proven bitwise against a reference model with manually merged
   weights (`tests/test_runtime_blockers.cpp`).
8. **Native `.quant` (QUA1) serving (dual-section; landed on the
   unioned tip).** Startup dispatch (`fusion_model_load_tiny` magic
   routing + `fusion_model_load_quant`), router peek, tensor decode,
   and D-45 integrity are wired. `load_quant_container` accepts
   `.quant` files carrying **either** metadata section:
   (a) the **FQM1 envelope** in the config blob (GGUF-KV metadata +
   per-tensor wire dims JSON; tensors via `QuantReader`), or
   (b) a converter-written **QW01 wire section** (hf-quants format,
   `QUANT_FLAG_WIRE_SECTION`): when no FQM1 envelope is present the
   loader falls back to `read_model_wire_file` (QUA1 sniff → wire
   reader) and serves the resulting `ModelWireFile` through the
   exact GGUF arch path (`load_from_model_wire`, kind `kQuant`).
   Bare flat `.quant` files carrying **neither** section still fail
   loudly by name (`missing op: .quant container metadata section:
   no FQM1 metadata envelope … and no QW01 wire section …`).
   What bare QUA1 carries **today** (live code:
   `include/quant/quant_format.h`, `src/codec/quant_format.cpp`,
   `DenseModel::save` in `src/model/model.cpp`): header
   `{magic, version, flags(bit0=D-45 tag), config_size}` + opaque
   config blob (`DenseModel` writes a raw `TransformerConfig`:
   vocab/hidden/layers/heads/ffn/`max_seq_len`/...); format table
   `{block_id, format u8, cb_bytes}` per block; tensor table
   `{name_len, name, block_start, num_blocks}` per tensor — **no
   dims/shape/dtype fields** (`TensorEntry` has none; `read_tensor`
   reconstructs flat `[numel]`); block payloads
   `{num_weights, codebook, indices}`. Peek (`quant_peek_info`,
   E-122): FQM1 metadata first, else QW01 wire-section metadata via
   `quant_wire_peek_info()` (hf-quants helper; arch/context/chat
   without tensor materialization), else the bare-flat
   (`general.architecture` + `<arch>.context_length` +
   `tokenizer.chat_template` presence), else the bare-flat
   `TransformerConfig.max_seq_len` fallback. Peek additionally
   resolves `clip.has_vision_encoder`/`clip.has_audio_encoder`
   (GGUF bool KV, FQM1 metadata, QW01 wire metadata) into
   `fusion_common_gguf_info` and the router meta: present-true keys
   OR into `/models` input modalities and emit `has_vision`/
   `has_audio` model_info fields; absent keys stay false/absent
   (accurate default, never synthesized). Proven in
   `tests/test_runtime_blockers.cpp` §8 (bare fixture: parse +
   integrity + peek, dual-section loud fail) and §9 (converter
   fixture written with `write_quant_wire_file`: boots, decode
   bitwise == GGUF path, FSQ1 checkpoint capture/load bitwise,
   peek arch/context/chat from QW01 metadata). Server surfaces
   treat `.quant` as first-class throughout: hosted models-dir
   discovery accepts `.quant`, `/res/models` reports
   `format:"quant"` from QUA1 magic, loaded-model props OR
   wire-declared clip vision/audio into input modalities, shim
   speculative detection delegates to the QUA1-aware common
   detector (E-121), and QW01 `.quant` LoRA adapters apply via
   the wire reader (§12). Remaining proven gap outside the server
   load path: `fusion_mtmd_text_glue` still rejects native
   `.quant` text models by name (its loader is GGUF-only; server
   text serving uses this shim path, mmproj `.quant` dispatch is
   separate).

## Multimodal `.quant` serving — final state (server-tests slice)

Proven live on the real `fusion-model-server` binary with synthetic
fixtures (in-process equivalents in `test_server_quant_serving`):

- Text `.quant` (FQM1 and QW01): `/health`, `/completion` (greedy
  `"fusion!"`), `/tokenize`, `/detokenize`, slot save/erase/restore
  HTTP (250740 bytes both), `/v1/chat/completions` text — all 200.
- Router peek: `clip.has_vision_encoder` in FQM1 envelope / QW01 wire
  metadata resolves `has_vision=true` (in-process peek checks) and
  the router `/models` path ORs it into input modalities
  (`c15af6a`, `test_runtime_blockers` §10).
- mmproj sidecar: tiny MLP `.quant` (MTMDQ1 manifest via
  `fusion_mtmd_quant_manifest::serialize`, projection_dim=260)
  written + parsed back in `test_server_quant_serving` (vision KV,
  projector type, tensor numel/finite checks pass).
- `/models` listing `details.format` now reports `"quant"` for
  `.quant` paths (was hardcoded `"gguf"`; fixed in `model_context.cpp`).

**Named blocker G-SHM-MTMD — RESOLVED (runtime slice):** the real
`fusion_mtmd` library is now wired into the server shim under
`QUANT_FUSION_MTMD=ON`: the stub TU is excluded, `model_shim_mtmd.h`
includes the real headers, and `model_shim_mtmd_real.cpp` implements
only the server-specific overloads (`fusion_model*` init/caps via a
glue text model built from the model path, shim decode-callback
contract, log bridge). Default OFF keeps the loud stubs unchanged.
`.quant` (MTMDQ1 + QW01 text via the glue wire branch) and `.gguf`
mmproj sidecars both load through the real loader. The glue gained
a QW01 text branch (`load_from_quant_wire_file`); bare/FQM1 text
loud-fails there by name. Shim `fusion_common_speculative_process`
now performs a real decode when no speculative engine exists (it
is the server's MTMD image-chunk decode path and previously
returned false unconditionally).
Proven: `test_runtime_blockers` §13 (in-process shim boundary:
caps/memory-usage equality, init, tokenize, batch encode,
decode-callback rows finite, GGUF-twin shape equality with
payload parity) and live `fusion-model-server` boot with QW01
text + MTMDQ1 mmproj (and GGUF mmproj twin): `/health` 200,
`/props` modalities `{vision:true, video:true, audio:false}`,
`/models` format `quant`, image `/v1/chat/completions` 200.
Remaining proven gap: a single GGUF *text* file cannot satisfy
both loaders simultaneously for non-square tensors — the server
shim loader reverses wire dims (`fusion_dims_from_wire`) while
the vendored tensor-core GGUF reader + glue pass stored dims
verbatim (quant_gguf.cpp read/write symmetric). QW01 `.quant`
text (wire section, dims authoritative) sidesteps it and is the
proven live path; aligning the glue to spec-reversed dims is
mtmd-field work (their fixtures encode the verbatim convention).

UI severance is untouched: `GET /` remains the 404 JSON error.
