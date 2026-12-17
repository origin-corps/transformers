# HF checkpoint format adapters (input-side)

Branch `slice/hf-quants` from integrator `122fb35`. Third-party Hugging Face
checkpoints in packed quantization formats are supported through clean-room
C++20 dequantizer adapters in **`third_party/quant-format-adapters/`**
(library target `quant_format_adapters`), linked by the HF converter
(`quant_model_wire`, `src/adapters/src/hf_model_converter.cpp`).

**Framing (operator-ordered): these are adapters, not Fusion formats.**
Every adapter dequantizes one packed checkpoint weight to plain F32 in HF
Linear layout `[out, in]`, which then feeds the landed converter pipeline
and lands in **existing** Fusion representations (GGUF wire types via the
landed quantize paths, or the native 138-format ladder where the converter
already writes it). **No entries were added to `FORMAT_COUNT=138`
(`include/quant/types.h`) and no new GGUF wire type codes were created.**
Zero third-party code is vendored; per-format spec provenance, supported
layouts, assumption tags and proven blockers live in
`third_party/quant-format-adapters/README.md`. Licence verdicts in
`docs/alternatives-ideas-closure.md` stand (ideas/specs from `.ref` only).

## Source format → Fusion target mapping

| Source checkpoint format | Adapter (subdr) | Trigger in `config.json` | Output feeding converter | Fusion target |
|---|---|---|---|---|
| GPTQ 2/3/4/8-bit (AutoGPTQ/GPTQModel) | `src/gptq/` | `quantization_config.quant_method == "gptq"` (`bits`, `group_size` incl. −1, `sym`, `desc_act`/`g_idx`, `checkpoint_format` gptq/gptq_v2) | F32 `[out, in]` per linear | existing wire/native types via converter |
| AWQ 2/3/4-bit (`gemm` packing) | `src/awq/` | `quant_method == "awq"` (`bits`, `group_size`, `zero_point`, `version == "gemm"`) | F32 `[out, in]` per linear | existing wire/native types via converter |
| AWQ 4-bit (`gemv` packing) | `src/awq/` | `quant_method == "awq"`, `version == "gemv"`, `bits == 4` | F32 `[out, in]` per linear (row-wise identity packing; padded scales row stride honored) | existing wire/native types via converter |
| AWQ 4-bit (`gemv_fast` packing) | `src/awq/` | `quant_method == "awq"`, `version == "gemv_fast"`, `bits == 4`; per-linear I16 `qweight` `[out/4, in]`, transposed F16 `scales`/`qzeros` `[padded_groups, out]` | F32 `[out, in]` per linear (`code·scale + qzero_value`, `pack_intweight` permutation inverted exactly) | existing wire/native types via converter |
| bitsandbytes 4-bit NF4 | `src/bnb-nf4/` | `quant_method == "bitsandbytes"`, `load_in_4bit`, `bnb_4bit_quant_type == "nf4"`, optional `bnb_4bit_use_double_quant` | F32 `[out, in]` per linear (blocksize 64 absmax; checkpoint `quant_map` wins over built-in NF4 table) | existing wire/native types via converter |
| bitsandbytes 4-bit FP4 | `src/bnb-nf4/` | same, `bnb_4bit_quant_type == "fp4"` | F32 `[out, in]` per linear (built-in e2m1 table fallback) | existing wire/native types via converter |
| bitsandbytes 8-bit (LLM.int8) | `src/bnb-nf4/` | `quant_method == "bitsandbytes"`, `load_in_8bit`; per-linear `.weight` I8 + `.SCB` row absmax (+ optional `.weight_format`) | F32 `[out, in]` per linear (`code * SCB[row] / 127`) | existing wire/native types via converter |
| FP8 safetensors (E4M3FN / E5M2) | `src/fp8/` | `F8_E4M3`/`F8_E5M2` tensor dtypes, optional `quant_method == "fp8"` + `weight_block_size`; sidecars `.weight_scale`, `.weight_scale_inv`, `.scale` | F32 per tensor (direct decode or scalar/per-row/block-grid scaled) | existing wire/native types via converter |
| EXL3 classic trellis + q4nx/r4nx | `src/exl/` | `quant_method` naming exl3/exllamav3, or `.trellis` tensors present; per-linear `.trellis` + `.suh`/`.su` + `.svh`/`.sv` (at most one of `.mcg`/`.mul1`/`.q4nx`/`.r4nx` markers); in/out multiples of 128 | F32 `[out, in]` per linear (codebook decode → tile perm → 128-block Hadamards → suh/svh scales) | existing wire/native types via converter |
| EXL3 token-embedding trellis | `src/exl/` | `<embed>.trellis` 2-D `[vocab, groups·(1+16K)]` + `<embed>.signs` `[groups, 256]` | F32 `[vocab, hidden]` embedding (mul1 rings → FWHT-256 → signs, trimmed to hidden) | existing wire/native types via converter |
| NVFP4 compressed-tensors / ModelOpt | converter-internal repack (`hf_model_converter.cpp`) | `quant_algo` NVFP4/W4A16_NVFP4, or `quant_method == "compressed-tensors"` with `format`/`moe_quant_format`/`config_groups` naming `nvfp4-pack-quantized`, or any `quantized_layers` algo ending NVFP4 | packed wire type 40 verbatim repack (super-blocks `[4x UE4M3 scales, 32 qs bytes]`, 36 B / 64 elems) + F32 `.scale`/`.input_scale` sidecars; experts merged eid-major; Q/K RoPE permute for permute_qk specs | wire type 40 (pre-existing code, no new codes) |
| EXL2 / QTIP | — | `quant_method`/`quant_format` naming exl2/qtip | — (loud failure, proven blocker) | — |
| Unsloth QLoRA 4-bit | → bitsandbytes NF4 row above | BNb config as above | F32 `[out, in]` | existing types via converter |

Detection is loud by name: unsupported `quant_method` values, unknown AWQ
versions, missing side tensors, and `.trellis` tensors without suh/sv (or
signs, for embeddings) sidecars all fail the conversion with the format
named in the error. The applied adapter is recorded in
`HfConversionReport.quant_adapter` (`"gptq"`, `"awq"`, `"awq-gemv"`,
`"awq-gemv-fast"`, `"bitsandbytes-nf4"`, `"bitsandbytes-fp4"`,
`"bitsandbytes-8bit"`, `"fp8"`, `"exl3"`, `"nvfp4"`). FP8 activation-scale sidecar tensors are consumed and recorded in
`report.skipped_tensors` (never silently dropped, never applied to weights).

### Assumption-tagged items (honest limits)

- AWQ 2/3-bit (`gemm`) uses the interleave-halves generalization of the
  proven 4-bit order `[0,4,1,5,2,6,3,7]`. Searched `.ref/autoawq`
  (`quant_utils.py` hardcodes 4-bit; `packing_utils.py` reverse order is the
  fixed 8-list), `.ref/awq` (llm-awq asserts `w_bit == 4`), GPTQModel's AWQ
  processor, and `.ref/mlx-lm` (accepts only 4-bit): no pinned 2/3-bit AWQ
  packing evidence exists, so 2/3-bit stays assumption-tagged.
- Resolved by later pinned evidence (no longer assumption-tagged): GPTQ
  3-bit word-boundary packing now matches GPTQModel's scalar
  `_unpack_rows_3bit`/`_unpack_cols_3bit` (10-1-10-1-10 layout, identical
  to the LSB-first bitstream; planar `gptq_p` remains unsupported), and the
  bitsandbytes nibble order (even index high) now matches
  `.ref/bitsandbytes` `backends/default/ops.py` pack/unpack lines. The
  NF4/FP4 built-in codebooks are used only when the checkpoint omits
  `quant_map`.

### Proven blockers (full evidence in the adapters README)

EXL2 (no reader/spec in any clone — only tensor-name forwarding to a CUDA
extension in GPTQModel), QTIP (no codec spec in `.ref`, only paper pointers
in `.ref/exllamav3/README.md:269-277`), GPTQ planar `gptq_p` (different
3-bit layout, rejected by name), EXL3 160-dim n-gram hash tables (bias-row
module type outside converter architectures).

## Unsloth Dynamic (UD) GGUF disposition — no new codes

**Bottom line.** `UD-Q*` / `UD-IQ*` names are recipe/artifact names, not
new GGUF type codes. GGUF stores one existing wire type per tensor. A UD
GGUF needs no Fusion adapter and no `FORMAT_COUNT`, GGUF, or native-format
addition; landed reading decodes each tensor by its stored type. A name such
as `UD-Q4_K_XL` cannot tell you every tensor's type. Inspect the artifact's
GGUF tensor type table. No `UD-Q4_K_XL` alias is added to Unsloth
`ALLOWED_QUANTS` for re-quantizing an F16 checkpoint.

### Verified Unsloth evidence

Reference checkout `.ref/unsloth`, commit
`8fe88b79644f22ef2b040d914f90800cee4deed7`, verified `LICENSE` (Apache
License 2.0), `COPYING`, remote `https://github.com/unslothai/unsloth.git`.
No Unsloth Python/Triton code is pasted or vendored; evidence is clean-room
documentation. In current Unsloth `unsloth/save.py`:

- `ALLOWED_QUANTS` lines 235-261 lists existing outputs including `q8_0`,
  `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q4_k_s`, `q4_k_m`, `q4_k`, `q5_k_s`,
  `q5_k`, `q5_k_m`, `q3_k_s`, `q3_k_m`, `q3_k_l`, `q2_k`, `q2_k_l`,
  `q3_k_xs`, `q6_k`, `f16`, `bf16`, `f32`, `not_quantized`, `fast_quantized`,
  `quantized`; `IMATRIX_QUANTS` 263-275 lists `iq1_s`, `iq1_m`, `iq2_xxs`,
  `iq2_xs`, `iq2_s`, `iq2_m`, `iq3_xxs`, `iq3_s`, `iq3_m`, `iq4_nl`,
  `iq4_xs`. `_check_quant_method` 278-293 validates those names.
- `_normalize_quantization_methods` 4641+ feeds Unsloth's export-size
  estimator; it creates no `UD-Q* -> new type` conversion. `save_to_gguf`
  separately normalizes `not_quantized`, `fast_quantized`, `quantized`, and
  `None`; `not_quantized` uses model dtype, `fast_quantized -> q8_0`,
  `quantized -> q4_k_m`. `q4_k` / `q5_k` are aliases listed by Unsloth,
  not UD types.
- `save_to_gguf` 3070+ delegates to `unsloth_zoo.llama_cpp.quantize_gguf`,
  which invokes `llama-quantize`. Hooks include `--tensor-type`,
  `--output-tensor-type`, `--token-embedding-type`, `--imatrix`, all
  choosing existing types. Unsloth `q2_k_l` is listed as a recipe/preset,
  not a new code. `_COARSE_GGUF_QUANT` 5919 recognizes `ud-` only for a
  packed-GGUF LoRA re-quantization warning.
- `_check_quant_method` points IQ callers to `imatrix_file`. `imatrix_file`
  accepts a local file or `True`; `True` resolves `imatrix_unsloth.dat`,
  `imatrix_unsloth.gguf`, `imatrix_unsloth.gguf_file`. Public Unsloth GGUF
  helpers expose `imatrix_file`; internal `save_to_gguf` forwards `imatrix`.

### Family map; not a fabricated per-tensor recipe

| UD name family | Disposition using existing types; exact per-tensor map must come from artifact |
|---|---|
| `UD-Q4_K_*`, `UD-Q4_K_M`, `UD-Q4_K_XL` | `Q4_K` family; `XL`/suffixes can mean selective extra per-tensor upcasts; `IQ4_NL`, `Q5_K`, `Q8_0`, `MXFP8`, `MXFP4`, `FP8`, etc. may occur in model-specific recipes |
| `UD-Q5_K_*`, `UD-Q5_K_M`, `UD-Q5_K_XL` | `Q5_K` family; selective higher/lower per-tensor existing types; documented Qwen4 `UD-Q5_K_M`: Engram `Q5_1`, MTP `Q6_K` |
| `UD-Q3_K_*`, `UD-Q3_K_M`, `UD-Q3_K_XL`, `UD-Q3_K_XS`, `UD-Q3_K_S`, `UD-Q3_K_L` | `Q3_K` family; selective existing-type per-tensor overrides; no new `Q3_K_XL` code |
| `UD-Q2_K_XL`, `UD-Q2_K_*` | `Q2_K` family; `XL` means extra selective preservation; model-specific mixes |
| `UD-Q6_K_XL`, `UD-Q6_K_*`, `UD-Q8_K_XL`, `UD-Q8_K_*` | `Q6_K` / `Q8_0` family where the artifact says so; `Q8_K` is not invented; `XL` does not create a type |
| `UD-IQ1_S`, `UD-IQ1_M`, `UD-IQ1_XS`, `UD-IQ1_XXS`, `UD-IQ1_XXXS`, `UD-IQ1_XL` | `IQ1_S` / `IQ1_M` family plus selective existing-type upcasts; documented component examples `IQ4_NL`, `Q4_K`, `Q5_K`, `Q6_K`, `MXFP8`, `MXFP4`, `Q8_0`, `FP8`, `BF16`; imatrix normally |
| `UD-IQ2_XXS`, `UD-IQ2_XS`, `UD-IQ2_S`, `UD-IQ2_M`, `UD-IQ2_XL` | matching `IQ2_*` base; `XL`/other suffixes are recipes; imatrix |
| `UD-IQ3_XXS`, `UD-IQ3_XS`, `UD-IQ3_S`, `UD-IQ3_M`, `UD-IQ3_XL`, `UD-IQ3_K`, `UD-IQ3_K_S`, `UD-IQ3_K_M` | matching `IQ3_*` base where present; no assumption every suffix maps uniquely; imatrix |
| `UD-IQ4_XS`, `UD-IQ4_NL`, `UD-IQ4_XL`, `UD-IQ4_K`, `UD-IQ4_K_S`, `UD-IQ4_K_M` | `IQ4_XS` / `IQ4_NL` base where present plus selective existing upcasts; documented Qwen4 `UD-IQ4_XS/NL`: Engram `IQ4_NL`, MTP `Q5_K`; imatrix if actual type requires |

Known relevant existing types include `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`,
`Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K_S`, `Q3_K_M`, `Q3_K_L`, `Q4_K_S`,
`Q4_K_M`, `Q5_K_S`, `Q5_K_M`, `Q6_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`,
`IQ2_XS`, `IQ2_S`, `IQ2_M`, `IQ3_XXS`, `IQ3_XS`, `IQ3_S`, `IQ3_M`,
`IQ4_XS`, `IQ4_NL`, `MXFP4`, `MXFP8`, `FP8`, plus Fusion's other landed
types. Unsloth Dynamic 2.0 states every possible layer can vary; combinations
differ per layer and per model; recipes are model-specific. It publishes no
universal per-tensor map. Component-level documented examples do not imply a
general UD algorithm. Exact maps for Qwen4 / DeepSeek / Gemma / Llama etc.
must not be invented.

### Calibration recipe: available vs proven gap

1. Convert full-precision model to F16/BF16/F32 GGUF.
2. Run Fusion-pinned `llama-imatrix`
   (`.ref/llama.cpp/tools/imatrix/README.md` lines 1-47): `-m model.gguf`,
   `-f calibration.txt`, `-o imatrix.gguf`, `-ngl`, `--chunks`, `--chunk`,
   `--output-format gguf|dat`, `--output-frequency`, `--save-frequency`,
   `--process-output`, `--in-file`, `--no-ppl`. GGUF output is default;
   legacy DAT can be selected. Example:
   `llama-imatrix -m model-f16.gguf -f calibration.txt -o imatrix.gguf -ngl 99`.
3. Run `llama-quantize --imatrix imatrix.gguf model-f16.gguf out.gguf
   <existing type>`, or Unsloth `save_pretrained_gguf(...,
   imatrix_file=...)`. Apply per-tensor existing-type overrides only for a
   known recipe. Generic imatrix calibration does not itself recover
   Unsloth's per-layer selection.
4. Unsloth Dynamic 3.0 docs: high-quality imatrix calibration from diverse
   sources; refined for agentic coding, chat, multilingual; no training on
   calibration; no QAT/QAD; pure PTQ; improved layer selection; per-layer +
   per-tensor adjustments; KL divergence / Divergence-300 / top-1 rather
   than perplexity alone. Dynamic 2.0: curated calibration, >1.5M tokens
   (model-dependent); revamped layer selection; model-specific recipes.
5. **Proven gap.** Pinned Unsloth `.ref` does not contain internal
   calibration scoring, per-layer selection, full per-tensor type assignment,
   or exact UD recipes. Reproducing exact `UD-Q4_K_XL` size/quality needs
   that recipe + calibration + per-tensor type optimizer. No calibration
   tool was added because no exact recipe is evidenced and no new format is
   added. `llama-imatrix` supplies activation importance only. We can read
   type choices in downloaded UD GGUFs; we cannot honestly claim bit-for-
   bit regeneration of Unsloth Dynamic artifacts.

Sources: pinned Unsloth `unsloth/save.py`; Unsloth-referenced
`unsloth_zoo.llama_cpp.quantize_gguf`; Unsloth Dynamic 3.0 + Dynamic 2.0
docs at `https://unsloth.ai/docs/basics/dynamic-3.0-ggufs.md`; pinned
`.ref/llama.cpp/tools/imatrix/README.md`. Earlier `.ref/llama.cpp`,
`.ref/exllamav3`, and now `.ref/unsloth` inventories leave no universal UD
mapping in repo evidence.

## Unsloth QLoRA 4-bit (NF4 + FP4 disposition)

Unsloth QLoRA 4-bit = LoRA adapters over a 4-bit base; Unsloth documents
`load_in_4bit=True`. Base artifacts named `bnb-4bit` / `unsloth-bnb-4bit`
or checkpoints with `quantization_config` `quant_method="bitsandbytes"`,
`load_in_4bit`, `bnb_4bit_quant_type` need no new Unsloth-specific format.

- **NF4:** `bnb_4bit_quant_type="nf4"` maps to this slice's BNB NF4
  adapter. Pinned shim evidence: `_quantize.py::NF4_CODE`;
  `functional.py::get_4bit_type(..., "nf4")`; `nn/modules.py::LinearNF4`
  uses `"nf4"`; `models/loader.py` recommends
  `BitsAndBytesConfig(..., bnb_4bit_use_double_quant=True,
  bnb_4bit_quant_type='nf4')`; `_INT8_MESSAGE` says `load_in_4bit=True`
  runs NF4. Checkpoint `quant_map`, `absmax`, packed nibbles, blocksize,
  optional `nested_quant_map`, `nested_absmax`, `nested_absmax_offset`
  govern exact decode; checkpoint `quant_map` overrides built-in NF4.
  Fusion defaults only when `quant_map` is absent. Exact-value tests cover
  NF4 custom + built-in, FP4, BNB double quant. Unsloth docs prove 4-bit
  but do not pin `bnb_4bit_quant_type`; pinned Unsloth shim proves NF4
  support, not a different NF4 format.
- **FP4:** `bnb_4bit_quant_type="fp4"` maps to this slice's BNB FP4
  adapter. Pinned shim evidence `functional.py::get_4bit_type(...,
  "fp4")`, `_quantize.py::FP4_CODE`, `nn/modules.py::LinearFP4`,
  `functional.py::dequantize_fp4`, `functional.py::quantize_fp4`. Checkpoint
  `quant_map` overrides built-in FP4; Fusion built-in FP4 uses e2m1;
  packed layout + absmax as checkpointed. No Unsloth-only FP4 code.
- Fusion output remains F32 `[out, in]` into existing converter outputs.
  Unsloth's GPU QLoRA kernels, private FP4 shim internals, LoRA training,
  and calibration are not reimplemented here; checkpoint dequantization +
  converter paths are proven.

## Native `.quant` output container (primary since this slice)

`.quant` (QUA1) is the primary container; GGUF (`write_model_wire_file`)
remains as the adapter/bridge path and is **not** deleted. Converter output
dispatches on the output path suffix: `*.quant` writes the native container
via `write_quant_wire_file` (`src/adapters/src/quant_wire.cpp`), every other
path writes the GGUF bridge. `read_model_wire_file` sniffs QUA1 magic and
delegates to the wire-section reader, so `.quant -> GGUF -> .quant` and any
in-memory `ModelWireFile -> .quant` both work through the converter stack.

**Format decision (additive, lossless):** header version stays 1; a new flag
bit `QUANT_FLAG_WIRE_SECTION` (1<<1) signals a trailing wire section inside
the D-45 SHA256 payload: `QW01` section (wire version, alignment, ordered
metadata with GGUF-identical value encoding, tensors with wire dims +
data_type + verbatim bytes) + `QWFE` footer (20B). Legacy `QuantReader`
ignores trailing bytes and accepts these files unchanged. The wire section
is authoritative (bitwise); native blocks mirror only F32 wire tensors as
Q_32 blocks (32768-weight chunks, DenseModel::save style) so native readers
can load them, and llama files additionally carry a metadata-mapped
`TransformerConfig` blob plus DenseModel-name alias entries sharing those
blocks — making converter `.quant` files loadable via `load_model_any` /
`DenseModel::load`. Non-F32 tensors exist only in the wire section (zero
native blocks; never mislabelled with a native format id). Loud failures by
name cover nested arrays, duplicate keys/names, zero dims, bad alignment,
unsupported versions, oversized names, missing/corrupt footer or section,
SHA mismatch, and legacy `.quant` files without a wire section.

**Remaining GGUF-default call sites (by design, bridge only):** the HF
converter for non-`.quant` output paths. `convert_matrix` closed gaps:
GGUF -> `.quant` is now the lossless wire path in `any_to_quant`;
`.quant -> safetensors` dequantizes wire tensors via the shared wire
dequantizer and fails loud (naming tensor+type) on unsupported/I32 types;
`gguf_to_quant_streaming` remains only as the explicitly-labelled PTQ
requantizer behind `quant_import`/`quant_ptq` tools (dequantize+requantize,
flat, lossy by design — documented at `gguf_bridge.cpp`), not a container
conversion. Native safetensors -> `.quant` (`safetensors_to_quant`) keeps
F32-exact blocks; single-file safetensors carry no metadata to preserve.

**Native-load coverage:** DenseModel (llama-family dense) and MoEModel
(llama-family MoE: qwen2moe/mixtral-style stacked experts sliced
per-expert into native blocks, router + shared-expert aliases) load
converter `.quant` files with bitwise-equal logits vs the wire path
(proven for llama + qwen2 + qwen3 + qwen2moe + qwen3moe + mixtral in
`test_quant_wire`; QK-norm is per-head RMSNorm applied before RoPE,
mirroring the pinned `build_norm -> build_rope` order). Non-F32 wire tensors
stay wire-section-only by design (never mislabelled); native loads then
fail loud — `quant_wire_unmirrored_message()` names the first such
tensor+type. Other architectures without a native model class fail loudly
in their loaders (missing weights), never silently. One prerequisite bug
was fixed in passing: `MoEModel::forward` sized its KV cache with
`num_heads` instead of `num_kv_heads` (GQA crash; mirrors the earlier
DenseModel fix).

**Per-family native-load disposition** (aliases emitted only for the
allowlist; everything else is wire-section-only for native load and fails
loud by name, while the generic arch loader consumes the wire section):

| Converter family | Native class | Disposition |
|---|---|---|
| llama (dense) | DenseModel | **Proven**: aliases + config, logits bitwise vs wire path |
| mixtral (wire arch `llama`, MoE) | MoEModel | **Proven**: stacked experts sliced, router alias, logits bitwise |
| qwen2moe | MoEModel | **Proven**: stacked experts + shared expert, logits bitwise |
| qwen2 (dense, q/k/v/o biases) | DenseModel | **Proven**: wire biases assigned (`assign_opt`), logits bitwise vs wire path |
| qwen3 (dense, QK-norm + q bias) | DenseModel | **Proven**: per-head QK RMSNorm before RoPE (pinned `build_norm -> build_rope` order), logits bitwise |
| qwen3moe (QK-norm MoE) | MoEModel | **Proven**: QK-norm + stacked experts, logits bitwise vs wire-path MoEModel |
| gemma2/gemma3 (softcap, sliding window, post-norms) | — | **Loud-fail by name**: no aliases; DenseModel::load throws naming missing tok_embeddings; generic `load_quant_arch_manifest` succeeds (arch `gemma2`) |
| deepseek2/3 (MLA), glm4moe, olmoe, phimoe, dots1, ... (graph-only) | arch-graph executor via `quant_arch_load` QW01 carrier | Generic manifest path; no Dense/MoEModel aliases emitted |
| HybridMoeModel files | HybridMoeModel | Own HMQ1-extension format; converter files fail its loader loudly by name (documented, unchanged) |
| Qwen35Engine (blk.-layout engine) | Qwen35Engine | Reads wire-named native blocks via QuantReader (F32 mirrors present); bespoke engine, not Dense/MoEModel — no aliasing needed |
| NativeQuantMoEModel | training-side model | No converter-file load path (loud/out of scope by design) |

Uneven stacks fail the WRITE loudly: a stacked `ffn_*_exps` tensor whose
expert dim disagrees with `{arch}.expert_count` metadata is rejected naming
tensor + counts. Boot peek: `quant_wire_peek_info()` returns
arch/context/chat-template from wire-section metadata only — the runtime
agent's coordination point for closing the E-122 `.quant` peek gap in
`fusion_model_tiny_peek_info` (metadata fields themselves are preserved
verbatim from the converter, so no field is missing container-side).

## Verification

All `-j1`, targeted, Ninja/Release/clang, build dir `.ztmp/build-hfquant`:

| Check | Result |
|---|---|
| `test_hf_quant_adapters` (new) | passed — GPTQ 2/3/4/8-bit (act-order `g_idx`, per-channel −1, contiguous, symmetric, v2) exact values; AWQ 2/3/4-bit interleaved exact values incl. literal packed-word proof; AWQ `gemv` identity packing exact (adapter + llama e2e); AWQ `gemv_fast` interleaved packing exact vs independently derived forward pack (also cross-checked against a NumPy reimplementation of `pack_intweight`); BNB NF4 custom-map + built-in table, FP4 e2m1, double-quant nested absmax exact; BNB 8-bit row-absmax exact (adapter + llama e2e); FP8 E4M3FN/E5M2 decoders + scalar/per-row/block/flat-block scales exact; EXL3 codebook constants, all-zero/mixed-tile Hadamard references, half-rate mul1, q4nx zero/ones-stream references, r4nx zero-stream, embedding-ring decode (adapter + llama e2e), and llama e2e; converter end-to-end GPTQ-llama / AWQ-qwen2 / BNB-llama / FP8-qwen2 with exact wire values; loud failures for exl2/qtip/awq-gemv_fast-without-qweight/malformed-exl3 naming the format |
| `test_hf_converter` (extended) | passed — all pre-existing arch sections plus new GPTQ synthetic-checkpoint section (exact wire values incl. llama q permutation) and exl2 loud-failure section |
| `test_quant_wire` (new) | passed — ModelWireFile ↔ .quant bitwise roundtrip (all metadata types/arrays, F32/Q8_0/BF16-code tensors); native QuantReader valid+SHA+F32 mirror exact; .quant→GGUF→.quant bitwise; HF llama → .quant direct with wire tensors+metadata equal to GGUF path; DenseModel::load(.quant) logits bitwise equal GGUF-wire path; packed GPTQ HF → .quant exact gate values; qwen2moe HF → .quant with MoEModel::load logits bitwise equal wire-path MoEModel (per-expert native slices exact); mixtral HF → .quant MoEModel logits bitwise equal; gemma2 → .quant loud-fails DenseModel::load by name + generic arch manifest loads (arch gemma2) + peek helper; qwen2/qwen3 dense → .quant DenseModel logits bitwise equal wire path (biases assigned; QK-norm per-head-before-RoPE); qwen3moe → .quant MoEModel logits bitwise equal; uneven stacked experts rejected at write naming tensor+expert_count; llama peek arch/context; unmirrored-tensor loud message names tensor+wire type; loud failures (nested arrays, dup key/name, zero dim, alignment, version, oversized name, legacy .quant, corrupt footer, GGUF-to-quant-reader) |
| `test_convert_matrix` (extended) | passed — GGUF → .quant wire container → GGUF values preserved; pre-existing hub checks unchanged |
| `test_native_quant` (extended) | passed — NativeQuantTrainer `.qckpt` save→load→resume-step: native indices/scales bitwise at load and after identical resume step, logits bitwise equal, SHA corruption loud |
| `test_autograd` (extended) | passed — QK-norm training gradient vs central finite differences (max rel err 6e-6 over q/k norm weights + q_proj weight); DenseModel/MoEModel save→load roundtrips with QK-norms+biases bitwise in `test_quant_wire`, incl. param_count delta == 2·head_dim·layers |
| `test_qckpt` (new) | passed — `.qckpt` container roundtrip (Q_32 bitwise, Q_8 native blocks dequantize-identical via codec, no FP master copies), optimizer.adamw section bitwise, SHA256 corruption/bad-version/bad-magic/truncation loud, unknown-section loud; DenseModel save→load→resume-step params+logits bitwise (AdamW state restored); MoEModel roundtrip + moe_config mismatch loud by field; Trainer `.qckpt` suffix opt-in (no `.opt` sidecar, step restored). Format record: `docs/quant-formats-and-quality/qckpt-format.md` |
| `test_adapter_bridges` | passed — no regressions from converter/convert_matrix routing changes |

Never run, per hard rules: any grammar test, `test_fusion_seams`.

### Optimization passes over this slice's diff

1. **Correctness** — caught and fixed an inverted AWQ interleave slot
   mapping (adapter and test packer initially cancelled each other; the
   mapping now follows the pinned reference extraction order
   `O=[0,4,1,5,2,6,3,7]` exactly, proven by a literal packed-word check);
   fixed a test qzeros packer overflow for out=16. FP tensors retain no
   duplicate raw copy in the converter reader (only packed parts stage
   raw bytes).
2. **Performance** — all dequantizers are single-pass O(n) over packed
   words with no intermediate logical-matrix materialization (GPTQ/AWQ
   extract codes on the fly per output element); the converter keeps its
   one-pass whole-file read and moves tensor vectors instead of copying
   where the existing pipeline already did.
3. **Simplification** — removed a dead FP8 hint branch and an unused AWQ
   helper found in self-review; config parsing, tensor grouping and loud
   failure live in one converter stage, format math only in the
   `third_party` library.
