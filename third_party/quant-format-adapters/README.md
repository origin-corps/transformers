# quant-format-adapters — input-side HF checkpoint format adapters

Fusion-authored, clean-room C++20 dequantizers for **third-party Hugging Face
checkpoint quantization formats**. These are *adapters*, not Fusion formats:
each one turns a packed checkpoint weight (plus scale/zero side tensors) into
plain row-major F32 in HF Linear layout `[out, in]`, which then feeds the
landed HF converter (`quant_model_wire`) and lands in existing Fusion wire /
native representations. **No new entries are added to Fusion's native format
ladder and no new GGUF wire type codes are created.**

Zero third-party code is vendored in this directory. Where a reference
checkout in `.ref/` (read-only) documents a packing, that document was read
as a *spec* and reimplemented; licence verdicts ("ideas only, no code paste")
from `docs/alternatives-ideas-closure.md` stand unchanged.

## Per-format provenance and supported layouts

| Subdir | Format | Spec evidence used (`.ref` unless noted) | Supported checkpoint layout |
|---|---|---|---|
| `src/gptq/` | GPTQ (AutoGPTQ / GPTQModel) | `.ref/llama.cpp/conversion/base.py:426-466` (sequential LSB-first unpack for bits 2/4/8, `zeros += 1` for `checkpoint_format == "gptq"`, `scales[g_idx] * (weight - zeros[g_idx])` transposed); config fields `.ref/transformers/src/transformers/utils/quantization_config.py:617-795` (`bits` ∈ {2,3,4,8}, `group_size` incl. −1, `desc_act`, `sym`, `checkpoint_format`) | `qweight` int32 `[ceil(in·bits/32), out]` LSB-first bitstream per output column (bits=3 crosses word boundaries in the same stream — assumption-tagged, see below); `qzeros` int32 `[groups, ceil(out·bits/32)]` (absent ⇒ symmetric zero `2^(bits−1)`, only when `sym`); `scales` `[groups, out]`; optional `g_idx` `[in]` act-order group map; `checkpoint_format` `"gptq"` ⇒ stored zero +1, `"gptq_v2"` ⇒ no offset |
| `src/awq/` | AWQ (AutoAWQ `gemm` version) | `.ref/mlx-lm/mlx_lm/utils.py:108-186` (qweight `[in, out/pack]`, interleave shifts `[0,4,1,5,2,6,3,7]·bits` at 4-bit, same unpack for qzeros, symmetric fallback zero `2^(bits−1)`, `(q−zero)·scale` transposed); config fields `.ref/transformers/.../quantization_config.py:798-861` (`bits`, `group_size`, `zero_point`, `version`) | `gemm` packing only. `qweight` int32 `[in, out/pack]` interleaved (slot k holds element `interleave(k)`); `qzeros` `[groups, out/pack]` same packing (absent ⇒ symmetric); `scales` `[groups, out]`. Bits 2/3 use the same interleave-halves generalization — **assumption-tagged**: the pinned reference explicitly accepts only 4-bit (`utils.py:124-125`), so 2/3-bit AWQ support is proven arithmetically against synthetic fixtures built to the stated packing, not against a reference checkpoint |
| `src/bnb-nf4/` | bitsandbytes 4-bit (NF4 / FP4) | Serialized tensor names `.ref/transformers/src/transformers/quantizers/quantizer_bnb_4bit.py:159-169` (`weight`, `weight.absmax`, `weight.quant_map`, `weight.nested_absmax`, `weight.nested_quant_map`, …); config fields `quantization_config.py:390-580` (`load_in_4bit`, `bnb_4bit_quant_type` ∈ {nf4, fp4}, `bnb_4bit_use_double_quant`). **No `.ref` source carries the NF4 codebook constants or the nibble order** (searched `.ref/transformers`, `.ref/mlx-lm`, `.ref/exllamav3`, `.ref/llama.cpp`); the NF4 table is therefore reproduced from the public NF4 definition (QLoRA; 16 quantile-normalized normal levels in [−1,1]) in `bnb_dequant.cpp`, and FP4 from the public e2m1 definition. A checkpoint-provided `quant_map` always overrides the built-in table | `weight` uint8 `[rows, ceil(cols/2)]`, two codes/byte, **even flat index in the high nibble (assumption-tagged — no `.ref` evidence either way; a nibble-flipped checkpoint would silently dequantize with permuted codes, detectable only downstream)**; `absmax` per 64-element block; optional double quant: uint8 absmax codes + `nested_absmax`/`nested_absmax_offset` per 256-block + 256-entry `nested_quant_map` |
| `src/fp8/` | FP8 safetensors (E4M3FN / E5M2) | Sidecar pairing semantics `.ref/llama.cpp/conversion/base.py:502-569` (`.weight_scale`, `.weight_scale_inv`, `.scale`, per-tensor/per-channel/block scales, activation-scale tensors dropped there); config `.ref/transformers/.../quantization_config.py:1687-1739` (`weight_block_size`) | Direct `F8_E4M3`/`F8_E5M2` decode (E4M3FN semantics: no infinity, max 448, `S.1111.111` = NaN) plus scalar / per-row / 2-D block-grid scale sidecars. Activation scales are consumed and recorded as skipped by the converter, never applied to weights |
| `src/exl/` | EXL3 (detection only) | `.ref/exllamav3/exllamav3/modules/linear.py` (`load_exl3`, `.trellis`/`.su`/`.sv`/`.mcg`/`.mul1` tensors), `.ref/exllamav3/exllamav3/modules/quant/exl3.py` (`_reconstruct_inner` → native `ext.reconstruct`), `.ref/exllamav3/exllamav3/exllamav3_ext/quant/reconstruct.cu:41` (`dq_dispatch` CUDA fragment kernel) | **Proven blocker — no dequant values are produced.** The only reference decode is CUDA tensor-core fragment code with embedded codebook tables; there is no scalar spec in the pinned checkout, and transcribing that CUDA layout/tables would be copying alternative-project code (barred by the ideas-only verdict). The converter detects `.trellis` tensors and fails loudly by name (`exl3`) |

## Proven blockers (named, with evidence — never silent)

| Format | Status | Evidence |
|---|---|---|
| EXL2 | **Unsupported, loud-fail by name** | No EXL2 reader exists in the pinned `.ref/exllamav3` checkout (searched `exllamav3/**/*.py` for `exl2`: only the `Exl2Config` class name at `exllamav3/model/config.py:278`); no packing spec is present in `.ref`, so no synthetic fixture could be built from spec evidence. Converter rejects `quant_method`/`quant_format` naming exl2 by name |
| EXL3 | **Detection + loud-fail; dequant proven-blocker** | See `src/exl/` row above: decode exists only as CUDA PTX fragment kernels (`reconstruct.cu`, `exl3_dq.cuh`) behind the native extension (`exl3.py` `_reconstruct_inner`); codebook selection markers `.mcg`/`.mul1` (`loader/safetensors.py:641`) identify tables that live in the CUDA headers. A CPU scalar port would require transcribing alternative-project kernel code — barred |
| QTIP | **Unsupported, loud-fail by name** | No QTIP checkpoint reader or codec spec in `.ref`: the only QTIP mentions are prose links in `.ref/exllamav3/README.md:269-277,305` (paper/blog/GitHub pointers) and a GEMV kernel comment. Without the trellis codec + codebook spec, no verifiable fixture exists |
| AWQ `gemv` version | **Unsupported, loud-fail by name** | The pinned reference transform (`.ref/mlx-lm/mlx_lm/utils.py:119-207`) implements only the `gemm` layout it documents; no `gemv` packing spec is present in `.ref` |
| bitsandbytes 8-bit (`load_in_8bit`) | **Unsupported, loud-fail by name** | Out of this slice's brief (4-bit NF4/FP4); the 8-bit state tensors (`SCB` decomposition) have no dequant spec in `.ref` |
| GPTQ 3-bit packing | Implemented, **assumption-tagged** | Pinned reference dequant (`base.py:454-455`) raises `NotImplementedError` for 3-bit. This adapter extends the proven LSB-first bitstream across word boundaries (the natural continuation of the 2/4/8 layout); synthetic fixtures prove the arithmetic under that stated packing |

## What this library deliberately does not do

- No new Fusion format codes, no new GGUF wire types, no changes to
  `include/quant/types.h` (FORMAT_COUNT is untouched).
- No quantization of its own: outputs are F32; the landed converter paths
  choose existing Fusion representations downstream.
- No file I/O, no safetensors parsing (the converter owns container parsing
  and hands plain vectors in).
