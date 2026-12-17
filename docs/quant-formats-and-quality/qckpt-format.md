# `.qckpt` training checkpoint format — decision record (D-63)

Operator-chosen training checkpoint format (2026-12-05, D-63): preserves the
**native low-bit representation** (D-62 Sunforge persistence — parameters stay
in their quantized block form; the container never materializes FP
master-weight copies beyond the dequantized load path every other Fusion
loader uses). This document is the wire-spec decision record; implementation
is `include/quant/qckpt_format.h` + `src/codec/qckpt_format.cpp`, model
integration in `DenseModel::save_qckpt/load_qckpt` and
`MoEModel::save_qckpt/load_qckpt`, trainer opt-in in
`Trainer::save_checkpoint/load_checkpoint` (`.qckpt` suffix).

## Layout (all little-endian, no padding)

| Section | Bytes |
|---|---|
| Header (24B packed) | magic `QCK1` · u32 version `(major<<22)\|(minor<<12)\|patch` (current 1.0.0) · u32 flags (bit0 = SHA trailer) · u32 num_tensors · u32 num_sections · u32 config_size |
| Config blob | `config_size` caller bytes (DenseModel/MoEModel: `TransformerConfig` binary; MoE appends a `QMOE` verify block) |
| Format table | u32 count + `FormatBlockEntry`[count] (same 9B packed entries as `.quant`) |
| Tensor table | u32 count + `{u16 name_len, name, u32 block_start, u32 num_blocks}` |
| Blocks | per block: u32 num_weights · u32 cb_bytes · codebook · u32 idx_bytes · indices (byte-identical framing to `QuantWriter` blocks; payloads from `quantize_block_all`, Format ids from the existing 138-format ladder — **no new Format ids**) |
| Sections | u32 count + per section `{u16 name_len, name, u64 byte_len, bytes}` |
| SHA256 trailer (32B, always written) | `SHA256("QCK1" ‖ u32le(generation=1) ‖ payload)`, payload = all bytes after header+config. Domain-separated D-45-style tag; `QCKPT_CONTRACT_GENERATION` bumps on any wire-contract change |

## Reader rules (fail-closed, loud by name)

- Major version must be 1; header/table counts cross-checked against on-disk
  tables; every read bounds-checked (mirrors `QuantReader` hardening).
- SHA256 verified when the tag bit is set; mismatch = load failure naming
  the check. Untagged files (flag clear) load without integrity proof
  (legacy tolerance, same as D-45).
- Sections are opaque named blobs at container level. Known sections:
  `optimizer.adamw` (`QOPT` payload — magic/version validated on parse) and
  `trainer.meta` (opaque). `qckpt_require_sections()` fails loud naming the
  first unsupported section; parsers fail loud on bad magic/version/truncation/
  trailing bytes.

## Optimizer section (`optimizer.adamw`, `QOPT` payload v1)

`QOPT` · u32 version=1 · u64 step · f32 lr · f32 weight_decay · u32 count ·
per param: name (u64 len+bytes) · m (u64 numel + f32 bytes; 0 = absent) ·
v · u. Serialized/restored via `qckpt_optimizer_from_adamw` /
`qckpt_restore_adamw` (`src/trainer/qckpt_optimizer_bridge.cpp`) so
`quant_format` has no trainer dependency. Restore sets step/lr/weight-decay
and copies moments by param name (unknown name or numel mismatch = loud).

## Model/trainer integration

- `DenseModel::save_qckpt(path, fmt, sections)` / `load_qckpt(path)`:
  config = `TransformerConfig` blob; strict assign via the existing
  `load_weights_from_map` (biases + QK-norms included); returns sections.
- `MoEModel::save_qckpt/load_qckpt`: config blob appends a `QMOE` verify
  block `{num_experts, top_k, expert_hidden_size, use_shared_expert}` —
  load verifies against the member `moe_config` and fails loud naming the
  mismatched field. (MoEModel's `.quant` load takes `moe_config` from the
  member, never the file; `.qckpt` makes a mismatch explicit instead of
  silent.)
- `Trainer` (trainer_core): `.qckpt` suffix opts in — DenseModel only
  (other model types throw by name); optimizer section uses `param.{i}`
  index names in `model_params_` order; no `.opt` sidecar is written.
  `NativeQuantTrainer`: `.qckpt` suffix opt-in implemented
  (`native.store`/`native.state` sections carry the flat NativeQWeightStore
  verbatim — trained codes, per-block scales, scale Adam m/v, trained
  codebooks, frozen flags, sensitivity, step counters — plus dequantized
  Q_32 mirror blocks last and an `optimizer.adamw` `native.scale` mirror
  entry cross-checked on load; no FP master copy is ever made). Legacy
  suffixes keep the original binary format unchanged.

## Non-goals / gaps

- No new Format ids, no wire-type codes, no `.quant` changes (additive
  container only; `.quant` files remain loadable exactly as before).
- Section payloads beyond `optimizer.adamw`/`trainer.meta` are opaque by
  design; new named sections need a parser + allowlist entry to be
  consumed, otherwise `qckpt_require_sections` rejects them by name.

## Documentation annex (added by the final documentation pass)

The original D-63 record above is preserved verbatim. This
annex is an index aid; the record remains normative.

| Record element | Index summary |
|---|---|
| Header | 24-byte packed `QCK1` header, version 1.0.0 encoding |
| Config and tables | Config blob, 9-byte format entries, tensor table |
| Blocks | `QuantWriter`-identical framing, no new Format ids |
| Sections | `optimizer.adamw` (`QOPT` v1) and `trainer.meta` known |
| Trailer | SHA-256 domain-separated tag, generation semantics |
| Legacy suffixes | Original binary format unchanged, per closing text |

## Non-goals handling (from the original closing section)

1. No new Format ids, wire-type codes, or `.quant` changes: the
   container is additive only.
2. `.quant` files remain loadable exactly as before.
3. Opaque section payloads beyond the known two need a parser
   plus allowlist entry to be consumed.
4. Unknown required sections are rejected by name, loudly.

## Cross-references

Category index: `quant-formats-and-quality/README.md`.
Implementation: `src/codec/qckpt_format.cpp` (engine root).
Optimizer bridge: `src/trainer/qckpt_optimizer_bridge.cpp`.
Guard: `test_qckpt`.

## Documentation annex 2: reader-implementation checklist

- [ ] Major version checked (must be 1).
- [ ] Header counts cross-checked against on-disk tables.
- [ ] Every read bounds-checked.
- [ ] SHA trailer verified when its flag bit is set.
- [ ] Unknown sections rejected by name.
- [ ] Optimizer payload magic and version validated.
- [ ] Generation constant matched before trusting payloads.

## Cross-reference closure (annex 2)

Category index: `quant-formats-and-quality/README.md`.
Implementation: `src/codec/qckpt_format.cpp` (engine root).
Bridge: `src/trainer/qckpt_optimizer_bridge.cpp`. Guard:
`test_qckpt`.

## Documentation annex 3: non-goals audit

- [ ] No new Format ids introduced.
- [ ] No wire-type codes introduced.
- [ ] No `.quant` changes required by container use.
- [ ] Unknown sections rejected by name.
- [ ] Legacy suffix behavior unchanged where stated.

## Cross-reference closure (annex 3)

Category: `quant-formats-and-quality/README.md`. Guard:
`test_qckpt`. Implementation: `src/codec/qckpt_format.cpp`.
