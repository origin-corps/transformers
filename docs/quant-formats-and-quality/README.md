# Quant Formats and Quality

Engine-depth index for the wire formats and their measured quality.
The canonical registry is code: `include/quant/types.h`. The
superproject-level treatment of BPW arithmetic, tiers, and families
lives at `fusion/docs/formats-and-ladder/`; this category owns the
engine's own records.

## Record 1: `FORMAT_MASTER_TABLE.md` (measured table, 138-era)

Actual title: "Transformers-Fusion — 138 Formats: Master Table
(Enum | Display | Wire BPW | Quality | Comparison)".

Its own source-of-truth line states: source is `types.h`
(`enum class Format`, `FORMAT_COUNT=138`, `FORMAT_ID_SLOTS=180`,
`kFormatValid`, `format_name()` display strings); no hardcoded
count in the table's method; retired ids are holes in
`kFormatValid`, not dropped; invariant
`FORMAT_COUNT == kFormatValid-live == emitted`.

Quality provenance, stated in the file: real measured rows from
`bench_format_comparison.csv` (262 rows, gaussian plus real; "not
re-fabricated here"). Columns: PSNR gaussian (dB), PSNR real (dB),
PSNR average, MSE average, Rank @BPW, dB versus best in the same
wire-BPW group, decode microseconds, benchmarked flag. Spot rows
read during this pass include `Q_1` at 1.0 BPW (PSNR average
17.94 dB) through `Q_32` at 32.0 BPW (passthrough, 100.00).

Final-pass warning: the live header today declares
`FORMAT_COUNT = 156`. The master table is therefore the measured
record of its bench run at the 138-format state. Quote its rows as
that run; quote the header for the current count; refresh the
table only by re-emitting it against the header in a change that
cites the header line.

## Record 2: `quant-native-format.md` (native primary path)

Actual title: "Native `.quant` format — primary path; third-party
formats deprecated". Status read from the file:

- `.quant` (QUA1 container, `include/quant/quant_format.h`) is the
  native primary model format.
- Third-party format support (GGUF wire types, GPTQ/AWQ/NF4/FP8/EXL3
  HF adapters, the tensor-core wire-type table as a file format) is
  deprecated as the primary path. It is not removed; adapters remain
  temporarily for compatibility, removable "later" with no date
  promised. New work must target `.quant`.
- GGUF remains a bridge/adapter container only: GGUF writers are
  labeled bridge-only, GGUF loads through the adapter bridge in
  `src/adapters/`, and converter output defaults to native `.quant`
  whenever the output path ends in `.quant`. The core model path
  never requires GGUF.
- Universal adapter contract, one entry surface in core:
  `classify_quant_file(path)` sniffs QUA1 magic, header flags, and
  config-section magic; `load_quant_universal(path, out, error)`
  routes text-arch classes to decoded payloads, mmproj classes to
  the MTMD loader by name, and bare/unknown/invalid files to loud
  named failure; `make_arch_model_from_quant_universal(...)` is the
  factory front door.
- Routing classes read: `qmn1-manifest`, `qw01-wire`,
  `fqm1-envelope`, `mtmdq1-mmproj`, `hqnt1-audio`, plus loud
  `bare-flat`, `unknown`, and `invalid` outcomes.

## Record 3: `qckpt-format.md` (D-63 decision record)

Actual title: "`.qckpt` training checkpoint format — decision
record (D-63)". Operator-chosen 2026-12-05: preserves the native
low-bit representation (Sunforge persistence, D-62); the container
never materializes FP master-weight copies beyond the dequantized
load path every loader uses.

Implementation pointers stated in the record: `qckpt_format.h` plus
`src/codec/qckpt_format.cpp`; `DenseModel` and `MoEModel`
save/load integration; trainer opt-in by `.qckpt` suffix.

Layout (all little-endian, no padding), as recorded:

| Section | Content |
|---|---|
| Header, 24 bytes packed | Magic `QCK1`; version `(major<<22)\|(minor<<12)\|patch`, current 1.0.0; flags (bit 0 = SHA trailer); tensor count; section count; config size |
| Config blob | Caller bytes (`TransformerConfig` binary; MoE appends a `QMOE` verify block) |
| Format table | Count plus 9-byte packed entries, same as `.quant` |
| Tensor table | Count plus name/start/count records |
| Blocks | Per-block `num_weights`, codebook bytes, index bytes; byte-identical framing to `QuantWriter` blocks; no new Format ids |
| Sections | Named opaque blobs (`optimizer.adamw` with `QOPT` payload v1; `trainer.meta`) |
| SHA256 trailer, 32 bytes | Domain-separated digest over magic, generation 1, and payload; generation bump required on any wire-contract change |

Reader rules recorded: major version must be 1; counts cross-checked
against on-disk tables; every read bounds-checked; SHA verified when
the tag bit is set; untagged legacy files load without integrity
proof; unknown sections fail loudly by name.

## Records 4–5: quality audit baseline and final checklist

`quality-audit-baseline.md` (baseline measurements) and
`quality-final-checklist.md` (acceptance items) are indexed as
records. Their numbers are run outputs: quote them with run
provenance, supersede them only with newer measured runs, and never
restate them as adjectives. Bench honesty (decision D-14) and the
MX quarantine (D-13) fence every dominance claim made from them.

## Contracts these records serve

Name equals wire BPW exactly on the `.0/.25/.50/.75` grid; stable
ids with legacy remap and `wire_format_valid()` at every clamp
site; scale-fitting meet-or-beat gates; staircase monotonicity.
Guard tests by live name: `test_wire_budgets`,
`test_format_registry_complete`, `test_fuzz_codec`, `test_qckpt`,
`test_quant_sha256_tag`, `test_mx_quarantine`.

## Detailed annex: master-table reading protocol

1. Read the table's own provenance lines before any row.
2. Treat every row as output of the named bench run
   (`bench_format_comparison.csv`, 262 rows, gaussian plus real).
3. Compare formats only within the same wire-BPW group, using
   Rank @BPW and dB-versus-best as the table intends.
4. Never restate a row's PSNR without naming the run it came from.
5. Never patch a row by hand; regenerate the bench and re-emit.
6. When the live format count moves (138-era table, 156 live),
   say so next to any quoted row.

## Native-path decision summary (from the record)

| Path | Standing |
|---|---|
| `.quant` (QUA1) | Primary native format; new work targets it |
| GGUF | Bridge/adapter container only; writers labeled bridge-only |
| HF quant adapters (GPTQ/AWQ/NF4/FP8/EXL3 families) | Deprecated as primary path; retained temporarily for compatibility |
| Tensor-core wire-type table as file format | Deprecated as primary path |

## `.qckpt` reader checklist (from the D-63 record)

- [ ] Major version equals 1.
- [ ] Header and table counts cross-check against on-disk tables.
- [ ] Every read bounds-checked, mirroring hardened reader rules.
- [ ] SHA-256 verified when the trailer flag bit is set.
- [ ] Unknown sections fail loudly by name.
- [ ] Optimizer section magic/version validated on parse.
- [ ] Generation value matches the contract generation constant.

## Cross-reference closure (expanded)

Superproject formats: `fusion/docs/formats-and-ladder/README.md`.
Training checkpoints: `fusion/docs/training/README.md`.
Engine index: `../README.md`. Codec/model identity:
`../codec-and-model/README.md`.

## Detailed annex 2: record-refresh protocol

1. Re-emit measured tables only from fresh measured runs.
2. Quote the live header for current counts, always.
3. Label snapshot-era tables with their era and run identity.
4. Append dated addenda to records; never rewrite their rows.
5. Keep native-path primacy statements aligned across records.

## Cross-reference closure (annex 2)

Superproject formats: `fusion/docs/formats-and-ladder/README.md`.
Training checkpoints: `fusion/docs/training/README.md`. Engine
index: `../README.md`. Codec/model:
`../codec-and-model/README.md`.
