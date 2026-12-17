# Native `.quant` format — primary path; third-party formats deprecated

## Status

`.quant` (QUA1 container, `include/quant/quant_format.h`) is the
**native primary model format** for Fusion. Third-party format
support — GGUF wire types, GPTQ/AWQ/NF4/FP8/EXL3 HF adapters, and
the tensor-core wire-type table as a file format — is **deprecated
as the primary path**. It is *not* removed: adapters remain
temporarily for compatibility and will be considered for removal
"later" (no date is promised). **New work must target `.quant`.**

GGUF remains only a bridge/adapter container: GGUF writers are
labelled bridge-only, GGUF files load through the adapter bridge
(`src/adapters/`), and converter output defaults to native
`.quant` whenever the output path ends in `.quant`. The core
model path (`quant_arch_load`, arch factory, executor) never
requires GGUF.

## Universal `.quant` adapter contract

ONE entry surface in core (`include/quant/quant_arch_load.h`):

- `classify_quant_file(path)` — sniffs QUA1 magic + header flags +
  config-section magic; returns a `QuantFileClass` (below).
- `load_quant_universal(path, out, error)` — loads ANY `.quant`
  file and routes it: text-arch classes fill decoded F32/I32
  payloads; mmproj classes are named for the mtmd loader; bare /
  unknown / invalid files fail loudly by name.
- `make_arch_model_from_quant_universal(path, load_out)` — factory
  front door: universal load + arch resolution + model creation.
  A `.quant` model whose arch has no dedicated compatibility path
  still loads and runs through the generic arch-graph path.

## Per-class routing table

| Class | Container signal | Consumer | Payloads |
|---|---|---|---|
| `qmn1-manifest` | config `QMN1` | arch factory | Q_32 blocks (writer overload) or manifest-only |
| `qw01-wire` | `QUANT_FLAG_WIRE_SECTION` | arch factory | QW01 wire payloads via `wire_dequant` |
| `fqm1-envelope` | config `FQM1` + JSON | arch factory | native Q_32 blocks |
| `mtmdq1-mmproj` | config `MTMDQ1\0\0` | mtmd loader (`fusion_mtmd`) | mmproj tensors (named routing) |
| `hqnt1-audio` | config `HQNT…` | mtmd audio loader | audio tensors (named routing) |
| `bare-flat` | `config_size=0`, no wire flag | — loud by name | no arch metadata/dims stored |
| `unknown` / `invalid` | bad magic / corrupt tables | — loud by name | — |

## Deprecated-as-primary surfaces (compatibility only)

- **GGUF wire types** (`src/adapters/`, GGUF bridge writers/readers):
  load/convert compatibility; writers are bridge-only.
- **HF quant adapters** (GPTQ/AWQ/NF4/FP8/EXL3 in
  `third_party/quant-format-adapters` and `src/adapters/`):
  input-side conversion to native `.quant` only.
- **tensor-core wire types** (`third_party/tensor-core`): kernel
  execution types, not a file-format primary path.

Removal of any of the above is a future decision ("later"), not
scheduled here.

## Documentation annex (added by the final documentation pass)

The original record above is preserved verbatim. This annex
summarizes its operative rules for readers arriving from the
category index, with pointers back to the record sections.

| Rule | Record section |
|---|---|
| `.quant` (QUA1) is the native primary format | Status |
| Third-party formats deprecated as primary, not removed | Status |
| New work targets `.quant` | Status |
| GGUF is bridge/adapter container only | Status |
| Converter output defaults to native `.quant` on `.quant` paths | Status |
| Core model path never requires GGUF | Status |
| One universal entry surface in core | Universal adapter contract |
| Bare/unknown/invalid inputs fail loudly by name | Per-class routing table |

## Deprecated-surface handling

1. GGUF wire types: load/convert compatibility only; writers
   bridge-only, per the record's deprecated-surfaces list.
2. HF quant adapters: input-side conversion to native `.quant`
   only, per the same list.
3. Tensor-core wire types: kernel execution types, not a
   file-format primary path, per the same list.
4. Removal of any surface is a future decision, not scheduled
   in the record. Documentation must not promise a removal date.

## Cross-references

Category index: `quant-formats-and-quality/README.md`.
Converter records: `converters-and-compatibility/README.md`.
Superproject formats: `fusion/docs/formats-and-ladder/README.md`.

## Detailed annex 2: deprecated-surface handling

| Surface | Allowed use | Forbidden framing |
|---|---|---|
| GGUF wire types | Load/convert compatibility via bridge | Primary path for new work |
| HF quant adapters | Input-side conversion to native `.quant` | New primary containers |
| Tensor-core wire types | Kernel execution types | File-format primary path |
| GGUF writers | Bridge-only, labeled as such | Unlabeled native output claims |

## Removal discipline

1. Removal is a future decision, not scheduled in the record.
2. Documentation must not promise removal dates.
3. Compatibility retention is stated alongside primacy
   deprecation whenever the record is cited.
4. New work targets `.quant` without exception in this record.

## Cross-reference closure (annex 2)

Category index: `quant-formats-and-quality/README.md`.
Converters: `converters-and-compatibility/README.md`.
Superproject formats: `fusion/docs/formats-and-ladder/README.md`.

## Documentation annex 3: primacy audit

| Surface | Primacy statement |
|---|---|
| `.quant` QUA1 | Primary native format |
| GGUF | Bridge only |
| HF adapters | Deprecated as primary |
| Tensor-core wire types | Execution types, not file primary |

## Cross-reference closure (annex 3)

Category: `quant-formats-and-quality/README.md`. Converters:
`converters-and-compatibility/README.md`. Formats:
`fusion/docs/formats-and-ladder/README.md`.
