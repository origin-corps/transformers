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
