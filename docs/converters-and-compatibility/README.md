# Converters and Compatibility

Engine-depth index for external-format compatibility: Hugging Face
inventory and quantization adapters, the GGUF census, and the llama
conversion series. Standing context from `quant-native-format.md`:
native `.quant` (QUA1) is the primary path, GGUF and HF adapters
are bridge-only or deprecated as primary, and new conversion work
targets `.quant` output by default.

## Record: `hf-transformers-inventory.md` (headings read)

Actual title: "HF Transformers inventory — Fusion mapping register".
Sections: Provenance/pin evidence; Classification method (precedence
order); Counts; Implemented this wave (spec extraction to C++20);
GAP analysis (what remains and why); Catalog wires with no HF family
directory; Full per-family register (running to roughly line 788);
Notes on method limits. The register is dated mapping evidence:
counts inside it describe its run, and the method-limits section
bounds every generalization drawn from it.

## Record: `hf-quant-adapters.md` (headings read)

Actual title: "HF checkpoint format adapters (input-side)".
Sections: Source format to Fusion target mapping; Unsloth Dynamic
(UD) GGUF disposition (no new codes); Unsloth QLoRA 4-bit (NF4 and
FP4 disposition); Native `.quant` output container (primary since
this slice); Verification. The dispositions matter: UD-GGUF and
QLoRA 4-bit inputs are handled without inventing new wire codes,
and `.quant` output is the primary container since that slice.

## Remaining records (indexed as written)

| File | Scope |
|---|---|
| `ggml-todo-census.md` | GGUF/ggml to-do census (dated; regenerate before acting) |
| `llama-converters-examples-triage.md` | Converter examples triage record |
| `llama-latest-verdicts-7c02357a.md` | Commit-stamped verdicts for commit `7c02357a`; describes that commit only |
| `llama-migration-baseline.md` | Migration baseline record |
| `llama-patch-agent.md` | Patch-agent record |
| `llama-todo-ledger-summary.md` | Human-readable to-do ledger summary |
| `llama-todo-ledger.jsonl` | Machine-readable to-do ledger data |
| `llama-vendor-register.jsonl` | Machine-readable vendor register data |

## Live code this category describes

| Path | Role |
|---|---|
| `src/adapters/` | Import bridges and engine adapters |
| `tools/convert.cpp` | Converter command-line tool |
| `tools/fusion/` | Fusion tool subfolder |
| `include/quant/gguf_min.h`, `mock_gguf.h`, `hf_streamer.h` | Compatibility header surface |

## Guard tests by live name

`test_hf_converter`, `test_hf_config`, `test_hf_quant_adapters`,
`test_gguf_hash`, `test_gguf_peek_info`, `test_ggmltodo_fixes`,
`test_fusion_mtmd_hf_audio_seq2seq`, `test_jinja_fixes`,
`test_fusion_mtmd_text_glue`.

## Standing warnings (binding)

1. **Silent zero-fill trap.** The decision record (trap list, D-20)
   documents GGUF import paths that zero-fill missing tensors
   instead of failing loudly, silently corrupting models. Adapter
   changes are reviewed against this trap explicitly.
2. **Commit-bound verdicts.** Files with commit hashes in their
   names describe that commit. Quoting one as current compatibility
   state without a fresh run is a documentation defect.
3. **Native-first output.** New conversion work targets `.quant`.
   A new GGUF writer is bridge-only and must be labeled so at its
   surface, per the native-format record.
4. **No new codes by disposition.** Where a record rules "no new
   codes" (UD-GGUF), inventing a code in a later change contradicts
   the record and needs a superseding decision first.

## Detailed annex: disposition table (from the adapters record)

| Input family | Disposition in the record | Output direction |
|---|---|---|
| UD-GGUF (Unsloth Dynamic) | No new codes invented | Map onto existing targets |
| QLoRA 4-bit (NF4/FP4) | Disposition stated in record section | Existing targets, verified |
| GGUF general | Bridge/adapter container only | Native `.quant` by default |
| HF checkpoint formats | Source-to-target mapping table in record | Native `.quant` container primary |

## Register-reading protocol (inventory record)

1. Provenance/pin evidence first: what was inventoried, when.
2. Classification precedence second: how families were bucketed.
3. Counts third, treated as run outputs.
4. GAP analysis fourth: what remains and why, quoted with reasons.
5. Per-family register last: the long evidence tail; cite rows by
   family name, never by memory.
6. Method-limits notes bound every generalization.

## Cross-reference closure (expanded)

Native format record: `../quant-native-format.md`. Engine index:
`../README.md`. Codec/model: `../codec-and-model/README.md`.
Superproject formats: `fusion/docs/formats-and-ladder/README.md`.

## Detailed annex 2: verdict-citation protocol

| Citation | Required accompaniment |
|---|---|
| Commit-stamped verdict file | Commit hash and date from the filename/record |
| Census count | Generation date; regeneration before acting |
| Adapter disposition | Record section name (mapping, UD, QLoRA, container) |
| Register row | Family name quoted exactly from the register |

## Cross-reference closure (annex 2)

Native format record: `../quant-native-format.md`. Engine index:
`../README.md`. Codec/model: `../codec-and-model/README.md`.
Superproject formats: `fusion/docs/formats-and-ladder/README.md`.

## Detailed annex 3: compatibility-claim checklist

- [ ] Verdict citations carry commit and date.
- [ ] Census counts carry generation provenance.
- [ ] Adapter dispositions cite their record section.
- [ ] New-code inventions checked against disposition rulings.
- [ ] Native `.quant` output verified for new converters.
- [ ] Silent zero-fill trap reviewed for GGUF paths.

## Cross-reference closure (annex 3)

Native record: `../quant-native-format.md`. Engine index:
`../README.md`. Formats: `fusion/docs/formats-and-ladder/README.md`.
