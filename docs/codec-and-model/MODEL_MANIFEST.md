# Model manifest (`SolIDX`) — reserved format specification

Status: **reserved, documented, not implemented.** No engine reader or writer consumes this
format yet. The magic is specified here so that the first model-packaging consumer implements
one format instead of inventing a second meaning for the engine's `.idx` magic.

## Why this file exists

Two different identities were conflated during the 2026-11-12 rename wave:

- **Engine wire identity** — the `.idx` integrity index. It belongs to the engine, so its magic
  is `Transformers-FusionIDX` (current, 22 bytes) with `TransCenderIDX` as the accepted legacy
  alias (15 bytes, "formerly known as").
- **Model identity** — the artifact being trained or fine-tuned. The ruler model is
  `sol-4-flash` ("Sol 4 Flash"). A model name is not an engine name.

`SolIDX` is therefore **not** an engine `.idx` magic. It is reserved for a model manifest: a
small envelope that describes a packaged Sol model and its tensor inventory. The engine's
`QuantIDXReader` must reject `SolIDX` (regression: `tests/test_sha256_corrupt.cpp`, Test 8).

## Legacy names

`InNova` and `InNovaIDX` are **legacy names** from the pre-2026-11-12 project era:

- `InNova` was the model family that became `Sol`; the trained ruler model is now `sol-4-flash`
  ("Sol 4 Flash").
- `InNovaIDX` was the old wire magic. It became `SolIDX` during the 2026-11-12 rename wave, and
  D-30 retired the wire-magic half: `InNovaIDX` is rejected by the engine `.idx` reader and is
  never a current identifier.

Neither name is current. They are kept here only so that historical documents and old files can
be identified without ambiguity.

## Wire layout

All integers are little-endian.

| Offset | Size | Field | Value |
|---|---|---|---|
| 0 | 7 | `magic` | ASCII `SolIDX` followed by one NUL byte (`53 6F 6C 49 44 58 00`) |
| 7 | 4 | `version` | Manifest envelope version; `1` for this specification |
| 11 | 8 | `json_length` | Byte length of the UTF-8 JSON body |
| 19 | `json_length` | `body` | UTF-8 JSON object, no trailing NUL |

Minimum valid file: 19 bytes with an empty body is **not** valid; `json_length` must be at
least 2 (`{}`) and at most 16 MiB. A reader must validate `json_length` against the actual file
size before allocating or parsing.

## JSON body (version 1)

```json
{
  "model_id": "sol-4-flash",
  "display_name": "Sol 4 Flash",
  "manifest_version": 1,
  "created_utc": "2026-11-13T00:00:00Z",
  "engine": {
    "name": "Transformers-Fusion",
    "min_version": "0.1.0"
  },
  "tensors": [
    {
      "name": "model.layers.0.self_attn.q_proj.weight",
      "format": "Q_4",
      "bytes": 123456,
      "sha256": "64 lowercase hex characters"
    }
  ]
}
```

Required fields:

- `model_id` — must match `^sol-[a-z0-9][a-z0-9.-]*$`; the current ruler model is
  `sol-4-flash`.
- `display_name` — human-readable name, `Sol 4 Flash` for the current model.
- `manifest_version` — `1`.
- `tensors` — array of objects, each with a unique `name`, a registered format id in `format`,
  a non-negative `bytes` count and a 64-character lowercase `sha256`.

Optional fields: `created_utc`, `engine`, and any namespaced extension object. Unknown fields
must be ignored by a version-1 reader.

## Compatibility rules

1. `SolIDX` identifies a **model manifest**, never an engine `.idx` file.
2. The engine `.idx` reader accepts only `Transformers-FusionIDX` and `TransCenderIDX`.
3. A model manifest references engine tensor files by name and hash; it does not embed engine
   blocks and does not change the `.idx` layout.
4. The model id and the engine name are independent: renaming a model must not rename an engine
   wire magic, and renaming the engine must not rename a model.
5. The first consumer must add a writer, a reader and a regression test before this status
   changes from **reserved** to **implemented**.

## Current implementation state

| Piece | State |
|---|---|
| Specification | this document |
| Engine `.idx` acceptance | rejected by design; Test 8 asserts the rejection |
| Model-manifest writer | not implemented — no consumer exists |
| Model-manifest reader | not implemented — no consumer exists |
| JSON schema | not added; the field table above is normative until a consumer lands |

No dead-code stub is added for an unused format. The format is documented so that the eventual
consumer has one authoritative definition.

## Documentation annex (added by the final documentation pass)

The original specification above is preserved verbatim. Its
status section governs: reserved, documented, not implemented.
This annex restates the first-consumer obligations from that
section for index readers.

| Obligation | Source in the original |
|---|---|
| Add a writer | Current implementation state table |
| Add a reader | Current implementation state table |
| Add a regression test | Closing status text (obligation 5) |
| Keep engine rejection until then | Identity sections plus Test 8 note |
| Add JSON schema with the consumer | State table (schema row) |

## Handling rules

1. Never cite `SolIDX` as an implemented engine format.
2. Never add a dead-code stub for the reserved format.
3. The field table in the original is normative until a
   consumer lands its schema.
4. Status changes from reserved to implemented only when all
   three obligations above land together with tests.

## Cross-references

Category index: `codec-and-model/README.md` in this folder.
Identity ruling summary: `fusion/docs/decisions-and-rules/README.md`.
Engine index: `README.md` in this folder.
