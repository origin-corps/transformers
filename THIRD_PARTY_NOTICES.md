# Third-Party Notices — llama.cpp / quant-tensor migration foundation

This file is the attribution machinery required before any upstream code is
imported into Transformers-Fusion (see slice-8 licence audit, Fusion
superproject session report 2026-12-06). MIT code may be incorporated into
this Apache-2.0 project provided the MIT notices below are retained in all
copies or substantial portions, and Apache-2.0 section 4 duties are met
(copy of the Apache licence — see `LICENSE`; changed files carry prominent
change notices; copyright/attribution notices retained in source form).

## Pinned upstream sources

| Source | Pinned commit | Reference checkout |
|---|---|---|
| quant-tensor-org/llama.cpp (master) | `4f96610ea3b7f35e27e16664dd5f3ece21cde843` | `_ref/llama.cpp` (Fusion superproject) |
| quant-tensor-org/quant-tensor (master) | `4b326040f9303c302abf1ab9703261be2286b167` | `_ref/quant-tensor` (Fusion superproject) |

The llama.cpp pin's `scripts/sync-quant-tensor.last` contains exactly the quant-tensor pin
above: llama.cpp's `quant-tensor/` subtree is synced from the standalone quant-tensor repo.

## quant-tensor / llama.cpp — MIT License

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Import rules for quant-tensor/llama.cpp-origin code:

- Keep the upstream notice above in this file for every imported portion;
  do not re-head MIT files with a plain Apache header as if original work.
- Mark every modified imported file with a prominent change notice
  (Apache-2.0 §4(b)): upstream path + pinned commit + what was changed.
- Record each import in the patch ledger (`docs/llama-patch-agent.md`).

## Sub-licence inventory (status at foundation slice)

Evidenced present in the pinned upstream tree (not present in this repo yet):

| Component | Licence (evidence) | Import cleared? |
|---|---|---|
| nlohmann/json.hpp (`vendor/nlohmann`) | MIT (repo-root `licenses/LICENSE-jsonhpp`; header SPDX MIT). Note: `json-deep-nesting.patch` is an upstream-local patch on the vendored copy | **Imported (slice L5)**: `third_party/fusion-json/` (header copied as-is at pin `4f96610…`, MIT text in its `LICENSE`). Decision: the public API is the Fusion `fusion_json` PIMPL wrapper (`include/fusion/common/fusion_json.h`); the vendored header is included only in `src/common/fusion_json.cpp` and linked **PRIVATE** (`fusion_json_vendor` INTERFACE target, no include-dir propagation) |
| cpp-httplib (`vendor/cpp-httplib`) | MIT, yhirose (`vendor/cpp-httplib/LICENSE`) | **Imported (slice L5)**: `third_party/cpp-httplib/` (`httplib.h`/`httplib.cpp` as-is at pin, MIT text in its `LICENSE`; CMake target `httplib`). Linked **PRIVATE** to `fusion-common`. The wrapper header `fusion_http.h` is internal: its pure URL helpers are the documented public surface, and any TU including the client factory must link the `httplib` target itself |
| xxhash (`vendor/hash/xxhash`) | BSD-2-Clause (`vendor/hash/xxhash/LICENSE`) | Pending per-file import slice |
| sha1 (`vendor/hash/sha1`) | Public domain (header notice; no licence file) | Pending per-file import slice |
| miniaudio (`vendor/miniaudio`) | Public domain or MIT-0 at your option (header) | Imported (L4): `third_party/miniaudio/miniaudio.h`, header retained verbatim |
| sheredom subprocess (`vendor/sheredom`) | Public-domain dedication (header) | Imported (L4+L5+L3 deduplicated): single canonical copy `third_party/subprocess/include/sheredom/subprocess.h` (identical hashes verified at merge); targets `fusion_mtmd_subprocess` + `fusion_subprocess`
| stb_image (`vendor/stb`) | Public domain (header) | Imported (L4): `third_party/stb_image/stb_image.h`, header retained verbatim |
| sha256 (`vendor/hash/sha256`) | Public domain (2010-06-11 Igor Pavlov; `LICENSE` file) | Imported (L4): `third_party/fusion_mtmd_hash/sha256.{c,h}` + `LICENSE`, verbatim |
| rotate-bits (`vendor/hash/rotate-bits`) | MIT (Copyright (c) 2021 William Casarin; `LICENSE.md`) | Imported (L4): `third_party/fusion_mtmd_hash/rotate-bits/`, verbatim incl. licence |
| stb_image (`vendor/stb`) | Public domain (header) | Pending per-file import slice |
| sha256 (`vendor/hash/sha256`) | Public domain — `vendor/hash/sha256/LICENSE`: "2010-06-11 : Igor Pavlov : Public domain" (licence text read for this slice) | **Imported (L3 model-server slice)** — `third_party/hash/sha256/{sha256.h,sha256.c,LICENSE}` |
| rotate-bits (`vendor/hash/rotate-bits`) | MIT, William Casarin (`vendor/hash/rotate-bits/LICENSE.md`, retained verbatim in `third_party/hash/rotate-bits/LICENSE.md`) | **Imported (L3 model-server slice)** — `third_party/hash/rotate-bits/rotate-bits.h` (sha256 dependency) |

| Unsloth + Unsloth-Zoo source review (scratch `.ref`, no repo import) | Unsloth `.ref/unsloth` commit `8fe88b79644f22ef2b040d914f90800cee4deed7`: top-level `LICENSE` Apache-2.0; `COPYING`; per-file SPDX notices remain (e.g. `_gc_kwargs.py` `AGPL-3.0-only`); Unsloth `pyproject.toml` requires `unsloth_zoo>=2026.12.3`; Unsloth-Zoo repo reports LGPL-3.0. Top-level licence alone is not per-file clearance | **No Unsloth/Unsloth-Zoo code imported.** Public docs + repo evidence read as specs; Fusion additions are independently authored C++20; provenance in `docs/unsloth-training-adoption.md`, `docs/hf-quant-adapters.md`. No new obligations from this slice; any future vendored copy needs per-file licence review + notices |
| quant-format-adapters (`third_party/quant-format-adapters/`, slice/hf-quants) | **Fusion-authored clean-room code - zero vendored third-party code.** GPTQ/AWQ/bitsandbytes/FP8/EXL3-classic input-side checkpoint dequantizers reimplemented from public format specs/papers (per-format provenance + assumption tags in that directory's `README.md`); `.ref` checkouts were read as specs only, no code imported, so no new licence obligations arise from this directory |
| Checkpoint-format reference clones review (scratch `.ref`, no repo import) | `.ref/gptq` (IST-DASLab/gptq, Apache-2.0), `.ref/awq` (mit-han-lab/llm-awq, MIT), `.ref/autoawq` (casper-hansen/AutoAWQ, MIT), `.ref/auto_gptq` (ModelCloud/GPTQModel, Apache-2.0 `licenses/LICENSE.apache` plus a `licenses/SWORDFISH` AGPL-3.0 text file present in that checkout), `.ref/bitsandbytes` (bitsandbytes-foundation, MIT), `.ref/exllamav3` (turboderp-org, MIT) — per-file notices still govern | **No code imported from any clone.** Read as format evidence only (packing layouts, scalar references); implementations are independently authored C++20. Any future vendored copy requires per-file licence review + notices here |

NOT yet cleared — contents not yet read licence-by-licence; no code from
these sources may be imported until each licence text is read and added
here: `gguf-py` licence files,
all `ui/**` licence files, ExLlamaV3-vendored components (fla/Marlin/
FlashAttention — noted as vendored debts upstream, licences UNKNOWN).
here: `gguf-py` licence files, all `ui/**` licence files,
ExLlamaV3-vendored components (fla/Marlin/FlashAttention — noted as
vendored debts upstream, licences UNKNOWN).

## L4 imports (2026-12-06, branch `slice/l4-mtmd`)

Multimodal field ported from `tools/mtmd/**` @
`4f96610ea3b7f35e27e16664dd5f3ece21cde843` (MIT, notice above retained in
this file and per-file change notices in source). Vendored single-header /
small deps for it, licence headers retained in-tree:

- `third_party/stb_image/stb_image.h` — stb_image v2.34, public domain
  (header notice at top of file; "no warranty" terms in header).
- `third_party/miniaudio/miniaudio.h` — miniaudio v0.11.26, public domain
  or MIT-0 at your option (licence statements at end of header).
- `third_party/subprocess/subprocess.h` — sheredom subprocess,
  public-domain dedication in header.
- `third_party/fusion_mtmd_hash/` — public-domain SHA-256 (Igor Pavlov,
  `LICENSE` in dir) + MIT rotate-bits (William Casarin, `LICENSE.md` in
  subdir) + renamed C++ hex wrapper (`fusion_mtmd_hash_*`).

Dropped in this slice (recorded in `docs/fusion-mtmd-port.md`):
deprecation-warning stub exes, `legacy-models/*.py`, debug tool exe.

## Alternatives baselines (reference only — no code imported)

Reference clones exist in the Fusion superproject `_ref/` for research:
ExLlamaV3 @ `1a572759...`, MLX @ `7666ea57...`, MLX-LM @ `3c5fda5...`,
Lemonade @ `c9c1df7...`. Alternatives contribute IDEAS reimplemented in
C++20 (operator-confirmed rule), except Lemonade's Apache-2.0 C++ server
scaffolding which may be selectively imported by a named slice (its
GPL-2.0-with-syscall-note header carve-out excluded). AGPL-3.0 systems
(TextGen, KoboldCpp own code), proprietary systems (LM Studio), and
MAX-Licence portions (Modular MAX) must never be code-imported here.

Last updated: 2026-12-06 (L4 mtmd slice, branch `slice/l4-mtmd`, on top of
Slice A/B foundation). Upstream code present: tensor-core (Slice B) and
the L4 multimodal field + vendored deps above, all under the MIT/public-
domain/MIT-0 notices retained here and in-source.
Last updated: 2026-12-06 (slice L5 common layer, branch `slice/l5-common`,
base `003c624`). Slice L5 additions: the three rows marked Imported above,
plus the MIT-licensed common-layer translations under `src/common/` and
`include/fusion/common/` (each file carries its Apache-2.0 s.4(b) change
notice with the pinned upstream path; the upstream MIT notice above covers
them).
Last updated: 2026-12-06 (Slice A foundation, branch
`feat/llama-provenance-foundation`). No upstream code is present in this
repo yet at the time of writing; this file precedes the first import.

## L3 model-server slice imports (2026-12-06, branch `slice/l3-server`)

Vendored under `third_party/` from the pinned upstream tree @ `4f96610`
(reference `_ref/llama.cpp`), each with its licence text retained in-tree:

- `third_party/cpp-httplib/` — cpp-httplib (httplib.h/.cpp), MIT, Copyright
  (c) 2017 yhirose; full text in its `LICENSE`.
- `third_party/nlohmann/` — json.hpp (single header), MIT, Copyright (c)
  2013-2025 Niels Lohmann; full text in its `LICENSE`. The upstream-local
  `json-deep-nesting.patch` was NOT carried.
- `third_party/hash/sha256/` — SHA-256, public domain (Igor Pavlov, 2010);
  notice in its `LICENSE`.
- `third_party/hash/rotate-bits/` — rotate-bits.h, MIT, Copyright (c) 2021
  William Casarin; full text in its `LICENSE.md`.
- `third_party/sheredom/` — subprocess.h, free and unencumbered software
  released into the public domain (Unlicense dedication in the file header).

The translated server sources in `src/model_server/model_*.cpp` carry a
per-file change notice (pinned upstream path + commit + Fusion changes),
per Apache-2.0 section 4(b) above.

## HF Transformers — Apache-2.0 spec-derived material (HF wave, 2026-12-07)

Reference checkout: superproject `.ref/transformers` (no own `.git`;
`__version__ = "5.27.0.dev0"` in `src/transformers/__init__.py`; repo-root
`LICENSE` is Apache-2.0, "Copyright 2018- The Hugging Face team").
Full mapping register: `docs/hf-transformers-inventory.md`.

What was derived (semantics reimplemented in original C++20; no upstream
Python code copied, no vendored files):

- `src/adapters/include/adapters/hf_config.h` /
  `src/adapters/src/hf_config.cpp` — `config.json` /
  `generation_config.json` field semantics (PretrainedConfig /
  GenerationConfig naming, defaults-null handling, text_config overlay,
  rope-parameter sub-objects) and HF-config → FusionArchHyperparams
  mapping for text-decoder families.
- `src/adapters/include/adapters/hf_tokenizer_spec.h` /
  `src/adapters/src/hf_tokenizer_spec.cpp` — `tokenizer.json` document
  shapes (model/normalizer/pre-tokenizer/post-processor/decoder/
  added_tokens) and their mapping onto Fusion `VocabConfig` sessions.
- `src/adapters/include/adapters/hf_json.h` — Fusion's own minimal JSON
  parser, extracted from the pre-existing HF converter in this repo
  (not upstream material).

This project is not endorsed by, affiliated with, or sponsored by the
Hugging Face team. Apache-2.0 licence text: see `LICENSE` in this repo
(core terms) — the reference checkout's licence text was verified
in-tree at inventory time as described in
`docs/hf-transformers-inventory.md`.
