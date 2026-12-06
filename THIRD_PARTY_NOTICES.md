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
| nlohmann/json.hpp (`vendor/nlohmann`) | MIT (repo-root `licenses/LICENSE-jsonhpp`; header SPDX MIT). Note: `json-deep-nesting.patch` is an upstream-local patch on the vendored copy | Pending per-file import slice |
| cpp-httplib (`vendor/cpp-httplib`) | MIT, yhirose (`vendor/cpp-httplib/LICENSE`) | Pending per-file import slice |
| xxhash (`vendor/hash/xxhash`) | BSD-2-Clause (`vendor/hash/xxhash/LICENSE`) | Pending per-file import slice |
| sha1 (`vendor/hash/sha1`) | Public domain (header notice; no licence file) | Pending per-file import slice |
| miniaudio (`vendor/miniaudio`) | Public domain or MIT-0 at your option (header) | Pending per-file import slice |
| sheredom subprocess (`vendor/sheredom`) | Public-domain dedication (header) | Pending per-file import slice |
| stb_image (`vendor/stb`) | Public domain (header) | Pending per-file import slice |

NOT yet cleared — contents not yet read licence-by-licence; no code from
these sources may be imported until each licence text is read and added
here: `gguf-py` licence files, `vendor/hash/sha256`, `vendor/hash/rotate-bits`,
all `ui/**` licence files, ExLlamaV3-vendored components (fla/Marlin/
FlashAttention — noted as vendored debts upstream, licences UNKNOWN).

## Alternatives baselines (reference only — no code imported)

Reference clones exist in the Fusion superproject `_ref/` for research:
ExLlamaV3 @ `1a572759...`, MLX @ `7666ea57...`, MLX-LM @ `3c5fda5...`,
Lemonade @ `c9c1df7...`. Alternatives contribute IDEAS reimplemented in
C++20 (operator-confirmed rule), except Lemonade's Apache-2.0 C++ server
scaffolding which may be selectively imported by a named slice (its
GPL-2.0-with-syscall-note header carve-out excluded). AGPL-3.0 systems
(TextGen, KoboldCpp own code), proprietary systems (LM Studio), and
MAX-Licence portions (Modular MAX) must never be code-imported here.

Last updated: 2026-12-06 (Slice A foundation, branch
`feat/llama-provenance-foundation`). No upstream code is present in this
repo yet at the time of writing; this file precedes the first import.
