# fusion-common — shared/common layer (slice L5)

Status: implemented and building on branch `slice/l5-common` (base
`003c624`), pinned upstream `4f96610ea3b7f35e27e16664dd5f3ece21cde843`
(`_ref/llama.cpp`, `common/**`). Static library target: `fusion-common`
(`src/common/CMakeLists.txt`, option `QUANT_BUILD_FUSION_COMMON`, default
ON). Every translated file carries an Apache-2.0 s.4(b) change notice with
its pinned upstream path. Guidance-sampler support is dropped entirely.

## JSON wrapper decision (recorded)

KEEP the PIMPL wrapper, renamed `fusion_json` (`include/fusion/common/fusion_json.h`):
ordered object keys, `parse`/`parse_no_throw`, `dump`/`dump_safe`, `at`/`operator[]`,
typed `get<T>()` for the instantiated plain types, iteration/items views.
The vendored JSON library (`third_party/fusion-json/`, MIT) is included only
in `src/common/fusion_json.cpp` and linked PRIVATE (`fusion_json_vendor`
INTERFACE target with no propagation). It never appears in a public header.
Licence row: `THIRD_PARTY_NOTICES.md` (nlohmann/json MIT row, slice L5).

HTTP likewise: vendored HTTP library (`third_party/cpp-httplib/`, MIT) is
linked PRIVATE. `fusion_http.h` is internal (its client factory returns the
vendored client type); the documented public surface is the pure helpers:
`fusion_http_parse_url`, `fusion_http_format_host`, `fusion_http_resolve_location`,
`fusion_http_is_loopback`, `fusion_http_proxy_bypass`, `fusion_http_show_masked_url`,
`fusion_http_get_free_port`, struct `fusion_http_url`. Any TU including the
factory must link the `httplib` target itself.

## API surface (public headers under `include/fusion/common/`)

- `fusion_core_seam.h` — core-engine seam types/tables the common layer
  consumes: `fusion_token`, `FUSION_TOKEN_NULL`, token-data layouts,
  `fusion_vocab_ops`, `fusion_core_sampler_ops` (chain/leaf inits with the
  pinned argument shapes, candidate access, sampled-token shortcut).
  Concrete core/vocab/grammar engines fill these tables (slices L1/L2).
- `fusion_params.h` — params subset actually consumed: `fusion_params`,
  `fusion_params_sampling`, `fusion_params_model`,
  `fusion_params_speculative` (+draft/ngram sub-structs),
  `fusion_params_diffusion`, cpu params, grammar/trigger structs, example/
  sampler/speculative/reasoning enums. Tool-only field groups not consumed
  here (finetune/imatrix/passkey/cvector/bench/TTS blocks) are omitted.
- `fusion_common.h` — string utils (`string_format`, split/join/strip/lcs/
  repeat/replace, `string_parse_kv_override`, `string_process_escapes`,
  `glob_match`), env/filesystem/tty helpers, CPU-param postprocessing,
  `fusion_tokenize`/`fusion_token_to_piece` over the vocab seam.
- `fusion_json.h` — see decision above.
- `fusion_log.h` — `fusion_log_level` (pinned numeric values; TRACE added
  so the trace macro is usable), worker-thread log, `FUSION_LOG_*` macros,
  JSONL logging over `fusion_json`.
- `fusion_unicode.h`, `fusion_base64.hpp`, `fusion_trie.h` (symbol trie +
  Aho-Corasick), `fusion_file_lock.h`, `fusion_subproc.h`.
- `jinja/` — whole Jinja engine: lexer, parser, runtime, value, string,
  caps capabilities probing (namespace `fusion_jinja`).
- `fusion_chat.h` — chat message/tool structures, OpenAI-compatible
  parse/serialize, direct Jinja template application
  (`fusion_chat_templates_init/apply`, generation-prompt suffix, marked
  prompt parts), grammar from JSON schema.
- `fusion_sampler.h` — common sampler over the core chain: init with the
  pinned chain-construction logic (penalties/dry/top-k/top-p/min-p/xtc/
  typical/temp-ext/infill/adaptive-p/mirostat, greedy-vs-dist selection),
  grammar rejection-resample loop, rejection-sampling accept, type
  name/char mapping + aliases, preserved-token/grammar-trigger helpers.
  The reasoning-budget sampler is dropped in this slice.
- `fusion_speculative.h` — pure helpers implemented (type names/maps,
  `n_max`, synth rates validation/resolution, output limits,
  `fusion_base_params_to_speculative`, draft-GGUF inference via a small
  self-contained GGUF KV reader). Engine entry points are declared for
  the core slice (see Unknowns).
- `fusion_ngram_cache.h`, `fusion_ngram_map.h`, `fusion_ngram_mod.h` —
  n-gram draft engines over `fusion_token`.
- `fusion_json_schema.h` — JSON-Schema document model
  (`fusion_chat_schema_from_json`).
- `fusion_schema_grammar.h` — schema -> GBNF **text** generation
  (`fusion_schema_to_grammar`, `fusion_gbnf_format_literal/rule_name`,
  `fusion_build_grammar`). Boundary: this slice produces grammar text;
  parsing/matching consumption is the grammar-engine slice's
  (`include/quant/grammar.h` there), which takes the GBNF string.
- `fusion_peg_parser.h` — whole PEG parser core + builder (special-token
  table built through the vocab seam).
- `fusion_arg.h` — arg registry (`fusion_arg`, handlers on
  `fusion_params`), `fusion_params_parse`, `fusion_params_to_map`,
  `fusion_params_parser_init` with the server/tools option subset,
  `fusion_models_handler_*` (HF/URL/docker resolution over download).
- `fusion_preset.h` — INI preset load/save/cascade (PEG-parsed), cache and
  models-dir preset generation.
- `fusion_download.h`, `fusion_hf_cache.h` (namespace `fusion_hf_cache`),
  `fusion_http.h` (internal, above).
- `fusion_console.h` — console display/readline/spinner (namespace
  `fusion_console`).
- `fusion_fit.h` — fit status/row/report types; entry points declared for
  the core slice (see Unknowns).
- `fusion_build_info.h` — **generated** header (Fusion project version and
  compiler/target strings only; no upstream git scraping).

## Trie boundary vs slice L2

Checked read-only at integration time: `wt-l2` has `grammar.h`,
`json_schema.h`, `json_schema_to_grammar.h`, `text_unicode.h` etc. in
progress but **no** `include/quant/literal_trie.h`. This slice's
`fusion_trie` is the common-layer symbol trie (codepoint/token symbols)
used by schema->GBNF text generation and the PEG parser. If L2 lands a
literal trie later, the integrator dedupes; no API here depends on L2
trie types.

## Wire/path compatibility strings (exempt from the zero-name rule, listed)

- Env/preset keys: `LLAMA_ARG_*` / `LLAMA_ARG_NO_*` literals (preset file
  and env-var wire format), `LLAMA_CACHE` env name (read as fallback after
  `FUSION_CACHE`).
- On-disk cache/config subdirectories named `llama.cpp` under the cache/
  config roots (keeps previously downloaded caches discoverable).
- `tokenizer.ggml.add_bos_token` in the `--override-kv` help example (that
  is the actual GGUF metadata key users must pass).
- Vendored-library names appear only in `third_party/` itself, in the
  internal `fusion_http.h`, and in PRIVATE TUs (`fusion_json.cpp`,
  `fusion_download.cpp`, `fusion_hf_cache.cpp`) — the recorded PRIVATE
  link decision above.

Grep proof (this worktree, headers+sources under `include/fusion` and
`src/common`): case-insensitive `llama|ggml` hits are exactly the lines
listed above (65 lines: `LLAMA_ARG_*` env/preset literals, the
`LLAMA_CACHE` fallback, the two cache/config path segments, and the GGUF
metadata example). No upstream library name appears in identifiers,
comments, or log text.

## Optimization passes (labelled)

- **OPT-1 — arg parse map** (`src/common/fusion_arg.cpp`): one
  `unordered_map` from option spelling to option built once per parse
  (positive and negated spellings) instead of linear scans per token.
- **OPT-2 — exact-size format buffer** (`src/common/fusion_common.cpp`,
  `string_format`): first `vsnprintf` pass sizes the buffer exactly, one
  allocation, no fixed-size retry loop.
- **OPT-3 — sampler candidate copy + static alias map**
  (`src/common/fusion_sampling.cpp`): `set_logits` copies the engine
  candidate array once per sample (no per-token accessor calls), and the
  sampler name/alias map is built once (function-local static) instead of
  per `types_from_names` call.

## Unknowns / deferred (honest list)

1. **Core-engine seams**: `fusion_sampler_init/sample`, chat tokenize
   helpers and PEG special-token tables need `fusion_vocab_ops` /
   `fusion_core_sampler_ops` tables from the core/vocab/grammar slices.
   Logic is fully translated; without a table the calls fail closed with
   a clear error. `fusion_sampler_n_max(const fusion_speculative*)` and
   `fusion_speculative_get_synth_probs` return empty/0 until the engine
   object exists (documented in the header).
2. **Speculative engine entry points** (`fusion_speculative_init/process/
   draft/accept/state`, init-result carrier needing model load) are
   declared for the core slice, not implemented here.
3. **Chat parsing**: automatic PEG parser generation and the legacy
   per-format C++ template renderers (in the pinned `chat.cpp`) are
   deferred to the chat-parse slice. `fusion_chat_parse` throws a clear
   deferred error; non-Jinja template application likewise. The caps-based
   message normalizer is reduced (content-mode selection + role mapping).
4. **Fit measurement** (`fusion_fit_params/measure_memory`) needs core
   model/context parameter structs; only the router-facing data types and
   declarations land here.
5. **Arg subset**: `fusion_params_parser_init` registers the server/tools
   subset only (~50 options). Per-tool groups (bench/finetune/imatrix/
   passkey/tts/export-lora/...) and removed-device printing
   (`fusion_print_available_devices` logs the core-slice ownership) are
   deferred with those tools. `params.lr` (finetune) is not carried.
6. **Per-file `common.h` dependency usage** (why each dropped include was
   safe): json-schema/schema-grammar used only the recursion-limit macro
   and string helpers (now in `fusion_common.h`); log used only tty color
   helpers (now included); console used only the log flush API; ngram-*
   used only token/clock types; download used only params-model fields
   (now the subset type) + env/tty helpers; hf-cache used only env +
   model-endpoint helpers; peg-parser used only log/string/trie/unicode
   plus the vocab table seam. Details are in each file's change notice.
7. TODO/FIXME markers from the pinned `common/**` files: carried markers
   were either retained in the translated text or are listed here as
   deferred with their owning slice above (none silently deleted as
   "done"); a full marker recount belongs to the integrator's ledger pass.

## Tests

Registered CTest `test_fusion_common` (`src/common/test_fusion_common.cpp`):
fusion_json ordered-keys/dump/parse round-trip, Jinja chat-template apply
on a tiny template (prompt + generation prompt), arg parse + to_map smoke,
schema->GBNF text generation. Build/run evidence is recorded in the slice
report; pass = exit 0 with `test_fusion_common: ALL OK`.
