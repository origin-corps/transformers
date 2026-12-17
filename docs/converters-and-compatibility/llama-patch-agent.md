# Dedicated Patch Agent — Instructions and Merge Ledger

Role (operator decision, 2026-12-06): patches to our vendored
quant-tensor/llama.cpp-based code are applied only through this dedicated patch
process. The patch agent (a named subagent/session operating under these
instructions) is the only path that moves upstream changes into the
vendored base. Everything is documented here: which merge, on which
llama.cpp-based latest state, what changed, how it was verified.

## Standing rules for the patch agent

1. **Base pins are truth.** Current bases: llama.cpp
   `4f96610ea3b7f35e27e16664dd5f3ece21cde843`, quant-tensor
   `4b326040f9303c302abf1ab9703261be2286b167` (see
   `docs/llama-migration-baseline.md`). Never patch against a floating
   "latest" — fetch, pin by full SHA, record it.
2. **Sync direction:** the standalone upstream tensor library repo is the
   source for the vendored subtree; each upstream pin carries a sync-marker
   file under `scripts/` (`sync-*.last`) naming the synced SHA. Check it
   before every sync and record the observed value in the ledger row.
3. **Fusion naming, native C++20.** Patched-in code is renamed to Fusion
   filenames/layout on import; Python upstream pieces convert to C++20.
   Upstream file names/paths are recorded in the ledger, never kept.
4. **Notices travel with code.** Every imported file keeps the MIT notice
   in `THIRD_PARTY_NOTICES.md` and carries a change notice (upstream path +
   pinned commit + summary of Fusion changes). No silent patches.
5. **Evidence or it didn't happen.** Each patch lands with build + relevant
   test output recorded (host run, or CI run link; else the slice is
   tagged `unverified`). Performance claims need same-commit A/B numbers.
6. **No upstream writes.** The patch agent never commits/pushes/PRs to
   quant-tensor-org repos. Our integration happens on Fusion branches, PR-gated
   per Fusion discipline (D-33): branch, small diff, Conventional Commits,
   checks + review comments addressed, explicit operator order for any
   commit/push/PR/merge.
7. **TODO ledger discipline.** Patches that touch files carrying
   TODO/FIXME/XXX/HACK markers either fix markers in scope or carry them
   into the ledger explicitly (see baseline doc recount). Deleting a
   marker without resolving it is forbidden; resolve-or-record only.
8. **One patch = one ledger row.** No batching several upstream changes
   into one row; revert = new row, never history rewrite of pushed work.

## Ledger row schema (required fields per row)

Beyond the table columns below, every row must carry in its summary or
verification text: `row_id` (sequential, never reused), `upstream_merge`
(upstream commit/PR being merged), `fusion_result` (branch + commit, PR
when opened), `dual_paths` (upstream path -> Fusion path per file group),
`reverts_row` (row id or `none`), `sync_evidence` (observed sync-marker
SHA), `verification` structured as command + host/CI link or the literal
tag `unverified`, and `todo_refs` (ledger marker ids touched). Rows
missing any field are incomplete and cannot close a TODO row.

## Merge ledger

| Date (UTC) | llama.cpp base | quant-tensor base | Patch / merge summary | Files touched | Verification |
|---|---|---|---|---|---|
| 2026-12-06 | `4f96610ea3b7f35e27e16664dd5f3ece21cde843` | `4b326040f9303c302abf1ab9703261be2286b167` | Foundation only: reference baselines pinned in `_ref/` (llama.cpp ff from `2ed8d09`, quant-tensor depth-1 clone); no code imported into this repo yet | none in this repo (docs/notices only) | quant-tensor standalone CPU build passed in reference tree (Ninja+clang Release, `quant-tensor` target) |
| 2026-12-06 | `4f96610ea3b7f35e27e16664dd5f3ece21cde843` | `4b326040f9303c302abf1ab9703261be2286b167` | Slice B vendor: upstream tensor library copied to `third_party/tensor-core/` with Fusion file/dir/target naming and full symbol rename (`quant_tensor_*` / `QUANT_TENSOR_*`); upstream paths recorded in commit message | `third_party/tensor-core/**` (new), docs rows | Configure+build PASS (Ninja+clang Release, CPU backend, 3 DLLs); smoke add-graph_program prints SMOKE_OK; case-insensitive upstream-name grep = only MIT copyright line in `LICENSE` |

| 2026-12-06 | `4f96610ea3b7f35e27e16664dd5f3ece21cde843` | `4b326040f9303c302abf1ab9703261be2286b167` (tensor-core in-tree) | L4 mtmd field: row_id L4-01; upstream_merge `4f96610` tools/mtmd/** (whole field, no merge commit -- initial import at pin); fusion_result branch `slice/l4-mtmd` (local commits, base `003c624`); dual_paths tools/mtmd/mtmd.h->include/quant/fusion_mtmd.h, mtmd-helper.h->include/quant/fusion_mtmd_helper.h, tools/mtmd/*.cpp|h->src/fusion_mtmd/fusion_mtmd*.cpp|h, tools/mtmd/models/*.cpp (73)->src/fusion_mtmd/models/*.cpp, mtmd-cli.cpp->src/fusion_mtmd/fusion_mtmd_cli.cpp (adapted rewrite, common/ layer is L1/L2-owned), vendor/{stb,miniaudio,sheredom,hash/sha256,hash/rotate-bits}->third_party/{stb_image,miniaudio,subprocess,fusion_mtmd_hash}/; reverts_row none; sync_evidence n/a (direct pin import, pin verified by rev-parse 4f96610 in _ref); verification Ninja+clang Release -DQUANT_TENSOR_CORE=ON -DQUANT_FUSION_MTMD=ON build PASS (-j2; host OOM at -j8), fusion_mtmd_media_smoke FUSION_MTMD_SMOKE_OK (BMP/stb + WAV/miniaudio + SHA-256 id + magic gate; env-gated ffprobe mp4 meta 854x358/240f), wire check clip.* 76/76 + projector names 99/99 + TN strings 333/333 identical; todo_refs GAP-L4-TEXT-01 (text glue stub, L2 owns), OPT passes 1-3 in docs/fusion-mtmd-port.md | `include/quant/fusion_mtmd*.h`, `src/fusion_mtmd/**`, `third_party/{stb_image,miniaudio,subprocess,fusion_mtmd_hash}/**`, `tests/test_fusion_mtmd_media.cpp`, CMake wiring, `docs/fusion-mtmd-port.md` (new), notices rows | PASS with GAP-L4-TEXT-01 (see port doc) |
| 2026-12-06 | `4f96610ea3b7f35e27e16664dd5f3ece21cde843` | `4b326040f9303c302abf1ab9703261be2286b167` | Slice L5 common layer (branch `slice/l5-common`, base `003c624`): row_id=L5-1; upstream_merge=none (initial import, not a merge); fusion_result=local commits on `slice/l5-common` (no push/PR); dual_paths=`common/{unicode,base64,json,log,file-lock,trie,json-schema,json-schema-to-grammar,console,subproc,http,ngram-cache,ngram-map,ngram-mod,hf-cache,download,peg-parser,preset}.cpp/.h` + `common/jinja/*` -> `src/common/fusion_*.cpp`, `include/fusion/common/fusion_*.h`, `include/fusion/common/jinja/*`; `common/common.h` params subset -> `include/fusion/common/fusion_params.h` + `fusion_core_seam.h`; `common/{arg,sampling,speculative,chat,fit}` -> Fusion-subset/API-seam versions in same layout; `common/build-info.*` -> generated `fusion_build_info.h` (Fusion version only); `vendor/nlohmann` -> `third_party/fusion-json`, `vendor/cpp-httplib` -> `third_party/cpp-httplib`, `vendor/sheredom` -> `third_party/subprocess`; reverts_row=none; sync_evidence=`scripts/sync-quant-tensor.last` at pin (unchanged, tensor pin `4b32604…`); verification=cmake Ninja+clang Release `-j1` build of `fusion-common` PASS + registered CTest `test_fusion_common` PASS (json ordered dump, jinja tiny-template apply, arg parse smoke, schema GBNF) on this host; todo_refs=pinned `common/**` markers carried or deferred per docs/fusion-common.md Unknowns (none closed silently) | `src/common/**`, `include/fusion/common/**`, `third_party/{fusion-json,cpp-httplib,subprocess}/**`, `CMakeLists.txt`, `THIRD_PARTY_NOTICES.md`, `docs/fusion-common.md` (new) |

New rows append here per patch. The "latest state" of our vendored base is
always the last row's llama.cpp+quant-tensor pins plus its patch chain — that is
the documented answer to "which merge is the latest base running".

## Documentation annex (added by the final documentation pass)

The original merge ledger above is preserved verbatim. This
annex explains how to read the pin chain without overstating it.

| Ledger element | Reading rule |
|---|---|
| llama.cpp base column | Upstream pin for that row, dated |
| quant-tensor base column | Tensor-library pin for that row, dated |
| Patch/merge summary | What was imported, adapted, or deferred |
| Files touched | Paths in that row's change scope |
| Verification | Build/test evidence recorded per row |

## Pin-chain discipline

1. The latest state is always the last row's pin pair plus its
   patch chain, per the original closing rule.
2. Foundation rows precede code-import rows; do not quote a
   foundation row as an import.
3. Vendor-copy rows record upstream paths in their commit
   messages; consult those messages for provenance.
4. Deferred markers carried from upstream are listed in the
   companion port/common records and are never closed silently.
5. New rows append per patch, per the original instruction.

## Cross-references

Category index: `converters-and-compatibility/README.md`.
Port record: `fusion-mtmd-port.md` (this folder). Common-layer
record: `fusion-common.md` (this folder). Engine index:
`README.md` in this folder.

## Documentation annex 2: pin-chain audit

| Audit point | Pass condition |
|---|---|
| Last row identified | Latest pins quoted with row date |
| Foundation vs import rows distinguished | No foundation row quoted as code import |
| Vendor provenance | Upstream paths traced to commit messages |
| Deferred markers | Carried or deferred per companion records |
| Verification per row | Build/test evidence named in the row |

## Cross-reference closure (annex 2)

Category index: `converters-and-compatibility/README.md`. Port
record: `fusion-mtmd-port.md` (this folder). Common record:
`fusion-common.md` (this folder). Engine index: `README.md` in
this folder.

## Documentation annex 3: pin-chain audit summary

| Element | Audit |
|---|---|
| Last row | Pins plus patch chain quoted |
| Foundation rows | Never quoted as imports |
| Deferred markers | Carried per companions |
| Verification | Per-row evidence named |

## Cross-reference closure (annex 3)

Category: `converters-and-compatibility/README.md`. Port:
`fusion-mtmd-port.md`. Common: `fusion-common.md`. Index:
`README.md` in this folder.
