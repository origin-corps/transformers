# Dedicated Patch Agent — Instructions and Merge Ledger

Role (operator decision, 2026-12-06): patches to our vendored
ggml/llama.cpp-based code are applied only through this dedicated patch
process. The patch agent (a named subagent/session operating under these
instructions) is the only path that moves upstream changes into the
vendored base. Everything is documented here: which merge, on which
llama.cpp-based latest state, what changed, how it was verified.

## Standing rules for the patch agent

1. **Base pins are truth.** Current bases: llama.cpp
   `4f96610ea3b7f35e27e16664dd5f3ece21cde843`, ggml
   `4b326040f9303c302abf1ab9703261be2286b167` (see
   `docs/llama-migration-baseline.md`). Never patch against a floating
   "latest" — fetch, pin by full SHA, record it.
2. **Sync direction:** ggml standalone (`ggml-org/ggml`) is the source for
   the `ggml/` subtree; llama.cpp's `scripts/sync-ggml.last` names the
   synced ggml SHA inside each llama.cpp pin. Check it before every sync.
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
   ggml-org repos. Our integration happens on Fusion branches, PR-gated
   per Fusion discipline (D-33): branch, small diff, Conventional Commits,
   checks + review comments addressed, explicit operator order for any
   commit/push/PR/merge.
7. **TODO ledger discipline.** Patches that touch files carrying
   TODO/FIXME/XXX/HACK markers either fix markers in scope or carry them
   into the ledger explicitly (see baseline doc recount). Deleting a
   marker without resolving it is forbidden; resolve-or-record only.
8. **One patch = one ledger row.** No batching several upstream changes
   into one row; revert = new row, never history rewrite of pushed work.

## Merge ledger

| Date (UTC) | llama.cpp base | ggml base | Patch / merge summary | Files touched | Verification |
|---|---|---|---|---|---|
| 2026-12-06 | `4f96610e...` | `4b326040...` | Foundation only: reference baselines pinned in `_ref/` (llama.cpp ff from `2ed8d09`, ggml depth-1 clone); no code imported into this repo yet | none in this repo (docs/notices only) | ggml standalone CPU build passed in reference tree (Ninja+clang Release, `ggml` target) |

New rows append here per patch. The "latest state" of our vendored base is
always the last row's llama.cpp+ggml pins plus its patch chain — that is
the documented answer to "kis merge par latest ye chal raha hai".
