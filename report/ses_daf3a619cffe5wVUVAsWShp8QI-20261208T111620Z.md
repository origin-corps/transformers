# Session report — install/packaging + public API audit (agent 16, FINAL WAVE)

- Session ID: `ses_daf3a619cffe5wVUVAsWShp8QI`
- UTC timestamp: 2026-12-08T11:16:20Z
- Worktree: `transformers/.ztmp/wt-install`, branch `slice/install-audit`, base `080aa72`
- Build dir: `transformers/.ztmp/build-install` (Ninja, Release, clang++ 22.1.7,
  integrator flags `-DQUANT_TENSOR_CORE=ON`, model server ON, `-j1` throughout)

## Task

Install/packaging + public API audit (uncovered field). If install is broken,
fix it (additive CMake install rules); inventory installed tree vs docs/CMake
promises; external consumer against installed tree only; exported-header
self-containment; no upstream ggml/llama tokens in installed public headers
except wire strings; `quant_config.h` present+correct; `docs/install-audit.md`;
gate = install smoke + consumer run + touched tests `-j1` (never grammar/seams);
Conventional commit; no push/PR.

## Inputs read

Root `CMakeLists.txt` (P2 install block: 11 tools + `include/quant` only, no
libs, no package config), `src/common/CMakeLists.txt`, vendored CMake files
(`fusion-json`, `subprocess`, `cpp-httplib`, `fusion_mtmd_hash`, `tensor-core`),
`quant_config.h.in`, public headers under `include/{quant,context,fusion}`,
`tests/test_fusion_context_path.cpp` (read-only reference for the context API;
not run — seams excluded), integrator flags from
`docs/alternatives-ideas-closure.md`.

## Actions taken

1. Created worktree `slice/install-audit` from `080aa72` in
   `transformers/.ztmp/wt-install`.
2. Baseline: full `-j1` build with integrator flags (initial default-flags
   build exposed `test_ggmltodo_fixes` requiring tensor-core; reconfigured
   with `QUANT_TENSOR_CORE=ON`). Baseline `cmake --install` inventory:
   198 files (11 bins, 4 tensor libs, quant headers only, no Fusion libs,
   no context/fusion headers, no TransformersFusion package).
3. Gaps fixed (additive CMake only, no source changes):
   - Install + export all libraries (`quant_*`, `fusion-common`, vendored
     deps, tensor-core libs when enabled) as `TransformersFusion::*`.
   - Install `include/context`, `include/fusion`, adapters/inferno/gle/engine
     public headers, vendored `sheredom/subprocess.h` + `httplib.h`.
   - New `cmake/TransformersFusionConfig.cmake.in` + version file + EXPORT.
   - Wrap all PUBLIC include dirs in BUILD/INSTALL interfaces
     (root, `src/common`, `fusion_mtmd_hash`).
   - Install every built tool (52 exes) via TARGET-guarded lists.
   - Package config aliases `OpenMP::OpenMP_C`→`OpenMP_CXX` for CXX-only
     consumers when tensor-core is enabled.
   - Found+reverted a PUBLIC_HEADER regression (vendored quant-tensor
     header paths are relative to its own tree) with an explanatory comment.
4. Verified: clean `-j1` rebuild (EXIT 0, 0 FAILED); fresh
   `cmake --install` (EXIT 0, 329 files); external consumer in build dir
   against installed tree only (`CONSUMER-PASS`); second CXX-only tensor
   consumer (links `quant_arch_models`, runs); header scans
   (234/234 standalone; token scan below); targeted ctest `-j1`
   4/4 passed (`test_block_codec`, `test_fusion_common`, `test_model_wire`,
   `test_hf_converter`); configure-only checks with all options OFF and with
   defaults both generate clean. Three optimization passes on the diff
   (correctness / performance / simplification) recorded in the audit doc.
5. Wrote `docs/install-audit.md` and this report; committed Conventional.

## Outputs / evidence

- Before: 198 files. After: 329 files (52 bin, 37 lib, 234 headers, package).
- Consumer output: `Q_4 round-trip RMSE=0.047622`, `QUANT_VERSION=1.1.0`,
  `fusion_context candidates size=4 ... argmax_id=1`, `CONSUMER-PASS`.
- Self-containment: `ALL 234 HEADERS SELF-CONTAINED` after shipping
  `httplib.h` (before: 232/233, `fusion_http.h` failed).
- Tokens: no `ggml_*` code identifiers; one `llama_*` arch-family function
  (`llama_family_name`, cf. `QuantArch::Llama`); ggml/llama strings are
  wire/arch data only (`tokenizer.ggml.*`, `"llama"` arch name).
- `quant_config.h` installed and correct (1.1.0, AVX2 defined).

## Ran / passed / failed / skipped

- Ran: full `-j1` builds (baseline + clean rebuild + incremental), installs,
  2 consumers, header scans, 4 targeted tests, 2 configure-only combos.
- Passed: all of the above (details in `docs/install-audit.md`).
- Failed (found + fixed): PUBLIC_HEADER install regression (reverted);
  CXX-only OpenMP_C generate failure (alias shim added);
  `fusion_http.h` standalone failure (httplib.h shipped).
- Skipped: grammar/seam tests (per task rules); tensor-core=OFF full build
  (configure-only verified; full OFF build is integrator's gate).

## Verified vs inferred

- Verified by execution: install contents, consumer compile+run (×2),
  header self-containment, targeted tests, option-combination generation.
- Inferred/documented: token-scan exceptions classified by reading headers;
  OFF-combination runtime behavior inferred from guards + generation success.

## Honesty / limits

- Single host/config (Windows, clang++ 22, Ninja, Release). Shared-lib and
  Linux/macOS install paths not exercised. Consumers must match build type.
- `llama_family_name` retained deliberately (arch naming, out of scope to
  rename); documented rather than hidden.
- No secrets handled. No push/PR (per task). Server restarts interrupted
  builds twice; each resumed build was re-run to completion before installs.

## Blockers / left undone

- None blocking. Left for integrator: merge `slice/install-audit`;
  optional follow-up: full `QUANT_TENSOR_CORE=OFF` build+install gate.

## Next

Integrator merges branch; audit doc + inventories are the record.
