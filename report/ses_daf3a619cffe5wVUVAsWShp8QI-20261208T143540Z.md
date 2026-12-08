# Session report (addendum) — re-verification on integrator tip d56c944

- Session ID: `ses_daf3a619cffe5wVUVAsWShp8QI`
- UTC timestamp: 2026-12-08T14:35:40Z
- Branch: `slice/install-audit` moved `351d2aa` → `d56c944` (integrator
  cherry-picked the install change as `f0d5d0b`, plus
  `quant_format_adapters` export fix `96a7f5a`/`20b9ac4`/`9e5400d`)
- Scratch build: `transformers/.ztmp/build-install2` (Ninja/Release/clang++,
  `QUANT_TENSOR_CORE=ON`, model server ON), `-j1` targeted

## Actions

- Verified merged state: integrator tip contains the install change +
  format-adapters export fix; branch reset to `d56c944`.
- Found remaining defect: `tools/fusion` gated all tensor-core tools on
  `NOT TARGET fusion-imatrix`; root defines that target under
  `QUANT_BUILD_ADAPTERS=ON`, silently dropping quantize/gguf-split/
  export-lora/cvector-generator/results/rpc. Scoped the guard to
  fusion-imatrix creation only.
- Clean configure from scratch (adapters OFF) + adapters-ON configure:
  both generate clean, no CMP0002. Targeted `-j1` build of all install
  targets: 558/558. Install: 336 files (38 libs, 240 headers).
- External consumer vs new prefix: `CONSUMER-PASS`. Header scan:
  240/240 self-contained; token scan unchanged (1 documented arch token).
- Docs addendum appended to `docs/install-audit.md`; committed Conventional.

## Ran/passed/failed/skipped

- Ran: 2 configures, targeted build, install, consumer, header scans.
- Passed: all above. Failed during setup only: two targeted-build attempts
  named non-buildable targets (INTERFACE libs; adapters-gated root tools) —
  corrected target list, no source impact.
- Skipped: grammar/seams; full-default test build (targeted install gate).

## Verified vs inferred

- Verified by execution: configure (both guard branches), targeted build,
  install inventory, consumer run, header self-containment.
- Inferred: adapters-ON install duplication for fusion-imatrix is harmless
  (generate-clean; same-destination overwrite) — not install-executed.

## Blockers / next

None. No push/PR. Integrator: merge `slice/install-audit` (guard fix).
