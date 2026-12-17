# Getting Started (Engine)

Setup and first-build records for the Transformers-Fusion engine.
The superproject quick start lives at `fusion/docs/getting-started/`;
this category indexes the engine-specific guides that already exist
in `transformers/docs/`.

## Records in this category

| File | Actual contents (headings read) |
|---|---|
| `../snapdragon-setup-guide.md` | Snapdragon device setup guide. Setup steps and prerequisites live in the file; this page indexes it without restating device-specific steps that must be followed in place. |
| `../install-audit.md` | "Install / packaging + public API audit": Verdict; Before/after inventory; External consumer proof (installed tree only); Public header audit; Verification commands (all `-j1`, targeted); Optimization passes over the diff; Files changed; Addendum (re-verification on integrator tip `d56c944`, 2026-12-08). |

## Canonical build sequence

The engine is C++20, built with CMake, Ninja, and clang. The
conventional build tree on this machine is `build-norm/`:

```powershell
cmake --build build-norm
ctest --test-dir build-norm -C Release --output-on-failure
```

Run from the `transformers/` directory. From the Fusion root the
same commands read `transformers/build-norm`.

## Configure reference (from the engine specification record)

`INFERNO.md`'s header block records the configure shape used for
the engine build:

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++
```

Compiler record there: Clang 22.1.7 lineage, C++20, Ninja, MSVC
runtime — a dated host record. Re-confirm the local toolchain
version in any new setup record instead of copying the line as a
current claim about every machine.

## What "working" means

1. Configure succeeds in the chosen build tree.
2. The build completes without errors.
3. The registered test suite passes under `ctest`.
4. For install claims: the installed tree alone (not the dev tree)
   builds an external consumer — the install audit's
   external-consumer proof section is the model.

## Live counts a fresh reader should re-read

| Surface | Live listing size (final pass) |
|---|---|
| `include/quant/` public headers | 165 entries |
| `tests/` directory | 150 entries |
| `src/codec/` | 22 files |
| `src/model/` | 34 entries |
| `src/inference/` | 14 files |
| `src/trainer/` | 29 files |

Registered tests are defined by `tests/CMakeLists.txt`, not by the
directory count. Older prose totals are stale until re-read.

## Rules for new setup records

- State host and toolchain evidence explicitly.
- Record exact commands and observed output.
- Use dated addenda (the install-audit pattern) instead of
  rewriting history in place.
- Device guides state their device scope in the first section.
- A setup claim without a verification run is labeled unverified.

## Cross-references

Superproject start: `fusion/docs/getting-started/README.md`.
Engine deep map: `fusion/docs/transformers-engine/README.md`.
Build failures: `fusion/docs/troubleshooting/README.md`.
Engine index: `../README.md`.

## Detailed annex: build-failure triage

| Symptom | First check | Fix owner |
|---|---|---|
| Configure fails on generator | Ninja/clang availability per record | Local toolchain |
| Stale cache after tree moves | Build directory paths | Reconfigure in a fresh build tree |
| One test fails by name | Open that test source under `tests/` | Test or code, whichever evidence indicts |
| Whole suite red | Base is broken; do not proceed | Stop; report red honestly |
| Install consumer fails | Installed-tree proof in install audit | Packaging, not dev-tree state |

## Install-audit reading guide (headings in order)

1. Verdict — the audit's bottom line; read it last although it
   is printed first.
2. Before/after inventory — what the diff changed.
3. External consumer proof (installed tree only) — the
   strongest section; dev-tree success is not a substitute.
4. Public header audit — API surface discipline.
5. Verification commands (all `-j1`, targeted) — reproduction
   recipe; parallelism changes were deliberately excluded.
6. Optimization passes over the diff — what was tightened after.
7. Files changed — complete list for review.
8. Addendum (integrator tip re-verification, dated) — the model
   for how records age honestly: append, do not rewrite.

## Snapdragon guide usage rule

Device setup steps are followed in the snopdragon guide file
itself, in order, on the named device class. This index page
does not restate device steps, because restated steps drift from
the guide and from firmware reality. If a step fails, record the
exact failure as a dated addendum to the guide in the same change
that fixes it.

## First-build checklist

- [ ] Toolchain versions recorded (compiler, generator).
- [ ] Configure command recorded verbatim.
- [ ] Build completes; warnings triaged, not ignored silently.
- [ ] Full registered test run recorded with pass/fail counts.
- [ ] Any red test named with its output excerpt.
- [ ] Counts quoted later re-read from live listings.

## Cross-reference closure (expanded)

Superproject start: `fusion/docs/getting-started/README.md`.
Engine deep map: `fusion/docs/transformers-engine/README.md`.
Troubleshooting: `fusion/docs/troubleshooting/README.md`.
Category index: `../README.md`.

## Detailed annex 2: first-build evidence pack

| Artifact | Required |
|---|---|
| Configure command | Verbatim, with generator named |
| Toolchain versions | Compiler and generator versions observed |
| Build result | Exit status and first error if any |
| Test result | Pass/fail counts from the actual run |
| Install proof | Installed-tree consumer result for install claims |
| Date and host | Both stated; setup truth is host-bound |

## Cross-reference closure (annex 2)

Superproject start: `fusion/docs/getting-started/README.md`.
Engine map: `fusion/docs/transformers-engine/README.md`.
Troubleshooting: `fusion/docs/troubleshooting/README.md`.
Category index: `../README.md`.
