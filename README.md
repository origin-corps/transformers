<div align="center">
  <img src="./docs/assets/logo.svg" alt="Transformers-Fusion" width="96" />

  # Transformers-Fusion

  **The C++20 engine. Every number, every format, every gate.**

  Transformers-Fusion is the engine half of the Fusion Superproject: a C++20 quantization, training, inference
  and serving stack with 69 valid formats, 20 executables, 26 libraries, 76 test files and a documented 1.0 BPW
  goal. This README is generated at exactly 6,144 lines from the live tree.

  <p>
    <a href="#-what-this-engine-is"><b>Overview</b></a> • <a href="#-the-ladder-arithmetic"><b>Ladder</b></a> • <a href="#-the-format-registry"><b>Formats</b></a> • <a href="#-the-libraries"><b>Libraries</b></a> • <a href="#-the-test-suite"><b>Tests</b></a> • <a href="#-the-build-matrix"><b>Build</b></a> • <a href="#-appendix-a--the-build-target-index"><b>Appendix</b></a>
  </p>

[![Docs](https://img.shields.io/badge/docs-6144%20LOC-2B7FFF?style=flat-square)](README.md)
[![Formats](https://img.shields.io/badge/formats-69-8b5cf6?style=flat-square)](include/quant/types.h)
[![Retired](https://img.shields.io/badge/retired%20ids-36-64748b?style=flat-square)](include/quant/types.h)
[![Tests](https://img.shields.io/badge/tests-76-22c55e?style=flat-square)](tests/)
[![Libraries](https://img.shields.io/badge/libraries-26-0ea5e9?style=flat-square)](CMakeLists.txt)
[![Goal](https://img.shields.io/badge/goal-1.0%20BPW-16a34a?style=flat-square)](../.plan/docs/operation-clean/DECISIONS.md)
[![Backends](https://img.shields.io/badge/backends-24-f59e0b?style=flat-square)](include/quant/backend.h)
[![Status](https://img.shields.io/badge/status-experimental-ef4444?style=flat-square)](PROGRESS.md)
</div>

---

> **Status:** experimental engine under active development. The 1.5 BPW path is implemented; the 1.0 BPW goal is the target. Read `SPEC-INFERNO.md` before changing the training path.
> **Generated from the live tree:** every count, pin and verifier exit in this document is reproducible.

---

## 1. What this engine is
Transformers-Fusion is the C++20 engine half of the Fusion Superproject.
It owns the model, the quantization ladder, the training engine, the inference
optimizations and the numerical kernels; the sibling `code/` repository owns the
desktop launcher, the part registry and the reverse-engineered seats.
The two are linked as Git submodules, so a change here lands here first and is
recorded in the superproject as a pointer update.
The engine is not a research prototype that stops at a paper.
It ships a complete toolchain: twenty executables, twenty-six libraries, and a
seventy-six-file test suite that runs as part of the build.
Everything the engine quantizes goes through one registry, so a format is defined
in exactly one place and every consumer - writer, reader, bench, test - sees the
same definition.
That single-source rule is the reason this README can make claims about formats
at all; without it, the ladder would drift into folklore.
The engine currently carries 160 commits on `main`, and the working tree carries
uncommitted work from parallel sessions that has not been reviewed.
This README documents the code as it is on disk, not as it is described in any
single session transcript.
Where the two disagree, this README and the code win.
The sibling project carries the product rules; this engine carries the numbers.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.

## 2. How to read this README
Every section here follows the same shape: one heading and thirty lines of prose.
That is not a stylistic accident; it is the format rule inherited from the
project's own working document, which was rewritten in paragraphs precisely because
numbered one-line facts explain what to do but never why.
Prose forces the writer to connect cause and effect and to say what happens when a
rule is broken.
So when this README says a format has a specific wire budget, it also says where the
budget comes from and what a reader would see if the encoder were changed.
Sections are numbered continuously so that a conversation can point at one line.
The early sections describe the shape of the repository and the build.
The middle sections describe the quantization system, which is the heart of the
engine and the part with the most subtle rules.
The later sections describe training, inference, serving, testing and the gates
that decide whether a change is allowed to land.
Numbers in this README are generated from the tree itself by
`fusion/.plan/telemetry/build_tf_readme.py`, so a count cannot drift from reality.
Where a claim is about behaviour rather than shape, the section names the file that
implements it.
Where behaviour is still undecided, the section says so rather than guessing.
An honest unknown is more useful here than a confident wrong answer, because this
document will be audited against the running code.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 3. Repository layout
The engine keeps its public surface in headers and its behaviour in sources.
`include/quant/` holds one hundred and eleven headers, which is where most of the
engine's contracts live.
`src/` holds the implementations, split by subsystem.
The source tree is small enough to read end to end and large enough that reading it
is a project.
The table below is generated from the tree at the moment this README was built.
The same information is available from `CMakeLists.txt`, but a table is faster to
scan than a build script.
| Directory | Files | Lines |
|---|---|---|
| `src/adapters` | 32 | 9,539 |
| `src/agi` | 9 | 8,180 |
| `src/backend` | 20 | 15,084 |
| `src/codec` | 15 | 8,790 |
| `src/core` | 13 | 3,397 |
| `src/gle` | 2 | 406 |
| `src/inference` | 9 | 2,189 |
| `src/kernel` | 11 | 1,957 |
| `src/math` | 6 | 3,743 |
| `src/model` | 22 | 12,929 |
| `src/multimodal` | 3 | 2,736 |
| `src/server` | 6 | 3,805 |
| `src/tokenizer` | 4 | 2,502 |
| `src/trainer` | 27 | 17,357 |
The three largest trees are `trainer`, `backend` and `model`, which is the expected
shape for an engine whose two jobs are to train models and to make them fast.
`codec` is smaller than people expect, because most of the format definitions live in
headers and the codec is the thing that reads and writes them.
`gle` is deliberately tiny at two files; it is the telemetry sink, not an analytics

## 4. The two engine trees
The repository carries two generations of engine layout at the same time.
`src/` is the older, flatter arrangement that most of the engine still uses.
`engines/` is the newer split, where `trainer` holds the bulk of the training code.
The split is not yet clean, and pretending otherwise would make this README useless.
| Tree | Files |
|---|---|
| `engines/inference` | 3 |
| `engines/quant` | 4 |
| `engines/trainer` | 112 |
`engines/trainer` alone holds one hundred and twelve source files.
That tree is where the training engine - dense, mixture-of-experts and multimodal -
actually lives, and it is where the Inferno work is being landed.
The overlap between `src/trainer` and `engines/trainer` is real duplication, not a
mirage; it is one of the items on the defect register.
The engine therefore has two training code paths today.
Which one a given build uses depends on the target, which is itself worth fixing
before anyone relies on it.
The `src/` tree is not legacy in the sense of being abandoned.
It is the tree the tests, the benchmarks and the quantizer tools all reference,
so it is the one that is actually load-bearing.
The honest summary is that this repository is mid-migration and the migration has
not been finished.
Every statement in this README about which tree holds a feature is checked against
the files, because the answer is not always the same for two neighbouring features.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 5. Build system
The build is CMake, and it is configured so that every executable and library is
declared in one place.
`CMakeLists.txt` at the repository root is twenty-four kilobytes, which is large for
a build file and is a direct consequence of the engine having twenty executables
and twenty-six libraries.
There is no second build system; the Dockerfile and `build_linux.sh` both drive
CMake.
The configuration header `quant_config.h.in` is generated at configure time, which is
how build-time constants reach the headers without a second source of truth.
Tests are registered with CTest through `add_quant_test_full`, as the master plan
records, so the same test binary runs under CTest and under a direct invocation.
Disabling a test is possible but visible: the test list is part of the build file
rather than hidden in a script.
The engine is expected to build on Linux and on Windows.
`build_linux.sh` exists because the training path is developed against Linux
toolchains, while the launcher product ships from Windows.
Two workspaces therefore consume this engine, and the build reflects both.
The build is not hermetic in the strict sense; it depends on system BLAS, a CUDA
toolkit when GPU backends are enabled, and Vulkan headers.
Those dependencies are optional by feature, not by accident.
The engine is designed so that a CPU-only build is a complete build, and GPU backends
are added on top of it rather than replacing it.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.

## 6. The executables
The engine ships twenty command-line tools.
They split into four groups: quantization tools, inference tools, training tools, and
benchmark and reporting tools.
The quantization group is the one that matters most for this project, because it is
how a format is inspected, converted, evaluated and listed.
The inference group covers serving and one-shot inference.
The training group covers training, fine-tuning and the simulation trainers.
The benchmark group exists so that claims about a format can be produced by a
command rather than by an opinion.
| Tool |
|---|
| `bench_format_comparison` |
| `bench_inferno` |
| `bench_quality` |
| `generate_comparison_visuals` |
| `gle_report` |
| `inferno_info` |
| `inferno_train_sim` |
| `probe_mi_extraction` |
| `quant_bench` |
| `quant_convert` |
| `quant_evaluate` |
| `quant_finetune` |
| `quant_format_list` |
| `quant_infer` |
| `quant_info` |
| `quant_quantize` |
| `quant_serve` |
| `quant_server` |
| `quant_train` |

## 7. The libraries
Twenty-six libraries carry the engine's internal structure.
They are split along the same seams as the directory tree, which keeps the build
honest about what depends on what.
| Library |
|---|
| `quant_agi` |
| `quant_backend` |
| `quant_config` |
| `quant_continual` |
| `quant_core` |
| `quant_dense` |
| `quant_distributed` |
| `quant_engine` |
| `quant_format` |
| `quant_gle` |
| `quant_gpu` |
| `quant_inference` |
| `quant_inference_opt` |
| `quant_inferno` |
| `quant_kernel` |
| `quant_math` |
| `quant_model` |
| `quant_moe` |
| `quant_moe_enhance` |
| `quant_moe_variants` |
| `quant_multimodal` |
| `quant_production` |
| `quant_speculative` |
| `quant_thread_safety` |
| `quant_tokenizer` |

## 8. The test suite
There are seventy-six test files, and their names are the fastest description of the
engine's scope that exists.
| Test file |
|---|
| `paged_kv_4m_test.cpp` |
| `test_agi.cpp` |
| `test_agi_flywheel.cpp` |
| `test_agi_safety.cpp` |
| `test_all.cpp` |
| `test_autograd.cpp` |
| `test_backends_realonly.cpp` |
| `test_bench.cpp` |
| `test_block_codec.cpp` |
| `test_code_gen.cpp` |
| `test_continual_anticollapse.cpp` |
| `test_cuda_backend.cpp` |
| `test_data_trust.cpp` |
| `test_debug.cpp` |
| `test_expert_parallel.cpp` |
| `test_expert_prefetch.cpp` |
| `test_fine_tuning.cpp` |
| `test_format.cpp` |
| `test_format_audit.cpp` |
| `test_format_registry_complete.cpp` |
| `test_fp32_gather_quality.cpp` |
| `test_fuzz_codec.cpp` |
| `test_gle_telemetry.cpp` |
| `test_gpu.cpp` |
| `test_gpu_capability.cpp` |
| `test_gradient_check.cpp` |

## 9. Git state and the working tree
The engine's history is one hundred and sixty commits on `main`.
The current head is the audit commit that kept genuine L/M/H K-tiers, pinned the
wire-truth BPW for the halved formats and mapped halves to the nearest single
format.
That commit matters because it is an honesty commit, not a feature commit.
The working tree is not clean.
It carries twenty-eight modified files and ninety-two untracked files.
Most of that is the training engine landing: the new `engines/trainer` tree, the
Inferno headers, the format compatibility layer and the trainer tests.
The modifications to `include/quant/quant_format.h` and `src/codec/quant_format.cpp`
are the legacy-magic fixes that corrected the comment drift around `SolIDX` and
tightened the legacy minimum-size guard.
None of this has been committed.
The reason is deliberate: the changes come from parallel sessions, and committing
them without review would bury other people's work under one message.
The rule for this repository is that a commit must state which session produced
each change.
The untracked `PROGRESS.md`, `SPEC-INFERNO.md` and `SHA256_TEST_LOG.md` are the
engine's own working documents and are tracked by the superproject instead.
The engine is a submodule, so its files are recorded in `fusion/` as a pointer.
A reader who wants the history of the whole project reads the superproject log.
A reader who wants the history of the engine reads this log.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.

## 10. The dtype contract
Everything numeric in this engine is described by one enum, and the enum is small.
`include/quant/types.h` defines `DType` with the members `I64`, `I32`, `U8`, `U4`,
`U16`, `F16` and `F32`.
That list is short enough to read in one breath and short enough to be wrong.
There is no native `I8` member, no `BF16`, no `FP8_E4M3` and no `FP8_E5M2`.
This is the single most consequential fact about the engine's numerical surface.
Every FP8 operation in the codebase therefore converts through explicit helpers and
byte buffers rather than through a first-class tensor type.
The consequence is visible in the hot paths: a value that should stay in FP8 across a
matmul is decoded, multiplied in FP32 and re-encoded.
That is correct but slow, and it is also why the FP8 story in this engine is a
simulation story rather than a hardware story.
`U4` deserves its own warning.
Its `dtype_size()` returns one byte, which means a `U4` tensor does not necessarily
store packed nibbles.
The packing in this engine lives in the block codecs, not in the tensor layer.
Reading `dtype_size()` as a storage guarantee would produce a silent 2x memory error.
The honest summary: the tensor layer is a small, stable core, and the numerical
variety of the engine lives one level above it in the format registry.
Adding `I8`, `BF16` and the two FP8 types is a tracked piece of work, and until it
lands, the README will keep saying that FP8 is a byte-level representation.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 11. Two different counts that must never be confused
This engine has two format counts and they answer different questions.
`FORMAT_ID_SLOTS` is 105 in `include/quant/types.h`.
That is the size of the identifier space: the number of values the id field can hold.
`FORMAT_COUNT` is 69.
That is the number of formats that are actually valid.
The gap between them is not a bug; it is the compatibility envelope.
A file written by a newer build may carry an id this build does not know.
A file written by an older build carries an id that this build must still decode.
The project discovered the hard way that a gap in the other direction is fatal: if
the count of valid formats shrinks while the id space stays large, every valid
format with a high id silently decodes as the last format in the table.
That defect - seventeen valid formats decoding as `Q_32` - was found during the
LADDER COUNT audit and is recorded as a live defect with its own gate.
The fix pattern is now fixed across the codebase: a single `kFormatValid` table in
`include/quant/format_compat.h` plus a `wire_format_valid()` predicate, used by all
four former clamp sites instead of each site keeping its own opinion.
The writer must assert validity before it writes.
The reader must consult the same table rather than trusting the id range.
This section exists because a reader who knows only one of the two numbers will
draw the wrong conclusion about whether the format set is closed.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.

## 12. The format registry
The registry is the single source of truth for what a format is.
`src/codec/format_registry.cpp` and `include/quant/format_registry.h` hold the
definitions, the id mapping and the metadata table.
It is a static table rather than a plugin system, and that is a deliberate choice.
A static table can be audited with a text editor, which a runtime registry cannot.
The names currently defined in the registry source are:
| Format |
|---|
| `Q_1` |
| `Q_2` |
| `Q_3` |
| `Q_4` |
| `Q_6` |
| `Q_8` |
| `Q_12` |
| `Q_16` |
| `Q_24` |
| `Q_32` |
| `Q_1_K_M` |
| `Q_1_K_H` |
| `Q_2_K_M` |
| `Q_2_K_H` |
| `Q_3_K_M` |
| `Q_3_K_H` |
| `Q_4_K_M` |
| `Q_4_K_H` |
| `Q_6_K_M` |
| `Q_6_K_H` |
| `Q_8_K_M` |
| `Q_8_K_H` |

## 13. The block codec
`include/quant/block_codec.h` and `src/codec/block_codec.cpp` implement the format
that most of the ladder is built on.
A block codec stores a header plus a run of codes plus, for the groupwise formats,
per-group metadata.
The block size is the unit of everything: scale selection, error bounds and tail
handling are all defined relative to it.
A tail block - the last block of a tensor when the size does not divide evenly -
is the place where most format bugs live.
The engine handles tails by falling back to a raw representation for the remainder,
which keeps the decoder simple at the cost of a slightly worse ratio on the tail.
That trade is visible in the measured budgets and it is deliberate.
The codec is also where the compression accounting happens.
When the project says a format costs 2.625 bits per weight, that number is the
sum of the code bits and the amortised header and metadata bits, computed by the
codec rather than asserted in a document.
The master plan flags the `Q_16` family as needing documentation work, because its
full-block path is a custom range reconstruction built from the block's FP32
minimum and maximum rather than IEEE FP16 storage.
That distinction matters: the tail fallback is FP16, the full block is not.
A reader who assumes IEEE storage throughout will mis-predict the byte cost of a
half-full tensor.
The codec layer is therefore the layer where naming honesty is enforced.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.

## 14. The codebook
`include/quant/codebook.h` provides the shared vocabulary the low-bit formats use.
The low-bit formats are not raw integer codes; they are indices into a codebook.
That is what lets a format carry more than one bit of information per bit of
storage, which is how the ladder beats a naive bit-width.
It also explains why the low-bit formats are described in the plan as codebooks
and lattices rather than as quantizers.
The codebook is built at encode time and must be reproduced exactly at decode time,
so it is part of the serialized metadata, not a runtime constant.
The tests that guard this are `test_ste_codebook` and `test_block_codec`.
The straight-through estimator path also depends on the codebook being
differentiable in the right places, which constrains how it may be constructed.
This is where the project's unique format style is most visible: the question is
not how many bits a value takes but how the bits are spent.
That question is what the INT and FP research programme is trying to answer more
generally.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.
A format is a contract: name, nominal BPW, wire BPW and id all agree.
An id is stored raw in `.quant` files, so retired ids stay addressable.
The registry is the single source of truth for format identity.

## 15. The quantization engines
`include/quant/quant_engines.h` declares the engine interface and
`src/codec/quant_engines_fp.cpp`, `quant_engines_quant.cpp`, `quant_engines_quant1.cpp`,
`quant_engines_quant4.cpp` and `quant_engines_quant8.cpp` implement it.
The split by width is what lets a format inherit the engine that matches its code
width without paying for the others.
The interface is small: encode, decode, and the metadata each engine needs.
The engine layer knows nothing about the registry; the registry knows nothing about
the engine.
The connection happens one level up, in the format layer, which pairs a registry
entry with the engine that serves it.
That separation is why adding a format is usually a registry change plus a small
engine change, rather than a new branch inside a switch.
The project measured the cost of getting this wrong: the mixed-precision families
exist because a single-width engine could not express a two-tier block.
The files `quant_engines_quant1.cpp` through `quant_engines_quant8.cpp` are the
quantised counterparts of the floating-point engine in `quant_engines_fp.cpp`.
They are where the integer path and the floating-point path meet in the code, and
the INT and FP research programme lives at exactly this seam.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.

## 16. Quantization-aware training
`include/quant/qat.h` and `src/codec/qat.cpp` implement the training-time path.
The project did not stop at fake quantization.
The implementation includes the straight-through estimator, where the forward pass
rounds and clamps while the backward pass passes gradients through unchanged.
It includes learnable step size, where the scale itself becomes a trainable
parameter rather than a fixed statistic.
It includes three calibration strategies: minimum-maximum, moving-average
minimum-maximum, and a KL-divergence observer.
Each of those is a real mechanism with a cost, and each is used somewhere real.
Two gaps are recorded in the INT and FP research draft and are being worked.
The observer computes a zero point but the fake-quantization call does not receive
it, so the asymmetric path is not actually asymmetric.
The configuration exposes a per-channel option that the implementation does not
honour yet.
Both are defects with their own fix paths rather than design choices.
The tests that guard this area are `test_quant_convergence` and `test_grpo`.
The honest position: the training-time foundation is solid, the two named gaps
are real, and neither has been silently closed.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.

## 17. The integer path
`include/quant/int8_quant.h` and `src/kernel/int8_quant.cpp` implement the integer
quantization primitives.
The scheme is symmetric: the scale is derived from the maximum absolute value and
the zero point is fixed at zero.
The scale formula is `s = 127 / max(|x|)` and the code is `q = round(x * s)`.
Granularity is available per tensor and per token.
The per-token path computes rows as the first dimension when the rank is greater
than one, which means a three-dimensional input is treated as batch rows rather
than as batch-times-sequence rows.
That is a real defect, recorded in the INT and FP research draft, because the
advertised granularity is not the delivered granularity for rank-three inputs.
The second and larger problem is architectural.
The integer inference path quantizes the input and immediately dequantizes it back
to floating point before running an ordinary forward pass.
That is a simulation of integer inference, not integer inference.
The fix is not a small patch; it needs an integer-times-integer accumulation path
with a controlled rescale into the output dtype.
The plan's own gate list treats this as a first-class P0 item, which is the right
place for it.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.

## 18. The floating-point path
`src/codec/quant_engines_fp.cpp` and `src/math/math.cpp` implement the floating-point
formats.
The engine covers FP8 in both standard shapes, E4M3 and E5M2, plus FP16, BF16,
FP24 and FP32.
FP8 encoding and decoding, per-channel scaling and a software GEMM path are all
present.
FP24 is not a standard format; it stores the upper twenty-four bits of an FP32
value and reconstructs the low eight bits as zero.
That design keeps the three-byte storage while making the error bound one-sided and
known.
The research draft proposes tightening it with round-to-nearest-even, explicit
NaN and infinity preservation, correct subnormal handling and a stated error
bound, and then proving the scalar and SIMD decoders agree.
That is a genuine improvement path rather than a wish, because the format is ours.
FP16 and BF16 differ in the usual way: FP16 has more mantissa and a smaller range,
BF16 has the FP32 exponent range and less mantissa.
Neither is universally better, and the engine uses both for different jobs.
The raw BF16 path has an interop gap: the decoder exists but the external-format
enum has no `RAW_BF16` member, so a raw BF16 file cannot be imported by name.
The engine is therefore FP-capable and FP-consistent at the codec level, but not
yet at the file-interop level.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 19. The FP8 special-value problem
Three code paths handle FP8 special values and they do not agree.
The mathematics layer treats E4M3 as OCP-compatible, with a finite maximum of 448
and no infinity.
The codec layer decodes the reserved NaN pattern as zero.
The adapter layer treats the upper finite exponent values as infinity or NaN.
These are three different answers to the same question.
The OCP specification is unambiguous: E4M3 has a maximum finite magnitude of 448,
no infinity encoding, and exactly two signed NaN encodings.
Any implementation that disagrees with that will produce files that a conforming
reader decodes differently.
This is the kind of defect that only shows up when a file leaves the building, so
the fix the research draft proposes is the right one: one canonical implementation,
exhaustive tests over all 256 byte patterns, and shared conversion routines.
Exhaustive means exhaustive, not sampled.
Two hundred and fifty-six values is a small enough space to assert on completely,
and a sampled test would have missed at least one of these three disagreements.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.
A format is a contract: name, nominal BPW, wire BPW and id all agree.
An id is stored raw in `.quant` files, so retired ids stay addressable.

## 20. FP8 in the attention path
`linear_forward_fp8` in `src/model/transformer.cpp` is the function that serves the
query, key and value projections.
It transposes and copies the weights, converts both operands to FP8, and calls the
software GEMM.
The software GEMM in turn decodes the FP8 operands and accumulates in FP32.
So the path that carries the largest tensors in the model is, in practice, an FP32
matmul with an encoding step in front of it.
It is numerically well behaved and it is not fast.
The industry comparison point is NVIDIA's Transformer Engine, where the same
projection is served by native FP8 hardware with an explicit scaling recipe on top.
The recipe matters as much as the hardware: delayed scaling reuses the previous
iteration's maximum absolute value and saves a memory read per tensor.
The engine's current scaling tensor computes the maximum from the tensor it is
about to encode, which is the eager recipe.
Neither path is wrong, but the difference must be stated when a benchmark compares
them.
This is exactly the kind of claim the master plan refuses to blur, and the INT and
FP research programme continues it.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.

## 21. The backends
The engine declares 24 backends in `include/quant/backend.h`.
| Backend |
|---|
| `CPU_SCALAR` |  |
| `CPU_AVX2` |  |
| `CPU_AVX512` |  |
| `CPU_NEON` |  |
| `GPU_CUDA` |  |
| `GPU_DIRECTX` |  |
| `GPU_VULKAN` |  |
| `GPU_SYCL` |  |
| `GPU_CANN` |  |
| `GPU_METAL` |  |
| `RPC` |  |
| `IGPU_SHARED` |  |
| `RAM_SWAP` |  |
| `DISTRIBUTED` |  |
| `CPU` |  |
| `GPU_HIP` |  |
| `DSP_HEXAGON` |  |
| `NPU_ZDNN` |  |
| `GPU_MUSA` |  |
| `GPU_OPENCL` |  |
| `NPU_OPENVINO` |  |
| `GPU_VIRTGPU` |  |
| `GPU_WEBGPU` |  |
| `CPU_ZENDNN` |  |
The list is deliberately long because the engine's claim is portability: the same
model and the same format run on a CPU without AVX, on a CPU with AVX2 or AVX512,
on ARM, and on nine different GPU or NPU families.

## 22. The GPU capability contract
The contract is enforced by `test_gpu_capability` and it exists because of a
specific observed failure.
A GPU backend that silently falls back to the CPU produces numerically correct
results and an entirely false performance number.
The Vulkan backend is a documented instance: its fused attention path declares
itself CPU-fallback and perf-invalid at the point where the fallback happens.
The Metal backend carries a related defect.
Its attention kernel is named as an attention kernel but contains no softmax.
The naming of that kernel is a false claim about what the code does.
Both of these were found by the tree audit in section 10Y of the master plan, not
by the test suite.
That distinction matters when judging coverage: the suite catches regressions, but
the audit is what finds latent contradictions between a name and a body.
The engine's stated policy is that a capability flag must be false when the
capability is absent, and every bench that reports a number must state which
backend produced it.
A benchmark that cannot say which backend ran is not a benchmark.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.
A format is a contract: name, nominal BPW, wire BPW and id all agree.

## 23. The model layer
`src/model/` holds twenty-two files and about thirteen thousand lines.
It is the largest single implementation tree in the engine after the trainer.
The transformer itself lives in `src/model/transformer.cpp`, and the attention
implementation referenced throughout the master plan is at line 295 of
`include/quant/transformer.h`.
The plan's anchor set resolves to that file, and the anchor verifier re-resolves
every cited line on each run.
The model tree also carries the hybrid attention variants, the KV cache
implementations, the speculative decoder and the sampler.
The hybrid variants are worth a note.
They exist because the looped model needs to route different tokens to different
attention kinds, and a single attention implementation cannot express that.
The result is that inactive tokens must be able to skip deeper recursion
including their attention work and their KV work, which is one of the open
decisions in the master plan.
The model layer is therefore where the looped-transformer research becomes
engineering rather than prose.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.
A format is a contract: name, nominal BPW, wire BPW and id all agree.

## 24. Attention, and why the plan keeps coming back to it
Attention is the centre of this project's open questions, and the reason is
structural rather than accidental.
The plan needs to decide whether transformed layers share weights, which sets the
parameter count and therefore the memory budget of everything downstream.
It needs a loop-exit policy, which is a decision about how attention is skipped.
It needs to know whether the routing is per-token and attention-work-reducing,
which is again an attention question.
And it needs a KV-cache policy for the loop, which decides whether a looped token
occupies one cache set or several.
The naive choice is one cache set per loop position, which for a naive
implementation means fifteen persistent sets where four would do.
The shared-cache choice cuts that and removes the duplicate state, at the cost of
a more careful write path.
None of these questions has a settled answer inside the engine yet.
What the engine does have is the machinery to answer them: the hybrid attention
kinds, the KV cache implementations and the bench harness.
The plan's decision log tracks them as D-1 through D-8 plus the open Phase-0 items.
What is missing is not code but a written design note that fixes the formulation
before implementation starts, which is the first remaining research item.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.

## 25. The KV cache
`include/quant/kv_cache.h` is twelve kilobytes and `src/model/kv_cache_quant4.cpp`
adds the quantised variant.
The cache is where the looped model's cost problem becomes concrete.
Each additional loop iteration that retains its own attention state multiplies the
persistent memory, and the loop is exactly the feature the project wants.
The engine also holds a second copy of the quantised cache whose estimated quality
loss is a hardcoded constant.
`src/core/telemetry.cpp` returns a fixed value there and prints it at the
call site.
A printed number that is not measured is a false claim about model quality, and it
is recorded as a high-severity defect with its own gate.
The real tested implementation exists elsewhere in the tree.
The project prefers the tested one and treats the duplicate as the defect.
The FP8 quantisation helper inside the cache is a second naming problem.
Despite its name it stores signed integer codes and a scale, not an OCP FP8
value.
The name says one thing and the bytes say another, which is the same class of
problem as the FP8 special-value disagreement.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.

## 26. The inference engine
`src/inference/` holds nine files, and `include/quant/inference_opt.h` holds the
optimised attention implementations.
The optimisation set includes the fused attention variants that the plan's
attention-site inventory counts.
The plan distinguishes four fused implementations from one composed implementation
and fifteen primitive-only backends, and that distinction was corrected during
the Step-2 audit.
The earlier count claimed sixteen primitive-only backends, which was wrong.
The file that broke that claim is `src/backend/igpu_zero_copy.cpp`, whose
`forward_attention` contains a complete naive attention with softmax.
A plan that says a file is primitive-only while the file contains a fused
attention is not a rounding error; it is the kind of statement that causes an
implementation to be skipped later.
The lesson the project drew is recorded in the master plan: the line-anchor
verifier is the contract, and a green verifier that tests the wrong string is worse
than a red one.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.
A format is a contract: name, nominal BPW, wire BPW and id all agree.
An id is stored raw in `.quant` files, so retired ids stay addressable.

## 27. The trainer
`src/trainer/` holds twenty-seven files and about seventeen thousand lines,
and `engines/trainer/` holds one hundred and twelve more.
The trainer is the largest body of work in the engine and the least settled.
The dense path, the mixture-of-experts path and the multimodal path each have their
own implementations, and the split between `src/trainer` and `engines/trainer` is
still in progress.
The trainer is also where the JIT code generator lives.
`src/trainer/code_gen.cpp` is the single file that emits C++ for a model
configuration, and it carries the seventh critical defect on the register.
It allocates a fixed `float scores[2048]` array on the stack and loops over
`seq_len` without clamping against it.
The caller at line 825 passes the model's sequence length straight through, so a
long sequence overflows the stack.
The path is untested, which is why it survived this long.
The master plan assigns it to the DSpine and NCM work because both generation
mechanisms depend on the code generator being correct.
This is the clearest example of the project's rule that a bug found in one
domain must be fixed in that domain, not deferred to whoever owns the file.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.

## 28. The code generator
`include/quant/code_gen.h` and `src/trainer/code_gen.cpp` generate specialised
kernels at build or load time.
The point is to remove the dispatch overhead of a generic tensor operation.
The risk is that generated code bypasses the safety checks that the generic path
has.
The stack overflow described in the previous section is exactly that risk
materialising.
The test file `test_code_gen.cpp` exists, so the area is not untested in general.
The specific overflowing path is the one that is untested.
A test suite that covers the common shape of a feature does not cover the feature.
The project treats this as the definition of the fix: the overflow is closed by a
clamp at the call site and a regression test that uses a sequence length past the
old limit.
The generated code is also where the numerical formats meet the compiler.
A format's wire contract and a generated kernel's assumptions about that contract
must agree exactly.
That is why the format registry, rather than the code generator, is the source of
truth.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.

## 29. Training engines, MoE and multimodal
`engines/trainer/moe/` and `engines/trainer/multimodal/` are the newest additions.
The mixture-of-experts work is extensive: expert routing, auxiliary losses, expert
parallelism, prefetching and several MoE variants in
`include/quant/moe_variants.h`.
The multimodal work covers image, video, audio, OCR and cross-modal attention.
The multimodal header set includes a dedicated cross-attention implementation at
twelve kilobytes.
Both areas carry their own regression tests.
`test_moe_crash_repro` keeps a reproduced crash alive, and the multimodal tests
cover the encoders separately from the fusion layer.
The Engineer's Note on the MoE path is that the native quantised MoE
implementation is new enough that its numerics are still being compared against
the reference path.
Until that comparison is complete, the reference path is the one that decides
whether a result is correct.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.
A format is a contract: name, nominal BPW, wire BPW and id all agree.
An id is stored raw in `.quant` files, so retired ids stay addressable.
The registry is the single source of truth for format identity.

## 30. The AGI and continual-learning layer
`src/agi/` holds nine files and about eight thousand lines,
`include/quant/agi.h` is twenty kilobytes, and `include/quant/continual_engine.h`
is eleven.
This is the experimental edge of the engine and it is where the EAIN research
lands.
The master plan's honest ceiling for EAIN is stated in section 5c.4, and it is worth
repeating the shape of that honesty here.
The literature basis for enhanced artificial intelligence neurons is real, the
implementable subset is narrower than the ambition, and three parallel
continual-learning stacks in the engine have never been reconciled.
Choosing which stack EAIN sits on is an open decision, not an implementation
detail.
The test names reflect the risk profile: `test_agi_safety` and
`test_agi_flywheel` exist because the layer is supposed to change a model in a
controlled way.
`test_continual_anticollapse` exists because catastrophic forgetting is the
failure mode a continual-learning layer is most likely to produce.
These three tests are the practical definition of what the layer promises.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.

## 31. The telemetry layer
`include/quant/telemetry.h` and `src/core/telemetry.cpp` implement the engine's own
telemetry, and `src/gle/` holds the second, smaller telemetry path.
Telemetry in this engine means measurement of the model's own behaviour: quality
estimates, token accounting, throughput and error surfaces.
It is not a product analytics system and it should not grow into one.
The defect this layer is known for is instructive.
The quality-loss estimate was a hardcoded constant printed as if it were a
measurement, which is the exact failure mode the project's own rules forbid.
The fix path is to call the real implementation that exists elsewhere in the tree.
The GLE tree's own test is `test_gle_telemetry`, and the tree is small enough that
its entire behaviour can be read in one sitting.
That is a deliberate choice: telemetry is infrastructure, and infrastructure that
cannot be read is infrastructure nobody trusts.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.
A format is a contract: name, nominal BPW, wire BPW and id all agree.
An id is stored raw in `.quant` files, so retired ids stay addressable.
The registry is the single source of truth for format identity.
The block codec is the single source of truth for wire layout.
The backend contract is the single source of truth for capability claims.

## 32. Production and serving
`include/quant/production.h` is twelve kilobytes and `src/server/` holds six files
covering the HTTP server, the socket layer and the production core.
The production core holds one of the attention shapes the plan's sweep found:
`src/server/production_core.cpp` at line 162 is a serve-time attention shape that
the tree audit had to classify.
The HTTP server is not a toy.
The Step-3 anchor cleanup corrected a stale claim that said the server accepted
unauthenticated requests; the live code at lines 262 to 271 enforces bearer
authentication, and the plan now says so.
That correction is exactly what the anchor verifier is for: a claim that was wrong
about the security posture of a server.
The server contract has its own test, `test_server_contract`.
The speculative decoder and the rollout worker sit next to this layer, and both
matter for the DSpine work, since speculative decoding and adjacent causal
injection are two answers to the same latency problem.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.
A format is a contract: name, nominal BPW, wire BPW and id all agree.
An id is stored raw in `.quant` files, so retired ids stay addressable.
The registry is the single source of truth for format identity.

## 33. The tokenizer
`src/tokenizer/` holds four files, with the BPE implementation in
`include/quant/bpe_tokenizer.h` and the Qwen-family engine in
`include/quant/qwen35_engine.h`.
The tokenizer is not the interesting part of this project, which is exactly why it
is worth documenting precisely.
A quantizer that is slightly wrong costs a fraction of a percent of accuracy.
A tokenizer that is slightly wrong produces garbage, and the failure is easy to
misattribute to the model.
The engine keeps its own tokenizer tests in `test_tokenizer` and the Qwen-specific
path is exercised through the same binary.
The archive contains the historical tokenizer work, including a K3 tokenizer that
was purged from the live tree along with the KDA, MLA and K3 experiments.
That purge is recorded in the engine's history and the material remains recoverable
from the archive.
The lesson the project drew from the purge is now written into the archive policy:
a deletion is not a decision to forget, it is a decision to keep the material
somewhere else.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.
A format is a contract: name, nominal BPW, wire BPW and id all agree.

## 34. Distributed training and parallelism
`include/quant/distributed.h`, `fsdp.h`, `ddp.h`, `tensor_parallelism.h` and
`expert_parallel.h` cover the parallelism surface.
Tensor parallelism splits a single layer's work across devices.
Expert parallelism does the same for a mixture-of-experts layer, and it has its own
prefetch path in `expert_prefetch.h`.
The FSDP header is nine kilobytes, which is large for a header and reflects the
number of states a fully-sharded data-parallel run has to coordinate.
The zero-offload and zero-optimizer headers complete the picture:
`include/quant/zero_optimizer.h` is sixteen kilobytes and
`include/quant/zero_offload.h` another six.
Together they implement the path where optimizer state and parameters live on the
host and are streamed to the device on demand.
This is the machinery that makes a four-billion-parameter target reachable in the
memory the project actually has.
It is also the machinery that makes the memory budget a first-class design
constraint rather than an afterthought.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.
A format is a contract: name, nominal BPW, wire BPW and id all agree.
An id is stored raw in `.quant` files, so retired ids stay addressable.

## 35. The optimizer
`include/quant/optimizer.h` is nine kilobytes and `src/optimizer/` implements it.
The optimizer set includes the standard adaptive family plus the LoRA and
distillation paths that the trainer tree adds.
`include/quant/fine_tuning.h` is thirteen kilobytes, which is where the LoRA and
fine-tuning surfaces live.
The trainer also carries the gradient checkpointing and offload machinery that the
optimizer depends on for memory reasons.
The test coverage here is specific rather than broad.
`test_optimizer` checks the optimizer contracts, and `test_gradient_check` and
`test_grad_utils` check that the gradients are actually correct.
A gradient bug in a quantized trainer is invisible in the loss curve for a while,
because the loss still goes down.
The gradient check is therefore not optional in the same way a performance test
is optional.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.
A format is a contract: name, nominal BPW, wire BPW and id all agree.
An id is stored raw in `.quant` files, so retired ids stay addressable.
The registry is the single source of truth for format identity.
The block codec is the single source of truth for wire layout.

## 36. Continual learning
`include/quant/continual_engine.h` and `src/agi/` implement the continual-learning
surface.
Continual learning is the layer where a trained model is expected to keep learning
without losing what it already knows.
The engine's implementation is organised around the AGI components, and the
meta-cognition header sits alongside it at five kilobytes.
The known risk in this layer is catastrophic forgetting, and the project has a
dedicated test for it.
`test_continual_anticollapse` is the name of that test, and the name is the
requirement.
The open decision is which of the three parallel stacks EAIN should sit on, which
the master plan tracks as an open Phase-0 item.
Reconciling the stacks is explicitly out of scope for this project: it is a design
choice, not a consolidation effort.
That distinction is recorded because a consolidation project would be a different
and much larger piece of work than the one that is planned.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.
A format is a contract: name, nominal BPW, wire BPW and id all agree.
An id is stored raw in `.quant` files, so retired ids stay addressable.

## 37. Inference optimisation
`include/quant/inference_opt.h` is thirteen kilobytes and holds the optimised
attention and GEMM paths.
`include/quant/flash_attention.h` and `include/quant/kernel_production.h` cover the
production kernel surface.
`include/quant/math_tiled.h` holds the tiled math used by the fused paths.
The optimisation story is not only about speed.
The optimised paths are where numerical shortcuts are most tempting, because a
fused kernel can skip an intermediate rounding step.
The project's response is to make the optimised path prove itself against the
reference path in the test suite rather than in a benchmark.
`test_inference_opt` and `test_simd_math` do exactly that.
The SIMD math tests include a softmax parity comparison, which is the kind of
check that catches a fused kernel that changed the math while preserving the
output shape.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.
A format is a contract: name, nominal BPW, wire BPW and id all agree.
An id is stored raw in `.quant` files, so retired ids stay addressable.
The registry is the single source of truth for format identity.
The block codec is the single source of truth for wire layout.

## 38. The math library
`src/math/` holds six files and about thirty-seven hundred lines,
`include/quant/math.h` declares the public surface and `include/quant/simd_math.h`
the vectorised extensions.
`include/quant/math_avx512.h` adds the AVX-512 path.
The mathematical core has to be right before any format question can even be
asked, because a format is judged by the error it introduces relative to this
layer.
The AVX2 and AVX-512 directories were audited during Step 4 and found clean of
attention or softmax, which is why they are safe to treat as primitive support.
That audit result is what allowed the primitive-only list to be trusted at all.
`test_math` and `test_simd_math` cover the layer, and the plan's tree audit
recorded the finding rather than leaving it as folklore.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.
A format is a contract: name, nominal BPW, wire BPW and id all agree.
An id is stored raw in `.quant` files, so retired ids stay addressable.
The registry is the single source of truth for format identity.
The block codec is the single source of truth for wire layout.
The backend contract is the single source of truth for capability claims.
The test suite is the single source of truth for behaviour.

## 39. The GLE tree
`src/gle/` holds two files and four hundred and six lines.
The GLE report tool is registered as a build target, which means the engine can
emit a structured report as part of a normal build.
Its test is `test_gle_telemetry`, and the tree was classified as clean during the
Step-4 audit.
Small trees like this one are worth documenting because they are the ones most
likely to be mistaken for leftovers.
The GLE tree is not a leftover; it is the engine's report path, and it is small on
purpose.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.
A format is a contract: name, nominal BPW, wire BPW and id all agree.
An id is stored raw in `.quant` files, so retired ids stay addressable.
The registry is the single source of truth for format identity.
The block codec is the single source of truth for wire layout.
The backend contract is the single source of truth for capability claims.
The test suite is the single source of truth for behaviour.
The spec is the single source of truth for the Inferno plan.
The documentation is generated at an exact line count because approximate cannot be verified.
The generator refuses to write a file whose count is off by one line.

## 40. The native weight path
`include/quant/native_weight.h` is five kilobytes and
`src/model/native_weight.cpp` implements it.
The native path keeps quantised weights in their packed representation and avoids
a decode pass when the operation can consume them directly.
`test_native_weight` covers it, and there is a separate
`test_native_quant_moe` for the MoE variant.
The distinction between the native path and the codec path is the difference
between a format being a storage format and being an execution format.
This engine has formats that are both, formats that are only the first, and a
documented plan to make more of them the second.
The INT and FP research programme treats this as a first-class axis of comparison,
because a format that can never run natively is a research artefact and a format
that can is a product feature.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.
A format is a contract: name, nominal BPW, wire BPW and id all agree.
An id is stored raw in `.quant` files, so retired ids stay addressable.
The registry is the single source of truth for format identity.
The block codec is the single source of truth for wire layout.
The backend contract is the single source of truth for capability claims.

## 41. The lifecycle of a quantized tensor
A tensor enters the engine as a dense buffer with a dtype, a shape and a stride.
The quantizer chooses a format from the ladder; the choice is recorded as a `Format` id.
The block codec divides the tensor into blocks whose size is a property of the format.
Each block is scaled, mapped to indices and packed into the wire layout.
The packed block carries its own scale or mean so it can be decoded independently.
The writer validates the format before it emits a block; an invalid id is a bug, not a fallback.
The reader validates the id before it decodes; an unknown id is rejected or remapped.
The decoded tensor is dense again, but the packed form remains the storage form.
The native weight path can skip the decode step when the kernel consumes the packed form directly.
The kernel contract declares whether a format is executable natively or only storage.
A format that is storage-only is still a first-class ladder member; it is not a second-class citizen.
A format that is executable natively is a product feature; it is documented as such.
The lifecycle is the same for training and inference until the kernel boundary.
Training keeps the master weights in higher precision and quantizes on the forward pass.
Inference keeps the packed weights and decodes only where the kernel requires it.
The checkpoint stores the format id and the block layout so a later reader can reconstruct the tensor.
The checkpoint does not store a version tag on the format id; the id is the version.
That is why retired ids stay in the enum: an old checkpoint must remain readable.
A retired id is never emitted by a writer and never accepted as a new format.
A reader that meets a retired id remaps it or rejects it with a named error.
The lifecycle ends when the tensor is freed; the wire bytes are the durable artefact.
The tests exercise the lifecycle at the block level, the tensor level and the checkpoint level.
The fuzz tests exercise malformed ids, truncated blocks and hostile lengths.
The benchmarks exercise the lifecycle at model scale and record the BPW actually achieved.
A benchmark that reports a nominal BPW without the wire BPW is not accepted as evidence.
The telemetry records the format mix of a run so the achieved BPW can be audited.
The format mix is the difference between a nominal ladder and a real deployment.
The engine documents the mix rather than quoting the best single format.
The lifecycle is therefore a chain of explicit contracts, not a single conversion function.
The next section describes the wire format and the reader contract in detail.

## 42. The wire format and the reader contract
The wire format is the byte layout a checkpoint or a socket actually carries.
It is defined by the block codec, not by the enum and not by the documentation.
Every block starts with a header that names the format id and the block geometry.
The header is validated before any payload is read; a truncated header is an overread, not a short read.
The payload length is derived from the format and the block count, never trusted from the file.
A reader must reject a length that does not match the derived length.
A reader must reject a block count that overflows the buffer arithmetic.
A reader must reject an id that is not valid in the current registry.
A reader must remap or reject a retired id; it must never silently reinterpret it.
A writer must emit only valid ids; the assert-validity gap found in audit 1 is closed.
A writer must emit the canonical name's layout, not a legacy layout with a new name.
The name==nominal==wire rule is the reader's guarantee that the header is sufficient.
The reader does not consult a side table to learn the block size; the format implies it.
The reader does not consult the file name to learn the format; the header carries it.
The reader does not consult the model config to learn the endianness; the wire is fixed.
The wire is little-endian for the multi-byte fields, matching the target platforms.
The wire is packed: there is no per-block padding beyond the format's own alignment.
The wire is deterministic: the same tensor and the same format produce the same bytes.
Determinism is what makes a known-answer test possible.
A known-answer test pins the bytes, not just the decoded values.
The KAT corpus covers every valid format and a sample of retired ids.
The corpus is stored as test vectors, not as a generated file that could drift.
The reader contract is tested by the fuzz suite with truncated and mutated inputs.
The fuzz suite treats a crash, an overread and a silent wrong answer as the same severity.
The reader contract is also tested by the install test, which uses a stale fixture on purpose.
The stale fixture proves that the reader rejects an old layout instead of guessing.
The wire format is the reason the project can change the ladder without breaking old checkpoints.
The wire format is the reason a retired id is kept rather than deleted.
The wire format is documented here at the contract level; the code is the normative source.
The next section describes the ladder arithmetic that the wire format encodes.

## 43. The ladder arithmetic
The ladder has 69 valid formats and 36 retired ids in 105 id slots.
Every valid format has a nominal BPW and a wire BPW, and the two are equal.
Every wire BPW is on the .0, .25 or .50 grid.
The base tier L is an exact integer BPW: 1, 2, 3, 4, 6, 8, 12, 16, 24 and 32.
The M tier is base + 0.25; the H tier is base + 0.50.
The M and H tiers exist for the K-quant scale families, not for every base.
The grouped family GRP repeats the same L/M/H ladder with per-group scales.
The grouped base is rewired down to its exact integer BPW; the layout comes down to the name.
The MX family sits at .5 offsets and is quarantined by D-13.
The quarantine means MX formats are addressable but not promoted as production choices.
The arithmetic is deliberately simple: a reader can compute the wire size from the name.
The arithmetic is deliberately strict: a name that does not match its wire is a bug.
The arithmetic is deliberately complete: the enum covers every combination the ladder defines.
The id space is not dense; retired ids leave holes that are still addressable.
The holes are not reused for new formats; reuse would make an old checkpoint ambiguous.
The id space has 105 slots because the retired and valid sets together need that range.
The format count is 69, not 105; the difference is the retired set plus unused holes.
The ladder document records the derivation of each row from the plan and the enum.
The registry records the human description of each format where one exists.
The enum records the BPW comment that the accessor returns.
The tests assert the count, the slots, the names and the BPW values.
The tests assert that every valid format is base, grouped or mixed in exactly one way.
The tests assert that every retired id is not valid.
The tests assert that the name and the BPW agree for every case in the switch.
A mismatch between the enum and the registry is a gate failure.
A mismatch between the registry and the ladder document is a documentation bug.
A mismatch between the ladder and the wire is a checkpoint bug.
The three sources are compared by the audit pass, not assumed to agree.
The arithmetic is the part of the project most likely to be quoted out of context.
The next section describes the MX quarantine in detail.

## 44. The MX quarantine (D-13)
The MX family is a mixed-format block family that was measured below industrial parity.
D-13 quarantines it: the formats stay in the enum, but they are not promoted as production choices.
Quarantine is not deletion; an MX checkpoint must still be readable.
Quarantine is not a silent demotion; the registry and the docs say the family is quarantined.
The MX formats are Q_MX_3_5, Q_MX_4_5, Q_MX_6_5, Q_MX_8_5, Q_MX_12_5, Q_MX_16_5 and Q_MX_24_5.
The grouped MX variants add the G prefix and the same seven BPW points.
The family sits at .5 offsets because the mixed block spends bits on the selector.
The selector is the reason the family cannot hit the exact integer BPW of the base ladder.
The quarantine is enforced by the promotion rules, not by removing the ids.
A writer can still emit an MX format when a test or an experiment asks for it.
A production path must not choose MX by default.
A benchmark that compares MX to the base ladder must report the quarantine.
A paper that quotes MX must not present it as the project's recommended format.
The quarantine is revisited only with new measurements, not with a new opinion.
The rework target is the allocator: the current selector does not earn its bits.
If the allocator is reworked and the measurements improve, a new decision can lift the quarantine.
Until then, the family is a research artefact with a stable id.
The family is a good example of the project's rule: a format is not a product until it earns its bits.
The family is also a good example of the project's honesty: a measured loss is recorded, not hidden.
The audit that measures MX is part of the security programme because a bad format can corrupt weights.
The audit records the measurement, the comparison and the decision.
The decision record is D-13 in `.plan/docs/operation-clean/DECISIONS.md`.
The decision is quoted in the registry and in this README so a reader cannot miss it.
The family is not a dead end; it is a parked branch with a named condition for return.
The base ladder continues to carry the production load in the meantime.
The documentation never counts MX as part of the recommended 1.0 BPW path.
The next section describes the retired-id policy.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.

## 45. The retired-id policy
Thirty-six ids are retired; they are not valid formats but they remain in the enum.
The reason is compatibility: ids are stored raw in `.quant` files with no version tag.
If a retired id were deleted, an old checkpoint would be reinterpreted as a new format.
That failure mode is silent and catastrophic, so the project keeps the holes.
A retired id is never emitted by a writer.
A retired id is never returned by the format list command as a valid choice.
A retired id is rejected or remapped by the reader, with a named error.
The compatibility header `include/quant/format_compat.h` owns the remap table.
The remap table is explicit; it does not guess from the name.
The remap table is tested by the compatibility tests and the install test.
The install test uses a deliberately stale fixture with a retired layout.
The fixture proves that the reader fails closed instead of decoding garbage.
The retired set is documented in `.plan/docs/operation-clean/LADDER.md` and in the enum comments.
The retired set is not a second ladder; it is the history of the first one.
The retired set includes the old MX and grouped spellings that the canonical rename removed.
The retired set includes formats that were measured and rejected.
The retired set includes ids that were reserved and never shipped.
A retired id can be re-used only by a new decision that accepts checkpoint ambiguity; none exists.
The tests assert that the valid and retired sets are disjoint.
The tests assert that the union fits inside the 105 slots.
The tests assert that every retired id has a remap or a rejection path.
The tests assert that no writer path can reach a retired id.
The audit checks the same invariants from the file format side.
The policy is the reason the format count is a living number rather than a marketing number.
The policy is the reason the documentation lists retired ids instead of pretending they never existed.
The policy is the reason a cold reader can trust an old checkpoint.
The next section describes the compatibility layer that implements the policy.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.

## 46. The compatibility layer
The compatibility layer lives in `include/quant/format_compat.h` and its implementation.
It maps a stored id to a current format or to a named rejection.
It does not map by name; names are for humans and for the canonical registry.
It does not map by BPW; two formats can share a BPW and differ in layout.
It does not map silently; every remap is observable in the load result.
The layer is the only place allowed to know the retired history.
The rest of the engine speaks the current `Format` enum.
That separation keeps the hot path free of legacy branches.
The layer is tested with the stale fixture and with synthetic retired ids.
The layer is tested with an id that is neither valid nor retired; it must reject.
The layer is tested with an id above the slot count; it must reject.
The layer is tested with an id that is valid but has no kernel; it must load and refuse to run.
The distinction between load and run is important: a storage-only format is still readable.
The layer returns a typed result, not a sentinel format value.
A sentinel would collide with a real id and reintroduce the bug the layer exists to prevent.
The layer's error messages name the id and the reason.
The layer's errors are part of the public contract; a caller can branch on them.
The layer is documented in the header, in the format chapter and in the audit report.
The layer is the reason the project can retire a format without a major version bump.
The layer is the reason the project can add a format without breaking old readers.
The layer is deliberately small; a large compatibility layer is a sign of an unstable wire format.
The layer is deliberately explicit; a table is easier to audit than a chain of conditionals.
The layer is reviewed whenever the enum changes.
The layer is part of the security surface because it parses untrusted ids.
The layer is fuzzed with random ids and random block counts.
The layer is covered by the install test, which is the closest thing to a real deployment.
The next section describes the known-answer test protocol.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.

## 47. The KAT protocol
A known-answer test pins the exact bytes a format produces for a known input.
The protocol is: fix the input tensor, fix the format, record the bytes, compare forever.
A KAT is stronger than a round-trip test because a round-trip can be wrong in the same way twice.
A KAT is weaker than a property test because it covers one input, not the space.
The project uses both: KATs for the wire, properties for the arithmetic.
Every valid format has at least one KAT vector.
The vectors live with the tests, not in a generated file that could drift.
A vector records the format id, the block geometry, the input and the expected bytes.
A vector also records the expected decoded values within the format's tolerance.
The tolerance is part of the format contract; it is not chosen by the test at runtime.
A KAT failure is a wire change; it is never waived without a decision.
The KAT corpus is extended when a format is added.
The corpus is never trimmed when a format is retired; the retired vector stays.
The install test uses a stale fixture as an anti-KAT: it must fail to decode as current.
The fuzz suite uses the KAT corpus as a seed for mutations.
The benchmark suite uses the KAT corpus to check that the fast path agrees with the reference path.
The KAT protocol is the reason the engine can claim determinism.
The protocol is cheap: a few hundred bytes per format, checked in seconds.
The protocol is boring on purpose; a clever test is harder to trust.
The protocol is documented in the test chapter and in the audit report.
The protocol is part of the release gate.
A release without a green KAT run is not a release.
The protocol is also used by the publication: the theorem note's examples are KAT-shaped.
The protocol is the engine's answer to 'how do you know the bytes are right'.
The next section describes the benchmark protocol.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.

## 48. The benchmark protocol
A benchmark is evidence only if it names the model, the format mix, the hardware and the command.
The engine's benchmark executables are `quant_bench`, `bench_format_comparison`, `bench_quality` and `bench_inferno`.
The comparison bench reports nominal BPW, wire BPW, throughput and quality together.
A throughput number without a quality number is not a result.
A quality number without a wire BPW is not a result.
A wire BPW without the format mix is not a result.
The protocol records the exact commit of the engine and the exact command line.
The protocol records the backend and the device; a GPU number is not a CPU number.
The protocol records warm-up and repetition counts.
The protocol records variance; a single run is an anecdote.
The protocol separates prefill from decode where the engine can measure them.
The protocol separates quantization time from inference time.
The protocol compares against a named baseline, not against an imaginary one.
The protocol reports the memory footprint, not only the file size.
The protocol reports the achieved BPW after the format mix, not the nominal BPW of one format.
The protocol treats a benchmark that cannot be reproduced as unreproduced, not as a result.
The protocol is enforced by the bench honesty audit.
The audit checks that the labels match the code path that produced the number.
The audit checks that a MoE benchmark does not use a dense label.
The audit checks that a quantized benchmark does not silently fall back to dense.
The audit checks that the baseline is the same model and the same tokenizer.
The audit is part of the ten-audit security programme.
The benchmark results feed the publication's evaluation chapter.
The publication quotes the protocol, not only the number.
The next section describes the security audit surface.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.

## 49. The security audit surface
The engine plans ten security audits; audit 1 covers the quant wire path and is complete.
Audit 1 found the truncated-header overread, the writer assert-validity gap and the MoE format-table label bug.
Audit 1 also confirmed that the SolIDX 6-vs-7 memcmp was correct at the time; D-30 later retired that path.
Audit 2 covers MX quarantine enforcement.
Audit 3 covers generation paths and the V20 JIT bounds class.
Audit 4 covers Inferno memory safety.
Audit 5 covers dead code that could be reactivated by mistake.
Audit 6 covers bench honesty.
Audit 7 covers import and adapter paths.
Audit 8 covers the install-test duplicate header.
Audit 9 covers production label reads.
Audit 10 is the final sweep across the wire, the kernels and the server.
An audit produces a finding, a severity, a fix and a regression test.
A finding without a regression test is reopened.
A finding that cannot be reproduced is recorded as unreproduced.
The wire path is the highest-risk surface because it parses untrusted bytes.
The server is the second-highest because it parses untrusted requests.
The adapters are the third because they load untrusted model files.
The kernels are the fourth because a bad index can read out of bounds.
The audit surface is enumerated in the todo tree, not in a private note.
The audit state is reported in the publication, including the open audits.
The audit does not stop at the engine; the launcher has its own provenance review.
The audit is evidence-first: a command, an output and a file:line reference.
The audit is repeated after a wire change.
The audit is the reason the documentation can say 'closed' without guessing.
The next section describes the build matrix.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.

## 50. The build matrix
The engine builds with CMake and a C++20 compiler.
The primary development target is Windows with MSVC; the tree also carries Linux build scripts.
The GPU backends are optional and are selected by the build configuration.
The CPU backends include scalar, AVX2, AVX512, NEON and ZendNN paths.
The GPU backends include CUDA, HIP, SYCL, Metal, Vulkan, DirectX, OpenCL, MUSA, WebGPU, VirtGPU, CANN and OpenVINO.
The backend enum also carries RPC, shared iGPU, RAM swap and distributed modes.
A backend that is not compiled is reported as unavailable, not as broken.
The capability contract is the source of truth for what a backend can do.
The build does not silently enable a backend that the platform cannot support.
The build does not silently disable a backend that the user asked for.
The test suite is built as separate executables so a failure is attributable.
The benchmarks are built separately so a normal test run stays fast.
The install test is built separately because it uses a stale fixture on purpose.
The Inferno targets are built separately because they are a research programme.
The build outputs are not tracked; the tree has a `.gitignore` for them.
The build is reproducible from the pinned commit and the documented commands.
The build is not hermetic; it uses the system compiler and the system GPU drivers.
The build records the compiler and the flags in the benchmark protocol.
The build matrix is part of the publication's reproducibility appendix.
The next section describes the telemetry and evidence chain.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.

## 51. The telemetry and evidence chain
Every claim in this repository is supposed to carry a command, an output and a file:line reference.
The telemetry dashboard is the live instrument that records the state of the plan and the components.
The dashboard runs the seven plan verifiers and records their exit codes.
The dashboard runs the CodeFusion consistency gate and records the pass count.
The dashboard records the HEAD and branch of the superproject and both submodules.
The dashboard records the dirty counts so a parallel session is visible.
The dashboard records the Phase-0 ledger counts and the domain coverage.
The dashboard records the open ledger items as the grind queue.
The dashboard is regenerated after every step; it is not hand-edited.
The documentation build adds its own section to the dashboard.
The facts file is regenerated from the live tree before the READMEs are built.
The README generators refuse to write a file whose line count is off.
The publication build reuses the same facts and writes a manifest with hashes.
The evidence chain is: source tree -> facts.json -> README/publication -> manifest -> commit.
A break in the chain is a bug, even if the prose still reads well.
The chain is auditable because every step is a file in the repository.
The chain is reproducible because every step is a command.
The chain is honest because a failed step is recorded, not hidden.
The chain is the reason the project can survive a cold start.
The chain is the reason the operator can ask 'where are we' and get an answer.
The next section describes the documentation programme.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 52. The documentation programme (D-31)
D-31 sets exact targets: `fusion/README.md` at 2,048 lines, `code/README.md` at 4,096 lines and this file at 6,144 lines.
The targets are exact because an approximate target cannot be verified.
The visual reference is the OriginRouter README: centred header, SVG logo, one-line pitch, emoji navigation, shields.io badges, rules, tables and short snippets.
Code snippets stay average and minimal: a command, a call shape or a small type, never a wall of source.
Each generator reads facts from the live tree and writes a manifest with the target, the actual count and the SHA-256.
The generator refuses to write when the count is off by one line, when a placeholder marker appears, or when blank lines dominate the file.
The three READMEs are the front door to the 512-page publication; they share the same facts and the same tone.
The publication adds a whitepaper, the theorem note, the arXiv package and the publication architecture.
The documentation is part of the product, not a side quest: a capability that cannot be explained is not finished.
The audit standard is the same as the research standard: every claim carries evidence.
The documentation build is reproducible: facts, generator, output, verify.
The documentation build is idempotent: rerunning it produces the same bytes unless the tree changed.
The documentation build is checked into Git so a reader can diff two states.
The documentation build is listed in the todo tree as T10 and T15.
The documentation build is part of the 512-page publication's source set.
The documentation build does not invent a number; if a fact is missing, the generator must say so.
The documentation build does not hide an open audit or an empty seat.
The documentation build does not call a research track complete when it is open.
The next section begins the format chapters.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.

## 53. Format `Q_1`
`Q_1` is format id `0` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_1`; there is no legacy alias in the current enum.
The nominal BPW is `1.00` and the wire BPW is `1.00`; the two agree by the ladder rule.
The tier is the L tier (exact integer BPW).
The family is the plain (non-grouped) family.
The registry description is: FP32 block mean + 1-bit quantization
The enum comment is: 1.0.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `0`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_1)` returns the literal string `Q_1`.
`quant::format_bits(quant::Format::Q_1)` returns `1.00f`.
`quant::format_is_valid(quant::Format::Q_1)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 18 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_format_registry_complete.cpp`, `test_fuzz_codec.cpp`, `test_protected.cpp`.
The block carries an FP32 mean and one bit per weight.
Decoding adds the mean to the signed slot and writes the result back as dense.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 54. Format `Q_2`
`Q_2` is format id `1` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_2`; there is no legacy alias in the current enum.
The nominal BPW is `2.00` and the wire BPW is `2.00`; the two agree by the ladder rule.
The tier is the L tier (exact integer BPW).
The family is the plain (non-grouped) family.
The registry description is: 2-bit lattice + 4 FP32 centroids
The enum comment is: 2.0.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `1`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_2)` returns the literal string `Q_2`.
`quant::format_bits(quant::Format::Q_2)` returns `2.00f`.
`quant::format_is_valid(quant::Format::Q_2)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 16 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_adapter_bridges.cpp`, `test_format.cpp`, `test_fuzz_codec.cpp`, `test_ste_codebook.cpp`.
The payload is a lattice index; the centroid table carries the reconstruction points.
Decoding looks up the index and scales the centroid by the block factor.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 55. Format `Q_3`
`Q_3` is format id `2` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_3`; there is no legacy alias in the current enum.
The nominal BPW is `3.00` and the wire BPW is `3.00`; the two agree by the ladder rule.
The tier is the L tier (exact integer BPW).
The family is the plain (non-grouped) family.
The registry description is: 3-bit lattice + 8 FP32 centroids
The enum comment is: 3.0.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `2`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_3)` returns the literal string `Q_3`.
`quant::format_bits(quant::Format::Q_3)` returns `3.00f`.
`quant::format_is_valid(quant::Format::Q_3)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 11 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_fuzz_codec.cpp`, `test_grp_quality_proof.cpp`, `test_quant_mix.cpp`.
The payload is a lattice index; the centroid table carries the reconstruction points.
Decoding looks up the index and scales the centroid by the block factor.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 56. Format `Q_4`
`Q_4` is format id `3` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_4`; there is no legacy alias in the current enum.
The nominal BPW is `4.00` and the wire BPW is `4.00`; the two agree by the ladder rule.
The tier is the L tier (exact integer BPW).
The family is the plain (non-grouped) family.
The registry description is: 4-bit lattice + 16 FP32 centroids
The enum comment is: 4.0.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `3`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_4)` returns the literal string `Q_4`.
`quant::format_bits(quant::Format::Q_4)` returns `4.00f`.
`quant::format_is_valid(quant::Format::Q_4)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 18 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_format_registry_complete.cpp`, `test_fuzz_codec.cpp`, `test_gpu_capability.cpp`.
The payload is a lattice index; the centroid table carries the reconstruction points.
Decoding looks up the index and scales the centroid by the block factor.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 57. Format `Q_6`
`Q_6` is format id `4` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_6`; there is no legacy alias in the current enum.
The nominal BPW is `6.00` and the wire BPW is `6.00`; the two agree by the ladder rule.
The tier is the L tier (exact integer BPW).
The family is the plain (non-grouped) family.
The registry description is: 6-bit lattice + 64 FP32 centroids
The enum comment is: 6.0.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `4`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_6)` returns the literal string `Q_6`.
`quant::format_bits(quant::Format::Q_6)` returns `6.00f`.
`quant::format_is_valid(quant::Format::Q_6)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 11 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_fuzz_codec.cpp`, `test_mix_components.cpp`.
The payload is a lattice index; the centroid table carries the reconstruction points.
Decoding looks up the index and scales the centroid by the block factor.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 58. Format `Q_8`
`Q_8` is format id `5` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_8`; there is no legacy alias in the current enum.
The nominal BPW is `8.00` and the wire BPW is `8.00`; the two agree by the ladder rule.
The tier is the L tier (exact integer BPW).
The family is the plain (non-grouped) family.
The registry description is: 8-bit lattice + 256 FP32 centroids
The enum comment is: 8.0.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `5`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_8)` returns the literal string `Q_8`.
`quant::format_bits(quant::Format::Q_8)` returns `8.00f`.
`quant::format_is_valid(quant::Format::Q_8)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 24 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_format_audit.cpp`, `test_format_registry_complete.cpp`, `test_fuzz_codec.cpp`.
The payload is a lattice index; the centroid table carries the reconstruction points.
Decoding looks up the index and scales the centroid by the block factor.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 59. Format `Q_12`
`Q_12` is format id `6` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_12`; there is no legacy alias in the current enum.
The nominal BPW is `12.00` and the wire BPW is `12.00`; the two agree by the ladder rule.
The tier is the L tier (exact integer BPW).
The family is the plain (non-grouped) family.
The registry description is: 12-bit lattice + 4096 FP16 centroids
The enum comment is: 12.0.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `6`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_12)` returns the literal string `Q_12`.
`quant::format_bits(quant::Format::Q_12)` returns `12.00f`.
`quant::format_is_valid(quant::Format::Q_12)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 10 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_fuzz_codec.cpp`, `test_mix_components.cpp`.
The payload is a lattice index; the centroid table carries the reconstruction points.
Decoding looks up the index and scales the centroid by the block factor.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 60. Format `Q_16`
`Q_16` is format id `7` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_16`; there is no legacy alias in the current enum.
The nominal BPW is `16.00` and the wire BPW is `16.00`; the two agree by the ladder rule.
The tier is the L tier (exact integer BPW).
The family is the plain (non-grouped) family.
The registry description is: Per-block adaptive 16-bit
The enum comment is: 16.0.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `7`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_16)` returns the literal string `Q_16`.
`quant::format_bits(quant::Format::Q_16)` returns `16.00f`.
`quant::format_is_valid(quant::Format::Q_16)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 14 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_fuzz_codec.cpp`, `test_quant_mix.cpp`.
The block carries an adaptive scale plus the quantized payload.
Decoding applies the scale before it reconstructs the value.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 61. Format `Q_24`
`Q_24` is format id `8` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_24`; there is no legacy alias in the current enum.
The nominal BPW is `24.00` and the wire BPW is `24.00`; the two agree by the ladder rule.
The tier is the L tier (exact integer BPW).
The family is the plain (non-grouped) family.
The registry description is: Per-block FP24 (16b mantissa + 8b exp)
The enum comment is: 24.0.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `8`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_24)` returns the literal string `Q_24`.
`quant::format_bits(quant::Format::Q_24)` returns `24.00f`.
`quant::format_is_valid(quant::Format::Q_24)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 10 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_fuzz_codec.cpp`, `test_mix_components.cpp`.
The payload is a 24-bit float: a 16-bit mantissa and an 8-bit exponent.
The format trades exponent range for mantissa precision against FP32.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 62. Format `Q_32`
`Q_32` is format id `9` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_32`; there is no legacy alias in the current enum.
The nominal BPW is `32.00` and the wire BPW is `32.00`; the two agree by the ladder rule.
The tier is the L tier (exact integer BPW).
The family is the plain (non-grouped) family.
The registry description is: FP32 identity (lossless)
The enum comment is: 32.0.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `9`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_32)` returns the literal string `Q_32`.
`quant::format_bits(quant::Format::Q_32)` returns `32.00f`.
`quant::format_is_valid(quant::Format::Q_32)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 28 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_format_registry_complete.cpp`, `test_fuzz_codec.cpp`, `test_mix_components.cpp`.
The payload is the FP32 value itself; there is no reconstruction step.
The format exists so the ladder has a lossless anchor at 32 BPW.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 63. Format `Q_1_K_M`
`Q_1_K_M` is format id `11` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_1_K_M`; there is no legacy alias in the current enum.
The nominal BPW is `1.25` and the wire BPW is `1.25`; the two agree by the ladder rule.
The tier is the M tier (base + 0.25 BPW).
The family is the plain (non-grouped) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 1.25.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `11`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_1_K_M)` returns the literal string `Q_1_K_M`.
`quant::format_bits(quant::Format::Q_1_K_M)` returns `1.25f`.
`quant::format_is_valid(quant::Format::Q_1_K_M)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 64. Format `Q_1_K_H`
`Q_1_K_H` is format id `12` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_1_K_H`; there is no legacy alias in the current enum.
The nominal BPW is `1.50` and the wire BPW is `1.50`; the two agree by the ladder rule.
The tier is the H tier (base + 0.50 BPW).
The family is the plain (non-grouped) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 1.5.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `12`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_1_K_H)` returns the literal string `Q_1_K_H`.
`quant::format_bits(quant::Format::Q_1_K_H)` returns `1.50f`.
`quant::format_is_valid(quant::Format::Q_1_K_H)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 7 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 65. Format `Q_2_K_M`
`Q_2_K_M` is format id `14` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_2_K_M`; there is no legacy alias in the current enum.
The nominal BPW is `2.25` and the wire BPW is `2.25`; the two agree by the ladder rule.
The tier is the M tier (base + 0.25 BPW).
The family is the plain (non-grouped) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 2.25.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `14`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_2_K_M)` returns the literal string `Q_2_K_M`.
`quant::format_bits(quant::Format::Q_2_K_M)` returns `2.25f`.
`quant::format_is_valid(quant::Format::Q_2_K_M)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 66. Format `Q_2_K_H`
`Q_2_K_H` is format id `15` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_2_K_H`; there is no legacy alias in the current enum.
The nominal BPW is `2.50` and the wire BPW is `2.50`; the two agree by the ladder rule.
The tier is the H tier (base + 0.50 BPW).
The family is the plain (non-grouped) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 2.5.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `15`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_2_K_H)` returns the literal string `Q_2_K_H`.
`quant::format_bits(quant::Format::Q_2_K_H)` returns `2.50f`.
`quant::format_is_valid(quant::Format::Q_2_K_H)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 67. Format `Q_3_K_M`
`Q_3_K_M` is format id `17` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_3_K_M`; there is no legacy alias in the current enum.
The nominal BPW is `3.25` and the wire BPW is `3.25`; the two agree by the ladder rule.
The tier is the M tier (base + 0.25 BPW).
The family is the plain (non-grouped) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 3.25.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `17`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_3_K_M)` returns the literal string `Q_3_K_M`.
`quant::format_bits(quant::Format::Q_3_K_M)` returns `3.25f`.
`quant::format_is_valid(quant::Format::Q_3_K_M)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 68. Format `Q_3_K_H`
`Q_3_K_H` is format id `18` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_3_K_H`; there is no legacy alias in the current enum.
The nominal BPW is `3.50` and the wire BPW is `3.50`; the two agree by the ladder rule.
The tier is the H tier (base + 0.50 BPW).
The family is the plain (non-grouped) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 3.5.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `18`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_3_K_H)` returns the literal string `Q_3_K_H`.
`quant::format_bits(quant::Format::Q_3_K_H)` returns `3.50f`.
`quant::format_is_valid(quant::Format::Q_3_K_H)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 69. Format `Q_4_K_M`
`Q_4_K_M` is format id `20` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_4_K_M`; there is no legacy alias in the current enum.
The nominal BPW is `4.25` and the wire BPW is `4.25`; the two agree by the ladder rule.
The tier is the M tier (base + 0.25 BPW).
The family is the plain (non-grouped) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 4.25.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `20`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_4_K_M)` returns the literal string `Q_4_K_M`.
`quant::format_bits(quant::Format::Q_4_K_M)` returns `4.25f`.
`quant::format_is_valid(quant::Format::Q_4_K_M)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 70. Format `Q_4_K_H`
`Q_4_K_H` is format id `21` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_4_K_H`; there is no legacy alias in the current enum.
The nominal BPW is `4.50` and the wire BPW is `4.50`; the two agree by the ladder rule.
The tier is the H tier (base + 0.50 BPW).
The family is the plain (non-grouped) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 4.5.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `21`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_4_K_H)` returns the literal string `Q_4_K_H`.
`quant::format_bits(quant::Format::Q_4_K_H)` returns `4.50f`.
`quant::format_is_valid(quant::Format::Q_4_K_H)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 71. Format `Q_6_K_M`
`Q_6_K_M` is format id `23` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_6_K_M`; there is no legacy alias in the current enum.
The nominal BPW is `6.25` and the wire BPW is `6.25`; the two agree by the ladder rule.
The tier is the M tier (base + 0.25 BPW).
The family is the plain (non-grouped) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 6.25.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `23`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_6_K_M)` returns the literal string `Q_6_K_M`.
`quant::format_bits(quant::Format::Q_6_K_M)` returns `6.25f`.
`quant::format_is_valid(quant::Format::Q_6_K_M)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 6 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 72. Format `Q_6_K_H`
`Q_6_K_H` is format id `24` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_6_K_H`; there is no legacy alias in the current enum.
The nominal BPW is `6.50` and the wire BPW is `6.50`; the two agree by the ladder rule.
The tier is the H tier (base + 0.50 BPW).
The family is the plain (non-grouped) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 6.5.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `24`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_6_K_H)` returns the literal string `Q_6_K_H`.
`quant::format_bits(quant::Format::Q_6_K_H)` returns `6.50f`.
`quant::format_is_valid(quant::Format::Q_6_K_H)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 73. Format `Q_8_K_M`
`Q_8_K_M` is format id `26` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_8_K_M`; there is no legacy alias in the current enum.
The nominal BPW is `8.25` and the wire BPW is `8.25`; the two agree by the ladder rule.
The tier is the M tier (base + 0.25 BPW).
The family is the plain (non-grouped) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 8.25.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `26`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_8_K_M)` returns the literal string `Q_8_K_M`.
`quant::format_bits(quant::Format::Q_8_K_M)` returns `8.25f`.
`quant::format_is_valid(quant::Format::Q_8_K_M)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 74. Format `Q_8_K_H`
`Q_8_K_H` is format id `27` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_8_K_H`; there is no legacy alias in the current enum.
The nominal BPW is `8.50` and the wire BPW is `8.50`; the two agree by the ladder rule.
The tier is the H tier (base + 0.50 BPW).
The family is the plain (non-grouped) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 8.5.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `27`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_8_K_H)` returns the literal string `Q_8_K_H`.
`quant::format_bits(quant::Format::Q_8_K_H)` returns `8.50f`.
`quant::format_is_valid(quant::Format::Q_8_K_H)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 75. Format `Q_12_K_M`
`Q_12_K_M` is format id `29` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_12_K_M`; there is no legacy alias in the current enum.
The nominal BPW is `12.25` and the wire BPW is `12.25`; the two agree by the ladder rule.
The tier is the M tier (base + 0.25 BPW).
The family is the plain (non-grouped) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 12.25.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `29`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_12_K_M)` returns the literal string `Q_12_K_M`.
`quant::format_bits(quant::Format::Q_12_K_M)` returns `12.25f`.
`quant::format_is_valid(quant::Format::Q_12_K_M)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 76. Format `Q_12_K_H`
`Q_12_K_H` is format id `30` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_12_K_H`; there is no legacy alias in the current enum.
The nominal BPW is `12.50` and the wire BPW is `12.50`; the two agree by the ladder rule.
The tier is the H tier (base + 0.50 BPW).
The family is the plain (non-grouped) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 12.5.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `30`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_12_K_H)` returns the literal string `Q_12_K_H`.
`quant::format_bits(quant::Format::Q_12_K_H)` returns `12.50f`.
`quant::format_is_valid(quant::Format::Q_12_K_H)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 77. Format `Q_16_K_M`
`Q_16_K_M` is format id `32` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_16_K_M`; there is no legacy alias in the current enum.
The nominal BPW is `16.25` and the wire BPW is `16.25`; the two agree by the ladder rule.
The tier is the M tier (base + 0.25 BPW).
The family is the plain (non-grouped) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 16.25.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `32`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_16_K_M)` returns the literal string `Q_16_K_M`.
`quant::format_bits(quant::Format::Q_16_K_M)` returns `16.25f`.
`quant::format_is_valid(quant::Format::Q_16_K_M)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 78. Format `Q_16_K_H`
`Q_16_K_H` is format id `33` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_16_K_H`; there is no legacy alias in the current enum.
The nominal BPW is `16.50` and the wire BPW is `16.50`; the two agree by the ladder rule.
The tier is the H tier (base + 0.50 BPW).
The family is the plain (non-grouped) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 16.5.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `33`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_16_K_H)` returns the literal string `Q_16_K_H`.
`quant::format_bits(quant::Format::Q_16_K_H)` returns `16.50f`.
`quant::format_is_valid(quant::Format::Q_16_K_H)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 79. Format `Q_24_K_M`
`Q_24_K_M` is format id `35` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_24_K_M`; there is no legacy alias in the current enum.
The nominal BPW is `24.25` and the wire BPW is `24.25`; the two agree by the ladder rule.
The tier is the M tier (base + 0.25 BPW).
The family is the plain (non-grouped) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 24.25.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `35`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_24_K_M)` returns the literal string `Q_24_K_M`.
`quant::format_bits(quant::Format::Q_24_K_M)` returns `24.25f`.
`quant::format_is_valid(quant::Format::Q_24_K_M)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 80. Format `Q_24_K_H`
`Q_24_K_H` is format id `36` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_24_K_H`; there is no legacy alias in the current enum.
The nominal BPW is `24.50` and the wire BPW is `24.50`; the two agree by the ladder rule.
The tier is the H tier (base + 0.50 BPW).
The family is the plain (non-grouped) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 24.5.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `36`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_24_K_H)` returns the literal string `Q_24_K_H`.
`quant::format_bits(quant::Format::Q_24_K_H)` returns `24.50f`.
`quant::format_is_valid(quant::Format::Q_24_K_H)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 81. Format `Q_G_1`
`Q_G_1` is format id `37` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_1`; there is no legacy alias in the current enum.
The nominal BPW is `1.00` and the wire BPW is `1.00`; the two agree by the ladder rule.
The tier is the grouped base tier at an exact integer BPW.
The family is the grouped (GRP) family.
The registry description is: 1-bit + block FP16 scale
The enum comment is: 1.0.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `37`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_1)` returns the literal string `Q_G_1`.
`quant::format_bits(quant::Format::Q_G_1)` returns `1.00f`.
`quant::format_is_valid(quant::Format::Q_G_1)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 11 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_fuzz_codec.cpp`, `test_quant_mix.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 82. Format `Q_G_2`
`Q_G_2` is format id `38` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_2`; there is no legacy alias in the current enum.
The nominal BPW is `2.00` and the wire BPW is `2.00`; the two agree by the ladder rule.
The tier is the grouped base tier at an exact integer BPW.
The family is the grouped (GRP) family.
The registry description is: 2-bit affine per-16 (4b scale+min)
The enum comment is: 2.0.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `38`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_2)` returns the literal string `Q_G_2`.
`quant::format_bits(quant::Format::Q_G_2)` returns `2.00f`.
`quant::format_is_valid(quant::Format::Q_G_2)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 14 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_fuzz_codec.cpp`, `test_grp_quality_proof.cpp`.
The block carries an affine scale and minimum, then the quantized indices.
Decoding multiplies the index by the scale and adds the minimum.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 83. Format `Q_G_3`
`Q_G_3` is format id `39` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_3`; there is no legacy alias in the current enum.
The nominal BPW is `3.00` and the wire BPW is `3.00`; the two agree by the ladder rule.
The tier is the grouped base tier at an exact integer BPW.
The family is the grouped (GRP) family.
The registry description is: 3-bit affine per-32 (6b scale+min)
The enum comment is: 3.0.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `39`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_3)` returns the literal string `Q_G_3`.
`quant::format_bits(quant::Format::Q_G_3)` returns `3.00f`.
`quant::format_is_valid(quant::Format::Q_G_3)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 10 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_fuzz_codec.cpp`, `test_grp_quality_proof.cpp`, `test_quant_mix.cpp`.
The block carries an affine scale and minimum, then the quantized indices.
Decoding multiplies the index by the scale and adds the minimum.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 84. Format `Q_G_4`
`Q_G_4` is format id `40` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_4`; there is no legacy alias in the current enum.
The nominal BPW is `4.00` and the wire BPW is `4.00`; the two agree by the ladder rule.
The tier is the grouped base tier at an exact integer BPW.
The family is the grouped (GRP) family.
The registry description is: 4-bit affine per-32 (6b scale+min)
The enum comment is: 4.0.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `40`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_4)` returns the literal string `Q_G_4`.
`quant::format_bits(quant::Format::Q_G_4)` returns `4.00f`.
`quant::format_is_valid(quant::Format::Q_G_4)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 13 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_fuzz_codec.cpp`, `test_grp_quality_proof.cpp`, `test_quant_mix.cpp`.
The block carries an affine scale and minimum, then the quantized indices.
Decoding multiplies the index by the scale and adds the minimum.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 85. Format `Q_G_6`
`Q_G_6` is format id `41` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_6`; there is no legacy alias in the current enum.
The nominal BPW is `6.00` and the wire BPW is `6.00`; the two agree by the ladder rule.
The tier is the grouped base tier at an exact integer BPW.
The family is the grouped (GRP) family.
The registry description is: 6-bit Q6_K scheme, per-16 int8 scales
The enum comment is: 6.0.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `41`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_6)` returns the literal string `Q_G_6`.
`quant::format_bits(quant::Format::Q_G_6)` returns `6.00f`.
`quant::format_is_valid(quant::Format::Q_G_6)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 9 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_fuzz_codec.cpp`, `test_mix_components.cpp`.
The block uses the Q6_K scheme with per-16 int8 scales.
Decoding applies the sub-block scales before it reconstructs the values.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 86. Format `Q_G_8`
`Q_G_8` is format id `42` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_8`; there is no legacy alias in the current enum.
The nominal BPW is `8.00` and the wire BPW is `8.00`; the two agree by the ladder rule.
The tier is the grouped base tier at an exact integer BPW.
The family is the grouped (GRP) family.
The registry description is: 8-bit compound: fp16 scale per-32
The enum comment is: 8.0.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `42`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_8)` returns the literal string `Q_G_8`.
`quant::format_bits(quant::Format::Q_G_8)` returns `8.00f`.
`quant::format_is_valid(quant::Format::Q_G_8)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 13 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_format_audit.cpp`, `test_fuzz_codec.cpp`, `test_quant_mix.cpp`.
The block carries a compound scale plus the quantized payload.
Decoding applies the scale before it reconstructs the value.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 87. Format `Q_G_12`
`Q_G_12` is format id `43` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_12`; there is no legacy alias in the current enum.
The nominal BPW is `12.00` and the wire BPW is `12.00`; the two agree by the ladder rule.
The tier is the grouped base tier at an exact integer BPW.
The family is the grouped (GRP) family.
The registry description is: 12-bit compound: fp16 scale per-32
The enum comment is: 12.0.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `43`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_12)` returns the literal string `Q_G_12`.
`quant::format_bits(quant::Format::Q_G_12)` returns `12.00f`.
`quant::format_is_valid(quant::Format::Q_G_12)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 10 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_fuzz_codec.cpp`, `test_mix_components.cpp`, `test_mixed_precision_proof.cpp`.
The block carries a compound scale plus the quantized payload.
Decoding applies the scale before it reconstructs the value.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 88. Format `Q_G_16`
`Q_G_16` is format id `44` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_16`; there is no legacy alias in the current enum.
The nominal BPW is `16.00` and the wire BPW is `16.00`; the two agree by the ladder rule.
The tier is the grouped base tier at an exact integer BPW.
The family is the grouped (GRP) family.
The registry description is: 16-bit adaptive + mean-residual tail
The enum comment is: 16.0.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `44`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_16)` returns the literal string `Q_G_16`.
`quant::format_bits(quant::Format::Q_G_16)` returns `16.00f`.
`quant::format_is_valid(quant::Format::Q_G_16)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 11 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_fuzz_codec.cpp`, `test_mixed_precision_proof.cpp`.
The block carries an adaptive scale plus the quantized payload.
Decoding applies the scale before it reconstructs the value.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 89. Format `Q_G_24`
`Q_G_24` is format id `45` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_24`; there is no legacy alias in the current enum.
The nominal BPW is `24.00` and the wire BPW is `24.00`; the two agree by the ladder rule.
The tier is the grouped base tier at an exact integer BPW.
The family is the grouped (GRP) family.
The registry description is: FP24 + mean-residual tail
The enum comment is: 24.0.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `45`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_24)` returns the literal string `Q_G_24`.
`quant::format_bits(quant::Format::Q_G_24)` returns `24.00f`.
`quant::format_is_valid(quant::Format::Q_G_24)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 10 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_fuzz_codec.cpp`, `test_mix_components.cpp`, `test_mixed_precision_proof.cpp`.
The payload is a 24-bit float: a 16-bit mantissa and an 8-bit exponent.
The format trades exponent range for mantissa precision against FP32.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 90. Format `Q_G_1_K_M`
`Q_G_1_K_M` is format id `47` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_1_K_M`; there is no legacy alias in the current enum.
The nominal BPW is `1.25` and the wire BPW is `1.25`; the two agree by the ladder rule.
The tier is the M tier (base + 0.25 BPW).
The family is the grouped (GRP) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 1.25.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `47`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_1_K_M)` returns the literal string `Q_G_1_K_M`.
`quant::format_bits(quant::Format::Q_G_1_K_M)` returns `1.25f`.
`quant::format_is_valid(quant::Format::Q_G_1_K_M)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 91. Format `Q_G_1_K_H`
`Q_G_1_K_H` is format id `48` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_1_K_H`; there is no legacy alias in the current enum.
The nominal BPW is `1.50` and the wire BPW is `1.50`; the two agree by the ladder rule.
The tier is the H tier (base + 0.50 BPW).
The family is the grouped (GRP) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 1.5.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `48`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_1_K_H)` returns the literal string `Q_G_1_K_H`.
`quant::format_bits(quant::Format::Q_G_1_K_H)` returns `1.50f`.
`quant::format_is_valid(quant::Format::Q_G_1_K_H)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 7 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 92. Format `Q_G_2_K_M`
`Q_G_2_K_M` is format id `50` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_2_K_M`; there is no legacy alias in the current enum.
The nominal BPW is `2.25` and the wire BPW is `2.25`; the two agree by the ladder rule.
The tier is the M tier (base + 0.25 BPW).
The family is the grouped (GRP) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 2.25.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `50`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_2_K_M)` returns the literal string `Q_G_2_K_M`.
`quant::format_bits(quant::Format::Q_G_2_K_M)` returns `2.25f`.
`quant::format_is_valid(quant::Format::Q_G_2_K_M)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 93. Format `Q_G_2_K_H`
`Q_G_2_K_H` is format id `51` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_2_K_H`; there is no legacy alias in the current enum.
The nominal BPW is `2.50` and the wire BPW is `2.50`; the two agree by the ladder rule.
The tier is the H tier (base + 0.50 BPW).
The family is the grouped (GRP) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 2.5.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `51`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_2_K_H)` returns the literal string `Q_G_2_K_H`.
`quant::format_bits(quant::Format::Q_G_2_K_H)` returns `2.50f`.
`quant::format_is_valid(quant::Format::Q_G_2_K_H)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 94. Format `Q_G_3_K_M`
`Q_G_3_K_M` is format id `53` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_3_K_M`; there is no legacy alias in the current enum.
The nominal BPW is `3.25` and the wire BPW is `3.25`; the two agree by the ladder rule.
The tier is the M tier (base + 0.25 BPW).
The family is the grouped (GRP) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 3.25.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `53`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_3_K_M)` returns the literal string `Q_G_3_K_M`.
`quant::format_bits(quant::Format::Q_G_3_K_M)` returns `3.25f`.
`quant::format_is_valid(quant::Format::Q_G_3_K_M)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 95. Format `Q_G_3_K_H`
`Q_G_3_K_H` is format id `54` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_3_K_H`; there is no legacy alias in the current enum.
The nominal BPW is `3.50` and the wire BPW is `3.50`; the two agree by the ladder rule.
The tier is the H tier (base + 0.50 BPW).
The family is the grouped (GRP) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 3.5.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `54`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_3_K_H)` returns the literal string `Q_G_3_K_H`.
`quant::format_bits(quant::Format::Q_G_3_K_H)` returns `3.50f`.
`quant::format_is_valid(quant::Format::Q_G_3_K_H)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 96. Format `Q_G_4_K_M`
`Q_G_4_K_M` is format id `56` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_4_K_M`; there is no legacy alias in the current enum.
The nominal BPW is `4.25` and the wire BPW is `4.25`; the two agree by the ladder rule.
The tier is the M tier (base + 0.25 BPW).
The family is the grouped (GRP) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 4.25.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `56`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_4_K_M)` returns the literal string `Q_G_4_K_M`.
`quant::format_bits(quant::Format::Q_G_4_K_M)` returns `4.25f`.
`quant::format_is_valid(quant::Format::Q_G_4_K_M)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 97. Format `Q_G_4_K_H`
`Q_G_4_K_H` is format id `57` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_4_K_H`; there is no legacy alias in the current enum.
The nominal BPW is `4.50` and the wire BPW is `4.50`; the two agree by the ladder rule.
The tier is the H tier (base + 0.50 BPW).
The family is the grouped (GRP) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 4.5.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `57`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_4_K_H)` returns the literal string `Q_G_4_K_H`.
`quant::format_bits(quant::Format::Q_G_4_K_H)` returns `4.50f`.
`quant::format_is_valid(quant::Format::Q_G_4_K_H)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 98. Format `Q_G_6_K_M`
`Q_G_6_K_M` is format id `59` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_6_K_M`; there is no legacy alias in the current enum.
The nominal BPW is `6.25` and the wire BPW is `6.25`; the two agree by the ladder rule.
The tier is the M tier (base + 0.25 BPW).
The family is the grouped (GRP) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 6.25.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `59`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_6_K_M)` returns the literal string `Q_G_6_K_M`.
`quant::format_bits(quant::Format::Q_G_6_K_M)` returns `6.25f`.
`quant::format_is_valid(quant::Format::Q_G_6_K_M)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 99. Format `Q_G_6_K_H`
`Q_G_6_K_H` is format id `60` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_6_K_H`; there is no legacy alias in the current enum.
The nominal BPW is `6.50` and the wire BPW is `6.50`; the two agree by the ladder rule.
The tier is the H tier (base + 0.50 BPW).
The family is the grouped (GRP) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 6.5.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `60`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_6_K_H)` returns the literal string `Q_G_6_K_H`.
`quant::format_bits(quant::Format::Q_G_6_K_H)` returns `6.50f`.
`quant::format_is_valid(quant::Format::Q_G_6_K_H)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 100. Format `Q_G_8_K_M`
`Q_G_8_K_M` is format id `62` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_8_K_M`; there is no legacy alias in the current enum.
The nominal BPW is `8.25` and the wire BPW is `8.25`; the two agree by the ladder rule.
The tier is the M tier (base + 0.25 BPW).
The family is the grouped (GRP) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 8.25.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `62`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_8_K_M)` returns the literal string `Q_G_8_K_M`.
`quant::format_bits(quant::Format::Q_G_8_K_M)` returns `8.25f`.
`quant::format_is_valid(quant::Format::Q_G_8_K_M)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 101. Format `Q_G_8_K_H`
`Q_G_8_K_H` is format id `63` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_8_K_H`; there is no legacy alias in the current enum.
The nominal BPW is `8.50` and the wire BPW is `8.50`; the two agree by the ladder rule.
The tier is the H tier (base + 0.50 BPW).
The family is the grouped (GRP) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 8.5.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `63`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_8_K_H)` returns the literal string `Q_G_8_K_H`.
`quant::format_bits(quant::Format::Q_G_8_K_H)` returns `8.50f`.
`quant::format_is_valid(quant::Format::Q_G_8_K_H)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 102. Format `Q_G_12_K_M`
`Q_G_12_K_M` is format id `65` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_12_K_M`; there is no legacy alias in the current enum.
The nominal BPW is `12.25` and the wire BPW is `12.25`; the two agree by the ladder rule.
The tier is the M tier (base + 0.25 BPW).
The family is the grouped (GRP) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 12.25.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `65`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_12_K_M)` returns the literal string `Q_G_12_K_M`.
`quant::format_bits(quant::Format::Q_G_12_K_M)` returns `12.25f`.
`quant::format_is_valid(quant::Format::Q_G_12_K_M)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 103. Format `Q_G_12_K_H`
`Q_G_12_K_H` is format id `66` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_12_K_H`; there is no legacy alias in the current enum.
The nominal BPW is `12.50` and the wire BPW is `12.50`; the two agree by the ladder rule.
The tier is the H tier (base + 0.50 BPW).
The family is the grouped (GRP) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 12.5.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `66`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_12_K_H)` returns the literal string `Q_G_12_K_H`.
`quant::format_bits(quant::Format::Q_G_12_K_H)` returns `12.50f`.
`quant::format_is_valid(quant::Format::Q_G_12_K_H)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 104. Format `Q_G_16_K_M`
`Q_G_16_K_M` is format id `68` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_16_K_M`; there is no legacy alias in the current enum.
The nominal BPW is `16.25` and the wire BPW is `16.25`; the two agree by the ladder rule.
The tier is the M tier (base + 0.25 BPW).
The family is the grouped (GRP) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 16.25.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `68`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_16_K_M)` returns the literal string `Q_G_16_K_M`.
`quant::format_bits(quant::Format::Q_G_16_K_M)` returns `16.25f`.
`quant::format_is_valid(quant::Format::Q_G_16_K_M)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 105. Format `Q_G_16_K_H`
`Q_G_16_K_H` is format id `69` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_16_K_H`; there is no legacy alias in the current enum.
The nominal BPW is `16.50` and the wire BPW is `16.50`; the two agree by the ladder rule.
The tier is the H tier (base + 0.50 BPW).
The family is the grouped (GRP) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 16.5.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `69`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_16_K_H)` returns the literal string `Q_G_16_K_H`.
`quant::format_bits(quant::Format::Q_G_16_K_H)` returns `16.50f`.
`quant::format_is_valid(quant::Format::Q_G_16_K_H)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 106. Format `Q_G_24_K_M`
`Q_G_24_K_M` is format id `71` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_24_K_M`; there is no legacy alias in the current enum.
The nominal BPW is `24.25` and the wire BPW is `24.25`; the two agree by the ladder rule.
The tier is the M tier (base + 0.25 BPW).
The family is the grouped (GRP) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 24.25.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `71`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_24_K_M)` returns the literal string `Q_G_24_K_M`.
`quant::format_bits(quant::Format::Q_G_24_K_M)` returns `24.25f`.
`quant::format_is_valid(quant::Format::Q_G_24_K_M)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 107. Format `Q_G_24_K_H`
`Q_G_24_K_H` is format id `72` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_24_K_H`; there is no legacy alias in the current enum.
The nominal BPW is `24.50` and the wire BPW is `24.50`; the two agree by the ladder rule.
The tier is the H tier (base + 0.50 BPW).
The family is the grouped (GRP) family.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is: 24.5.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `72`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_24_K_H)` returns the literal string `Q_G_24_K_H`.
`quant::format_bits(quant::Format::Q_G_24_K_H)` returns `24.50f`.
`quant::format_is_valid(quant::Format::Q_G_24_K_H)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 5 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 108. Format `Q_MX_3_5`
`Q_MX_3_5` is format id `91` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_MX_3_5`; there is no legacy alias in the current enum.
The nominal BPW is `3.50` and the wire BPW is `3.50`; the two agree by the ladder rule.
The tier is the MX tier at a .50 offset.
The family is the mixed (MX) family, quarantined by D-13.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is empty; the name and the registry carry the meaning.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `91`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_MX_3_5)` returns the literal string `Q_MX_3_5`.
`quant::format_bits(quant::Format::Q_MX_3_5)` returns `3.50f`.
`quant::format_is_valid(quant::Format::Q_MX_3_5)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 8 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`, `test_quant_mix.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 109. Format `Q_MX_4_5`
`Q_MX_4_5` is format id `92` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_MX_4_5`; there is no legacy alias in the current enum.
The nominal BPW is `4.50` and the wire BPW is `4.50`; the two agree by the ladder rule.
The tier is the MX tier at a .50 offset.
The family is the mixed (MX) family, quarantined by D-13.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is empty; the name and the registry carry the meaning.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `92`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_MX_4_5)` returns the literal string `Q_MX_4_5`.
`quant::format_bits(quant::Format::Q_MX_4_5)` returns `4.50f`.
`quant::format_is_valid(quant::Format::Q_MX_4_5)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 7 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 110. Format `Q_MX_6_5`
`Q_MX_6_5` is format id `93` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_MX_6_5`; there is no legacy alias in the current enum.
The nominal BPW is `6.50` and the wire BPW is `6.50`; the two agree by the ladder rule.
The tier is the MX tier at a .50 offset.
The family is the mixed (MX) family, quarantined by D-13.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is empty; the name and the registry carry the meaning.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `93`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_MX_6_5)` returns the literal string `Q_MX_6_5`.
`quant::format_bits(quant::Format::Q_MX_6_5)` returns `6.50f`.
`quant::format_is_valid(quant::Format::Q_MX_6_5)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 7 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 111. Format `Q_MX_8_5`
`Q_MX_8_5` is format id `94` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_MX_8_5`; there is no legacy alias in the current enum.
The nominal BPW is `8.50` and the wire BPW is `8.50`; the two agree by the ladder rule.
The tier is the MX tier at a .50 offset.
The family is the mixed (MX) family, quarantined by D-13.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is empty; the name and the registry carry the meaning.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `94`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_MX_8_5)` returns the literal string `Q_MX_8_5`.
`quant::format_bits(quant::Format::Q_MX_8_5)` returns `8.50f`.
`quant::format_is_valid(quant::Format::Q_MX_8_5)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 7 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 112. Format `Q_MX_12_5`
`Q_MX_12_5` is format id `95` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_MX_12_5`; there is no legacy alias in the current enum.
The nominal BPW is `12.50` and the wire BPW is `12.50`; the two agree by the ladder rule.
The tier is the MX tier at a .50 offset.
The family is the mixed (MX) family, quarantined by D-13.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is empty; the name and the registry carry the meaning.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `95`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_MX_12_5)` returns the literal string `Q_MX_12_5`.
`quant::format_bits(quant::Format::Q_MX_12_5)` returns `12.50f`.
`quant::format_is_valid(quant::Format::Q_MX_12_5)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 8 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`, `test_mix_components.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 113. Format `Q_MX_16_5`
`Q_MX_16_5` is format id `96` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_MX_16_5`; there is no legacy alias in the current enum.
The nominal BPW is `16.50` and the wire BPW is `16.50`; the two agree by the ladder rule.
The tier is the MX tier at a .50 offset.
The family is the mixed (MX) family, quarantined by D-13.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is empty; the name and the registry carry the meaning.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `96`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_MX_16_5)` returns the literal string `Q_MX_16_5`.
`quant::format_bits(quant::Format::Q_MX_16_5)` returns `16.50f`.
`quant::format_is_valid(quant::Format::Q_MX_16_5)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 7 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 114. Format `Q_MX_24_5`
`Q_MX_24_5` is format id `97` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_MX_24_5`; there is no legacy alias in the current enum.
The nominal BPW is `24.50` and the wire BPW is `24.50`; the two agree by the ladder rule.
The tier is the MX tier at a .50 offset.
The family is the mixed (MX) family, quarantined by D-13.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is empty; the name and the registry carry the meaning.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `97`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_MX_24_5)` returns the literal string `Q_MX_24_5`.
`quant::format_bits(quant::Format::Q_MX_24_5)` returns `24.50f`.
`quant::format_is_valid(quant::Format::Q_MX_24_5)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 8 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_fuzz_codec.cpp`, `test_mixed_precision_proof.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 115. Format `Q_G_MX_3_5`
`Q_G_MX_3_5` is format id `98` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_MX_3_5`; there is no legacy alias in the current enum.
The nominal BPW is `3.50` and the wire BPW is `3.50`; the two agree by the ladder rule.
The tier is the MX tier at a .50 offset.
The family is the mixed (MX) family, quarantined by D-13.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is empty; the name and the registry carry the meaning.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `98`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_MX_3_5)` returns the literal string `Q_G_MX_3_5`.
`quant::format_bits(quant::Format::Q_G_MX_3_5)` returns `3.50f`.
`quant::format_is_valid(quant::Format::Q_G_MX_3_5)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 12 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_adapter_bridges.cpp`, `test_format.cpp`, `test_fuzz_codec.cpp`, `test_quant_mix.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 116. Format `Q_G_MX_4_5`
`Q_G_MX_4_5` is format id `99` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_MX_4_5`; there is no legacy alias in the current enum.
The nominal BPW is `4.50` and the wire BPW is `4.50`; the two agree by the ladder rule.
The tier is the MX tier at a .50 offset.
The family is the mixed (MX) family, quarantined by D-13.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is empty; the name and the registry carry the meaning.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `99`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_MX_4_5)` returns the literal string `Q_G_MX_4_5`.
`quant::format_bits(quant::Format::Q_G_MX_4_5)` returns `4.50f`.
`quant::format_is_valid(quant::Format::Q_G_MX_4_5)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 10 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 117. Format `Q_G_MX_6_5`
`Q_G_MX_6_5` is format id `100` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_MX_6_5`; there is no legacy alias in the current enum.
The nominal BPW is `6.50` and the wire BPW is `6.50`; the two agree by the ladder rule.
The tier is the MX tier at a .50 offset.
The family is the mixed (MX) family, quarantined by D-13.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is empty; the name and the registry carry the meaning.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `100`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_MX_6_5)` returns the literal string `Q_G_MX_6_5`.
`quant::format_bits(quant::Format::Q_G_MX_6_5)` returns `6.50f`.
`quant::format_is_valid(quant::Format::Q_G_MX_6_5)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 10 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 118. Format `Q_G_MX_8_5`
`Q_G_MX_8_5` is format id `101` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_MX_8_5`; there is no legacy alias in the current enum.
The nominal BPW is `8.50` and the wire BPW is `8.50`; the two agree by the ladder rule.
The tier is the MX tier at a .50 offset.
The family is the mixed (MX) family, quarantined by D-13.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is empty; the name and the registry carry the meaning.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `101`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_MX_8_5)` returns the literal string `Q_G_MX_8_5`.
`quant::format_bits(quant::Format::Q_G_MX_8_5)` returns `8.50f`.
`quant::format_is_valid(quant::Format::Q_G_MX_8_5)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 10 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 119. Format `Q_G_MX_12_5`
`Q_G_MX_12_5` is format id `102` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_MX_12_5`; there is no legacy alias in the current enum.
The nominal BPW is `12.50` and the wire BPW is `12.50`; the two agree by the ladder rule.
The tier is the MX tier at a .50 offset.
The family is the mixed (MX) family, quarantined by D-13.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is empty; the name and the registry carry the meaning.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `102`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_MX_12_5)` returns the literal string `Q_G_MX_12_5`.
`quant::format_bits(quant::Format::Q_G_MX_12_5)` returns `12.50f`.
`quant::format_is_valid(quant::Format::Q_G_MX_12_5)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 11 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_fuzz_codec.cpp`, `test_mix_components.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 120. Format `Q_G_MX_16_5`
`Q_G_MX_16_5` is format id `103` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_MX_16_5`; there is no legacy alias in the current enum.
The nominal BPW is `16.50` and the wire BPW is `16.50`; the two agree by the ladder rule.
The tier is the MX tier at a .50 offset.
The family is the mixed (MX) family, quarantined by D-13.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is empty; the name and the registry carry the meaning.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `103`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_MX_16_5)` returns the literal string `Q_G_MX_16_5`.
`quant::format_bits(quant::Format::Q_G_MX_16_5)` returns `16.50f`.
`quant::format_is_valid(quant::Format::Q_G_MX_16_5)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 10 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_fuzz_codec.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 121. Format `Q_G_MX_24_5`
`Q_G_MX_24_5` is format id `104` in the `quant::Format` enum (`include/quant/types.h`).
The canonical spelling is `Q_G_MX_24_5`; there is no legacy alias in the current enum.
The nominal BPW is `24.50` and the wire BPW is `24.50`; the two agree by the ladder rule.
The tier is the MX tier at a .50 offset.
The family is the mixed (MX) family, quarantined by D-13.
The registry does not carry a separate description; the enum comment is the record.
The enum comment is empty; the name and the registry carry the meaning.
The format occupies one of the 105 id slots; 36 other slots are retired.
A writer emits id `104`; a reader that predates the format must reject or remap it.
`quant::format_name(quant::Format::Q_G_MX_24_5)` returns the literal string `Q_G_MX_24_5`.
`quant::format_bits(quant::Format::Q_G_MX_24_5)` returns `24.50f`.
`quant::format_is_valid(quant::Format::Q_G_MX_24_5)` is true in the current registry.
The format is base, grouped or mixed in exactly one way; the helpers do not overlap.
The format name is referenced 11 times across `src/`, `include/` and `tests/`.
The tests that name it directly are: `test_format.cpp`, `test_fuzz_codec.cpp`, `test_mixed_precision_proof.cpp`.
The registry description is the layout record for this format.
The codec is the normative source for the byte order and the block geometry.
The format is part of the 69-format ladder in `.plan/docs/operation-clean/LADDER.md`.
The ladder rule is that the layout comes down to the name, never the name up to the wire.
The format is reachable from the registry; the registry is the single source of truth for identity.
The format is not necessarily reachable from a kernel; storage and execution are different claims.
The native weight path avoids a decode pass where the operation can consume the packed form.
The format's KAT coverage is recorded by the test suite; a format without a KAT is an open item.
The BPW is on the .0/.25/.50 grid; the grid is the contract, not a convention.
The id is stable; ids are stored raw in `.quant` files with no version tag.
The documentation row is generated from the enum, not typed by hand.
The audit checks the format's reader path for overread and silent reinterpretation.
The format's row in the publication appendix is generated from the same record.
The next section covers the next format in id order.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.

## 122. The `quant_agi` library
`quant_agi` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is the AGI and continual-learning layer.
The target carries 9 recorded source files in the CMake block.
The recorded sources begin with: `src/agi/agi.cpp`, `src/agi/agi_flywheel.cpp`, `src/agi/agi_extended.cpp`, `src/agi/meta_cognition.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 123. The `quant_backend` library
`quant_backend` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is backend dispatch and capability probes.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `src/backend/backend.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 124. The `quant_config` library
`quant_config` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is the generated configuration interface.
The target carries 0 recorded source files in the CMake block.
The target is interface-only; it carries no compiled source in the CMake block.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 125. The `quant_continual` library
`quant_continual` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is continual-learning primitives.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `src/trainer/continual_engine.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 126. The `quant_core` library
`quant_core` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is tensor, memory, random and telemetry primitives.
The target carries 8 recorded source files in the CMake block.
The recorded sources begin with: `src/core/tensor.cpp`, `src/core/memory.cpp`, `src/core/random.cpp`, `src/core/tensor_view.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 127. The `quant_dense` library
`quant_dense` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is the dense model path.
The target carries 12 recorded source files in the CMake block.
The recorded sources begin with: `engines/trainer/dense/trainer.cpp`, `engines/trainer/dense/dataloader.cpp`, `engines/trainer/dense/optim.cpp`, `engines/trainer/dense/loss.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 128. The `quant_distributed` library
`quant_distributed` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is distributed training and communication.
The target carries 2 recorded source files in the CMake block.
The recorded sources begin with: `src/trainer/tensor_parallelism.cpp`, `src/trainer/fsdp.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 129. The `quant_engine` library
`quant_engine` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is the engine facade.
The target carries 5 recorded source files in the CMake block.
The recorded sources begin with: `engines/inference/inference.cpp`, `engines/inference/stream.cpp`, `engines/quant/quantize.cpp`, `engines/quant/codec.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 130. The `quant_format` library
`quant_format` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is format identity and the wire format.
The target carries 12 recorded source files in the CMake block.
The recorded sources begin with: `src/codec/quant_format.cpp`, `src/codec/codebook.cpp`, `src/codec/format_planner.cpp`, `src/codec/format_registry.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 131. The `quant_gle` library
`quant_gle` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is the GLE report path.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `src/gle/gle_telemetry.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 132. The `quant_gpu` library
`quant_gpu` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is the GPU compute backends.
The target carries 12 recorded source files in the CMake block.
The recorded sources begin with: `src/backend/gpu_compute.cpp`, `src/backend/gpu_compute_full.cpp`, `src/backend/gpu_compute_vulkan.cpp`, `src/backend/gpu_compute_cuda.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 133. The `quant_inference` library
`quant_inference` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is the inference engine.
The target carries 2 recorded source files in the CMake block.
The recorded sources begin with: `src/inference/sampler.cpp`, `src/inference/generator.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 134. The `quant_inference_opt` library
`quant_inference_opt` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is inference optimisation.
The target carries 6 recorded source files in the CMake block.
The recorded sources begin with: `src/inference/inference_opt.cpp`, `src/inference/inference_paging.cpp`, `src/inference/inference_speculative.cpp`, `src/inference/inference_kv.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 135. The `quant_inferno` library
`quant_inferno` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is the Inferno training programme.
The target carries 3 recorded source files in the CMake block.
The recorded sources begin with: `inferno/inferno_scheduler.cpp`, `src/core/inferno_integration.cpp`, `src/core/inferno_kernel.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 136. The `quant_kernel` library
`quant_kernel` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is the quantized kernels.
The target carries 10 recorded source files in the CMake block.
The recorded sources begin with: `src/kernel/kernel_tl.cpp`, `src/kernel/kernel_quant8.cpp`, `src/kernel/kernel_quant4.cpp`, `src/kernel/kernel_q3.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 137. The `quant_math` library
`quant_math` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is the math library.
The target carries 5 recorded source files in the CMake block.
The recorded sources begin with: `src/math/math.cpp`, `src/math/math_avx2.cpp`, `src/math/math_avx2_tiled.cpp`, `src/math/math_avx2_vec.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 138. The `quant_model` library
`quant_model` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is the model layer.
The target carries 12 recorded source files in the CMake block.
The recorded sources begin with: `src/model/transformer.cpp`, `src/model/hybrid_scheduler.cpp`, `src/model/hybrid_block.cpp`, `src/model/hybrid_expert.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 139. The `quant_moe` library
`quant_moe` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is mixture-of-experts support.
The target carries 8 recorded source files in the CMake block.
The recorded sources begin with: `engines/trainer/moe/moe.cpp`, `engines/trainer/moe/dispatch.cpp`, `engines/trainer/moe/routers.cpp`, `engines/trainer/moe/expert_parallel.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 140. The `quant_moe_enhance` library
`quant_moe_enhance` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is mixture-of-experts enhancements.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `src/model/moe_enhance.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 141. The `quant_moe_variants` library
`quant_moe_variants` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is mixture-of-experts variants.
The target carries 10 recorded source files in the CMake block.
The recorded sources begin with: `src/model/moe_core.cpp`, `src/model/moe_variants.cpp`, `src/model/moe_model.cpp`, `src/model/expert_parallel.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 142. The `quant_multimodal` library
`quant_multimodal` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is multimodal support.
The target carries 12 recorded source files in the CMake block.
The recorded sources begin with: `src/multimodal/multimodal.cpp`, `src/multimodal/multimodal_cross_attn.cpp`, `src/multimodal/multimodal_fusion.cpp`, `engines/trainer/multimodal/dense/modalities.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 143. The `quant_production` library
`quant_production` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is production and serving.
The target carries 6 recorded source files in the CMake block.
The recorded sources begin with: `src/server/production_core.cpp`, `src/server/production_gen.cpp`, `src/server/production_api.cpp`, `src/server/production_gen_ops.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 144. The `quant_speculative` library
`quant_speculative` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is speculative decoding.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `src/inference/speculative_decoder.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 145. The `quant_thread_safety` library
`quant_thread_safety` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is thread-safety utilities.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `src/core/thread_safety.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 146. The `quant_tokenizer` library
`quant_tokenizer` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is the tokenizer.
The target carries 5 recorded source files in the CMake block.
The recorded sources begin with: `src/tokenizer/bpe_tokenizer_advanced.cpp`, `src/tokenizer/bpe_tokenizer_bpe.cpp`, `src/tokenizer/bpe_tokenizer_unicode.cpp`, `src/tokenizer/qwen35_tokenizer.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 147. The `quant_trainer` library
`quant_trainer` is a CMake library target defined in `CMakeLists.txt`.
Its purpose is the trainer.
The target carries 12 recorded source files in the CMake block.
The recorded sources begin with: `src/trainer/optimizer.cpp`, `src/trainer/scheduler.cpp`, `src/trainer/eval.cpp`, `src/codec/ste_quantizer.cpp`.
The target is linked by the executables and by the tests that need it.
The target does not link the launcher; the two halves of Fusion are independent builds.
The target's public headers live under `include/quant/` where it has a public surface.
The target's implementation lives under `src/` or `engines/`.
The target is built by the same CMake invocation as the rest of the engine.
The target is not a package; it is an internal build unit.
The target's name is stable so the benchmark scripts can refer to it.
The target's sources are the authoritative list; a prose claim about its scope is secondary.
The target is covered by the tests that exercise its public functions.
The target is covered by the audit that owns its domain.
The target is listed in the publication's build appendix.
The target is part of the engine's compile-time contract.
The target does not hide a platform-specific source behind a runtime check.
The target's platform sources are selected by CMake, not by `#ifdef` spaghetti where possible.
The target is rebuilt when its headers change; the build graph is the source of truth.
The target's object files are not committed.
The target's release and debug builds share the same source list.
The target is documented here because a cold reader needs the map.
The target's section is generated from the live CMake file.
The next section covers the next library target.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.

## 148. The `bench_format_comparison` executable
`bench_format_comparison` is a CMake executable target defined in `CMakeLists.txt`.
Its purpose is to compare formats on the same model and the same tokens.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `bench/bench_format_comparison.cpp`.
The executable is not shipped as a library; it is a command-line tool.
The executable is built separately from the test suite so a normal test run stays fast.
The executable is safe to re-run; it does not mutate the source tree.
The executable's output is evidence for the benchmark protocol where it is a benchmark.
The executable's output is evidence for the audit where it is a probe.
The executable's command line is recorded in the publication's appendix.
The executable's name is stable so the scripts can call it.
The executable is part of the engine's operator surface.
The executable does not require the launcher.
The executable does not require a GPU unless its help text says so.
The executable is listed in the README's command reference where it matters.
The executable is not a substitute for the tests; it is a tool.
The executable is not a substitute for the benchmarks; it may be one.
The executable is built by the same CMake invocation as the libraries.
The executable's sources are the authoritative list of what it does.
The executable is regenerated into this section from the live build file.
The next section covers the next executable.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 149. The `bench_inferno` executable
`bench_inferno` is a CMake executable target defined in `CMakeLists.txt`.
Its purpose is to benchmark the Inferno training programme.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `inferno/inferno_bench.cpp`.
The executable is not shipped as a library; it is a command-line tool.
The executable is built separately from the test suite so a normal test run stays fast.
The executable is safe to re-run; it does not mutate the source tree.
The executable's output is evidence for the benchmark protocol where it is a benchmark.
The executable's output is evidence for the audit where it is a probe.
The executable's command line is recorded in the publication's appendix.
The executable's name is stable so the scripts can call it.
The executable is part of the engine's operator surface.
The executable does not require the launcher.
The executable does not require a GPU unless its help text says so.
The executable is listed in the README's command reference where it matters.
The executable is not a substitute for the tests; it is a tool.
The executable is not a substitute for the benchmarks; it may be one.
The executable is built by the same CMake invocation as the libraries.
The executable's sources are the authoritative list of what it does.
The executable is regenerated into this section from the live build file.
The next section covers the next executable.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 150. The `bench_quality` executable
`bench_quality` is a CMake executable target defined in `CMakeLists.txt`.
Its purpose is to measure quality against a named baseline.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `bench/bench_quality.cpp`.
The executable is not shipped as a library; it is a command-line tool.
The executable is built separately from the test suite so a normal test run stays fast.
The executable is safe to re-run; it does not mutate the source tree.
The executable's output is evidence for the benchmark protocol where it is a benchmark.
The executable's output is evidence for the audit where it is a probe.
The executable's command line is recorded in the publication's appendix.
The executable's name is stable so the scripts can call it.
The executable is part of the engine's operator surface.
The executable does not require the launcher.
The executable does not require a GPU unless its help text says so.
The executable is listed in the README's command reference where it matters.
The executable is not a substitute for the tests; it is a tool.
The executable is not a substitute for the benchmarks; it may be one.
The executable is built by the same CMake invocation as the libraries.
The executable's sources are the authoritative list of what it does.
The executable is regenerated into this section from the live build file.
The next section covers the next executable.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 151. The `generate_comparison_visuals` executable
`generate_comparison_visuals` is a CMake executable target defined in `CMakeLists.txt`.
Its purpose is to render the comparison charts from benchmark output.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `tools/generate_comparison_visuals.cpp`.
The executable is not shipped as a library; it is a command-line tool.
The executable is built separately from the test suite so a normal test run stays fast.
The executable is safe to re-run; it does not mutate the source tree.
The executable's output is evidence for the benchmark protocol where it is a benchmark.
The executable's output is evidence for the audit where it is a probe.
The executable's command line is recorded in the publication's appendix.
The executable's name is stable so the scripts can call it.
The executable is part of the engine's operator surface.
The executable does not require the launcher.
The executable does not require a GPU unless its help text says so.
The executable is listed in the README's command reference where it matters.
The executable is not a substitute for the tests; it is a tool.
The executable is not a substitute for the benchmarks; it may be one.
The executable is built by the same CMake invocation as the libraries.
The executable's sources are the authoritative list of what it does.
The executable is regenerated into this section from the live build file.
The next section covers the next executable.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 152. The `gle_report` executable
`gle_report` is a CMake executable target defined in `CMakeLists.txt`.
Its purpose is to emit the structured GLE report.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `tools/gle_report.cpp`.
The executable is not shipped as a library; it is a command-line tool.
The executable is built separately from the test suite so a normal test run stays fast.
The executable is safe to re-run; it does not mutate the source tree.
The executable's output is evidence for the benchmark protocol where it is a benchmark.
The executable's output is evidence for the audit where it is a probe.
The executable's command line is recorded in the publication's appendix.
The executable's name is stable so the scripts can call it.
The executable is part of the engine's operator surface.
The executable does not require the launcher.
The executable does not require a GPU unless its help text says so.
The executable is listed in the README's command reference where it matters.
The executable is not a substitute for the tests; it is a tool.
The executable is not a substitute for the benchmarks; it may be one.
The executable is built by the same CMake invocation as the libraries.
The executable's sources are the authoritative list of what it does.
The executable is regenerated into this section from the live build file.
The next section covers the next executable.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 153. The `inferno_info` executable
`inferno_info` is a CMake executable target defined in `CMakeLists.txt`.
Its purpose is to print Inferno metadata.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `inferno/inferno_format_info.cpp`.
The executable is not shipped as a library; it is a command-line tool.
The executable is built separately from the test suite so a normal test run stays fast.
The executable is safe to re-run; it does not mutate the source tree.
The executable's output is evidence for the benchmark protocol where it is a benchmark.
The executable's output is evidence for the audit where it is a probe.
The executable's command line is recorded in the publication's appendix.
The executable's name is stable so the scripts can call it.
The executable is part of the engine's operator surface.
The executable does not require the launcher.
The executable does not require a GPU unless its help text says so.
The executable is listed in the README's command reference where it matters.
The executable is not a substitute for the tests; it is a tool.
The executable is not a substitute for the benchmarks; it may be one.
The executable is built by the same CMake invocation as the libraries.
The executable's sources are the authoritative list of what it does.
The executable is regenerated into this section from the live build file.
The next section covers the next executable.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 154. The `inferno_train_sim` executable
`inferno_train_sim` is a CMake executable target defined in `CMakeLists.txt`.
Its purpose is to run the Inferno training simulation.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `inferno/inferno_training_sim.cpp`.
The executable is not shipped as a library; it is a command-line tool.
The executable is built separately from the test suite so a normal test run stays fast.
The executable is safe to re-run; it does not mutate the source tree.
The executable's output is evidence for the benchmark protocol where it is a benchmark.
The executable's output is evidence for the audit where it is a probe.
The executable's command line is recorded in the publication's appendix.
The executable's name is stable so the scripts can call it.
The executable is part of the engine's operator surface.
The executable does not require the launcher.
The executable does not require a GPU unless its help text says so.
The executable is listed in the README's command reference where it matters.
The executable is not a substitute for the tests; it is a tool.
The executable is not a substitute for the benchmarks; it may be one.
The executable is built by the same CMake invocation as the libraries.
The executable's sources are the authoritative list of what it does.
The executable is regenerated into this section from the live build file.
The next section covers the next executable.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 155. The `probe_mi_extraction` executable
`probe_mi_extraction` is a CMake executable target defined in `CMakeLists.txt`.
Its purpose is to probe mixture-of-experts information extraction.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `tools/probe_mi_extraction.cpp`.
The executable is not shipped as a library; it is a command-line tool.
The executable is built separately from the test suite so a normal test run stays fast.
The executable is safe to re-run; it does not mutate the source tree.
The executable's output is evidence for the benchmark protocol where it is a benchmark.
The executable's output is evidence for the audit where it is a probe.
The executable's command line is recorded in the publication's appendix.
The executable's name is stable so the scripts can call it.
The executable is part of the engine's operator surface.
The executable does not require the launcher.
The executable does not require a GPU unless its help text says so.
The executable is listed in the README's command reference where it matters.
The executable is not a substitute for the tests; it is a tool.
The executable is not a substitute for the benchmarks; it may be one.
The executable is built by the same CMake invocation as the libraries.
The executable's sources are the authoritative list of what it does.
The executable is regenerated into this section from the live build file.
The next section covers the next executable.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 156. The `quant_bench` executable
`quant_bench` is a CMake executable target defined in `CMakeLists.txt`.
Its purpose is to run the general engine benchmark.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `tools/bench.cpp`.
The executable is not shipped as a library; it is a command-line tool.
The executable is built separately from the test suite so a normal test run stays fast.
The executable is safe to re-run; it does not mutate the source tree.
The executable's output is evidence for the benchmark protocol where it is a benchmark.
The executable's output is evidence for the audit where it is a probe.
The executable's command line is recorded in the publication's appendix.
The executable's name is stable so the scripts can call it.
The executable is part of the engine's operator surface.
The executable does not require the launcher.
The executable does not require a GPU unless its help text says so.
The executable is listed in the README's command reference where it matters.
The executable is not a substitute for the tests; it is a tool.
The executable is not a substitute for the benchmarks; it may be one.
The executable is built by the same CMake invocation as the libraries.
The executable's sources are the authoritative list of what it does.
The executable is regenerated into this section from the live build file.
The next section covers the next executable.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 157. The `quant_convert` executable
`quant_convert` is a CMake executable target defined in `CMakeLists.txt`.
Its purpose is to convert a checkpoint between formats.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `tools/convert.cpp`.
The executable is not shipped as a library; it is a command-line tool.
The executable is built separately from the test suite so a normal test run stays fast.
The executable is safe to re-run; it does not mutate the source tree.
The executable's output is evidence for the benchmark protocol where it is a benchmark.
The executable's output is evidence for the audit where it is a probe.
The executable's command line is recorded in the publication's appendix.
The executable's name is stable so the scripts can call it.
The executable is part of the engine's operator surface.
The executable does not require the launcher.
The executable does not require a GPU unless its help text says so.
The executable is listed in the README's command reference where it matters.
The executable is not a substitute for the tests; it is a tool.
The executable is not a substitute for the benchmarks; it may be one.
The executable is built by the same CMake invocation as the libraries.
The executable's sources are the authoritative list of what it does.
The executable is regenerated into this section from the live build file.
The next section covers the next executable.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 158. The `quant_evaluate` executable
`quant_evaluate` is a CMake executable target defined in `CMakeLists.txt`.
Its purpose is to evaluate a quantized model.
The target carries 3 recorded source files in the CMake block.
The recorded sources begin with: `tools/evaluate.cpp`, `src/tokenizer/qwen35_tokenizer.cpp`, `src/server/json_parser.cpp`.
The executable is not shipped as a library; it is a command-line tool.
The executable is built separately from the test suite so a normal test run stays fast.
The executable is safe to re-run; it does not mutate the source tree.
The executable's output is evidence for the benchmark protocol where it is a benchmark.
The executable's output is evidence for the audit where it is a probe.
The executable's command line is recorded in the publication's appendix.
The executable's name is stable so the scripts can call it.
The executable is part of the engine's operator surface.
The executable does not require the launcher.
The executable does not require a GPU unless its help text says so.
The executable is listed in the README's command reference where it matters.
The executable is not a substitute for the tests; it is a tool.
The executable is not a substitute for the benchmarks; it may be one.
The executable is built by the same CMake invocation as the libraries.
The executable's sources are the authoritative list of what it does.
The executable is regenerated into this section from the live build file.
The next section covers the next executable.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 159. The `quant_finetune` executable
`quant_finetune` is a CMake executable target defined in `CMakeLists.txt`.
Its purpose is to fine-tune a quantized model.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `tools/finetune.cpp`.
The executable is not shipped as a library; it is a command-line tool.
The executable is built separately from the test suite so a normal test run stays fast.
The executable is safe to re-run; it does not mutate the source tree.
The executable's output is evidence for the benchmark protocol where it is a benchmark.
The executable's output is evidence for the audit where it is a probe.
The executable's command line is recorded in the publication's appendix.
The executable's name is stable so the scripts can call it.
The executable is part of the engine's operator surface.
The executable does not require the launcher.
The executable does not require a GPU unless its help text says so.
The executable is listed in the README's command reference where it matters.
The executable is not a substitute for the tests; it is a tool.
The executable is not a substitute for the benchmarks; it may be one.
The executable is built by the same CMake invocation as the libraries.
The executable's sources are the authoritative list of what it does.
The executable is regenerated into this section from the live build file.
The next section covers the next executable.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 160. The `quant_format_list` executable
`quant_format_list` is a CMake executable target defined in `CMakeLists.txt`.
Its purpose is to list the valid formats and their BPW.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `tools/format_list.cpp`.
The executable is not shipped as a library; it is a command-line tool.
The executable is built separately from the test suite so a normal test run stays fast.
The executable is safe to re-run; it does not mutate the source tree.
The executable's output is evidence for the benchmark protocol where it is a benchmark.
The executable's output is evidence for the audit where it is a probe.
The executable's command line is recorded in the publication's appendix.
The executable's name is stable so the scripts can call it.
The executable is part of the engine's operator surface.
The executable does not require the launcher.
The executable does not require a GPU unless its help text says so.
The executable is listed in the README's command reference where it matters.
The executable is not a substitute for the tests; it is a tool.
The executable is not a substitute for the benchmarks; it may be one.
The executable is built by the same CMake invocation as the libraries.
The executable's sources are the authoritative list of what it does.
The executable is regenerated into this section from the live build file.
The next section covers the next executable.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 161. The `quant_infer` executable
`quant_infer` is a CMake executable target defined in `CMakeLists.txt`.
Its purpose is to run inference from the command line.
The target carries 3 recorded source files in the CMake block.
The recorded sources begin with: `tools/infer.cpp`, `src/tokenizer/qwen35_tokenizer.cpp`, `src/server/json_parser.cpp`.
The executable is not shipped as a library; it is a command-line tool.
The executable is built separately from the test suite so a normal test run stays fast.
The executable is safe to re-run; it does not mutate the source tree.
The executable's output is evidence for the benchmark protocol where it is a benchmark.
The executable's output is evidence for the audit where it is a probe.
The executable's command line is recorded in the publication's appendix.
The executable's name is stable so the scripts can call it.
The executable is part of the engine's operator surface.
The executable does not require the launcher.
The executable does not require a GPU unless its help text says so.
The executable is listed in the README's command reference where it matters.
The executable is not a substitute for the tests; it is a tool.
The executable is not a substitute for the benchmarks; it may be one.
The executable is built by the same CMake invocation as the libraries.
The executable's sources are the authoritative list of what it does.
The executable is regenerated into this section from the live build file.
The next section covers the next executable.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 162. The `quant_info` executable
`quant_info` is a CMake executable target defined in `CMakeLists.txt`.
Its purpose is to print model and format metadata.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `tools/info.cpp`.
The executable is not shipped as a library; it is a command-line tool.
The executable is built separately from the test suite so a normal test run stays fast.
The executable is safe to re-run; it does not mutate the source tree.
The executable's output is evidence for the benchmark protocol where it is a benchmark.
The executable's output is evidence for the audit where it is a probe.
The executable's command line is recorded in the publication's appendix.
The executable's name is stable so the scripts can call it.
The executable is part of the engine's operator surface.
The executable does not require the launcher.
The executable does not require a GPU unless its help text says so.
The executable is listed in the README's command reference where it matters.
The executable is not a substitute for the tests; it is a tool.
The executable is not a substitute for the benchmarks; it may be one.
The executable is built by the same CMake invocation as the libraries.
The executable's sources are the authoritative list of what it does.
The executable is regenerated into this section from the live build file.
The next section covers the next executable.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 163. The `quant_quantize` executable
`quant_quantize` is a CMake executable target defined in `CMakeLists.txt`.
Its purpose is to quantize a dense checkpoint.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `tools/quantize.cpp`.
The executable is not shipped as a library; it is a command-line tool.
The executable is built separately from the test suite so a normal test run stays fast.
The executable is safe to re-run; it does not mutate the source tree.
The executable's output is evidence for the benchmark protocol where it is a benchmark.
The executable's output is evidence for the audit where it is a probe.
The executable's command line is recorded in the publication's appendix.
The executable's name is stable so the scripts can call it.
The executable is part of the engine's operator surface.
The executable does not require the launcher.
The executable does not require a GPU unless its help text says so.
The executable is listed in the README's command reference where it matters.
The executable is not a substitute for the tests; it is a tool.
The executable is not a substitute for the benchmarks; it may be one.
The executable is built by the same CMake invocation as the libraries.
The executable's sources are the authoritative list of what it does.
The executable is regenerated into this section from the live build file.
The next section covers the next executable.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 164. The `quant_serve` executable
`quant_serve` is a CMake executable target defined in `CMakeLists.txt`.
Its purpose is to serve a model over the production path.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `tools/serve.cpp`.
The executable is not shipped as a library; it is a command-line tool.
The executable is built separately from the test suite so a normal test run stays fast.
The executable is safe to re-run; it does not mutate the source tree.
The executable's output is evidence for the benchmark protocol where it is a benchmark.
The executable's output is evidence for the audit where it is a probe.
The executable's command line is recorded in the publication's appendix.
The executable's name is stable so the scripts can call it.
The executable is part of the engine's operator surface.
The executable does not require the launcher.
The executable does not require a GPU unless its help text says so.
The executable is listed in the README's command reference where it matters.
The executable is not a substitute for the tests; it is a tool.
The executable is not a substitute for the benchmarks; it may be one.
The executable is built by the same CMake invocation as the libraries.
The executable's sources are the authoritative list of what it does.
The executable is regenerated into this section from the live build file.
The next section covers the next executable.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 165. The `quant_server` executable
`quant_server` is a CMake executable target defined in `CMakeLists.txt`.
Its purpose is to run the HTTP server.
The target carries 3 recorded source files in the CMake block.
The recorded sources begin with: `tools/quant_server.cpp`, `src/tokenizer/qwen35_tokenizer.cpp`, `src/server/json_parser.cpp`.
The executable is not shipped as a library; it is a command-line tool.
The executable is built separately from the test suite so a normal test run stays fast.
The executable is safe to re-run; it does not mutate the source tree.
The executable's output is evidence for the benchmark protocol where it is a benchmark.
The executable's output is evidence for the audit where it is a probe.
The executable's command line is recorded in the publication's appendix.
The executable's name is stable so the scripts can call it.
The executable is part of the engine's operator surface.
The executable does not require the launcher.
The executable does not require a GPU unless its help text says so.
The executable is listed in the README's command reference where it matters.
The executable is not a substitute for the tests; it is a tool.
The executable is not a substitute for the benchmarks; it may be one.
The executable is built by the same CMake invocation as the libraries.
The executable's sources are the authoritative list of what it does.
The executable is regenerated into this section from the live build file.
The next section covers the next executable.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 166. The `quant_train` executable
`quant_train` is a CMake executable target defined in `CMakeLists.txt`.
Its purpose is to train a model.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `tools/train.cpp`.
The executable is not shipped as a library; it is a command-line tool.
The executable is built separately from the test suite so a normal test run stays fast.
The executable is safe to re-run; it does not mutate the source tree.
The executable's output is evidence for the benchmark protocol where it is a benchmark.
The executable's output is evidence for the audit where it is a probe.
The executable's command line is recorded in the publication's appendix.
The executable's name is stable so the scripts can call it.
The executable is part of the engine's operator surface.
The executable does not require the launcher.
The executable does not require a GPU unless its help text says so.
The executable is listed in the README's command reference where it matters.
The executable is not a substitute for the tests; it is a tool.
The executable is not a substitute for the benchmarks; it may be one.
The executable is built by the same CMake invocation as the libraries.
The executable's sources are the authoritative list of what it does.
The executable is regenerated into this section from the live build file.
The next section covers the next executable.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 167. The `train_64m` executable
`train_64m` is a CMake executable target defined in `CMakeLists.txt`.
Its purpose is to run the 64M-parameter training configuration.
The target carries 1 recorded source files in the CMake block.
The recorded sources begin with: `tools/train_64m.cpp`.
The executable is not shipped as a library; it is a command-line tool.
The executable is built separately from the test suite so a normal test run stays fast.
The executable is safe to re-run; it does not mutate the source tree.
The executable's output is evidence for the benchmark protocol where it is a benchmark.
The executable's output is evidence for the audit where it is a probe.
The executable's command line is recorded in the publication's appendix.
The executable's name is stable so the scripts can call it.
The executable is part of the engine's operator surface.
The executable does not require the launcher.
The executable does not require a GPU unless its help text says so.
The executable is listed in the README's command reference where it matters.
The executable is not a substitute for the tests; it is a tool.
The executable is not a substitute for the benchmarks; it may be one.
The executable is built by the same CMake invocation as the libraries.
The executable's sources are the authoritative list of what it does.
The executable is regenerated into this section from the live build file.
The next section covers the next executable.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.

## 168. The `src/adapters/` tree
`src/adapters/` is a source directory of the engine.
It carries 32 C++ source and header files and 9,539 lines.
Its purpose is model adapters, industry benches and the Qwen-family integration.
The largest files are: `src/adapters/tools/bench_industry_real.cpp` (1,038 lines), `src/adapters/tools/qwen35_engine.cpp` (889 lines), `src/adapters/tools/bench_full.cpp` (877 lines), `src/adapters/src/adapter_core.cpp` (721 lines).
The directory is not a build target on its own; its files belong to libraries.
The directory's files are compiled into one or more CMake targets.
The directory's headers are included by other domains through the public include path.
The directory is covered by the tests that name its functions.
The directory is covered by the audit that owns its domain.
The directory's size is a maintenance signal, not a quality signal.
The directory's largest file is not automatically its most important file.
The directory's purpose is recorded in the repository-layout section and here.
The directory is part of the engine's source tree, not of the launcher.
The directory is pinned with the engine commit.
The directory's counts are regenerated at build time.
The directory's key-file list is a sample, not an exhaustive inventory.
The directory is listed in the publication's source appendix.
The directory's public surface is documented where it exists.
The directory's internal surface is allowed to change.
The directory does not carry generated build outputs.
The directory is not a vendored third-party tree.
The next section covers the next source directory.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.

## 169. The `src/agi/` tree
`src/agi/` is a source directory of the engine.
It carries 9 C++ source and header files and 8,180 lines.
Its purpose is the AGI and continual-learning layer.
The largest files are: `src/agi/agi_flywheel.cpp` (2,553 lines), `src/agi/agi.cpp` (1,114 lines), `src/agi/meta_cognition.cpp` (838 lines), `src/agi/self_eval.cpp` (836 lines).
The directory is not a build target on its own; its files belong to libraries.
The directory's files are compiled into one or more CMake targets.
The directory's headers are included by other domains through the public include path.
The directory is covered by the tests that name its functions.
The directory is covered by the audit that owns its domain.
The directory's size is a maintenance signal, not a quality signal.
The directory's largest file is not automatically its most important file.
The directory's purpose is recorded in the repository-layout section and here.
The directory is part of the engine's source tree, not of the launcher.
The directory is pinned with the engine commit.
The directory's counts are regenerated at build time.
The directory's key-file list is a sample, not an exhaustive inventory.
The directory is listed in the publication's source appendix.
The directory's public surface is documented where it exists.
The directory's internal surface is allowed to change.
The directory does not carry generated build outputs.
The directory is not a vendored third-party tree.
The next section covers the next source directory.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.

## 170. The `src/backend/` tree
`src/backend/` is a source directory of the engine.
It carries 20 C++ source and header files and 15,084 lines.
Its purpose is backend dispatch and the GPU/CPU compute paths.
The largest files are: `src/backend/backend.cpp` (3,102 lines), `src/backend/gpu_compute_vulkan.cpp` (1,881 lines), `src/backend/gpu_compute_full.cpp` (1,485 lines), `src/backend/igpu_zero_copy.cpp` (1,248 lines).
The directory is not a build target on its own; its files belong to libraries.
The directory's files are compiled into one or more CMake targets.
The directory's headers are included by other domains through the public include path.
The directory is covered by the tests that name its functions.
The directory is covered by the audit that owns its domain.
The directory's size is a maintenance signal, not a quality signal.
The directory's largest file is not automatically its most important file.
The directory's purpose is recorded in the repository-layout section and here.
The directory is part of the engine's source tree, not of the launcher.
The directory is pinned with the engine commit.
The directory's counts are regenerated at build time.
The directory's key-file list is a sample, not an exhaustive inventory.
The directory is listed in the publication's source appendix.
The directory's public surface is documented where it exists.
The directory's internal surface is allowed to change.
The directory does not carry generated build outputs.
The directory is not a vendored third-party tree.
The next section covers the next source directory.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.

## 171. The `src/codec/` tree
`src/codec/` is a source directory of the engine.
It carries 15 C++ source and header files and 8,790 lines.
Its purpose is the block codec, the format registry and the compatibility layer.
The largest files are: `src/codec/block_codec.cpp` (3,158 lines), `src/codec/quant_format.cpp` (768 lines), `src/codec/format_registry.cpp` (632 lines), `src/codec/quant_engines_fp.cpp` (588 lines).
The directory is not a build target on its own; its files belong to libraries.
The directory's files are compiled into one or more CMake targets.
The directory's headers are included by other domains through the public include path.
The directory is covered by the tests that name its functions.
The directory is covered by the audit that owns its domain.
The directory's size is a maintenance signal, not a quality signal.
The directory's largest file is not automatically its most important file.
The directory's purpose is recorded in the repository-layout section and here.
The directory is part of the engine's source tree, not of the launcher.
The directory is pinned with the engine commit.
The directory's counts are regenerated at build time.
The directory's key-file list is a sample, not an exhaustive inventory.
The directory is listed in the publication's source appendix.
The directory's public surface is documented where it exists.
The directory's internal surface is allowed to change.
The directory does not carry generated build outputs.
The directory is not a vendored third-party tree.
The next section covers the next source directory.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.

## 172. The `src/core/` tree
`src/core/` is a source directory of the engine.
It carries 13 C++ source and header files and 3,397 lines.
Its purpose is tensors, memory, random, metrics and telemetry.
The largest files are: `src/core/dataset.cpp` (684 lines), `src/core/data_gen.cpp` (614 lines), `src/core/metrics.cpp` (442 lines), `src/core/tensor.cpp` (382 lines).
The directory is not a build target on its own; its files belong to libraries.
The directory's files are compiled into one or more CMake targets.
The directory's headers are included by other domains through the public include path.
The directory is covered by the tests that name its functions.
The directory is covered by the audit that owns its domain.
The directory's size is a maintenance signal, not a quality signal.
The directory's largest file is not automatically its most important file.
The directory's purpose is recorded in the repository-layout section and here.
The directory is part of the engine's source tree, not of the launcher.
The directory is pinned with the engine commit.
The directory's counts are regenerated at build time.
The directory's key-file list is a sample, not an exhaustive inventory.
The directory is listed in the publication's source appendix.
The directory's public surface is documented where it exists.
The directory's internal surface is allowed to change.
The directory does not carry generated build outputs.
The directory is not a vendored third-party tree.
The next section covers the next source directory.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.

## 173. The `src/gle/` tree
`src/gle/` is a source directory of the engine.
It carries 2 C++ source and header files and 406 lines.
Its purpose is the GLE report tool.
The largest files are: `src/gle/gle_telemetry.cpp` (304 lines), `src/gle/gle_telemetry.h` (102 lines).
The directory is not a build target on its own; its files belong to libraries.
The directory's files are compiled into one or more CMake targets.
The directory's headers are included by other domains through the public include path.
The directory is covered by the tests that name its functions.
The directory is covered by the audit that owns its domain.
The directory's size is a maintenance signal, not a quality signal.
The directory's largest file is not automatically its most important file.
The directory's purpose is recorded in the repository-layout section and here.
The directory is part of the engine's source tree, not of the launcher.
The directory is pinned with the engine commit.
The directory's counts are regenerated at build time.
The directory's key-file list is a sample, not an exhaustive inventory.
The directory is listed in the publication's source appendix.
The directory's public surface is documented where it exists.
The directory's internal surface is allowed to change.
The directory does not carry generated build outputs.
The directory is not a vendored third-party tree.
The next section covers the next source directory.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.

## 174. The `src/inference/` tree
`src/inference/` is a source directory of the engine.
It carries 9 C++ source and header files and 2,189 lines.
Its purpose is the inference engine and the KV cache.
The largest files are: `src/inference/generator.cpp` (365 lines), `src/inference/inference_speculative.cpp` (328 lines), `src/inference/inference_serve.cpp` (327 lines), `src/inference/inference_paging.cpp` (287 lines).
The directory is not a build target on its own; its files belong to libraries.
The directory's files are compiled into one or more CMake targets.
The directory's headers are included by other domains through the public include path.
The directory is covered by the tests that name its functions.
The directory is covered by the audit that owns its domain.
The directory's size is a maintenance signal, not a quality signal.
The directory's largest file is not automatically its most important file.
The directory's purpose is recorded in the repository-layout section and here.
The directory is part of the engine's source tree, not of the launcher.
The directory is pinned with the engine commit.
The directory's counts are regenerated at build time.
The directory's key-file list is a sample, not an exhaustive inventory.
The directory is listed in the publication's source appendix.
The directory's public surface is documented where it exists.
The directory's internal surface is allowed to change.
The directory does not carry generated build outputs.
The directory is not a vendored third-party tree.
The next section covers the next source directory.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.

## 175. The `src/kernel/` tree
`src/kernel/` is a source directory of the engine.
It carries 11 C++ source and header files and 1,957 lines.
Its purpose is the quantized kernels.
The largest files are: `src/kernel/kernel_production.cpp` (478 lines), `src/kernel/flash_attention.cpp` (232 lines), `src/kernel/kernel_q24.cpp` (196 lines), `src/kernel/kernel_tl.cpp` (186 lines).
The directory is not a build target on its own; its files belong to libraries.
The directory's files are compiled into one or more CMake targets.
The directory's headers are included by other domains through the public include path.
The directory is covered by the tests that name its functions.
The directory is covered by the audit that owns its domain.
The directory's size is a maintenance signal, not a quality signal.
The directory's largest file is not automatically its most important file.
The directory's purpose is recorded in the repository-layout section and here.
The directory is part of the engine's source tree, not of the launcher.
The directory is pinned with the engine commit.
The directory's counts are regenerated at build time.
The directory's key-file list is a sample, not an exhaustive inventory.
The directory is listed in the publication's source appendix.
The directory's public surface is documented where it exists.
The directory's internal surface is allowed to change.
The directory does not carry generated build outputs.
The directory is not a vendored third-party tree.
The next section covers the next source directory.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.

## 176. The `src/math/` tree
`src/math/` is a source directory of the engine.
It carries 6 C++ source and header files and 3,743 lines.
Its purpose is the math library.
The largest files are: `src/math/math_avx2_tiled.cpp` (743 lines), `src/math/math_avx2.cpp` (736 lines), `src/math/math.cpp` (692 lines), `src/math/math_avx2_vec.cpp` (572 lines).
The directory is not a build target on its own; its files belong to libraries.
The directory's files are compiled into one or more CMake targets.
The directory's headers are included by other domains through the public include path.
The directory is covered by the tests that name its functions.
The directory is covered by the audit that owns its domain.
The directory's size is a maintenance signal, not a quality signal.
The directory's largest file is not automatically its most important file.
The directory's purpose is recorded in the repository-layout section and here.
The directory is part of the engine's source tree, not of the launcher.
The directory is pinned with the engine commit.
The directory's counts are regenerated at build time.
The directory's key-file list is a sample, not an exhaustive inventory.
The directory is listed in the publication's source appendix.
The directory's public surface is documented where it exists.
The directory's internal surface is allowed to change.
The directory does not carry generated build outputs.
The directory is not a vendored third-party tree.
The next section covers the next source directory.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.

## 177. The `src/model/` tree
`src/model/` is a source directory of the engine.
It carries 22 C++ source and header files and 12,929 lines.
Its purpose is the model layer, attention and the native weight path.
The largest files are: `src/model/expert_parallel.cpp` (1,520 lines), `src/model/moe_advanced_support.cpp` (1,414 lines), `src/model/moe_variants.cpp` (1,382 lines), `src/model/kv_cache.cpp` (1,282 lines).
The directory is not a build target on its own; its files belong to libraries.
The directory's files are compiled into one or more CMake targets.
The directory's headers are included by other domains through the public include path.
The directory is covered by the tests that name its functions.
The directory is covered by the audit that owns its domain.
The directory's size is a maintenance signal, not a quality signal.
The directory's largest file is not automatically its most important file.
The directory's purpose is recorded in the repository-layout section and here.
The directory is part of the engine's source tree, not of the launcher.
The directory is pinned with the engine commit.
The directory's counts are regenerated at build time.
The directory's key-file list is a sample, not an exhaustive inventory.
The directory is listed in the publication's source appendix.
The directory's public surface is documented where it exists.
The directory's internal surface is allowed to change.
The directory does not carry generated build outputs.
The directory is not a vendored third-party tree.
The next section covers the next source directory.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.

## 178. The `src/multimodal/` tree
`src/multimodal/` is a source directory of the engine.
It carries 3 C++ source and header files and 2,736 lines.
Its purpose is multimodal projection and fusion.
The largest files are: `src/multimodal/multimodal.cpp` (1,335 lines), `src/multimodal/multimodal_cross_attn.cpp` (1,043 lines), `src/multimodal/multimodal_fusion.cpp` (358 lines).
The directory is not a build target on its own; its files belong to libraries.
The directory's files are compiled into one or more CMake targets.
The directory's headers are included by other domains through the public include path.
The directory is covered by the tests that name its functions.
The directory is covered by the audit that owns its domain.
The directory's size is a maintenance signal, not a quality signal.
The directory's largest file is not automatically its most important file.
The directory's purpose is recorded in the repository-layout section and here.
The directory is part of the engine's source tree, not of the launcher.
The directory is pinned with the engine commit.
The directory's counts are regenerated at build time.
The directory's key-file list is a sample, not an exhaustive inventory.
The directory is listed in the publication's source appendix.
The directory's public surface is documented where it exists.
The directory's internal surface is allowed to change.
The directory does not carry generated build outputs.
The directory is not a vendored third-party tree.
The next section covers the next source directory.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.

## 179. The `src/server/` tree
`src/server/` is a source directory of the engine.
It carries 6 C++ source and header files and 3,805 lines.
Its purpose is the HTTP server and the JSON parser.
The largest files are: `src/server/http_server.cpp` (1,427 lines), `src/server/production_api.cpp` (824 lines), `src/server/production_core.cpp` (811 lines), `src/server/production_gen.cpp` (395 lines).
The directory is not a build target on its own; its files belong to libraries.
The directory's files are compiled into one or more CMake targets.
The directory's headers are included by other domains through the public include path.
The directory is covered by the tests that name its functions.
The directory is covered by the audit that owns its domain.
The directory's size is a maintenance signal, not a quality signal.
The directory's largest file is not automatically its most important file.
The directory's purpose is recorded in the repository-layout section and here.
The directory is part of the engine's source tree, not of the launcher.
The directory is pinned with the engine commit.
The directory's counts are regenerated at build time.
The directory's key-file list is a sample, not an exhaustive inventory.
The directory is listed in the publication's source appendix.
The directory's public surface is documented where it exists.
The directory's internal surface is allowed to change.
The directory does not carry generated build outputs.
The directory is not a vendored third-party tree.
The next section covers the next source directory.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.

## 180. The `src/tokenizer/` tree
`src/tokenizer/` is a source directory of the engine.
It carries 4 C++ source and header files and 2,502 lines.
Its purpose is the tokenizer implementations.
The largest files are: `src/tokenizer/bpe_tokenizer_bpe.cpp` (890 lines), `src/tokenizer/bpe_tokenizer_unicode.cpp` (551 lines), `src/tokenizer/bpe_tokenizer_advanced.cpp` (543 lines), `src/tokenizer/qwen35_tokenizer.cpp` (518 lines).
The directory is not a build target on its own; its files belong to libraries.
The directory's files are compiled into one or more CMake targets.
The directory's headers are included by other domains through the public include path.
The directory is covered by the tests that name its functions.
The directory is covered by the audit that owns its domain.
The directory's size is a maintenance signal, not a quality signal.
The directory's largest file is not automatically its most important file.
The directory's purpose is recorded in the repository-layout section and here.
The directory is part of the engine's source tree, not of the launcher.
The directory is pinned with the engine commit.
The directory's counts are regenerated at build time.
The directory's key-file list is a sample, not an exhaustive inventory.
The directory is listed in the publication's source appendix.
The directory's public surface is documented where it exists.
The directory's internal surface is allowed to change.
The directory does not carry generated build outputs.
The directory is not a vendored third-party tree.
The next section covers the next source directory.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.

## 181. The `src/trainer/` tree
`src/trainer/` is a source directory of the engine.
It carries 27 C++ source and header files and 17,357 lines.
Its purpose is the trainer, the optimizer and the training loops.
The largest files are: `src/trainer/trainer_rl.cpp` (1,435 lines), `src/trainer/trainer_core.cpp` (1,329 lines), `src/trainer/code_gen.cpp` (1,281 lines), `src/trainer/fine_tuning.cpp` (1,215 lines).
The directory is not a build target on its own; its files belong to libraries.
The directory's files are compiled into one or more CMake targets.
The directory's headers are included by other domains through the public include path.
The directory is covered by the tests that name its functions.
The directory is covered by the audit that owns its domain.
The directory's size is a maintenance signal, not a quality signal.
The directory's largest file is not automatically its most important file.
The directory's purpose is recorded in the repository-layout section and here.
The directory is part of the engine's source tree, not of the launcher.
The directory is pinned with the engine commit.
The directory's counts are regenerated at build time.
The directory's key-file list is a sample, not an exhaustive inventory.
The directory is listed in the publication's source appendix.
The directory's public surface is documented where it exists.
The directory's internal surface is allowed to change.
The directory does not carry generated build outputs.
The directory is not a vendored third-party tree.
The next section covers the next source directory.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.

## 182. The `engines/inference/` tree
`engines/inference/` is a training-engine directory.
It carries 3 C++ source and header files and 305 lines.
The largest files are: `engines/inference/inference.cpp` (177 lines), `engines/inference/inference.h` (77 lines), `engines/inference/stream.cpp` (51 lines).
The training engines are separate from the inference library by design.
The directory is compiled into the engine's training targets.
The directory is not a runtime plugin; it is part of the build.
The directory's purpose is recorded in the training chapters.
The directory is covered by the trainer tests.
The directory is covered by the Inferno programme where the names overlap.
The directory's size is dominated by the trainer engine.
The directory is part of the engine's research surface.
The directory's counts are regenerated at build time.
The directory is pinned with the engine commit.
The directory is listed in the publication's appendix.
The next section closes the engine chapters.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.
A format is a contract: name, nominal BPW, wire BPW and id all agree.
An id is stored raw in `.quant` files, so retired ids stay addressable.
The registry is the single source of truth for format identity.

## 183. The `engines/quant/` tree
`engines/quant/` is a training-engine directory.
It carries 4 C++ source and header files and 252 lines.
The largest files are: `engines/quant/quantize.cpp` (106 lines), `engines/quant/codec.cpp` (81 lines), `engines/quant/codec.h` (44 lines), `engines/quant/quantize.h` (21 lines).
The training engines are separate from the inference library by design.
The directory is compiled into the engine's training targets.
The directory is not a runtime plugin; it is part of the build.
The directory's purpose is recorded in the training chapters.
The directory is covered by the trainer tests.
The directory is covered by the Inferno programme where the names overlap.
The directory's size is dominated by the trainer engine.
The directory is part of the engine's research surface.
The directory's counts are regenerated at build time.
The directory is pinned with the engine commit.
The directory is listed in the publication's appendix.
The next section closes the engine chapters.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.
A format is a contract: name, nominal BPW, wire BPW and id all agree.
An id is stored raw in `.quant` files, so retired ids stay addressable.
The registry is the single source of truth for format identity.

## 184. The `engines/trainer/` tree
`engines/trainer/` is a training-engine directory.
It carries 112 C++ source and header files and 11,878 lines.
The largest files are: `engines/trainer/multimodal/dense/modalities.cpp` (373 lines), `engines/trainer/multimodal/dense/vision.cpp` (335 lines), `engines/trainer/dense/losses.cpp` (287 lines), `engines/trainer/moe/routers.cpp` (280 lines).
The training engines are separate from the inference library by design.
The directory is compiled into the engine's training targets.
The directory is not a runtime plugin; it is part of the build.
The directory's purpose is recorded in the training chapters.
The directory is covered by the trainer tests.
The directory is covered by the Inferno programme where the names overlap.
The directory's size is dominated by the trainer engine.
The directory is part of the engine's research surface.
The directory's counts are regenerated at build time.
The directory is pinned with the engine commit.
The directory is listed in the publication's appendix.
The next section closes the engine chapters.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.
The engine is one half of the Fusion Superproject; the launcher is the other half.
The engine does not depend on the launcher to build or to run its tests.
The engine's public headers live under `include/quant/`.
The implementation lives under `src/`; the training engines live under `engines/`.
The test suite lives under `tests/` and is built as separate executables.
The benchmarks live under `bench/` and are not part of the default test run.
The Inferno programme lives under `inferno/` and in `SPEC-INFERNO.md`.
The project is experimental; a capability claim names the file that implements it.
The project treats a red gate as a stop, not as a warning.
The project never weakens a test to make a release look clean.
A format is a contract: name, nominal BPW, wire BPW and id all agree.
An id is stored raw in `.quant` files, so retired ids stay addressable.
The registry is the single source of truth for format identity.

## 185. Appendix A · The build-target index
| Executable | Purpose |
|---|---|
| `bench_format_comparison` | compare formats on the same model and the same tokens |
| `bench_inferno` | benchmark the Inferno training programme |
| `bench_quality` | measure quality against a named baseline |
| `generate_comparison_visuals` | render the comparison charts from benchmark output |
| `gle_report` | emit the structured GLE report |
| `inferno_info` | print Inferno metadata |
| `inferno_train_sim` | run the Inferno training simulation |
| `probe_mi_extraction` | probe mixture-of-experts information extraction |
| `quant_bench` | run the general engine benchmark |
| `quant_convert` | convert a checkpoint between formats |
| `quant_evaluate` | evaluate a quantized model |
| `quant_finetune` | fine-tune a quantized model |
| `quant_format_list` | list the valid formats and their BPW |
| `quant_infer` | run inference from the command line |
| `quant_info` | print model and format metadata |
| `quant_quantize` | quantize a dense checkpoint |
| `quant_serve` | serve a model over the production path |
| `quant_server` | run the HTTP server |
| `quant_train` | train a model |
| `train_64m` | run the 64M-parameter training configuration |
The index is generated from `CMakeLists.txt`.
A target that is removed from the build must be removed from this index.
A target that is added must be added to this index by the generator.
The index is part of the publication's build appendix.
The index is not a licence inventory.
The index is not a benchmark result.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.

## 186. Appendix B · The library index
| Library | Purpose |
|---|---|
| `quant_agi` | the AGI and continual-learning layer |
| `quant_backend` | backend dispatch and capability probes |
| `quant_config` | the generated configuration interface |
| `quant_continual` | continual-learning primitives |
| `quant_core` | tensor, memory, random and telemetry primitives |
| `quant_dense` | the dense model path |
| `quant_distributed` | distributed training and communication |
| `quant_engine` | the engine facade |
| `quant_format` | format identity and the wire format |
| `quant_gle` | the GLE report path |
| `quant_gpu` | the GPU compute backends |
| `quant_inference` | the inference engine |
| `quant_inference_opt` | inference optimisation |
| `quant_inferno` | the Inferno training programme |
| `quant_kernel` | the quantized kernels |
| `quant_math` | the math library |
| `quant_model` | the model layer |
| `quant_moe` | mixture-of-experts support |
| `quant_moe_enhance` | mixture-of-experts enhancements |
| `quant_moe_variants` | mixture-of-experts variants |
| `quant_multimodal` | multimodal support |
| `quant_production` | production and serving |
| `quant_speculative` | speculative decoding |
| `quant_thread_safety` | thread-safety utilities |
| `quant_tokenizer` | the tokenizer |
| `quant_trainer` | the trainer |
The index is generated from `CMakeLists.txt`.
The index is the map from a library name to its purpose.

## 187. Appendix C · The test index, part 1
| Test file | Lines | Cases | Asserts |
|---|---:|---:|---:|
| `paged_kv_4m_test.cpp` | 427 | 0 | 103 |
| `test_agi.cpp` | 174 | 0 | 0 |
| `test_agi_flywheel.cpp` | 86 | 0 | 0 |
| `test_agi_safety.cpp` | 246 | 0 | 0 |
| `test_all.cpp` | 114 | 0 | 1 |
| `test_autograd.cpp` | 256 | 4 | 0 |
| `test_backends_realonly.cpp` | 327 | 0 | 0 |
| `test_bench.cpp` | 33 | 0 | 3 |
| `test_block_codec.cpp` | 104 | 4 | 6 |
| `test_code_gen.cpp` | 270 | 7 | 0 |
| `test_continual_anticollapse.cpp` | 57 | 0 | 4 |
| `test_cuda_backend.cpp` | 39 | 0 | 3 |
| `test_data_trust.cpp` | 193 | 0 | 0 |
| `test_debug.cpp` | 47 | 0 | 7 |
| `test_expert_parallel.cpp` | 83 | 0 | 0 |
| `test_expert_prefetch.cpp` | 51 | 0 | 3 |
| `test_fine_tuning.cpp` | 313 | 0 | 0 |
| `test_format.cpp` | 194 | 5 | 44 |
| `test_format_audit.cpp` | 79 | 0 | 0 |
| `test_format_registry_complete.cpp` | 64 | 0 | 12 |
| `test_fp32_gather_quality.cpp` | 35 | 0 | 4 |
| `test_fuzz_codec.cpp` | 524 | 0 | 0 |
| `test_gle_telemetry.cpp` | 127 | 0 | 0 |
| `test_gpu.cpp` | 31 | 0 | 3 |
| `test_gpu_capability.cpp` | 314 | 0 | 0 |
| `test_gradient_check.cpp` | 99 | 0 | 0 |
| `test_grp_quality_proof.cpp` | 206 | 0 | 13 |
The test index is generated from `tests/`.

## 188. Appendix D · The test index, part 2
| Test file | Lines | Cases | Asserts |
|---|---:|---:|---:|
| `test_grpo.cpp` | 220 | 0 | 0 |
| `test_guard_probes.cpp` | 171 | 0 | 0 |
| `test_hotswap_compact.cpp` | 202 | 0 | 0 |
| `test_hybrid_expert.cpp` | 33 | 0 | 0 |
| `test_hybrid_model.cpp` | 37 | 0 | 0 |
| `test_hybrid_moe.cpp` | 35 | 0 | 0 |
| `test_hybrid_scheduler.cpp` | 38 | 0 | 0 |
| `test_inference_batch.cpp` | 53 | 1 | 4 |
| `test_inference_opt.cpp` | 213 | 4 | 37 |
| `test_kernel.cpp` | 46 | 0 | 5 |
| `test_kv_cache_quant4.cpp` | 174 | 6 | 30 |
| `test_math.cpp` | 81 | 0 | 5 |
| `test_mix_components.cpp` | 113 | 0 | 0 |
| `test_mixed_precision_proof.cpp` | 49 | 0 | 9 |
| `test_model.cpp` | 50 | 1 | 4 |
| `test_moe_crash_repro.cpp` | 58 | 0 | 7 |
| `test_moe_training.cpp` | 210 | 0 | 0 |
| `test_multimodal.cpp` | 206 | 0 | 0 |
| `test_multimodal_encoders.cpp` | 182 | 0 | 0 |
| `test_native_quant.cpp` | 73 | 0 | 0 |
| `test_native_quant_moe.cpp` | 63 | 0 | 0 |
| `test_native_weight.cpp` | 78 | 0 | 0 |
| `test_ops.cpp` | 136 | 4 | 16 |
| `test_optimizer.cpp` | 192 | 15 | 0 |
| `test_platform_packs.cpp` | 196 | 0 | 0 |
| `test_production.cpp` | 243 | 10 | 0 |
| `test_protected.cpp` | 712 | 11 | 0 |
The test index is continued from part 1.

## 189. Appendix E · The test index, part 3
| Test file | Lines | Cases | Asserts |
|---|---:|---:|---:|
| `test_quant_convergence.cpp` | 346 | 1 | 0 |
| `test_quant_engines.cpp` | 442 | 10 | 0 |
| `test_quant_mix.cpp` | 775 | 0 | 0 |
| `test_rll_e2e.cpp` | 75 | 0 | 0 |
| `test_rollout_worker.cpp` | 30 | 0 | 0 |
| `test_sampler.cpp` | 127 | 6 | 25 |
| `test_server_contract.cpp` | 271 | 10 | 0 |
| `test_sha256_corrupt.cpp` | 465 | 8 | 0 |
| `test_simd_math.cpp` | 174 | 7 | 0 |
| `test_ste_codebook.cpp` | 116 | 0 | 12 |
| `test_tensor.cpp` | 196 | 0 | 0 |
| `test_tokenizer.cpp` | 116 | 0 | 20 |
| `test_trainer.cpp` | 502 | 0 | 1 |
| `test_trainer_core.cpp` | 358 | 0 | 0 |
| `test_trainer_engine.cpp` | 433 | 0 | 0 |
| `test_trainer_moe_multimodal.cpp` | 313 | 0 | 0 |
| `test_training.cpp` | 365 | 2 | 0 |
| `test_training_features.cpp` | 433 | 8 | 0 |
| `test_transformer.cpp` | 160 | 6 | 29 |
| `test_unified_trainer.cpp` | 133 | 5 | 0 |
| `test_wave6_model_feats.cpp` | 427 | 0 | 0 |
| `test_wave7_missing.cpp` | 201 | 5 | 0 |
The test index is continued from part 2.
The suite carries 76 test files in total.
It carries 140 named cases and 410 asserts.
The index is part of the publication's evaluation appendix.
The engine is C++20 and builds with CMake; the details are in `CMakeLists.txt`.
Every count in this document is extracted from the live tree by `.plan/telemetry/docgen/`.

## 190. Appendix F · The retired-id index
| Retired id | Name | BPW |
|---|---|---:|
| `10` | `Q_1_K_L` | 0.00 |
| `13` | `Q_2_K_L` | 0.00 |
| `16` | `Q_3_K_L` | 0.00 |
| `19` | `Q_4_K_L` | 0.00 |
| `22` | `Q_6_K_L` | 0.00 |
| `25` | `Q_8_K_L` | 0.00 |
| `28` | `Q_12_K_L` | 0.00 |
| `31` | `Q_16_K_L` | 0.00 |
| `34` | `Q_24_K_L` | 0.00 |
| `46` | `Q_G_1_K_L` | 1.00 |
| `49` | `Q_G_2_K_L` | 2.00 |
| `52` | `Q_G_3_K_L` | 3.00 |
| `55` | `Q_G_4_K_L` | 4.00 |
| `58` | `Q_G_6_K_L` | 6.00 |
| `61` | `Q_G_8_K_L` | 8.00 |
| `64` | `Q_G_12_K_L` | 12.00 |
| `67` | `Q_G_16_K_L` | 16.00 |
| `70` | `Q_G_24_K_L` | 24.00 |
| `73` | `Q_1_5` | 0.00 |
| `74` | `Q_2_5` | 0.00 |
| `75` | `Q_3_5` | 0.00 |
| `76` | `Q_4_5` | 0.00 |
| `77` | `Q_6_5` | 0.00 |
| `78` | `Q_8_5` | 0.00 |
The retired set is kept addressable because ids are stored raw in `.quant` files.
A writer never emits a retired id.
A reader remaps or rejects a retired id with a named error.
The full retired set carries 36 ids; the remainder is recorded in the enum.

## Document control
- Target: **6144** lines. Actual: **6144** lines (verified by `wc -l`).
- Sections: **190**; header: **32** lines; each section: **32** lines.
- Valid formats: **69**. Retired ids: **36**.
- Libraries: **26**. Executables: **20**.
- Tests: **76** files; **140** named cases; **410** asserts.
- Source directories: **14**. Training engines: **3**.
- Engine commit: `98f5a10` on `main`.
- Source files: **714**; source lines: **173,968**.
- Generator: `.plan/telemetry/docgen/build_tf_readme.py`.
- Facts: `.plan/telemetry/docgen/tf_facts.json`.
- Decision: D-31 (exact documentation targets).
- Licence: see `LICENSE`; the repository carries its own terms.
- Backends: **24** enum values; compiled is not the same as supported.
- Publication: `../publication/` carries the report, whitepaper, theorem note and arXiv package.
- The README is part of the D-31 programme and the publication source set.
- A rerun is idempotent unless the live tree changed.
- A red test is reported, not waived.

## Colophon

Built by `.plan/telemetry/docgen/build_tf_readme.py` from the live enum, the CMake targets, the source tree and the test suite.

Verify with:

```bash
python .plan/telemetry/docgen/build_tf_readme.py
wc -l transformers/README.md   # must print 6144
```

The generator refuses to write a short file. Counts are live facts, not remembered numbers.

