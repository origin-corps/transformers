
## Appendix T — tensor conventions and invariants
T.1  Tensor is row-major, rank<=8, with dims[] and numel() computed on demand.
T.2  DType enum: I64, I32, U8, U4, U16, F16, F32 (uint8_t underlying).
T.3  requires_grad_ defaults to false; set with requires_grad(true).
T.4  has_grad() is true only after set_grad() or a backward pass.
T.5  set_grad(g) deep-copies; grad() returns a read-only reference.
T.6  zero_grad() frees the gradient so the next step starts clean.
T.7  clone() copies data; slice(dim, start, end) returns a view-copy sub-tensor.
T.8  copy_from(other) overwrites this tensor's data from another.
T.9  Engine gradients follow dL/dx (not negated), matching cross-entropy.
T.10 All engine math is float32 over data<float>(); dtype conversion is explicit.
T.11 Weight orientation for x*W: store [in, out]; for Linear-style W*x: store
     [out, in]. Every mm/matmul helper in the engine uses the [in, out] form.
T.12 Tensors are value types; returning by value is cheap enough for the engine.

## Appendix U — units and formulas
U.1  GFLOPS = 2*M*N*K / (avg_us * 1e-6) * 1e-9 for one GEMM.
U.2  pInferno = gflops * 1e9 / 2 / 1e21.
U.3  step latency = forward_us + backward_us + optimizer_us.
U.4  tokens/s = tokens_processed / wall_seconds.
U.5  SQNR (dB) = 10 * log10(signal_power / mse).
U.6  perplexity = exp(mean_negative_log_likelihood).
U.7  MRR = mean(1 / rank_of_correct) over queries.
U.8  imbalance = max_rank_bytes / mean_rank_bytes - 1.
U.9  cv2 = variance / mean^2 for load-balance and importance metrics.
U.10 sparsity = zero_count / total_count.

## Appendix V — file inventory snapshot
V.1  engines/trainer/dense/     40 files (20 modules, header + impl each)
V.2  engines/trainer/moe/       12 files (6 modules)
V.3  engines/trainer/multimodal/dense/   16 files (8 modules)
V.4  engines/trainer/multimodal/moe/     8 files (4 modules)
V.5  tests/                    75 CTest cases + 3 engine proof tests
V.6  include/quant/            core headers (tensor, model, optimizer, ...)
V.7  src/backend/              ComputeBackend + device implementations
V.8  inferno/                  benchmark + format info
V.9  tools/                    CLI (infer/train/bench/quantize/convert/serve)
V.10 bench/                    microbenchmarks

## Appendix W — command cheat sheet
W.1  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++
W.2  cmake --build build -j 12
W.3  cmake --build build --target quant_dense quant_moe quant_multimodal -j 12
W.4  cmake --build build --target test_trainer_engine test_trainer_moe_multimodal test_trainer_core -j 12
W.5  cmake --build build --target bench_inferno -j 12 && ./build/bench_inferno.exe
W.6  cd build && ctest -j 8
W.7  ./build/quant_train.exe <args>   (training CLI)
W.8  ./build/quant_infer.exe <args>   (inference CLI)

## Documentation annex (added by the final documentation pass)

The original appendix text above is preserved verbatim. This
annex explains how to read it today.

| Appendix | Contents | Handling today |
|---|---|---|
| T | Tensor conventions and invariants | Definitions; live headers win on conflict |
| U | Units and formulas | Arithmetic reference; re-derive before relying |
| V | File inventory snapshot | Dated snapshot; re-list the tree before use |
| W | Command cheat sheet | Starting points; re-run before trusting |

## Command-era warning (Appendix W)

1. The cheat sheet uses a `build/` build directory. The current
   superproject convention in the getting-started pages is
   `build-norm/`. Reconcile the directory name before running
   any W-command.
2. Target names in W.3–W.5 must be confirmed against the live
   build system in the quoting change.
3. Parallelism flags are era host settings, not universal advice.
4. Executable paths in W.7/W.8 must be confirmed after a build
   before being quoted as runnable paths.

## Companion-record note

`.spec_appendix.md` in this folder carries the same appendix
tail. Both files are indexed as records in the
planning/audits/history category; neither is edited into the
other, and conflicts between them are resolved by live code.

## Inventory-snapshot discipline (Appendix V)

1. Appendix V describes the tree at its writing moment.
2. Re-list the live folders before quoting any inventory line.
3. Never quote a V-section path without checking existence.
4. Date any new inventory observation in a dated addendum.

## Cross-references

Category index: `planning-audits-and-history/README.md`.
Engine index: `README.md` in this folder. Build commands today:
`getting-started/README.md` in this folder.

## Documentation annex 2: appendix-by-appendix use

| Appendix | Use today | Caution |
|---|---|---|
| T | Tensor conventions reference | Live headers override on conflict |
| U | Units and formulas check | Re-derive before numeric reliance |
| V | Historical inventory | Re-list the tree; never quote as current |
| W | Command starting points | Reconcile build dir and targets first |

## Command reconciliation checklist

- [ ] Build directory name matches current convention.
- [ ] Target names exist in the live build system.
- [ ] Parallelism flags suit the current host.
- [ ] Executable paths in W.7/W.8 confirmed after build.
- [ ] Output recorded before quoting any result.

## Cross-reference closure (annex 2)

Category index: `planning-audits-and-history/README.md`. Engine
index: `README.md` in this folder. Getting started:
`getting-started/README.md` in this folder.

## Documentation annex 3: snapshot-use audit

| Appendix | Current-use rule |
|---|---|
| T | Definitions only; headers win |
| U | Re-derive formulas before use |
| V | Re-list tree; never quote as current |
| W | Reconcile dir/targets, then re-run |

## Cross-reference closure (annex 3)

Category: `planning-audits-and-history/README.md`. Index:
`README.md` in this folder. Getting started:
`getting-started/README.md` in this folder.
