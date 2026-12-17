# Install / packaging + public API audit

Date: 2026-12-07. Base: `080aa72` (integrator `wt-slice-a`). Branch:
`slice/install-audit`. Build: `transformers/.ztmp/build-install`,
Ninja, Release, clang++ 22.1.7, integrator flags
(`-DQUANT_TENSOR_CORE=ON`, model server ON), built `-j1`.

## Verdict

`cmake --install` was broken before this change: it shipped 11 tool
executables and `include/quant/*.h` only — no libraries at all, no
`context/` or `fusion/` headers, and no CMake package config, despite
the P2 comment claiming "static libs install". An external consumer
could not `find_package` anything or link any Fusion library.

After this change the installed tree contains headers, libraries,
tools, and a working CMake package (`TransformersFusion`), proven by
an external consumer program compiled and run against the installed
tree only.

## Before / after inventory

| Category | Before | After |
|---|---:|---:|
| Total files | 198 | 329 |
| `bin/*.exe` | 11 | 52 |
| `lib/*.lib` (Fusion + vendored + tensor-core) | 4 (tensor-core only) | 37 |
| `include/**/*.h` | 183 (`quant/` + tensor headers) | 234 |
| `include/quant/` | yes | yes |
| `include/context/` | **missing** | `fusion_context.h` |
| `include/fusion/` | **missing** | 33 headers (+ `sheredom/`, `httplib.h`) |
| `lib/cmake/TransformersFusion/` | **missing** | Config + Version + Targets |

Full lists: `inventory-before.txt` / `inventory-after.txt` in the
audit build dir (before: P2 install rules; after: this change).

### Gaps found and fixed

1. **No libraries installed.** The P2 block installed only tools +
   headers; its comment claimed static libs. Fix: install + export
   every library target (`quant_*`, `fusion-common`, vendored
   `httplib`/`fusion_json_vendor`/`fusion_subprocess`/
   `fusion_mtmd_hash`/`quant_cpp_httplib`, and tensor-core libs when
   `QUANT_TENSOR_CORE=ON`) as `TransformersFusion::<target>` with
   `ARCHIVE`/`LIBRARY`/`RUNTIME` destinations.
2. **No `context/` or `fusion/` headers.** `fusion_context.h` and the
   whole `fusion/common/` layer (including `fusion_core_seam*.h`)
   were not installed. Fix: install `include/context`,
   `include/fusion`, plus the out-of-`include/` public headers the
   exported targets promise: `adapters/*.h` (model_wire surface),
   `inferno_scheduler.h`, `gle_telemetry.h`, `inference.h`,
   `codec.h`, `quantize.h`, vendored `sheredom/subprocess.h` and
   `httplib.h` (both required by installed `fusion/common` headers).
3. **No CMake package.** `find_package(TransformersFusion)` failed.
   Fix: `cmake/TransformersFusionConfig.cmake.in` +
   `install(EXPORT ... NAMESPACE TransformersFusion::)` +
   version file (SameMajorVersion, version `1.1.0`).
4. **Export-unsafe include dirs.** Public includes were raw relative
   or absolute source paths (`PUBLIC include`, `${CMAKE_SOURCE_DIR}/...`),
   which CMake rejects or leaks into exports. Fix: wrap every public
   include in `$<BUILD_INTERFACE:...>` / `$<INSTALL_INTERFACE:...>`
   (root `CMakeLists.txt`, `src/common/CMakeLists.txt`,
   `third_party/fusion_mtmd_hash/CMakeLists.txt`). Generated
   `quant_config.h` keeps its binary-dir build interface and installs
   to `include/` as before.
5. **Tool list incomplete.** 11 of the built tools installed. Fix:
   install every built tool: root CLIs (incl. `train_64m`,
   `generate_comparison_visuals`, `hf_to_model_wire`,
   `model_wire_dump`), `fusion-model-server`, `gle_report`,
   inferno tools, the L7 `fusion-*` suite, and benchmarks — each
   guarded by `if(TARGET ...)`, so option-off builds generate cleanly.
6. **CXX-only tensor consumers.** `quant-tensor-cpu`'s exported
   interface references `OpenMP::OpenMP_C`; on a CXX-only consumer
   project FindOpenMP creates no such target and `find_package`
   fails at generate time. Fix: when `QUANT_TENSOR_CORE=ON`, the
   package config aliases `OpenMP::OpenMP_C` to
   `OpenMP::OpenMP_CXX` if only the CXX target exists (same runtime).
7. **Tensor-core `PUBLIC_HEADER` pitfall (found during verification).**
   Adding a `PUBLIC_HEADER DESTINATION` to the generic install helper
   broke `cmake --install`: vendored `quant-tensor` stores
   PUBLIC_HEADER paths relative to its own tree, so a root-scope
   destination resolved them against the wrong directory
   (`include/quant_tensor.h: File exists` error). Fix: no
   `PUBLIC_HEADER` destination in the helper; tensor-core keeps
   installing its headers via its own rule (unchanged).

## External consumer proof (installed tree only)

Tiny program in the build dir (`consumer-test/`, outside the repo
source tree), configured with only
`-DCMAKE_PREFIX_PATH=<prefix>` (no repo include paths, no repo
targets), Release clang++:

```cmake
find_package(TransformersFusion REQUIRED)
target_link_libraries(consumer PRIVATE
  TransformersFusion::quant_format
  TransformersFusion::quant_inference
  TransformersFusion::fusion-common)
```

It includes `quant/block_codec.h`, `quant/quant_format.h`,
`quant_config.h`, `quant/version.h`, `context/fusion_context.h`,
`fusion/common/fusion_core_seam*.h`, `fusion/common/fusion_json.h`,
`fusion/common/fusion_log.h`; runs a Q_4 quantize/dequantize
round-trip and a `fusion_context` logits check (set logits → seam
`get_candidates` exact copy → invalid inputs preserve state →
sampled-token lifecycle). Output:

```text
Q_4 input[0..3] = 0.100000 0.139983 0.179867 0.219551
Q_4 indices_bytes=128 codebook_bytes=0
Q_4 output[0..3] = 0.129201 0.129201 0.211478 0.211478
Q_4 round-trip RMSE=0.047622
format_name(Q_4)=Q_4
QUANT_VERSION=1.1.0
TRANSFORMERS_FUSION_VERSION_STRING=R0001.01
fusion_context candidates size=4 logits=[0.250000 1.500000 -0.750000 0.500000] argmax_id=1
CONSUMER-PASS
```

A second CXX-only consumer linking
`TransformersFusion::quant_arch_models` (exercising the
OpenMP_C→CXX alias, fix 6) also configures, builds, and runs.

Note: consumers must match the install build type (Release libs vs
a Debug consumer fails on MSVC `_ITERATOR_DEBUG_LEVEL` mismatch) —
standard CMake behavior for single-config installs.

## Public header audit

- **Self-containment:** all **234** installed headers compile
  standalone (`#include "<header>"` + empty `main`,
  `clang++ -fsyntax-only -std=c++20 -I<prefix>/include`, also with
  `-DFUSION_SUBPROCESS=1`). Before fix 2+httplib, `fusion_http.h`
  failed (`httplib.h not found`); shipping vendored `httplib.h`
  fixes it. 232/233 passed before that one fix.
- **Upstream tokens:** code-token scan (comments/strings stripped)
  over installed headers found **no `ggml_*`/`GGML_*` identifiers**
  and one `llama_*` code token: `llama_family_name()` in
  `adapters/adapter_core.h` — LLaMA architecture-family naming,
  consistent with the public `quant::QuantArch::Llama` enum, not an
  upstream API type. String literals containing `ggml`/`llama` are
  wire/arch data only: `tokenizer.ggml.*` GGUF metadata keys in
  `quant/gguf_min.h` (documented FORMAT strings) and the `"llama"`
  architecture name in `adapters/hf_model_converter.h`.
- **Version/config header:** generated `quant_config.h` installs to
  `include/` and is correct (`QUANT_VERSION 1.1.0`, `QUANT_AVX2`
  defined, AVX512/NEON/DirectX/Vulkan undef on this host), matching
  `quant/version.h` (`R0001.01`) and `PROJECT_VERSION 1.1.0`. The
  consumer includes and checks both.

## Verification commands (all `-j1`, targeted)

```text
cmake --build build-install -j1                      full build: EXIT 0, 0 FAILED
cmake --install build-install --prefix prefix-after  EXIT 0, 329 files
consumer (installed-only)                            CONSUMER-PASS
ctest -j1 -R "test_block_codec|test_fusion_common|test_model_wire|test_hf_converter"
                                                     4/4 passed
configure-only, all options OFF                      generates clean
configure-only, defaults (tensor OFF)                generates clean
```

Grammar/seam tests were not run (per task rules).

## Optimization passes over this diff

1. **Correctness:** `TARGET`-guarded install helpers (optional
   tools/libs under every option combination); export completeness
   verified by two consumers incl. the CXX-only OpenMP case;
   PUBLIC_HEADER regression found and reverted with a comment.
2. **Performance:** no runtime code touched; build-interface
   wrapping is configure-time only. Full rebuild remained green.
3. **Simplification:** one `FUSION_PUBLIC_INCLUDE` variable replaces
   22 repeated include entries; single data-driven library/tool
   lists with two 4-line helper functions replace per-target rules.

## Files changed

- `CMakeLists.txt` — `GNUInstallDirs` up front, build/install
  include interfaces, complete install/export/package block.
- `cmake/TransformersFusionConfig.cmake.in` — new package config
  (Threads + conditional OpenMP dependency, C→CXX alias shim).
- `src/common/CMakeLists.txt` — `fusion-common` public includes
  wrapped for export.
- `third_party/fusion_mtmd_hash/CMakeLists.txt` — public include
  wrapped for export.
- `docs/install-audit.md` — this document.

## Addendum — re-verification on integrator tip `d56c944` (2026-12-08)

The integrator cherry-picked this change as `f0d5d0b` onto the evolved
tree and added the `quant_format_adapters` export fix
(`96a7f5a`/`20b9ac4`/`9e5400d`: single export entry + public header
install). `slice/install-audit` was moved to tip `d56c944` and
re-verified from scratch (new build dir, integrator flags, tensor-core ON):

- Clean configure from scratch: OK. Targeted `-j1` build of all install
  targets: 558/558 OK. Install: 336 files (38 libs incl.
  `quant_format_adapters.lib`, 240 headers).
- External consumer against the new prefix: `CONSUMER-PASS` (same output).
- Header self-containment: **240/240** standalone; token scan unchanged
  (1 documented `llama_family_name`, wire strings only otherwise).

### Remaining defect fixed: `fusion-imatrix` guard scope

`tools/fusion/CMakeLists.txt` gated the whole tensor-core tools block on
`NOT TARGET fusion-imatrix`. Root `CMakeLists.txt` defines `fusion-imatrix`
(under `QUANT_BUILD_ADAPTERS=ON`), so with adapters ON the entire block —
`fusion-quantize`, `fusion-gguf-split`, `fusion-export-lora`,
`fusion-cvector-generator`, `fusion-results`, `fusion-rpc` — was silently
skipped. The guard now scopes to `fusion-imatrix` creation only; the other
tools build whenever `QUANT_TENSOR_CORE=ON`. Verified: clean configure with
adapters OFF (default) and ON both generate without CMP0002 duplicate-target
errors, and `fusion-quantize`/`fusion-gguf-split`/`fusion-export-lora`/
`fusion-rpc` targets exist and install.
