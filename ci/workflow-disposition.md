# Workflow disposition (L6 slice, pinned reference @4f96610)

Every reference workflow is accounted for: imported-adapted below, or
disabled-tracked with a reason. Nothing is silently dropped.

## Imported-adapted (W0-W2 set)

| Reference workflow | Ours | Adaptation notes |
|---|---|---|
| build-cpu.yml | `.github/workflows/build-cpu.yml` | `**/.cmake` glob fixed to `**/*.cmake` + `cmake/**`; PR paths always include `include/**`, `tests/**`, `ci/**`; exclusions from ci profile `release-main`; upstream ccache actions/buckets removed (none wired here) |
| build-cuda-ubuntu.yml + build-cuda-windows.yml | `.github/workflows/build-cuda.yml` | Merged pair; this tree's CUDA backend is dynamically loaded (`QUANT_CUDA`), so no toolkit install step; windows leg is build+loader verification, named as such |
| build-vulkan.yml | `.github/workflows/build-vulkan.yml` | Loader+Mesa ICD on Ubuntu; profile `vulkan-main`; self-hosted gb10 leg dropped (no such runner here) |
| build-sanitize.yml | `.github/workflows/build-sanitize.yml` | Sanitize-merge: ADDRESS/UNDEFINED/THREAD matrix kept; `QUANT_SANITIZE` is ASan switch, UBSan/TSan via CXX flags (no CMake options yet - tracked) |
| behavior-check.yml | `.github/workflows/behavior-check.yml` | `ctest -L behavior`; `--no-tests=error` guards against vacuous green |
| labeler.yml | `.github/workflows/labeler.yml` | actions v6, `pull_request_target`, checkout of **this** repo base SHA (upstream repo pin removed) |
| models-check.yml | `.github/workflows/models-check.yml` | Self-hosted/HF-jobs runners replaced with ubuntu-24.04; **honestly RED** (`--no-tests=error`, no `model`-label tests yet) until model-fixture tests land |
| server.yml | `.github/workflows/server.yml` | Binary is `quant_server`; python-driver server suites are disabled-tracked (no server/UI tree here yet); `test_server_contract` + streaming tests run for real |

## Disabled-tracked (not imported in L6)

| Reference workflow | Reason / tracking |
|---|---|
| ai-issues.yml, close-issue.yml | Upstream issue automation tied to their repo/settings; D-33 requires manual issue discipline here |
| bench.yml.disabled | Already disabled upstream; no bench CI in this tree yet |
| build-3rd-party.yml, build-cache.yml | Depends on upstream ccache buckets/HF cache infra not present here |
| build-and-test-snapdragon.yml, build-android.yml, build-cann.yml, build-ibm.yml, build-msys.yml, build-opencl.yml, build-riscv.yml, build-sycl.yml, build-virtgpu.yml, build-wasi.yml, build-wasm.yml, build-webgpu.yml | Backend/platform legs with no runner or SDK in this repo today; backend stub sources exist under `src/backend/` - import when runners exist |
| build-apple-daily.yml | Daily variant of build-apple; build-apple profile recorded in ci (`apple-main`), workflow import tracked with Apple runner decision |
| build-cross.yml | Cross-compile matrix has no analogue in this tree's build yet |
| check-vendor.yml | Vendor-check target does not exist here yet |
| ci-self-hosted-cpu.yml, ci-self-hosted-cuda.yml, ci-self-hosted-metal.yml, ci-self-hosted-openvino.yml, ci-self-hosted-vulkan.yml, ci-self-hosted-webgpu.yml, ci-self-hosted-kleidiai.yml | Self-hosted runner fleets not available; `hrx` profile in ci/ctest-exclusions.tsv preserves the HRX slice for when a runner exists |
| ci-self-hosted-hrx.yml | See hrx profile above |
| code-style.yml, editorconfig.yml, python-lint.yml, python-check-requirements.yml, python-type-check.yml | Dirty-tree versions exist uncommitted on the main tree; import tracked separately (not this slice) |
| copilot-setup-steps.yml | Upstream Copilot environment; no equivalent here |
| docker.yml | No Dockerfile in this tree at base |
| gguf-publish.yml, release-publish.yml, make-release.yml, winget.yml, release.yml (upstream) | Publishing/release automation; this tree already has its own release.yml - reconcile in a release slice, not L6 |
| hip-quality-check.yml | No HIP quality gate defined here yet |
| pr-draft-label.yml, pr-video-demo-label.yml | Upstream PR-label automations; labeler.yml covers area labels |
| pre-tokenizer-hashes.yml | Tokenizer hash fixtures do not exist here yet |
| server-sanitize.yml, server-self-hosted.yml, server-speculative.yml | Server variants beyond the base server workflow above; tracked with server test suites |
| ui-build.yml, ui-build-self-hosted.yml, ui-chat-publish.yml, ui-lib-publish.yml, ui-publish.yml, ui-self-hosted.yml, ui-storybook.yml, ui.yml | No web UI tree in this repository |
| update-ops-docs.yml | Ops-docs generation target does not exist here yet |

## Label mapping (27 upstream labeler keys -> area:*)

| Upstream key | Ours |
|---|---|
| Apple Metal | area:backend-apple |
| SYCL | area:backend-sycl |
| CUDA | area:backend-cuda |
| Vulkan | area:backend-vulkan |
| IBM zDNN | area:backend-zdnn |
| AMD ZenDNN | area:backend-zendnn |
| documentation | area:docs |
| examples | area:tools |
| testing | area:tests |
| build | area:build |
| devops | area:build |
| android | area:backend-android |
| server/ui | area:server |
| server | area:server |
| mtmd | area:tools |
| conversion | area:codec |
| vendor | area:build |
| ggml | area:backend |
| model | area:inference |
| nix | area:build |
| embedding | area:tools |
| jinja parser | area:tokenizer |
| Ascend NPU | area:backend-cann |
| OpenCL | area:backend-opencl |
| Hexagon | area:backend-hexagon |
| WebGPU | area:backend-webgpu |
| OpenVINO | area:backend-openvino |

Plus the 8 dirty-tree keys kept (build/docs/codec/inference/training/
server/backend/governance) and new `area:backend-hrx` for the HRX profile.
Template labels (bug-unconfirmed, compilation, model evaluation,
research, refactor, enhancement, bug) all exist in `.github/labels.yml`;
`triage` is kept on every template.
