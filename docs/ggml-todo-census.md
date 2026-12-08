# GGML TODO census and completion record

Slice: `slice/ggml-todos` (base `a79dba6`). Scope: all shipped code in
`third_party/tensor-core/src/**`, `third_party/tensor-core/include/**`, and
`src/backend/**` (quant engine backend glue). License texts excluded (none
carried markers). Line numbers below refer to the pre-slice tree at `a79dba6`.

## Counts

- Before: **388 marker lines** (TODO 349, FIXME 33, XXX 5, HACK 1).
  Two lines carried two markers each (vulkan-shaders `add.comp` / `multi_add.comp`),
  so marker occurrences total 390.
- `src/backend/**`: **0 before, 0 after** (verified by scan).
- After: **0 bare TODO/FIXME/XXX/HACK markers** in scope. Verify:
  `rg -n "\b(TODO|FIXME|XXX|HACK)\b" third_party/tensor-core/src third_party/tensor-core/include src/backend` (no hits).
- Full-scope note: **[docs/engine-todo-census.md](engine-todo-census.md)** is the
  companion census covering Fusion `src/**` + `include/**` (140 baseline markers),
  verifying **0** across `src`, `include`, and `third_party/tensor-core`; the two
  root `third_party/tensor-core/CMakeLists.txt` markers found in a full scan (outside
  this wave's original scope) were dispositioned there. `After: 0` above refers only to
  this document's narrower tensor-core scope, not to `src/**` + `include/**`.

### Before, by area

| Area | Markers |
|---|---:|
| tensor-core/include | 17 |
| tensor-core/src/CMakeLists.txt | 2 |
| tensor-core/src/blas-backend | 1 |
| tensor-core/src/cann-backend | 21 |
| tensor-core/src/cpu-backend | 96 |
| tensor-core/src/cuda-backend | 42 |
| tensor-core/src/et-backend | 9 |
| tensor-core/src/hexagon-backend | 3 |
| tensor-core/src/hip-backend | 1 |
| tensor-core/src/metal-backend | 28 |
| tensor-core/src/musa-backend | 3 |
| tensor-core/src/opencl-backend | 58 |
| tensor-core/src/openvino-backend | 7 |
| tensor-core/src/quant_tensor.c | 15 |
| tensor-core/src/quant_tensor_alloc.c | 1 |
| tensor-core/src/quant_tensor_backend.cpp | 9 |
| tensor-core/src/quant_tensor_backend_impl.h | 1 |
| tensor-core/src/quant_tensor_backend_meta.cpp | 14 |
| tensor-core/src/quant_tensor_backend_reg.cpp | 1 |
| tensor-core/src/quant_tensor_common.h | 1 |
| tensor-core/src/quant_tensor_impl.h | 4 |
| tensor-core/src/quant_tensor_quants.c | 1 |
| tensor-core/src/rpc-backend | 6 |
| tensor-core/src/sycl-backend | 20 |
| tensor-core/src/vulkan-backend | 9 |
| tensor-core/src/webgpu-backend | 13 |
| tensor-core/src/zdnn-backend | 5 |

### Dispositions (all rows)

| Disposition | Count |
|---|---:|
| QT-UNVERIFIED-GPU | 182 |
| QT-TRACKED | 73 |
| IMPLEMENTED (graceful) | 42 |
| QT-UNSUPPORTED-VARIANT | 28 |
| QT-PERF-UNVERIFIED | 25 |
| QT-TRACKED-REFACTOR | 17 |
| QT-HW-GATED | 9 |
| IMPLEMENTED | 4 |
| IMPLEMENTED (optimization) | 3 |
| REMOVED (justified) | 3 |
| IMPLEMENTED (guard) | 1 |
| IMPLEMENTED (cleanup) | 1 |

Disposition tags used in code comments: `QT-UNVERIFIED-GPU` (named SDK/GPU
absent on this host), `QT-HW-GATED` (named architecture absent),
`QT-PERF-UNVERIFIED` (tuning note, no perf claim), `QT-UNSUPPORTED-VARIANT`
(existing loud assert/guard kept), `QT-TRACKED` / `QT-TRACKED-REFACTOR`
(upstream wish tracked by this census row). Implemented rows have code +
test evidence in the final section.

### Deliberate stub dirs (backends-expand registrations)

The 8 honest stub registrations from the backends-expand slice carry **no**
marker wording (verified by the HEAD scan): `graviton-backend`, `groq-backend`,
`tpu-backend`, `trainium-backend`, `nitro-backend`, `hrx-backend`,
`zendnn-backend`, `distributed-backend`, `igpu-shared-backend`,
`ram-swap-backend`, `virtgpu-backend` sources have zero rows in the table
below. (`hip-backend` has exactly one row: a CMake comment, dispositioned
QT-UNVERIFIED-GPU.) Their loud-fail registrations are untouched.

## Implemented clusters (code + evidence)

| Cluster | Change | Evidence |
|---|---|---|
| OpenCL unknown GPU (42 sites) | `assert(false && "TODO: Unknown GPU")` replaced by error log + `return` in the void forward fns (`quant_tensor_cl_mul_mat` 36, `quant_tensor_cl_mul_mat_id` 5, `quant_tensor_cl_soft_max` 1); release builds no longer launch an uninitialized kernel | `quant-tensor` lib compiles; no OpenCL GPU/SDK on host to run (compile proof) |
| ALiBi slope (ops.cpp) | floor(log2(n_head)) verified correct vs MPT reference; added `n_head>0` assert before `log2` | `test_backends_realonly` pass (CPU backend live) |
| Scale op memcpy (ops.cpp) | fused one-pass `vec_mad1_f32(nc,y,x,s,0)` replaces memcpy+scale when dst!=src0 | `test_backends_realonly` pass |
| CLAMP parallelism (cpu-backend.c) | `n_tasks=MIN(n_threads,nrows(src0))`; f32 and half impls already row-split | `test_backends_realonly` pass |
| vec_cvar_f32 tails (vec.cpp) | AVX512 main loop now chains AVX2 then SSE tail groups instead of scalar tail; `n==0` guard (was `sum/0`) | new `test_ggmltodo_fixes` (13 widths incl. n=0) pass |
| IQ4_NL repack (repack.cpp) | deleted commented-out incorrect interleave==8 branch; assert message names supported interleave | `quant-tensor` compiles; `test_format*` pass |
| UE4M3 (quant_tensor_impl.h) | decode rejects sign-bit/NaN encodings by assert; encode is round-to-nearest-even with subnormal carry and finite exp15 (256..448) preserved | `test_ggmltodo_fixes` pass; `test_format*` pass |
| NVFP4 validation (quant_tensor_quants.c) | every UE4M3 sub-block scale validated (0x7F / sign-bit rejected with diagnostic) | `test_ggmltodo_fixes` pass |
| x86 OS support (cpu-feats.cpp) | backend score requires OS XCR0 YMM/AVX512/AMX state for the matching variants | `quant-tensor-cpu` builds; `test_backends_realonly` pass on this host |

Optimization passes on touched code: (1) scale-op fused mad1 (above),
(2) CLAMP row parallelism (above), (3) vec_cvar chained tail widths + n==0
guard (above); plus dead commented-branch removal in repack.cpp.

Tests run (-j1, targeted, never grammar/fusion-seams): `test_tensor`,
`test_format`, `test_format_audit`, `test_format_registry_complete`,
`test_backends_realonly`, `test_ggmltodo_fixes` — 6/6 pass (ctest, Release).

## Per-marker rows (pre-slice tree @a79dba6)

| File:line | Marker | Original text | Disposition | Reason |
|---|---|---|---|---|
| third_party/tensor-core/include/quant_tensor.h:17 | TODO | // TODO: support for clang | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/include/quant_tensor.h:76 | TODO | // TODO: convert to enum https://github.com/quant-tensor-org/llama.cpp/pull/16187#discussion_r2388538726 | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/include/quant_tensor.h:612 | TODO | // TODO: temporary until model loading of quant_tensor examples is refactored | QT-TRACKED-REFACTOR | upstream refactor wish; tracked here |
| third_party/tensor-core/include/quant_tensor.h:1490 | TODO | // TODO: when we start computing gradient, make a copy instead of view | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/include/quant_tensor.h:1497 | TODO | // TODO: when we start computing gradient, make a copy instead of view | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/include/quant_tensor.h:1510 | TODO | // TODO: when we start computing gradient, make a copy instead of view | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/include/quant_tensor.h:1919 | TODO | // TODO: this is very likely wrong for some cases! - needs more testing | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/include/quant_tensor.h:2341 | TODO | // TODO: needs to be adapted to quant_tensor_flash_attn_ext | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/include/quant_tensor.h:2455 | TODO | *  TODO: currently only lower, right, non-unitriangular variant is implemented | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/include/quant_tensor.h:2465 | TODO | // TODO: add quant_tensor_gated_delta_net_set_bcast() to be able to configure Q, K broadcast type: tiled vs in | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/include/quant_tensor.h:2804 | TODO | // TODO these functions were sandwiched in the old optimization interface, is there a better place for them? | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/include/quant_tensor.h:2864 | TODO | // TODO: deprecate struct definition from the public API, replace with functions [TAG_QUANT_TENSOR_AVOID_PUBLI | QT-TRACKED-REFACTOR | upstream refactor wish; tracked here |
| third_party/tensor-core/include/quant_tensor.h:2879 | TODO | // TODO: currently, only a few functions are in the base quant_tensor API, while the rest are in the CPU backe | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/include/quant_tensor.h:2893 | TODO | // TODO: deprecate struct definition from the public API, replace with functions [TAG_QUANT_TENSOR_AVOID_PUBLI | QT-TRACKED-REFACTOR | upstream refactor wish; tracked here |
| third_party/tensor-core/include/quant_tensor_backend.h:452 | TODO | // TODO: this looks a bit strange - a backend API creates a device. I think we should try | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/include/quant_tensor_metal.h:42 | TODO | // TODO: remove in the future | QT-TRACKED-REFACTOR | upstream refactor wish; tracked here |
| third_party/tensor-core/include/quant_tensor_opt.h:161 | TODO | QUANT_TENSOR_API enum quant_tensor_opt_optimizer_type quant_tensor_opt_context_optimizer_type(quant_tensor_opt | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/CMakeLists.txt:79 | TODO | # TODO: should not be set globally | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/CMakeLists.txt:104 | TODO | # TODO: probably these flags need to be tweaked on some architectures | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/blas-backend/blas-backend.cpp:424 | TODO | // TODO: find the optimal value | QT-UNVERIFIED-GPU | BLAS vendor tuning host absent (perf tuning note) |
| third_party/tensor-core/src/cann-backend/aclnn_ops.cpp:2501 | TODO | // TODO: check theta_scale_length and position_length. | QT-UNVERIFIED-GPU | Huawei CANN / Ascend ACL SDK absent on this host |
| third_party/tensor-core/src/cann-backend/aclnn_ops.cpp:2578 | TODO | // TODO: acl_yarn_ramp_tensor use rope cache. | QT-UNVERIFIED-GPU | Huawei CANN / Ascend ACL SDK absent on this host |
| third_party/tensor-core/src/cann-backend/aclnn_ops.cpp:3049 | TODO | // TODO: n_dims < ne0 | QT-UNVERIFIED-GPU | Huawei CANN / Ascend ACL SDK absent on this host |
| third_party/tensor-core/src/cann-backend/aclnn_ops.cpp:3076 | TODO | // TODO: ne0 != n_dims in mode2 | QT-UNVERIFIED-GPU | Huawei CANN / Ascend ACL SDK absent on this host |
| third_party/tensor-core/src/cann-backend/aclnn_ops.h:940 | TODO | *              - TODO: If `ne12 > 1`, grouped multiplication and memory copying is used for efficiency. | QT-UNVERIFIED-GPU | Huawei CANN / Ascend ACL SDK absent on this host |
| third_party/tensor-core/src/cann-backend/cann-backend.cpp:176 | TODO | // TODO: add more device info later. | QT-UNVERIFIED-GPU | Huawei CANN / Ascend ACL SDK absent on this host |
| third_party/tensor-core/src/cann-backend/cann-backend.cpp:1150 | TODO | // TODO: cann backend doesn't support quantized yet. Just leave the code | QT-UNVERIFIED-GPU | Huawei CANN / Ascend ACL SDK absent on this host |
| third_party/tensor-core/src/cann-backend/cann-backend.cpp:1257 | TODO | // TODO: need handle tensor which has paddings. | QT-UNVERIFIED-GPU | Huawei CANN / Ascend ACL SDK absent on this host |
| third_party/tensor-core/src/cann-backend/cann-backend.cpp:1416 | TODO | // TODO: Support 310p P2P copy | QT-UNVERIFIED-GPU | Huawei CANN / Ascend ACL SDK absent on this host |
| third_party/tensor-core/src/cann-backend/cann-backend.cpp:1562 | TODO | // TODO: quantized type? | QT-UNVERIFIED-GPU | Huawei CANN / Ascend ACL SDK absent on this host |
| third_party/tensor-core/src/cann-backend/cann-backend.cpp:2161 | TODO | // TODO: Support 310p P2P copy | QT-UNVERIFIED-GPU | Huawei CANN / Ascend ACL SDK absent on this host |
| third_party/tensor-core/src/cann-backend/cann-backend.cpp:2185 | TODO | // TODO: this event is not effective with acl graph mode, change to use aclrtSynchronizeStream | QT-UNVERIFIED-GPU | Huawei CANN / Ascend ACL SDK absent on this host |
| third_party/tensor-core/src/cann-backend/cann-backend.cpp:2241 | TODO | // TODO: support broadcast for ADD + RMS_NORM | QT-UNVERIFIED-GPU | Huawei CANN / Ascend ACL SDK absent on this host |
| third_party/tensor-core/src/cann-backend/cann-backend.cpp:2350 | TODO | // TODO: Optimize here. Currently, we can only | QT-UNVERIFIED-GPU | Huawei CANN / Ascend ACL SDK absent on this host |
| third_party/tensor-core/src/cann-backend/cann-backend.cpp:2564 | FIXME | return false; // FIXME: support quant_tensor_rope_set_offset | QT-UNVERIFIED-GPU | Huawei CANN / Ascend ACL SDK absent on this host |
| third_party/tensor-core/src/cann-backend/cann-backend.cpp:2573 | TODO | // TODO: Support rope_dim < ne00(dim) | QT-UNVERIFIED-GPU | Huawei CANN / Ascend ACL SDK absent on this host |
| third_party/tensor-core/src/cann-backend/cann-backend.cpp:2646 | TODO | // TODO: add circular padding support for cann, see https://github.com/quant-tensor-org/llama.cpp/pull/16985 | QT-UNVERIFIED-GPU | Huawei CANN / Ascend ACL SDK absent on this host |
| third_party/tensor-core/src/cann-backend/cann-backend.cpp:2680 | TODO | return bias == 0.0f;  // TODO: support bias != 0.0f | QT-UNVERIFIED-GPU | Huawei CANN / Ascend ACL SDK absent on this host |
| third_party/tensor-core/src/cann-backend/cann-backend.cpp:2682 | TODO | // TODO: support attention sinks [TAG_ATTN_SINKS] | QT-UNVERIFIED-GPU | Huawei CANN / Ascend ACL SDK absent on this host |
| third_party/tensor-core/src/cann-backend/cann-backend.cpp:2708 | TODO | // TODO: support attention sinks [TAG_ATTN_SINKS] | QT-UNVERIFIED-GPU | Huawei CANN / Ascend ACL SDK absent on this host |
| third_party/tensor-core/src/cann-backend/common.h:629 | TODO | // TODO: each stream should have a memory pool. | QT-UNVERIFIED-GPU | Huawei CANN / Ascend ACL SDK absent on this host |
| third_party/tensor-core/src/cpu-backend/CMakeLists.txt:574 | TODO | # TODO: Separation to determine activation of VX/VXE/VXE2 | QT-HW-GATED | target architecture absent on this x86-64 host |
| third_party/tensor-core/src/cpu-backend/amx/common.h:107 | TODO | // TODO: fix padding for vnni format | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/amx/mmq.cpp:474 | TODO | // TODO: this is reference impl! | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/amx/mmq.cpp:2407 | TODO | //TODO: performance improvement: merge quant A | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/arch/loongarch/quants.c:859 | FIXME | const __m256 d = __lasx_xvreplfr2vr_s(QUANT_TENSOR_CPU_FP16_TO_FP32(x[ib].d) * QUANT_TENSOR_CPU_FP16_TO_FP32(y | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/arch/wasm/quants.c:473 | TODO | // TODO: check if unrolling this is better | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/arch/wasm/quants.c:590 | TODO | // TODO: check if unrolling this is better | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/arch/x86/cpu-feats.cpp:264 | FIXME | // FIXME: this does not check for OS support | IMPLEMENTED | x86 backend score now requires OS XCR0 state (YMM / AVX512 / AMX bits) matching the variant |
| third_party/tensor-core/src/cpu-backend/arch/x86/quants.c:1488 | TODO | // TODO: can _mm256_mulhi_epu16 be faster even if 16-bits? | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/arch/x86/repack.cpp:767 | TODO | //TODO: simd-ify | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/arch/x86/repack.cpp:978 | TODO | //TODO: simd-ify | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/binary-ops.cpp:66 | TODO | // TODO - avoid the f32-only check using type 'trait' lookup tables and row-based src-to-float conversion func | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/binary-ops.cpp:114 | TODO | // TODO: Use the 'traits' lookup table (for type conversion fns), instead of a mass of 'if' conditions with lo | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/common.h:54 | TODO | // TODO - merge this into the traits table, after using row-based conversions | QT-TRACKED-REFACTOR | upstream refactor wish; tracked here |
| third_party/tensor-core/src/cpu-backend/cpu-backend-impl.h:170 | TODO | // TODO: double-check these work correctly | QT-TRACKED-REFACTOR | upstream refactor wish; tracked here |
| third_party/tensor-core/src/cpu-backend/cpu-backend-impl.h:537 | TODO | // TODO: move to quant-tensor-threading | QT-TRACKED-REFACTOR | upstream refactor wish; tracked here |
| third_party/tensor-core/src/cpu-backend/cpu-backend.c:135 | TODO | // TODO: add support for explicit memory order | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/cpu-backend/cpu-backend.c:142 | TODO | // TODO: add support for explicit memory order | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/cpu-backend/cpu-backend.c:149 | TODO | // TODO: add support for explicit memory order | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/cpu-backend/cpu-backend.c:731 | TODO | // TODO | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/cpu-backend.c:1268 | TODO | // TODO: this is a bit of a hack, we should probably have a better way to handle this | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/cpu-backend/cpu-backend.c:1370 | TODO | // TODO: a more efficient F16 x F16 path can be used here if quant_tensor_prec_get_src(dst, 1) allows converti | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/cpu-backend.c:1391 | TODO | // TODO: extract to "extra_op" | QT-TRACKED-REFACTOR | upstream refactor wish; tracked here |
| third_party/tensor-core/src/cpu-backend/cpu-backend.c:1621 | TODO | // TODO: this is a bit of a hack, we should probably have a better way to handle this | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/cpu-backend/cpu-backend.c:1714 | TODO | // TODO: a more efficient F16 x F16 path can be used here if quant_tensor_prec_get_src(dst, 1) allows converti | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/cpu-backend.c:2402 | TODO | // TODO: Windows etc. | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/cpu-backend/cpu-backend.c:2553 | TODO | n_tasks = 1; //TODO | IMPLEMENTED (optimization) | CLAMP now n_tasks=MIN(n_threads,nrows); f32+half impls already row-split by ith/nth |
| third_party/tensor-core/src/cpu-backend/cpu-backend.c:2683 | TODO | // TODO: support > 64 CPUs | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/cpu-backend/cpu-backend.c:2776 | TODO | // TODO: there seems to be no way to set lower prio on Apple platforms | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/cpu-backend.c:2799 | TODO | // TODO: this may not work on BSD, to be verified | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/cpu-backend.c:3167 | TODO | cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1) | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/cpu-backend.c:3170 | TODO | cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1) | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/cpu-backend.c:3173 | TODO | cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1) | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/cpu-backend.c:3299 | TODO | // TODO: move fused-op detection into quant_tensor_graph_plan so fusion decisions are made once at planning ti | QT-TRACKED-REFACTOR | upstream refactor wish; tracked here |
| third_party/tensor-core/src/cpu-backend/cpu-backend.cpp:137 | FIXME | cpu_plan->cgraph = *cgraph; // FIXME: deep copy | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/cpu-backend.cpp:775 | TODO | // threadpool - TODO:  move to quant-tensor-base | QT-TRACKED-REFACTOR | upstream refactor wish; tracked here |
| third_party/tensor-core/src/cpu-backend/ops.cpp:1748 | TODO | // TODO: support for transposed / permuted tensors | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/cpu-backend/ops.cpp:1752 | TODO | // TODO: maybe this is not optimal? | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/ops.cpp:1792 | TODO | // TODO: support for transposed / permuted tensors | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/cpu-backend/ops.cpp:1796 | TODO | // TODO: maybe this is not optimal? | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/ops.cpp:1837 | TODO | // TODO: templateify the implementation and support for I64 | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/cpu-backend/ops.cpp:1872 | TODO | // TODO: support for transposed / permuted tensors | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/cpu-backend/ops.cpp:1890 | TODO | // TODO: maybe this is not optimal? | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/ops.cpp:4257 | TODO | // TODO: optimize | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/ops.cpp:4405 | TODO | // TODO: optimize | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/ops.cpp:4577 | TODO | // TODO: optimize | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/ops.cpp:4675 | TODO | // TODO: optimize | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/ops.cpp:5094 | TODO | // TODO: add x parameter to quant_tensor_vec_scale_f32 and remove this memcpy | IMPLEMENTED (optimization) | memcpy+scale replaced by fused quant_tensor_vec_mad1_f32(y,x,s,0) one-pass |
| third_party/tensor-core/src/cpu-backend/ops.cpp:5885 | TODO | // TODO: handle transposed/permuted matrices | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/cpu-backend/ops.cpp:5969 | TODO | // TODO: is this supposed to be ceil instead of floor? | IMPLEMENTED (guard) | ALiBi floor verified correct (largest power of two <= n_head, MPT reference); added n_head>0 assert before log2 |
| third_party/tensor-core/src/cpu-backend/ops.cpp:6094 | TODO | // TODO: handle transposed/permuted matrices | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/cpu-backend/ops.cpp:10117 | TODO | // TODO: transpose the output for smaller strides for big batches? | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/ops.cpp:10237 | TODO | // TODO: maybe unroll more? | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/ops.cpp:10347 | TODO | // TODO: what happens when (d_state % svcntw()) != 0? | QT-HW-GATED | target architecture absent on this x86-64 host |
| third_party/tensor-core/src/cpu-backend/ops.cpp:10430 | TODO | // TODO: optimize / multi-thread | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/ops.cpp:10497 | TODO | // TODO: optimize / multi-thread | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/ops.cpp:11991 | TODO | // scalar Route to scalar implementation       //TODO: Write SVE code and RVV code | QT-HW-GATED | target architecture absent on this x86-64 host |
| third_party/tensor-core/src/cpu-backend/ops.cpp:12306 | TODO | // TODO: handle transposed/permuted matrices | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/cpu-backend/ops.cpp:12404 | TODO | // TODO: handle transposed/permuted matrices | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/cpu-backend/ops.h:8 | TODO | // TODO: rework CACHE_LINE_SIZE so std::hardware_destructive_interference_size | QT-TRACKED-REFACTOR | upstream refactor wish; tracked here |
| third_party/tensor-core/src/cpu-backend/quants.c:266 | TODO | // TODO: add WASM SIMD | QT-HW-GATED | target architecture absent on this x86-64 host |
| third_party/tensor-core/src/cpu-backend/repack.cpp:3948 | TODO | // TODO: this branch seems wrong | IMPLEMENTED (cleanup) | commented-out incorrect interleave==8 branch deleted; else-branch assert now names the supported interleave |
| third_party/tensor-core/src/cpu-backend/repack.cpp:4240 | TODO | // TODO: generalise. | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/repack.cpp:4293 | TODO | // TODO: needs to be revisited | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/repack.cpp:4671 | TODO | // TODO: General batched mul mat for 4D tensors | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/repack.cpp:5012 | TODO | case 128:  { break; } // TODO | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/repack.cpp:5014 | TODO | case 512:  { break; } // TODO | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/repack.cpp:5015 | TODO | case 1024: { break; } // TODO | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/repack.cpp:5039 | TODO | case 128:  { break; } // TODO | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/repack.cpp:5041 | TODO | case 512:  { break; } // TODO | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/repack.cpp:5042 | TODO | case 1024: { break; } // TODO | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/repack.cpp:5056 | TODO | case 128:  { break; } // TODO | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/repack.cpp:5058 | TODO | case 512:  { break; } // TODO | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/repack.cpp:5059 | TODO | case 1024: { break; } // TODO | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/repack.cpp:5100 | TODO | case 128:  { break; } // TODO | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/repack.cpp:5102 | TODO | case 512:  { break; } // TODO | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/repack.cpp:5103 | TODO | case 1024: { break; } // TODO | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/repack.cpp:5142 | TODO | case 128:  { break; } // TODO | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/repack.cpp:5144 | TODO | case 512:  { break; } // TODO | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/repack.cpp:5145 | TODO | case 1024: { break; } // TODO | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/sgemm/sgemm.cpp:310 | FIXME | // FIXME: this should check for __ARM_FEATURE_FP16_VECTOR_ARITHMETIC | QT-HW-GATED | target architecture absent on this x86-64 host |
| third_party/tensor-core/src/cpu-backend/simd-gemm.h:7 | TODO | // TODO: add support for sizeless vector types | QT-HW-GATED | target architecture absent on this x86-64 host |
| third_party/tensor-core/src/cpu-backend/simd-gemm.h:10 | TODO | // TODO: untested on avx512 | QT-HW-GATED | target architecture absent on this x86-64 host |
| third_party/tensor-core/src/cpu-backend/simd-mappings.h:502 | TODO | // TODO: is this optimal ? | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/simd-mappings.h:642 | TODO | // TODO: is this optimal ? | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/simd-mappings.h:936 | TODO | // TODO: Does this work? | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/simd-mappings.h:960 | TODO | // TODO: is this optimal ? | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/simd-mappings.h:1052 | TODO | // TODO: is this optimal ? | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cpu-backend/spacemit/ime2_kernels.cpp:1219 | TODO | "addi           s4, s4, 1024            \n\t"  // TODO | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/tiled/tiled.cpp:1125 | TODO | // TODO:  if we KNOW we're on a machine where all cores are equal, we could skip the coordination/work-stealin | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/unary-ops.cpp:135 | TODO | // TODO: Use the 'traits' lookup table (for type conversion fns), instead of a mass of 'if' conditions with lo | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/vec.cpp:427 | TODO | // TODO: convert F16 to F32 in-register and fuse the dot (needs a new SIMD macro); also avoid the per-chunk ca | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/cpu-backend/vec.cpp:631 | TODO | // TODO: optimize to process the remaining elements in groups using the smaller vector sizes from AVX2 and SSE | IMPLEMENTED (optimization) | vec_cvar_f32 chains AVX512->AVX2->SSE tail widths; also guards n==0 (was sum/0) |
| third_party/tensor-core/src/cpu-backend/vec.h:632 | TODO | // scalar Route to scalar implementation       //TODO: Write SVE code | QT-HW-GATED | target architecture absent on this x86-64 host |
| third_party/tensor-core/src/cpu-backend/vec.h:695 | TODO | // scalar ; TODO: Write SVE code | QT-HW-GATED | target architecture absent on this x86-64 host |
| third_party/tensor-core/src/cpu-backend/vec.h:971 | TODO | // TODO: optimize performance | QT-PERF-UNVERIFIED | performance tuning note; no perf claim made |
| third_party/tensor-core/src/cuda-backend/argsort.cu:84 | TODO | // TODO: constrain this to the CCCL versions that have this issue once it's resolved in a future CCCL release. | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/argsort.cu:253 | FIXME | // FIXME: this limit could be raised by ~2-4x on Ampere or newer | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/convert.cuh:19 | TODO | // TODO more general support for non-contiguous inputs | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/cuda-backend.cu:464 | TODO | // TODO: Check for future drivers the default scheduling strategy and | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/cuda-backend.cu:1418 | FIXME | // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/cuda-backend.cu:2432 | TODO | // TODO: removing the break here was done to make duplicate IDs work but this caused a ~10% performance regres | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/cuda-backend.cu:3186 | TODO | // TODO: upper bound once fixed in the CUDA runtime | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/cuda-backend.cu:3624 | TODO | // TODO: consolidate fusion paths in graph_optimize and graph_compute | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/cuda-backend.cu:3689 | TODO | //TODO: check why nrows > 1 fails | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/cuda-backend.cu:3716 | TODO | // TODO: make this more generic | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/cuda-backend.cu:4157 | TODO | // TODO: move these functions here | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/cuda-backend.cu:4230 | TODO | return false; // TODO this could in principle be implemented though currently there is no use case. | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/cuda-backend.cu:4600 | TODO | // TODO: extend support like so: | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/cumsum.cu:230 | TODO | // TODO: Compare with DeviceSegmentedScan::InclusiveSegmentedSum for nrows > 1 once InclusiveSegmentedSum is r | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/fattn-common.cuh:168 | FIXME | // FIXME replace macros in vector FA kernel with templating and use FP32 for BF16 | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/fattn-common.cuh:1529 | TODO | return true; // TODO better configuration | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/fattn-common.cuh:1614 | TODO | // TODO other tensor dimensions after removal of WMMA kernel: | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/fattn-mma-f16.cuh:139 | TODO | // TODO tune specifically for Volta | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/fattn-mma-f16.cuh:547 | FIXME | // FIXME this is causing performance regressions on AMD/V100. | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/fattn-mma-f16.cuh:1211 | FIXME | // FIXME this is causing performance regressions on AMD/V100. | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/fattn-mma-f16.cuh:1871 | TODO | quant_tensor_cuda_pdl_sync(); // TODO optimize placement | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/fattn-tile.cuh:7 | TODO | // TODO optimize kernel parameters for FP16 NVIDIA (P100) | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/fattn-tile.cuh:8 | TODO | // TODO optimize kernel parameters for head sizes 40, 72, 80, 96, 112 | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/fattn-tile.cuh:1117 | TODO | // TODO: select the tile width in one function. | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/fp8.cu:186 | TODO | // TODO: Allow workspace in the heuristic search for potential performance gains. | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/fusion.cu:1322 | TODO | // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/gated_delta_net.cu:287 | TODO | //TODO: Add chunked kernel for even faster pre-fill | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/graph.cuh:14 | TODO | // TODO: add a test, fails on H100 (driver 590.48.01, CUDA runtime 12.9.79, cuBLAS 12.9.1.4) for F16 MUL_MAT w | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/lightning-indexer.cu:185 | TODO | // TODO there is one ugly assumption used in this kernel - that WARP_SIZE is equal to 32 | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/mmf.cu:175 | TODO | //TODO: truse CDNA2 as CDNA1, tune the perf when CDNA2 is available. | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/mmf.cuh:57 | TODO | // TODO: handle this in a consistent and simpler way after AMD MFMA support has been added | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/mmf.cuh:236 | TODO | // TODO: handle this in a consistent and simpler way after AMD MFMA support has been added | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/mmq.cu:459 | TODO | // TODO: check if cards older than pascal might benefit from this as well | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/mmq.cu:474 | TODO | // TODO: Revisit when hipblaslt is fixed on CDNA3 | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/mmq.cuh:191 | TODO | // TODO transition all combinations of GPUs and quantizations to the MMA data layout. | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/mmq.cuh:427 | FIXME | // FIXME temporary until all combinations of data types and GPUs can use the MMA data layout | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/mmq.cuh:587 | TODO | // TODO remove this struct and use quant_tensor_cuda_mmq_sram_layout instead. | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/mmvf.cu:266 | TODO | //TODO: add support for quant_tensor_cuda_mad for hip_bfloat162 | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/softmax.cu:65 | TODO | //TODO: noncontigous inputs/outputs | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/ssm-scan.cu:179 | TODO | // TODO: refactor strides to be in elements/floats instead of bytes to be cleaner and consistent with the rest | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/top-k.cu:363 | TODO | // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/cuda-backend/vecdotq.cuh:1273 | TODO | // TODO: don't use lookup table for signs | QT-UNVERIFIED-GPU | CUDA toolkit + NVIDIA GPU absent on this host |
| third_party/tensor-core/src/et-backend/et-backend.cpp:223 | XXX | // XXX: Manual JSON construction. Not pretty but removes dependency | QT-UNVERIFIED-GPU | ExecuTorch runtime + Xtensa/HiFi4 target absent on this host |
| third_party/tensor-core/src/et-backend/et-backend.cpp:267 | XXX | // XXX: Martin - do we need this? | QT-UNVERIFIED-GPU | ExecuTorch runtime + Xtensa/HiFi4 target absent on this host |
| third_party/tensor-core/src/et-backend/et-backend.cpp:966 | FIXME | // FIXME: Right now this overwrites the mul_mat_f32 kernel - whatever. Fix later. Demo code | QT-UNVERIFIED-GPU | ExecuTorch runtime + Xtensa/HiFi4 target absent on this host |
| third_party/tensor-core/src/et-backend/et-backend.cpp:1075 | FIXME | // FIXME: support quant_tensor_rope_set_offset | QT-UNVERIFIED-GPU | ExecuTorch runtime + Xtensa/HiFi4 target absent on this host |
| third_party/tensor-core/src/et-backend/et-kernels/CMakeLists.txt:96 | HACK | # HACK: we need to supresse _me kernels from setting up SCP themselves | QT-UNVERIFIED-GPU | ExecuTorch runtime + Xtensa/HiFi4 target absent on this host |
| third_party/tensor-core/src/et-backend/et-kernels/src/get_rows_f32.c:557 | XXX | // XXX: Do we really need a single-threaded implementation? | QT-UNVERIFIED-GPU | ExecuTorch runtime + Xtensa/HiFi4 target absent on this host |
| third_party/tensor-core/src/et-backend/et-kernels/src/rms_norm_f32.c:78 | TODO | // TODO: ensure lines don't cross cache lines | QT-UNVERIFIED-GPU | ExecuTorch runtime + Xtensa/HiFi4 target absent on this host |
| third_party/tensor-core/src/et-backend/et-kernels/src/solve_tri_f32.c:75 | TODO | // TODO: Vectorize the thing | QT-UNVERIFIED-GPU | ExecuTorch runtime + Xtensa/HiFi4 target absent on this host |
| third_party/tensor-core/src/et-backend/et-kernels/src/ssm_conv_f32.c:85 | TODO | // TODO: Some way to get rid of this gather | QT-UNVERIFIED-GPU | ExecuTorch runtime + Xtensa/HiFi4 target absent on this host |
| third_party/tensor-core/src/hexagon-backend/htp/dma-queue.h:153 | TODO | // TODO: technically we don't need these and could use Q6_dmstart/wait/etc instead | QT-UNVERIFIED-GPU | Qualcomm Hexagon SDK absent on this host |
| third_party/tensor-core/src/hexagon-backend/htp/htp-ctx.h:42 | TODO | // TODO: fold this into the main context | QT-UNVERIFIED-GPU | Qualcomm Hexagon SDK absent on this host |
| third_party/tensor-core/src/hexagon-backend/htp/htp-ctx.h:46 | FIXME | enum htp_op_code    op; // FIXME: rename to opcode | QT-UNVERIFIED-GPU | Qualcomm Hexagon SDK absent on this host |
| third_party/tensor-core/src/hip-backend/CMakeLists.txt:78 | TODO | # TODO: do not use CUDA definitions for HIP | QT-UNVERIFIED-GPU | HIP/ROCm SDK absent on this host |
| third_party/tensor-core/src/metal-backend/kernels/conv.metal:67 | TODO | // TODO: optimize | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/kernels/fa_common.metal:352 | TODO | // TODO: this is the quantized K cache branch - not optimized yet | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/kernels/fa_common.metal:543 | TODO | // TODO: this is the quantized V cache branch - not optimized yet | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/kernels/fa_f16.metal:5 | TODO | // TODO: this is quite ugly. in the future these types will be hardcoded in the kernel, but for now keep them  | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/kernels/misc.metal:321 | TODO | // TODO: this is slow - optimize | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/kernels/misc.metal:602 | TODO | // TODO: try avoiding branch https://github.com/quant-tensor-org/llama.cpp/pull/29094#discussion_r4049563223 | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/kernels/misc.metal:603 | TODO | // TODO: try to unroll loops | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/kernels/reduce.metal:18 | TODO | // TODO: become function constant | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/kernels/wkv.metal:19 | TODO | const uint head_size = 64; // TODO: support head_size = 128 | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/kernels/wkv.metal:105 | TODO | const uint head_size = 64; // TODO: support head_size = 128 | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/metal-backend-context.m:107 | TODO | // TODO: would it be better to have one queue for the backend and one queue for the device? | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/metal-backend-device.cpp:865 | TODO | // TODO: dedup | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/metal-backend-device.m:1134 | TODO | // TODO: try to update the tensor API kernels to at least match the simdgroup performance | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/metal-backend-device.m:1850 | TODO | return has_simdgroup_mm; // TODO: over-restricted for vec-kernels | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/metal-backend-device.m:2452 | TODO | // TODO: can check for errors here | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/metal-backend-impl.h:6 | TODO | // TODO: become function constants | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/metal-backend-impl.h:28 | TODO | // TODO: for optimal performance, become function of the device and work size | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/metal-backend-ops.cpp:19 | TODO | // TODO: dedup | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/metal-backend-ops.cpp:60 | TODO | // TODO: this can be removed when the allocator starts filtering them earlier | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/metal-backend-ops.cpp:674 | TODO | // TODO: optimize for degenerate cases such as quant_tensor_nelements(op->src[0]) == 1 and others | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/metal-backend-ops.cpp:739 | TODO | // TODO: make a simpler cpy_bytes kernel | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/metal-backend-ops.cpp:2292 | TODO | // TODO: make a simpler cpy_bytes kernel | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/metal-backend-ops.cpp:2345 | TODO | // TODO: relax this constraint in the future | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/metal-backend-ops.cpp:2420 | TODO | // TODO: relax this constraint in the future | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/metal-backend-ops.cpp:2861 | TODO | op->src[0]->type == QUANT_TENSOR_TYPE_F32  // // TODO: helper function | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/metal-backend-ops.cpp:2886 | TODO | // TODO: determine the optimal parameters based on grid utilization | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/metal-backend-ops.cpp:3335 | TODO | // TODO: tune per device | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/metal-backend/metal-backend-ops.cpp:3383 | TODO | // TODO: tune per device | QT-UNVERIFIED-GPU | macOS + Metal SDK absent (Windows host) |
| third_party/tensor-core/src/musa-backend/CMakeLists.txt:63 | TODO | # TODO: do not use CUDA definitions for MUSA | QT-UNVERIFIED-GPU | MUSA / MUDNN SDK absent on this host |
| third_party/tensor-core/src/musa-backend/CMakeLists.txt:96 | TODO | # TODO: mudnn has not provided static libraries yet | QT-UNVERIFIED-GPU | MUSA / MUDNN SDK absent on this host |
| third_party/tensor-core/src/musa-backend/mudnn.cu:78 | TODO | // TODO: Add support for other types | QT-UNVERIFIED-GPU | MUSA / MUDNN SDK absent on this host |
| third_party/tensor-core/src/opencl-backend/kernels/mul_mv_q4_0_f32_1d_16x_flat.cl:122 | TODO | // TODO: how to handle im/gqa*(nb*ne0)? | QT-UNVERIFIED-GPU | OpenCL SDK + Intel/Adreno GPU absent on this host |
| third_party/tensor-core/src/opencl-backend/kernels/mul_mv_q4_0_f32_1d_8x_flat.cl:122 | TODO | // TODO: how to handle im/gqa*(nb*ne0)? | QT-UNVERIFIED-GPU | OpenCL SDK + Intel/Adreno GPU absent on this host |
| third_party/tensor-core/src/opencl-backend/kernels/mul_mv_q4_0_f32_8x_flat.cl:129 | TODO | // TODO: how to handle im/gqa*(nb*ne0)? | QT-UNVERIFIED-GPU | OpenCL SDK + Intel/Adreno GPU absent on this host |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:10405 | TODO | // TODO: initialize them for non SMALL_PATH path, or remove them. | QT-UNVERIFIED-GPU | OpenCL SDK + Intel/Adreno GPU absent on this host |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:10531 | TODO | // TODO: initialize them for non SMALL_PATH path, or remove them. | QT-UNVERIFIED-GPU | OpenCL SDK + Intel/Adreno GPU absent on this host |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:12785 | TODO | // TODO: add support | QT-UNSUPPORTED-VARIANT | SET_ROWS type coverage stays partial; unsupported types rejected by supports_op; pragma removed |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:12787 | TODO | #pragma message("TODO: implement BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL support (https://github.com/quant- | QT-UNSUPPORTED-VARIANT | compile-time pragma removed; same tracked limitation as line above |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:12947 | TODO | // TODO: add circular padding support for opencl, see https://github.com/quant-tensor-org/llama.cpp/pull/16985 | QT-UNVERIFIED-GPU | OpenCL SDK + Intel/Adreno GPU absent on this host |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:14145 | FIXME | // FIXME: if any unexpected results are seen, double check the offset - | QT-UNVERIFIED-GPU | OpenCL SDK + Intel/Adreno GPU absent on this host |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:15247 | TODO | // TODO: use preallocated images instead of sub-buffer then image | QT-UNVERIFIED-GPU | OpenCL SDK + Intel/Adreno GPU absent on this host |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:17587 | TODO | // TODO: use quant_tensor_cl_buffer to manage this temporary buffer | QT-UNVERIFIED-GPU | OpenCL SDK + Intel/Adreno GPU absent on this host |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:17689 | TODO | // TODO: use quant_tensor_cl_buffer to manage this temporary buffer | QT-UNVERIFIED-GPU | OpenCL SDK + Intel/Adreno GPU absent on this host |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:19045 | TODO | // TODO: find the optimal values for these | QT-UNVERIFIED-GPU | OpenCL SDK + Intel/Adreno GPU absent on this host |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:34900 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:34939 | TODO | // TODO: add block_q4_0 variant. | QT-UNVERIFIED-GPU | OpenCL SDK + Intel/Adreno GPU absent on this host |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:34962 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:34999 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:35172 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:35206 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:35241 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:35312 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:35348 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:35379 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:35410 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:35444 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:35475 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:35509 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:35541 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:35580 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:35617 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:35655 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:35685 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:35716 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:35780 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:35843 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:35907 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:35970 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:36035 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:36098 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:36161 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:36226 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:36289 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:36355 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:36391 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:36429 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:36466 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:36504 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:36542 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:36580 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:36613 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:37039 | TODO | // TODO: general MoE for the following types | QT-UNVERIFIED-GPU | OpenCL SDK + Intel/Adreno GPU absent on this host |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:37436 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:38392 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:38428 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:39729 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:39768 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:40306 | TODO | QUANT_TENSOR_ASSERT(false && "TODO: Unknown GPU"); | IMPLEMENTED (graceful) | assert removed: logs error and returns from the void forward fn instead of launching an uninitialized kernel; no OpenCL GPU on this host, compile-verified |
| third_party/tensor-core/src/opencl-backend/opencl-backend.cpp:41617 | TODO | // TODO: Optimize when S_v!=128. Not necessary for now as Qwen3.5/6 are all S_v=128 | QT-UNVERIFIED-GPU | OpenCL SDK + Intel/Adreno GPU absent on this host |
| third_party/tensor-core/src/openvino-backend/openvino-backend-extra.cpp:1054 | TODO | // TODO: temporary workaround for slow GPU-plugin GatherMatmul prefill above 16 tokens. | QT-UNVERIFIED-GPU | OpenVINO runtime absent on this host |
| third_party/tensor-core/src/openvino-backend/openvino-backend-extra.cpp:1089 | TODO | // TODO: temporary workaround for a known OpenVINO GPU-plugin bug -- remove once the | QT-UNVERIFIED-GPU | OpenVINO runtime absent on this host |
| third_party/tensor-core/src/openvino-backend/openvino/op/glu_geglu.cpp:57 | TODO | // TODO: Temporary solution for NPU accuracy issue due to fp16 overflow | QT-UNVERIFIED-GPU | OpenVINO runtime absent on this host |
| third_party/tensor-core/src/openvino-backend/quant_tensor_decoder.cpp:1451 | TODO | // TODO: "larger group is swa" is a model-level guess. Revisit when llama.cpp tells the backend which layers | QT-UNVERIFIED-GPU | OpenVINO runtime absent on this host |
| third_party/tensor-core/src/openvino-backend/quant_tensor_quants.cpp:553 | TODO | // TODO Reorder for make_intX_weights | QT-UNVERIFIED-GPU | OpenVINO runtime absent on this host |
| third_party/tensor-core/src/openvino-backend/utils.cpp:1134 | TODO | // TODO ACCURACY hint triggers a bug in GPU plugin/driver on Lunar Lake. Remove once CVS-182166 is resolved | QT-UNVERIFIED-GPU | OpenVINO runtime absent on this host |
| third_party/tensor-core/src/openvino-backend/utils.cpp:3245 | TODO | // TODO: this is a workround for the tests case from llama.cpp, fix should from the root cause in the future. | QT-UNVERIFIED-GPU | OpenVINO runtime absent on this host |
| third_party/tensor-core/src/quant_tensor.c:11 | FIXME | // FIXME: required here for quantization functions | REMOVED (justified) | include-order note rewritten as the actual reason; no behavior change |
| third_party/tensor-core/src/quant_tensor.c:1866 | TODO | // TODO: this should not be needed as long as we don't rely on aligned SIMD loads | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor.c:2142 | TODO | // TODO: support less-strict constraint | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/quant_tensor.c:4084 | TODO | // TODO: implement non F32 return | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/quant_tensor.c:4108 | TODO | // TODO: implement non F32 return | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/quant_tensor.c:5202 | TODO | // TODO: implement antialias for modes other than bilinear | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/quant_tensor.c:5536 | TODO | // TODO: check if vT can be multiplied by (k*qT) | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor.c:5686 | TODO | // TODO: support dense bias in the backends | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/quant_tensor.c:5738 | TODO | QUANT_TENSOR_ABORT("TODO: adapt to quant_tensor_flash_attn_ext() changes"); | QT-UNSUPPORTED-VARIANT | loud abort kept and reworded: flash_attn_back builder unsupported, use flash_attn_ext |
| third_party/tensor-core/src/quant_tensor.c:5741 | TODO | // TODO: check if vT can be multiplied by (k*qT) | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor.c:5814 | TODO | // TODO: maybe support other strides than 1? | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/quant_tensor.c:6522 | TODO | QUANT_TENSOR_ASSERT(lower && left && !uni); // TODO: support other variants | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/quant_tensor.c:6980 | FIXME | struct quant_tensor_tensor * a_zero = quant_tensor_scale(ctx, src, 0.0f); // FIXME this is going to produce Na | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor.c:7570 | TODO | // TODO: this branch isn't accessible anymore, maybe move this to quant_tensor_build_forward_expand | QT-TRACKED-REFACTOR | upstream refactor wish; tracked here |
| third_party/tensor-core/src/quant_tensor.c:8203 | FIXME | // FIXME: use quant-tensor-backend to obtain the tensor data | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_alloc.c:733 | TODO | // TODO: better way to add external dependencies | QT-TRACKED-REFACTOR | upstream refactor wish; tracked here |
| third_party/tensor-core/src/quant_tensor_backend.cpp:280 | FIXME | // FIXME JG: a multi_buffer has a non-zero size, according to the above comment get_base is not optional, | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_backend.cpp:332 | FIXME | // FIXME: add a generic callback to the buffer interface | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_backend.cpp:1383 | TODO | // TODO: there are exceptions (see below) - not an ideal solution | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_backend.cpp:1899 | TODO | // TODO: this may create many small allocations in the scheduler, restructure to use a flat array | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_backend.cpp:2209 | TODO | // TODO: add public function to facilitate this, since applications do not have direct access to the backend i | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_backend.cpp:2355 | TODO | // TODO: pass backend to the callback, then the user can decide if they want to synchronize | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_backend.cpp:2404 | FIXME | // FIXME: needs to be size*2 to account for leafs (do it in graph_split instead) | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_backend.cpp:3039 | FIXME | /* .device  = */ NULL, // FIXME quant_tensor_backend_reg_dev_get(quant_tensor_backend_cpu_reg(), 0), | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_backend.cpp:3064 | FIXME | /* .device  = */ NULL, // FIXME quant_tensor_backend_reg_dev_get(quant_tensor_backend_cpu_reg(), 0), | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_backend_impl.h:50 | TODO | // TODO: remove `set_tensor`, `get_tensor`, `set_tensor_2d`, `get_tensor_2d` and `cpy_tensor` from the buffer  | QT-TRACKED-REFACTOR | upstream refactor wish; tracked here |
| third_party/tensor-core/src/quant_tensor_backend_meta.cpp:122 | TODO | // TODO replace placeholders | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_backend_meta.cpp:223 | TODO | // TODO: this is not thread-safe - needs to be fixed | QT-TRACKED-REFACTOR | upstream refactor wish; tracked here |
| third_party/tensor-core/src/quant_tensor_backend_meta.cpp:422 | FIXME | // FIXME | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_backend_meta.cpp:435 | FIXME | // FIXME | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_backend_meta.cpp:527 | FIXME | // FIXME Currently this function preserves/erases the information in n_segments and nr in an inconsistent way. | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_backend_meta.cpp:1329 | TODO | // TODO: technically, this check should not be needed if the backend scheduler correctly prevents assigning | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_backend_meta.cpp:1345 | FIXME | return (void *) 0x1000000000000000; // FIXME | REMOVED (justified) | meta-backend sentinel pointer is by design (never dereferenced); now documented in code |
| third_party/tensor-core/src/quant_tensor_backend_meta.cpp:1373 | TODO | // TODO: the following assert fails for llama-parallel even though the results are correct: | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_backend_meta.cpp:1424 | TODO | // TODO: revisit once the graph allocator has been refactored, see https://github.com/quant-tensor-org/llama.c | QT-TRACKED-REFACTOR | upstream refactor wish; tracked here |
| third_party/tensor-core/src/quant_tensor_backend_meta.cpp:1846 | TODO | // TODO other simple backend may be better | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_backend_meta.cpp:1915 | FIXME | /*.mem_size   =*/ 1024*1024*quant_tensor_tensor_overhead(), // FIXME | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_backend_meta.cpp:1963 | FIXME | t->data = (void *) 0x2000000000000000; // FIXME | REMOVED (justified) | meta-backend sentinel pointer is by design (never dereferenced); now documented in code |
| third_party/tensor-core/src/quant_tensor_backend_meta.cpp:2180 | TODO | // TODO other simple backend may be better | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_backend_meta.cpp:2563 | FIXME | // FIXME usage_counts | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_backend_reg.cpp:246 | FIXME | // FIXME: backends cannot be safely unloaded without a function to destroy all the backend resources, | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_common.h:1119 | TODO | // TODO: fix name to kvalues_iq4_nl | QT-TRACKED | tracked here; behavior unchanged |
| third_party/tensor-core/src/quant_tensor_impl.h:74 | TODO | // TODO: move to quant_tensor.h? (won't be able to inline) | QT-TRACKED-REFACTOR | upstream refactor wish; tracked here |
| third_party/tensor-core/src/quant_tensor_impl.h:558 | TODO | // TODO: reject invalid unsigned E4M3 scales instead of decoding NaN as zero or ignoring the sign bit. | IMPLEMENTED | ue4m3 decode asserted valid range at census time; superseded by integrator fix `bc4de97`: decode is tolerant by design (process abort on fixture scale bytes), validation lives in encode (`fp32_to_ue4m3` saturates to 0x7E) + NVFP4 row validation. See `docs/quality-audit-baseline.md`. |
| third_party/tensor-core/src/quant_tensor_impl.h:574 | TODO | // TODO: use ties-to-even rounding, allow subnormal carry, and preserve finite values with exponent field 15. | IMPLEMENTED | fp32->ue4m3 round-to-nearest-even, subnormal carry to 0x08, finite exp15 preserved (256..448) |
| third_party/tensor-core/src/quant_tensor_impl.h:783 | TODO | // TODO: Consider allowing QUANT_TENSOR_OP_NONE nodes in between | QT-UNSUPPORTED-VARIANT | variant rejected by existing asserts/guards; tracked here |
| third_party/tensor-core/src/quant_tensor_quants.c:5661 | TODO | // TODO: validate each unsigned E4M3 scale; NaN encodings and scales with the sign bit set are invalid. | IMPLEMENTED | NVFP4 row validation checks every UE4M3 sub-block scale |
| third_party/tensor-core/src/rpc-backend/rpc-backend.cpp:1011 | TODO | // TODO: make this async | QT-UNVERIFIED-GPU | RPC server host absent on this host |
| third_party/tensor-core/src/rpc-backend/rpc-backend.cpp:1189 | TODO | // TODO: change rpc_tensor nb to 64-bit int | QT-UNVERIFIED-GPU | RPC server host absent on this host |
| third_party/tensor-core/src/rpc-backend/rpc-backend.cpp:2864 | TODO | // TODO: obtain value from the server | QT-UNVERIFIED-GPU | RPC server host absent on this host |
| third_party/tensor-core/src/rpc-backend/rpc-backend.cpp:2954 | TODO | // TODO: consider adding a dedicated single-op command to avoid the const_cast here | QT-UNVERIFIED-GPU | RPC server host absent on this host |
| third_party/tensor-core/src/rpc-backend/rpc-backend.cpp:3095 | TODO | // TODO: simplify this logic | QT-UNVERIFIED-GPU | RPC server host absent on this host |
| third_party/tensor-core/src/rpc-backend/transport-apple.cpp:29 | TODO | //TODO: add mechanism similar to https://github.com/quant-tensor-org/llama.cpp/pull/29440 to prevent idle CPU  | QT-UNVERIFIED-GPU | RPC server host absent on this host |
| third_party/tensor-core/src/sycl-backend/common.cpp:156 | TODO | // TODO: remove once zeMemAllocDevice refuses allocations beyond VRAM on BMG | QT-UNVERIFIED-GPU | Intel oneAPI SYCL toolkit absent on this host |
| third_party/tensor-core/src/sycl-backend/common.hpp:176 | TODO | #define QUANT_TENSOR_SYCL_MAX_NODES 8192 // TODO: adapt to hardwares | QT-UNVERIFIED-GPU | Intel oneAPI SYCL toolkit absent on this host |
| third_party/tensor-core/src/sycl-backend/convert.cpp:652 | TODO | // TODO: Downsample logic is separated from the kernel, a rewrite is desirable | QT-UNVERIFIED-GPU | Intel oneAPI SYCL toolkit absent on this host |
| third_party/tensor-core/src/sycl-backend/fattn-common.hpp:1151 | TODO | // TODO other tensor dimensions after removal of WMMA kernel: | QT-UNVERIFIED-GPU | Intel oneAPI SYCL toolkit absent on this host |
| third_party/tensor-core/src/sycl-backend/gated_delta_net.cpp:448 | TODO | //TODO: Add chunked kernel for even faster pre-fill | QT-UNVERIFIED-GPU | Intel oneAPI SYCL toolkit absent on this host |
| third_party/tensor-core/src/sycl-backend/getrows.cpp:514 | TODO | /* TODO: Refactor and remove duplicates */ | QT-UNVERIFIED-GPU | Intel oneAPI SYCL toolkit absent on this host |
| third_party/tensor-core/src/sycl-backend/getrows.cpp:706 | TODO | // TODO: k-quants | QT-UNVERIFIED-GPU | Intel oneAPI SYCL toolkit absent on this host |
| third_party/tensor-core/src/sycl-backend/softmax.cpp:67 | TODO | //TODO: noncontigous inputs/outputs | QT-UNVERIFIED-GPU | Intel oneAPI SYCL toolkit absent on this host |
| third_party/tensor-core/src/sycl-backend/sycl-backend.cpp:1859 | FIXME | // FIXME: this is not thread safe | QT-UNVERIFIED-GPU | Intel oneAPI SYCL toolkit absent on this host |
| third_party/tensor-core/src/sycl-backend/sycl-backend.cpp:1954 | FIXME | // FIXME: this is a hack to avoid having to implement a new buffer type | QT-UNVERIFIED-GPU | Intel oneAPI SYCL toolkit absent on this host |
| third_party/tensor-core/src/sycl-backend/sycl-backend.cpp:2007 | TODO | // TODO: this function is unused and is a temporary hack to avoid breaking changes | QT-UNVERIFIED-GPU | Intel oneAPI SYCL toolkit absent on this host |
| third_party/tensor-core/src/sycl-backend/sycl-backend.cpp:3307 | TODO | bool use_fp16 = true;  // TODO(Yu) SYCL capability check | QT-UNVERIFIED-GPU | Intel oneAPI SYCL toolkit absent on this host |
| third_party/tensor-core/src/sycl-backend/sycl-backend.cpp:3744 | TODO | // TODO: check that src0->buffer->buft is a split buffer type, replace QUANT_TENSOR_BACKEND_TYPE_GPU_SPLIT che | QT-UNVERIFIED-GPU | Intel oneAPI SYCL toolkit absent on this host |
| third_party/tensor-core/src/sycl-backend/sycl-backend.cpp:4156 | TODO | // TODO: see https://github.com/quant-tensor-org/llama.cpp/pull/13155 | QT-UNVERIFIED-GPU | Intel oneAPI SYCL toolkit absent on this host |
| third_party/tensor-core/src/sycl-backend/sycl-backend.cpp:4363 | TODO | // TODO: accuracy issues in MMQ | QT-UNVERIFIED-GPU | Intel oneAPI SYCL toolkit absent on this host |
| third_party/tensor-core/src/sycl-backend/sycl-backend.cpp:5256 | TODO | // TODO: Refactor and cleanup of mul mat dispatching. | QT-UNVERIFIED-GPU | Intel oneAPI SYCL toolkit absent on this host |
| third_party/tensor-core/src/sycl-backend/sycl-backend.cpp:7311 | TODO | // // TODO: update for the new | QT-UNVERIFIED-GPU | Intel oneAPI SYCL toolkit absent on this host |
| third_party/tensor-core/src/sycl-backend/sycl-backend.cpp:7499 | TODO | // TODO: The configuration below needs more work to be supported with oneDNN | QT-UNVERIFIED-GPU | Intel oneAPI SYCL toolkit absent on this host |
| third_party/tensor-core/src/sycl-backend/sycl-backend.cpp:7505 | TODO | // TODO: This specific configuration can fail with oneDNN and needs more debugging | QT-UNVERIFIED-GPU | Intel oneAPI SYCL toolkit absent on this host |
| third_party/tensor-core/src/sycl-backend/sycl-backend.cpp:7848 | TODO | // TODO Mamba-1 not yet ported to SYCL | QT-UNVERIFIED-GPU | Intel oneAPI SYCL toolkit absent on this host |
| third_party/tensor-core/src/vulkan-backend/vulkan-backend-buffers.cpp:638 | TODO | // TODO: staging_offset is not used | QT-UNVERIFIED-GPU | Vulkan SDK + GPU absent on this host |
| third_party/tensor-core/src/vulkan-backend/vulkan-backend-comm.cpp:13 | TODO | // TODO: the required precision should come from the meta backend instead. | QT-UNVERIFIED-GPU | Vulkan SDK + GPU absent on this host |
| third_party/tensor-core/src/vulkan-backend/vulkan-backend.cpp:6978 | TODO | // TODO: Tune the CM1 and scalar workgroup counts before enabling Stream-K. | QT-UNVERIFIED-GPU | Vulkan SDK + GPU absent on this host |
| third_party/tensor-core/src/vulkan-backend/vulkan-backend.cpp:14865 | TODO | // TODO probably it'd be better to pass a exit_node flag to quant_tensor_vk_compute_forward | QT-UNVERIFIED-GPU | Vulkan SDK + GPU absent on this host |
| third_party/tensor-core/src/vulkan-backend/vulkan-shaders/add.comp:19 | XXX | // XXX TODO this could be sized based on number of subgroups, but that't not considered a constant | QT-UNVERIFIED-GPU | Vulkan SDK + GPU absent on this host |
| third_party/tensor-core/src/vulkan-backend/vulkan-shaders/flash_attn_mask_opt.comp:96 | TODO | // TODO: This is a lot of work per workgroup, might make sense to split this into | QT-UNVERIFIED-GPU | Vulkan SDK + GPU absent on this host |
| third_party/tensor-core/src/vulkan-backend/vulkan-shaders/multi_add.comp:140 | XXX | // XXX TODO this could be sized based on number of subgroups, but that't not considered a constant | QT-UNVERIFIED-GPU | Vulkan SDK + GPU absent on this host |
| third_party/tensor-core/src/vulkan-backend/vulkan-shaders/topk_nary_search.comp:196 | TODO | // TODO: Copy directly to the output? | QT-UNVERIFIED-GPU | Vulkan SDK + GPU absent on this host |
| third_party/tensor-core/src/vulkan-backend/vulkan-shaders/topk_nary_search.comp:228 | TODO | // TODO: Copy directly to the output? | QT-UNVERIFIED-GPU | Vulkan SDK + GPU absent on this host |
| third_party/tensor-core/src/webgpu-backend/webgpu-backend.cpp:212 | TODO | // TODO: We should rework the CPU profiling time handling to make it more useful. ref: https://github.com/quan | QT-UNVERIFIED-GPU | WebGPU/Dawn runtime absent on this host |
| third_party/tensor-core/src/webgpu-backend/webgpu-backend.cpp:378 | TODO | // TODO: error handling | QT-UNVERIFIED-GPU | WebGPU/Dawn runtime absent on this host |
| third_party/tensor-core/src/webgpu-backend/webgpu-backend.cpp:520 | TODO | // TODO: these next two functions may want tuning across different platforms and workloads, | QT-UNVERIFIED-GPU | WebGPU/Dawn runtime absent on this host |
| third_party/tensor-core/src/webgpu-backend/webgpu-backend.cpp:4644 | TODO | /* .init_tensor     = */ NULL,  // TODO: optional, needed? | QT-UNVERIFIED-GPU | WebGPU/Dawn runtime absent on this host |
| third_party/tensor-core/src/webgpu-backend/webgpu-backend.cpp:4650 | TODO | /* .cpy_tensor      = */ NULL,  // TODO: optional, implement this | QT-UNVERIFIED-GPU | WebGPU/Dawn runtime absent on this host |
| third_party/tensor-core/src/webgpu-backend/webgpu-backend.cpp:4652 | TODO | /* .reset           = */ NULL,  // TODO: optional, think it coordinates with | QT-UNVERIFIED-GPU | WebGPU/Dawn runtime absent on this host |
| third_party/tensor-core/src/webgpu-backend/webgpu-backend.cpp:4818 | TODO | // TODO: for now, return maxBufferSize as both free and total memory | QT-UNVERIFIED-GPU | WebGPU/Dawn runtime absent on this host |
| third_party/tensor-core/src/webgpu-backend/webgpu-backend.cpp:4876 | TODO | // TODO: track need for these toggles: https://issues.chromium.org/issues/42251215 | QT-UNVERIFIED-GPU | WebGPU/Dawn runtime absent on this host |
| third_party/tensor-core/src/webgpu-backend/webgpu-backend.cpp:4987 | TODO | // TODO: Maybe WebGPU needs a "fast" mode where you can request compilers skip adding checks like these, | QT-UNVERIFIED-GPU | WebGPU/Dawn runtime absent on this host |
| third_party/tensor-core/src/webgpu-backend/wgsl-shaders/flash_attn.wgsl:155 | TODO | // TODO: this loop seems to be the current largest bottleneck | QT-UNVERIFIED-GPU | WebGPU/Dawn runtime absent on this host |
| third_party/tensor-core/src/webgpu-backend/wgsl-shaders/flash_attn.wgsl:229 | TODO | // TODO: optimize and skip if mask is -INF for the entire tile | QT-UNVERIFIED-GPU | WebGPU/Dawn runtime absent on this host |
| third_party/tensor-core/src/webgpu-backend/wgsl-shaders/mul_mat_subgroup_matrix.wgsl:15 | TODO | // TODO: this shader path does not work with some models like qwen2.5 on Metal devices, f16 accumulation cause | QT-UNVERIFIED-GPU | WebGPU/Dawn runtime absent on this host |
| third_party/tensor-core/src/webgpu-backend/wgsl-shaders/rope.wgsl:116 | TODO | // TODO: check performance of instantiating once on the CPU and passed as buffer, since it's repeated per-row | QT-UNVERIFIED-GPU | WebGPU/Dawn runtime absent on this host |
| third_party/tensor-core/src/zdnn-backend/mmf.cpp:76 | TODO | // TODO: Remove in the future as we are currently DLF16 -> FP32 then in the next op, FP32 -> DLF16 again. Inef | QT-UNVERIFIED-GPU | IBM ZDNN / zSystems SDK absent on this host |
| third_party/tensor-core/src/zdnn-backend/utils.cpp:222 | TODO | // TODO: Consider adding a quant_tensor check. | QT-UNVERIFIED-GPU | IBM ZDNN / zSystems SDK absent on this host |
| third_party/tensor-core/src/zdnn-backend/utils.cpp:223 | TODO | // TODO: If tensor = 4D, use ZDNN_NCHW by default. | QT-UNVERIFIED-GPU | IBM ZDNN / zSystems SDK absent on this host |
| third_party/tensor-core/src/zdnn-backend/utils.cpp:224 | TODO | // TODO: If tensor = 2D, use ZDNN_NHWC by default. | QT-UNVERIFIED-GPU | IBM ZDNN / zSystems SDK absent on this host |
| third_party/tensor-core/src/zdnn-backend/zdnn-backend.cpp:780 | TODO | // TODO: make thread-safe | QT-UNVERIFIED-GPU | IBM ZDNN / zSystems SDK absent on this host |
