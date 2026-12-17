# KV / KV-Cache Audit — slice/kv-cache-full

Base: `a79dba6` (integrator `.ztmp/wt-slice-a`). Branch: `slice/kv-cache-full`.
Scope owned by this slice: quant-engine `KVCache` (+ paged/Q4/compressed
variants), mtmd text glue KV usage, server slot/seq lifecycle glue.
NOT owned (parallel `slice/kv-state`): `FusionExecutor` state write-back
(`src/model/arch_executor.cpp`) and server multi-token decode internals
(`src/model_server/model_shim_runtime.cpp` decode loop). One flagged
additive touch in the latter is listed under "Integrator flags".

Status legend: **real** = implemented and host-verified; **stub/missing** =
absent or placeholder; **gated** = blocked on a named external dependency
(no hardware gate exists for any item below — nothing here needs a GPU).

## Per-surface status

| # | Surface | Before @a79dba6 | After this slice |
|---|---------|-----------------|------------------|
| 1 | `quant::KVCache` float path (`include/quant/kv_cache.h`, `src/model/kv_cache.cpp`) | Real but unsafe: negative layer indexed `caches_[-1]` (UB), overflow silently truncated, no shape validation, `get_all` OOB on bad layer, `clear()`/`resize()` unlocked | **Real + verified**: loud-fail validation (layer/shape/capacity, state unchanged on throw), `append_at`, `drop_oldest`, multi-seq store |
| 2 | `KVCache` quantized path | **Broken**: append wrote token-major flat, `get_range` read head-major — multi-head round-trip scrambled; block scales misaligned on streaming appends | **Real + verified**: token-major storage, one FP8 scale per (pos,head) row; error ≤ row_max/127 proven in test |
| 3 | `KVCache` multi-seq | Missing (one sequence per object; callers keep `vector<KVCache>`) | **Real + verified**: `alloc_seq/free_seq/append_seq/get_range_seq/context_len_seq/clear_seq/truncate_seq/drop_oldest_seq` inside one cache; default-seq API unchanged |
| 4 | `KVCache` sliding window | Missing (no model in-tree consumes cache eviction; windows are mask-based, e.g. `Attention::forward` causal mask in `src/model/transformer.cpp`) | **Primitive real + verified**: `drop_oldest(n)` front-eviction with boundary tests. Deliberately NOT wired into Attention (mask semantics there need absolute positions; eviction rebases positions and callers must rebase RoPE offsets — documented in header) |
| 5 | `PagedKVCacheBase/4M/1T` (`src/model/kv_cache.cpp`) | Real for single-token appends; multi-token append flat-memcpy scrambled head/token layout and dropped tokens past the first block; `get_range`/`get_block` emitted token-major flat into head-major tensors; `flush_to_disk`/`load_from_disk()`/`unload_memory` called `*_locked` helpers without holding `async_mtx_`, racing the async worker | **Real + verified**: per-(token,head) scatter in append/get_range/get_block, multi-block spanning appends, locking via public wrappers. Existing `test_paged_kv_4m` passes (one test expectation corrected: `verify_retrieval` compares one token, the old test passed a whole block and only passed under the scrambled layout) |
| 6 | `Q4KVCache` (`kv_cache_quant4.*`) | Broken for `{1,H,S,D}` inputs: token-major flat assumed on both sides (incompatible with Tensor layout), K codebook stored only at block starts (partial chunks dequantized with wrong codebook), `current_pos` advanced past `max_seq_len` | **Real + verified**: head-major in/out, per-token codebooks, nibble-stream packing (odd per-token offsets safe), loud bounds |
| 7 | `CompressedKVCache` (`src/inference/inference_kv.cpp`) | Shared `seq_len_` counter mutated per append regardless of layer (lockstep layer appends landed in wrong slots); `get_k/get_v` returned length padded to multiple of 4 | **Real + verified**: per-layer positions, exact-length reads, loud layer/overflow checks |
| 8 | Quant-engine attention consumption (`Attention::forward`, `src/model/transformer.cpp`) | Real cached decode: `seq_start=context_len`, RoPE at absolute cache position, append, `get_all` | **Real + verified end-to-end**: step-wise decode == full-sequence forward **bitwise (max diff 0.0)** for MHA and GQA in `test_kv_cache_full`. Note: B=1 path derives RoPE offset from cache length, not the `positions` argument — callers must keep cache/pos in sync (generator does). `DenseModel::forward` throwaway cache was sized `num_heads` instead of KV heads (GQA corrupt); fixed in `src/model/model.cpp` |
| 9 | Executor KV/state inputs (`FusionExecutor::run`, `include/quant/arch_executor.h`) | **Missing**: no KV-cache named inputs in graph IR; builders feed current-batch K/V only (`build_attn(use_cache)` only renames the op; executor treats `kAttn`/`kAttnNoCache` identically). Recurrent `state_store` executes within a run only; no cross-run state get/set API | **Gated on kv-state** (owned there): exact needs listed below. Nothing faked here |
| 10 | mtmd text glue (`src/fusion_mtmd/fusion_mtmd_text_glue.cpp`) | Real via **full-history replay** (documented in file header): graphs have no KV inputs, so each `process()` replays from position 0. No position validation — re-processing a stored position silently duplicated history | **Real (replay) + verified**: replay kept (honest), seam/monotonicity validation added (clean `-1`), deserialize reserve bound, zero-fill removed. Equivalence proven bitwise: incremental == batched at pos 0 and at absolute offset 5 (RoPE), multi-seq interleaving isolated, in `test_fusion_mtmd_text_glue` |
| 11 | Server shim slot lifecycle (`src/model_server/model_shim_runtime.cpp` seq_*) | Bookkeeping only (runtime is stateless single-position; header documents "no KV-cache inputs, attention sees only current token"). Single `{min,max}` pair per seq: interior `seq_rm` silently dropped the high part → wrong `seq_pos_max` after speculative rewind/duplex discard | **Real + verified**: coalesced interval sets per seq; `seq_rm` splits, `seq_add` shifts subranges, `seq_cp` clips. Proven by `test_kv_server_lifecycle`: 3 requests on one context, interior-rm regression, reset honesty, bitwise-identical repeat logits |
| 12 | Server decode loop KV (multi-token incremental) | Missing by design (see #9/#11): GGUF path runs one recorded single-position graph per output token; non-output prompt positions never advance any cache | **Gated on kv-state** (owns decode loop). Needs #9 first |
| 13 | Sampler seq/pos tracking (`model_shim_sampling.cpp`, quant sampler) | No per-seq position state in shim sampler (per-position sampling via seam logits); quant-engine generators track positions via `KVCache::context_len` at call sites | Unchanged (no defect found); inventory only |
| 14 | Prefix/speculative consumers (`PrefixCache`, `SpeculativeDecoder::rewind_kv`, `KVCache::truncate`) | Real; `truncate` clamp semantics tested | Unchanged semantics; regression green (`test_inference_opt`, `test_kv_cache_full`) |

## Defects fixed in this slice

1. `KVCache`: negative-layer UB in `append`/`get_range`; `get_all` unchecked
   `caches_[layer]`; silent overflow truncation; missing shape validation;
   unlocked `clear()`/`resize()`; quantized layout mismatch (see #2);
   `resize()` allocated quantized buffers even in float mode.
2. `PagedKVCacheBase`: unlocked `*_locked` calls in flush/load/unload
   (async-worker race); multi-token append scrambling + block-boundary drop;
   `get_range`/`get_block` layout scramble.
3. `Q4KVCache`: layout incompatibility, codebook storage condition,
   `current_pos` overflow past capacity, negative-layer UB, `get_all` OOB.
4. `CompressedKVCache`: cross-layer shared position counter; padded lengths.
5. mtmd glue: silent history duplication on position-seam reprocess;
   unbounded `hist.reserve(count)` from corrupt state bytes.
6. Server shim: interior `seq_rm` data loss in position bookkeeping.
7. `DenseModel::forward`: throwaway cache sized by query heads, not KV heads.

## Verification evidence (all `-j1`, Release, Ninja)

New tests:

- `tests/test_kv_cache_full.cpp` (`test_kv_cache_full`, 236 checks):
  float round-trips exact; loud bounds with state-unchanged checks;
  `append_at`/`truncate`/`drop_oldest` incl. drop-all and over-drop throw;
  quantized round-trip within per-row FP8 bound; multi-seq interleave
  isolation + free/realloc freshness; **DenseModel step-wise == full
  bitwise (diff 0.0) for MHA and GQA** (6 tokens, 2 layers, seeded nonzero
  weights, non-degeneracy asserted); same-cache 3-request reuse
  (clear→rerun bitwise-identical, different history differs); paged
  block-boundary-spanning append exactness; Q4 per-token placement;
  compressed per-layer positions.
- `tests/test_kv_server_lifecycle.cpp` (`test_kv_server_lifecycle`, 41 checks):
  FTINY001 end-to-end through the shim; 3 requests on one context;
  interior-rm interval regression; reset honesty; `seq_cp`/`seq_add`;
  multi-seq independence.

Extended: `tests/test_fusion_mtmd_text_glue.cpp` (+RoPE-offset replay
equivalence, seam rejection, multi-seq isolation cases).

Gate run (13/13 pass): `test_arch_executor`, `fusion_mtmd_text_glue`,
`fusion_mtmd_runtime_verify`, `fusion_mtmd_media_smoke`, `test_kv_cache_full`,
`test_kv_server_lifecycle`, `test_kv_cache_quant4`, `test_paged_kv_4m`,
`test_platform_packs` (P36/P38 contracts preserved), `test_inference_opt`,
`test_inference_batch`, `test_transformer`, `test_wave6_model_feats`.
Grammar tests and `test_fusion_seams` were not run (per operator rules).

## kv-state dependencies (exact needs, for the parallel slice)

1. `FusionExecutor` cross-run state API: get/set of recurrent state and
   (once graph KV inputs exist) KV state by sequence id. Today `run()`
   in/out are named F32/I32 inputs + logits/embd only, fresh tensor
   context per run (`arch_executor.h:54-58`).
2. Graph-builder KV inputs: `build_attn`/arch builders must record
   per-layer `k_cache`/`v_cache` inputs (positions [past, past+n)) so a
   one-token graph can attend over cached history. Dense backbone today
   always passes current-batch K/V (`dense_backbone.cpp:153`).
3. Server decode loop (kv-state owned): drive the incremental step with
   cache append per token instead of single-position runs; mtmd glue can
   then switch from replay to cached decode (equivalence harness already
   in `test_fusion_mtmd_text_glue` will keep it honest).

## Integrator flags

- `src/model_server/model_shim_runtime.cpp`: **flagged touch** in kv-state
  territory — interval-set replacement for `seq_range`, one call-site line
  in `decode_batch` (`seq_intervals_add(...)`), plus `seq_rm/add/cp/pos_min/
  pos_max` rewrites and helpers. No decode-math changes. Expect a trivial
  merge adjacency if kv-state rewrites the same functions; semantics here
  are the ones its multi-token loop should consume.
- `src/model/model.cpp` (one hunk): throwaway-cache KV-head sizing fix.
- `tests/paged_kv_4m_test.cpp` (one hunk): `verify_retrieval` expectation
  corrected to a single-token slice (see #5).
- `KVCache` quantized storage layout changed (token-major + per-row
  scales). Nothing persisted the old layout (no serialization of
  `k_quant` exists in-tree); `FP8_BLOCK_SIZE` helpers unchanged.
- New tests are additive in `tests/CMakeLists.txt`; no existing test was
  weakened (contract changes are the loud-fail bounds above, with the
  empty-range `get_range` probe and `truncate` clamps preserved).

## Documentation annex (added by the final documentation pass)

The original audit above is preserved verbatim. This annex
explains how to use it without overstating it.

| Audit element | Handling |
|---|---|
| Findings with line references | Re-verify against live code before acting |
| Merge-adjacency warnings | Coordinate with same-function rewrites |
| Test-correction hunks | Check the named test file lives as described |
| Storage-layout change notes | Confirm no persistence assumed the old layout |
| Additive-test statement | New tests only; no weakening claimed in the original |

## Re-audit protocol

1. Re-run the audit's named probes on the current tree.
2. Diff conclusions against the original findings.
3. Append dated addenda for changed verdicts; never rewrite
   the original audit text.
4. Keep empty-range and clamp behavior explicitly preserved
   unless a superseding decision lands.

## Cross-references

Category index: `inference-and-serving/README.md` in this folder.
Superproject inference: `fusion/docs/inference-and-serving/README.md`.
Guard tests: `test_kv_cache_full`, `test_kv_cache_quant4`.
