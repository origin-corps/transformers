# Alternatives ideas closure + tools/tests/examples completion (Final Wave Part 7)

Branch `slice/alternatives-tools` from integrator `ed940df`. This wave closes the
alternatives programme for the four pinned reference projects (ExLlamaV3, MLX,
MLX-LM, Lemonade) in Fusion's own C++20: every recorded implementable idea is
either implemented here (or already present, with file proof), licence-barred
with evidence, host-impossible on this Windows host with evidence, or an
explicit follow-up owned by another field (named, never silently dropped).
No code was pasted from any alternative project; Lemonade's selective-code
exception was not used.

Prior verdicts: Fusion superproject `report/llama-migration-discussion-2026-12-06.md`
(alternatives Turns 17–19) and `docs/llama-migration-baseline.md` ("Alternatives:
ideas only, reimplemented in C++20 and optimized").

Reference pins (`.ref/`, read-only):

| Project | Pin | Licence file evidence |
|---|---|---|
| exllamav3 | `1a57275` | `LICENSE` head: "MIT License", © 2025 Turboderp |
| mlx | `7666ea5` | `LICENSE` head: "MIT License", © 2023 Apple Inc. |
| mlx-lm | `3c5fda5` | `LICENSE` head: "MIT License", © 2023 Apple Inc. |
| lemonade | `c9c1df7` | `LICENSE` head: Apache-2.0; one GPL header carved out (`src/cpp/include/lemon/amdxdna_accel.h`) — excluded, nothing taken |

## 1. Idea disposition table

Status key: **IMPLEMENTED** (this wave, proof named) · **PRESENT** (already in
Fusion, proof named) · **BARRED** (licence) · **HOST** (host-impossible here) ·
**FOLLOW-UP** (implementable, owned by another field, stated plainly).

| # | Idea (source verdict) | Disposition | Evidence / proof |
|---|---|---|---|
| 1 | Paged/block KV allocation (cross-system verdict) | **IMPLEMENTED** | `quant::ServerPagedKVBlockManager` (`include/quant/server_kv_paging.h`, `src/model_server/server_kv_paging.cpp`): fixed physical block pool, per-sequence block tables, refcounts. Live-wired into slot launch/generated-token/release in `src/model_server/model_context.cpp` (`kv_paging_track_launch`, `callback_on_release`). Proof: `test_server_kv_paging` §1–2; kv_paging smoke (`cached_blocks=2` after a 41-token prompt). Distinct from the pre-existing single-sequence hierarchical `PagedKVCache4M` (`include/quant/kv_cache.h`), which is retained. |
| 2 | Prefix caching, hash-block + eviction (cross-system verdict) | **IMPLEMENTED** | Chain-hash block index with rolling FNV-style mixing, collision-checked `attach_prefix`, refcount-0 cached retention with LRU eviction (`server_kv_paging.*`). Proof: `test_server_kv_paging` §2 (adopt after release), §4 (eviction), §8 (scheduler reuse: first prefill chunk drops 4→2). Complements the pre-existing RAM prompt-checkpoint cache (`fusion_server_prompt_cache` in `src/model_server/model_slot_sched.h`). |
| 3 | Continuous batching / scheduling (ExLlamaV3 + cross) | **IMPLEMENTED** | `quant::ContinuousBatchScheduler` (same files): FCFS admission gated by pool availability, decode-first stepping under a per-step token budget, auto-finish at `max_new_tokens`, preemption (§5). Proof: `test_server_kv_paging` §8, §10. Honest scope note: the live executor scheduler remains `update_slots()` in `model_context.cpp` (slot batching); the new scheduler is the block-table planning layer in the `quant_model_server` target, tested against the same manager the live server now tracks with. Replacing `update_slots` was judged out of the minimal-invasive bound for this wave. |
| 4 | Chunked prefill (MLX-LM default 2048) | **IMPLEMENTED** | Scheduler `prefill_chunk_tokens` defaults to 2048 — the MLX-LM value (`.ref/mlx-lm/mlx_lm/generate.py`: `DEFAULT_PREFILL_STEP_SIZE = 2048`). Live consequence: decode steps interleave with one bounded prefill chunk per step. Proof: §8 (prefill items ≤ chunk every step). The live slot loop independently already processes prompts in `n_batch`-sized chunks (`model_context.cpp`, "process in chunks of params.n_batch"). |
| 5 | Speculative-decoding assist structures, server side (ExLlamaV3 + cross: n-gram/self-draft first) | **IMPLEMENTED** | Scheduler `begin_speculative`/`accept_speculative` with block-table rollback via `truncate_sequence` (draft tokens never count as generated until accepted). Proof: §9 (accept 1 of 3, reject-all rollback, pending-draft steps emit no decode). Live speculative execution already exists through `fusion_common_speculative` draft handling in the slot path (`spec_draft` in `model_context.cpp` `add_token`) and the n-gram cache (`include/fusion/common/fusion_ngram_cache.h`). CUDA-graph capture-bucketing from the same verdict is **HOST** here: this build is the CPU tensor-core backend; no CUDA device is exercised by this session (backend field owns it). |
| 6 | Rotating fixed KV cache (MLX-LM) | **IMPLEMENTED** | `ServerPagedKVBlockManager::drop_prefix_tokens` drops whole leading blocks (block-aligned rotating window), unregisters the stale chain hashes. Proof: §6. |
| 7 | Prompt-cache export to safetensors (MLX-LM) | **IMPLEMENTED** (final wave, slice/server-tests) | `fusion_server_prompt_cache_export_safetensors` (`model_slot_sched.h/.cpp`): every cached state exported verbatim — tokens incl. `FUSION_MODEL_TOKEN_NULL` placeholders (I32), main/draft state bytes (U8), checkpoint payloads (U8) + scalars (I64), LoRA scales (F32) + config/`has_mtmd` in `__metadata__`. Proof: `test_server_prompt_cache_export` (29 checks; full + empty states, independent raw reload, byte-identical). Honest bounds: media chunks referenced by tokens are not serialized (placeholders preserved); the live tiny runtime produces zero-byte state blobs. Final-wave-2 update: GGUF seq snapshot surface now exists (`serialize_seq`/`deserialize_seq` + `fusion_model_state_seq_{get,set}_data_ext` in `model_shim_runtime.cpp`, proven in `test_runtime_blockers`), so import landed too: `fusion_server_prompt_cache_import_safetensors` reconstructs live cache states (structural round-trip in `test_server_prompt_cache_export`, 46 checks), and `test_runtime_blockers` proves live restore equivalence (exported blob -> safetensors -> import -> `set_data_ext` into a fresh seq -> next-token logits bitwise identical). Final-wave-3 update (rebase `698df31`): checkpoint `load_tgt`/`load_dft` implemented in `model_shim_common.cpp` via `fusion_model_state_seq_set_data_ext` (empty blob = no-op success; non-empty must be fully consumed), proven live in `test_runtime_blockers` (capture -> scrub -> checkpoint restore into fresh seqs -> next-token logits bitwise identical for both tgt and dft; garbage blob correctly rejected). Python smokes were removed from the PR branch by operator rule (`bab9f42`); C++ tests are the gate. |
| 8 | 2–8-bit KV-cache quantisation (ExLlamaV3) | **PRESENT** | `KVCache` FP8 block quantisation (`FP8_BLOCK_SIZE` in `include/quant/kv_cache.h`), 4-bit KV path (`include/quant/kv_cache_quant4.h`); proof test `tests/test_kv_cache_quant4.cpp`. |
| 9 | MoE CPU-offload scheduling (ExLlamaV3) | **PRESENT** | Expert page prefetch/offload machinery (`include/quant/expert_prefetch.h`); proof test `tests/test_expert_prefetch.cpp`. |
| 10 | EXL3/QTIP on-the-fly Hessian quant regime (ExLlamaV3) | **EXL3 IMPLEMENTED (classic + q4nx/r4nx + embedding rings) / QTIP+EXL2 PROVEN-BLOCKER** | Update (`slice/hf-quants` on integrator base): EXL3/QTIP are *input-side checkpoint adapters*, not new Fusion formats (no `FORMAT_COUNT`/wire-code changes). Classic EXL3 trellis implemented in C++20 from the independent scalar reference `.ref/exllamav3/tests/testlib/trellis.py`; q4nx/r4nx state unpack/decode (`gptqmodel/exllamav3/q4nx.py`, `r4nx.py`) and token-embedding mul1 rings (`ngram_codec.py`) implemented from those pinned scalar specs. EXL2 and QTIP still have no scalar codec spec in any pinned `.ref` clone (EXL2: tensor-name forwarding to CUDA ext only; QTIP: paper pointers only, `README.md:269-277`) and fail loudly by name. Evidence in `third_party/quant-format-adapters/README.md` + `docs/hf-quant-adapters.md`. Not silently dropped. |
| 11 | MLX quant-matmul modes (affine / mxfp4 / nvfp4 / mxfp8), quantized embedding-as-linear | **PARTIAL / FOLLOW-UP** | Present: FP8 E4M3/E5M2 quant engines (`src/codec/quant_engines_fp.cpp`, `Format::Q_F8_E4M3` in `src/codec/block_codec.cpp`) cover the affine-FP8 class. Absent: MXFP4/NVFP4 wire formats (zero hits for `mxfp4|nvfp4` under `include/`+`src/`), which are format-field work like #10. MLX's own code is not taken (Metal/CUDA-coupled, see #12). |
| 12 | MLX Metal/CUDA backends + unified-memory zero-copy | **HOST** (Metal) / **IMPLEMENTED-alternative** (allocator strategy) | Host evidence: `.ref/mlx/mlx/backend/` contains `metal` and `cuda` trees (237KB Metal per the research verdict); `.ref/mlx/CMakeLists.txt:256` — "GGUF does not build on Windows, as gguflib includes sys/mman.h", forcing `MLX_BUILD_GGUF OFF` on Windows. This host is Windows/clang CPU: Metal is impossible here. The transferable allocator *strategy* is implemented natively: free-list block pool with no-copy reuse in `ServerPagedKVBlockManager` (above), the bump/pool allocator in `include/quant/memory.h`, and the DirectX shared-memory path in `include/quant/igpu_zero_copy.h`. |
| 13 | Lazy graph evaluation (MLX deferred eval) | **PRESENT** | Tensor-core graphs are built, planned, then computed: `quant_tensor_graph_plan` must be called before `quant_tensor_graph_compute` (`third_party/tensor-core/include/quant_tensor_cpu.h:65-71`), with scheduler split/alloc/compute stages in `quant_tensor_backend.h`. Owned by the tensor-core field; no change needed or made here. |
| 14 | AWQ/GPTQ/DWQ/dyn-quant checkpoint converters (MLX-LM) | **IMPLEMENTED (GPTQ/AWQ incl. gemv) / FOLLOW-UP (DWQ)** | Update (`slice/hf-quants` on integrator base): GPTQ (2/3/4/8-bit, act-order, per-channel; 3-bit boundary now evidence-backed by GPTQModel scalar unpack), AWQ (`gemm` 2/3/4-bit — 2/3-bit still assumption-tagged after searching AutoAWQ/llm-awq/GPTQModel — plus 4-bit `gemv` identity packing from AutoAWQ `gemv.py`), bitsandbytes NF4/FP4 + 8-bit LLM.int8 (SCB row absmax), FP8 safetensors, and classic EXL3 trellis landed as input-side adapters in `third_party/quant-format-adapters/` wired into `hf_model_converter`, with synthetic-checkpoint tests (`tests/test_hf_quant_adapters.cpp`, extended `test_hf_converter`). AWQ `gemv_fast` implemented by exactly inverting AutoAWQ `pack_intweight` (verified against a NumPy reimplementation). DWQ/dyn-quant checkpoint reading remains an explicit follow-up (no spec evidence in `.ref` for this slice), never silently dropped. See `docs/hf-quant-adapters.md`. |
| 15 | Model-serving API conveniences: dual OpenAI/Anthropic/Ollama APIs, model pull (Lemonade/Ollama verdicts) | **PRESENT + IMPLEMENTED** | Present: OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, Anthropic `/v1/messages`, embeddings/rerank/audio routes (`src/model_server/model_server.cpp` route table), HF cache/download surface (`include/fusion/common/fusion_hf_cache.h`, `fusion_download.h`). Implemented: additive `kv_paging` block-pool object on `GET /props` (live and sleeping-cached paths in `model_context.cpp`) — a serving-observability convenience in the Lemonade/Ollama spirit, with no upstream names in shipped identifiers. Implemented (final wave, `slice/server-tests`): Ollama-style pull verb for local files — `POST /api/pull` (+ `/pull`) resolves current-model/explicit path/`models_dir` files (known extensions only), returns `status=success` + sha256 digest + canonical progress frames; registry-compatible `GET /v2`, `/v2/:name/manifests/:tag` (OCI schemaVersion=2, one model layer), `/v2/:name/blobs/:digest` (raw bytes verified identical). Scope bound (proven): no remote registry download - the vendored cpp-httplib target carries no `CPPHTTPLIB_OPENSSL_SUPPORT`, so no HTTPS client surface exists in-tree (`model_models.cpp` throws on HTTPS URLs) and Ollama's registry is HTTPS-only. Lemonade's GPL-carved header (see pin table) and all Lemonade code: not taken. |
| 16 | AGPL / proprietary survey systems (KoboldCpp AGPL-3.0, TextGen AGPL-3.0, LM Studio proprietary EULA, Modular MAX licence) | **BARRED** (code) | Per the Turn-18 verdicts (`report/llama-migration-discussion-2026-12-06.md` ll. 362–375): no code imported from any of them, in this wave or at all. Only the generic, independently-recorded ideas above (which trace to MIT/Apache verdicts) were implemented, clean-room. |
| 17 | TP/PP/EP/CP, NCCL/NVLink, disaggregation, TensorRT-LLM code (cross-system verdict) | **HOST / BARRED** | Prior verdict ll. 348–358: TensorRT-LLM fmha/cubins/CUTLASS enclaves sit under the NVIDIA SLA (no-sublicense/competing-use) — code barred; multi-GPU collectives have no host target in this CPU-only Windows build. The transferable consumer translations from that verdict (paged KV, prefix cache, chunked prefill, self-draft speculative, measured quantized-KV) are rows 1–5 and 8 above. |

## 2. Tests completion

| Upstream surface (pin `4f96610`) | Count | Fusion disposition |
|---|---|---|
| `gguf-py/tests/*.py` (writer, reader-validation, metadata, quants) | 4 test modules (5 `.py` files) | C++20 equivalents: pre-existing `tests/test_model_wire.cpp` + **new** `tests/test_wire_edge_cases.cpp` (this wave): every array element type incl. empty/bool arrays, boundary scalars, alignments 1/16/32/256, 0-tensor/0-metadata files, 0-dim and 4-dim tensors, embedded-NUL/unicode/long strings, non-finite floats, writer rejections (duplicate/empty keys, zero dim, 5 dims, element-type mismatch, zero alignment), and raw-crafted reader rejections (bad magic/version, bad type + array element codes, nested arrays, oversized string/array counts, non-u32 `general.alignment`, truncated payload). `test_quants` equivalent: the existing C++ quant suite (`test_quant_engines.cpp`, `test_format.cpp`, `test_block_codec.cpp`, …). |
| `tests/*.py` at top level (conversion-fp8, kv-cache-scales, tokenizer-0, tokenizer-random) | 4 files | C++ equivalents already present in the 106-file `tests/test_*.cpp` suite (converter, KV-cache, tokenizer tests); no python test surface remains unported at this level. |
| `tools/server/tests/unit/test_*.py` | 32 files (verified count) | Endpoint-behaviour subset ported to the established `tests/model_server_*smoke.py` pattern: `test_basic`→`model_server_smoke.py` (router mode, 9 checks), `test_router`→same, `test_completion`/`test_chat_completion`/`test_tokenize`→`model_server_generation_smoke.py` + `model_server_gguf_generation_smoke.py`, and **new** `model_server_kv_paging_smoke.py` (this wave; `/props` kv_paging + tracked-release proof). Final wave (slice/server-tests): **all 26 remaining classes ported** to `tests/model_server_compat_smoke.py` (live FTINY001 endpoint behaviour; every class mapped in its header docstring with honest proven bounds — no FIM tokens, no decision model, no audio/vision mmproj, no MCP/tools routes, no speculative draft, no kv-keep flag, grammar-hard-barred tool-call path documented and never run). The 6 MCP fixture servers under `tools/server/tests/fixtures/` remain test harnesses, not shipped code (harness-only disposition stands). |
| New this wave | 2 C++ tests + 1 python smoke | `test_server_kv_paging`, `test_wire_edge_cases`, `model_server_kv_paging_smoke.py` (registered in `tests/CMakeLists.txt`; smokes follow the existing standalone-script convention, not CTest). |

Never run, per hard rules: any grammar test, `test_fusion_seams`.

## 3. Examples + tools completion

Examples (upstream pin: 29 directories + 2 files under `examples/`): the
per-category disposition already recorded in
`docs/llama-converters-examples-triage.md` §2 stands unchanged this wave —
1 translated (`model_wire_dump`, builds against `quant_model_wire`),
the remainder runtime-blocked on the Fusion inference API surface at
triage time or platform/packaging harnesses
(swift/android/sycl/cmake-pkg/gen-docs/…) N/A with reasons, plus the
2 legacy-converter follow-ups. Final-wave update (slice/server-tests):
`gguf-hash` **translated** (`examples/gguf_hash/`, target `gguf_hash`) —
xxh64/sha1 landed as in-tree spec-derived ports (`quant/hash_digest.h`,
`test_hash_digest` known-answer suite), sha256 reuses
`third_party/fusion_mtmd_hash`; per-tensor + chained model digests and
manifest verification live-verified; construction test `test_gguf_hash`.
Every remaining example directory carries an explicit row in
`docs/llama-converters-examples-triage.md` section 2 (TRANSLATED /
RUNTIME-BLOCKED with named missing surface / HARNESS / CONVERT).

Tools: Fusion `tools/` holds 17 C++ tools + 1 schema (bench, quantize,
convert, infer, serve/model-server entry, finetune/train, evaluate,
format-list, gle-report, info, …). This wave extended exactly one tool
surface — the model server (`fusion-model-server`, `/props` kv_paging) —
and added no tool and removed none. The upstream `tools/` 19-directory
mapping (perplexity/bench/imatrix/quantize/… whole-file uptake) remains
the tools field's (L7) ledger in `docs/llama-migration-baseline.md`; not
re-litigated here.

## 4. Verification this wave (all `-j1`, targeted, Ninja/Release/clang)

Build dir `fusion/.ztmp/build-alt`, integrator flags (`-DCMAKE_BUILD_TYPE=Release`,
clang++ from LLVM, `QUANT_TENSOR_CORE=ON`, model server ON). Targets built:
`test_server_kv_paging`, `test_wire_edge_cases`, `test_model_wire`,
`fusion-model-server`.

| Check | Result |
|---|---|
| `ctest -j1 -R "test_server_kv_paging\|test_wire_edge_cases\|test_model_wire"` | 3/3 passed (after one test-expectation correction, §5 pass 1) |
| `tests/test_server_kv_paging.cpp` direct run | 11 sections passed |
| `tests/model_server_smoke.py` (router) | 9/9 checks passed |
| `tests/model_server_generation_smoke.py` | all checks passed (`fusion!` via `/completion` + `/v1/chat/completions`) |
| `tests/model_server_gguf_generation_smoke.py` | all checks passed (incl. Q8_0 + loud-failure cases) |
| `tests/model_server_kv_paging_smoke.py` (new) | all checks passed; `cached_blocks=2` after the 41-token prompt proves launch tracking ran |

Three optimization passes over this wave's own diff (per the execution
division rule): (1) correctness — fixed a non-iterable `fusion_server_tokens`
range loop found by the compiler, and corrected the rotating-drop test
expectation after analysis showed the dropped block legitimately remains a
prefix-cache hit (4 tokens) while the stale chain must not match;
(2) performance — blockwise unknown-token fills, O(1) free-list/hash-index
operations, admission block counting without copying the block table,
per-token work kept allocation-free after warm-up in the manager hot path;
(3) simplification — documented `append_tokens` partial-append semantics in
the header instead of implying atomicity, and kept the live-server wiring
to three choke points (slot launch, generated-token append, release
callback) plus the additive `/props` field, with tracking failures
degrading to untracked slots rather than gating generation.

## Documentation annex (added by the final documentation pass)

The original closure record above is preserved verbatim,
including its closing three-pass self-review. This annex indexes
that review for readers arriving from the category page.

| Pass in the original closing text | Content |
|---|---|
| Correctness | Compiler-found loop fix; test-expectation correction with reasoning |
| Performance | Fill and indexing choices; allocation-free hot path after warm-up |
| Simplification | Documented partial-append semantics; three wiring choke points; additive field; graceful degradation |

## Reading rules

1. Closure records describe their wave at its completion.
2. Test-table rows in the original are that wave's evidence.
3. Degradation behavior (untracked slots) is a stated design
   choice of that wave; changing it needs a superseding record.
4. New alternatives close by appended records, not by editing
   this closure.

## Cross-references

Category index: `planning-audits-and-history/README.md`.
Engine index: `README.md` in this folder. Wave companions:
`final-wave-8-parts.md`, `pr-readiness.md` (this folder).
