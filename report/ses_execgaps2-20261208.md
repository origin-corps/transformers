# Executor-gaps follow-up session report

- Base: integrator tip `d56c944` (branch was reset to it; prior `e9ca6f9` content already present in tip — rebase of that single commit produced an empty diff, taken HEAD for all conflicts: arch_graph union with SWA window/fparams[4], executor SWA mask).
- Build: `.ztmp/build-execgaps`, `-j1`, Release. Gates: `test_arch_executor` + `test_arch_models` ×3 passes (all exit 0).

## Items

### A. state_store rollback slot layout — DONE, upstream-verified
Cross-checked `.ref/llama.cpp/src/llama-graph.cpp:4333` `build_conv_state_store`:
K = n_rs_seq+1 slots; Kw = min(n_seq_tokens, K) windows written; slot j holds window starting at column n-j; slots >= Kw unwritten. Fixed executor clamp → Kw rule; rollback with n_tok<1 fails loudly. Tests: existing `state_store_rollback` + new `state_store_rollback_short` (sentinels in unwritten slots).

### B. Quantized named inputs — DONE
Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/Q8_K accept packed block bytes via `data` (n_elements checks elements; byte count from tensor). Test `named_input_q8_0` (tol 1e-2, 32-term accumulation bound ~2e-3).

### C. F16/BF16 state snapshots — DONE
`FusionStateTensor.h16` raw words; snapshot + state_in conversion (owned_floats scratch). Test `f16_state` round-trip {1,2}→{2,4}→{4,8} bits exact.

### D. wkv7 F16/BF16 — DONE
Executor casts inputs to F32 (kernel F32-only), casts packed result back to recorded 16-bit output. Test `rwkv_wkv7_f16` (S=4, exact small ints, tol 1e-2).

### E. Rope modes outside {0,2,8,24,40} — BLOCKED (provably invalid)
Upstream ggml defines exactly NORMAL=0, NEOX=2, MROPE=8, VISION=24, IMROPE=40 (`.ref/llama.cpp/ggml/include/ggml.h:77`); other values have no semantics. Executor loud-fail retained.

### F. Odd/>D n_dims, missing mrope sections — BLOCKED (provably invalid)
Upstream asserts `n_dims % 2 == 0` (ggml-cpu ops.cpp) and mrope sections > 0 / sect_dims <= ne0. Loud-fails retained; n_dims=0 shortcut preserved.

## Remaining loud-fails (unchanged, inexpressible)
Rope exotic modes / odd or oversized n_dims / missing sections; attn shape validation; mul_mat_id out-of-range act; quantized state snapshots (F32/I32/F16/BF16 only); named-input raw 16-bit payloads; wkv7 non-F16/BF16/F32 types.

## Not run
Full suite, CUDA, adapters, real checkpoints. No grammar/seams; no push/PR.
