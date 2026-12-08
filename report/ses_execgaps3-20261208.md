# Executor-gaps follow-up 2 report

- Base: `698df31` (rebase --onto, union conflicts taken from tip; prior commit content already in tip).
- Gates: `test_arch_executor` + `test_arch_models` ×3 `-j1` passes.

## Items

### Quantized state snapshots — DONE
`FusionStateTensor.bytes` (packed blocks) + `elem_count`; snapshot copies tensor bytes verbatim; state_in feeds bytes as packed data. Test `q8_state`: Q8_0 [32,1] ones round-trip, snapshot bytes memcmp-equal, run2 via state_in reproduces mul_mat 32.

### Raw 16-bit named-input payloads — DONE
`FusionExecutorInput.hdata` copies raw F16/BF16 words as-is (precedence over F32 conversion). Test `named_input_raw_f16` out=7.

### wkv7 non-F32/F16/BF16 types — DONE (cast path)
Executor casts any non-F32 input to F32 (quantized dequantizes via tensor-core cast); result cast back to recorded type. Test `rwkv_wkv7_q8`: Q8_0 v all-ones, S=32, y=32, state rows 1.

### Attn shape validation — tightened
- `attn_slopes` size must equal n_head (loud-fail otherwise; previously silent zero-fill).
- Manual path now uses vd.ne_dim(0) for v slices/pieces (v_dim != q/k_dim was silently wrong).
Existing suite green (attn_causal/noncausal/gqa/sinks/bias/alibi/softcap/bloom/swa).

### mul_mat_id out-of-range activation — VERIFIED correct loud-fail
Switch covers all 7 FusionFfnAct values (kSilu..kLimitedSwiglu incl. kReluSqr added earlier; two sites: kMulMatId decomposition + sequential?). Default rejects only ids outside the enum. No change.

## Remaining loud-fails (inexpressible)
Rope exotic modes / odd-or-oversized n_dims / missing mrope sections (upstream-invalid); attn sinks/bias shape validation contents; logits/embd F32 requirement (v1); quantized state *mutation* detection requires cpy/state_store dst (by design).

## Not run
Full suite, CUDA, adapters, real checkpoints. No grammar/seams; no push/PR.
