# Executor-gaps session report

- Session ID: `ses_daf40242effeWxNKEjPZoH3XO3`
- Branch: `slice/executor-gaps` (worktree `.ztmp/wt-execgaps`, base `080aa72`)
- Build dir: `.ztmp/build-execgaps`, `-j1`, Release, `QUANT_TENSOR_CORE=ON`, CUDA off
- UTC time: 2026-12-08T10:38:57Z
- Scope honored: no grammar/seams changes; no push/PR; wire keys unchanged; IR additive/back-compatible.

## Gates

1. `ninja -C .ztmp/build-execgaps test_arch_executor test_arch_models -j1` — build clean.
2. `test_arch_executor` + `test_arch_models`, **3 consecutive passes**, all `-j1`: pass1/2/3 executor=0 models=0; binaries print `test_arch_executor: ALL OK`, `test_arch_models: all checks passed`.
3. Baseline before edits was green (`ALL OK`, `all checks passed`); only removed failures were two pre-existing tests that asserted the previous loud-fail behavior (rope scaling unsupported; attn head_dim%4 unsupported; kStateStore rollback unsupported; rwkv_wkv7 %64 unsupported; state_store + rwkv loud-fail tests replaced; obsolete comments updated).

## Per-item status

### 1. Rope scaling types (none / linear / yarn / longrope) + MROPE / Vision / IMROPE modes — DONE
IR/builder (`arch_graph.cpp::build_rope`, `arch_graph.h::FusionArchNode`, `arch_model.h::FusionArchHyperparams`, `arch_model.cpp::load`):
- recorded `rope_scaling_type_train`, `n_ctx_orig_yarn`, `rope_mrope_sections[4]`, `rope_freq_scale_train`, `rope_yarn_ext_factor`, `rope_yarn_attn_factor`, `rope_yarn_beta_fast`, `rope_yarn_beta_slow`.
- recorded `freq_scale`, `ext_factor`, `attn_factor`, `beta_fast`, `beta_slow` (node `fparams_ext[0..4]`); recorded `scaling`, `n_ctx_orig`, `mrope_sections` (`iparams[2..7]`); recorded optional freq-factor tensor as input slot 2 (`rope_freqs`, or `rope_long`/`rope_short` for longrope; `rope_long` preferred; `rope_short` fallback; `rope_freqs` fallback).
- scaling types mapped `none=0 linear=1 yarn=2 longrope=3`; modes `NORMAL=0 NEOX=2 MROPE=8 VISION=24 IMROPE=40`.
- metadata wire keys read (additive): `rope.scaling.type`, `rope.scaling.factor`, `rope.scaling.original_context_length`, `rope.scaling.attn_factor`, `rope.scaling.ext_factor`, `rope.scaling.beta_fast`, `rope.scaling.beta_slow`, `rope.dimension_sections`.
Executor (`arch_executor.cpp::kRope`): dispatch `quant_tensor_rope_ext` / `quant_tensor_rope_multi`; `freq_scale=1/factor` for scaled types; `ext_factor` auto `-1→1`, explicit `0` keeps corrections off; scaling params default to legacy unscaled when `fparams_ext` unset; mrope/vision require `n_dims%4==0`, `n_dims<=D`, 4 positions per token; removed `rope scaling type != 0` loud-fail; removed `mrope/vision not recorded` loud-fail.
Numeric tests (hand-computed): `rope_linear_scaling`, `rope_yarn`, `rope_longrope`, `rope_mrope`, `rope_vision`, plus existing `rope_normal`, `rope_neox`, `rope_linear...`. Tolerance 1e-4. Note: no polynomial approximation tolerance widening; tensor-core `tanh`/`cos`/`sin` at 1e-4 consistent with pre-existing tests.

### 2. Attention recording: max_alibi_bias / logit_softcap / bias / sinks — DONE
Builder `build_attn` records `fparams_ext[0]=max_alibi_bias`, `fparams_ext[1]=logit_softcap`, `iparams[0]=has_sinks`, `iparams[1]=has_bias`, optional sinks input[3], optional per query/key/head additive bias input (after sinks); sinks already supported. Hparams `max_alibi_bias`, `attn_logit_softcap`; wire keys `attention.max_alibi_bias`, `attn_logit_softcapping`. Sinks wiring already present; still validated F32 + per-head count.
Executor flash path passes `max_bias`, `logit_softcap`, sinks, generated causal + relative-position mask (ALiBi), and builds causal mask when `max_bias>0`. Causal mask `make_causal_mask(..., masked, relative)`. 
Numeric tests: `attn_alibi`, `attn_softcap`, `attn_bias`, `attn_sinks`, `attn_bloom_slopes`, `attn_causal`, `attn_noncausal`. Tolerance 1e-3. Bias test uses shared `[n_kv,n_q]`; per-head `[n_kv,n_q,n_head]` supported in manual path.

### 3. Flash attention head_dim % 4 != 0 fallback — DONE
When `head_dim % 4 != 0` (or explicit bias / per-head slopes) executor takes explicit per-head decomposition instead of loud-fail:
- contiguous permuted q/k/v; per query head slices; per head kv mapping `kvh = h / (n_head/n_head_kv)`;
- kq = `scale * k·q`; optional `cap*tanh(kq/cap)` softcap with pre-scaling `scale/cap`;
- combined per-head F32 additive mask `[n_kv,n_q]`: causal + ALiBi(max_bias slope * relative key-query; tensor-core m0/m1 slope table) + recorded per-head slopes; optional explicit bias;
- per-head sink scalar added to softmax denominator (`quant_tensor_soft_max_add_sinks`);
- kqv = `v * kq_softmax`; concat per head `[D,1,T]`; output `[D*H,T]`.
**K/V not quantized to F16 on this path**; flash path still uses F16 kp/vp. Numeric test `attn_head_dim2`. Removed loud-fail.

### 4. rwkv_wkv7 head_size % 64 != 0 scalar fallback — DONE
Executor no longer rejects. Vendored tensor-core `quant_tensor_compute_forward_rwkv_wkv7` routes `head_size % QUANT_TENSOR_F32_STEP != 0` (under `QUANT_TENSOR_SIMD`) to `quant_tensor_compute_forward_rwkv_wkv7_f32_scalar`, a verbatim scalar recurrence; SIMD path unchanged for aligned heads; no-SIMD builds already used scalar. 
**Mechanism note:** this patch is inside vendored tensor-core rather than a pure executor re-decomposition; chosen because per-head contiguous padding of the S*S state cannot be expressed with existing tensor-core view/concat ops, while a scalar branch reuses the proven recurrence. It is numerically identical (same op order) to the kernel scalar path.
Numeric test `rwkv_wkv7_s4` (S=4, hand-computed; output `[y | state]`, `state'[i][j]=v_i`, `y_i=S*v_i`); existing `rwkv_wkv7` S=64 retained. The earlier executor `%64` check removed; test comment updated.

### 5. kStateStore rollback replay (n_rs_seq > 0) — DONE (layout internally verified; upstream cross-check pending)
Removed `n_rs_seq != 0` loud-fail. kStateStore (2-input conv) writes current slot + `n_rs_seq` extra **newest-first** rollback snapshots; slot `r=1..n_rs_seq` holds the `n_cols`-wide conv window `r` tokens earlier; windows are shifted overlapping slices of conv_x, clamped to conv_x start; all snapshots derivable from conv_x alone. Per-seq slots appended at `offs + r * n_cols*C * elem`; per-seq state size check `offs_elems + slot_elems * (1 + n_rs_seq)`. Snapshot + current `cpy` outputs added to `side_effects` + `write_destinations`.
`n_rs_seq == 0` behavior unchanged (kvstate_conv_state_store + state_store still green).
Numeric test replaces loud-fail test: `n_rs_seq=1`, conv_x `[4,2]`, `n_cols=2`; verifies current `[3,4,7,8]` + rollback `[2,3,6,7]`; tolerance 0 (1e-6).

### 6. mul_mat_id: extra activations + llama4 ordering — DONE
Added `FusionFfnAct::kReluSqr` case `relu(gate)^2 * up`. `FusionFfnAct::kLimitedSwiglu` was already implemented (`a=1.702`, `L=7`, gate clamped above, up clamped ±L, `(relu(a*x)/a...` implemented per existing comment `x=min(g,L); output = x*sigmoid(1.702 x); up=clamp(u,-L,L); out=...(clamp+1)`); verified existing `kLimitedSwiglu` test. Others already supported. Remaining `default` rejects only out-of-range activation ids.
`build_moe_ffn` trailing `bool weights_before_ffn=false`, recorded `iparams[6]`; executor flag `weights_before_ffn` (llama4 ordering): router weights scale expert **inputs** per selected expert (`x * weight[slot]`, broadcast across D); expert outputs summed unweighted; `w_scale`, `norm_w`, `kSoftmaxWeight`, biases unchanged; output scaling not applied after. Numeric tests: `mul_mat_id_relu_sqr`; `mul_mat_id_llama4_after` vs `mul_mat_id_llama4_before` on nonlinear expert (`x^2`, `x=3`, `w=0.6` → `5.4` vs `3.24`). Tolerance 1e-4. Semantic name recorded as `weights_before_ffn`, matching the requested llama4 ordering; upstream llama4.cpp cross-check not available in this checkout.
### 7. Bloom per-head ALiBi position-bias slopes in IR — DONE
KAttn/KAttnNoCache additive `attn_slopes`. `build_attn` fills per query-head slopes when `model_.arch() == QuantArch::Bloom`. **Bloom HF `get_slopes` formula** incl. non-power-of-two heads; recorded as explicit per-head slopes. Executor applies `slope[h] * (key - query)` additive bias per key/query (causal-aware `query_abs = i + n_kv - n_q`); routes Bloom kAttn through manual per-head attention; Bloom no-rope unaffected. Comment in `bloom.cpp` left describing slopes; functional path now recorded in IR.
Numeric test `attn_bloom_slopes` H=1 slope=2^-8 numeric check; construction test `bloom has no rope nodes`. `max_alibi_bias` path tested separately. **Sign/formula verified against HF formula reasoning, not an external Bloom checkpoint.**
### 8. Named inputs beyond F32 / I32: F16 + BF16 — DONE
kInput/kWeight accept `ArchElemType::F16`, `ArchElemType::BF16`. Caller supplies F32 `data`; executor converts element-wise `quant_tensor_fp32_to_fp16_row` / `quant_tensor_fp32_to_bf16_row` into exactly `n_elements * 2` bytes (aligned temp + memcpy); byte counts from tensor; no silent fallback. Still rejected (loudly): Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/Q8_K, raw 16-bit payloads, `FusionStateTensor` F16/BF16 carrying (state_in/state_out remains F32/I32); outputs remain F32. Numeric test `named_input_f16`, `named_input_bf16` (F16/BF16 all-ones `w`, F32 `x`, out=7), tolerance 1e-2. Op availability per tensor-core still applies (e.g. mul_mat accepts F16/BF16 `a`, F32 `b`).

## Remaining loud-fails (proven inexpressible in this slice; nothing silently approximated)
- Rope `mode` values other than NORMAL/NEOX/MROPE/VISION/IMROPE.
- Rope `n_dims` odd / `n_dims==0` shortcut / `n_dims > head_dim` (n_dims==0 returns input per upstream); mrope `n_dims%4!=0`, missing mrope sections; insufficient per-token positions.
- KAttn shape checks (GQA divisibility, matching kv dims, n_kv >= n_q when causal, F32 kv for kv-cache threading...); attention sinks wrong type/size; attention bias wrong type/shape; `has_bias` shapes `[n_kv,n_q]` / `[n_kv,n_q,n_head]` only.
- kMulMatId `default` for `act` outside `FusionFfnAct` range; shape checks; `kReluSqr` kMulMatId semantic verified numerically but upstream naming/ordering cross-check pending; **llama4 ordering semantic implemented as `weights_before_ffn` but upstream llama4.cpp not present in checkout to diff against**.
- kStateStore `n_rs_seq>0` **layout implemented + numeric test; exact upstream cache slot layout not cross-verified in this checkout**; `offs` byte offset retained; `n_rs_seq` rollback snapshots appended per seq; insufficient per-seq state rejected with explicit message; other kStateStore `n_rs_seq` interactions (e.g. real `build_conv_state_replay` which uses `kCpy`, not kStateStore) untouched.
- kRwkvWkv7 scalar fallback covers head_size % QUANT_TENSOR_F32_STEP != 0 on SIMD builds; still requires head_size integer per head, contiguous inputs; no F16/BF16 wkv7.
- `ArchElemType` quantized named inputs rejected loudly; FusionStateTensor snapshot F32/I32 only; F16/BF16 named inputs take F32 sources, not raw 16-bit payloads.
- kStateStore `n_rs_seq` test constructs node directly; no full recurrent replay builder integration tested.

## Verification honesty
- Ran: configure + `-j1` build; `test_arch_executor`; `test_arch_models`; 3 passes each. Numeric tests added per item (hand-computed references; tolerances 1e-4/1e-3/1e-6/1e-2/1e-4 as listed; no tolerance widening for approximations; no test weakening; obsolete loud-fail tests replaced, not weakened).
- Not run: full repo test suite, CUDA, adapters, real checkpoint conformance, upstream reference diffs (no `_ref` checkout); telemetry gate in superproject (out of scope for this worktree slice); Bloom HF exact outputs vs real Bloom checkpoint; llama4 vs upstream llama4.cpp.
- Scratch contamination: an early misconfigured in-source `cmake` in the worktree was reverted with `git clean -fdx` (worktree was clean at `080aa72`); tracked tree verified; only intended files modified.
- No secrets. No grammar/seams. No wire-key renames. No push/PR.
