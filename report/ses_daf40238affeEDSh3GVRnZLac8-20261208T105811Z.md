# Session report addendum — `Kind::Temp` temp<=0 pinned fix

- Session ID: `ses_daf40238affeEDSh3GVRnZLac8`
- UTC timestamp: 20261208T105811Z
- Branch: `slice/sampler-remainder`
- Base: `9f555c4` (merged sampler + Dist work; not redone)
- Quality audit finding: pre-existing substantive issue, blame
  `0ccb4c9` (ancestor of `080aa72`): `Kind::Temp` with `temp <= 0`
  no-ops in `src/common/fusion_core_seam_bindings.cpp`, whereas pinned
  `llama_sampler_temp_impl` is argmax-only for `temp <= 0`.
- No grammar; no `test_fusion_seams`. `-j1` targeted builds only.
  No push/PR. Diff kept minimal to Temp handling so quality branch's
  separate Dist empty-candidates fix unions cleanly.

## Verdict: FIXED + VERIFIED

### Pinned reference (@4f96610)

- `llama_sampler_temp_impl` (llama-sampler.cpp:266-292):
  `size==0` return; `temp <= 0.0f`: scan with strictly-greater
  comparison from `max_i=0`, `max_l=data[0].logit`; every non-first-
  argmax logit set to `-INFINITY`; `temp > 0`: `logit /= temp` for all.
- `llama_sampler_temp_apply` (2028-2032): calls `temp_impl(ctx->temp)`.
- `llama_sampler_init_temp` (2111-2125): `temp == 1.0f` → empty
  sampler; seam direct construction divides by 1 (identity), same
  observable outcome; no change needed there.

### Divergence + fix

Old `Kind::Temp` (pre-fix lines ~768-777):
```cpp
if (s->f0 > 0.0f) { for: if (logit != ninf) logit /= f0; }
```
`temp <= 0` was a silent no-op. Fixed to `scale_temp(cur, s->f0)`,
the in-file helper already implementing the pinned form verbatim
(lines 423-443: `temp <= 0` first-argmax scan, else divide all).
For `temp > 0` the observable result is unchanged (`-inf/temp` is
`-inf` either way). Single hunk in `apply_leaf`; no other leaf touched.

### Adjacent audit (source-proven only)

- `Kind::TempExt`, `delta <= 0`: already calls `scale_temp(cur, f0)`
  → pinned `llama_sampler_temp_impl(temp)` including `temp<=0`
  argmax. Now test-pinned (`temp=-1, delta=0` → argmax only, stale
  `p` untouched). No code change.
- `Kind::TempExt`, `delta > 0`, `dyn_temp <= 0`: already calls
  `scale_temp(cur, dyn_temp)`; pinned CPU `temp_ext_apply` does the
  same via `llama_sampler_temp_impl(dyn_temp)` and then recomputes
  double probs. Test-pinned at `dyn_temp == 0` (temp=0, delta=0.5,
  one-hot via `-inf` others: `min_temp=0`, `H=0`, `dyn=0` →
  argmax-only logits, `p=[1,0,0]`). No code change.
- Graph-backend temp-ext `temp <= 0` reroute remains the previously
  documented bound (no graph op in seam); CPU leaf behavior above is
  the pinned CPU form. Not claimed as graph-tested.

### Numeric evidence

New `test_temp_nonpositive` in `tests/test_fusion_sampler_remainder.cpp`
(never `test_fusion_seams`, no grammar):

- `temp=0`, logits `[2,-1,0.5]`, sentinel `p=.777` → `[2,-inf,-inf]`,
  order/size/`sorted`/sentinel `p` untouched.
- `temp=-2.5`, logits `[-1,3,3,-5]` → first argmax index 1 kept
  (`3`), tied index 2 masked (strict `>` scan), rest `-inf`.
- `temp=2` regression → `[1,-0.5,-inf]`, sentinel `p` untouched.
- `temp=0` single candidate → unchanged.
- TempExt `delta<=0,temp<=0` and `dyn_temp==0` adjacent cases above.

**Runtime ground truth:** scratch build of pinned `4f96610` llama
(`llama_sampler_init_temp` + `llama_sampler_apply`, identical inputs)
prints exactly:
```
temp0       temp=0   [0(p=0.777,logit=2) 1(p=0.777,logit=-inf) 2(p=0.777,logit=-inf)]
tempneg_tie temp=-2.5 [0(-inf) 1(3) 2(-inf) 3(-inf)]  (p=0.777 all)
temp2       temp=2   [0(1) 1(-0.5) 2(-inf)]
```
matching the Fusion test expectations digit-for-digit.

## Checks run

- `cmake --build .ztmp/build-sampler2 --target test_fusion_sampler_remainder test_fusion_sampler_numerics -j1`
- `ctest --test-dir .ztmp/build-sampler2 -C Release -R test_fusion_sampler -j1`: `test_fusion_sampler_numerics` + `test_fusion_sampler_remainder` ALL OK.
- **3 consecutive passes**, each `100% tests passed, 0 tests failed`.
- `git diff --check` clean. Product diff: one hunk, `Kind::Temp` only
  (+12/-7 with comment in bindings; test +85). No Dist/empty-candidates
  overlap.

## Checks not run

- `test_fusion_seams` — banned; never run. No grammar tests.
- Full suite; targeted `-j1` only per rules.
- Graph temp-ext runtime; proven bound from prior report unchanged.

## Verified vs inferred

- **Verified:** pinned `temp_impl` source equality; `scale_temp`
  line-for-line equivalence; fixed numeric outputs vs actual pinned
  binary at `4f96610`; adjacent TempExt paths read + test-pinned.
- **Inferred/documented only:** graph-backend `temp<=0` reroute
  (no seam path); `init_temp(1.0)` empty-vs-identity construction
  equivalence (observable outcome identical).

## Blockers / left undone

- None in scope. Dist empty-candidates fix belongs to quality branch;
  untouched here. No push/PR.
