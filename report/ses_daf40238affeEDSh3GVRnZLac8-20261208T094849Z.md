# Session report addendum — `Dist` pinned draw-form

- Session ID: `ses_daf40238affeEDSh3GVRnZLac8`
- UTC timestamp: 20261208T094849Z
- Branch: `slice/sampler-remainder`
- Base merged: `d865b7e` already merged into integrator `07dd6a8`;
  branch verified on `d865b7e`; no redo of merged sampler-remainder
  work. Working tree verified before editing; status clean after prior
  commit. No push/PR.
- Requested follow-up implemented if code-implementable. No wave-gated
  items attempted. No grammar; no `test_fusion_seams`; no test
  weakening. No secrets. Conventional follow-up commit.

## Finding

Earlier report recorded separate honest finding: Fusion `Kind::Dist`
used `pick_weighted`, which called `ensure_probs`, `sort_desc_by_prob`,
then inverted uniform `r` over **descending-p** order with `acc > r`.
Pinned `llama_sampler_dist_apply` @4f96610 instead:

- no re-sorting; original candidate order
- `max_l = cur_p->data[0].logit; if (!cur_p->sorted) max_l = max...`
- `float p = expf(cur_p->data[i].logit - max_l); p[i]=p; sum_cum += p`
- `rnd = std::uniform_real_distribution<double>(0.0,1.0)(ctx->rng)`
- `sum_tgt = sum_cum * rnd`
- `sum_run += p[i]`; select first `sum_run >= sum_tgt`
- `p[i] /= sum_cum`
- `size==1` consumes one uniform draw and forces `p=1`, selected `0`
- `size==0` selected `-1` (pick_weighted handles it; Fusion `apply_
  leaf` pre-returns on empty before calling it, recorded boundary; no
  change to apply_leaf in this follow-up)
- fallback last on `!found`
- `std::mt19937 rng`, seeded through pinned `get_rng_seed`, `dist`
  type `std::uniform_real_distribution<double>`.
- `llama_sample_dist` uses `std::discrete_distribution<int>` and
  pinned source marks `#if 1` single-pass form above as actual; my
  replacement follows actual `@4f96610` `llama_sampler_dist_apply`
  `#if 1`, which itself says "same as above but one pass normalization
  + extra sampling" for `#else`, but `#if 1` uses `sum_run` /
  `sum_tgt`; operator's stated contract `llama_sample_dist` matching
  pinned satisfied in actual draw-form used.

## Code changes

`src/common/fusion_core_seam_bindings.cpp`
- `pick_weighted` replaced with pinned original-order `sum_cum` /
  `sum_tgt` / `sum_run` / `>=` / renormalize / fallback; removed
  `ensure_probs` + `sort_desc_by_prob` + `r < acc` + pre-sorted
  probability inversion; added `size==0`, `size==1`, `max_l`, `found`.
- `std::mt19937_64 rng` → `std::mt19937 rng`. Verified `s->rng`
  uses: only `Kind::Dist` reads it. Seeded for other kinds in their
  init but unused there; `clone`/`copy` copy stream; `rng_ref` used
  for Xtc / Mirostat / MirostatV2 / AdaptiveP. Seeding at `seam_init_
  dist`, `Kind::Dist` `sampler_reset`, plus harmless seeding in other
  kinds from `d865b7e`, unchanged. `FUSION_DEFAULT_SEED` path through
  `rng_seed_from`, unchanged. `Kind::Dist` reset replay + construction
  fixed-seed + default-seed boundaries unchanged.
- Header comment corrected from `Dist keeps legacy stream` to pinned
  `std::mt19937` + original-order `sum_cum` etc. Comment `rng` is
  currently only `Dist`, `rng_ref` other pinned streams. No banned
  flags; no grammar.

## Numeric + fixed-seed proof vs pinned upstream

Independent scratch clone of pinned llama.cpp `@4f96610` in TEMP,
`llama` shared library built `-j1`; custom programs; no `_ref`
modification. Fusion built `.ztmp/build-sampler2`, test target only
`-j1`; no `test_fusion_seams`; no grammar.

**Pinned outputs captured + embedded + asserted in Fusion test**
`test_dist_pinned_fixed_seed`, pinned `llama_sampler_init_dist(12345)`
+ `llama_sampler_apply`, printed `%.9g`, tolerance `1e-5`, checked:
- order, ids, size unchanged; original order not sorted.
- output probs; logits unchanged; selected index + selected id.
- shuffled probs ids `[12,10,14,11,13]`, p
  `[.125,.5,.05,.25,.075]`, `sorted=false`, seed `12345`, pinned
  selected `3` id `11`; output p printed `[.125,.5,.049999997,.25,
  .0749999955]`. Fusion match.
- sorted ids `[10,11,12,13,14]`, p `[.5,.25,.125,.075,.05]`,
  `sorted=true`, seed `12345`, pinned selected `3` id `13`; output p
  `[.5,.25,.125,.0749999955,.049999997]`. Fusion match.
- size1 id `42`, logit `ln(.7)`, p `0→1`, pinned + Fusion selected
  `0` id `42`, order/size, pinned printed logit `-.356674969`.
- simple ids `[0,1,2,3]`, p `[.4,.3,.2,.1]`, `sorted=false`, pinned
  selected `2` id `2`, output p `[.400000006,.299999982,.199999988,
  .100000001]`. Fusion match.

**Fixed-seed replay vs pinned upstream:**
- Fusion `test_dist_seed_paths` two `init_dist(12345)`, replay,
  advance, `sampler_reset`, replay original selected pick; matching
  first outputs across runs. Fusion reset full-output replay proven in
  independent scratch run below; Fusion construction full outputs
  against pinned proven in `test_dist_pinned_fixed_seed`.
- Fusion exact `test_dist_pinned_fixed_seed` compares one-shot outputs
  to pinned-captured expected outputs; pinned outputs printed +
  embedded; Fusion outputs tested `CHECK` / `CHECK_NEAR`.
- Fusion `test_dist_reset_full_replay`, same `simple` scenario;
  `ids/order`, `size`, `p`, `logit`, `selected`, `sorted`, reset
  replay.
- Independent pinned reset program `llama_sampler_init_dist(12345)`;
  first run; advance; `llama_sampler_reset`; replay; full output
  match; `selected=2`; printed `pinned reset replay: MATCH`. Pinned
  reset `seed_cur = get_rng_seed(ctx->seed); rng.seed(seed_cur);`;
  Fusion reset `rng.seed(rng_seed_from(s->seed))`.

**Random-distribution correctness** `test_dist_random_distribution`:
fixed seed `12345`; `N=40000`; ids `[0,1,2,3]`, logits `ln(p)`,
`p=[.4,.3,.2,.1]`, `sorted=false`; counts per token; empirical
frequencies match `[.4,.3,.2,.1]` within `.01`; per-draw output
probs sum to `1` `1e-5`; ids/order/size unchanged; selected valid
token each draw. It tests statistical correctness separately from
fixed-seed equality. 

**Crosscheck harness hygiene:** scratch print programs in TEMP only;
temporary failed scratch `crosscheck_dist_reset` overwritten; not in
repo; no scratch artifacts in repo.

## Checks run

```powershell
cmake --build .ztmp/build-sampler2 `
  --target test_fusion_sampler_remainder test_fusion_sampler_numerics -j1

ctest --test-dir .ztmp/build-sampler2 -C Release `
  -R test_fusion_sampler -j1 --output-on-failure
```

- `test_fusion_sampler*`, `-j1`, **3 consecutive passes** after final
  edits, `test_fusion_sampler_numerics` + `test_fusion_sampler_
  remainder`, `100%`, `0 failed`.
- `git diff --check`.
- Build + test log captured in session transcript; no tests skipped
  within `test_fusion_sampler*`. Failure seen during test authoring
  (`std::log` `double→float` narrowing in brace-init; temp scratch
  draft) fixed; no product test failure remained. One intermediate
  test run while build failed printed previous binary `ALL OK`, **not
  counted**; counts above refer to actual rebuilt `ALL OK` + ctest
  green + final 3-pass run. 

## Checks not run

- `test_fusion_seams` banned; no grammar tests; no grammar added.
- No full test suite; `-j1` targeted `test_fusion_sampler*` only.
- No real GGUF infill; no other wave-gated; no merged work redone.
- No push/PR; no remote; no `.git` tampering; no history rewrite;
  commit Conventional on `slice/sampler-remainder`. No destructive
  cleanup. `git checkout` not used to recover this file; previous
  recovery note in earlier session report not repeated.
- Default-seed value numeric reproducibility intentionally cannot be
  checked; source + replay tested; non-reproducible bound documented,
  not claimed tested. No real GGUF infill; other honesty bounds in
  earlier session report remain documented, not claimed tested.

## Verified vs inferred

- **Verified:** source equality vs pinned `@4f96610`; RNG type;
  `get_rng_seed`; `sum_cum`, `sum_tgt`, `sum_run`, `>=`, original
  order, renormalization, `size0/1`, `max_l`, `sorted`, `fallback`;
  output order/ids/size/probs; selected id/index; fixed-seed outputs;
  reset replay vs actual pinned binary; statistical frequency.
- **Corrected:** earlier `pick_weighted` honest finding no longer
  left undone; `Dist` fixed-seed output matching pinned upstream
  `llama_sampler_dist`, not merely Fusion-internal replay. No claim
  beyond `Dist`. No claim `apply_leaf` empty-size matching pinned
  `selected=-1`, because Fusion `apply_leaf` returns early on empty
  size; inside `pick_weighted` `size==0` handled but not reached
  through Fusion `apply_leaf`; noted, not fixed.
- **Remaining honesty bounds unchanged:** intentionally
  non-reproducible default-seed value; no real GGUF infill; no
  graph-backend temp-ext; no extra wave-gated items. Everything
  code-implementable in this ordered follow-up is implemented.
