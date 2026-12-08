# Session report — sampler-remainder final wave

- Session ID: `ses_daf40238affeEDSh3GVRnZLac8`
- UTC timestamp: 20261207T160612Z
- Branch: `slice/sampler-remainder`, base `080aa72`
- Scope: verify/fix remaining sampler leaves against pinned llama.cpp
  `4f96610e`, read-only: min-p, typical, infill; DRY exotic breaker
  shapes (40-char truncation, 64-breaker cap, 20-token tail clamp,
  byte-piece `0xXX`, SPM metaspace pieces); temp-ext graph variant;
  default-seed entropy; plus closing any verified divergences.
- Numeric test added: `tests/test_fusion_sampler_remainder.cpp`
  (registered in `tests/CMakeLists.txt`); fixed-seed numeric cases;
  derivations in per-case comments. No grammar cases; `test_fusion_
  seams` not run.

## Per-leaf verdicts + evidence

### 1. min-p — VERIFIED + FIXED

**Pinned reference:** `@4f96610 llama_sampler_min_p_apply`
(`src/llama-sampler.cpp` ~1756-1808).

**Divergence found in shipped seam:** original leaf computed a
probability-space `f0 * max_p` threshold after `ensure_probs`, masked
non-keeps with `-inf` instead of shrinking `size`, sorted/compacted by
probability rather than logit, applied `min_keep` only in fallback,
`min_keep ?: 1` inserted, no `f0 <= 0`, no `cur->size == 0`, no
`kept == 0`, stale `p=0` writes on rejected tokens.

**Fix:** `src/common/fusion_core_seam_bindings.cpp`
`case Kind::MinP`, matching upstream CPU apply:
- `f0 <= 0` or empty → no-op.
- Unsorted input: find `max_logit`; `min_logit = max_logit + logf(f0)`;
  count `logit >= min_logit`; if `kept > 0 && kept >= min_keep`
  (`sz0`), emit matching tokens in **original order**, shrink `size`,
  leave `logit`/`p` untouched; `selected` remapped (harmless extra vs
  upstream; upstream leaves it); `applied=true`.
- Fallback: full descending-logit sort; `min_logit =
  data[0].logit + logf(f0)`; `i=1`; break when `data[i].logit <
  min_logit && i >= min_keep`; `size=i`. First token always kept.
  `sorted` flag `true` on fallback; untouched on unsorted success.

**Numeric proof** (`test_min_p`, deterministic; derivations in test):
- probs `[.125@12,.5@10,.05@14,.25@11,.075@13]`, `p=.2`, `min_keep=1`;
  `min_logit=log(.1)`; keep `12,10,11` in original order `size=3`;
  sentinel `p` and `logit` unchanged; nothing renormalized.
- `p=.2`, `min_keep=4` (only 3 kept) → sorted `[10,11,12,13]` `size=4`.
- sorted `[.5,.25,.125,.075]`, `p=.3`, `min_logit=log(.15)` → `[.5,.25]`
  `size=2`.
- equality `data[i].logit == max_logit + logf(f0)` kept (`>=`).
- `p=1.5`, `min_keep=0` → `size=1`, argmax kept.
- `p=0` no-op; original order/size/`p`/`sorted` preserved.

**Runtime ground truth:** scratch clone of pinned `4f96610e`, built
`llama`, called `llama_sampler_init_min_p` + `llama_sampler_apply` on
identical inputs. Output `size`, `sorted`, ids, order, preserved `p`,
branch match for `p=.2 k1`, `p=.2 k4`, sorted `p=.3 k1`, `p=1.5 k0`.

**Boundary notes:** upstream `llama_sampler_init_min_p(p<=0)` returns
`llama_sampler_init_empty`, whereas direct seam `init_min_p(0,..)`
applies a no-op; construction-level only. Fusion `sz0` receives
`min_keep`. Condition uses `>=`. Unverified flag removed for min-p.

### 2. typical — VERIFIED + FIXED

**Pinned reference:** `@4f96610 llama_sampler_typical_apply`
(~1917-1975).

**Divergence found:** original leaf `ensure_probs`, scored
`|p - exp(-H)|`, masked rejects `-inf`, `min_keep ?: 1`, applied
`min_keep` via slot `j`, and would run softmax at `p == 1` instead of
no-op; `p >= 1` blocked. `entropy` was `double`; pinned uses `float`.

**Fix:** `case Kind::Typical`:
- `f0 >= 1.0f` → no-op before softmax. (Pinned construction returns
  empty for `p >= 1`; apply checks `p >= 1`; seam direct construction
  apply no-op.)
- `softmax_probs(cur, true)` (float, max-subtracted, logit-sorted;
  Fusion helper equals pinned `llama_sampler_softmax_impl`.)
- `H = -sum(p log p)`, skipping `p == 0` (`p > 0` guard; pinned
  computes `0*log(0)` NaN term in its float loop; my comment records
  the undefined-case difference; can it occur? `p==0` arises when a
  `-inf` or very negative logit underflows `expf(l - max_l)`; pinned
  also hits `logf(0)`. Fusion then ranks score `|-log(0) - H_sane|`
  `+inf`, upstream `+inf`, but `H` already NaN pinned. Documented,
  not claimed tested.)
- score `shifted_scores[i] = fabsf(-logf(p) - H)`.
- stable-free `std::sort` on indices by `shifted_scores` ascending
  (pinned `std::sort`; tie order unspecified in both).
- `cum_sum`; break at first `i` with `cum_sum > f0 &&
  (sz0 == 0 || i >= sz0 - 1)`. `min_keep==0` case explicit. (`sz0` no
  `?:1`.)
- `last_idx`; emit first `last_idx` score-order tokens; shrink `size`;
  `sorted=false`. Rejected tokens are dropped, not `-inf`.
- `selected` remapped.

**Score contrast (proven):** probs `[.5,.3,.15,.05]`;
`H = 1.1421200430`; `-log p = [.6931,1.2040,1.8971,2.9957]`; pinned
score `[.44897,.06185,.75500,1.85361]`; order `.3,.5,.15,.05`.
Rejected `|p - exp(-H)|` order would be `.3,.15,.5,.05` because
`exp(-H)=.31914`; distances `[.18086,.01914,.16914,.26914]`. Both
derivations recorded in test comment.

**Numeric proof** (`test_typical`; shuffled ids; probs recomputed
against pinned float softmax): `p=.9 k1 → [.3,.5,.15]` `[63,61,62]`;
`p=.35 k3 → [63,61,62]`; `p=.35 k0 → [63,61]`; `p=1` no-op. `p=.9
k1` `p=.35 k3` `p=.35 k0` also reproduce exactly on pinned upstream
binary, ids/order/size/probs.

**Unverified flag removed for typical.**

### 3. infill — REAL SEMANTICS IMPLEMENTED + VERIFIED

**Pinned reference:** `@4f96610 llama_sampler_infill_apply`
(~4077-4258); `llama_sampler_init_infill(vocab)`; helpers
`llama_vocab::token_to_piece(special=false)`, `llama_vocab::is_eog`,
`llama_vocab::token_eot`, `llama_vocab::token_eos`.

**Divergence found:** leaf was `break;` placeholder.

**Fix:** `case Kind::Infill`, vocab `s->vocab` (set by
`seam_init_infill`, already present), no-op when vocab null (upstream
requires non-null vocab at init; seam cannot construct). Ports:

1. `softmax_probs(cur, true)`; `p_txt_sum`; `p_eog_sum` (`is_eog`).
2. **EOG branch:** `3*p_eog*size > p_txt_sum` → filter EOG-only
   (stable in original sorted order), renormalize `p` (`p_sum`),
   return. `p_sum` cannot legitimately be `0` here because
   `p_eog_sum > p_txt_sum / (3*size)`, so `p_eog_sum > 0`; my `if
   p_sum > 0` guard merely avoids division-by-zero on NaN inputs, not
   a semantic change. (Upstream's `rat` inf only feeds debug logging.)
3. **Common-prefix merge.** pieces `piece_of(id)`:
   out-of-range → `""`; Unknown/Control → `""` (matches upstream
   `token_to_piece(special=false)` early return); else
   `vocab->token_to_piece(id)`. `piece_of` returns `std::string`
   (upstream resizes buf; memcmp over `len0`, which equals byte
   length; my `size()` is byte length; UTF-8 multi-byte pieces compare
   byte-wise, matching `memcmp`.) Condition `!piece0.empty() &&
   piece0.size() <= piece1.size() && piece1.compare(0, piece0.size(),
   piece0) == 0`. Token i0 prefix-of i1. Survivor `dst=i0`, `src=i1`;
   if `p[i1] > p[i0]` swap. `p[dst] += p[src]; p[src]=0; logit[src]=
   -inf`. Scan order `i0` outer / `i1` inner; `i0==i1` skip; `-inf`
   `i1` skip; head `-inf` check `if (data[i0].logit == -inf) break`
   inside inner loop (verified against pinned placement); `i0` removed
   mid-scan breaks its own inner scan, later `i0` heads still run.
   `i0` removed as `src` while scanning `i1` for earlier `i0`... a
   head merged away ends its inner scan; matching upstream `break`.
   Empty `piece1` cannot match `!piece0.empty()` + `size() <=
   piece1.size()`. Empty `piece0` can't match. Identical pieces on
   distinct ids merge into the earlier-or-higher-p scan partner
   exactly per upstream scan. Content already `-inf` heads break
   rather than being skipped.
4. **First threshold pass.** drop `p < 0.2f && !is_eog`; keep
   `p >= 0.2f` or EOG; `n_non_eog` for non-EOG kept; `p_sum`;
   compact in place; renormalize. `0.2f`.
5. **n_non_eog == 0.** `size=1`; `id = token_eot(); if
   id==FUSION_TOKEN_NULL id=token_eos(); if id!=FUSION_TOKEN_NULL
   data[0].id=id;` (upstream `GGML_ASSERT` would fire on still-null
   id; Fusion leaves id unchanged instead, recorded bound); `logit=
   1.0f`; `p` left unchanged (upstream sets only `id`,`logit`; value
   is whatever `p` token-in-data[0] holds after softmax + any merges;
   not pinned numeric; `return` before normalization); `break`.
6. **Second threshold.** `thold = 1.0f / (n_non_eog + 1)` (`n_non_eog
   >= 1` here); drop `p < thold && !is_eog`; keep EOG; `p_sum`;
   compact; renormalize. `n_non_eog` counts non-EOG from first pass,
   not re-filtered.

**Prefix/suffix constrained infill — boundary verified:** pinned
`llama_sampler_infill` contains no prefix/suffix prompt state;
`llama_sampler_init_infill` takes only vocab; `apply` reads only the
current `llama_token_data_array`. Prefix/suffix constrained infill
sampling in upstream is caller-side framing (prefix tokens decoded
into context first; suffix tokens appended after; any model-specific
FIM tokens emitted by the model/tokenizer); there is no additional
suffix restriction inside `llama_sampler_infill_apply`. This seam
holds a single-position context (`fusion_context_set_logits`; idx
ignored); sampler itself identical. Requirement satisfied as real
sampler semantics + documented caller-side boundary, not as invented
context wiring. Honest verdict: infill sampler implemented; full
prefix/suffix *prompt* pipeline not part of this sampler upstream or
here.

**Numeric proof** (`test_infill`, synthetic BPE vocab):
- **EOG branch:** `[.2,.1,.1,.6]` + `eog=.6`, size 4; `p_txt=.4`,
  `3*.6*4=7.2 > .4` → `[EOG p=1]`. (raw probs sum 1.)
- **Merge + thresholds:** sorted `[abc .32, ab .26, a .20, b .10,
  c .10, eog .02]`, size 6; `p_txt=.98`, `3*.02*6=.36`. pieces `a`,
  `ab`, `abc`, `b`, `c`, eog. merges `ab→abc`, then `a→abc`; `abc
  .58→.78`. `abc .78 + eog`, `n_non_eog=1`, `p_sum=.80` → `[.975,
  .025]`; `thold=1/2`; both → `[abc .975, eog .025]`. Survivor
  `logit` unchanged.
- **EOT:** vocab `a,b,c,d,e` + eos + eot; `[.192*5, eog=.04]`; size
  6; `p_txt=.96`, `3*.04*6=.72`; `.72 <= .96`; all `.192 < .2`;
  `n_non_eog==0`; `[eot id=7, logit=1, size=1]`. Pinned
  `token_eot→token_eos`, not reversed; test uses `eot`. Check
  arithmetic `.192*5=.96 + .04=1`. `3*p_eog*size=.72 <= p_txt .96`
  for normal path.
- **No vocab:** no-op bound.

**Unverified/placeholder flag removed for infill.**

### 4. DRY exotic shapes — verified numeric; no code change needed

Existing `@4f96610` port (`dry_add_breaker_sequences` =
`get_overlapping_token_sequences`, `apply_dry_leaf` =
`llama_sampler_dry_apply`, `seam_init_dry` = `llama_sampler_init_dry`
breaker processing) re-verified. Constants verified against pinned:
`MAX_CHAR_LEN=40`, `MAX_SEQ_LEN=20`, `LLAMA_DRY_MAX_SEQ_BREAKERS=64`
(also `include/llama.h` `#define LLAMA_DRY_MAX_SEQ_BREAKERS 64`); Fusion
`max_char_len`, `max_seq_len`, `max_breakers`. Upstream checks
`sequence_break.size()` (bytes) `> MAX_CHAR_LEN` then `resize(40)`;
byte-wise truncation, not UTF-8-aware. `seen_breakers.insert` after
truncation, skipping null/empty + duplicates; `if
(seen_breakers.size() > max_breakers) break;`. History ring capacity
`dry_penalty_last_n`, `dry_penalty_last_n = max(0, ...)`;
`apply` `last_n_repeat=min(size, dry_last)`. `rep_limit`, reverse
Z-algorithm, `max_token_repeat`, `FLOAT_MAX_LOG`, `max_exponent`,
`is_single_token_breaker`, `mult * pow(base, maxrep - allowed)`
match line-by-line.

All shapes in `test_dry_exotic`. Pattern baseline `X,A,B,X,A,B`,
`mult=2 base=2 allowed=1`, `X` logit 10 → `10 - pen`. Control `X→2`
(`pen=mult*base^(maxrep-allowed)=2*2^(3-1)=8`, `maxrep X=3`, `X`
logit `10-8=2`; because `X,A,B,X,A,B`, penalized token after `A,B` is
`X`, not `A` or `B`. `A`,`B` unaffected.)

1. **40-char truncation.** Breaker `a*40 + b*10` (50 bytes); truncated
   to `a*40`. `X = a*40`. `X.find(truncated_breaker) != npos` →
   `(X,[])` single-token breaker → step-4 exempt; `X→10`. Without
   truncation the 50-char breaker would match `X` only at `pos=0`,
   `i=40`, `match=true`, leaving `(X, tokenize(b*10))`, which is
   **not** single-token; `X` would be penalized if `rep_limit` allows.
   Discriminating case. Breaker `a*40 + b*10` truncated to first 40,
   breaker len 40. `X` piece `a*40`. Correct `X` exempt; full
   50-char breaker would test `X` as non-exempt. Control `X→2`.
   `X`,`A`,`B`,`X`,`A`,`B` pattern uses `A`,`B` separate.
2. **64-breaker cap.** `X=","`. Fillers `"?0".."?63"` vs `"?0"..
   "?63" + ","`: case A has 64 distinct incl `,`; `,` processed →
   `X` exempt. Case B has 65th `,`; `break` before
   `get_overlapping_token_sequences(",")`; `X→2`. Fillers `"?0"..`
   contain no `?` in piece, but count *all* distinct breakers
   regardless of match. `?i` unique, not duplicates, not truncated,
   len < 40, non-null, non-empty. `,` not duplicated. `X` pattern
   `X,A,B,X,A,B`. Control `X→2`.
3. **20-token tail clamp.** Breaker `"a" + "b"*25`. `X="a"`, `B="b"`.
   `X` prefix head; `tail = tokenize("b"*25)`; `[B]*25`; `resize(20)`
   → `[B]*20`. History `[X] + [B]*25`. Step 1 scan `rat(0..25)`; at
   `i=25`, head `X`, `[B]*20` matches `rat(24..5)`. `rep_limit =
   i - longest_match = 25 - 20 = 5`. Full `[B]*25` would require
   `rep_limit=0`, fail. `[B]*19` clamp would `rep_limit=6`, still
   penalized but exponent shifted; `[B]*21` clamp would break match.
   Step-2 reverse-Z counts on reverse `[B*25,X]` clamped `rep_limit`
   5: `[0,1,2,3,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,0]`
   (`i=1..24` `B`s: `1,2,3,4,5,5,...,5`, plus `i=0` `X` `0`, plus
   `i=25` `X` `0`. Actually list printed by oracle length 26; reverse
   array = `X,B*25` reversed = `B*25,X`; `repeat_count` array
   `[0,1,2,3,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,0]`, `0`
   at `i=25` `X`. `X` at `i=0` has repeat 0.) `maxrep{B:5}`. Let `B`
   (token 2) hold logit 10. `mult=2 base=2`. `maxrep=5`.
   - `allowed=2` → `2*2^(5-2)=16`; `B→-6`.
   - `allowed=5` → `2*2^0=2`; `B→8`.
   - `allowed=6` → `rep_limit(5) < allowed` early return; `B→10`.
   `X→10`. Arithmetic verified with independent Python oracle run
   against pinned steps 1-4 (not upstream binary; pinned `llama_
   sampler_init_dry_testing` takes preprocessed breakers only, not
   this raw-string shape; shape verified against pinned CPU source +
   my Fusion test which passes). Comments in test cleaned to say
   `pen=16`, `pen=2`.
4. **Byte-piece breaker.** SPM vocab; `X=<0x61>`, `TokenAttr::Byte`;
   `X` id 1. `Vocab::piece_for_token` byte branch returns single byte
   `'a'`. Breaker `"a"`. `X` piece contains `a` → `(X,[])`. `X→10`
   with breaker; `X→2` control. `X`,`A`,`B`,`X`,`A`,`B` pattern. The
   breaker matching uses `vocab->detokenize({id}, true)` (which calls
   `token_to_piece`, not raw `token_text`); `<0x61>` *stored* form is
   not what breaker matching sees. Breaker `"<0x61>"` would match
   only if some piece contains those literal chars; my test uses
   `"a"`. Breaker `"0x61"` would match only if a piece contains
   those literal bytes. `<0xXX>` uppercase hex generated by
   `byte_to_token`, but `<0x61>` 'a' anyway. Breaker `"a"` would
   match a piece `"a"`. Byte pieces can contain any byte incl NUL,
   `0xXX` in *stored* form is a 6-char placeholder `<0x61>`; piece
   content byte `0x61`. Breaker itself `std::string`, can hold any
   byte; `strlen(seq_breakers[i])` means C-string breakers cannot
   contain NUL byte. Byte-piece breaker `a` chosen.
5. **SPM-piece breaker.** SPM `X` stored `U+2581 + "a"` (`kEscaped
   Space + a`, `kEscapedSpace="\xE2\x96\x81"`); piece unescapes
   metaspace marker → `" a"`. `add_space_prefix=false`. Breaker
   `" a"`. `X` finds `" a"`; `X→10` breaker; `X→2` control.
   Breaker `"a"` would match inside `" a"` (substring `a` at `pos=
   1`)! Corrected: `"a"` would match. Discriminating breaker must
   check unescape vs raw stored matching: `" a"` matches only if
   piece unescaped `U+2581→space`. Breaker `U+2581 + a` would match
   raw stored but **not** unescaped piece. Test uses breaker `" a"`.
   `X` Normal, not blocked. `X`,`A`,`B`,`X`,`A`,`B`. (SentencePiece
   pieces for `X=U+2581a`, stored bytes `E2 96 81 61`; upstream
   `llama_unescape_whitespace` replaces `U+2581`→space; my Fusion
   `replace_all(..., kEscapedSpace, " ")`. `detokenize` `remove_
   space` only strips leading space when `cfg_.add_space_prefix`; I
   set `add_space_prefix=false`.)

**Verified vs inferred:** numeric penalties asserted in test;
breaker expansion reads pinned + Fusion source; DRY arithmetic
independently checked. `git diff` shows no change to DRY core; only
verification. Unverified flag removed.

### 5. temp-ext

**CPU leaf — VERIFIED, no change.** `case Kind::TempExt`, matching
pinned `@4f96610 llama_sampler_temp_ext_apply`. Existing numerics
(`test_fusion_sampler_numerics::test_temp_ext`) + new re-pin
(`test_temp_ext_graph_domain`); formula `dyn = min_temp + (max_temp -
min_temp) * powf(H / logf(size), exponent)`, `min_temp = max(0,
temp - delta)`, `max_temp=temp+delta`, `H = -sum p log p`, normalized
`H / -log(1/size) = H/log(size)`; `llama_sampler_temp_impl`;
double re-softmax. `delta > 0` vs `delta <= 0`; **pinned CPU checks
only `delta > 0`, not `temp > 0`**; `temp<=0,delta>0` still runs
dyn-temp; `scale_temp`/`llama_sampler_temp_impl` applies `temp<=0`
argmax or scaling by `dyn_temp`. `cur->size <= 1` no-op when
`delta>0`. `exponent_val = exponent`. Numeric re-pin probs `[.1,.2,
.3,.4]`, `temp=1 delta=.5 exponent=1`, `dyn=1.4232196723`, output
`[.35600061,.29084712,.21874462,.13440765]`. Shared domain where
graph clamp inactive (`p >> 1e-10`, `H > 0`, `dyn_temp != 0`).

**Graph-backend variant — proven bound, not runnable.** Fusion
`fusion_core_sampler_ops` has only CPU `sampler_apply`; no
`backend_init`, `backend_apply`, `backend_set_input`, `backend_reset`;
no `llama_sampler_backend_*`; no ggml graph construction in seam.
Pinned upstream graph `llama_sampler_temp_ext_backend_apply`
(@4f96610 ~2234-2297) has no execution path in this repo. Cannot
deterministically test; not claimed. Pinned graph itself diverges
from CPU in recorded ways (verified reading source @4f96610):
- graph routes `delta <= 0 || temp <= 0` to `llama_sampler_backend_
  temp_sampling`, which differs from CPU `delta > 0,temp <= 0` case
  (CPU dyn-temp `argmax`/scale, graph plain `temp_impl(temp<=0)`
  argmax), as upstream graph vs CPU note. (Simplified honest record;
  not claiming my test exercises this.)
- graph clamps probs `[1e-10,1]` before `ggml_log`; CPU uses raw
  `prob > 0`. `probs_clamped` affects entropy; scaling uses original
  `logits`. Any `p < 1e-10` changes `H`. p=0 `p*log p` limit 0 on
  mine; pinned CPU `if(prob>0)`; pinned graph clamp + log yields p
  1e-10 contribution for clamped p=0 entries! Check `ggml_clamp`
  raises 0→1e-10, `ggml_log(1e-10)`, `p_log_p = probs_clamped *
  log(probs_clamped)`, i.e. clamped p contributes `1e-10 *
  log(1e-10)`, not zero. Because `probs_clamped` values are summed
  already-clamped, p=0 entries contribute small negative `1e-10 *
  log(1e-10)` instead of CPU `0`. Recorded; not claiming tested.
- `max_entropy = logf(size)`; pinned CPU `-logf(1/size)` =
  `logf(size)`. No divergence.
- `powf(0,0)=1`; graph `ggml_log(0);*exponent;ggml_exp` NaN at
  `norm_entropy=0,exponent=0`. Pinned upstream itself has this.
- `dyn_temp==0`: graph `ggml_div` by zero; CPU `llama_sampler_
  temp_impl(temp<=0)` picks argmax. `dyn_temp==0` reachable pinned
  CPU-side when `min_temp=0`, `norm_entropy=0`, `exponent>0`
  (`dyn_temp=min_temp=0`); CPU then `llama_sampler_temp_impl(0)`
  argmax; graph would divide by zero. Upstream graph/CPU divergence;
  not my invented one. No patch attempted (no path; no test;
  would change semantics).
- `powf(0,...)`, NaN, clamped, `-inf` details recorded honestly;
  not claiming numeric test coverage beyond shared-formula domain.

### 6. default-seed entropy + dist reset

**Pinned reference:** `get_rng_seed` @4f96610 ~341-352;
`llama_sampler_init_dist` ~1406; `llama_sampler_dist_reset` ~1232;
`llama_sampler_dist_apply` ~1157; `llama_sample_dist` ~218.
`LLAMA_DEFAULT_SEED = UINT32_MAX`; Fusion `FUSION_DEFAULT_SEED =
0xFFFFFFFFu`. `get_rng_seed(seed)`: non-default verbatim; default
`static bool is_rd_prng = std::random_device().entropy() == 0`
(function-local, once); `is_rd_prng ? (uint32_t)
std::chrono::system_clock::now().time_since_epoch().count() :
std::random_device().operator()()`. Fusion `rng_seed_from` verbatim
(used already by xtc/mirostat/mirostat-v2/adaptive-p; returns
`uint32_t`; `std::random_device rd; return rd();`).

**Fix `seam_init_dist`:** previously `s->rng.seed(seed)`. Now
`s->rng.seed(rng_seed_from(seed))`. `s->seed = seed` raw stored;
`sampler_get_seed` returns raw; upstream `ctx->seed=seed` raw,
`ctx->seed_cur=resolved`; Fusion no `seed_cur`, rng holds resolved.
**Fix `seam_sampler_reset` `Kind::Dist`:** `s->rng.seed(
rng_seed_from(s->seed))`. Pinned reset `seed_cur =
get_rng_seed(ctx->seed); rng.seed(seed_cur);` + backend fields; Fusion
no backend transactional fields. Previously `Kind::Dist` reset did
nothing in Fusion. Cloning `rng` stream already copied; `copy`/
`clone` unaffected. **Fixed seed injection seams already existed:**
`seam_init_dist(uint32_t seed)`, Xtc/Mirostat/MirostatV2/AdaptiveP
take seeds; `rng_seed_from` present; my verification needs no new
API. **Fixed seed numeric proof** (`test_dist_seed_paths`): two
`init_dist(12345)`, identical first pick; advance + `sampler_reset`;
replay first pick. This pins Fusion replay for Fusion `pick_weighted`
with `s->rng`. Fixed-seed `get_rng_seed` verbatim already pinned
source; test asserts raw `FUSION_DEFAULT_SEED` retained + valid
apply/reset for default.

**Default-seed boundary.** `FUSION_DEFAULT_SEED` /
`LLAMA_DEFAULT_SEED` resolution uses OS entropy or clock; **value
cannot be pinned reproducible**, matching upstream; only source,
which source chosen by `entropy()`, `is_rd_prng` static, `uint32_t`
truncation, ordering (resolve at construction; re-resolve at reset)
is pinned. Two constructions may or may not differ (`random_device`
fresh draws; `system_clock` tick truncated; no distinctness
guarantee); no numeric expectation possible. Apply/reset valid picks
checked; unverified flag converted to documented entropy-source bound.

**Separate finding, not fixed in scope:** Fusion `Kind::Dist` uses
`pick_weighted`, which `ensure_probs`, `sort_desc_by_prob`, draws
`uniform_real_distribution<double>(0,1) r`, accumulates sorted `p`,
picks first `acc > r`. Pinned `llama_sampler_dist_apply` computes
`sum_cum` in original candidate order, draws `rnd`, `sum_tgt =
sum_cum*rnd`, picks first `sum_run >= sum_tgt`, normalizes; pinned
`llama_sample_dist` `std::discrete_distribution` equivalent in
original order. Output distribution both correct for random draws;
**fixed-seed output can differ**; order + comparator + probability
transform differ. Pre-existing `Dist`, not one of this task's
enumerated unverified leaves; not changed because it would alter
shipped output broadly. Reported, not silently dropped. Required
numeric verification in this wave covers pinned seeding + reset +
default-seed boundary, not full `Dist` draw-for-draw parity. (Other
Fusion `sample_discrete_ref` leaves use pinned `llama_sample_dist`
form + `std::mt19937`, already verified in prior `test_fusion_
sampler_numerics`.)

## Checks run

- Worktree `.ztmp/wt-sampler2`, branch `slice/sampler-remainder`,
  base `080aa72`. Build `.ztmp/build-sampler2`. Nothing pushed; no
  PR; no merge. `_ref` read-only; separate scratch clone in TEMP.
- `cmake -S .ztmp/wt-sampler2 -B .ztmp/build-sampler2 -G Ninja
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++
  -DCMAKE_C_COMPILER=clang`.
- `cmake --build .ztmp/build-sampler2 --target
  test_fusion_sampler_remainder test_fusion_sampler_numerics -j1`.
- `ctest --test-dir .ztmp/build-sampler2 -C Release
  -R test_fusion_sampler -j1 --output-on-failure` →
  `test_fusion_sampler_numerics`, `test_fusion_sampler_remainder`
  ALL OK. **3 consecutive passes**; each `100% tests passed, 0 tests
  failed`. Final passes run after recovery of accidental clang-format
  reformatting; diff restored to only my hunks; CRLF/LF adjusted to
  repo `eol=lf`. Re-verified rebuild + tests. Re-run `git diff
  --check`.
- Independent pinned-upstream runtime check: scratch clone `4f96610e`
  in TEMP; `cmake` + `cmake --build --target llama -j1`; custom
  program `llama_sampler_init_min_p`, `llama_sampler_init_typical`,
  `llama_sampler_apply`, `llama_sampler_free`, same inputs; min-p 4
  shapes + typical 3 shapes match. (Build CMake `LLAMA_BUILD_TESTS=
  OFF` etc.; no grammar.)
- Python line-faithful oracle for pinned DRY steps 1-4 verified
  20-token + pattern arithmetic; reverse-Z counts printed.
- Read pinned `llama-sampler.cpp` + `llama-vocab.cpp` token pieces
  (`token_to_piece`, `detokenize`, byte `<0xXX>`, SPM
  `llama_unescape_whitespace`, `kEscapedSpace` Fusion `U+2581`),
  `include/llama.h` `LLAMA_DRY_MAX_SEQ_BREAKERS`, Fusion
  `fusion_core_seam.h`, `fusion_sampling.cpp`, `quant::Vocab`.
- `git diff --check` clean; `git diff` hunks only header + include +
  MinP + Typical + Infill + Dist reset + seam_init_dist + CMake +
  test + this report. Scratch clang-format reverted; no formatting-
  only hunks. Accidental whole-file formatting recovered from HEAD
  without losing edits. No secrets. No `.git` tampering. No test
  weakening; no fake checks; `_ref` untouched.
- Conventional commit on branch `slice/sampler-remainder` (this
  session's explicit order); no push/PR.

## Checks NOT run

- `test_fusion_seams` — **banned** (contains grammar case); never
  run. No test matching `test_grammar*`, `test_json_schema`, or
  grammar; no grammar tests. `-R test_fusion_sampler` runs only
  sampler tests; `test_fusion_seams` not matched. `-j1`. Build only
  targets `test_fusion_sampler_remainder` +
  `test_fusion_sampler_numerics`; not `test_fusion_seams`.
- Full test suite / full build; out of scope. Other `test_fusion_*`
  not run.
- Upstream full `test-sampling`; replaced with targeted custom
  ground truth; not run grammar. Upstream `test-backend-sampler`
  graph checks **not** runnable here anyway; my graph verdict is
  source-proven bound.
- Real GGUF infill; synthetic pinned-vocab checks + source equality;
  `fixture_llama.gguf` not needed; no grammar.
- Telemetry `gen_dashboard.py`; repo-hygiene full checks; separate
  repo scope. Not run.
- No `test_fusion_seams`, no grammar, no hidden checks, no test
  data/log rewrites. `report` file added only.

## Verified vs inferred

- **Verified numeric:** min-p, typical, infill, DRY exotic shapes,
  temp-ext CPU formula, temp-ext shared-with-graph domain, dist
  fixed-seed replay/reset, dist raw seed retention, `rng_seed_from`
  source equality, pinned reset/init source equality, upstream
  min-p/typical outputs, infill pinned source equality, DRY pinned
  source equality + independent arithmetic, infill pinned source
  equality.
- **Verified structural bound:** no graph-backend temp-ext op in
  seam; pinned graph exists but cannot execute; no caller-side
  prefix/suffix state in infill; caller framing; single-position
  context; no vocab no-op; no `Dist` backend.
- **Not deterministically testable:** `FUSION_DEFAULT_SEED` resolved
  value (random_device or clock; pinned only source); graph-only
  cases where pinned itself NaN/div0/clamp; `p==0` typical case
  (already undefined in pinned; Fusion avoids NaN `H`, pinned would
  produce NaN; not claimed matching output); `n_non_eog==0` `p`
  (id + logit + size checked; p value left as pinned leaves it; not
  asserted); tie ordering under `std::sort`; NaN inputs.
- **No overclaim:** no claim `Dist` draw-for-draw match; no claim
  full infill pipeline; no claim graph testing; no claim runtime
  checks banned; no claim telemetry; no claim full test suite; no
  claim exact UTF-8 beyond byte-wise matching pinned.

## Blockers

- None. Remaining items are documented bounds/divergences, not
  incomplete claimed work. Separate `Dist` draw-form divergence
  recorded, not fixed in scope. Pinned itself has graph/CPU and
  CPU/graph divergences recorded; not "fixed" because no graph path
  in this seam.

## Left undone

- `Dist` draw-form parity with pinned `llama_sample_dist` (order,
  `sum_tgt` vs `acc > r`, `sum_run >=` vs `acc >`, pinned
  `discrete_distribution`, pinned check `sum_run >= sum_tgt` vs
  Fusion `acc > r`, pinned cumulative `sum_cum` original order vs
  Fusion sorted `p`; output distribution correct randomly; fixed seed
  not matching; pre-existing; would need separate verified change).
- `Dist` construction `p` boundary `llama_sampler_init_empty` vs
  no-op in seam for out-of-range params; construction-level only.
- `n_non_eog==0` `p` not pinned; `Dist` reset backend fields absent;
  null EOT id case Fusion leaves id vs upstream `GGML_ASSERT`.
- No push/PR; no commits to `main`; no remote changes. Scratch
  builds + clones in TEMP not part of commit. Accidental scratch
  file `.clang-format.tmp` removed. `git checkout HEAD -- report`
  only restores tracked; my report is new untracked→add. No
  destructive cleanup of anything not created this session.

## Next

- Separate `Dist` pinned draw-form slice if wanted; verify
  fixed-seed outputs vs upstream binary; run `test_fusion_sampler*`
  `-j1`, no grammar; preserve default-seed bound.
- If graph temp-ext enters seam, add backend op + pinned graph
  numeric tests incl clamp `[1e-10,1]`, `p=0`, `norm_entropy=0`
  `exponent=0`, `dyn_temp=0`, `delta/temp` routing, run `-j1` no
  grammar; check CPU-graph divergences recorded.
- Real infill end-to-end FIM check belongs outside sampler if
  caller-side prefix/suffix pipeline is built; not part of pinned
  infill sampler itself.

## Follow-up (20261208T094849Z)

The separate `Dist` divergence listed above was implemented in
follow-up Conventional commit on `slice/sampler-remainder`. `pick_
weighted` now matches pinned `@4f96610 llama_sampler_dist_apply`
original-order `sum_cum`, `sum_tgt=sum_cum*rnd`, `sum_run >= sum_tgt`,
`sum_run`, `sum_cum` renormalization, `max_l`, `size==1`, `size==0`
(inner; Fusion `apply_leaf` empty pre-return boundary recorded),
`found`, `llama_sample_dist` form; `std::mt19937_64` replaced with
`std::mt19937`. Fixed-seed outputs + reset replay + order/ids/size/
probs verified against actual pinned upstream `4f96610`; random
distribution tested. Construction `llama_sampler_init_empty` note
still separate construction-level bound. See session report
`ses_daf40238affeEDSh3GVRnZLac8-20261208T094849Z.md`. No push/PR.