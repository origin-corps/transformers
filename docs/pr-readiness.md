# Push/PR readiness — feat/llama-provenance-foundation (integrator) + slices

Status of the integrator branch and its slices for a future push to `main`
and PR. Prepared by the `slice/context-seam` slice (FusionContext path).
Nothing here was pushed; no PR was created. All statements below are from
local git/test evidence recorded in this slice, not from a push.

## Rebase status

- Integrator branch: `feat/llama-provenance-foundation` @ `3d4b53d`
  ("fix(integration): complete post-rebase vendor dedupe wiring").
- Verified in the integrator worktree: `## feat/llama-provenance-foundation...origin/main [ahead 41]`
  — the branch is **41 commits ahead of `origin/main`**, rebased (rebase done;
  no rebase in progress, no conflict state at `3d4b53d`).
- Scale vs `origin/main`: `git diff --shortstat origin/main...HEAD` →
  2098 files changed, 974583 insertions(+), 198 deletions(-).
- This slice (`slice/context-seam`) branches from `3d4b53d` and adds one
  Conventional Commit on top (ahead 42 from this branch's point of view).
  Sibling slices branch from the same `3d4b53d`; stacking/merging order is
  the integrator's decision and is not done here.

## This slice (slice/context-seam)

- Worktree: `.ztmp/wt-slice-a/.ztmp/wt-context2` (created with
  `git -C .ztmp/wt-slice-a worktree add .ztmp/wt-context2 -b slice/context-seam 3d4b53d`).
- Build dir: `.ztmp/build-context2` (Ninja, Release, clang/clang++, `-j1`).
- Audit result: `get_candidates` / `get_sampled_token` / `synchronize` in
  `src/common/fusion_core_seam_bindings.cpp` are **real, not
  nullptr-by-design** — candidate storage is filled by
  `fusion_context_set_logits`, the sampled token is recorded state, and
  `synchronize` is a non-null op that is a deliberate no-op for
  CPU-synchronous storage (documented at the op). The stale "stay nullptr
  until a Fusion context/executor exists" comment at the top of that file
  was corrected; the view pointer is now served through a `mutable` member
  instead of a `const_cast`; `include/context/fusion_context.h` now
  documents null-safety, failure-preserves-state, lifetime, and the
  single-position/idx-ignored semantics.
- New proof test: `tests/test_fusion_context_path.cpp` (non-grammar; no
  grammar sampler constructed or applied). It runs the executor stub graph,
  feeds executor logits through `fusion_context_set_logits`, reads them back
  through seam `get_candidates`, samples through seam greedy and top-k+dist
  chains, and asserts sampled-token recording plus `synchronize` semantics.
- Gate result: `cmake --build .ztmp/build-context2 --target
  test_fusion_context_path -j1` OK; direct run prints
  `test_fusion_context_path: ALL OK` (exit 0);
  `ctest -R '^test_fusion_context_path$'` → test #86 Passed, 100% (1/1).
- Untouched per ownership rule: `src/model/arch_executor.cpp` core ops.
- Grammar hard rule honored: `test_fusion_seams` (contains a grammar-mask
  case) was **not** executed by this slice; only the new non-grammar test
  binary was built and run.

## Full-ctest (excluding grammar) result

- **Not run by this slice.** The slice gate was build+run of the new test
  only, and the hard rule forbids executing grammar binaries.
- Existing integrator evidence (read, not re-run): `.ztmp/build-full-ctest/`
  logs dated 2026-12-07 17:05 IST. `CTestCostData.txt` lists 100 tests;
  `LastTestsFailed.log` names `98:test_adapter_bridges`, while the tail of
  `LastTest.log` shows `test_adapter_bridges` ending with ALL TESTS PASSED
  (apparent rerun). These logs do **not** form one clean aggregate verdict.
- This slice's build dir lists 103 tests total (`ctest -N`), including the
  new `test_fusion_context_path` (#86).
- Blocker: before any push, the integrator must produce one clean recorded
  full-ctest-excl-grammar summary (excluding `test_fusion_seams`) and
  reconcile the `test_adapter_bridges` log discrepancy above.

## Operator rule: exclude *.py from the main push

Operator rule: exclude `*.py` when pushing to `main`. Tracked `.py` files
on the branch (`git ls-files '*.py'` in the integrator worktree):

- `scripts/llama_todo_ledger.py` — directly under the `scripts/*.py` rule.
- `ci/gen_ctest_exclusions.py`
- `tests/model_server_smoke.py`

No `.py` file was removed or altered by this slice. Open decision for the
operator/integrator: whether "exclude *.py" applies repo-wide (all three
files) or only under `scripts/`, and by what mechanism (drop from the push
range vs. remove from the tree) — that needs an explicit order before push.

## Remaining blockers before push/PR

1. Clean full-ctest-excl-grammar summary recorded by the integrator
   (see above); `test_fusion_seams` stays excluded under the grammar rule.
2. Operator decision + mechanism for the `*.py` exclusion (3 files listed
   above) — not executed here.
3. Sibling slices off `3d4b53d` (executor ops, sampler numerics, backends,
   archs, vocab, server, mtmd, converters, ledger, L1–L8, …) are not merged
   into this branch; merge order and conflict resolution belong to the
   integrator.
4. No push, PR, label, or remote change has been made by this slice
   (explicitly out of scope). PR per Fusion Discipline still needs: linked
   issue/task, Conventional Commit(s) (this slice's commit is Conventional),
   checks + review, and explicit authority to push.
5. Fusion-root D-55 session-report filing is the integrator/session owner's
   step; this slice was constrained to its own worktree and reports through
   the parent session.
