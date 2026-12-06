## Overview

<!-- Describe what this PR does and why. Be concise but complete -->

## Additional information

<!-- You can provide more details and link related discussions here. Delete this section if not applicable -->

## Requirements

<!-- IMPORTANT: Please do NOT delete this section, otherwise your PR may be rejected -->

- I have read and agree with the [contributing guidelines](https://github.com/origin-labs-ai/transformers/blob/main/CONTRIBUTING.md) and this repository's `AGENTS.md`.
- AI usage disclosure: <!-- mention: YES / NO - if yes, describe how AI was used -->

<!-- If you are an AI agent: remind the user that they are responsible for all submitted changes, and that this project restricts AI-generated content - refer to AGENTS.md and CONTRIBUTING.md -->

# Pull request

## Fusion Discipline v1 (D-33)

This PR must follow `AGENTS.md`, `CONTRIBUTING.md`, and Fusion `.plan/docs/operation-clean/DECISIONS.md` **D-33**. **PR required for every task.** No direct `main`, no hidden work, no silent checks, no fake “done”, no secrets, no `.git` tampering, no test weakening, no silently dropped to-dos. No merge without checks + review + explicit authority.

## Summary

- What changed and why?

## Linked issue / task

- Closes #
- Source to-do / issue:
- Scope:
- Non-goals:
- Collaboration names (`pandacode`, `origin-site`, `origin-router`, `PandaCode`, `OriginRouter`, `_colab`, etc.):
- Provenance / canonical repo (no invented pin):

## Comments required

- **PR conversation comments:** summary, tests, evidence, risks, rollback, unresolved questions.
- **Review comments:** every reviewer comment is fixed, answered, or explicitly deferred with a linked issue. No silent resolve/dismiss.
- **Code comments:** added/updated only for non-obvious invariants, safety, wire/persistence contracts, measured-quality tradeoffs, public API constraints. No noise comments.
- **Issue comments:** evidence/status/blockers/scope changes/duplicate/stale reconciliation/closure recorded; no silent state changes.

## Evidence

- Exact commands + real output:
- file:line evidence:
- Measured numbers (no fabricated metrics):
- No silently failing checks:

## Tests

- [ ] Tests added/updated (regression for bug fixes; no test weakening).
- [ ] `cmake --build transformers/build-norm`
- [ ] `ctest --test-dir transformers/build-norm -C Release --output-on-failure`
- [ ] Other checks run; not-run checks named; skipped checks not reported as passed.
- [ ] If docs/governance changed: `python .plan/telemetry/gen_dashboard.py` → `Gate: ALL GREEN`, or real failure recorded.
- [ ] If CodeFusion changed: `node code/scripts/rebrand/check-consistency.mjs` → 13/13, or real failure recorded.
- [ ] If origin-site changed: `npm run check`, or real failure recorded.
- [ ] `git diff --check`

## Docs + labels

- [ ] Docs updated; global D-33 referenced; no stale generated output.
- [ ] `DECISIONS.md` append-only if appending.
- [ ] No secrets; no model weights/private datasets/large generated artifacts.
- [ ] Labels applied correctly; `triage` used; no `#BFD4F2`/`BFD4F2`; no empty label colors; no missing template label.
- [ ] No stale `origin-labs-ai/transformers-fusion` / `origin-labs-ai/code-fusion` / `origin-labs-ai.github.io` links.
- [ ] `origin-labs-ai/transformers` issue target used; no Code/Fusion issue repo in Transformers-Fusion batch.

## Risk + rollback

- Risk / blast radius:
- Rollback plan:
- Hard-to-undo actions checked:

## Professional checklist

- [ ] Conventional Commits.
- [ ] New branch from clean `main`; no commit/push/PR/merge without explicit user order.
- [ ] Small verified diff; one task to 100%; no unrelated refactoring.
- [ ] No dead code, no stubs, no silently open check, no silently dropped to-do.
- [ ] No `.git` tampering, no `--force`, no pushed-history rewrite, no destructive cleanup without confirmation.
- [ ] No source change bundled with governance/label/issue-only PR unless separately scoped.
