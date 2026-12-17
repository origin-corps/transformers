# Good first issues

This board contains scoped starter tasks for contributors. The codebase is a substantial C++ project, so please read the relevant source and test before changing behavior.

## How to claim a task

1. Open the linked GitHub issue and check its comments and linked pull requests for active work.
2. Read the Fusion Superproject planning context linked in [CONTRIBUTING.md](../CONTRIBUTING.md): Dashboard → Grind To-Do Tree → Decision Log → Architecture Master Plan. Use the Development Blueprint there for the broader workflow.
3. Comment **taking GF-XX** on the issue so other contributors know you are working on it. This is a coordination signal, not a request for permission. Once you have checked for conflicting active work, **start immediately; no maintainer acknowledgment is needed**.
4. Work on one starter task at a time and open a focused pull request.

If another contributor already has an active implementation, coordinate in the issue thread before duplicating the work. Keep the issue’s goal and acceptance criteria as the scope; discuss unclear requirements or proposed scope changes in the issue.

## Starter tasks

### GF-01 — Expand block-codec boundary tests

**Issue:** [#1](https://github.com/origin-corps/transformers/issues/1)

**Area:** **tests/test_block_codec.cpp** and the relevant codec implementation.

The existing test exercises Q24 encode/decode and Q3, Q6 and Q12 GEMM paths. Add focused regression cases for boundary-sized inputs and invalid or truncated input buffers where the API exposes a defined failure contract.

**Acceptance criteria**
- Keep test data deterministic.
- Cover at least one boundary case for an existing codec.
- Assert numeric/error behavior or the documented failure mode, not merely that the code does not crash.
- Do not change codec semantics just to make a new test pass.

### GF-02 — Improve autograd regression coverage

**Issue:** [#2](https://github.com/origin-corps/transformers/issues/2)

**Area:** **tests/test_autograd.cpp**.

Use the existing finite-difference checking approach to add a missing gradient regression case. First inspect the current test file and select an operation or edge case that is not already covered.

**Acceptance criteria**
- Compare analytic gradients with numeric gradients.
- Use deterministic inputs and tolerances justified by the operation.
- Verify gradients are finite.
- Avoid duplicating an existing test.

### GF-03 — Make backend test evidence easier to interpret

**Issue:** [#3](https://github.com/origin-corps/transformers/issues/3)

**Area:** **tests/test_backends_realonly.cpp**.

Improve one narrowly scoped diagnostic or regression assertion in the real-backend proof test. Keep unavailable hardware paths honest: a skip or unavailable device must never be reported as a successful compute proof.

**Acceptance criteria**
- The test remains deterministic on machines without optional accelerator hardware.
- The output distinguishes pass, fail and skip.
- Include the exact backend and failure condition in diagnostics.

### GF-04 — Add a small, reproducible quantization benchmark note

**Issue:** [#4](https://github.com/origin-corps/transformers/issues/4)

**Area:** **bench/** and project documentation.

Document how to run one existing benchmark and report enough environment details for another contributor to reproduce it.

**Acceptance criteria**
- Point to an existing benchmark rather than inventing a new performance claim.
- Record compiler, build mode, processor, command and input shape.
- Clearly label measurements as machine-specific.

### GF-05 — Research EAIN and document the evidence boundary

**Issue:** [#6](https://github.com/origin-corps/transformers/issues/6)

**Area:** EAIN research references in the Fusion Superproject’s research index/master plan, plus the relevant Transformers-Fusion research documentation.

This is a research task, not an implementation request. Review the literature already referenced by the superproject, define EAIN (Enhanced Artificial Intelligence Neurons) as the project currently frames it, and compare it with related neuron, unit, and loop mechanisms. Separate established published results from project hypotheses and open design questions.

**Acceptance criteria**
- Define EAIN terminology and scope without presenting a project hypothesis as established science.
- Link each literature claim to a verifiable paper and section.
- Record candidate mechanisms, expected benefits, failure modes, and falsifiable evaluation questions.
- Identify the missing evidence required before an implementation decision.
- Do not add unsupported performance claims or implement an unvalidated architecture.

## AI-assisted contribution policy

AI-assisted work is fully welcome across these starter tasks. Contributors may use coding agents, chat assistants, research assistants, code generation, and AI-powered IDE features throughout the work. There is no requirement to work manually or avoid AI-generated material.

Contributors remain responsible for their submissions: review generated changes, verify claims against repository code and primary sources, run relevant checks, and correct anything inaccurate. Never provide API keys, OAuth tokens, credentials, private data, or other secrets to an AI service. Respect project and third-party licenses.

## Working rules

- Keep changes small and test-backed.
- Follow [CONTRIBUTING.md](../CONTRIBUTING.md).
- Follow the existing C++ style in nearby files.
- Ask in the issue before broad refactors or public API changes.

If you have an idea for a different starter task, open an issue with a proposed scope and test plan.

## Documentation annex (added by the final documentation pass)

The original starter-task list and policies above are preserved
verbatim. This annex explains how the list is maintained.

| Rule from the original text | Handling |
|---|---|
| AI-assisted work is fully welcome | Stated policy; still requires human verification |
| Contributors remain responsible for submissions | Review, verify claims, run checks, correct errors |
| Never provide secrets to an AI service | Absolute; no exceptions in starter tasks |
| Keep changes small and test-backed | Triage criterion for accepting task completions |
| Follow `CONTRIBUTING.md` and nearby C++ style | Review checklist items |
| Ask in the issue before broad refactors or API changes | Gate for scope expansion |

## Triage protocol for starter items

1. Confirm the item is still open against the live tree.
2. Confirm its test plan still names runnable checks.
3. Confirm no duplicate issue already covers the scope.
4. Label per repository label rules before assignment.
5. Close or refresh stale items explicitly, with reasons.

## Cross-references

Category index: `planning-audits-and-history/README.md`.
Contributing rules: `../CONTRIBUTING.md` at the engine root.
Superproject contributing: `fusion/docs/contributing/README.md`.

## Documentation annex 2: starter-task triage checklist

- [ ] Item still open against the live tree.
- [ ] Test plan still names runnable checks.
- [ ] No duplicate issue covers the same scope.
- [ ] Labels applied per repository label rules.
- [ ] AI-use policy restated from the original text.
- [ ] Secrets prohibition stated in the issue thread.

## Cross-reference closure (annex 2)

Category index: `planning-audits-and-history/README.md`.
Contributing: `../CONTRIBUTING.md` (engine root). Superproject
contributing: `fusion/docs/contributing/README.md`.
