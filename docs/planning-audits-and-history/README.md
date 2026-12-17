# Planning, Audits, and History (Engine)

Engine-depth index for the planning and historical record: progress
logs, censuses, registers, readiness records, and specification
appendices. Everything in this category is a record of its time.
Records are indexed and preserved; they are never rewritten, and
living claims must not be copied from them without re-verification
against live code.

## Records (actual headings read where available)

| File | Scope |
|---|---|
| `../PROGRESS.md` | Engine progress log: the session-ordered record of completed work (this file stays at the docs root by operator rule) |
| `GOOD_FIRST_ISSUES.md` | Good-first-issue candidates for new contributors |
| `engine-todo-census.md` | Engine to-do census: a dated snapshot. Regenerate from plan telemetry before acting on it |
| `final-wave-8-parts.md` | Final-wave eight-part record of its programme slice |
| `alternatives-ideas-closure.md` | Alternatives and ideas closure record: options considered and how each closed |
| `proven-blocked-register.md` | Proven-blocked items register. An item leaves only when the blocker clears with evidence recorded — never by editing the old entry away |
| `pr-readiness.md` | PR-readiness record for its slice |
| `.spec_appendix.md` | Appendix T tensor conventions and invariants; Appendix U units and formulas; Appendix V file inventory snapshot; Appendix W command cheat sheet (headings read) |
| `SPEC_APPENDIX3.md` | Specification appendix 3, the third appendix record |

## How to read each record kind

**Censuses and ledgers** describe the tree when they were generated.
Their counts are historical facts about their run — the same
discipline the format master table states for its bench rows.
Regenerate equivalents from the live plan record before acting.

**Blocked registers** name items proven blocked, with evidence. A
blocked item leaving the register is an event that needs its own
evidence line (blocker cleared, commit or measurement named), in
the spirit of the honestly-complete rule: stopping is allowed only
for genuine hard blockers, and resumption is recorded too.

**Appendices** are specification history. Appendix V is explicitly
a snapshot (file inventory at its writing); Appendix W is a cheat
sheet whose commands must be re-run before being trusted today.
The living specification surface is the code (`types.h` and
friends) plus the category pages of this set.

**Progress and readiness records** are session evidence. They
prove what was done in their session, in order, with the commands
of that session. They are never back-edited to include later work.

## Cross-references

- Superproject telemetry instruments:
  `fusion/docs/telemetry-and-planning/README.md` (including the
  verified presence caveat for the plan record in this checkout
  family).
- Decision log (canonical rulings): summarized at
  `fusion/docs/decisions-and-rules/README.md`; full text in the
  plan record.
- Defect register: plan-record review tracking, summarized in the
  superproject telemetry page.
- Engine index: `../README.md`.

## Preservation rule (final)

This category is append-only in spirit even where the underlying
files are plain documents: new evidence is added as new dated
records or dated addenda, superseded records stay readable with
their successor named, and no record is edited to look current.
That rule is what makes the category usable as evidence at all.

## Detailed annex: record-kind handling matrix

| Kind | Examples here | Handling |
|---|---|---|
| Progress/session logs | `PROGRESS.md` | Append-only reading; dated entries quoted with dates |
| Censuses | `engine-todo-census.md` | Snapshot; regenerate before acting |
| Registers | `proven-blocked-register.md` | Exit only on evidenced unblocking |
| Readiness records | `pr-readiness.md` | Slice-bound; re-verify before reuse |
| Appendices | `.spec_appendix.md`, `SPEC_APPENDIX3.md` | Specification history; live code wins conflicts |
| Candidate lists | `GOOD_FIRST_ISSUES.md` | Triage fresh before picking items |

## Appendix reading order (`.spec_appendix.md`, headings read)

1. Appendix T — tensor conventions and invariants: definitions.
2. Appendix U — units and formulas: arithmetic reference.
3. Appendix V — file inventory snapshot: dated, re-list before use.
4. Appendix W — command cheat sheet: re-run before trusting.

## Unblocking protocol (blocked register)

1. Name the blocker precisely (host, toolchain, decision, data).
2. Produce clearance evidence (run output, commit, decision ID).
3. Append the clearance beside the entry; never delete history.
4. Update grind state in the same change.
5. If the blocker was a decision, cite the deciding entry.

## Cross-reference closure (expanded)

Engine index: `../README.md`. Superproject telemetry:
`fusion/docs/telemetry-and-planning/README.md`. Decisions digest:
`fusion/docs/decisions-and-rules/README.md`. Contributing:
`fusion/docs/contributing/README.md`.

## Detailed annex 2: appendix usage rules

| Appendix | Use | Never |
|---|---|---|
| T tensor conventions | Definitions and invariants | Override live headers |
| U units/formulas | Arithmetic reference | Quote without checking formulas |
| V file inventory | Dated snapshot | Treat as current listing |
| W command cheat sheet | Starting points to re-run | Execute blindly on new trees |

## Cross-reference closure (annex 2)

Engine index: `../README.md`. Superproject telemetry:
`fusion/docs/telemetry-and-planning/README.md`. Decisions:
`fusion/docs/decisions-and-rules/README.md`. Contributing:
`fusion/docs/contributing/README.md`.

## Detailed annex 3: record-handling checklist

- [ ] Original record text preserved verbatim above annexes.
- [ ] Snapshot counts labeled with their era.
- [ ] Blocked items exit only with clearance evidence.
- [ ] Appendices cited as history, live code wins conflicts.
- [ ] New evidence appended as dated addenda.

## Cross-reference closure (annex 3)

Engine index: `../README.md`. Telemetry:
`fusion/docs/telemetry-and-planning/README.md`. Decisions:
`fusion/docs/decisions-and-rules/README.md`. Contributing:
`fusion/docs/contributing/README.md`.
