# Grammar integration — memory root cause and capped-run method

> **Status: NON-EXECUTING method document.** Written during a static-only
> investigation. `test_grammar_integration` is under an operator execution
> ban (it repeatedly exhausted RAM and restarted the server) until the
> final phase. Nothing in this document authorizes running it outside the
> capped procedure in §6. No grammar test was executed to produce this file.

Evidence base: base commit `3d4b53d` (transformers, slice `grammar-mem`),
pinned reference `.ref/llama.cpp` @ `4f96610e`. Line citations for
"pre-fix" code refer to the tree at `3d4b53d`; the engine fix described in
§5 is in `src/inference/grammar.cpp` on `slice/grammar-mem`.

## 1. What was compared (and ruled out)

- **Test harness is a faithful port.** `tests/test_grammar_integration.cpp`
  vs upstream `tests/test-grammar-integration.cpp`: only namespace/type
  renames (43 insertions / 39 deletions, mostly identifiers). Its hot
  loops are small and input-bounded:
  - `parse_tokens()` (test:66-98) materializes one `token_and_piece` per
    input token/code point; the UTF-8 walker it relies on,
    `text::codepoint_from_utf8` (`src/tokenizer/text_unicode.cpp:30-79`),
    either advances `offset` or throws — the catch site increments
    `offset` (test:91-95). No non-advancing loop exists there.
  - `mask_allows()` (test:101-109) checks **one** candidate against each
    stack. `grammar_apply()`'s vocab-wide candidate materialization (§3.3)
    is therefore **not** exercised by this test; it is a production-path
    hazard fixed in the same pass.
  - `test()` (test:148-222) copies the initial stacks once per case
    (test:155) — proportional to the frontier, see §3.1.
- **Engine is a faithful port.** `src/inference/grammar.cpp` vs upstream
  `src/llama-grammar.cpp`: same structure, constants, and algorithms
  (identifiers renamed). No port-specific infinite loop was found in the
  test path. The unbounded-memory behavior below is inherited design,
  reachable in production through the sampler and in the test through
  schema-generated grammars (`test_schema`, test:226-228 →
  `json_schema_to_grammar()`), not a transcription bug.
- **Pre-existing partial caps (verified, kept):**
  - `MAX_REPETITION_THRESHOLD 2000` (`grammar.cpp:25` pre-fix): `{min}`
    with `min > 2000` throws (pre-fix :734-736); a rule-count product
    check throws (pre-fix :576). Existing parser tests lock in the
    outcomes: `"a"{5000}`, `"a"{5000,}`, `"a"{5000,6000}` must fail and
    `"a"{0,5000}` / `"a"{3,5000}` must parse as unbounded
    (`tests/test_grammar_parser.cpp:159-169,193-226`;
    `tests/test_grammar_portable.cpp:48`).
  - `GRAMMAR_RECURSIVE_LIMIT 256` (pre-fix :26): group nesting in the
    parser (pre-fix :673-674) and rule-chain depth in left-recursion
    detection (pre-fix :1229-1231).
  - Schema conversion depth 128: `kSchemaRecursiveLimit`
    (`src/inference/json_schema_to_grammar.cpp:23`,
    `src/inference/json_schema.cpp:19`); JSON parse depth 128
    (`src/server/json_parser.cpp:33`).
  - None of these bounds stack frontiers, candidate decoding, the lazy
    trigger buffer, or left-factoring work. That gap is the bug class.

## 2. Root cause, in one paragraph

The engine's pushdown **stack frontier is unbounded**: advancing one
stack expands every alternate of every nested rule reference, keeping a
heap copy of each distinct intermediate stack in a `std::set` plus a
worklist, with no budget at any layer (init, accept, or candidate
rejection). Distinct-stack counts can grow **multiplicatively** in
grammar size, so a small grammar string can demand astronomical memory.
Repetition accounting compounded this by counting *rules* instead of
*elements*, letting long literals repeat into gigabyte rule vectors
while passing the existing check. Two further unbounded materializations
(vocab-wide per-token decode vectors in `grammar_apply()`, and the
ever-growing lazy trigger buffer) share the same shape. Logging macros
are compiled out (`GRAMMAR_LOG_*` are no-ops, pre-fix :7-10), the ctest
registration allowed 300 s (`tests/CMakeLists.txt:149,209` pre-fix) with
no `RESOURCE_LOCK`, so a runaway process could allocate for five minutes
— including alongside other tests under parallel ctest.

## 3. Unbounded paths, quantified (static analysis)

Type sizes used below: `GrammarElement` = 8 bytes
(`include/quant/grammar.h:38-41`); `GrammarStack` = 24-byte vector +
heap array of 8-byte pointers (`grammar.h:58`); `GrammarCandidate` =
32 bytes (`grammar.h:49-55`); one decoded code-point vector object = 32
bytes in a `pair` (`grammar.h:49-61`).

### 3.1 Stack frontier in `grammar_advance_stack()` — the primary hazard

Pre-fix `src/inference/grammar.cpp:982-1063`: a `todo` worklist (:986)
and `std::set<GrammarStack>` `seen` (:997); each rule-reference expansion
copies the whole stack per alternate (:1024). Consider the grammar
family `r_i ::= r_{i-1} "a_i" | r_{i-1} "b_i"` (distinct continuation
pointer per alternate): advancing the root yields 2^depth distinct
terminal stacks from O(depth) grammar text. At depth 30 that is ~10^9
stacks; each retained stack costs a set node (~48 B) + vector object
(24 B) + heap allocation (depth × 8 B, malloc-rounded) ≈ 300 B, i.e.
the process OOMs long before any check could fire — there was no check.

This is called from every relevant site: initial stacks in both
`grammar_init()` overloads (pre-fix :1518-1538, :1622-1642), every
accepted char/token (`grammar_accept_char` :1310-1319,
`grammar_accept_chr` :1284-1308, `grammar_accept_token` :1798-1859, whose
per-code-point frontier was never deduped between code points), and
every candidate-rejection step (`grammar_reject_step` :1323-1394 →
`grammar_reject_candidates` :1398-1456, where each level retains a full
frontier copy, :1416/:1447 — retained total = depth × frontier, also
unbounded). `grammar_clone()` (:1676-1678) deep-copies whatever frontier
exists. The integration test reaches this via `grammar_init()` +
`mask_allows()`/`grammar_accept_token()` on direct and schema-generated
grammars; schema conversion (`build_repetition`,
`src/inference/json_schema_to_grammar.cpp:49-77`, emitting `{min,max}`
text at :69) is the realistic input amplifier.

Honesty note: the 2^depth family is a *proof of unboundedness*, not a
claim that a specific integration case hits depth 30. Which case first
crossed the machine's RAM cannot be determined without executing the
test, which remains banned. The fix therefore bounds the mechanism at
every site instead of patching one case.

### 3.2 Repetition expansion counts rules, not elements

`handle_repetitions` (pre-fix :541-609) checks
`n_prev_rules * total_rules > 2000` (:576) but then copies
`prev_rule` — the whole repeated item — once per repetition count
(inline inserts :584-586; one generated rule of that size per optional
step :593-603). A 100k-char literal (100 KB of grammar text, one rule)
with `{2000}` passes the rule check (1 × 2000) and materializes
200M elements × 8 B = **1.6 GiB** in one rule vector. Groups make the
rule count itself an undercount: after parsing `(...)`, `n_prev_rules`
is reset to the generated-*symbol* count (:681), which is ~1 for exact
repetitions that generate no symbols, so `((a{2000}){2000})` passes each
level's check while denoting 4M accepted chars (retained elements stay
small there — pointer continuations — so this sub-case is a time/accept
risk, noted in §7, not a retained-memory one). The product check itself
was also overflowable (`uint64_t` wrap) on crafted input.

### 3.3 `grammar_apply()` materializes one decode vector per candidate

Pre-fix :1695-1716 (called vocab-wide from
`Sampler::sample_with_grammar`, `src/inference/sampler.cpp:187-204`,
which builds a full-vocab candidate array at :192): every eligible token
was UTF-8-decoded into its own `vector<uint32_t>` kept alive for the
whole call. At 256k vocab, avg piece 6 B: 256k retained heap allocations
plus the 256k × 32 B candidate array, repeated **per generated token** —
peak churn/fragmentation in the tens-to-hundreds of MiB per step.
`token_to_piece()` itself is allocation-free (reference into the
preloaded cache, `src/tokenizer/vocab.cpp:365-370`); the blow-up was the
per-call re-decoding copies. `grammar_reject_candidates()` added
per-level index/frontier copies on top (§3.1).

### 3.4 Smaller unbounded tails

- **Lazy trigger buffer** (`grammar_accept`, pre-fix :1737-1739):
  appends every accepted piece until a trigger fires — unbounded in
  token count for a never-triggering lazy grammar (production path;
  the integration test uses `lazy=false`).
- **Left-factoring** (`grammar_left_factor`, pre-fix :1075-1217):
  `while (changed)` rescans all rules per pass (:1102), copying suffixes
  (:1198-1202) into retained generated rules (:1212). Each factoring
  strictly reduces total elements (≥4 alternates × ≥1-char prefix), so
  it converges in theory, but passes × rules × elements work and
  retained generated rules were uncapped before any post-check could run.
- **Retained grammar size**: no cap on rule count or total elements from
  any source (grammar text, repetition synthesis, the
  `GrammarElement**` init overload, or left-factoring).

## 4. Failure-mode principle for the fix

Caps must **fail loudly, never truncate silently**: a truncated stack
set or candidate set would silently change masking semantics (accepting
forbidden tokens or rejecting valid ones). `grammar_init()` failures
return `nullptr` with a stderr message; parse failures return `false`
(existing contract); accept/apply budget failures throw
`std::runtime_error` (the existing failure channel of
`grammar_accept_token()`/`grammar_accept_str()`, and of
`grammar_advance_stack()`'s pre-existing `"fatal error"` path).

## 5. Fix applied (engine only, `src/inference/grammar.cpp`)

Budgets are `static constexpr` at the top of `grammar.cpp` (next to the
existing `MAX_REPETITION_THRESHOLD` / `GRAMMAR_RECURSIVE_LIMIT`):

| Budget | Value | Enforced at |
|---|---|---|
| `kGrammarMaxStacks` | 16 384 deduped stacks | init (both overloads), `grammar_accept_char`, `grammar_accept_token` (per code point and final) |
| `kGrammarMaxStacksTransient` | 65 536 accumulated | inside `grammar_advance_stack()` |
| `kGrammarMaxAdvanceSeen` | 65 536 seen / pending | inside `grammar_advance_stack()` (`seen` set, `todo` worklist) |
| `kGrammarMaxRules` | 65 536 rules | parser post-check, both init overloads (pre/post left-factor), left-factor loop |
| `kGrammarMaxTotalElements` | 1 048 576 elements (~8 MiB of elements) | same sites |
| `kGrammarMaxRepetitionElements` | 1 048 576 per expansion | `handle_repetitions`, before copying; rule-count product made overflow-checked |
| `kGrammarMaxLeftFactorPasses` | 256 passes | `grammar_left_factor()` loop + rule push |
| `kGrammarMaxTriggerBufferBytes` | 16 384 B | `grammar_accept()` lazy path |
| `kGrammarMaxCandidateCodepoints` | 16 777 216 (~64 MiB arena hard bound) | `grammar_apply()` pre-pass, before materializing |
| `kGrammarMaxRejectDepth` | 1 024 code-point levels | `grammar_reject_candidates()` |
| `kGrammarMaxRejectRetainedStacks` | 131 072 stacks across levels | `grammar_reject_candidates()` |

Behavioral changes, all semantics-preserving for in-budget grammars:

1. **Frontier dedupe is now sort+unique once per accumulation site**
   (`grammar_dedupe_stacks()`), replacing per-insertion linear `find`
   scans in `grammar_advance_stack()` and `grammar_accept_token()`:
   O(n²) → O(n log n) dedupe, and the frontier is a set semantically —
   stack order is not observable by masking/accepting. Within a single
   advance call the `seen` set already guaranteed uniqueness, so the
   inner finds were redundant.
2. **`grammar_apply()` decodes into one reserved flat arena**
   (`sum(piece.size()+1)` upper bound reserved up front, so stored
   `code_points` pointers stay valid; per-token decode temporaries die
   each iteration). Retained decode storage goes from N heap allocations
   to one arena (256k vocab × ~6 B × 4 B ≈ 6 MiB typical).
3. **`grammar_reject_candidates()` takes its frontier by value** and
   moves it into level 0 (one fewer full-frontier copy on the
   per-stack test/production mask path).
4. **Repetition max clamp kept, now loud**: `max > 2000` still clamps to
   unbounded (locked in by `test_grammar_parser`), but prints a stderr
   warning naming the semantic looseness.
5. **Init hardening**: retained-size budgets checked before and after
   left-factoring in both `grammar_init()` overloads; initial-stack
   construction wrapped so budget throws become loud `nullptr` init
   failures; `start_rule_index` bounds-checked in the element-array
   overload.
6. **Accept stays streaming** over code points (already the design);
   the change adds between-code-point dedupe + budget checks so a
   converging frontier cannot multiply mid-token, and the trigger
   buffer is capped.
7. `tests/CMakeLists.txt`: `test_grammar_integration` gains
   `RESOURCE_LOCK "grammar_mem"` (TIMEOUT 300 already registered via
   `_long_timeout`). This is a scheduling guardrail, not a memory cap —
   see §6.

Build proof for this change (final phase must still run the full build):
`clang++ -std=c++20 -Wall -Wextra -I include -c src/inference/grammar.cpp`
compiles clean except three pre-existing warnings (`struct Vocab`
mismatched-tags ×2, unused `print_rule_binary`). No test was executed.

## 6. Capped-run method for the final phase (operator ban lifted only)

ctest has **no native memory-cap flag**: `RESOURCE_LOCK` only serializes
tests sharing a lock value (with a single lock holder it does not limit
concurrency against other tests — `-j1` does), `--test-dir` selects the
build tree, and `--timeout` sets the *default* timeout (the registered
`TIMEOUT 300` property governs this test). Memory limiting therefore
needs an external wrapper (Windows Job Object with
`JOB_OBJECT_LIMIT_PROCESS_MEMORY`, or a monitor-and-kill loop). Procedure:

1. **Preconditions.** Engine fix merged; ban explicitly lifted by the
   operator; no other heavy jobs on the machine; a fresh build tree.
2. **Build serially, prerequisites first** (small fixtures before the
   integration binary):
   ```
   cmake -S . -B build-grammar-final -DCMAKE_BUILD_TYPE=Release
   cmake --build build-grammar-final -j1 --target test_grammar_parser test_grammar_portable test_grammar_integration
   ```
3. **Run the small targets first**, each alone, still under the wrapper:
   parser + portable exercise parse caps and `grammar_apply` masking in
   seconds and are the canaries for budget regressions.
4. **Run the integration binary last, alone, capped.** Note the binary
   is all-or-nothing (`main()` runs every suite sequentially,
   test:1704-1721, no case selection argv). Capture stderr: each case
   prints `⚫ Testing …` (test:149) before running, so the last printed
   line before a kill identifies the suspect case for a follow-up
   out-of-tree harness — do not edit the test to bisect on the server.
   Suggested invocation shape (wrapper enforces memcap + wall-clock,
   since neither ctest flag caps memory):
   ```
   ctest --test-dir build-grammar-final -R ^test_grammar_integration$ -j1 --output-on-failure
   ```
   under a wrapper equivalent to (PowerShell sketch, to be saved as a
   final-phase script, not part of this change):

   ```powershell
   # run-grammar-capped.ps1 — memcap + wall-clock kill wrapper (sketch)
   param([string]$TestDir = "build-grammar-final", [long]$MemCapBytes = 1GB, [int]$TimeoutSec = 180)
   $p = Start-Process ctest -ArgumentList "--test-dir",$TestDir,"-R","^test_grammar_integration$","-j1","--output-on-failure" -PassThru -NoNewWindow
   $deadline = (Get-Date).AddSeconds($TimeoutSec); $peak = 0
   while (-not $p.HasExited) {
       Start-Sleep -Milliseconds 100
       # NOTE: sample the test exe child, not ctest itself (track by ParentProcessId)
       $kids = Get-CimInstance Win32_Process -Filter "ParentProcessId=$($p.Id)"
       foreach ($k in $kids) { $ws = (Get-Process -Id $k.ProcessId -ErrorAction SilentlyContinue).WorkingSet64; if ($ws -gt $peak) { $peak = $ws } }
       if ($peak -gt $MemCapBytes -or (Get-Date) -gt $deadline) { taskkill /PID $p.Id /T /F; throw "capped kill: peak=$peak" }
   }
   "exit=$($p.ExitCode) peakWorkingSet=$peak"
   ```

   Prefer a Job Object wrapper (`JOB_OBJECT_LIMIT_PROCESS_MEMORY` +
   `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) where available — polling can
   miss sub-100 ms spikes, though the engine budgets in §5 bound grammar
   transients to tens of MiB, so a 1 GiB cap has wide margin over
   legitimate need (test strings/schema text are KB-scale; the binary's
   fixed footprint dominates).
5. **Pass criteria.** Exit 0 within the wall-clock budget; peak working
   set recorded and under cap; no budget-exceeded messages on stderr.
   A loud budget throw is a *correct* outcome to investigate (grammar
   over budget), never a reason to raise caps blindly or retry-loop.
6. **On any capped kill:** keep the ban, preserve captured stderr (last
   `⚫` case = suspect), and analyze offline. Do not re-run with a higher
   cap on the server to "see if it passes".

## 7. Remaining risks (honest residuals)

- **Trigger case unproven.** Static analysis proves unbounded paths and
  bounds them; it cannot prove which integration case first exhausted
  RAM without executing (banned). If the final-phase capped run still
  kills at 1 GiB, the mechanism is outside these budgets — capture the
  last `⚫` line and re-investigate that case statically.
- **Retained-stack worst case is still tens of MiB** by design
  (131 072 retained reject stacks at depth ~32 pointers ≈ 45 MiB
  theoretical; typical depths 1-4 keep it ~10 MiB). Caps bound growth;
  they do not make pathological grammars cheap.
- **Nested exact repetitions** (`((a{2000}){2000})…`) retain few elements
  but denote exponential-length languages; accepting such input is a
  *time* risk (bounded by input length × frontier), not addressed here.
- **`{min,max}` with max > 2000 clamps to unbounded** (pre-existing,
  test-locked): grammar accepts more than stated. Loud warning added;
  a future schema-side decision could instead raise the threshold.
- **Schema conversion itself** materializes the full GBNF string before
  parser caps apply (`format_grammar()` copies, json_schema_to_grammar
  :1087-1093). Amplification over the input schema is small (rule names
  and separators), and depth is capped at 128, but a huge enum schema is
  proportional to its already-materialized JSON input.
- **`symbol_ids` map** during parsing holds one entry per distinct name
  (≤ elements referencing names); bounded indirectly by the element cap
  and proportional to grammar text length. Not separately capped.
- **Budget throws in apply/accept propagate** to sampler/seam callers;
  callers that do not catch `std::runtime_error` will terminate loudly
  rather than degrade — intended (loud > silent corruption), but the
  final-phase integration review should confirm seam callers handle it.
