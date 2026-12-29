# Engine Mechanisms — Detailed Record (Attention G/S, NCM, DSpine, EAIN, Loops)

> **Provenance.** Regenerated 2026-12-29 as a faithful distillation of the
> snapshot-mirror master plan's mechanism sections (attention core, NCM,
> DSpine, neurons/EAIN, G/S design note, loop taxonomy) re-checked against
> the live tree at HEAD `52f52a5c`. **Live code wins.** Snapshot line
> anchors are era records — the live attention entry point today is
> `Attention::forward` in `src/model/transformer.cpp` (around line 339),
> not the snapshot's line 295-era anchor. Design statements below are
> labeled as design; nothing here upgrades a design to a shipped feature.

**Status honesty box (read first).** Of the mechanisms in this page, the
baseline attention, the hybrid scheduling seams (`HybridAttnKind` /
`build_hybrid_schedule` in the hybrid headers/sources), the delta-net
builder (`src/model/arch/delta_net_base.cpp`), and an EAIN research module
(`src/trainer/research_eain.cpp` + `include/quant/research_eain.h`) exist
in the live tree. The G/S gate, NCM generation, DSpine drafting, and a
complete EAIN unit are recorded designs with gated plans — VL-JEPA is
likewise research-recorded only (zero JEPA matches in `src/`/`include/`
at the 2026-12-29 audit). Loop Quantization (Track B) has never been
implemented anywhere. Presence in this page is never a support claim.

## 1. The attention core: baseline and Fusion form

Baseline (unchanged definitions of Q, K, V; the change is additive):

```
Attention(Q, K, V) = softmax(QKᵀ / √d_k) · V
```

Fusion form — five letters **Q, K, T, V, G**, with **S** the argument that
makes `G` work:

```
Attention(Q, K, V, G, S) = softmax(QKᵀ · G(GS) / √d_k) · V
```

| Piece | Job | Failure it answers |
|---|---|---|
| **G — Gate** | Learned, length-invariant relevance gate: decides per token how much depth to spend and which slice of state to consult | Context rot (keep a relevant token's mass constant as `n` grows, instead of `1/n` dilution); lost-in-the-middle (position-independent opportunity); O(n²) cost (compute against the index, common case O(n)) |
| **S — Structure** | Compact, indexable, never-discarded representation of everything seen, backed by the `.idx` index | "Never forgets": nothing is evicted out of existence — it moves *into* the index. Window doubling (4M → 8M → 16M) because history cost lives in `S`, not the attention matrix |

### Where it lands in live code

Snapshot anchors (era record, 2026-11): Q/K/V projections, RoPE, KV-cache
append, YARN pre-scale, the guarded `scale = 1/√head_dim`, GQA expansion,
the long/short path split, and the position-dependent causal mask named as
exactly the lost-in-the-middle term; insertion points were the scale site
and the score-build sites. Live today: `Attention::forward` begins around
`src/model/transformer.cpp:339` and already validates KV head counts from
the cache (an A-cluster fix). **Re-derive insertion points from the live
function before editing** — the snapshot's line numbers have drifted, as
snapshot anchors always do.

## 2. G design statements (G1–G8, distilled from the design note)

| # | Statement |
|---|---|
| G1 | Backbone Form B on both axes: on the sequence axis `G(GS)` selects `m ≪ n` keys from index `S` and softmaxes over those `m` with a `log m` normaliser (length-invariant, O(n)); `m = n, G ≡ 1` recovers today's softmax by construction. On the depth axis the same mechanism is attention over preceding layer outputs. |
| G2 | No new router module: route by reading scores already computed (post-hoc readout default). Learned-gate vs readout stays an open decision with a fixed-repeat ablation mandatory. |
| G3 | Routing cost decoupled from width: use low-dimensional routing keys for any G-side scoring; a single shared depth query degrades as width grows (recorded scaling hazard). |
| G4 | Depth-axis correction (Form C) is required as a hypothesis: the factorial dead-zone result lives in the residual-depth path. Caveat: the result assumes distinct per-layer operators; under weight-tied loops the constant is an open unknown until measured on a tied loop. |
| G5 | Attend over deltas, not cumulative states: routing over cumulative states collapses to near-uniform weights at depth; per-sublayer deltas restore contrast. `S` depth entries therefore store deltas, and the gate asserts routing contrast, not just output correctness. |
| G6 | Exit gate specified: per-step exit probability from the hidden state; Q-exit rule at inference (deployment knob); LR warmup + recovery coefficient + smoothed exit loss in training. Monitor the exit distribution directly — the LM loss will not show the collapse. |
| G7 | The policy must shrink work, not just depth: inactive tokens skip deeper recursions including their attention and KV work. This is a requirement on the hybrid-schedule seam, not an optimisation. |
| G8 | Norm interaction is a checkable risk (pre-norm block vs depth attention preferences in the literature); the unnormalised-gate form stays behind an experimental flag with its own gradient check, because it breaks the normaliser contract. |

## 3. S design statements (S1–S6, distilled)

| # | Statement |
|---|---|
| S1 | Bounded is state of the art: sliding-window depth attention matches or beats full-history at larger recurrent depths, so `S` is a bounded, sliding, persistent index — eviction *into* `S`, never deletion. |
| S2 | Two axes in one index: sequence history and depth history (depth entries carry the deltas of G5). |
| S3 | Position-independence constraint: the index is not position-ordered; keying by position would re-introduce the bias `G` exists to kill. |
| S4 | KV-cache policy must be stated: naive per-pass KV sets vs a shared-KV scheme (recorded recommendation: shared-KV; decision left open with its ledger id). |
| S5 | Loop-entry identity path: quantized perturbation without an identity path feeds back through later loop steps (the feedback-exposure failure); looped entry gets an identity path and calibration accumulates Hessians over all recurrence steps. |
| S6 | Quantization-first discipline: `G` is a normalisation over an attention row, and extra normalisation channels amplify sinks/outliers/low-bit error — so `G` goes inside the quantization test set from day one, at every wire BPW, FP and INT families both. |

Deliberately open forks recorded with the design (each keeps its ledger
id; recommendations recorded, rulings not fabricated): learned gate vs
post-hoc readout; B+C composite confirmation; single- vs multi-stream
depth routing and routing-key dimensionality; Loop-µP scaling adoption;
residual-interface choice; KV policy; default loop ladder (recommendation
recorded: start T = 2, measure to 4); `G` in the quant set from day one
(recommendation: yes); weight-tied dead-zone measurement; work-shrinking
routing seam.

## 4. NCM — Next-Concept Modeling (generation shape)

**What it is.** A two-stage coarse-to-fine framework (arXiv 2610.14162):
a multiscale residual VQ-VAE encodes text into a hierarchy of discrete
codes with growing level lengths; a transformer generator then predicts
one level at a time, all codes within a level in parallel, conditioned on
earlier levels. It still uses a transformer — it changes *what* is
predicted (discrete codes, not words) and *the order* (coarse → fine, not
left → right). It does not replace transformers.

**Reported results (paper's own baselines, read carefully).**

| Benchmark | Reported result (vs its diffusion baseline) |
|---|---|
| XSum | ROUGE-L parity, 31× faster |
| LM1B | Better perplexity, 21× faster |
| OpenWebText | Competitive, 10× faster |
| Sudoku | Beats AR and diffusion baselines with fewer evaluations |

The recorded caveat travels with every number: the headline speedups are
versus diffusion baselines on task-specific checkpoints at modest scale.
There is no general-purpose NCM assistant to drop in; reconstruction
fidelity for exact details (names, numbers) is the sharpest open risk.

**Landing design in this engine.** Stage 1 trains the VQ-VAE tokenizer over
discrete code levels and freezes it. Stage 2 trains the generator with the
tokenizer frozen. In engine terms: the token head changes from next-token
logits to per-level discrete-code logits, and the generation loop changes
from left-to-right to level-by-level. This lands downstream of the
attention core (build `G`/`S` first, layer NCM on top), and the recorded
default adoption path is incremental — tokenizer + generator trained over
the attention core as a separate objective — because it is far lower risk
than a fused run. Composition order recorded: engine, then NCM, then
DSpine (DSpine needs a stable target to draft for). Status: recorded
design with gated plan; not a shipped generation mode.

## 5. DSpine — Adjacent Causal Injection (token-loop acceleration)

**What it is.** A speculative-decoding drafter (arXiv 2609.36173) that
conditions successors on predecessor features *early* (inside every layer
of a small block-causal drafter backbone), instead of after the backbone.
Verification is lossless, so it composes behind any generator without
changing outputs; acceptance length is the only quality metric.

**The four parts (distilled).**

| Part | Mechanism |
|---|---|
| Unified transfer space | A fixed PCA-whitened table derived from the target LM head; predicted features and decided tokens enter through the same pathway, no vocab decode needed to pass information between positions |
| Gated adjacent injection | After every drafter layer, each position receives a gated message from its immediate predecessor only (layer-shared projections, per-layer output projection; pre-update features everywhere, so injection is parallel within a layer) |
| Transition cache | Last-write refinement at the final layer scores candidates conditioned on each predecessor candidate; all pairs are enumerated into a cache the selection walk then follows |
| Embedding supervision | Directional (embedding-space) supervision per layer with block-position decay; the ablation record warns that forcing intermediate states to classify tokens hurts — supervision shape matters |

**Recorded training shape.** Five-layer drafter, block 16 (1 anchor + 15
candidates), injection parameters ≈ 3% of the drafter, embedding loss
blended with a distillation loss, correct-predecessor curriculum annealed
to zero, target embeddings/head frozen. Paper numbers (acceptance length
and throughput vs named baselines) are the paper's measurements on its
hardware and benchmarks — re-measure on our host before quoting locally.

**Boundaries, stated plainly.** DSpine is not a context fix (context rot /
lost-in-the-middle belong to G/S), not a quality change, and not a
drop-in: released drafters are target-specific, so our drafter trains on
our corpus; exact released-checkpoint identifiers must be verified at
landing time; transfer-space rank and related appendix values must be
extracted from the paper at landing time.

## 6. EAIN — Enhanced AI Neurons (the unit programme)

**The gap, exactly.** The workspace is rich in module-level analogues —
per-parameter Fisher importance and anchors (ECC in
`include/quant/continual_engine.h`), importance decay, reward /
prediction-error / curiosity signals (`reward.h`, `world_model.h`), a
bounded per-entry state memory, MoE gating, and the AGI subsystem
(`src/agi/`, 9 files live) — but at snapshot audit there was **no
unit-level** time constant, threshold, refractory period, per-unit
eligibility trace, or soma-like integration anywhere. EAIN is therefore a
new unit type whose per-unit state sits on top of existing signals; it
cannot be assembled by renaming what exists. Live-tree note: an EAIN
research module now exists (`src/trainer/research_eain.cpp`,
`include/quant/research_eain.h`); its presence is research-phase work,
not a completed hybrid neuron.

**Primitive → literature map (recorded).**

| Missing primitive | Recorded source line |
|---|---|
| Time constant inside the unit | Liquid time-constant networks (state-coupled, bounded, universal-approximation line) |
| Threshold / spike | Surrogate-gradient spiking line, incl. the support-width dilemma |
| Refractory period | Inhibitory LIF constructions (closest recorded analogue) |
| Per-unit local update | Three-factor rules + eligibility traces, no backprop; plus the differentiable neuromodulation line |
| Two-compartment state | Two-compartment LIF variants tuned for short- and long-term memory |
| Reward-prediction-error modulation | Neuromodulated plasticity trained end-to-end (measured gains on RL and supervised tasks) |
| Permanence | Already in-repo: ECC/Fisher consolidation |

**The trap to avoid.** Recorded evidence warns that temporal branches can
contribute little to gradients; spikes for their own sake do not help.
Gains must come from the two mechanisms with measured wins — liquid time
constants (expressivity) and neuromodulated plasticity (what learns when)
— and everything else (spike counts, refractory periods, energy claims)
earns its place by ablation, not by resemblance.

**Concrete unit shape the literature supports.** Liquid per-unit `tau`
(state- and input-dependent), an eligibility trace, two compartments
(soma = fast/short-term, dendrite = slow/long-term), weight updates
modulated by reward-prediction error (the existing reward model is the
modulator source), Fisher consolidation deciding what persists — all
differentiable. Scope warning recorded with the design: the biological
side is not fully understood, so the implementable subset is per-unit
importance/decay + thresholded activation + locally-modulated plasticity
+ offline consolidation. Not a biology simulation.

**Continual stacks — no consolidation (explicit ruling).** Three parallel
continual implementations exist (the full Fisher/anchor engine, an
adapter-side stability–plasticity rule recorded as never instantiated,
and a third trainer entry point). Consolidating them was explicitly
rejected by operator ruling. EAIN builds on the existing machinery as-is;
which stack it sits on remains an open design decision.

## 7. Loop taxonomy and training (the two transformer types)

**Taxonomy.** A traditional transformer uses each layer's parameters once;
a looped transformer applies the same parameters repeatedly (effective
depth = stored layers × loops, parameter count unchanged). Three loop
shapes: **model-loop** (whole stack repeated), **block-loop** (middle
segment repeats with input injection), **layer-loop** (each layer applied
recurrently before passing output onward). A second taxonomy cuts by
recurrence axis — depth vs step — and the sequence-axis context work sits
on the step side; the two must not be conflated.

**What looping does not change.** Sequence-axis attention is unchanged by
looping (the strongest open looped models keep their backbone attention
exactly and change the schedule), and the training objective stays the
standard autoregressive loss. Looping buys depth, not a new attention.

**What it changes.** Parameters stay flat while compute scales with loop
count; the KV cache grows per pass (hidden states differ per pass) unless
a shared-KV scheme is adopted; the forward pass becomes a discrete
dynamical system whose stability is a training problem; the residual
stream grows linearly in loop count for shared layers (correlated
increments), unlike the √L growth of distinct layers; input injection
(loop index, halting state, or injected input) becomes a design axis.

**Three attention axes.** (1) Sequence axis — unchanged by looping; where
the context-rot fight lives. (2) Depth axis — a layer attending to
previous depths; the one place looping genuinely changes attention, and
the home of the G/S mechanism (sliding-window depth attention is the
recorded state of the art, so a bounded `S` is not a compromise).
(3) Workload axis — per-token depth policies that also shrink attention
and KV work for inactive tokens; the direct precedent for the hybrid
schedule seam.

**Training stability record.** Exit gates can collapse silently (the LM
loss does not show it — monitor the exit distribution); warmup, a recovery
coefficient, and smoothed exit loss are the recorded countermeasures.
Loop-µP scaling (residual branch scaled by loop count, learning rate
independent of it) is the recorded cheap fix for residual growth, with a
residual-interface redesign as the alternative. Depth curricula,
correctness-directed depth masks, truncated backprop, and stochastic
stopping are recorded curriculum options. Honest ceilings: out-of-
distribution spread is measurably worse for looped models (≈10× in the
survey record); matched-compute comparisons tie on math and trail on
knowledge; stability fixes are unvalidated above a few billion parameters.
The marginal return decays fastest after the second loop — the recorded
default is T = 2, measured up to 4. Loop Quantization (quantizing such
models) remains never-implemented flagship work: feedback exposure at the
loop-entry adapter and calibration blindness are its two recorded
obligations (see the research-foundation section of the root README).

## 8. Four levers, one trunk (composition summary)

| Lever | Axis it changes | Mechanism |
|---|---|---|
| G/S | What gets attended, and for how long | Length-invariant gate over a persistent index (§1–3) |
| Loop routing | Depth per token | Per-token recursion with work-shrinking KV/attention (§7) |
| NCM | Generation shape | Coarse-to-fine discrete-code levels in parallel (§4) |
| DSpine | Token-loop cost | Lossless adjacent-injection speculative drafting (§5) |

The four multiply because they touch orthogonal axes. Recorded landing
order: engine attention core first, then NCM, then DSpine. EAIN (§6) is
the neuron-level programme underneath whichever trunk carries it.
