# Ladder Contract — Detailed Record (Live Truth + Era History)

> **Provenance.** Regenerated 2026-12-29 as a faithful distillation of the
> snapshot-mirror Operation Clean records (ladder contract, K-shift design,
> and the D-01..D-65 decision snapshot) re-checked against the live tree at
> HEAD `52f52a5c`. **Live code wins:** whenever a snapshot-era value and the
> live header disagree, this page states the live value and labels the
> snapshot value as its era's record. Era labels used below:
> `69-era` = Operation Clean baseline; `138-era` = K-shift landing era;
> `153-era` / `154-era` = D-59 / D-66 additions; live = the 156-format tree.

## 1. Current truth (verify it yourself)

| Fact | Live value | Source of truth |
|---|---|---|
| Live formats | `FORMAT_COUNT = 156` | `include/quant/types.h` |
| Id address space | `FORMAT_ID_SLOTS = 195` | `include/quant/types.h` |
| Validity | `kFormatValid[195]` — exactly 156 ids live | `include/quant/types.h` |
| Validity predicate | `kFormatValid` + `wire_format_valid()` only | `include/quant/types.h`, `format_compat.h` |
| Grid | every wire BPW on `.0 / .25 / .50 / .75` (plus declared SPIRE sub-1 members) | `format_bpw()` |

Progression recorded in the header comment itself: **138 → 153 → 154 → 156**.
Any count in this document can be re-derived with:

```powershell
rg -n "FORMAT_COUNT|FORMAT_ID_SLOTS" include/quant/types.h
ctest --test-dir build-norm -C Release -N   # registered tests need a configured tree
```

## 2. Era map — what each number meant when it was current

| Era | Count | What changed | Status of the record |
|---|---|---|---|
| 69-era | 69 live, 105 slots | Operation Clean baseline: L/M/H pattern, GRP rewired down to name, halves folded, 36 id holes | Historical baseline. Retained below for provenance; **not** the implemented count today. |
| 138-era | 138 live, 180 slots | K-shift (D-34..D-54): suffix alphabet `{_0, K_L, K_M, K_H}`, `.75` joins the grid, MX full grid, ExoSpan 5-bit family, FP8 pair | Landed. The K-shift *design* targeted 137; the landed tree carried 138. Design numbers are era records. |
| 153-era | 153 live, 195 slots | D-59 completion: MX base-1 completion + MX base-2 full family (plain + GRP), ids 175–189 appended after 174, no renumbering | Landed. |
| 154-era | 154 live | D-66: `Q_SPIRE_075` (0.75 BPW) at id 190 — a group-sparse sign member below `Q_1` | Landed. |
| Live (156) | 156 live, 195 slots | D-68: `Q_SPIRE_050` (0.50) id 191 and `Q_SPIRE_025` (0.25) id 192 appended | Current truth. |

The snapshot ladder file's own amendment banner already warned that its
69-format table was the superseded baseline and that the live header wins.
This page follows that banner to its current conclusion.

## 3. Naming scheme (live)

- Suffix alphabet across plain, GRP, and MX families: base (`_0`, written as
  the plain name), `K_L` = base + 0.25, `K_M` = base + 0.50, `K_H` = base + 0.75.
- Numeric decimal suffixes (`_5`, `_25`, `_50`, `_75` as tier names) are banned.
- Renames keep ids and wire. Old spellings survive only as non-parseable
  "formerly known as" aliases; the legacy alias spellings were removed.
- **Ternary's only home:** `Q_1_K_M` (id 12) is pure ternary at exact 1.50 BPW.
  In the 69-era record the same wire was named `Q_1_K_H`; D-36 renamed it when
  the suffix letters shifted up one grid step. `Q_1_K_H` today is id 73 at
  1.75 BPW, LOCKED. Expect this rename to be the most common stale-reference
  trap in old documents.

## 4. Live census by group

| Group | Ids | Count | State |
|---|---|---:|---|
| Plain bases `Q_1..Q_32` | 0–9 | 10 | Live |
| Plain `K_L`/`K_M` pairs (B in 1,2,3,4,6,8,12,16,24) | 11–36 (holes between pairs) | 18 | Live |
| GRP bases `Q_G_1..Q_G_24` | 37–45 | 9 | Live (byte-identical alias of plain base, §6) |
| GRP `K_L`/`K_M` pairs | 47–72 (holes between pairs) | 18 | Live |
| `K_H` tier, plain + GRP (+0.75) | 73–90 | 18 | LOCKED (Gate-Lift, §5) |
| MX original set (now `*_K_M` names) | 91–104 | 14 | LOCKED **and** D-13 quarantined (§5) |
| 5-bit family `Q_5`/`Q_G_5` | 105–110 | 6 | LOCKED |
| MX full grid `_0`/`K_L`/`K_H` (plain + GRP) | 111–152 | 42 | LOCKED |
| `Q_MX_1_K_H` mixed target (1.75) | 153 | 1 | LOCKED |
| FP8 pair `Q_F8_E4M3` / `Q_F8_E5M2` | 173–174 | 2 | LOCKED |
| D-59 MX base-1/base-2 completion | 175–189 | 15 | Live |
| SPIRE sparse members | 190–192 | 3 | Live |
| **Total** | | **156** | `FORMAT_COUNT` |

Id holes that remain unnamed today: the between-pair gaps in the plain and
GRP ranges (18 ids), the 154–172 gap (19 ids), and 193–194 (2 ids) — 39
holes in total (195 slots − 156 live). The 69-era record retired 36 holes;
several of those id ranges were later filled by the `K_H` tier, which is why
the live hole count is not 36.

## 5. LOCKED, Gate-Lift, and the D-13 quarantine (three different axes)

| Axis | Meaning | Live extent |
|---|---|---|
| LOCKED (D-35 Gate-Lift) | Valid id in the registry; writer-refuse and registry-skip until implementation + benches promote it to LIVE | 83 ids carry the LOCKED mark in the enum comments (18 `K_H` + 14 MX original + 6 five-bit + 42 MX grid + 1 mixed 1.75 + 2 FP8) |
| D-13 quarantine | The original MX set measured far below industrial references (−21..−37 dB class); kept, marked, never deleted, never given a dominance claim | Exactly ids 91–104 (`format_is_quarantined`, `types.h`), pinned by `test_mx_quarantine` |
| MX-named total | Every id whose canonical name contains `MX` | 72 ids (14 original + 42 grid + 1 mixed + 15 D-59) |

Precision matters here: later MX rows are LOCKED but are **not** D-13
quarantined, and the D-13 set is exactly 14 — a fact the quarantine test
asserts by scanning the whole id space. Saying "all MX formats are
quarantined" or "there are 14 MX formats" are both stale-era phrasings.

## 6. The rules the ladder encodes (live wording)

1. **Family pattern:** base at exact `.00`; `K_L` = +0.25, `K_M` = +0.50,
   `K_H` = +0.75. Tiers are genuinely different codecs, not relabels.
2. **Q_1 family:** `Q_1` = binary slot-sign at exact 1.00 (G-1);
   `Q_1_K_L` = 1.25; `Q_1_K_M` = pure ternary at exact 1.50 (G-2, its only
   home); `Q_1_K_H` = 1.75 LOCKED.
3. **GRP base rewire (landed):** the pre-overhaul GRP wires
   (2.625, 3.5, 4.5, 6.5625, 8.5, 12.5, 16.5, 24.5) were cut down to their
   names (2.00, 3.00, 4.00, 6.00, 8.00, 12.00, 16.00, 24.00) — the layout came
   down to the name, never the name up to the wire (G-5).
4. **No family is exempt from the delta:** e.g. `Q_16_K_M` wires 16.50 and
   `Q_24_K_M` wires 24.50. (An early 69-era draft claimed the 16/24 tiers
   kept 16.0/24.0 wire; the ladder record itself corrected that draft.)
5. **Half formats folded (69-era landing):** the 18 half ids retired; their
   wire spaces landed in the upper tiers at the same BPW; negative-gap names
   retired without rewire. The `K_H` tier later took the `.75` step.
6. **MX quarantine:** the 14 original MX ids (91–104) keep their ids,
   quarantine-marked; `Q_G_MX_3_K_M` (id 98) was rewired 3.78125 → 3.50 so
   name == wire held for the family too.
7. **`Q_32` float ceiling:** no tiers — lossless is lossless.
8. **ID strategy:** keep surviving ids in place, retire the rest, **never
   renumber** — ids are stored raw in `.quant` files with no version tag, so
   a renumber would silently reinterpret old checkpoints. Retired ids are
   remapped by `legacy_format_id_remap()` or rejected loudly.

### The GRP base proof (D-22a), in one paragraph

A format named `B` BPW over a 256-weight block has a `256·B`-bit budget. At
exactly `B.00` the level payload alone consumes the whole budget, leaving
zero bits for per-group state — so a GRP base at `B.00` cannot carry genuine
grouping, and dropping a level bit to fund state costs a full 1.00 BPW.
Therefore `Q_G_x` at `B.00` **is** the plain base layout under a GRP name (a
naming/API alias, never a distinct codec), and genuine grouping lives in the
`K_L`/`K_M` tiers. This is a proof about budgets, not a quality claim.

## 7. Wire arithmetic

Bytes per 256-weight block = BPW × 256 / 8 = BPW × 32. The writer enforces
the exact budget; distribution *within* the budget is the allocator's choice
(the K-shift budget rule: **budget exact, distribution adaptive**).

| Base | 32 B blocks at BPW |
|---|---|
| `Q_1` 1.00 → 32 B | `Q_2` 2.00 → 64 B |
| `Q_3` 3.00 → 96 B | `Q_4` 4.00 → 128 B |
| `Q_6` 6.00 → 192 B | `Q_8` 8.00 → 256 B |
| `Q_12` 12.00 → 384 B | `Q_16` 16.00 → 512 B |
| `Q_24` 24.00 → 768 B | `Q_32` 32.00 → 1024 B (FP32 passthrough) |

Tier steps at n = 256: `K_L` adds 8 B (+0.25), `K_M` adds 16 B (+0.50),
`K_H` adds 24 B (+0.75). The original L2 landing implemented the refinement
region as signed per-span DC corrections (plain 8-weight spans, GRP
32-weight spans; adaptive H width; a float-floor tie allowance only at
b = 24) with strict `L < M < H` ordering asserted by test — that contract is
recorded in the snapshot ladder's L2 section and remains the tier-wire
reference for the original tiers. A multiplicative-gain sketch was rejected
at implementation time: a global-scale codec's dominant residual is a
per-span DC offset, which a gain cannot express.

### Ternary wire (Q_1_K_M, exact 1.50)

At n = 256: 16-bit FP16 scale + 232 base-3-packed trits (368 bits) + 24
evenly-spread implicit-zero slots = 384 bits = 48 bytes. Tail rule:
`budget = ceil(1.5·n) − 16`, trits = `floor(budget / log2(3))` with
`log2(3)` rounded slightly up so the packing never overflows; below n = 12
the encoder writes the `Q_1` binary payload zero-padded to the same wire.
Never inflate. Pinned by `test_ternary_tail` for n = 1..512 (snapshot-era
test; re-run on a configured tree for today's evidence).

## 8. Packing and allocator records (design-era, labeled)

- **Packing contract (K-shift design record):** group minimum
  `g_min = 8 / gcd(b, 8)` so an 8-weight group is always a whole number of
  bytes; one parameterized packer for all bases. This is the design-era
  statement of the rule the exact-budget writer enforces; tails are governed
  by the writer + `test_wire_budgets`, not by prose.
- **MX-HA allocator (D-43, design record):** the quarantined family's
  2-iteration least-squares allocator measured −21..−37 dB against industrial
  references at matched BPW, which is the recorded root cause of the D-13
  quarantine. The replacement design is a staged saliency → refinement →
  learned-router pipeline with parity-gated stages. Until measured, no MX
  dominance claim is made anywhere in this tree's documents.
- **Staircase contract (D-41, design record):** every adjacent BPW pair must
  show a measurable quality delta (primary perplexity metric, paired
  significance, adjacent pairs only). The verifier exists as
  `test_staircheck`; its evidence state is whatever the latest measured run
  recorded — this page claims no staircase result.
- **Dominance bar (D-42/D-53, design record):** per-BPW-point industrial
  baselines across device classes, same-harness methodology only. Recorded
  as the bar to beat, never as a result.

## 9. Formerly-known-as map (provenance, condensed)

| Old name (69-era) | Live name / fate |
|---|---|
| `Q_B_K_L` / `Q_G_B_K_L` as "+0.4375-ish L variants" | Retired naming; live `K_L` is the +0.25 tier under the shifted alphabet |
| `Q_1_K_H` meaning ternary 1.50 | Renamed `Q_1_K_M` (id 12) by D-36; live `Q_1_K_H` is 1.75 LOCKED |
| `Q_B_5` / `Q_G_B_5` half names | Retired; wire spaces folded into upper tiers |
| `Q_MX_*_5` / `Q_G_MX_*_5` | Renamed to the suffix alphabet (original set now `*_K_M`) |
| `Q_G_MX_3_5` at 3.78125 wire | `Q_G_MX_3_K_M`, wire exactly 3.50 |

## 10. Decision index for this contract (snapshot-era titles)

The decision log snapshot (D-01..D-65) governs this ladder. Load-bearing
entries for readers of this page: D-01 (L/M/H pattern, 69-era wording),
D-02 (binary/ternary homes), D-03 (rewire down), D-08 (persistence, no
renumber), D-13 (MX quarantine), D-22/D-22a (69 count ruling + GRP budget
proof), D-32 (L2 tier codec), D-34..D-41 (K-shift wave: ExoSpan, Gate-Lift,
suffix alphabet, `.75` grid, MX grid, FP8, mixed 1.75, staircase), D-43
(MX-HA allocator), D-59 (ladder completion to 153), D-66/D-68 in the live
header comments (SPIRE members to 156). Titles above are the snapshot's;
the live header is the authority for every value.

## 11. Verification gates for ladder claims

| Claim class | Gate |
|---|---|
| Wire == name == nominal, every live format | `test_wire_budgets`, `test_format_audit` |
| Registry completeness (singles floor) | `test_format_registry_complete` |
| Tier ordering L < M < H | `test_tier_order` |
| Ternary tails | `test_ternary_tail` |
| Quarantine set pinned exactly (14) | `test_mx_quarantine` |
| Codec round-trips incl. tails | `test_fuzz_codec` |

Run them on a configured tree (`ctest --test-dir build-norm -C Release -R
<name> --output-on-failure`); a gate that has not run on today's tree is not
evidence today, whatever any document — including this one — recorded
historically.
