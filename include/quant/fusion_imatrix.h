#pragma once
// fusion-imatrix — 16-format adaptive allocation engine (operator goal
// 2026-12-11): per 256-weight block, choose up to 16 distinct ladder
// formats by measured saliency benefit-per-byte under an exact total
// byte budget (1.00–16.00 BPW). Engine = mx_ha_allocate (D-43 four-stage)
// with the operator's 16-format ladder menu; this header adds the menu
// builder, the "up to 16 distinct formats" enforcement, and the
// saliency-ranked per-weight priority mapping used by the experiment
// tool. Quality is MEASURED (error = measured MSE), never claimed:
// at ~2 BPW the repo metric quality% = 100 − NMSE% tops out far below
// 99.99 for FP sources (physics); for already-quantized sources
// (e.g. GGUF Q2_0) conversion fidelity against the source weights is
// the honest meter and is reported separately by callers.

#include "quant/mx_ha.h"
#include <cstdint>
#include <vector>

namespace quant {

// The operator's 16-format adaptive menu (ascending BPW, all
// codec-available): spans 1.00–16.00 BPW so any target in [1,16] can be
// met by mixing. Exactly 16 distinct formats.
std::vector<Format> fusion_imatrix_menu16();

// Plan on `data` (n weights) with the 16-format menu at `target_bpw`
// exact total budget. `activations` (optional, n floats, AWQ lineage)
// weights saliency; nullptr => weight-only (magnitude) saliency.
// The returned plan uses at most 16 distinct member formats and never
// exceeds ceil(target_bpw * n / 8) bytes in total.
MxHaPlan fusion_imatrix_allocate(const float* data, int64_t n,
                                 float target_bpw,
                                 const float* activations = nullptr,
                                 int max_refine_passes = 4);

// Count of distinct member formats used in a plan (for the 16-cap proof).
int fusion_imatrix_distinct_formats(const MxHaPlan& plan);

// Exact output bytes for `n_params` weights at `target_bpw`, as the engine
// itself computes them (D-66, operator power 2026-12-11): the auto-size
// authority is fusion-imatrix itself -- callers must not hand-roll the
// size. Defined as: per-block budget summed over 256-weight blocks,
// i.e. ceil(target_bpw*256/8) for every full block plus
// ceil(target_bpw*tail/8) for the tail block. For n a multiple of 256
// this equals ceil(target_bpw*n/8). NOT the .quant file size (header +
// tables + framed payload overhead are added by the container);
// this is the encoded-payload byte authority the allocator enforces.
int64_t fusion_imatrix_output_bytes(int64_t n_params, float target_bpw);

// True iff a plan's used bytes equal the engine-computed exact output
// bytes for its parameter count and target BPW (exact-budget lock).
// Allocate with fusion_imatrix_allocate(...) and check this; a plan that
// is not exact must be treated as invalid by writers (fail closed).
bool fusion_imatrix_plan_exact(const MxHaPlan& plan, int64_t n_params,
                               float target_bpw);

// ---- Priority calculation system (D-66, operator order 2026-12-11) -------
// The engine itself calculates, from the weights (+ optional activations):
//   (1) per-weight saliency priority: |w| * |activation| (AWQ lineage),
//       normalized so sum == n (mean 1). Higher = more important weight.
//   (2) per-group (16 weights) priority: RMS magnitude of the group
//       (the same ranking the FUSION group-map codec applies internally:
//       highest RMS -> highest tier). This is the granularity at which
//       mixed-precision assignment is actually affordable on the wire
//       (per-weight tier maps cost more bits than they save).
//   (3) a full calculation report: exact output bytes for the parameter
//       count at the target BPW (engine auto-size authority above), the
//       16-format menu, and per-format block counts from a real
//       allocation -- so a caller can verify "who got which format"
//       without re-running anything.
// Quality is MEASURED by callers (NMSE vs source); this system only
// ranks and assigns, it never claims a quality number.

// Per-weight priority (mean-1 normalized). activations may be nullptr
// (weight-only magnitude saliency). Returns n values; empty if n<=0.
std::vector<float> fusion_imatrix_weight_priority(
    const float* data, int64_t n, const float* activations = nullptr);

// Per-group priority for 16-weight groups: RMS magnitude per group.
// Returns ceil(n/16) values (last group may be partial).
std::vector<float> fusion_imatrix_group_priority(const float* data, int64_t n);

// Hessian-aware sensitivity priority (D-69, defect A fix): OWQ/AF1
// lineage. Per weight: s_i = a_i^2 * w_i^2 (activation energy times
// weight energy -- the diagonal-Hessian proxy for output sensitivity
// of quantizing that weight, as opposed to plain magnitude). Mean-1
// normalized; activations nullptr => w_i^2 only. This is the priority
// the allocator's saliency SHOULD use when calibration activations
// exist; fusion_imatrix_allocate_hessian() below wires it in.
std::vector<float> fusion_imatrix_weight_priority_hessian(
    const float* data, int64_t n, const float* activations = nullptr);

// Allocate using Hessian-aware saliency: saliency of a block is the
// mean of per-weight Hessian priorities inside it (instead of mean
// |w|*|a|). Implemented by passing the Hessian priority vector as the
// allocator's activation-weighted input in squared form -- callers
// with real calibration activations should prefer this entry point.
MxHaPlan fusion_imatrix_allocate_hessian(const float* data, int64_t n,
                                         float target_bpw,
                                         const float* activations,
                                         int max_refine_passes = 4);

// Full calculation: exact bytes + menu + allocation summary for (data,n,
// target_bpw). Runs one real allocation; counts blocks per menu format.
// D-69 defect-C fields: effective_bytes counts the FULL framed storage
// (payload + per-block framing 12B/block [nw+cb+idx headers] + format
// table 16B/block-entry estimate) -- the honest "what the user actually
// downloads/loads" number next to the payload-exact number. At 1 BPW
// with 256-weight blocks the framing+table overhead is ~28/32 = 87% of
// payload per block, which is exactly why effective BPW must be
// reported separately from nominal BPW (defect C accounting).
struct FusionCalcReport {
    int64_t n_params = 0;
    float target_bpw = 0.0f;
    int64_t exact_bytes = 0;        // == fusion_imatrix_output_bytes(n,bpw) [payload]
    int64_t effective_bytes = 0;    // payload + framing + table (D-69)
    double effective_bpw = 0.0;     // effective_bytes * 8 / n_params
    std::vector<Format> menu;       // the 16 formats (ascending BPW)
    std::vector<int> blocks_per_format;  // aligned with menu; sum == blocks
    int distinct_formats = 0;       // <= 16
    double total_loss = 0.0;        // sum of per-block measured MSE (plan)
    bool exact = false;             // bytes_used == exact_bytes
};
FusionCalcReport fusion_imatrix_calculate(const float* data, int64_t n,
                                          float target_bpw,
                                          const float* activations = nullptr);

} // namespace quant
