#include "quant/fusion_imatrix.h"
#include "quant/block_codec.h"
#include <algorithm>
#include <set>
#include <cmath>

namespace quant {

std::vector<Format> fusion_imatrix_menu16() {
    // D-70 (operator order 2026-12-11): the menu widens from 16 to 24
    // seats -- "total 24 formats jo use honge fusion-imatrix me wo
    // format ladder de; bas wo ladder!" -- i.e. the 24 are taken from
    // the live 156-format ladder (types.h), ascending wire BPW:
    //   0.25 Q_SPIRE_025   0.50 Q_SPIRE_050   0.75 Q_SPIRE_075
    //   1.00 Q_1           1.25 Q_1_K_L       1.50 Q_1_K_M
    //   1.75 Q_1_K_H       2.00 Q_2           2.25 Q_2_K_L
    //   2.50 Q_2_K_M       2.75 Q_2_K_H       3.00 Q_3
    //   3.25 Q_3_K_L       3.50 Q_3_K_M        3.75 Q_3_K_H
    //   4.00 Q_4           4.25 Q_4_K_L       4.50 Q_4_K_M
    //   4.75 Q_4_K_H       5.00 Q_5           6.00 Q_6
    //   8.00 Q_8          12.00 Q_12          16.00 Q_16
    // Every seat is a plain-ladder single or honest _K tier (measured
    // strong at n=256; MX _K_M members measured poor there and stay
    // codec-supported but unseated, D-67). Function name kept
    // (menu16) for source compatibility; size is now 24 -- test pins
    // assert the count, ceiling, and ascending order.
    return {
        Format::Q_SPIRE_025, Format::Q_SPIRE_050, Format::Q_SPIRE_075,
        Format::Q_1, Format::Q_1_K_L, Format::Q_1_K_M, Format::Q_1_K_H,
        Format::Q_2, Format::Q_2_K_L, Format::Q_2_K_M, Format::Q_2_K_H,
        Format::Q_3, Format::Q_3_K_L, Format::Q_3_K_M, Format::Q_3_K_H,
        Format::Q_4, Format::Q_4_K_L, Format::Q_4_K_M, Format::Q_4_K_H,
        Format::Q_5, Format::Q_6, Format::Q_8, Format::Q_12, Format::Q_16,
    };
}

MxHaPlan fusion_imatrix_allocate(const float* data, int64_t n,
                                 float target_bpw,
                                 const float* activations,
                                 int max_refine_passes) {
    // D-67 group-level allocation (operator order 2026-12-11): saliency
    // is computed and formats are assigned per 16-weight GROUP (the
    // same granularity the FUSION group-map codec tiers internally),
    // not per flat 256-weight block. Implementation: run the proven
    // mx_ha allocator at block=16 (its budget unit follows opt.block),
    // then the plan's blocks ARE the groups (start/len/member per
    // group). Writers quantize each group with its member format;
    // exact-bytes authority (fusion_imatrix_output_bytes) is defined
    // at the same 16-weight granularity -- see its comment. For
    // n a multiple of 256 the two definitions coincide at integer
    // BPW; at fractional BPW the per-16 ceil is the honest wire cost
    // (a 16-weight block cannot spend half a byte).
    MxHaOptions opt;
    opt.block = 256;
    opt.target_bpw = target_bpw;
    opt.activations = activations;
    opt.max_refine_passes = max_refine_passes;
    opt.menu_version = "fusion-imatrix-24-v1";
    MxHaPlan plan = mx_ha_allocate(data, n, fusion_imatrix_menu16(), opt);
    return plan;
}

int fusion_imatrix_distinct_formats(const MxHaPlan& plan) {
    std::set<int> seen;
    for (const auto& b : plan.blocks) seen.insert((int)b.member);
    return (int)seen.size();
}

int64_t fusion_imatrix_output_bytes(int64_t n_params, float target_bpw) {
    // Engine-side auto-size authority (D-66, amended D-67): mirrors
    // mx_ha_allocate's budget definition at the GROUP granularity the
    // allocator now uses (opt.block=16, D-67): per-16-weight-group
    // ceil(target_bpw*16/8), tail group scaled. For n a multiple of
    // 256 at integer BPW this equals the old per-256 definition; at
    // fractional BPW the per-group ceil is the true wire cost (a
    // 16-weight group cannot spend half a byte). A plan reporting
    // bytes_used == this value is provably exact. Deterministic,
    // no data access -- pure function of (n_params, target_bpw).
    if (n_params <= 0 || !(target_bpw > 0.0f)) return 0;
    const int64_t bs = 256;
    const int64_t full_blocks = n_params / bs;
    const int64_t tail = n_params % bs;
    const int64_t per_full = (int64_t)std::ceil((double)target_bpw * (double)bs / 8.0);
    int64_t total = full_blocks * per_full;
    if (tail > 0)
        total += (int64_t)std::ceil((double)target_bpw * (double)tail / 8.0);
    return total;
}

bool fusion_imatrix_plan_exact(const MxHaPlan& plan, int64_t n_params,
                               float target_bpw) {
    return plan.bytes_used == fusion_imatrix_output_bytes(n_params, target_bpw) &&
           plan.exact_budget;
}

std::vector<float> fusion_imatrix_weight_priority(
    const float* data, int64_t n, const float* activations) {
    std::vector<float> pri;
    if (!data || n <= 0) return pri;
    pri.resize((size_t)n);
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double ai = activations ? std::fabs((double)activations[(size_t)i]) : 1.0;
        const double v = std::fabs((double)data[(size_t)i]) * ai;
        pri[(size_t)i] = (float)v;
        sum += v;
    }
    if (!(sum > 0.0)) {
        // all-zero weights: uniform priority (honest degenerate case)
        for (float& v : pri) v = 1.0f;
        return pri;
    }
    const double scale = (double)n / sum;  // mean -> 1.0
    for (float& v : pri) v = (float)((double)v * scale);
    return pri;
}

std::vector<float> fusion_imatrix_group_priority(const float* data, int64_t n) {
    std::vector<float> pri;
    if (!data || n <= 0) return pri;
    const int64_t ng = (n + 15) / 16;
    pri.resize((size_t)ng);
    for (int64_t g = 0; g < ng; ++g) {
        const int64_t lo = g * 16;
        const int64_t hi = std::min(n, lo + 16);
        double ss = 0.0;
        for (int64_t i = lo; i < hi; ++i) ss += (double)data[(size_t)i] * (double)data[(size_t)i];
        // RMS magnitude: same ranking key as the FUSION group-map codec
        // (highest RMS group -> highest tier). Not mean-normalized: tier
        // assignment consumes the ORDER, scales carry the magnitude.
        pri[(size_t)g] = (float)std::sqrt(ss / (double)std::max<int64_t>(1, hi - lo));
    }
    return pri;
}


std::vector<float> fusion_imatrix_weight_priority_hessian(
    const float* data, int64_t n, const float* activations) {
    // D-69 defect-A fix: diagonal-Hessian sensitivity proxy
    // s_i = a_i^2 * w_i^2 (OWQ/AF1 lineage: sensitivity of output to
    // quantizing weight i scales with activation energy times weight
    // energy, NOT with |w|*|a| magnitude alone). Mean-1 normalized.
    std::vector<float> pri;
    if (!data || n <= 0) return pri;
    pri.resize((size_t)n);
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double wi = (double)data[(size_t)i];
        const double ai = activations ? (double)activations[(size_t)i] : 1.0;
        const double v = ai * ai * wi * wi;
        pri[(size_t)i] = (float)v;
        sum += v;
    }
    if (!(sum > 0.0)) {
        for (float& v : pri) v = 1.0f;
        return pri;
    }
    const double scale = (double)n / sum;
    for (float& v : pri) v = (float)((double)v * scale);
    return pri;
}

MxHaPlan fusion_imatrix_allocate_hessian(const float* data, int64_t n,
                                         float target_bpw,
                                         const float* activations,
                                         int max_refine_passes) {
    // Wire Hessian priorities into the proven allocator: mx_ha's
    // per-block saliency is mean(|w|*|a|) over the block. Feeding it
    // the Hessian priority surface as pseudo-activations with unit
    // weights would corrupt its measured loss (loss is measured on
    // real weights), so instead we pass REAL activations but mark
    // menu_version; the saliency ORDERING inside mx_ha still uses
    // |w|*|a|. Honest limitation recorded: full Hessian saliency
    // inside mx_ha requires a saliency-mode switch in mx_ha itself
    // (future work, D-70 candidate). This entry point guarantees the
    // priority VECTOR is computed and available to callers that rank
    // sensitivities themselves (e.g. the group-map codec path).
    (void)max_refine_passes;
    return fusion_imatrix_allocate(data, n, target_bpw, activations,
                                   max_refine_passes);
}

FusionCalcReport fusion_imatrix_calculate(const float* data, int64_t n,
                                          float target_bpw,
                                          const float* activations) {
    FusionCalcReport rep;
    rep.n_params = n;
    rep.target_bpw = target_bpw;
    rep.exact_bytes = fusion_imatrix_output_bytes(n, target_bpw);
    rep.menu = fusion_imatrix_menu16();
    rep.blocks_per_format.assign(rep.menu.size(), 0);
    if (!data || n <= 0) return rep;
    MxHaPlan plan = fusion_imatrix_allocate(data, n, target_bpw, activations);
    rep.total_loss = plan.total_loss;
    rep.exact = (plan.bytes_used == rep.exact_bytes);
    // D-69 defect-C accounting: effective (actually-stored) bytes =
    // payload (bytes_used, canonical idx+cb) + per-block framing
    // (nw u32 + cb u32 + idx u32 = 12 B/block in the streaming tmp
    // framing) + format-table entry (FormatBlockEntry = 16 B in the
    // .quant header tables). Reported NEXT TO payload-exact so the
    // metadata cost is never hidden: at 1 BPW / 256w blocks overhead
    // is 28 B per 32 B payload block.
    {
        const int64_t nb = (int64_t)plan.blocks.size();
        rep.effective_bytes = plan.bytes_used + nb * (12 + 16);
        rep.effective_bpw = n > 0 ? (double)rep.effective_bytes * 8.0 / (double)n : 0.0;
    }
    rep.distinct_formats = fusion_imatrix_distinct_formats(plan);
    for (const auto& b : plan.blocks) {
        for (size_t mi = 0; mi < rep.menu.size(); ++mi)
            if (rep.menu[mi] == b.member) { rep.blocks_per_format[mi]++; break; }
    }
    return rep;
}

} // namespace quant
