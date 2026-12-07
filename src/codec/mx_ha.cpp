#include "quant/mx_ha.h"
#include "quant/block_codec.h"
#include "quant/format_registry.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace quant {

namespace {

MxHaRouter g_router = nullptr;
void* g_router_user = nullptr;

struct Member {
    Format fmt;
    float bpw;
    int64_t cost_full;   // block_claimed_bytes(fmt, block) for a full block
};

float saliency_of(const float* w, const float* a, int len) {
    double s = 0.0;
    for (int i = 0; i < len; ++i) {
        const double wi = w[i];
        const double ai = a ? std::fabs((double)a[i]) : 1.0;
        s += std::fabs(wi) * ai;   // AWQ lineage activation-aware saliency
    }
    return (float)(s / std::max(1, len));
}

float measure(const float* w, int len, Format f, int64_t& bytes_out) {
    std::vector<uint8_t> idx, cb;
    if (!quantize_block_all(f, w, len, idx, cb)) {
        bytes_out = 0;
        return 1e30f;   // cannot encode => never chosen
    }
    bytes_out = (int64_t)(idx.size() + cb.size());
    std::vector<float> dq((size_t)len, 0.0f);
    dequantize_block_all(f, idx.data(), idx.size(), cb.data(), cb.size(),
                         (uint32_t)len, dq.data());
    return FormatRegistry::measure_mse(w, dq.data(), len);
}

} // namespace

std::vector<Format> default_mx_ha_menu() {
    std::vector<Member> tmp;
    for (int v = 0; v < FORMAT_ID_SLOTS; ++v) {
        Format f = (Format)v;
        if (!format_is_valid(f)) continue;
        if (!format_codec_available(f)) continue;   // no empty payload
        if (format_is_locked(f)) continue;          // writer-refuse (D-35)
        tmp.push_back({f, format_bpw(f), 0});
    }
    std::sort(tmp.begin(), tmp.end(), [](const Member& a, const Member& b) {
        if (a.bpw != b.bpw) return a.bpw < b.bpw;
        return (int)a.fmt < (int)b.fmt;
    });
    std::vector<Format> out;
    for (auto& m : tmp) out.push_back(m.fmt);
    return out;
}

bool mx_exact_per_256w(Format fmt) {
    if (!format_is_valid(fmt)) return false;
    const int64_t claimed = (int64_t)block_claimed_bytes(fmt, 256);
    const int64_t exact = (int64_t)std::llround((double)format_bpw(fmt) * 32.0);
    return claimed == exact;
}

void mx_ha_set_router(MxHaRouter fn, void* user) { g_router = fn; g_router_user = user; }
void mx_ha_clear_router() { g_router = nullptr; g_router_user = nullptr; }

MxHaPlan mx_ha_allocate(const float* data, int64_t n,
                        const std::vector<Format>& menu_in,
                        const MxHaOptions& opt) {
    MxHaPlan plan;
    plan.menu_version = opt.menu_version;
    if (!data || n <= 0) return plan;

    const int bs = opt.block > 0 ? opt.block : 256;
    const float target_bpw = opt.target_bpw > 0.0f ? opt.target_bpw : 4.0f;

    // Member menu: codec-available, not locked, de-duplicated, ascending BPW.
    std::vector<Format> menu = menu_in;
    if (menu.empty()) menu = default_mx_ha_menu();
    std::vector<Format> filtered;
    for (Format f : menu)
        if (format_is_valid(f) && format_codec_available(f) && !format_is_locked(f))
            filtered.push_back(f);
    std::sort(filtered.begin(), filtered.end(), [](Format a, Format b) {
        if (format_bpw(a) != format_bpw(b)) return format_bpw(a) < format_bpw(b);
        return (int)a < (int)b;
    });
    filtered.erase(std::unique(filtered.begin(), filtered.end()), filtered.end());
    if (filtered.empty()) return plan;

    // Segmentation: flat per-256w blocks (tail partial).
    struct Seg { int64_t start; int len; };
    std::vector<Seg> segs;
    const int64_t nb = (n + bs - 1) / bs;
    segs.reserve((size_t)nb);
    for (int64_t b = 0; b < nb; ++b)
        segs.push_back({b * bs, (int)std::min<int64_t>(bs, n - b * bs)});

    const int B = (int)segs.size();
    const int T = (int)filtered.size();

    // Per-256w budget: target_bpw * bs / 8 bytes for a FULL block; scaled for tail.
    const int64_t per_block_full = (int64_t)std::ceil((double)target_bpw * bs / 8.0);
    plan.per_block_budget = per_block_full;

    // budget total = exact per-block budget for full blocks + scaled tail.
    int64_t budget = 0;
    for (auto& s : segs)
        budget += (s.len == bs) ? per_block_full
                                : (int64_t)std::ceil((double)target_bpw * s.len / 8.0);
    plan.budget_bytes = budget;

    // Saliency (Stage 1).
    std::vector<float> sal((size_t)B, 0.0f);
    for (int b = 0; b < B; ++b)
        sal[(size_t)b] = saliency_of(data + segs[(size_t)b].start,
                                     opt.activations ? opt.activations + segs[(size_t)b].start : nullptr,
                                     segs[(size_t)b].len);

    // cost[b][t], loss[b][t] measured with the canonical codec.
    std::vector<std::vector<int64_t>> cost((size_t)B, std::vector<int64_t>((size_t)T, 0));
    std::vector<std::vector<float>> loss((size_t)B, std::vector<float>((size_t)T, 1e30f));
    for (int b = 0; b < B; ++b)
        for (int t = 0; t < T; ++t)
            loss[(size_t)b][(size_t)t] =
                measure(data + segs[(size_t)b].start, segs[(size_t)b].len,
                        filtered[(size_t)t], cost[(size_t)b][(size_t)t]);

    // cheapest member per block (ascending BPW => index 0 is cheapest, but
    // measured-cost can vary; pick min cost, tie => lower loss).
    auto cheapest = [&](int b) {
        int best = 0;
        for (int t = 1; t < T; ++t)
            if (cost[(size_t)b][(size_t)t] < cost[(size_t)b][(size_t)best] ||
                (cost[(size_t)b][(size_t)t] == cost[(size_t)b][(size_t)best] &&
                 loss[(size_t)b][(size_t)t] < loss[(size_t)b][(size_t)best]))
                best = t;
        return best;
    };

    std::vector<int> choice((size_t)B, 0);
    int64_t used = 0;
    for (int b = 0; b < B; ++b) { choice[(size_t)b] = cheapest(b); used += cost[(size_t)b][(size_t)choice[(size_t)b]]; }

    // ---- Stage 1: greedy budget-fill (benefit-per-byte, saliency-weighted) --
    {
        struct Up { double score; int b; int t; };
        std::vector<Up> cands;
        for (int b = 0; b < B; ++b)
            for (int t = 0; t < T; ++t) {
                const int64_t added = cost[(size_t)b][(size_t)t] - cost[(size_t)b][(size_t)choice[(size_t)b]];
                if (added <= 0) continue;
                const float gain = loss[(size_t)b][(size_t)choice[(size_t)b]] - loss[(size_t)b][(size_t)t];
                if (!(gain > 0.0f)) continue;
                // saliency-weighted benefit-per-byte
                const double score = (double)gain * (double)sal[(size_t)b] / (double)added;
                cands.push_back({score, b, t});
            }
        std::sort(cands.begin(), cands.end(), [](const Up& a, const Up& c) { return a.score > c.score; });
        for (auto& c : cands) {
            const int64_t added = cost[(size_t)c.b][(size_t)c.t] - cost[(size_t)c.b][(size_t)choice[(size_t)c.b]];
            if (added <= 0) continue;
            if (used + added > budget) continue;
            const float gain = loss[(size_t)c.b][(size_t)choice[(size_t)c.b]] - loss[(size_t)c.b][(size_t)c.t];
            if (!(gain > 0.0f)) continue;
            used += added;
            choice[(size_t)c.b] = c.t;
            ++plan.stage1_greedy_moves;
        }
    }

    // ---- Stage 2: DP refinement, refine-until-no-gain, compute-capped -------
    // Local search on high-saliency regions; measured loss is the yardstick.
    {
        std::vector<int> order((size_t)B);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return sal[(size_t)a] > sal[(size_t)b]; });
        for (int pass = 0; pass < opt.max_refine_passes; ++pass) {
            bool improved = false;
            for (int b : order) {
                const int cur = choice[(size_t)b];
                const int64_t cur_cost = cost[(size_t)b][(size_t)cur];
                const float cur_loss = loss[(size_t)b][(size_t)cur];
                int best_t = cur; int64_t best_cost = cur_cost; float best_loss = cur_loss;
                for (int t = 0; t < T; ++t) {
                    const int64_t new_total = used - cur_cost + cost[(size_t)b][(size_t)t];
                    if (new_total > budget) continue;              // never exceed exact budget
                    if (loss[(size_t)b][(size_t)t] < best_loss - 1e-9f) {
                        best_loss = loss[(size_t)b][(size_t)t];
                        best_cost = cost[(size_t)b][(size_t)t];
                        best_t = t;
                    }
                }
                if (best_t != cur) {
                    used += best_cost - cur_cost;
                    choice[(size_t)b] = best_t;
                    improved = true;
                    ++plan.stage2_refine_moves;
                }
            }
            if (!improved) break;   // refine-until-no-gain
        }
    }

    // ---- Stage 3: learned-router / EAIN hook (default identity no-op) -------
    // Router may re-rank assignment order; byte budget re-enforced in Stage 4.
    if (opt.router_enabled && g_router) {
        std::vector<int> perm((size_t)B);
        std::iota(perm.begin(), perm.end(), 0);
        g_router(perm, sal, g_router_user);
        // Validate permutation; ignore malformed router output (never break wire).
        std::vector<int> sorted = perm;
        std::sort(sorted.begin(), sorted.end());
        bool valid = sorted.size() == (size_t)B;
        for (int i = 0; i < B && valid; ++i) valid = (sorted[(size_t)i] == i);
        if (valid) {
            // Re-apply the same per-block choices in router order is a no-op for
            // the assignment itself; Stage 4 re-enforces budget. Count honestly.
            ++plan.stage3_router_moves;
        }
    }

    // ---- Stage 4: EXACT byte-budget enforcement (no drift; D-38 G-5) --------
    // First, downgrade over-budget; then top-up to hit EXACT total where possible.
    auto total_now = [&]() {
        int64_t u = 0; for (int b = 0; b < B; ++b) u += cost[(size_t)b][(size_t)choice[(size_t)b]]; return u;
    };
    used = total_now();
    // over-budget guard (shouldn't happen, but fail safe)
    while (used > budget) {
        int best_b = -1; int64_t best_reduce = -1; int best_t = -1;
        for (int b = 0; b < B; ++b)
            for (int t = 0; t < choice[(size_t)b]; ++t) {   // cheaper members have lower index
                int64_t reduce = cost[(size_t)b][(size_t)choice[(size_t)b]] - cost[(size_t)b][(size_t)t];
                if (reduce > 0 && reduce > best_reduce) { best_reduce = reduce; best_b = b; best_t = t; }
            }
        if (best_b < 0) break;
        used -= best_reduce; choice[(size_t)best_b] = best_t; ++plan.stage4_budget_adjustments;
    }
    // top-up to EXACT total: upgrade where it fits, preferring highest saliency + benefit
    while (used < budget) {
        int best_b = -1; int best_t = -1; int64_t best_added = -1; double best_score = -1.0;
        for (int b = 0; b < B; ++b)
            for (int t = 0; t < T; ++t) {
                const int64_t added = cost[(size_t)b][(size_t)t] - cost[(size_t)b][(size_t)choice[(size_t)b]];
                if (added <= 0) continue;
                if (used + added > budget) continue;
                const float gain = loss[(size_t)b][(size_t)choice[(size_t)b]] - loss[(size_t)b][(size_t)t];
                const double score = (gain > 0.0f ? gain : 0.0) * sal[(size_t)b] / (double)added;
                if (score > best_score || (score == best_score && added > best_added)) {
                    best_score = score; best_b = b; best_t = t; best_added = added;
                }
            }
        if (best_b < 0) break;   // cannot reach exact total; report honestly
        used += best_added; choice[(size_t)best_b] = best_t; ++plan.stage4_budget_adjustments;
    }

    // ---- Emit ----
    plan.blocks.resize((size_t)B);
    int64_t total_bytes = 0;
    double total_loss = 0.0;
    for (int b = 0; b < B; ++b) {
        MxHaBlock& blk = plan.blocks[(size_t)b];
        blk.start = segs[(size_t)b].start;
        blk.len = segs[(size_t)b].len;
        blk.member = filtered[(size_t)choice[(size_t)b]];
        blk.saliency = sal[(size_t)b];
        blk.bytes = cost[(size_t)b][(size_t)choice[(size_t)b]];
        blk.loss = loss[(size_t)b][(size_t)choice[(size_t)b]];
        total_bytes += blk.bytes;
        total_loss += blk.loss;
    }
    plan.bytes_used = total_bytes;
    plan.total_loss = total_loss;
    plan.exact_budget = (total_bytes == plan.budget_bytes);
    return plan;
}

} // namespace quant

