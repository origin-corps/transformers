// bench_kshift — T-KS7 bench infra for the K-shift / MX-HA wave.
//
// HONEST: synthetic data only. No fabricated PPL / tokens/s / dominance.
// Real-weights dominance (D-42) + staircase (D-41) are SEPARATE (T-KS5) and
// require real WikiText-2 + real model weights; this harness does NOT claim
// them. It measures, on synthetic blocks, the T-KS4 allocator + codec roundtrip
// + EXACT per-256w budget, printing real measured numbers from the canonical
// codec (never hardcoded). NOT Inferno.

#include "quant/mx_ha.h"
#include "quant/block_codec.h"
#include "quant/format_registry.h"

#include <cstdio>
#include <random>
#include <vector>

using namespace quant;

int main() {
    std::printf("Transformers-Fusion — K-shift bench (synthetic; NO fabricated PPL/tokens-s)\n");
    std::printf("=====================================================================\n");

    const int BS = 256;
    const int NBLOCKS = 64;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> data((size_t)NBLOCKS * BS);
    for (auto& x : data) x = nd(rng);

    // ---- T-KS4 MX-HA on synthetic data -------------------------------------
    MxHaOptions opt; opt.block = BS; opt.target_bpw = 4.0f; opt.max_refine_passes = 4;
    MxHaPlan plan = mx_ha_allocate(data.data(), (int64_t)data.size(), {}, opt);
    std::printf("[T-KS4 MX-HA] blocks=%zu budget=%lld used=%lld exact=%d total_loss=%.6g\n",
                plan.blocks.size(), (long long)plan.budget_bytes, (long long)plan.bytes_used,
                (int)plan.exact_budget, plan.total_loss);
    std::printf("  stage1=%d stage2=%d stage3=%d stage4=%d menu=%s\n",
                plan.stage1_greedy_moves, plan.stage2_refine_moves,
                plan.stage3_router_moves, plan.stage4_budget_adjustments, plan.menu_version.c_str());

    // ---- EXACT per-256w for MX full grid (D-38) -----------------------------
    int mx_checked = 0, mx_exact = 0;
    for (int v = 0; v < FORMAT_ID_SLOTS; ++v) {
        Format f = (Format)v;
        if (!format_is_valid(f)) continue;
        if (!(v >= 91 && v <= 153)) continue;   // MX family
        ++mx_checked;
        if (mx_exact_per_256w(f)) ++mx_exact;
    }
    std::printf("[D-38 exact per-256w] MX checked=%d exact=%d\n", mx_checked, mx_exact);

    // ---- canonical codec roundtrip on synthetic 256w block (no hardcoded) ---
    const Format probe[5] = {Format::Q_1, Format::Q_4, Format::Q_8, Format::Q_16, Format::Q_32};
    for (Format f : probe) {
        std::vector<uint8_t> idx, cb; std::vector<float> dq(BS, 0.0f);
        bool ok = quantize_block_all(f, data.data(), BS, idx, cb);
        if (ok) dequantize_block_all(f, idx.data(), idx.size(), cb.data(), cb.size(), BS, dq.data());
        size_t claimed = block_claimed_bytes(f, BS);
        size_t actual = idx.size() + cb.size();
        double mse = FormatRegistry::measure_mse(data.data(), dq.data(), BS);
        std::printf("[codec] %-8s ok=%d claimed=%zu actual=%zu bpw=%.3g mse=%.6g\n",
                    format_name(f), (int)ok, claimed, actual, (double)format_bpw(f), mse);
    }

    std::printf("\nHONEST: synthetic only. No real-weights PPL / dominance / speed claim.\n");
    return 0;
}
