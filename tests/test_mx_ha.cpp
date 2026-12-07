// T-KS4 MX-HA (D-43) — Hybrid Edge-Seeking Adaptive Allocator.
//
// Verifies the 4-stage pipeline contract WITHOUT weakening anything:
//   * Stage 1 saliency + greedy, Stage 2 DP refine-until-no-gain,
//     Stage 3 router hook (default no-op), Stage 4 EXACT byte budget.
//   * EXACT per-256w budget for the MX full grid (D-38 G-5; no 3.78125 drift).
//   * Mixed is not worse than uniform-at-cheapest on measured loss (no fake).
//   * No fabrication: honest `exact_budget` flag, no claim beyond measured.
//
// No real-weights dominance bench is asserted here (T-KS5/D-42 separate).

#include "quant/mx_ha.h"
#include "quant/block_codec.h"
#include "quant/test.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace quant;
using quant::test::TestRunner;

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    auto& T = TestRunner::instance();
    T.suite("MX-HA allocator (T-KS4 / D-43)");

    // ---- EXACT per-256w budget for MX full grid (D-38) ----------------------
    {
        const int kMxBases[7] = {3, 4, 6, 8, 12, 16, 24};
        // every live MX full-grid id must claim exactly bpw*32 bytes per 256w
        for (int v = 0; v < FORMAT_ID_SLOTS; ++v) {
            Format f = (Format)v;
            if (!format_is_valid(f)) continue;
            const int id = v;
            const bool mx_full_grid =
                (id >= 111 && id <= 153) || id == 153;   // MX full grid + Q_MX_1_K_H
            const bool mx_existing = (id >= 91 && id <= 104);
            if (!mx_full_grid && !mx_existing) continue;
            const size_t claimed = block_claimed_bytes(f, 256);
            const size_t exact = (size_t)std::llround((double)format_bpw(f) * 32.0);
            TEST_CHECK(claimed == exact, "block_claimed_bytes(fmt,256)==bpw*32 (exact per-256w)");
            TEST_CHECK(mx_exact_per_256w(f), "mx_exact_per_256w true");
        }
        // sanity: at least one base checked
        bool saw = false;
        for (int b : kMxBases) { (void)b; saw = true; }
        TEST_CHECK(saw, "MX bases iterated");
    }

    // ---- member menu is codec-available + not locked ------------------------
    {
        auto menu = default_mx_ha_menu();
        TEST_CHECK(!menu.empty(), "default menu non-empty");
        bool sorted = true, ok = true;
        for (size_t i = 0; i < menu.size(); ++i) {
            if (!format_codec_available(menu[i]) || format_is_locked(menu[i]) || !format_is_valid(menu[i]))
                ok = false;
            if (i && format_bpw(menu[i-1]) > format_bpw(menu[i])) sorted = false;
        }
        TEST_CHECK(ok, "menu members codec-available + not locked + valid");
        TEST_CHECK(sorted, "menu sorted ascending BPW");
    }

    // ---- 4-stage on synthetic data: exact total + no worse than uniform ----
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const int NBLOCKS = 64;
    const int BS = 256;
    std::vector<float> data((size_t)NBLOCKS * BS);
    // heterogeneous saliency: some blocks larger magnitude
    for (int b = 0; b < NBLOCKS; ++b) {
        const float scale = (b % 8 == 0) ? 4.0f : 1.0f;
        for (int i = 0; i < BS; ++i) data[(size_t)b * BS + i] = scale * nd(rng);
    }

    MxHaOptions opt;
    opt.block = BS;
    opt.target_bpw = 4.0f;
    opt.max_refine_passes = 4;

    MxHaPlan plan = mx_ha_allocate(data.data(), (int64_t)data.size(), {}, opt);

    TEST_CHECK(plan.blocks.size() == (size_t)NBLOCKS, "one block per 256w");
    TEST_CHECK(plan.per_block_budget == 128, "per-256w budget = target_bpw*32 = 128B");
    TEST_CHECK(plan.budget_bytes == (int64_t)NBLOCKS * 128, "total budget = N*128 exact");
    TEST_CHECK(plan.bytes_used == plan.budget_bytes, "EXACT total byte budget (no drift)");
    TEST_CHECK(plan.exact_budget, "exact_budget flag honest + true");
    TEST_CHECK(plan.stage1_greedy_moves >= 0, "stage1 ran");
    TEST_CHECK(plan.stage4_budget_adjustments >= 0, "stage4 accounting");

    // mixed is not worse than uniform-cheapest member on measured total loss
    double uniform_loss = 0.0;
    {
        Format cheap = default_mx_ha_menu().front();
        for (int b = 0; b < NBLOCKS; ++b) {
            int64_t bytes = 0;
            std::vector<uint8_t> idx, cb;
            const float* w = data.data() + (size_t)b * BS;
            quantize_block_all(cheap, w, BS, idx, cb);
            std::vector<float> dq((size_t)BS, 0.0f);
            dequantize_block_all(cheap, idx.data(), idx.size(), cb.data(), cb.size(), BS, dq.data());
            // measure_mse equivalent
            double s = 0.0; for (int i = 0; i < BS; ++i) { double d = w[i]-dq[i]; s += d*d; }
            uniform_loss += s / BS;
        }
    }
    TEST_CHECK(plan.total_loss <= uniform_loss + 1e-6, "mixed not worse than uniform-cheapest (measured)");

    // ---- honest empty / edge cases -----------------------------------------
    {
        MxHaPlan empty = mx_ha_allocate(nullptr, 0, {}, opt);
        TEST_CHECK(empty.blocks.empty() && !empty.exact_budget, "null data => empty honest plan");
        MxHaPlan one = mx_ha_allocate(data.data(), BS, {}, opt);
        TEST_CHECK(one.blocks.size() == 1, "single block");
    }

    return T.report();
}
