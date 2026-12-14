// test_mx_quarantine.cpp — D-13 quarantine invariants.
//
// The 14 MX (4-tier mix) formats are kept and their wire/persistence contracts
// still hold, but they are NOT eligible for a dominance or quality claim:
// their 2-iteration-LS tier allocator measures -21..-37 dB against industrial
// references at the same BPW. D-13 therefore requires them to be
//   * marked in the registry (single truth, not per-call-site),
//   * excluded from the dominance tables,
//   * NOT deleted.
//
// These rows pin the quarantine set exactly, so a new MX format cannot be
// added without inheriting the mark, and a non-MX format cannot be marked by
// accident.
#include "quant/types.h"
#include "quant/format_registry.h"
#include "quant/test.h"

#include <cstdio>
#include <string>

using namespace quant;

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("Transformers-Fusion — MX Quarantine Test Suite\n");
    printf("=============================================\n");

    // 1. Exactly 14 formats are quarantined, and they are exactly the MX set.
    int n_q = 0;
    for (int v = 0; v < FORMAT_ID_SLOTS; ++v) {
        const Format f = static_cast<Format>(v);
        if (!format_is_valid(f)) continue;
        if (format_is_quarantined(f)) {
            ++n_q;
            const std::string nm = format_name(f);
            TEST_CHECK(nm.find("MX") != std::string::npos,
                       ("quarantined format is an MX: " + nm).c_str());
        }
    }
    TEST_CHECK(n_q == 14, "exactly 14 formats are quarantined (the MX set)");

    // 2. The quarantine set is exactly ids 91..104.
    for (int v = 0; v < FORMAT_ID_SLOTS; ++v) {
        const Format f = static_cast<Format>(v);
        if (!format_is_valid(f)) continue;
        const bool in_mx = (v >= 91 && v <= 104);
        if (in_mx) {
            TEST_CHECK(format_is_quarantined(f),
                       ("MX id is quarantined: " + std::to_string(v)).c_str());
        } else {
            TEST_CHECK(!format_is_quarantined(f),
                       ("non-MX id is NOT quarantined: " + std::to_string(v)).c_str());
        }
    }

    // 3. Retired ids are never "quarantined" — they are invalid, a different
    //    state entirely.
    for (int v = 0; v < FORMAT_ID_SLOTS; ++v) {
        const Format f = static_cast<Format>(v);
        if (format_is_valid(f)) continue;
        TEST_CHECK(!format_is_quarantined(f),
                   ("retired id is not quarantined: " + std::to_string(v)).c_str());
    }

    // 4. D-22/D-13: Q_G_MX_3_K_M rewired 3.78125 -> 3.50 so the name == wire
    //    grid includes the MX family.
    TEST_CHECK(format_bpw(Format::Q_G_MX_3_K_M) == 3.50f,
               "Q_G_MX_3_K_M wire BPW is exactly 3.50 (not the stale 3.78125)");
    TEST_CHECK(format_bpw(Format::Q_MX_3_K_M) == 3.50f,
               "Q_MX_3_K_M wire BPW is exactly 3.50");

    // 5. The registry carries the mark, and it marks every shipped MX row.
    //    D-59 (2026-12-11, R-2) added 11 group-map rows (ids 177,180-189):
    //    quarantined=false, so the D-13 count stays exactly 14 while the
    //    mix table grows to 25. The quarantine axis is unchanged.
    {
        const auto& mixes = FormatRegistry::get_all_mixes();
        int n_reg_q = 0;
        for (const auto& m : mixes) {
            if (m.quarantined) ++n_reg_q;
        }
        TEST_CHECK(n_reg_q == 14, "the registry marks all 14 shipped MX rows as quarantined");
        TEST_CHECK(mixes.size() == 25, "the mix table has 25 rows (14 shipped + 11 D-59 group-map)");
    }

    // 6. The base bit width (the STE level count) comes from the single
    //    ladder truth and is never 0 for a live format.
    for (int v = 0; v < FORMAT_ID_SLOTS; ++v) {
        const Format f = static_cast<Format>(v);
        if (!format_is_valid(f)) continue;
        TEST_CHECK(format_base_bits(f) > 0,
                   ("live format has a base bit width: " + std::to_string(v)).c_str());
    }
    TEST_CHECK(format_base_bits(Format::Q_1) == 1, "Q_1 base bits == 1");
    TEST_CHECK(format_base_bits(Format::Q_1_K_M) == 1, "Q_1_K_M base bits == 1 (ternary base)");
    TEST_CHECK(format_base_bits(Format::Q_24_K_L) == 24, "Q_24_K_L base bits == 24");
    TEST_CHECK(format_base_bits(Format::Q_G_8_K_M) == 8, "Q_G_8_K_M base bits == 8");
    TEST_CHECK(format_base_bits(Format::Q_16) == 16, "Q_16 base bits == 16");

    printf("\n=============================================\n");
    return TEST_REPORT() > 0 ? 1 : 0;
}
