// test_inferno_pin.cpp — Operation Clean L3: one truth for BPWs.
//
// The Inferno engine kept its own {name, bpw, info_weight} tables that
// drifted from the wire registry (Q_G_MX_3_K_M still said 3.78125 after L7
// moved the wire format to exactly 3.50). This pin fails the suite whenever
// an Inferno row stops matching format_name()/format_bpw() of the live wire
// ladder, so the tables can never silently drift again.
#include "quant/inferno.h"
#include "quant/format_registry.h"
#include "quant/types.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

using namespace quant;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& msg) {
    if (ok) {
        std::printf("  [ok] %s\n", msg.c_str());
    } else {
        ++g_failures;
        std::printf("  [FAIL] %s\n", msg.c_str());
    }
}

// Sentinel 0xFF is never a live wire id, so a miss is distinguishable from
// any real format.
Format find_wire_by_name(const char* name) {
    for (int id = 0; id < FORMAT_ID_SLOTS; ++id) {
        const Format f = static_cast<Format>(id);
        if (!format_is_valid(f)) continue;
        if (std::strcmp(format_name(f), name) == 0) return f;
    }
    return static_cast<Format>(0xFF);
}

void pin_table(const InfernoFormat* table, int n, const char* table_name) {
    for (int r = 0; r < n; ++r) {
        const InfernoFormat& row = table[r];
        char msg[192];
        const Format f = find_wire_by_name(row.name);
        if (static_cast<int>(f) == 0xFF) {
            std::snprintf(msg, sizeof(msg), "%s: '%s' names no live wire format",
                          table_name, row.name);
            check(false, msg);
            continue;
        }
        const float wire = format_bpw(f);
        const bool bpw_ok = std::fabs(wire - row.bpw) < 1e-4;
        const bool iw_ok = std::fabs(32.0 / wire - row.info_weight) < 1e-3;
        std::snprintf(msg, sizeof(msg), "%s: '%s' bpw=%.4f iw=%.4f matches wire %.4f",
                      table_name, row.name, row.bpw, row.info_weight, wire);
        check(bpw_ok && iw_ok, msg);
    }
}

} // namespace

int main() {
    std::printf("=== inferno ladder pin (L3: one truth) ===\n");
    pin_table(inferno_formats, INFERNO_NUM_FORMATS, "inferno_formats");
    pin_table(inferno_mix_formats, INFERNO_NUM_MIXES, "inferno_mix_formats");
    check(INFERNO_NUM_FORMATS == 19 && INFERNO_NUM_MIXES == 14,
          "derived row counts match the shipped 19 singles + 14 mixes");

    std::printf("\n%s (%d failures)\n",
                g_failures == 0 ? "INFERNO PIN PASSED" : "INFERNO PIN FAILED",
                g_failures);
    return g_failures;
}
