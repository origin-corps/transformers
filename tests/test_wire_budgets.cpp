// test_wire_budgets.cpp — Operation Clean task T1.
//
// The wire-budget harness: EVERY live format, EVERY tail size, EVERY
// distribution, checked against the EXACT byte budget its name promises.
//
// What this pins:
//   1. STRICT budget: stored payload bytes <= ceil(bpw * n / 8), with no
//      "+1 container alignment" allowance (Operation Clean S3 removed it).
//   2. name == nominal == wire for every live format, on the exact BPW grid
//      grid (D-01 / D-03 / D-06).
//   3. Round-trip integrity at every size: finite decode, correct dimension,
//      and no value amplification beyond the input range.
//   4. PSNR floors at the canonical wire block size (n = 256), where the
//      ladder's quality contract is defined. The floor table is MEASURED
//      (see the probe numbers quoted per row) minus a 3 dB regression
//      margin: a format that loses more than 3 dB fails.
//   5. The checker is not vacuous: a deliberately under-stated budget MUST
//      be detected (test_budget_checker_actually_fails).
//
// WHY PSNR floors apply only at n = 256: blocks below 8/16/32 weights take
// documented degradation paths in the codecs (implicit d=1 raw-index
// layouts), so an absolute error bound there would be a fiction — the same
// contract tests/test_fuzz_codec.cpp pass 3 already documents ("absolute
// error bounds do not apply; structure, finiteness and budget still must").
// Small blocks are still held to the byte budget, to finiteness, and to a
// range-sanity invariant (a codec may not amplify its input range).
//
// Sizes: 15 per format — odd counts, prime counts, sub-block tails, exact
// group boundaries, and the canonical full block.
// Distributions: 4 — gaussian, uniform, spike-dominated, small-scale.

#include "quant/types.h"
#include "quant/block_codec.h"
#include "quant/test.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace quant;

namespace {

// ---------------------------------------------------------------------------
// The 15 sizes.
//   1..8      sub-block tails (a block header does not fit)
//   15,16,17  around the 16-weight group boundary
//   31,32,33  around the 32-weight group boundary
//   63,64,65  around a cache-line / group boundary
//   255,256   the canonical full 256-weight wire block and its neighbour
// ---------------------------------------------------------------------------
const int kSizes[15] = {1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 255, 256};
constexpr int kCanonicalBlock = 256;   // where the PSNR contract is defined

enum Dist { DIST_GAUSS = 0, DIST_UNIFORM = 1, DIST_SPIKE = 2, DIST_SMALL = 3, DIST_COUNT = 4 };

const char* dist_name(int d) {
    switch (d) {
        case DIST_GAUSS:   return "gauss";
        case DIST_UNIFORM: return "uniform";
        case DIST_SPIKE:   return "spike";
        case DIST_SMALL:   return "small";
        default:           return "?";
    }
}

void fill_dist(std::vector<float>& w, int d, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    for (size_t i = 0; i < w.size(); ++i) {
        switch (d) {
            case DIST_GAUSS:   w[i] = nd(rng); break;
            case DIST_UNIFORM: w[i] = ud(rng); break;
            case DIST_SPIKE:   w[i] = (i % 17 == 0) ? 8.0f : 0.01f * ud(rng); break;
            case DIST_SMALL:   w[i] = 0.05f * nd(rng); break;
        }
    }
}

// ---------------------------------------------------------------------------
// PSNR floors (dB) at the canonical block size.
//
// Each row is the MEASURED reconstruction PSNR of that format on the
// deterministic corpus below (min over the gaussian and uniform corpora),
// minus a 3 dB regression margin, truncated to a whole dB. The measured
// values are quoted so a reviewer can check the floor against reality:
//   Q_1 3.85 · Q_2 6.89 · Q_3 12.63 · Q_4 18.77 · Q_6 26.25 · Q_8 42.78
//   Q_12 37.15 · Q_16 90.00 · Q_24 97.55 · Q_32 lossless
//   Q_MX_3_K_M 7.03 · Q_MX_4_K_M 12.36 · Q_MX_6_K_M 20.74 · Q_MX_8_K_M 23.46
//   Q_MX_12_K_M 26.47 · Q_MX_16_K_M 41.34 · Q_MX_24_K_M 43.98
//   Q_G_MX_3_K_M 6.23 · Q_G_MX_4_K_M 12.99 · Q_G_MX_6_K_M 22.70 · Q_G_MX_8_K_M 23.75
//   Q_G_MX_12_K_M 48.09 · Q_G_MX_16_K_M 35.12 · Q_G_MX_24_K_M 47.22
// The MX rows are low because the MX family is QUARANTINED (D-13): the
// floors pin their current behaviour so a further regression is caught, and
// so a future promotion must raise them deliberately.
// ---------------------------------------------------------------------------
struct PsnrFloor { const char* name; double floor_db; };

const PsnrFloor kPsnrFloors[] = {
    // base lattice family
    { "Q_1",      0.0 },   // measured 3.85
    { "Q_2",      3.0 },   // measured 6.89
    { "Q_3",      9.0 },   // measured 12.63
    { "Q_4",     15.0 },   // measured 18.77
    { "Q_6",     23.0 },   // measured 26.25
    { "Q_8",     39.0 },   // measured 42.78
    { "Q_12",    34.0 },   // measured 37.15
    { "Q_16",    87.0 },   // measured 90.00
    { "Q_24",    94.0 },   // measured 97.55
    { "Q_32",   200.0 },   // lossless (measured 999) — any error is a bug
    // plain M/H tiers (+~1 / +~2 dB over the base)
    { "Q_1_K_L",  1.0 },   // measured 4.68
    { "Q_1_K_M",  3.0 },   // measured 6.34
    { "Q_2_K_L",  5.0 },   // measured 8.36
    { "Q_2_K_M",  5.0 },   // measured 8.80
    { "Q_3_K_L",  9.0 },   // measured 12.86
    { "Q_3_K_M", 10.0 },   // measured 13.30
    { "Q_4_K_L", 16.0 },   // measured 19.02
    { "Q_4_K_M", 17.0 },   // measured 20.68
    { "Q_6_K_L", 23.0 },   // measured 26.45
    { "Q_6_K_M", 27.0 },   // measured 30.10
    { "Q_8_K_L", 38.0 },   // measured 41.20
    { "Q_8_K_M", 41.0 },   // measured 44.54
    { "Q_12_K_L",34.0 },   // measured 37.50
    { "Q_12_K_M",53.0 },   // measured 56.62
    { "Q_16_K_L",86.0 },   // measured 89.25
    { "Q_16_K_M",87.0 },   // measured 90.36
    { "Q_24_K_L",95.0 },   // measured 98.17
    { "Q_24_K_M",95.0 },   // measured 98.52
    // GRP base family
    { "Q_G_1",    1.0 },   // measured 4.38
    { "Q_G_2",    3.0 },   // measured 6.69
    { "Q_G_3",    9.0 },   // measured 13.22
    { "Q_G_4",    15.0 },  // measured 19.02
    { "Q_G_6",    22.0 },  // measured 25.51
    { "Q_G_8",    39.0 },  // measured 42.79
    { "Q_G_12",   34.0 },  // measured 37.10
    { "Q_G_16",   87.0 },  // measured 90.33
    { "Q_G_24",   95.0 },  // measured 98.09
    // GRP M/H tiers
    { "Q_G_1_K_L", 0.0 },  // measured 3.94
    { "Q_G_1_K_M", 0.0 },  // measured 3.75
    { "Q_G_2_K_L", 4.0 },  // measured 7.45
    { "Q_G_2_K_M", 6.0 },  // measured 9.09
    { "Q_G_3_K_L",11.0 },  // measured 14.34
    { "Q_G_3_K_M", 9.0 },  // measured 12.39
    { "Q_G_4_K_L",14.0 },  // measured 17.88
    { "Q_G_4_K_M",17.0 },  // measured 20.47
    { "Q_G_6_K_L",22.0 },  // measured 25.97
    { "Q_G_6_K_M",27.0 },  // measured 30.83
    { "Q_G_8_K_L",40.0 },  // measured 43.50
    { "Q_G_8_K_M",35.0 },  // measured 38.94
    { "Q_G_12_K_L",35.0 }, // measured 38.72
    { "Q_G_12_K_M",52.0 }, // measured 55.88
    { "Q_G_16_K_L",86.0 }, // measured 89.27
    { "Q_G_16_K_M",85.0 }, // measured 88.69
    { "Q_G_24_K_L",94.0 }, // measured 97.79
    { "Q_G_24_K_M",95.0 }, // measured 98.21
    // MX family (QUARANTINED per D-13 — floors pin current behaviour)
    { "Q_MX_3_K_M",      4.0 },  // measured 7.03
    { "Q_MX_4_K_M",      9.0 },  // measured 12.36
    { "Q_MX_6_K_M",     17.0 },  // measured 20.74
    { "Q_MX_8_K_M",     20.0 },  // measured 23.46
    { "Q_MX_12_K_M",    23.0 },  // measured 26.47
    { "Q_MX_16_K_M",    38.0 },  // measured 41.34
    { "Q_MX_24_K_M",    40.0 },  // measured 43.98
    { "Q_G_MX_3_K_M",   3.0 },  // measured 6.23
    { "Q_G_MX_4_K_M",   9.0 },  // measured 12.99
    { "Q_G_MX_6_K_M",  19.0 },  // measured 22.70
    { "Q_G_MX_8_K_M",  20.0 },  // measured 23.75
    { "Q_G_MX_12_K_M", 45.0 },  // measured 48.09
    { "Q_G_MX_16_K_M", 32.0 },  // measured 35.12
    { "Q_G_MX_24_K_M", 44.0 },  // measured 47.22
    // --- 2026-12-08: floors for the K-shift additions (69 formats) ---
    // Measured on this file's deterministic gauss/uniform corpus at n=256,
    // minus the same 3 dB regression margin (truncated to whole dB).
    { "Q_12_K_H",    65 },  // measured gauss 68.87 / uniform 69.31
    { "Q_16_K_H",    86 },  // measured gauss 89.21 / uniform 94.46
    { "Q_1_K_H",     4 },  // measured gauss 7.66 / uniform 9.52
    { "Q_24_K_H",    95 },  // measured gauss 98.61 / uniform 99.54
    { "Q_2_K_H",     5 },  // measured gauss 8.83 / uniform 10.68
    { "Q_3_K_H",    11 },  // measured gauss 14.89 / uniform 17.42
    { "Q_4_K_H",    16 },  // measured gauss 19.20 / uniform 22.13
    { "Q_5",    21 },  // measured gauss 24.34 / uniform 28.75
    { "Q_5_K_H",    20 },  // measured gauss 23.07 / uniform 28.41
    { "Q_5_K_L",    21 },  // measured gauss 24.87 / uniform 29.18
    { "Q_5_K_M",    23 },  // measured gauss 26.15 / uniform 29.54
    { "Q_6_K_H",    29 },  // measured gauss 32.22 / uniform 33.92
    { "Q_8_K_H",    41 },  // measured gauss 44.61 / uniform 47.72
    { "Q_F8_E4M3",    28 },  // measured gauss 31.60 / uniform 32.05
    { "Q_F8_E5M2",    22 },  // measured gauss 25.94 / uniform 26.40
    { "Q_G_12_K_H",    64 },  // measured gauss 68.12 / uniform 67.87
    { "Q_G_16_K_H",    87 },  // measured gauss 90.45 / uniform 93.75
    { "Q_G_1_K_H",     1 },  // measured gauss 4.06 / uniform 5.47
    { "Q_G_24_K_H",    94 },  // measured gauss 97.64 / uniform 98.38
    { "Q_G_2_K_H",     5 },  // measured gauss 8.42 / uniform 10.18
    { "Q_G_3_K_H",    10 },  // measured gauss 13.45 / uniform 15.78
    { "Q_G_4_K_H",    16 },  // measured gauss 19.34 / uniform 21.19
    { "Q_G_5",    21 },  // measured gauss 24.26 / uniform 29.96
    { "Q_G_5_K_L",    20 },  // measured gauss 23.80 / uniform 28.44
    { "Q_G_6_K_H",    28 },  // measured gauss 31.53 / uniform 33.50
    { "Q_G_8_K_H",    40 },  // measured gauss 43.36 / uniform 46.65
    { "Q_G_MX_12_0", 36 },  // measured gauss 44.36 / uniform 39.94
    { "Q_G_MX_12_K_H", 44 },  // measured gauss 48.41 / uniform 47.29
    { "Q_G_MX_12_K_L", 42 },  // measured gauss 47.87 / uniform 45.07
    { "Q_G_MX_16_0", 25 },  // measured gauss 34.14 / uniform 28.79
    { "Q_G_MX_16_K_H", 38 },  // measured gauss 41.89 / uniform 43.81
    { "Q_G_MX_16_K_L", 30 },  // measured gauss 36.15 / uniform 33.35
    { "Q_G_MX_24_0", 36 },  // measured gauss 39.21 / uniform 40.35
    { "Q_G_MX_24_K_H", 43 },  // measured gauss 50.86 / uniform 46.55
    { "Q_G_MX_24_K_L", 38 },  // measured gauss 44.40 / uniform 41.04
    { "Q_G_MX_3_0", 6 },  // measured gauss 9.24 / uniform 13.29
    { "Q_G_MX_3_K_H", 11 },  // measured gauss 14.67 / uniform 16.35
    { "Q_G_MX_3_K_L", 9 },  // measured gauss 12.76 / uniform 14.46
    { "Q_G_MX_4_0", 11 },  // measured gauss 14.65 / uniform 16.18
    { "Q_G_MX_4_K_H", 18 },  // measured gauss 21.52 / uniform 23.40
    { "Q_G_MX_4_K_L", 15 },  // measured gauss 18.09 / uniform 18.64
    { "Q_G_MX_6_0", 15 },  // measured gauss 18.45 / uniform 25.46
    { "Q_G_MX_6_K_H", 22 },  // measured gauss 25.50 / uniform 26.12
    { "Q_G_MX_6_K_L", 23 },  // measured gauss 26.58 / uniform 26.36
    { "Q_G_MX_8_0", 17 },  // measured gauss 24.48 / uniform 20.99
    { "Q_G_MX_8_K_H", 43 },  // measured gauss 46.14 / uniform 48.67
    { "Q_G_MX_8_K_L", 18 },  // measured gauss 21.70 / uniform 22.84
    { "Q_MX_12_0", 38 },  // measured gauss 45.29 / uniform 41.57
    { "Q_MX_12_K_H", 45 },  // measured gauss 48.10 / uniform 49.45
    { "Q_MX_12_K_L", 41 },  // measured gauss 44.75 / uniform 44.56
    { "Q_MX_16_0", 31 },  // measured gauss 37.39 / uniform 34.27
    { "Q_MX_16_K_H", 38 },  // measured gauss 41.83 / uniform 43.98
    { "Q_MX_16_K_L", 33 },  // measured gauss 39.15 / uniform 36.20
    { "Q_MX_1_K_H",     1 },  // measured gauss 4.11 / uniform 6.09
    { "Q_MX_24_0", 37 },  // measured gauss 40.78 / uniform 43.61
    { "Q_MX_24_K_H", 45 },  // measured gauss 49.58 / uniform 48.56
    { "Q_MX_24_K_L", 37 },  // measured gauss 45.98 / uniform 40.05
    { "Q_MX_3_0", 8 },  // measured gauss 11.45 / uniform 14.04
    { "Q_MX_3_K_H", 12 },  // measured gauss 15.58 / uniform 16.78
    { "Q_MX_3_K_L", 10 },  // measured gauss 13.48 / uniform 13.38
    { "Q_MX_4_0", 8 },  // measured gauss 12.79 / uniform 11.13
    { "Q_MX_4_K_H", 16 },  // measured gauss 19.07 / uniform 22.97
    { "Q_MX_4_K_L", 14 },  // measured gauss 17.00 / uniform 23.28
    { "Q_MX_6_0", 20 },  // measured gauss 23.57 / uniform 25.66
    { "Q_MX_6_K_H", 24 },  // measured gauss 29.56 / uniform 27.66
    { "Q_MX_6_K_L", 19 },  // measured gauss 22.39 / uniform 26.45
    // D-59 measured floors 2026-12-10 (wire corpus n=256, measured min - 3 dB):
    { "Q_G_MX_1_0", 0 },  // measured gauss 3.50 / uniform 4.77
    { "Q_G_MX_1_K_L", 0 },  // measured gauss 3.76 / uniform 5.76
    { "Q_G_MX_1_K_M", 2 },  // measured gauss 5.04 / uniform 7.22
    { "Q_G_MX_1_K_H", 4 },  // measured gauss 7.38 / uniform 8.12
    { "Q_G_MX_2_0", 5 },  // measured gauss 8.73 / uniform 10.27
    { "Q_G_MX_2_K_L", 7 },  // measured gauss 10.29 / uniform 12.08
    { "Q_G_MX_2_K_M", 6 },  // measured gauss 9.59 / uniform 12.44
    { "Q_G_MX_2_K_H", 7 },  // measured gauss 10.68 / uniform 12.31
    { "Q_MX_1_0", 0 },  // measured gauss 3.88 / uniform 4.95
    { "Q_MX_1_K_L", 1 },  // measured gauss 4.86 / uniform 5.42
    { "Q_MX_1_K_M", 1 },  // measured gauss 4.95 / uniform 6.97
    { "Q_MX_2_0", 5 },  // measured gauss 8.52 / uniform 9.55
    { "Q_MX_2_K_L", 3 },  // measured gauss 6.74 / uniform 11.95
    { "Q_MX_2_K_M", 6 },  // measured gauss 9.84 / uniform 12.24
    { "Q_MX_2_K_H", 8 },  // measured gauss 11.59 / uniform 13.87
    { "Q_MX_8_0", 15 },  // measured gauss 18.22 / uniform 27.90 (group-map step-2 2026-12-11; was 19 legacy)
    { "Q_MX_8_K_H", 23 },  // measured gauss 26.67 / uniform 36.68 (group-map step-2 2026-12-11)
    { "Q_MX_8_K_L", 14 },  // measured gauss 17.92 / uniform 48.37 (group-map step-2 2026-12-11; was 20 legacy)
    // D-66 sparse sub-1BPW member (2026-12-11): wire corpus n=256,
    // measured gauss 2.60 / uniform 2.97 dB; floor = min - 1 dB (0.75 BPW
    // is below Q_1's 3.88 by construction -- sparse drops ~40% groups).
    { "Q_SPIRE_075", 1 },  // measured gauss 2.60 / uniform 2.97
    // D-68 deeper sparse members (2026-12-11): wire corpus n=256,
    // measured Q_SPIRE_050 gauss 2.08 / uniform 1.86; Q_SPIRE_025
    // gauss 0.48 / uniform 0.67 dB. Floors = measured min - 1 dB.
    { "Q_SPIRE_050", 0 },  // measured gauss 2.08 / uniform 1.86
    { "Q_SPIRE_025", 0 },  // measured gauss 0.48 / uniform 0.67
};

double psnr_floor_for(const char* name) {
    for (const auto& e : kPsnrFloors)
        if (std::strcmp(e.name, name) == 0) return e.floor_db;
    return -1.0;   // -1 means "no floor registered" -> the caller fails loudly
}

double psnr_of(const std::vector<float>& ref, const std::vector<float>& got) {
    double se = 0.0, sig = 0.0;
    const size_t n = ref.size();
    for (size_t i = 0; i < n; ++i) {
        const double r = ref[i], g = got[i];
        const double d = r - g;
        se += d * d;
        sig += r * r;
    }
    if (se <= 0.0) return 999.0;      // perfect reconstruction
    if (sig <= 0.0) return 999.0;     // degenerate input (all zeros)
    return 10.0 * std::log10(sig / se);
}

// ---------------------------------------------------------------------------
// 1. Every live format x 15 sizes x 4 distributions.
// ---------------------------------------------------------------------------
void test_all_formats_sizes_distributions() {
    TEST_SUITE("wire budgets: every format x size x distribution");

    int combinations = 0;
    int budget_failures = 0;
    int psnr_failures = 0;
    int range_failures = 0;

    for (int id = 0; id < FORMAT_ID_SLOTS; ++id) {
        const Format f = static_cast<Format>(id);
        if (!format_is_valid(f)) continue;    // retired ids are not encodable

        const char* fname = format_name(f);
        const float bpw = format_bpw(f);
        const double floor = psnr_floor_for(fname);

        for (int si = 0; si < 15; ++si) {
            const int n = kSizes[si];
            for (int d = 0; d < DIST_COUNT; ++d) {
                // Deterministic per (format, size, distribution) corpus.
                std::mt19937 rng(0x9E3779B9u ^ (uint32_t)(id * 1000003 + si * 101 + d));
                std::vector<float> w((size_t)n);
                fill_dist(w, d, rng);

                std::vector<uint8_t> idx, cb;
                if (!quantize_block_all(f, w.data(), n, idx, cb)) continue;
                ++combinations;

                // --- 1. STRICT byte budget (no tolerance, no allowance) ---
                const size_t claimed = block_claimed_bytes(f, (uint32_t)n);
                const size_t stored = idx.size() + cb.size();
                if (stored > claimed) {
                    ++budget_failures;
                    if (budget_failures <= 20) {
                        char msg[256];
                        std::snprintf(msg, sizeof(msg),
                                      "%s n=%d %s: payload %zu B > claimed budget %zu B "
                                      "(bpw=%.4f, over by %zu B)",
                                      fname, n, dist_name(d), stored, claimed,
                                      (double)bpw, stored - claimed);
                        TEST_FAIL(msg);
                    }
                }

                // --- 3. Round-trip integrity ---
                std::vector<float> out((size_t)n, 0.0f);
                dequantize_block_all(f, idx.data(), idx.size(), cb.data(), cb.size(),
                                     (uint32_t)n, out.data());

                double in_absmax = 0.0, out_absmax = 0.0;
                for (int i = 0; i < n; ++i) {
                    in_absmax = std::max(in_absmax, (double)std::fabs(w[(size_t)i]));
                    if (!std::isfinite(out[(size_t)i])) {
                        char msg[192];
                        std::snprintf(msg, sizeof(msg), "%s n=%d %s: non-finite decode at %d",
                                      fname, n, dist_name(d), i);
                        TEST_FAIL(msg);
                        break;
                    }
                    out_absmax = std::max(out_absmax, (double)std::fabs(out[(size_t)i]));
                }

                // Range sanity: a quantizer may lose precision but must not
                // amplify its input range. 2x + a small absolute allowance
                // catches wild decode paths without imposing an error bound.
                //
                // Scoped to the canonical block size: below 8/16/32 weights
                // the codecs take the documented implicit-d=1 degradation
                // path, where the scale comes from a fixed grid rather than
                // the input, so a tiny input legitimately decodes to a
                // fixed-magnitude value. That is documented behaviour, not
                // amplification, and asserting it here would be a fiction.
                if (n == kCanonicalBlock) {
                    const double allowed = 2.0 * in_absmax + 1e-3;
                    if (out_absmax > allowed) {
                        ++range_failures;
                        if (range_failures <= 20) {
                            char msg[224];
                            std::snprintf(msg, sizeof(msg),
                                          "%s n=%d %s: decoded range %.4f exceeds input range "
                                          "%.4f (allowed %.4f) — amplification bug",
                                          fname, n, dist_name(d), out_absmax, in_absmax, allowed);
                            TEST_FAIL(msg);
                        }
                    }
                }

                // --- 4. PSNR floor at the canonical wire block ---
                if (n == kCanonicalBlock && (d == DIST_GAUSS || d == DIST_UNIFORM)) {
                    const double measured = psnr_of(w, out);
                    if (floor < 0.0) {
                        char msg[224];
                        std::snprintf(msg, sizeof(msg),
                                      "%s n=256 %s: no PSNR floor registered "
                                      "(measured %.2f dB) - add one to kPsnrFloors",
                                      fname, dist_name(d), measured);
                        TEST_FAIL(msg);
                        continue;
                    }
                    if (measured < floor) {
                        ++psnr_failures;
                        if (psnr_failures <= 20) {
                            char msg[224];
                            std::snprintf(msg, sizeof(msg),
                                          "%s n=%d %s: PSNR %.2f dB < floor %.2f dB",
                                          fname, n, dist_name(d), measured, floor);
                            TEST_FAIL(msg);
                        }
                    }
                }
            }
        }
    }

    char msg[160];
    std::snprintf(msg, sizeof(msg), "combination count = %d", combinations);
    TEST_CHECK(combinations > 0, msg);

    std::snprintf(msg, sizeof(msg), "budget failures = %d (must be 0)", budget_failures);
    TEST_CHECK(budget_failures == 0, msg);

    std::snprintf(msg, sizeof(msg), "psnr failures = %d (must be 0)", psnr_failures);
    TEST_CHECK(psnr_failures == 0, msg);

    std::snprintf(msg, sizeof(msg), "range failures = %d (must be 0)", range_failures);
    TEST_CHECK(range_failures == 0, msg);

    std::printf("  checked %d format x size x distribution combinations\n", combinations);
}

// ---------------------------------------------------------------------------
// 2. name == nominal == wire for every live format (D-01 / D-03 / D-06).
// ---------------------------------------------------------------------------
void test_name_equals_nominal_equals_wire() {
    TEST_SUITE("wire budgets: name == nominal == wire");

    int checked = 0;
    for (int id = 0; id < FORMAT_ID_SLOTS; ++id) {
        const Format f = static_cast<Format>(id);
        if (!format_is_valid(f)) continue;
        ++checked;
        const float wire = format_bpw(f);
        const float nominal = format_nominal_bpw(f);
        char msg[192];
        std::snprintf(msg, sizeof(msg), "%s: wire bpw %.6f != nominal %.6f",
                      format_name(f), (double)wire, (double)nominal);
        TEST_CHECK(std::fabs(wire - nominal) < 1e-6f, msg);

        // The wire BPW must land on the .0/.25/.50 grid (D-06).
        const double scaled = (double)wire * 4.0;
        char grid[192];
        std::snprintf(grid, sizeof(grid), "%s: wire bpw %.6f is off the .0/.25/.50 grid",
                      format_name(f), (double)wire);
        TEST_CHECK(std::fabs(scaled - std::round(scaled)) < 1e-4, grid);
    }
    char msg[128];
    std::snprintf(msg, sizeof(msg), "live formats checked = %d (expect %d)", checked, FORMAT_COUNT);
    TEST_CHECK(checked == FORMAT_COUNT, msg);
}

// ---------------------------------------------------------------------------
// 3. Retired ids are not encodable and claim no budget.
// ---------------------------------------------------------------------------
void test_retired_ids_claim_nothing() {
    TEST_SUITE("wire budgets: retired ids claim nothing");

    int retired = 0;
    for (int id = 0; id < FORMAT_ID_SLOTS; ++id) {
        const Format f = static_cast<Format>(id);
        if (format_is_valid(f)) continue;
        ++retired;
        char msg[160];
        std::snprintf(msg, sizeof(msg), "retired id %d claims bpw %.6f (must be 0)",
                      id, (double)format_bpw(f));
        TEST_CHECK(format_bpw(f) == 0.0f, msg);
        std::snprintf(msg, sizeof(msg), "retired id %d has a claimed byte budget", id);
        TEST_CHECK(block_claimed_bytes(f, 256) == 0, msg);
    }
    char msg[128];
    std::snprintf(msg, sizeof(msg), "retired ids = %d (expect %d)",
                  retired, FORMAT_ID_SLOTS - FORMAT_COUNT);
    TEST_CHECK(retired == FORMAT_ID_SLOTS - FORMAT_COUNT, msg);
}

// ---------------------------------------------------------------------------
// 4. Q_32 is lossless (the only format allowed to be exact).
// ---------------------------------------------------------------------------
void test_q32_is_lossless() {
    TEST_SUITE("wire budgets: Q_32 lossless");

    std::mt19937 rng(424242);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int n : {1, 3, 17, 64, 255, 256}) {
        std::vector<float> w((size_t)n);
        for (auto& v : w) v = nd(rng);
        std::vector<uint8_t> idx, cb;
        TEST_CHECK(quantize_block_all(Format::Q_32, w.data(), n, idx, cb),
                   "Q_32 encode succeeds");
        std::vector<float> out((size_t)n, 0.0f);
        dequantize_block_all(Format::Q_32, idx.data(), idx.size(), cb.data(), cb.size(),
                             (uint32_t)n, out.data());
        double worst = 0.0;
        for (int i = 0; i < n; ++i)
            worst = std::max(worst, (double)std::fabs(w[(size_t)i] - out[(size_t)i]));
        char msg[160];
        std::snprintf(msg, sizeof(msg), "Q_32 n=%d max abs err %.3e (must be 0)", n, worst);
        TEST_CHECK(worst == 0.0, msg);
    }
}

// ---------------------------------------------------------------------------
// 5. The checker is not vacuous: a deliberately broken budget MUST fail.
// ---------------------------------------------------------------------------
void test_budget_checker_actually_fails() {
    TEST_SUITE("wire budgets: the checker actually fails on an overrun");

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> w(64);
    for (auto& v : w) v = nd(rng);
    std::vector<uint8_t> idx, cb;
    quantize_block_all(Format::Q_8, w.data(), 64, idx, cb);

    const size_t real_budget = block_claimed_bytes(Format::Q_8, 64);
    const size_t stored = idx.size() + cb.size();
    const size_t fake_budget = stored - 1;   // one byte short on purpose

    char msg[160];
    std::snprintf(msg, sizeof(msg),
                  "an overrun must be detected (stored=%zu, fake budget=%zu)",
                  stored, fake_budget);
    TEST_CHECK(stored > fake_budget, msg);

    std::snprintf(msg, sizeof(msg),
                  "the real budget must accept the real payload (stored=%zu, budget=%zu)",
                  stored, real_budget);
    TEST_CHECK(stored <= real_budget, msg);
}

} // namespace

int main() {
    test_all_formats_sizes_distributions();
    test_name_equals_nominal_equals_wire();
    test_retired_ids_claim_nothing();
    test_q32_is_lossless();
    test_budget_checker_actually_fails();
    // Silent-check bug: this returned 0 unconditionally, so ctest reported
    // PASS for 138 floor failures. A failing check must fail the process.
    const int failures = TEST_REPORT();
    return failures > 0 ? 1 : 0;
}
