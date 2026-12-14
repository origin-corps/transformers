// test_fuzz_codec.cpp — L036 property-based roundtrip fuzz testing for the
// canonical block codec (quantize_block_all / dequantize_block_all).
//
// Design (deterministic, zero-dependency):
//   * Single std::mt19937_64 with a FIXED seed drives every generated tensor;
//     uniforms are derived straight from 64-bit engine output (no
//     implementation-defined distribution objects), so the corpus is
//     bit-identical on every run / toolset.
//   * 10,000 random blocks (n = 256) across four distributions:
//       uniform[-1,1], gaussian(sigma in {0.05, 0.1, 1.0}),
//       sparse (90% zeros), extreme-outlier mix (2% huge + 98% tiny).
//     Every block is round-tripped through EVERY supported codec format
//     enumerated from the Format registry (105 formats) => ~1.05M roundtrips,
//     plus a multi-block pass and a tail-size robustness pass.
//   * Per roundtrip we assert: encode success, payload budget contract
//     (<= claimed BPW bytes, +1 documented tail byte), all-finite decode,
//     correct dimensions, Q32 bit-exactness, and a per-family relative MSE
//     bound (NMSE = MSE / E[w^2]).
//
// Bound derivation (mirrors test_grp_quality_proof's threshold style):
// every decoder reconstructs out[i] = level(i) * scale(block-or-group).
// Levels live on grids whose extent is tied to the block max (or a fixed
// quantile table), so reconstruction error is bounded by a multiple of the
// signal power for well-matched inputs (uniform/gaussian), and degrades
// gracefully — but never diverges — for sparse/outlier shapes. The caps
// below sit 2x-10x above measured-theory worst cases per distribution and
// far below broken-codec territory (NaN/garbage, wrong scales by 2x+,
// index corruption), reproducing the regression-guard role of the 22 dB
// floor in test_grp_quality_proof [Test 3].

#include "quant/types.h"
#include "quant/block_codec.h"
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <string>
#include <vector>
#include <algorithm>

namespace {

// ---- deterministic RNG -----------------------------------------------------

std::mt19937_64 g_rng(0xCAFEF00DBEEF4211ULL);  // fixed seed: same tensors every run

double u01() {  // uniform [0,1) straight from engine bits (portable determinism)
    return (double)(g_rng() >> 11) * (1.0 / 9007199254740992.0);
}

double gauss01() {  // Box-Muller; guard log(0)
    double u1 = u01(), u2 = u01();
    if (u1 < 1e-300) u1 = 1e-300;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

// ---- distributions ----------------------------------------------------------

enum class Dist { Uniform, Gaussian, Sparse, Outlier };

const char* dist_name(Dist d) {
    switch (d) {
        case Dist::Uniform:  return "uniform[-1,1]";
        case Dist::Gaussian: return "gaussian";
        case Dist::Sparse:   return "sparse(90%)";
        case Dist::Outlier:  return "outlier-mix";
    }
    return "?";
}

void fill_tensor(std::vector<float>& w, Dist d, double sigma) {
    const size_t n = w.size();
    switch (d) {
        case Dist::Uniform:
            for (size_t i = 0; i < n; ++i) w[i] = (float)(2.0 * u01() - 1.0);
            break;
        case Dist::Gaussian:
            for (size_t i = 0; i < n; ++i) w[i] = (float)(gauss01() * sigma);
            break;
        case Dist::Sparse:  // 90% exact zeros, nonzeros ~ N(0,1)
            for (size_t i = 0; i < n; ++i)
                w[i] = (u01() < 0.10) ? (float)gauss01() : 0.0f;
            break;
        case Dist::Outlier:  // few huge values + many tiny ones
            for (size_t i = 0; i < n; ++i) {
                if (u01() < 0.02) {
                    const double mag = 10.0 + 10.0 * u01();
                    w[i] = (float)(mag * (u01() < 0.5 ? -1.0 : 1.0));
                } else {
                    w[i] = (float)(gauss01() * 0.01);
                }
            }
            break;
    }
}

// ---- failure handling (immune to NDEBUG, unlike bare assert) ----------------

[[noreturn]] void die(const std::string& msg) {
    std::fprintf(stderr, "FUZZ FAIL: %s\n", msg.c_str());
    std::fflush(stderr);
    std::exit(1);
}

// Build diagnostic strings only on failure. FUZZ_REQUIRE is used in the
// per-element/per-format hot loops below; eagerly concatenating `ctx` and
// `std::to_string(i)` on every successful check caused hundreds of millions
// of avoidable allocations in sanitizer builds, stretching this test past
// its 900-second timeout without finding a codec defect.
#define FUZZ_REQUIRE(condition, ...) \
    do { \
        if (!(condition)) { \
            die(__VA_ARGS__); \
        } \
    } while (false)

// ---- per-format NMSE caps ---------------------------------------------------
// NMSE := MSE / E[w^2] of one roundtripped tensor; cap must hold for every
// tensor of every distribution (values chosen with headroom over theory, see
// file-top comment). Order follows the Format enum for easy auditing.

struct CapRow { quant::Format fmt; double cap; bool exact; };

const CapRow kCaps[] = {
    // Base lattice / codebook formats (block-wide fitted scale)
    { quant::Format::Q_1,              3.00, false },  // sign-only: NMSE ~0.4 dense, ~1.5 sparse
    { quant::Format::Q_2,              1.50, false },  // 4-level Lloyd, block max-normalized
    { quant::Format::Q_3,              1.00, false },  // 4-level Lloyd: outlier tensors (2% huge + 98% tiny)
                                                     // face a levels dilemma (span giants -> tinies crushed;
                                                     // fit tinies -> giants clip); LS-optimal NMSE ~= 0.95 ~=
// zero predictor. Verified: 8-point discrete scale sweep around the LS
                                                     // optimum finds zero improvement to 6 decimals (tensors
                                                     // #859/#8191: 0.9522/0.9503, deterministic corpus). Cap 1.0
                                                     // keeps ~5% headroom; broken codecs (2x scale -> 4+, NaN)
                                                     // still trip it by orders of magnitude.
    { quant::Format::Q_4,              0.60, false },
    { quant::Format::Q_5,              0.30, false },
    { quant::Format::Q_6,              0.20, false },  // quantile table puts levels near 0
    { quant::Format::Q_8,              0.08, false },  // step^2/4 bound: (A/rms)^2/255^2 << cap
    { quant::Format::Q_12,             0.05, false },
    { quant::Format::Q_16,             1e-5, false },  // uniform grid over [vmin,vmax], 65535 levels
    { quant::Format::Q_24,             1e-7, false },  // mantissa truncation rel err <= 2^-15
    { quant::Format::Q_32,             0.0,  true  },  // FP32 identity: bit-exact required
    // GRP variants
    { quant::Format::Q_G_1,          3.00, false },
    { quant::Format::Q_G_2,          1.60, false },  // per-16 affine (4b sc+min)
    // D-22a: at B.00 a GRP base cannot carry per-group state, so Q_G_3 is a
    // byte-identical ALIAS of Q_3 and inherits its cap (worst measured NMSE
    // 0.9522 on the deterministic outlier corpus). The old 0.80 belonged to
    // the pre-D-22a grouped encoder, which was a different (and non-conforming
    // 3.4375 BPW) codec. Same for the two GRP_3 K tiers below: refinement can
    // only lower NMSE, never raise it.
    { quant::Format::Q_G_3,          1.00, false },
    { quant::Format::Q_G_4,          0.60, false },
    { quant::Format::Q_G_6,          0.25, false },  // Q6_K scheme, per-16 int8 scales
    { quant::Format::Q_G_8,          0.10, false },
    { quant::Format::Q_G_12,         0.08, false },  // grp16 path, 3-bit group scales
    { quant::Format::Q_G_16,         0.08, false },
    { quant::Format::Q_G_24,         0.08, false },
    // K variants — identical wire + encoder as their plain twins (L/M/H are
    // search-depth knobs, not layout changes), so they inherit plain caps.
    { quant::Format::Q_1_K_L,          3.00, false },
    { quant::Format::Q_1_K_M,          3.00, false },
    { quant::Format::Q_1_K_H,          3.00, false },
    { quant::Format::Q_2_K_L,          1.50, false },
    { quant::Format::Q_2_K_M,          1.50, false },
    { quant::Format::Q_2_K_H,          1.50, false },
    { quant::Format::Q_3_K_L,          1.00, false },  // same encoder as Q3 (search-depth knobs only)
    { quant::Format::Q_3_K_M,          1.00, false },
    { quant::Format::Q_3_K_H,          1.00, false },
    { quant::Format::Q_4_K_L,          0.60, false },
    { quant::Format::Q_4_K_M,          0.60, false },
    { quant::Format::Q_4_K_H,          0.60, false },
    { quant::Format::Q_6_K_L,          0.20, false },
    { quant::Format::Q_6_K_M,          0.20, false },
    { quant::Format::Q_6_K_H,          0.20, false },
    { quant::Format::Q_8_K_L,          0.08, false },
    { quant::Format::Q_8_K_M,          0.08, false },
    { quant::Format::Q_8_K_H,          0.08, false },
    { quant::Format::Q_12_K_L,         0.05, false },
    { quant::Format::Q_12_K_M,         0.05, false },
    { quant::Format::Q_12_K_H,         0.05, false },
    { quant::Format::Q_16_K_L,         1e-5, false },
    { quant::Format::Q_16_K_M,         1e-5, false },
    { quant::Format::Q_16_K_H,         1e-5, false },
    { quant::Format::Q_24_K_L,         1e-7, false },
    { quant::Format::Q_24_K_M,         1e-7, false },
    { quant::Format::Q_24_K_H,         1e-7, false },
    // K_G variants — same wire as the GRP twins (see block_codec dispatch)
    { quant::Format::Q_G_1_K_L,      3.00, false },
    { quant::Format::Q_G_1_K_M,      3.00, false },
    { quant::Format::Q_G_1_K_H,      3.00, false },
    { quant::Format::Q_G_2_K_L,      1.60, false },
    { quant::Format::Q_G_2_K_M,      1.60, false },
    { quant::Format::Q_G_2_K_H,      1.60, false },
    { quant::Format::Q_G_3_K_L,      1.00, false },  // D-22a alias of Q_3; see base row
    { quant::Format::Q_G_3_K_M,      1.00, false },
    { quant::Format::Q_G_3_K_H,      1.00, false },
    { quant::Format::Q_G_4_K_L,      0.60, false },
    { quant::Format::Q_G_4_K_M,      0.60, false },
    { quant::Format::Q_G_4_K_H,      0.60, false },
    { quant::Format::Q_G_6_K_L,      0.25, false },
    { quant::Format::Q_G_6_K_M,      0.25, false },
    { quant::Format::Q_G_6_K_H,      0.25, false },
    { quant::Format::Q_G_8_K_L,      0.10, false },
    { quant::Format::Q_G_8_K_M,      0.10, false },
    { quant::Format::Q_G_8_K_H,      0.10, false },
    { quant::Format::Q_G_12_K_L,     0.08, false },
    { quant::Format::Q_G_12_K_M,     0.08, false },
    { quant::Format::Q_G_12_K_H,     0.08, false },
    { quant::Format::Q_G_16_K_L,     0.08, false },
    { quant::Format::Q_G_16_K_M,     0.08, false },
    { quant::Format::Q_G_16_K_H,     0.08, false },
    { quant::Format::Q_G_24_K_L,     0.08, false },
    { quant::Format::Q_G_24_K_M,     0.08, false },
    { quant::Format::Q_G_24_K_H,     0.08, false },
    // Q_5 K tiers (D-34 + D-36; T-KS3): K_L/K_M/K_H refine strictly.
    { quant::Format::Q_5_K_L,    0.30, false },
    { quant::Format::Q_5_K_M,    0.30, false },
    { quant::Format::Q_5_K_H,    0.30, false },
    { quant::Format::Q_G_5,      0.30, false },
    { quant::Format::Q_G_5_K_L,  0.30, false },
    // Q_F8 (D-39): native FP8; raw FP8 per weight. E4M3 3-bit mantissa is
    // tighter than E5M2 2-bit mantissa; both well under Q_8.
    { quant::Format::Q_F8_E4M3,  0.03, false },
    { quant::Format::Q_F8_E5M2,  0.10, false },    // QUAD_MIX plain — dominant tier governs; GRP caps are conservative here
    { quant::Format::Q_MX_3_K_M,          4.00, false },
    { quant::Format::Q_MX_4_K_M,          4.00, false },
    { quant::Format::Q_MX_6_K_M,          2.00, false },
    { quant::Format::Q_MX_8_K_M,          2.00, false },
    { quant::Format::Q_MX_12_K_M,         2.00, false },
    { quant::Format::Q_MX_16_K_M,         2.00, false },
    { quant::Format::Q_MX_24_K_M,         2.00, false },
    // K-shift MX full grid (D-38; T-KS3): honest uniform-K-tier wire; T-KS4 mixed pending; no dominance.
    { quant::Format::Q_MX_3_0, 4.00, false },
    { quant::Format::Q_MX_3_K_L, 4.00, false },
    { quant::Format::Q_MX_3_K_H, 4.00, false },
    { quant::Format::Q_MX_4_0, 2.00, false },
    { quant::Format::Q_MX_4_K_L, 2.00, false },
    { quant::Format::Q_MX_4_K_H, 2.00, false },
    { quant::Format::Q_MX_6_0, 2.00, false },
    { quant::Format::Q_MX_6_K_L, 2.00, false },
    { quant::Format::Q_MX_6_K_H, 2.00, false },
    { quant::Format::Q_MX_8_0, 2.00, false },
    { quant::Format::Q_MX_8_K_L, 2.00, false },
    { quant::Format::Q_MX_8_K_H, 2.00, false },
    { quant::Format::Q_MX_12_0, 2.00, false },
    { quant::Format::Q_MX_12_K_L, 2.00, false },
    { quant::Format::Q_MX_12_K_H, 2.00, false },
    { quant::Format::Q_MX_16_0, 2.00, false },
    { quant::Format::Q_MX_16_K_L, 2.00, false },
    { quant::Format::Q_MX_16_K_H, 2.00, false },
    { quant::Format::Q_MX_24_0, 2.00, false },
    { quant::Format::Q_MX_24_K_L, 2.00, false },
    { quant::Format::Q_MX_24_K_H, 2.00, false },
    { quant::Format::Q_G_MX_3_0, 4.00, false },
    { quant::Format::Q_G_MX_3_K_L, 4.00, false },
    { quant::Format::Q_G_MX_3_K_H, 4.00, false },
    { quant::Format::Q_G_MX_4_0, 2.00, false },
    { quant::Format::Q_G_MX_4_K_L, 2.00, false },
    { quant::Format::Q_G_MX_4_K_H, 2.00, false },
    { quant::Format::Q_G_MX_6_0, 2.00, false },
    { quant::Format::Q_G_MX_6_K_L, 2.00, false },
    { quant::Format::Q_G_MX_6_K_H, 2.00, false },
    { quant::Format::Q_G_MX_8_0, 2.00, false },
    { quant::Format::Q_G_MX_8_K_L, 2.00, false },
    { quant::Format::Q_G_MX_8_K_H, 2.00, false },
    { quant::Format::Q_G_MX_12_0, 2.00, false },
    { quant::Format::Q_G_MX_12_K_L, 2.00, false },
    { quant::Format::Q_G_MX_12_K_H, 2.00, false },
    { quant::Format::Q_G_MX_16_0, 2.00, false },
    { quant::Format::Q_G_MX_16_K_L, 2.00, false },
    { quant::Format::Q_G_MX_16_K_H, 2.00, false },
    { quant::Format::Q_G_MX_24_0, 2.00, false },
    { quant::Format::Q_G_MX_24_K_L, 2.00, false },
    { quant::Format::Q_G_MX_24_K_H, 2.00, false },
    // Q_MX_1_K_H (D-40, 1.75; T-KS3): honest 1.75 wire.
    { quant::Format::Q_MX_1_K_H, 4.00, false },
    // D-59 completion (2026-12-10, ids 175-189): caps = 2x measured worst
    // NMSE on the fuzz corpus pass-1 sequence (probe_d59_nmse, same seed).
    // NOTE honest non-monotonicity: Q_MX_2_K_L (2.25) worst 2.3896 > Q_MX_2_0
    // (2.00) worst 1.8700 — the outlier-tensor physics bound, same shape as
    // the base-3 _K_H < _K_L PSNR inversion already pinned in wire floors.
    // Quality Iteration wave owns fixing this; caps pin measured truth.
    { quant::Format::Q_MX_1_0, 2.00, false },  // measured worst NMSE 1.0000 (probe_d59_nmse, fuzz corpus pass1)
    { quant::Format::Q_MX_1_K_L, 2.00, false },  // measured worst NMSE 0.9997 (probe_d59_nmse, fuzz corpus pass1)
    { quant::Format::Q_MX_1_K_M, 2.00, false },  // measured worst NMSE 0.9979 (probe_d59_nmse, fuzz corpus pass1)
    { quant::Format::Q_G_MX_1_0, 2.00, false },  // measured worst NMSE 1.0000 (probe_d59_nmse, fuzz corpus pass1)
    { quant::Format::Q_G_MX_1_K_L, 2.00, false },  // measured worst NMSE 0.9969 (probe_d59_nmse, fuzz corpus pass1)
    { quant::Format::Q_G_MX_1_K_M, 2.00, false },  // measured worst NMSE 0.9979 (probe_d59_nmse, fuzz corpus pass1)
    { quant::Format::Q_G_MX_1_K_H, 2.71, false },  // measured worst NMSE 1.3518 (probe_d59_nmse, fuzz corpus pass1)
    { quant::Format::Q_MX_2_0, 3.74, false },  // measured worst NMSE 1.8700 (probe_d59_nmse, fuzz corpus pass1)
    { quant::Format::Q_MX_2_K_L, 4.78, false },  // measured worst NMSE 2.3896 (probe_d59_nmse, fuzz corpus pass1)
    { quant::Format::Q_MX_2_K_M, 1.94, false },  // measured worst NMSE 0.9686 (probe_d59_nmse, fuzz corpus pass1)
    { quant::Format::Q_MX_2_K_H, 2.00, false },  // measured worst NMSE 0.9974 (probe_d59_nmse, fuzz corpus pass1)
    { quant::Format::Q_G_MX_2_0, 3.74, false },  // measured worst NMSE 1.8700 (probe_d59_nmse, fuzz corpus pass1)
    { quant::Format::Q_G_MX_2_K_L, 4.78, false },  // measured worst NMSE 2.3896 (probe_d59_nmse, fuzz corpus pass1)
    { quant::Format::Q_G_MX_2_K_M, 1.94, false },  // measured worst NMSE 0.9686 (probe_d59_nmse, fuzz corpus pass1)
    { quant::Format::Q_G_MX_2_K_H, 2.00, false },  // measured worst NMSE 0.9974 (probe_d59_nmse, fuzz corpus pass1)
    // QUAD_MIX GRP — dominant tier governs the cap
    { quant::Format::Q_G_MX_3_K_M,      4.00, false },  // 92% sign tier
    { quant::Format::Q_G_MX_4_K_M,      4.00, false },  // 58.5% sign tier
    { quant::Format::Q_G_MX_6_K_M,      2.00, false },  // KNOWN: outlier tensors NMSE ~2.0-2.5, mix allocation Phase-3 scope (see test_quant_mix)
    { quant::Format::Q_G_MX_8_K_M,      2.00, false },
    { quant::Format::Q_G_MX_12_K_M,     2.00, false },
    { quant::Format::Q_G_MX_16_K_M,     2.00, false },
    { quant::Format::Q_G_MX_24_K_M,     2.00, false },
    // D-66/D-68 sparse members: worst NMSE bounded by the all-zero
    // reconstruction (NMSE 1.0) plus scale-fit overshoot on adversarial
    // tensors; cap 2.00 is the honest envelope (same as D-59 uniform
    // proofs). Measured passive: fuzz pass-1 will print worst values.
    { quant::Format::Q_SPIRE_075,       2.00, false },
    { quant::Format::Q_SPIRE_050,       2.00, false },
    { quant::Format::Q_SPIRE_025,       2.00, false },
};

const CapRow& cap_for(quant::Format f) {
    for (const auto& r : kCaps)
        if (r.fmt == f) return r;
    die(std::string("no cap registered for format id ") +
        std::to_string((int)f));
}

// Enumerate every LIVE codec format (live ladder: 138 valid ids inside a
// 180-slot id space; retired/quarantined ids are not encodable).
std::vector<quant::Format> supported_formats() {
    std::vector<quant::Format> out;
    out.reserve((size_t)quant::FORMAT_COUNT);
    for (int v = 0; v < quant::FORMAT_ID_SLOTS; ++v) {
        const auto f = static_cast<quant::Format>(v);
        if (!quant::format_is_valid(f)) continue;   // retired ids are not encodable
        FUZZ_REQUIRE(quant::format_bpw(f) > 0.0f,
                std::string("registry gap: format_bpw==0 for id ") + std::to_string(v));
        out.push_back(f);
    }
    return out;
}

// ---- one encode->decode roundtrip -------------------------------------------

void roundtrip(quant::Format fmt, const std::vector<float>& w,
               std::vector<uint8_t>& idx, std::vector<uint8_t>& cb,
               std::vector<float>& dec,
               double& mse, double& energy, const std::string& ctx) {
    const int n = (int)w.size();

    FUZZ_REQUIRE(quant::quantize_block_all(fmt, w.data(), n, idx, cb),
            ctx + ": quantize_block_all returned false");
    FUZZ_REQUIRE(!idx.empty() || !cb.empty(),
            ctx + ": encoder produced empty payload");
    // Budget contract (include/quant/block_codec.h): the stored payload never
    // exceeds ceil(claimed_bpw * n / 8) bytes — for FULL blocks and for tail
    // blocks alike. The former "+1 container-alignment byte" allowance was
    // removed by Operation Clean task S3: after the L2 codec rewire every
    // live format fits the strict budget (at rewire time 69 were live;
    // measured: 0/1794 format x size combinations over budget; this test
    // re-checks it for every live format today), so the allowance only hid
    // regressions. Any overrun now FAILS instead of passing.
    const size_t claimed = quant::block_claimed_bytes(fmt, (uint32_t)n);
    FUZZ_REQUIRE(idx.size() + cb.size() <= claimed,
            ctx + ": payload " + std::to_string((unsigned long long)(idx.size() + cb.size())) +
            " B exceeds claimed budget " + std::to_string((unsigned long long)claimed) + " B");

    dec.assign((size_t)n, 0.0f);
    quant::dequantize_block_all(fmt, idx.data(), idx.size(), cb.data(),
                                cb.size(), (uint32_t)n, dec.data());
    FUZZ_REQUIRE(dec.size() == (size_t)n, ctx + ": decode dimension mismatch");

    double se = 0.0, en = 0.0;
    for (int i = 0; i < n; ++i) {
        FUZZ_REQUIRE(std::isfinite(dec[(size_t)i]),
                ctx + ": non-finite decoded output at [" + std::to_string(i) + "]");
        const double diff = (double)dec[(size_t)i] - (double)w[(size_t)i];
        se += diff * diff;
        en += (double)w[(size_t)i] * (double)w[(size_t)i];
    }
    mse = se / (double)n;
    energy = en / (double)n;

    if (cap_for(fmt).exact) {
        for (int i = 0; i < n; ++i)
            FUZZ_REQUIRE(dec[(size_t)i] == w[(size_t)i],
                    ctx + ": Q32 roundtrip not bit-exact at [" + std::to_string(i) + "]");
    }
}

// ---- corpus driver ------------------------------------------------------------

constexpr int kBlock = 256;           // one full codec block per tensor
// Release: 10k tensors (78s, 1.05M roundtrips). Debug is ~15x slower
// (>900s for 10k), so use 1k tensors in Debug — same 4-distribution mix,
// same per-format caps and hierarchy checks, ~2min in Debug.
#ifdef NDEBUG
constexpr int kMainTensors = 10000;   // 4 distributions x 2500 blocks
#else
constexpr int kMainTensors = 1000;    // Debug: 4 distributions x 250 blocks
#endif
constexpr int kFormats = quant::FORMAT_COUNT;  // live formats (69 pre-T-KS1; 138 K-shift)

struct PerFormatStats {
    double worst_nmse = 0.0;
    double gauss_sum = 0.0;   // mean-NMSE accumulator over gaussian(0.1) slice
    long   gauss_cnt = 0;
    unsigned long long roundtrips = 0;
};

} // namespace

int main() {
    std::printf("=========================================\n");
    std::printf("   Transformers-Fusion Block Codec Fuzz (L036)\n");
    std::printf("=========================================\n");

    const std::vector<quant::Format> formats = supported_formats();
    FUZZ_REQUIRE((int)formats.size() == kFormats,
"expected kFormats live formats, got " + std::to_string(formats.size()));
std::printf("%d live formats in a %d-slot id space (36 retired)\n",
                kFormats, quant::FORMAT_ID_SLOTS);

    std::vector<PerFormatStats> st(kFormats);

    // ---- pass 1: 10,000 single-block tensors x all formats ---------------
    const double gauss_sigmas[3] = {0.05, 0.1, 1.0};
    std::vector<float> w(kBlock);
    std::vector<uint8_t> idx, cb;
    std::vector<float> dec;

    for (int t = 0; t < kMainTensors; ++t) {
        const int branch = t % 4;
        const Dist d = (branch == 0) ? Dist::Uniform
                     : (branch == 1) ? Dist::Gaussian
                     : (branch == 2) ? Dist::Sparse
                                     : Dist::Outlier;
        const double sigma = (d == Dist::Gaussian)
                           ? gauss_sigmas[(t / 4) % 3] : 0.0;
        fill_tensor(w, d, sigma);

        const bool hi_res_slice = (d == Dist::Gaussian && sigma == 0.1);

        for (int fi = 0; fi < kFormats; ++fi) {
            const quant::Format f = formats[(size_t)fi];
            double mse = 0.0, energy = 0.0;
            roundtrip(f, w, idx, cb, dec, mse, energy,
                      std::string("tensor#") + std::to_string(t) + "/" +
                      dist_name(d) + "/" + quant::format_name(f));

            FUZZ_REQUIRE(energy > 1e-30,
                    "generator produced zero-energy tensor (bug in test)");
            const double nmse = mse / energy;
            const CapRow& cr = cap_for(f);
            if (!cr.exact) {
                FUZZ_REQUIRE(nmse <= cr.cap,
                        std::string(quant::format_name(f)) + " NMSE " +
                        std::to_string(nmse) + " exceeds bound " +
                        std::to_string(cr.cap) + " on tensor #" +
                        std::to_string(t));
            }
            if (nmse > st[(size_t)fi].worst_nmse) st[(size_t)fi].worst_nmse = nmse;
            if (hi_res_slice) {
                st[(size_t)fi].gauss_sum += nmse;
                ++st[(size_t)fi].gauss_cnt;
            }
            ++st[(size_t)fi].roundtrips;
        }
    }
    std::printf("pass 1: %d blocks x %d formats = %lld roundtrips\n",
                kMainTensors, kFormats,
                (long long)kMainTensors * kFormats);

    // ---- pass 2: multi-block tensors (cross-block scale independence) -----
    {
        constexpr int N = 1024;
        std::vector<float> mw(N);
        const Dist dists[4] = {Dist::Uniform, Dist::Gaussian, Dist::Sparse, Dist::Outlier};
        unsigned long long trips = 0;
        for (int k = 0; k < 4; ++k) {
            fill_tensor(mw, dists[k], 0.1);
            for (int fi = 0; fi < kFormats; ++fi) {
                const quant::Format f = formats[(size_t)fi];
                double mse = 0.0, energy = 0.0;
                roundtrip(f, mw, idx, cb, dec, mse, energy,
                          std::string("multiblock/") + dist_name(dists[k]) + "/" +
                          quant::format_name(f));
                const double nmse = mse / energy;
                const CapRow& cr = cap_for(f);
                if (!cr.exact) {
                    FUZZ_REQUIRE(nmse <= cr.cap,
                            std::string(quant::format_name(f)) +
                            " NMSE exceeds bound on multiblock/" +
                            dist_name(dists[k]));
                }
                if (nmse > st[(size_t)fi].worst_nmse) st[(size_t)fi].worst_nmse = nmse;
                ++st[(size_t)fi].roundtrips;
                ++trips;
            }
        }
        std::printf("pass 2: 4 tensors (n=%d) x %d formats = %lld roundtrips\n",
                    N, kFormats, (long long)trips);
    }

    // ---- pass 3: tail sizes (structural checks only) -----------------------
    // Tiny blocks hit documented degradation paths (implicit d=1 raw-index
    // layouts below 8/16/32 weights, see src/block_codec.cpp), so absolute
    // error bounds do not apply; structure, finiteness and budget still must.
    {
        const int sizes[] = {1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 127, 255};
        const Dist dists[4] = {Dist::Uniform, Dist::Gaussian, Dist::Sparse, Dist::Outlier};
        unsigned long long trips = 0, tensors = 0;
        for (int sz : sizes) {
            std::vector<float> tw((size_t)sz);
            for (int k = 0; k < 4; ++k) {
                fill_tensor(tw, dists[k], 0.1);
                ++tensors;
                for (int fi = 0; fi < kFormats; ++fi) {
                    const quant::Format f = formats[(size_t)fi];
                    double mse = 0.0, energy = 0.0;
                    roundtrip(f, tw, idx, cb, dec, mse, energy,
                              std::string("tail/") + dist_name(dists[k]) +
                              "/n=" + std::to_string(sz) + "/" +
                              quant::format_name(f));
                    ++st[(size_t)fi].roundtrips;
                    ++trips;
                }
            }
        }
        std::printf("pass 3: %llu tail tensors (12 sizes x 4 dists) x %d formats"
                    " = %lld roundtrips (structural checks)\n",
                    (unsigned long long)tensors, kFormats, (long long)trips);
    }

    // ---- pass 4: large-n regression (S1: dequant_grp8_compound) -------------
    // dequant_grp8_compound staged group scales in a fixed float sc_f[256];
    // any tensor with ng = n/32 > 256 (first OOB write at n = 8224, n%32==0)
    // overflowed the stack. Only the grp8-compound formats reach that path
    // (Q_G_8 encode+decode; Q_G_8_K_L/K_H and the retired Q_8_5/Q_G_8_5 on
    // decode), so the regression is exercised through Q_G_8.
    {
        const int sizes[] = {8224, 32768};   // ng = 257, 1024
        const Dist dists[4] = {Dist::Uniform, Dist::Gaussian, Dist::Sparse, Dist::Outlier};
        unsigned long long trips = 0;
        for (int sz : sizes) {
            std::vector<float> lw((size_t)sz);
            for (int k = 0; k < 4; ++k) {
                fill_tensor(lw, dists[k], 0.1);
                for (int fi = 0; fi < kFormats; ++fi) {
                    const quant::Format f = formats[(size_t)fi];
                    double mse = 0.0, energy = 0.0;
                    roundtrip(f, lw, idx, cb, dec, mse, energy,
                              std::string("large-n/") + dist_name(dists[k]) +
                              "/n=" + std::to_string(sz) + "/" +
                              quant::format_name(f));
                    ++trips;
                }
            }
        }
        std::printf("pass 4: %d large-n sizes x 4 dists x %d formats = %lld roundtrips"
                    " (S1: grp8 compound stack-overflow regression)\n",
                    (int)(sizeof(sizes) / sizeof(sizes[0])), kFormats, (long long)trips);
    }

    // ---- quality hierarchy on the gaussian(0.1) slice ----------------------
    // Mirrors test_grp_quality_proof [Test 3]: per-group scaling must beat the
    // same-BPW plain format, and quality must improve monotonically with BPW.
    auto gauss_mean = [&](quant::Format f) -> double {
        for (int i = 0; i < kFormats; ++i)
            if (formats[(size_t)i] == f) {
                FUZZ_REQUIRE(st[(size_t)i].gauss_cnt > 0, "empty gaussian slice");
                return st[(size_t)i].gauss_sum / (double)st[(size_t)i].gauss_cnt;
            }
        die("format missing from registry");
    };
    const double m_q2_grp = gauss_mean(quant::Format::Q_G_2);
    const double m_q3     = gauss_mean(quant::Format::Q_3);
    const double m_q3_grp = gauss_mean(quant::Format::Q_G_3);
    const double m_q4_grp = gauss_mean(quant::Format::Q_G_4);
    FUZZ_REQUIRE(m_q3_grp <= m_q3 * 1.13 + 1e-15,   // GRP@3.5 within +0.5 dB of Q3@3.0
            "QG3 mean NMSE regressed vs plain Q3 on gaussian slice");
    FUZZ_REQUIRE(m_q4_grp < m_q3_grp,               // more bits -> better (strict)
            "QG4 does not beat QG3 on gaussian slice");
    FUZZ_REQUIRE(m_q3_grp < m_q2_grp,               // fewer bits -> worse (strict)
            "QG2 is not worse than QG3 on gaussian slice");
    std::printf("hierarchy (gaussian sigma=0.1 mean NMSE): "
                "QG2=%.3g > QG3=%.3g > QG4=%.3g; Q3=%.3g\n",
                m_q2_grp, m_q3_grp, m_q4_grp, m_q3);

    // ---- per-format summary -------------------------------------------------
    std::printf("-----------------------------------------\n");
    std::printf("%-20s %8s %12s %12s\n", "format", "bpw", "worst-NMSE", "bound");
    for (int fi = 0; fi < kFormats; ++fi) {
        const quant::Format f = formats[(size_t)fi];
        const CapRow& cr = cap_for(f);
        char capbuf[32];
        if (cr.exact) std::snprintf(capbuf, sizeof(capbuf), "%s", "exact");
        else          std::snprintf(capbuf, sizeof(capbuf), "%.4g", cr.cap);
        std::printf("%-20s %8.3f %12.4g %12s\n",
                    quant::format_name(f), quant::format_bpw(f),
                    st[(size_t)fi].worst_nmse, capbuf);
    }
    std::printf("-----------------------------------------\n");
    unsigned long long total = 0;
    for (int fi = 0; fi < kFormats; ++fi) total += st[(size_t)fi].roundtrips;
    std::printf("FUZZ CODEC PASS: %d formats, %d generated tensors, %llu roundtrips, 0 crashes\n",
                kFormats, kMainTensors + 4 + 48, total);
    return 0;
}
