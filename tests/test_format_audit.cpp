// test_format_audit.cpp — BPW ironclad probe (audit 2026-08-26; strengthened
// 2026-12-08 for Operation Clean E2c/C-2).
//
// Runs every encodable (non-quarantined) wire format through the canonical
// block codec on several sizes and input distributions and checks the ONE
// hard contract:
//
//   BPW IRONCLAD:
//     * full blocks (n % 32 == 0): |actual - claimed| <= 1e-4, i.e. the name
//       and the wire agree EXACTLY (G-5: no ruler-rename tricks).
//     * tails: actual <= claimed + one byte (8/n BPW). A tail that cannot
//       carry a group header degrades to a documented smaller layout, so an
//       overrun is a failure while a smaller payload is legal.
//   Every decode must stay finite (no NaN/Inf from a malformed payload).
//
// Quality is REPORTED as PSNR but deliberately not gated here: per-format
// NMSE floors live in test_fuzz_codec's kCaps table (single source of truth).
// The D-61 quality-iteration floor is a planned wave; this audit must not
// invent a second, looser quality ruler.
#include "quant/types.h"
#include "quant/block_codec.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace quant;

namespace {

struct Dist {
    const char* name;
    int kind;  // 0 gauss1.0, 1 gauss0.1, 2 uniform, 3 sparse/outlier
};

void fill(std::vector<float>& w, int kind, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> n1(0.0f, 1.0f);
    std::normal_distribution<float> n01(0.0f, 0.1f);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (size_t i = 0; i < w.size(); ++i) {
        switch (kind) {
            case 0: w[i] = n1(rng); break;
            case 1: w[i] = n01(rng); break;
            case 2: w[i] = u(rng); break;
            default:
                // 85% zeros + occasional large outlier: the sparse regime the
                // grouped formats must survive without a budget overrun.
                w[i] = (rng() % 100 < 85) ? 0.0f : n1(rng) * 3.0f;
                break;
        }
    }
}

}  // namespace

int main() {
    // N=256 remains the reference row printed in full; the other sizes exist
    // to catch tail/alignment regressions (E2c: the old audit only ran N=256).
    const int sizes[] = {8, 31, 33, 255, 256, 1024};
    const Dist dists[] = {
        {"gauss(1.0)", 0}, {"gauss(0.1)", 1}, {"uniform", 2}, {"sparse", 3},
    };

    int violations = 0;
    int nonfinite = 0;

    // Sigma-0.1 spot check (matches bench dataset scale) for the Q8 class.
    {
        std::mt19937 r2(42);
        std::normal_distribution<float> s01(0.0f, 0.1f);
        constexpr int N = 256;
        std::vector<float> w2(N);
        for (auto& v : w2) v = s01(r2);
        double s2 = 0.0;
        for (float v : w2) s2 += double(v) * v;
        for (Format f : {Format::Q_8, Format::Q_G_8}) {
            std::vector<uint8_t> idx, cb;
            if (!quantize_block_all(f, w2.data(), N, idx, cb)) continue;
            std::vector<float> out(N, 0.0f);
            dequantize_block_all(f, idx.data(), idx.size(), cb.data(), cb.size(), N, out.data());
            double e = 0.0;
            for (int i = 0; i < N; ++i) { const double d = double(w2[i]) - out[(size_t)i]; e += d * d; }
            const double psnr = e > 0 ? 10.0 * std::log10(s2 / e) : 999.0;
            std::printf("[sigma0.1] %-10s bytes=%zu PSNR=%.2f dB\n",
                        format_name(f), idx.size() + cb.size(), psnr);
        }
    }

    std::printf("%-16s %9s %9s %8s %8s  %s\n",
                "format", "claimBPW", "actual", "PSNR", "bytes", "verdict");

    for (int sz : sizes) {
        std::vector<float> w((size_t)sz);
        for (const auto& dist : dists) {
            fill(w, dist.kind, (unsigned)(sz * 131 + dist.kind * 17 + 20261208));
            double sumsq = 0.0;
            for (float v : w) sumsq += double(v) * v;
            const double signal = sumsq > 0 ? sumsq : 1.0;

            for (int id = 0; id < FORMAT_ID_SLOTS; ++id) {
                const Format f = static_cast<Format>(id);
                if (!format_is_valid(f)) continue;   // retired ids are not encodable
                std::vector<uint8_t> idx, cb;
                if (!quantize_block_all(f, w.data(), sz, idx, cb)) continue;
                std::vector<float> out((size_t)sz, 0.0f);
                dequantize_block_all(f, idx.data(), idx.size(), cb.data(), cb.size(), sz, out.data());

                bool finite = true;
                double err = 0.0;
                for (int i = 0; i < sz; ++i) {
                    if (!std::isfinite(out[(size_t)i])) finite = false;
                    const double d = double(w[(size_t)i]) - out[(size_t)i];
                    err += d * d;
                }
                if (!finite) {
                    ++nonfinite;
                    std::printf("NONFINITE decode: size=%d dist=%s format=%s\n",
                                sz, dist.name, format_name(f));
                }

                const float claim = format_bpw(f);
                const double actual = double(idx.size() + cb.size()) * 8.0 / double(sz);
                const double tol = (sz % 32 == 0) ? 1e-4 : 8.0 / double(sz);
                // Singles must hit their name EXACTLY (G-5). Mix ids (MX /
                // any *_MIX_*) carry a HARD CAP instead: the allocator spends
                // only where bytes buy quality, so underspend is legal and an
                // overrun is not. Quarantined or not, the cap is the contract.
                const std::string fname = format_name(f);
                const bool is_cap_mix =
                    fname.find("MX") != std::string::npos ||
                    fname.find("MIX") != std::string::npos;
                const bool ok = is_cap_mix
                    ? actual <= double(claim) + tol
                    : ((sz % 32 == 0)
                          ? std::fabs(actual - double(claim)) <= tol
                          : actual <= double(claim) + tol);
                if (!ok) {
                    ++violations;
                    std::printf("BPW-VIOLATION size=%d dist=%s %-16s claim=%.4f actual=%.4f\n",
                                sz, dist.name, format_name(f), claim, actual);
                }

                if (sz == 256 && dist.kind == 0) {
                    const double psnr = (err > 0.0) ? 10.0 * std::log10(signal / err) : 999.0;
                    std::printf("%-16s %9.4f %9.4f %8.2f %8zu  %s\n",
                                format_name(f), claim, actual, psnr, idx.size() + cb.size(),
                                ok ? "ok" : "BPW-VIOLATION");
                }
            }
            std::printf("[audit] size=%d dist=%s checked\n", sz, dist.name);
        }
    }

    std::printf("\nBPW violations: %d\n", violations);
    std::printf("Non-finite decodes: %d\n", nonfinite);
    return (violations > 0 || nonfinite > 0) ? 1 : 0;
}
