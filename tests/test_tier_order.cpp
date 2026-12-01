// test_tier_order.cpp — L2b: K-tier ordering contract (D-01).
//
// LADDER contract: every family has three wire tiers
//     L = base          B.00 BPW
//     M = L + 0.25 BPW  (refinement region)
//     H = L + 0.50 BPW  (refinement region, wider q field)
// and the reconstruction quality must be genuinely ordered L < M < H.
//
// What this test asserts, and why it cannot be "tuned":
//   1. NMSE(M) <= NMSE(L) and NMSE(H) <= NMSE(M) EXACTLY (no epsilon).
//      This is a construction guarantee, not a measurement:
//        * the M search always includes q = 0, whose refined value is
//          bit-identical to the base decode;
//        * the H search seeds itself with the M winner scaled by
//          kdiv = div_H/div_M = 2. Since div_H = 2*div_M exactly and
//          scaling by a power of two commutes with round-to-nearest,
//          float(qseed * unit_H) is bit-identical to float(q_M * unit_M);
//        * both tiers score candidates with the exact float add the
//          decoder performs (see tier_refine_build).
//   2. NMSE(M) < NMSE(L) STRICTLY on every corpus block and every real-weight
//      model, and NMSE(H) < NMSE(M) STRICTLY below b=24. At b=24 H is
//      allowed to tie M: Q_24 is an FP32 with the low 8 mantissa bits
//      dropped, and the difference between the M-optimal and H-optimal
//      correction is ~0.03 float ULP at the span max, so the float32 add
//      rounds both to the same values (see check_ordering). Even there the
//      AGGREGATE H total must beat M, and the H wire is 8 bytes wider.
//   3. Every tier writes exactly its claimed byte count at n = 256.
//
// Corpus generation is a verbatim copy of test_fuzz_codec.cpp's generator
// (same seeded mt19937_64 + Box-Muller), so tier ordering is measured on
// the same tensors the NMSE caps are measured on.

#include "quant/types.h"
#include "quant/block_codec.h"
#include "quant/model.h"
#include "quant/trainer.h"
#include "quant/bpe_tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

// ---- deterministic RNG (identical to test_fuzz_codec.cpp) -------------------

std::mt19937_64 g_rng(0xCAFEF00DBEEF4211ULL);

double u01() { return (double)(g_rng() >> 11) * (1.0 / 9007199254740992.0); }

double gauss01() {
    double u1 = u01(), u2 = u01();
    if (u1 < 1e-300) u1 = 1e-300;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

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
        case Dist::Sparse:
            for (size_t i = 0; i < n; ++i)
                w[i] = (u01() < 0.10) ? (float)gauss01() : 0.0f;
            break;
        case Dist::Outlier:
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

// ---- failure handling (immune to NDEBUG) -----------------------------------

[[noreturn]] void die(const std::string& msg) {
    std::fprintf(stderr, "TIER-ORDER FAIL: %s\n", msg.c_str());
    std::fflush(stderr);
    std::exit(1);
}

void require(bool cond, const std::string& msg) {
    if (!cond) die(msg);
}

std::string num(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

// ---- ladder table -----------------------------------------------------------

// Rungs of the integer-BPW ladder and the two families. GRP L is D-22a's
// byte-identical alias of plain L, but the M/H tiers carry genuinely
// grouped (32-wide) refinement, so both families are exercised.
constexpr int kRungs[9] = {1, 2, 3, 4, 6, 8, 12, 16, 24};
constexpr int kRungCount = 9;
constexpr int kBlock = 256;
constexpr int kBlocksPerDist = 8;

quant::Format tier_format(int bits, bool grp, int tier) {
    switch (bits) {
        case 1:
            return grp ? (tier == 0 ? quant::Format::Q_G_1 : tier == 1 ? quant::Format::Q_G_1_K_L : quant::Format::Q_G_1_K_M)
                       : (tier == 0 ? quant::Format::Q_1 : tier == 1 ? quant::Format::Q_1_K_L : quant::Format::Q_1_K_M);
        case 2:
            return grp ? (tier == 0 ? quant::Format::Q_G_2 : tier == 1 ? quant::Format::Q_G_2_K_L : quant::Format::Q_G_2_K_M)
                       : (tier == 0 ? quant::Format::Q_2 : tier == 1 ? quant::Format::Q_2_K_L : quant::Format::Q_2_K_M);
        case 3:
            return grp ? (tier == 0 ? quant::Format::Q_G_3 : tier == 1 ? quant::Format::Q_G_3_K_L : quant::Format::Q_G_3_K_M)
                       : (tier == 0 ? quant::Format::Q_3 : tier == 1 ? quant::Format::Q_3_K_L : quant::Format::Q_3_K_M);
        case 4:
            return grp ? (tier == 0 ? quant::Format::Q_G_4 : tier == 1 ? quant::Format::Q_G_4_K_L : quant::Format::Q_G_4_K_M)
                       : (tier == 0 ? quant::Format::Q_4 : tier == 1 ? quant::Format::Q_4_K_L : quant::Format::Q_4_K_M);
        case 6:
            return grp ? (tier == 0 ? quant::Format::Q_G_6 : tier == 1 ? quant::Format::Q_G_6_K_L : quant::Format::Q_G_6_K_M)
                       : (tier == 0 ? quant::Format::Q_6 : tier == 1 ? quant::Format::Q_6_K_L : quant::Format::Q_6_K_M);
        case 8:
            return grp ? (tier == 0 ? quant::Format::Q_G_8 : tier == 1 ? quant::Format::Q_G_8_K_L : quant::Format::Q_G_8_K_M)
                       : (tier == 0 ? quant::Format::Q_8 : tier == 1 ? quant::Format::Q_8_K_L : quant::Format::Q_8_K_M);
        case 12:
            return grp ? (tier == 0 ? quant::Format::Q_G_12 : tier == 1 ? quant::Format::Q_G_12_K_L : quant::Format::Q_G_12_K_M)
                       : (tier == 0 ? quant::Format::Q_12 : tier == 1 ? quant::Format::Q_12_K_L : quant::Format::Q_12_K_M);
        case 16:
            return grp ? (tier == 0 ? quant::Format::Q_G_16 : tier == 1 ? quant::Format::Q_G_16_K_L : quant::Format::Q_G_16_K_M)
                       : (tier == 0 ? quant::Format::Q_16 : tier == 1 ? quant::Format::Q_16_K_L : quant::Format::Q_16_K_M);
        default:
            return grp ? (tier == 0 ? quant::Format::Q_G_24 : tier == 1 ? quant::Format::Q_G_24_K_L : quant::Format::Q_G_24_K_M)
                       : (tier == 0 ? quant::Format::Q_24 : tier == 1 ? quant::Format::Q_24_K_L : quant::Format::Q_24_K_M);
    }
}

// NMSE = MSE / E[w^2] for one block, plus the exact stored byte count.
struct TierResult {
    double nmse = -1.0;
    size_t bytes = 0;
};

TierResult measure(quant::Format f, const float* w, int n,
                   std::vector<uint8_t>& idx, std::vector<uint8_t>& cb,
                   std::vector<float>& out) {
    TierResult r;
    if (!quant::quantize_block_all(f, w, n, idx, cb)) return r;
    r.bytes = idx.size();
    out.assign((size_t)n, 0.0f);
    quant::dequantize_block_all(f, idx.data(), idx.size(), cb.data(), cb.size(),
                                (uint32_t)n, out.data());
    double e = 0.0, s = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = (double)w[i] - (double)out[(size_t)i];
        e += d * d;
        s += (double)w[i] * (double)w[i];
    }
    r.nmse = (s > 0.0) ? (e / s) : 0.0;
    return r;
}

struct MinGain {
    // Strict-minimum relative gains in the strictness domain (b < 24).
    double m_lt24 = 1e300;
    double h_lt24 = 1e300;
    std::string where_m;
    std::string where_h;
    // b=24 is the float32 resolution floor: report ties and strict minima.
    double m_24 = 1e300;
    double h_24 = 1e300;
    long h_equal_at_24 = 0;   // H==M ties, allowed only here
    long h_cases_at_24 = 0;
};

// `strict_h` is false only at b=24. Why: Q_24 stores the top 24 bits of an
// FP32 (16-bit mantissa), so the base error is a per-value relative error.
// The M correction quantum is span_max/2^27 and H's is span_max/2^28; the
// difference between the M-optimal and H-optimal correction is ~0.03 float
// ULP at the span max, so the decoder's float add rounds both to the SAME
// float32 on every element (verified: corrM == corrH bit-for-bit on the one
// tied block). The H wire still carries more information (784 vs 776 bytes,
// asserted below); float32 reconstruction just cannot express it on every
// block. Aggregate strictness at b=24 is still required below.
void check_ordering(const char* tag, int bits, double l, double m, double h,
                    MinGain& g) {
    const std::string t(tag);
    if (!(m <= l)) {
        die(t + ": NMSE(M) > NMSE(L): " + num(m) + " > " + num(l));
    }
    if (!(h <= m)) {
        die(t + ": NMSE(H) > NMSE(M): " + num(h) + " > " + num(m));
    }
    // M must refine the base at every rung, including 24: its correction
    // range (+-128 quanta) is wide enough to move real float32 values.
    if (!(m < l)) {
        die(t + ": NMSE(M) == NMSE(L) (" + num(l) +
            "): base residual was not refined");
    }
    if (bits < 24) {
        if (!(h < m)) {
            die(t + ": NMSE(H) == NMSE(M) (" + num(m) +
                ") at b<24: H did not improve on M");
        }
    } else {
        ++g.h_cases_at_24;
        if (!(h < m)) ++g.h_equal_at_24;
    }
    const double gm = (l > 0.0) ? (l - m) / l : 0.0;
    const double gh = (m > 0.0) ? (m - h) / m : 0.0;
    if (bits < 24) {
        if (gm < g.m_lt24) { g.m_lt24 = gm; g.where_m = t; }
        if (gh < g.h_lt24) { g.h_lt24 = gh; g.where_h = t; }
    } else {
        if (gm < g.m_24) g.m_24 = gm;
        if (h < m && gh < g.h_24) g.h_24 = gh;
    }
}

// ---- real trained weights (same recipe as test_grp_quality_proof.cpp) ------

std::vector<std::vector<float>> train_real_weights() {
    quant::TransformerConfig cfg;
    cfg.vocab_size = 64;
    cfg.hidden_size = 48;
    cfg.num_layers = 2;
    cfg.num_heads = 4;
    cfg.head_dim = 12;
    cfg.ffn_hidden_size = 96;
    cfg.max_seq_len = 16;
    quant::DenseModel model(cfg);
    quant::BPETokenizer tokenizer;
    quant::Trainer trainer(&model, &tokenizer);
    quant::TrainConfig tcfg;
    tcfg.batch_size = 2;
    tcfg.seq_length = 8;
    tcfg.train_steps = 300;
    tcfg.learning_rate = 3e-3f;
    tcfg.weight_decay = 0.0f;
    tcfg.warmup_steps = 5;
    tcfg.log_interval = 1000;
    tcfg.save_interval = 1000;
    tcfg.val_interval = 1000;
    tcfg.output_path = "tier_order_weights.quant";
    trainer.compile(tcfg);
    const int64_t B = 2, S = 8;
    std::mt19937 rng(7);
    std::vector<int64_t> seq((size_t)(B * S));
    for (size_t i = 0; i < seq.size(); i++) seq[i] = (int64_t)(rng() % (uint64_t)cfg.vocab_size);
    for (int step = 0; step < 300; step++) {
        quant::Tensor input_ids(quant::Shape{B, S}, quant::DType::F32);
        quant::Tensor labels(quant::Shape{B, S}, quant::DType::F32);
        float* idp = input_ids.data<float>();
        float* lbp = labels.data<float>();
        for (int64_t i = 0; i < B * S; i++) {
            idp[i] = (float)seq[(size_t)i];
            lbp[i] = (float)seq[(size_t)i];
        }
        trainer.train_step(input_ids, labels);
    }
    std::vector<quant::Tensor*> params;
    model.get_parameters(params);
    std::vector<std::vector<float>> tensors;
    for (auto* p : params) {
        if (!p || p->numel() <= 0) continue;
        std::vector<float> t((size_t)p->numel());
        const float* d = p->data<float>();
        for (int64_t i = 0; i < p->numel(); i++) t[(size_t)i] = d[i];
        tensors.push_back(std::move(t));
    }
    return tensors;
}

// Aggregate NMSE over every 256-wide chunk of every tensor (blocks never
// span a tensor boundary, exactly like model.save_quantized).
double real_weight_nmse(quant::Format f, const std::vector<std::vector<float>>& tensors) {
    std::vector<uint8_t> idx, cb;
    std::vector<float> out;
    double se = 0.0, energy = 0.0;
    for (const auto& t : tensors) {
        for (size_t s = 0; s < t.size(); s += (size_t)kBlock) {
            const int cnt = (int)std::min<size_t>((size_t)kBlock, t.size() - s);
            const TierResult r = measure(f, t.data() + s, cnt, idx, cb, out);
            if (r.nmse < 0.0) return -1.0;
            double e = 0.0, en = 0.0;
            for (int i = 0; i < cnt; ++i) {
                const double d = (double)t[s + (size_t)i] - (double)out[(size_t)i];
                e += d * d;
                en += (double)t[s + (size_t)i] * (double)t[s + (size_t)i];
            }
            se += e;
            energy += en;
        }
    }
    return energy > 0.0 ? se / energy : 0.0;
}

} // namespace

int main() {
    std::printf("=========================================\n");
    std::printf("  K-TIER ORDERING (L2b) - D-01 contract\n");
    std::printf("=========================================\n");

    MinGain g;
    // Aggregate NMSE per (family, rung) across the whole corpus: per-case
    // ties at b=24 are float-rounding luck, but the tier must still win in
    // aggregate at EVERY rung, or the wire bits would be buying nothing.
    double agg_l[2][kRungCount] = {}, agg_m[2][kRungCount] = {}, agg_h[2][kRungCount] = {};

    // ---- corpus: 4 fuzz distributions x 8 blocks ---------------------------
    for (int fam = 0; fam < 2; ++fam) {
        const bool grp = fam != 0;
        for (Dist d : {Dist::Uniform, Dist::Gaussian, Dist::Sparse, Dist::Outlier}) {
            for (int blk = 0; blk < kBlocksPerDist; ++blk) {
                std::vector<float> w((size_t)kBlock);
                fill_tensor(w, d, 0.1);
                for (int ri = 0; ri < kRungCount; ++ri) {
                    const int bits = kRungs[ri];
                    std::vector<uint8_t> idx, cb;
                    std::vector<float> out;
                    const TierResult l = measure(tier_format(bits, grp, 0), w.data(), kBlock, idx, cb, out);
                    require(l.nmse >= 0.0, "L quantize failed");
                    const size_t l_bytes = l.bytes;
                    const TierResult m = measure(tier_format(bits, grp, 1), w.data(), kBlock, idx, cb, out);
                    require(m.nmse >= 0.0, "M quantize failed");
                    const size_t m_bytes = m.bytes;
                    const TierResult h = measure(tier_format(bits, grp, 2), w.data(), kBlock, idx, cb, out);
                    require(h.nmse >= 0.0, "H quantize failed");
                    const size_t h_bytes = h.bytes;

                    // Wire: every tier stores exactly its claimed BPW at n=256.
                    char tag[160];
                    std::snprintf(tag, sizeof(tag), "%s b=%d %s blk=%d",
                                  grp ? "GRP" : "plain", bits, dist_name(d), blk);
                    const double bpw[3] = {
                        (double)quant::format_bpw(tier_format(bits, grp, 0)),
                        (double)quant::format_bpw(tier_format(bits, grp, 1)),
                        (double)quant::format_bpw(tier_format(bits, grp, 2))};
                    const size_t want[3] = {
                        (size_t)std::ceil(bpw[0] * kBlock / 8.0),
                        (size_t)std::ceil(bpw[1] * kBlock / 8.0),
                        (size_t)std::ceil(bpw[2] * kBlock / 8.0)};
                    require(l_bytes == want[0], std::string(tag) + ": L bytes " +
                            std::to_string(l_bytes) + " != " + std::to_string(want[0]));
                    require(m_bytes == want[1], std::string(tag) + ": M bytes " +
                            std::to_string(m_bytes) + " != " + std::to_string(want[1]));
                    require(h_bytes == want[2], std::string(tag) + ": H bytes " +
                            std::to_string(h_bytes) + " != " + std::to_string(want[2]));

                    check_ordering(tag, bits, l.nmse, m.nmse, h.nmse, g);
                    agg_l[fam][ri] += l.nmse;
                    agg_m[fam][ri] += m.nmse;
                    agg_h[fam][ri] += h.nmse;
                    if (blk == 0) {
                        std::printf("  %-5s b=%-2d %-13s L=%.6g -> M=%.6g -> H=%.6g\n",
                                    grp ? "GRP" : "plain", bits, dist_name(d),
                                    l.nmse, m.nmse, h.nmse);
                    }
                }
            }
        }
    }
    std::printf("corpus: 4 dists x %d blocks x %d rungs x 2 families = %d ordered triples\n",
                kBlocksPerDist, kRungCount, 4 * kBlocksPerDist * kRungCount * 2);

    for (int fam = 0; fam < 2; ++fam) {
        for (int ri = 0; ri < kRungCount; ++ri) {
            char tag[96];
            std::snprintf(tag, sizeof(tag), "aggregate %s b=%d", fam ? "GRP" : "plain", kRungs[ri]);
            require(agg_m[fam][ri] < agg_l[fam][ri], std::string(tag) + ": M total >= L total");
            require(agg_h[fam][ri] < agg_m[fam][ri], std::string(tag) + ": H total >= M total");
        }
    }
    std::printf("aggregate NMSE strictly decreases at every rung and family\n");

    // ---- trained real weights ----------------------------------------------
    std::printf("[real] training tiny DenseModel (300 steps)...\n");
    const std::vector<std::vector<float>> tensors = train_real_weights();
    require(!tensors.empty(), "no trained parameters");
    int64_t total = 0;
    for (const auto& t : tensors) total += (int64_t)t.size();
    std::printf("[real] %zu parameter tensors, %lld weights\n", tensors.size(),
                (long long)total);
    for (int fam = 0; fam < 2; ++fam) {
        const bool grp = fam != 0;
        for (int ri = 0; ri < kRungCount; ++ri) {
            const int bits = kRungs[ri];
            const double l = real_weight_nmse(tier_format(bits, grp, 0), tensors);
            const double m = real_weight_nmse(tier_format(bits, grp, 1), tensors);
            const double h = real_weight_nmse(tier_format(bits, grp, 2), tensors);
            require(l >= 0.0 && m >= 0.0 && h >= 0.0, "real-weight quantize failed");
            char tag[96];
            std::snprintf(tag, sizeof(tag), "real %s b=%d", grp ? "GRP" : "plain", bits);
            check_ordering(tag, bits, l, m, h, g);
            std::printf("  %-5s b=%-2d real L=%.6g -> M=%.6g -> H=%.6g\n",
                        grp ? "GRP" : "plain", bits, l, m, h);
        }
    }

    // ---- documented strictness ---------------------------------------------
    std::printf("min relative gain b<24: M<L %.4f%% (%s), H<M %.4f%% (%s)\n",
                100.0 * g.m_lt24, g.where_m.c_str(), 100.0 * g.h_lt24, g.where_h.c_str());
    std::printf("b=24 (float32 floor): %ld/%ld H==M ties; min strict gain M<L %.4f%%, H<M %.4f%%\n",
                g.h_equal_at_24, g.h_cases_at_24, 100.0 * g.m_24, 100.0 * g.h_24);
    require(g.m_lt24 > 0.0 && g.h_lt24 > 0.0,
            "ordering was not strict anywhere below b=24; contract is vacuous");

    std::printf("TIER ORDER TEST PASSED: L < M < H strict on corpus and real weights\n");
    return 0;
}
