// test_research_modules.cpp — EXPERIMENTAL research-slice proof.
//
// Covers the five standalone research prototypes (all labelled EXPERIMENTAL
// in their headers): sparse-outlier channel (D-44 shape), codebook merger
// (DRAFT §16.2), EIN unit subset (T7.1), MoR toy routing, NCM level
// machinery. Every check here proves behaviour the headers claim; nothing
// asserts quality numbers from papers (those stay paper-only).

#include "quant/research_codebook_merger.h"
#include "quant/research_ein.h"
#include "quant/research_mor.h"
#include "quant/research_ncm.h"
#include "quant/research_outlier.h"
#include "quant/types.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

[[noreturn]] void die(const std::string & m) {
    std::fprintf(stderr, "RESEARCH-MODULES FAIL: %s\n", m.c_str());
    std::fflush(stderr);
    std::exit(1);
}
void req(bool c, const std::string & m) {
    if (!c)
        die(m);
}

double mse_of(const std::vector<float> & a, const std::vector<float> & b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = a[i] - b[i];
        s += d * d;
    }
    return s / (double) a.size();
}

std::vector<float> gauss(int n, float sd, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, sd);
    std::vector<float> v((size_t) n);
    for (auto & x : v)
        x = nd(rng);
    return v;
}

// ---------------- sparse-outlier channel ----------------
void test_outlier() {
    // Outlier-heavy block: 250 tiny + 6 huge. The channel must beat plain
    // 4-bit at a comparable-or-lower byte cost, and the true cost (header +
    // bitmap + residuals) must be what eff_bpw reports.
    std::vector<float> w = gauss(256, 0.05f, 7);
    const int big_idx[6] = { 3, 41, 97, 150, 201, 250 };
    for (int i : big_idx)
        w[(size_t) i] = (i % 2 == 0) ? 8.0f : -8.0f;

    auto plain = quant::research::plain4_encode(w.data(), 256);
    std::vector<float> pout(256);
    quant::research::plain4_decode(plain.bytes.data(), plain.bytes.size(), 256, pout.data());
    double plain_mse = mse_of(w, pout);

    auto enc = quant::research::outlier_encode(w.data(), 256);
    std::vector<float> out(256);
    quant::research::outlier_decode(enc.bytes.data(), enc.bytes.size(), 256, out.data());
    double omse = mse_of(w, out);

    std::printf("[outlier] plain mse=%.6g eff_bpw=%.3f bytes=%zu | outlier mse=%.6g eff_bpw=%.3f K=%d bytes=%zu\n",
                plain_mse, plain.eff_bpw, plain.bytes.size(), omse, enc.eff_bpw, enc.outliers, enc.bytes.size());
    req(omse < plain_mse, "outlier channel must beat plain4 MSE on outlier block");
    req(std::fabs(omse - enc.mse) < 1e-9, "reported outlier MSE must match decode MSE");
    req(enc.outliers >= 1, "outlier block must select K>=1 outliers");
    req(enc.eff_bpw == (double) enc.bytes.size() * 8.0 / 256.0, "eff_bpw must price all bytes");

    // Clean Gaussian block: channel may select K=0 and must never be worse
    // than plain at its own (higher) cost — MSE must not regress vs plain
    // decode at the SAME scale fit (residuals only ever repair).
    std::vector<float> g = gauss(256, 1.0f, 11);
    auto p2 = quant::research::plain4_encode(g.data(), 256);
    std::vector<float> po2(256);
    quant::research::plain4_decode(p2.bytes.data(), p2.bytes.size(), 256, po2.data());
    auto e2 = quant::research::outlier_encode(g.data(), 256);
    std::vector<float> oo2(256);
    quant::research::outlier_decode(e2.bytes.data(), e2.bytes.size(), 256, oo2.data());
    double m1 = mse_of(g, po2), m2 = mse_of(g, oo2);
    std::printf("[outlier-clean] plain mse=%.6g (%.3f bpw) | outlier mse=%.6g (%.3f bpw) K=%d\n", m1, p2.eff_bpw, m2,
                e2.eff_bpw, e2.outliers);
    req(m2 <= m1 + 1e-12, "outlier decode must never regress MSE vs plain");

    // Loud failures: truncated payload and n mismatch throw, never zeros.
    bool threw = false;
    try {
        quant::research::outlier_decode(enc.bytes.data(), 5, 256, out.data());
    } catch (const quant::Error &) {
        threw = true;
    }
    req(threw, "truncated outlier payload must throw");
    threw = false;
    try {
        quant::research::outlier_decode(enc.bytes.data(), enc.bytes.size(), 128, out.data());
    } catch (const quant::Error &) {
        threw = true;
    }
    req(threw, "n mismatch must throw");
    threw = false;
    try {
        (void) quant::research::outlier_encode(nullptr, 0);
    } catch (const quant::Error &) {
        threw = true;
    }
    req(threw, "empty encode must throw");
    std::printf("[outlier] PASS\n");
}

// ---------------- codebook merger ----------------
void test_merger() {
    using namespace quant::research;
    std::vector<float> w = gauss(128, 1.0f, 21);

    auto bin = merger_encode(w.data(), 128, MergerAlphabet::Binary01);
    auto sgn = merger_encode(w.data(), 128, MergerAlphabet::SignedPM);
    auto ter = merger_encode(w.data(), 128, MergerAlphabet::Ternary);
    std::printf("[merger] binary mse=%.6g | signed mse=%.6g | ternary mse=%.6g (all %.3f bpw)\n", bin.mse, sgn.mse,
                ter.mse, ter.eff_bpw);
    // Same header, three alphabets: ternary must not lose to binary on
    // zero-centred data (it has a strictly richer grid at same scale fit
    // freedom), and signed must not lose to binary either.
    req(ter.mse <= bin.mse + 1e-12, "ternary must not lose to binary on centred data");
    req(sgn.mse <= bin.mse + 1e-12, "signed must not lose to binary on centred data");

    // Round-trip + header parse: alphabet/scale/n survive the header.
    for (auto * enc : { &bin, &sgn, &ter }) {
        MergerHeader h = merger_parse_header(enc->payload.data(), enc->payload.size());
        req(h.n == 128, "merger header n must round-trip");
        req(h.alphabet == enc->header.alphabet, "merger header alphabet must round-trip");
        req(h.scale == enc->header.scale, "merger header scale must round-trip");
        std::vector<float> out(128);
        uint32_t n_out = 0;
        merger_decode(enc->payload.data(), enc->payload.size(), out.data(), &n_out);
        req(n_out == 128, "merger decode n_out");
        double m = mse_of(w, out);
        // Float inputs: decoded-MSE accumulation in float vs encoder double
        // accumulation can differ ~1e-7; 1e-6 is the honest bound here.
        req(std::fabs(m - enc->mse) < 1e-6, "merger reported MSE must match decode");
    }
    // All-zero block: scale fit must stay finite (1.0 fallback), decode 0.
    std::vector<float> z(16, 0.0f);
    auto ze = merger_encode(z.data(), 16, MergerAlphabet::Ternary);
    std::vector<float> zo(16, 9.0f);
    merger_decode(ze.payload.data(), ze.payload.size(), zo.data(), nullptr);
    for (float v : zo)
        req(v == 0.0f, "all-zero block must decode exactly 0");
    // Loud failures.
    bool threw = false;
    try {
        merger_decode(bin.payload.data(), 4, nullptr, nullptr);
    } catch (const quant::Error &) {
        threw = true;
    }
    req(threw, "short merger header must throw");
    threw = false;
    std::vector<float> bad = { std::numeric_limits<float>::quiet_NaN(), 1.0f };
    try {
        (void) merger_encode(bad.data(), 2, MergerAlphabet::Ternary);
    } catch (const quant::Error &) {
        threw = true;
    }
    req(threw, "non-finite merger input must throw");
    std::printf("[merger] PASS\n");
}

// ---------------- EIN subset ----------------
void test_ein() {
    using namespace quant::research;
    EinConfig cfg;
    cfg.n_units = 6;
    cfg.n_inputs = 4;
    cfg.threshold = 0.5f;
    cfg.decay = 0.9f;
    cfg.lr = 0.1f;
    EinUnits e(cfg);
    std::vector<float> x = { 1.0f, -0.5f, 0.25f, 2.0f };
    std::vector<float> act(6, 0.0f);
    float pred0 = e.step(x.data(), 1.0f, act.data());
    // Dead zone: no activation may be non-zero while drive<threshold is not
    // directly observable; observable contract: activations are tanh-bounded.
    for (float a : act)
        req(std::fabs(a) <= 1.0f, "EIN activations must be tanh-bounded");
    req(e.last_rpe() == 1.0f - pred0, "RPE must equal reward - prediction");
    req(e.active_count() >= 0 && e.active_count() <= 6, "active count range");
    float imp_after = 0.0f;
    for (int u = 0; u < 6; ++u)
        imp_after += e.importance(u);
    req(imp_after > 0.0f, "importance must grow on active units");

    // Zero input from a fresh layer: drive == bias == 0 < threshold => all
    // silent (dead zone), prediction 0, RPE == reward.
    EinUnits e0(cfg);
    std::vector<float> zx(4, 0.0f), za(6, 7.0f);
    float zp = e0.step(zx.data(), 2.0f, za.data());
    for (float a : za)
        req(a == 0.0f, "below-threshold drive must be exactly silent");
    req(zp == 0.0f && e0.last_rpe() == 2.0f, "silent layer prediction/RPE");

    // Importance-gated plasticity: find a unit active on x, season it with
    // 30 controlled +1-RPE steps, then compare the normalised gate
    // |dW| / |rpe*act*x_j| at identical RPE=+1. High importance must gate
    // the update DOWN (ds_w = lr*rpe*act*x/(1+importance) by construction;
    // this proves the implemented rule, not just the formula's intent).
    int astar = -1;
    {
        EinUnits probe(cfg);
        std::vector<float> pa(6, 0.0f);
        (void) probe.step(x.data(), 0.0f, pa.data());
        for (int u = 0; u < 6; ++u)
            if (pa[(size_t) u] != 0.0f) {
                astar = u;
                break;
            }
    }
    req(astar >= 0, "probe input must activate at least one unit");
    EinUnits fresh(cfg), seasoned(cfg);
    for (int s = 0; s < 30; ++s) {
        EinUnits peep = seasoned;                  // read prediction w/o mutating
        float p = peep.step(x.data(), 0.0f);       // pre-update prediction
        (void) seasoned.step(x.data(), p + 1.0f);  // exactly +1 RPE each step
    }
    auto gate_of = [&](EinUnits & m) {
        EinUnits peep = m;
        std::vector<float> pa(6, 0.0f);
        float p = peep.step(x.data(), 0.0f, pa.data());
        float before = m.weight(astar, 0);
        float pred = m.step(x.data(), p + 1.0f);  // identical state => RPE == +1
        float rpe = std::fabs((p + 1.0f) - pred);
        float dw = std::fabs(m.weight(astar, 0) - before);
        float denom = rpe * std::fabs(pa[(size_t) astar]) * std::fabs(x[0]);
        return denom > 0.0f ? dw / denom : 0.0f;
    };
    float gf = gate_of(fresh);
    float gs = gate_of(seasoned);
    std::printf("[ein] unit=%d fresh gate=%.6g seasoned gate=%.6g (importance %.3g vs %.3g)\n", astar, gf, gs,
                fresh.importance(astar), seasoned.importance(astar));
    req(seasoned.importance(astar) > fresh.importance(astar), "seasoned unit must carry more importance");
    req(gf > 0.0f && gs > 0.0f, "plasticity gate must be positive (weights move)");
    req(gs < gf, "importance must gate plasticity (seasoned gate < fresh gate)");

    // Toy associative learning: reward = +1 for pattern A, -1 for negation.
    // Prediction error must shrink vs step 1 (learning, not noise). Lower
    // threshold here (0.1) so units actually fire on A/B (with 0.5 only one
    // unit barely activates and learning crawls — probed, honest).
    EinConfig lcfg = cfg;
    lcfg.threshold = 0.1f;
    EinUnits learn(lcfg);
    std::vector<float> A = { 1.0f, 1.0f, -1.0f, 0.5f };
    std::vector<float> B = { -1.0f, -1.0f, 1.0f, -0.5f };
    float first_err = 0.0f;
    for (int s = 0; s < 200; ++s) {
        bool isA = (s % 2 == 0);
        float p = learn.step(isA ? A.data() : B.data(), isA ? 1.0f : -1.0f);
        if (s < 2)
            first_err += std::fabs((isA ? 1.0f : -1.0f) - p);
    }
    float tail_err = 0.0f;
    for (int s = 0; s < 20; ++s) {
        bool isA = (s % 2 == 0);
        float p = learn.step(isA ? A.data() : B.data(), isA ? 1.0f : -1.0f);
        tail_err += std::fabs((isA ? 1.0f : -1.0f) - p);
    }
    tail_err /= 20.0f;
    first_err /= 2.0f;
    std::printf("[ein-learn] first |rpe| avg=%.4f tail=%.4f\n", first_err, tail_err);
    req(tail_err < first_err, "RPE must shrink with local plastic learning");

    bool threw = false;
    try {
        EinConfig bad = cfg;
        bad.decay = 1.5f;
        EinUnits b(bad);
        (void) b;
    } catch (const quant::Error &) {
        threw = true;
    }
    req(threw, "decay outside (0,1) must throw");
    std::printf("[ein] PASS\n");
}

// ---------------- MoR toy ----------------
void test_mor() {
    using namespace quant::research;
    MorConfig cfg;
    cfg.dim = 8;
    cfg.max_depth = 4;
    MorBlock block(cfg);
    std::mt19937_64 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<std::vector<float>> toks(32, std::vector<float>(8));
    for (auto & t : toks)
        for (float & v : t)
            v = nd(rng);

    auto uni = mor_run_uniform(block, toks);
    req(uni.block_applications == 32 * 4, "uniform must apply block T*N_r times");
    req(uni.mean_depth == 4.0 && uni.dead_token_ratio == 0.0, "uniform exit stats");

    // Expert-choice with zero thetas: scores all 0.5, percentile keeps
    // (N_r-1)/N_r, (N_r-2)/N_r, ... -> applications strictly fewer, exit
    // distribution sums to 1, no token exits at depth 0.
    std::vector<std::vector<float>> th_e(3, std::vector<float>(8, 0.0f));
    auto exp_r = mor_run_expert(block, toks, th_e);
    double dist_sum = 0.0;
    for (double v : exp_r.exit_distribution)
        dist_sum += v;
    std::printf("[mor] expert apps=%lld (uniform %lld) mean_depth=%.3f dead=%.3f dist=[%.2f %.2f %.2f %.2f]\n",
                (long long) exp_r.block_applications, (long long) uni.block_applications, exp_r.mean_depth,
                exp_r.dead_token_ratio, exp_r.exit_distribution[0], exp_r.exit_distribution[1],
                exp_r.exit_distribution[2], exp_r.exit_distribution[3]);
    req(exp_r.block_applications < uni.block_applications, "routed must apply block fewer times");
    req(std::fabs(dist_sum - 1.0) < 1e-9, "exit distribution must sum to 1");
    for (int d : exp_r.exit_depth)
        req(d >= 1 && d <= 4, "exit depths in [1,N_r]");
    // Capacity sequence: with N_r=4, apps = T*(1 + 18/24... ) exactly:
    // step1: 32, keep 24; step2: 24, keep 16; step3: 16, keep 8; step4: 8.
    req(exp_r.block_applications == 32 + 24 + 16 + 8, "expert capacity sequence apps");

    // Token-choice: depths in range, distribution sums to 1, apps == sum(depths).
    std::vector<std::vector<float>> th_t(4, std::vector<float>(8, 0.0f));
    for (int d = 0; d < 4; ++d) {
        th_t[(size_t) d][0] = (d == 2) ? 5.0f : 0.0f;
    }
    auto tok_r = mor_run_token(block, toks, th_t);
    int64_t dsum = 0;
    for (int d : tok_r.exit_depth)
        dsum += d;
    req(tok_r.block_applications == dsum, "token-choice apps must equal sum of depths");
    // Depth-3 row wins iff sigmoid(5*h0) > 0.5 iff h0 > 0 (probed: tokens
    // split between depth 1 and 3, none at 2/4). Dead ratio must equal the
    // depth-1 fraction exactly.
    req(std::fabs(tok_r.dead_token_ratio - tok_r.exit_distribution[0]) < 1e-9,
        "token-choice dead ratio must equal depth-1 fraction");
    req(tok_r.exit_distribution[1] == 0.0 && tok_r.exit_distribution[3] == 0.0,
        "token-choice depths must be only {1,3} for this theta");
    req(tok_r.exit_distribution[0] > 0.0 && tok_r.exit_distribution[2] > 0.0,
        "token-choice must split tokens across depths");

    bool threw = false;
    try {
        (void) mor_run_expert(block, toks, th_t);
    }  // 4 rows, need 3
    catch (const quant::Error &) {
        threw = true;
    }
    req(threw, "expert theta rows must be N_r-1");
    std::printf("[mor] PASS\n");
}

// ---------------- NCM level machinery ----------------
void test_ncm() {
    using namespace quant::research;
    for (auto sched : { NcmSchedule::Linear, NcmSchedule::Quadratic, NcmSchedule::Sqrt, NcmSchedule::Logarithmic,
                        NcmSchedule::Exponential, NcmSchedule::Cosine }) {
        auto lens = ncm_level_lengths(sched, 8, 128);
        int sum = 0;
        for (int v : lens) {
            sum += v;
            req(v >= 1, "level lengths >= 1");
        }
        req(sum == 128, "level lengths must sum to L_total exactly");
        req(lens.front() <= lens.back(), "lengths non-decreasing overall");
    }
    // Loss weights: alpha=0 -> equal; alpha=1.5 concentrates on coarse.
    std::vector<int> lens = ncm_level_lengths(NcmSchedule::Linear, 8, 128);
    auto w0 = ncm_level_weights(lens, 0.0);
    for (double v : w0)
        req(std::fabs(v - 1.0 / 8.0) < 1e-12, "alpha=0 must be equal-level");
    auto w15 = ncm_level_weights(lens, 1.5);
    double s15 = 0.0;
    for (double v : w15)
        s15 += v;
    req(std::fabs(s15 - 1.0) < 1e-12, "weights must normalise");
    req(w15.front() > w15.back(), "alpha=1.5 must weight coarse levels more");

    // Corruption: p_max=1,p_min=0 with K=2 -> first level fully replaced,
    // second untouched; deterministic under the same seed.
    std::vector<int> codes(16, 0);
    for (int i = 0; i < 16; ++i)
        codes[(size_t) i] = i % 4;
    std::vector<int> lens2 = { 8, 8 };
    auto c1 = codes;
    int ncorr = ncm_apply_corruption(c1, lens2, 4, 1.0, 0.0, 42);
    req(ncorr == 8, "p=1 level must corrupt every code in level 0 only");
    for (int i = 8; i < 16; ++i)
        req(c1[(size_t) i] == codes[(size_t) i], "p=0 level untouched");
    auto c2 = codes;
    (void) ncm_apply_corruption(c2, lens2, 4, 1.0, 0.0, 42);
    req(c1 == c2, "corruption must be deterministic per seed");
    req(ncm_block_diagonal_allows(2, 2) && !ncm_block_diagonal_allows(2, 3), "block-diagonal predicate");

    // Residual VQ tokenizer: prefix reconstructions improve monotonically.
    const int dim = 6, nvec = 120;
    std::mt19937_64 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> data((size_t) nvec * dim);
    for (auto & v : data)
        v = nd(rng);
    NcmTokenizer tok(dim, 16, 4, 777);
    bool threw = false;
    try {
        (void) tok.encode(data.data());
    } catch (const quant::Error &) {
        threw = true;
    }
    req(threw, "encode before fit must throw loudly");
    tok.fit(data.data(), nvec, 8);
    double prev = std::numeric_limits<double>::max();
    for (int k = 1; k <= 4; ++k) {
        double tot = 0.0;
        for (int i = 0; i < nvec; ++i) {
            auto code = tok.encode(&data[(size_t) i * dim]);
            std::vector<float> rec((size_t) dim);
            tok.decode_prefix(code, k, rec.data());
            for (int j = 0; j < dim; ++j) {
                double d = data[(size_t) i * dim + j] - rec[(size_t) j];
                tot += d * d;
            }
        }
        double mse = tot / ((double) nvec * dim);
        std::printf("[ncm] prefix k=%d mse=%.6f\n", k, mse);
        req(mse <= prev + 1e-9, "residual prefix MSE must be non-increasing in k");
        prev = mse;
    }
    threw = false;
    try {
        ncm_generate_unimplemented();
    } catch (const quant::Error & e) {
        threw = std::string(e.what()).find("NOT IMPLEMENTED") != std::string::npos;
    }
    req(threw, "generation must fail loudly by name");
    std::printf("[ncm] PASS\n");
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        std::fprintf(stderr, "[main] start outlier\n");
        test_outlier();
        std::fprintf(stderr, "[main] start merger\n");
        test_merger();
        std::fprintf(stderr, "[main] start eain\n");
        test_ein();
        std::fprintf(stderr, "[main] start mor\n");
        test_mor();
        std::fprintf(stderr, "[main] start ncm\n");
        test_ncm();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
        return 2;
    } catch (...) {
        std::fprintf(stderr, "UNCAUGHT UNKNOWN EXCEPTION\n");
        return 3;
    }
    std::printf("RESEARCH-MODULES ALL PASS\n");
    return 0;
}
