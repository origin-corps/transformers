// T-KS5 staircheck (D-41 Staircase Contract) — math + honesty core.
//
// NOTHING here fabricates PPL or zero-shot. Real-PPL WikiText-2 + real
// weights are NOT available in this test; PASS cases use explicitly SYNTHETIC
// paired samples purely to pin the math. Honest no-data is pinned too.
//
// No test weakening; no real-weights dominance claim (D-42 separate).

#include "quant/staircheck.h"
#include "quant/test.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace quant;
using quant::test::TestRunner;

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    auto& T = TestRunner::instance();
    T.suite("staircheck D-41 (T-KS5)");

    // ---- honest no-data: never claimed without real measured data ----------
    {
        StaircasePair p; p.adjacent = true; p.has_measured = false;
        StaircaseVerdict v = staircheck_pair(p);
        TEST_CHECK(v.status == StaircaseStatus::NO_DATA, "no measured data => NO_DATA");
        TEST_CHECK(v.status != StaircaseStatus::PASS, "never PASS without data");
        StaircaseVerdict m = staircheck_mixed_vs_uniform(p);
        TEST_CHECK(m.status == StaircaseStatus::NO_DATA, "mixed no-data honest");
    }

    // ---- adjacent scope ----------------------------------------------------
    {
        StaircasePair p; p.has_measured = true; p.adjacent = false;
        p.ppl_a = 10.0; p.ppl_b = 8.0;
        p.paired_a.assign(64, 1.0); p.paired_b.assign(64, 0.5); p.paired_is_lower_better = true;
        TEST_CHECK(staircheck_pair(p).status == StaircaseStatus::NOT_VERIFIED, "non-adjacent rejected");
    }

    // ---- SYNTHETIC paired sample pins math (NOT real PPL) -------------------
    {
        // clearly-better b on lower-better per-sample scores + >=0.5% PPL
        StaircasePair p;
        p.has_measured = true; p.adjacent = true; p.paired_is_lower_better = true;
        p.ppl_a = 10.0; p.ppl_b = 9.0;            // 10% rel improvement
        p.zero_shot_a = 0.5; p.zero_shot_b = 0.55;
        const int N = 256;
        p.paired_a.assign(N, 1.00); p.paired_b.assign(N, 0.80);  // synthetic
        StaircaseVerdict v = staircheck_pair(p);
        TEST_CHECK(v.rel_ppl_ok, ">=0.5% relative PPL improvement");
        TEST_CHECK(v.paired_sig_95, "paired-bootstrap 95% significant (synthetic)");
        TEST_CHECK(v.status == StaircaseStatus::PASS, "PASS only when adjacent+95%+0.5%");
    }

    // ---- below 0.5% => not verified (no fabrication) ------------------------
    {
        StaircasePair p; p.has_measured=true; p.adjacent=true; p.paired_is_lower_better=true;
        p.ppl_a=10.0; p.ppl_b=9.99;               // 0.1% < 0.5%
        p.paired_a.assign(128,1.0); p.paired_b.assign(128,0.999);
        TEST_CHECK(staircheck_pair(p).status == StaircaseStatus::NOT_VERIFIED, "<0.5% rel PPL => NOT_VERIFIED");
    }

    // ---- paired-bootstrap raw API ------------------------------------------
    {
        std::vector<double> a(200, 1.0), b(200, 1.1);   // synthetic
        PairedBootstrapResult r = paired_bootstrap_95(a, b, 2000, 42);
        TEST_CHECK(r.n == 200 && r.boot == 2000, "n + boot recorded");
        TEST_CHECK(r.ci95_lo <= r.mean_diff && r.mean_diff <= r.ci95_hi + 1e-9, "CI brackets mean");
        PairedBootstrapResult empty = paired_bootstrap_95({}, {}, 100, 1);
        TEST_CHECK(empty.n == 0 && !empty.significant_95, "empty => no fabrication");
    }

    // ---- mixed >= uniform at same BPW (D-41) --------------------------------
    {
        StaircasePair p; p.has_measured=true; p.bpw_a=4.0; p.bpw_b=4.0;
        p.ppl_a=9.0; p.ppl_b=8.5;                 // mixed not worse
        TEST_CHECK(staircheck_mixed_vs_uniform(p).status == StaircaseStatus::PASS, "mixed>=uniform PASS");
        p.ppl_b=9.5;
        TEST_CHECK(staircheck_mixed_vs_uniform(p).status == StaircaseStatus::NOT_VERIFIED, "mixed worse => NOT_VERIFIED");
    }

    // ---- content-hash cache: dirty node + adjacent neighbors ---------------
    {
        StaircheckCache cache;
        for (int i = 0; i < 4; ++i) {
            StaircheckNode n; n.id = i; n.name = "n" + std::to_string(i);
            n.content_hash = staircheck_content_hash(&i, sizeof(i), "node");
            n.neighbors = (i == 0) ? std::vector<int>{1} : (i == 3 ? std::vector<int>{2} : std::vector<int>{i-1, i+1});
            n.dirty = false; cache.upsert(n);
        }
        TEST_CHECK(cache.is_verified(0), "clean+hashed => verified");
        // content change invalidates node + neighbors; stale never claimed
        std::string newhash = staircheck_content_hash("changed", 7, "node");
        bool changed = cache.set_content_hash(0, newhash);
        TEST_CHECK(changed, "content hash change detected");
        auto dirty = cache.dirty_nodes();
        bool has0=false,has1=false; for(int d:dirty){ if(d==0)has0=true; if(d==1)has1=true; }
        TEST_CHECK(has0 && has1, "node + adjacent neighbor dirtied");
        TEST_CHECK(!cache.is_verified(0), "dirty node not claimed verified");
        cache.mark_clean(0); cache.mark_clean(1);
        TEST_CHECK(cache.is_verified(0), "re-verified after clean");
        // content hash stable for same input
        TEST_CHECK(staircheck_content_hash("x",1,"d") == staircheck_content_hash("x",1,"d"), "hash stable");
        TEST_CHECK(staircheck_content_hash("x",1,"d") != staircheck_content_hash("y",1,"d"), "hash distinguishes content");
    }

    return T.report();
}
