#pragma once
// staircheck — D-41 Staircase Contract verifier (T-KS5).
//
// Every adjacent BPW pair in the 137/138-format K-shift ladder must show a
// measurable quality delta. This header exposes the *math* + *honesty* core;
// it does NOT fabricate any number.
//
// Metrics (D-41):
//   * PRIMARY:   PPL (WikiText-2), lower better
//   * SECONDARY: zero-shot average accuracy, higher better
//   * threshold: paired-bootstrap 95% significance AND >= 0.5% relative
//     PPL improvement; adjacent pairs ONLY; mixed >= uniform at same point.
//
// Honesty (R-KSHIFT-006 / D-41 "stale or unverifiable = rerun, never claimed
// without data" / D-19 honest block):
//   * If no REAL measured per-sample data is supplied, status = NO_DATA.
//   * Real PPL requires real model weights + WikiText-2; this library does
//     NOT download weights, does NOT load a model, does NOT fabricate PPL.
//   * NOT_VERIFIED is never reported as PASS.
//
// Runtime (D-41): content-hash cached incremental staircheck — dirty nodes +
// adjacent neighbors at gate; full sweep before contract commits.
//
// NOT Inferno. No real-weights dominance claim is made here (D-42 separate).

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace quant {

// Honest per-pair verdict. PASS only when measured + both bars met.
enum class StaircaseStatus {
    NO_DATA,        // no real measured samples supplied; never claimed
    NOT_VERIFIED,   // data supplied but bars not met / unverifiable; honest block
    PASS,           // paired-bootstrap 95% AND >=0.5% rel PPL; adjacent
};

struct PairedBootstrapResult {
    double mean_diff = 0.0;       // mean(b - a) over paired samples
    double ci95_lo = 0.0;         // 2.5% percentile of resampled means
    double ci95_hi = 0.0;         // 97.5% percentile of resampled means
    bool significant_95 = false;  // 95% CI excludes 0 in the better direction
    int n = 0;                    // paired sample count
    int boot = 0;                 // bootstrap resamples
};

// Paired bootstrap (B resamples with replacement) on paired sample arrays.
// `a` and `b` are per-sample scores (e.g. per-token log-likelihood or per-item
// accuracy) on the SAME items; `diff_is_better_higher`: for accuracy higher
// is better; for PPL/NLL lower is better (we then test diff = a - b).
// No fabrication: requires n>=1 matching pairs.
PairedBootstrapResult paired_bootstrap_95(const std::vector<double>& a,
                                          const std::vector<double>& b,
                                          int boot = 10000,
                                          uint64_t seed = 0x5EED);

struct StaircasePair {
    // identity
    int id_a = 0;
    int id_b = 0;
    std::string name_a;
    std::string name_b;
    double bpw_a = 0.0;
    double bpw_b = 0.0;
    bool adjacent = false;        // adjacent BPW pair on the ladder
    bool b_mixed = false;         // b is a mixed MX target (for mixed>=uniform)
    // measured (REAL only; never fabricated)
    bool has_measured = false;
    double ppl_a = 0.0;           // WikiText-2 PPL, lower better
    double ppl_b = 0.0;
    double zero_shot_a = 0.0;     // zero-shot avg accuracy, higher better
    double zero_shot_b = 0.0;
    // paired per-sample for bootstrap (e.g. per-token NLL or per-item acc)
    std::vector<double> paired_a;
    std::vector<double> paired_b;
    bool paired_is_lower_better = true;  // PPL/NLL => true; accuracy => false
};

struct StaircaseVerdict {
    StaircaseStatus status = StaircaseStatus::NO_DATA;
    double rel_ppl_improvement = 0.0;  // (ppl_a - ppl_b)/ppl_a ; >=0.005 required
    bool rel_ppl_ok = false;
    bool paired_sig_95 = false;
    bool zero_shot_ok = false;         // secondary not worse (honest; not a hard bar)
    std::string reason;
};

// Evaluate one adjacent pair. NO_DATA when !has_measured or no paired samples.
// PASS requires adjacent + paired-bootstrap 95% + >=0.5% rel PPL improvement.
StaircaseVerdict staircheck_pair(const StaircasePair& p);

// Mixed >= uniform at same BPW point (D-41). NO_DATA when !has_measured.
StaircaseVerdict staircheck_mixed_vs_uniform(const StaircasePair& p);

// ---- content-hash cache (D-41 incremental staircheck) ---------------------
// A node's cache key = content hash of (format id + raw content). Changing a
// node invalidates it + adjacent neighbors; full sweep before contract commits.
struct StaircheckNode {
    int id = 0;
    std::string name;
    std::string content_hash;   // hex SHA256 of content
    std::vector<int> neighbors;
    bool dirty = true;
};

// stable content hash (SHA-256 hex) of arbitrary bytes (+ a domain tag).
std::string staircheck_content_hash(const void* data, size_t n, const std::string& domain);

class StaircheckCache {
public:
    void upsert(const StaircheckNode& node);
    // mark node dirty + adjacent neighbors dirty; returns count newly dirtied
    int mark_dirty(int id);
    // clear dirty for id (after it + neighbors re-verified)
    void mark_clean(int id);
    std::vector<int> dirty_nodes() const;
    // update content hash; if changed, mark node + neighbors dirty
    bool set_content_hash(int id, const std::string& hex);
    // honest: a stale/unverifiable node is rerun, never claimed
    bool is_verified(int id) const;
    size_t size() const { return nodes_.size(); }
private:
    std::unordered_map<int, StaircheckNode> nodes_;
};

} // namespace quant
