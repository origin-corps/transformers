#pragma once
// ============================================================================
// EXPERIMENTAL — MoR recursion router toy (research/mor.md §5.4 inputs).
//
// Implements the two routing families from Mixture-of-Recursions
// (arXiv 2507.10524) at toy scale over a shared-weight recursive block:
//   expert-choice: per-step percentile threshold (hierarchical filtering,
//                  active set narrows monotonically; causality caveat noted)
//   token-choice:  one top-1 decision at step 1 commits full depth
// plus the two health metrics the paper tracks — dead-token ratio and the
// exit distribution — and a Q-exit-style post-hoc depth knob showing that a
// soft score distribution keeps a deployment knob MoR's near-binary router
// loses (mor.md §1.5/§5.4). The shared block here is a fixed tanh MLP, NOT
// trained: this proves routing/exit accounting, not MoR quality numbers.
//
// EXPERIMENTAL: toy. Training the router end-to-end (mor.md §4) needs the
// Inferno loop; not attempted here.
// ============================================================================

#include <cstdint>
#include <vector>

namespace quant::research {

struct MorConfig {
    int dim = 8;            // hidden dim of the shared block
    int max_depth = 4;      // N_r (recursions)
    float seed_scale = 0.5f;
};

// Shared-weight recursive block: h <- h + tanh(W h + b), W fixed at init.
class MorBlock {
public:
    explicit MorBlock(const MorConfig& cfg);
    std::vector<float> apply(const std::vector<float>& h) const;
    int dim() const { return cfg_.dim; }
    const MorConfig& config() const { return cfg_; }
private:
    MorConfig cfg_;
    std::vector<float> W_;  // [dim*dim] row-major
    std::vector<float> b_;  // [dim]
};

enum class MorRouterKind { ExpertChoice, TokenChoice };

struct MorResult {
    std::vector<std::vector<float>> final_h;  // per token, per dim
    std::vector<int> exit_depth;              // per token: recursions applied (1..N_r)
    std::vector<double> exit_distribution;    // fraction exiting at each depth 1..N_r
    double dead_token_ratio = 0.0;            // fraction never selected past depth 1
    double mean_depth = 0.0;
    int64_t block_applications = 0;           // total shared-block applications
};

// Expert-choice: router weights theta_r (one per step). At step r (1-based,
// r < N_r) score_i = sigmoid(theta_r . h_i); keep tokens with score above the
// capacity threshold for step r. Capacity sequence (mor.md §1.3): step j
// processes (N_r-j+1)/N_r of tokens, i.e. keep fraction (N_r-r)/N_r after
// step r. Threshold = the k-th largest score (percentile, exact).
MorResult mor_run_expert(const MorBlock& block, const std::vector<std::vector<float>>& tokens,
                         const std::vector<std::vector<float>>& theta /*[N_r-1][dim]*/);

// Token-choice: scores over all depths from the step-1 hidden state; each
// token takes argmax (+1 recursion minimum). theta is [N_r][dim].
MorResult mor_run_token(const MorBlock& block, const std::vector<std::vector<float>>& tokens,
                        const std::vector<std::vector<float>>& theta);

// Q-exit style post-hoc knob over expert-choice scores: run the block,
// exiting a token as soon as its cumulative score mass reaches q in (0,1].
// Demonstrates the knob exists on soft scores; uniform-depth baseline
// (all tokens, all depths) is mor_run_uniform.
MorResult mor_run_uniform(const MorBlock& block, const std::vector<std::vector<float>>& tokens);

} // namespace quant::research
