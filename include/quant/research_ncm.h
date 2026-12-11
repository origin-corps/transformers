#pragma once
// ============================================================================
// EXPERIMENTAL — NCM level machinery (research/ncm-appendix.md, D-49).
//
// Pieces implemented here are the *testable* parts of Next-Concept Modeling
// (arXiv 2610.14162) that do not need a trained tokenizer:
//   1. Level-length schedules (F.1.2: linear / quadratic / sqrt / log /
//      exp / cosine over K levels, 1 -> L_total).
//   2. Level loss weights w_k ∝ l_k^(-alpha) (F.2.3: alpha<=1 stable,
//      alpha=1.5 degrades; coarse share 19% -> 63%).
//   3. Conditioning corruption (F.3): linearly decreasing per-level rate,
//      corrupted codes replaced by same-level codebook entries.
//   4. Multiscale residual VQ tokenizer skeleton: K residual levels over
//      per-level codebooks (deterministic Lloyd refinement), bold claim
//      boundary: reconstruction improves monotonically with K by
//      construction test; generative quality is NOT claimed (needs a
//      trained transformer + data — Wave-6 step 6.5 scope).
//   5. Block-diagonal attention mask predicate (F.2.1 winner): attention
//      allowed only within the same level block.
//
// Frozen-tokenizer level-wise generation on DenseModel is NOT here: it
// needs the trained VQ-VAE + Inferno training loop (FLAGSHIP E-11..E-13).
// Loud failure instead of a stub: ncm_generate_* throws by name.
// ============================================================================

#include <cstdint>
#include <vector>

namespace quant::research {

enum class NcmSchedule { Linear, Quadratic, Sqrt, Logarithmic, Exponential, Cosine };

// K level lengths summing to L_total, each >=1, non-decreasing. Sums are
// adjusted exactly (largest remainder). Throws quant::Error on K<1/L<1.
std::vector<int> ncm_level_lengths(NcmSchedule sched, int K, int L_total);

// Per-level loss weights w_k ∝ l_k^(-alpha), normalised to sum 1.
std::vector<double> ncm_level_weights(const std::vector<int>& lengths, double alpha);

// Conditioning corruption (F.3): level k (0-based) corruption rate decreases
// linearly from p_max (level 0) to p_min (level K-1); a corrupted code is
// replaced by a uniform random entry of the same level's codebook
// [0, codebook_size). Deterministic given rng_seed. Returns the number of
// corrupted codes. Throws on size mismatch / codebook_size<1.
int ncm_apply_corruption(std::vector<int>& codes, const std::vector<int>& lengths,
                         int codebook_size, double p_max, double p_min,
                         uint64_t rng_seed);

// Block-diagonal attention predicate (F.2.1): positions i,j attend iff they
// belong to the same level block. level_of[] maps position -> level index.
bool ncm_block_diagonal_allows(int level_i, int level_j);

// Multiscale residual VQ tokenizer skeleton.
// Each level owns a codebook of `codebook_size` vectors in R^dim, fitted by
// deterministic Lloyd iterations on the residual of the previous levels.
// Encode: greedy residual assignment. Decode: sum of chosen codewords.
// Reconstruction MSE is non-increasing in K by construction (each level
// fits the current residual), which the test asserts.
class NcmTokenizer {
public:
    NcmTokenizer(int dim, int codebook_size, int levels, uint64_t seed = 12345);
    // Fit all levels on `data` (n vectors of length dim). Lloyd sweeps per
    // level: `sweeps` assignment/update rounds (default 8).
    void fit(const float* data, int n, int sweeps = 8);
    // Encode one vector -> one code per level. Throws before fit().
    std::vector<int> encode(const float* x) const;
    // Decode codes -> reconstructed vector (length dim).
    void decode(const std::vector<int>& codes, float* out) const;
    // Encode+decode with only the first k levels (nested-dropout view).
    void decode_prefix(const std::vector<int>& codes, int k, float* out) const;
    int dim() const { return dim_; }
    int levels() const { return levels_; }
    int codebook_size() const { return codebook_size_; }
    bool fitted() const { return fitted_; }
private:
    int dim_, codebook_size_, levels_;
    bool fitted_ = false;
    std::vector<std::vector<float>> codebooks_;  // [levels][codebook_size*dim]
};

// NOT IMPLEMENTED (needs trained tokenizer + transformer; Wave-6 6.5).
// Loud by name — never a silent stub.
void ncm_generate_unimplemented();

} // namespace quant::research
