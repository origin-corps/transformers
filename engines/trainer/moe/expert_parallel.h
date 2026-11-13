#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <string>
#include <vector>

namespace quant {
namespace moe_engine {

struct EPShard {
    int rank = 0;
    int64_t expert_begin = 0;
    int64_t expert_end = 0;
    int64_t expert_count() const { return expert_end - expert_begin; }
};

struct EPLayout {
    int ranks = 1;
    int64_t experts = 0;
    std::vector<EPShard> shards;
    int shard_of_expert(int64_t e) const;
    bool holds(int rank, int64_t e) const;
};

EPLayout build_ep_layout(int64_t experts, int ranks, bool contiguous = true);

struct AllToAllMeta {
    std::vector<int64_t> send_counts;
    std::vector<int64_t> recv_counts;
    std::vector<int64_t> send_offsets;
    std::vector<int64_t> recv_offsets;
    int64_t total_sent = 0;
    int64_t total_recv = 0;
};

AllToAllMeta plan_all_to_all(const std::vector<int64_t>& token_experts,
                             const EPLayout& layout, int rank, int dim);

struct EPStats {
    int64_t local_experts = 0;
    int64_t tokens_to_local = 0;
    int64_t tokens_to_remote = 0;
    double local_share = 0.0;
};

EPStats ep_stats(const AllToAllMeta& meta, const EPLayout& layout, int rank);

Tensor dispatch_local(const Tensor& hidden,
                      const std::vector<int64_t>& token_experts,
                      const EPLayout& layout, int rank);
Tensor combine_local(const Tensor& expert_out,
                     const std::vector<int64_t>& local_tokens,
                     int64_t total_tokens, int64_t dim,
                     const std::vector<float>& weights);

std::string layout_describe(const EPLayout& layout);

} // namespace moe_engine
} // namespace quant
