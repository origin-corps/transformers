#include "expert_parallel.h"
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace quant {
namespace moe_engine {

int EPLayout::shard_of_expert(int64_t e) const {
    if (e < 0 || e >= experts) return -1;
    for (size_t i = 0; i < shards.size(); i++)
        if (e >= shards[i].expert_begin && e < shards[i].expert_end) return (int)i;
    return -1;
}

bool EPLayout::holds(int rank, int64_t e) const {
    return shard_of_expert(e) == rank;
}

EPLayout build_ep_layout(int64_t experts, int ranks, bool contiguous) {
    if (experts <= 0 || ranks <= 0 || ranks > experts)
        throw std::runtime_error("[ep] bad experts/ranks");
    EPLayout layout;
    layout.ranks = ranks;
    layout.experts = experts;
    layout.shards.resize((size_t)ranks);
    int64_t base = experts / ranks, rem = experts % ranks;
    int64_t off = 0;
    for (int r = 0; r < ranks; r++) {
        EPShard s;
        s.rank = r;
        s.expert_begin = off;
        int64_t n = contiguous ? base + (r < rem ? 1 : 0) : base;
        s.expert_end = off + n;
        layout.shards[(size_t)r] = s;
        off = s.expert_end;
    }
    if (off < experts) layout.shards.back().expert_end = experts;
    return layout;
}

AllToAllMeta plan_all_to_all(const std::vector<int64_t>& token_experts,
                             const EPLayout& layout, int rank, int dim) {
    AllToAllMeta m;
    int ranks = layout.ranks;
    m.send_counts.assign((size_t)ranks, 0);
    m.recv_counts.assign((size_t)ranks, 0);
    for (int64_t te : token_experts) {
        int owner = layout.shard_of_expert(te);
        if (owner < 0) continue;
        m.send_counts[(size_t)owner]++;
    }
    m.send_offsets.assign((size_t)ranks, 0);
    m.recv_offsets.assign((size_t)ranks, 0);
    int64_t acc = 0;
    for (int r = 0; r < ranks; r++) {
        m.send_offsets[(size_t)r] = acc;
        acc += m.send_counts[(size_t)r];
    }
    m.total_sent = acc;
    for (int64_t te : token_experts) {
        int owner = layout.shard_of_expert(te);
        if (owner == rank) m.total_recv++;
    }
    for (int r = 0; r < ranks; r++) {
        m.recv_counts[(size_t)r] = (r == rank) ? m.total_recv : 0;
    }
    (void)dim;
    return m;
}

EPStats ep_stats(const AllToAllMeta& meta, const EPLayout& layout, int rank) {
    EPStats s;
    s.local_experts = layout.shards[(size_t)rank].expert_count();
    s.tokens_to_local = meta.total_recv;
    s.tokens_to_remote = meta.total_sent - meta.total_recv;
    int64_t total = meta.total_sent;
    s.local_share = total > 0 ? (double)meta.total_recv / (double)total : 0.0;
    return s;
}

Tensor dispatch_local(const Tensor& hidden,
                      const std::vector<int64_t>& token_experts,
                      const EPLayout& layout, int rank) {
    if (hidden.rank() != 2)
        throw std::runtime_error("[ep] dispatch_local needs 2-D hidden");
    int64_t dim = hidden.dim(1);
    int64_t rows = (int64_t)token_experts.size();
    int64_t count = 0;
    for (int64_t te : token_experts)
        if (layout.holds(rank, te)) count++;
    Tensor out = Tensor::zeros({count > 0 ? count : 1, dim});
    const float* h = hidden.data<float>();
    float* o = out.data<float>();
    int64_t k = 0;
    for (int64_t t = 0; t < rows; t++) {
        if (!layout.holds(rank, token_experts[(size_t)t])) continue;
        std::memcpy(o + k * dim, h + t * dim, (size_t)dim * sizeof(float));
        k++;
    }
    return out;
}

Tensor combine_local(const Tensor& expert_out,
                     const std::vector<int64_t>& local_tokens,
                     int64_t total_tokens, int64_t dim,
                     const std::vector<float>& weights) {
    if (expert_out.rank() != 2)
        throw std::runtime_error("[ep] combine_local needs 2-D");
    int64_t rows = expert_out.dim(0);
    Tensor out = Tensor::zeros({total_tokens, dim});
    float* o = out.data<float>();
    const float* e = expert_out.data<float>();
    for (int64_t i = 0; i < rows && i < (int64_t)local_tokens.size(); i++) {
        int64_t t = local_tokens[(size_t)i];
        if (t < 0 || t >= total_tokens) continue;
        float w = i < (int64_t)weights.size() ? weights[(size_t)i] : 1.0f;
        for (int64_t d = 0; d < dim; d++)
            o[t * dim + d] += w * e[i * dim + d];
    }
    return out;
}

std::string layout_describe(const EPLayout& layout) {
    std::ostringstream os;
    os << "EPLayout(experts=" << layout.experts << ", ranks=" << layout.ranks
       << ", shards=[";
    for (size_t i = 0; i < layout.shards.size(); i++) {
        if (i) os << ", ";
        os << layout.shards[i].expert_begin << ".." << layout.shards[i].expert_end;
    }
    os << "])";
    return os.str();
}

} // namespace moe_engine
} // namespace quant
