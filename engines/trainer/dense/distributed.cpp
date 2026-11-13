#include "distributed.h"
#include <cstring>
#include <stdexcept>

namespace quant {
namespace dense_engine {

DataParallel::DataParallel(int ranks, int rank)
    : ranks_(ranks > 0 ? ranks : 1),
      rank_(rank >= 0 && rank < ranks_ ? rank : 0) {}

DataParallelPlan DataParallel::plan(int64_t global_batch) const {
    DataParallelPlan p;
    p.ranks = ranks_;
    p.rank = rank_;
    p.global_batch = global_batch;
    p.local_batch = global_batch / ranks_;
    int64_t rem = global_batch % ranks_;
    if (rank_ < rem) p.local_batch += 1;
    return p;
}

Tensor DataParallel::all_reduce(const Tensor& local) const {
    Tensor out = local.clone();
    (void)rank_; (void)ranks_;
    return out;
}

void DataParallel::scatter(const Tensor& src, std::vector<Tensor>& shards) const {
    shards.clear();
    if (ranks_ <= 0) return;
    int64_t rows = src.numel();
    int64_t base = rows / ranks_;
    int64_t rem = rows % ranks_;
    int64_t off = 0;
    for (int r = 0; r < ranks_; r++) {
        int64_t n = base + (r < rem ? 1 : 0);
        Tensor shard = Tensor::zeros({n});
        shards.push_back(shard);
        off += n;
    }
}

Tensor DataParallel::gather(const std::vector<Tensor>& shards, int64_t rows) const {
    Tensor out = Tensor::zeros({rows});
    float* d = out.data<float>();
    int64_t off = 0;
    for (auto& s : shards) {
        const float* sd = s.data<float>();
        int64_t n = s.numel();
        std::memcpy(d + off, sd, n * sizeof(float));
        off += n;
    }
    return out;
}

FSDPWrapper::FSDPWrapper(Model* model, int num_shards, int shard_id)
    : model_(model), num_shards_(num_shards > 0 ? num_shards : 1),
      shard_id_(shard_id >= 0 && shard_id < num_shards_ ? shard_id : 0) {}

void FSDPWrapper::shard_parameters() {
    (void)shard_id_;
}

void FSDPWrapper::gather_parameters() {
}

std::vector<ShardSpec> FSDPWrapper::shard_specs(int64_t total) const {
    std::vector<ShardSpec> specs;
    if (num_shards_ <= 0) return specs;
    int64_t base = total / num_shards_;
    int64_t rem = total % num_shards_;
    int64_t off = 0;
    for (int s = 0; s < num_shards_; s++) {
        ShardSpec sp;
        sp.shard_id = s;
        sp.num_shards = num_shards_;
        sp.offset = off;
        sp.length = base + (s < rem ? 1 : 0);
        specs.push_back(sp);
        off += sp.length;
    }
    return specs;
}

} // namespace dense_engine
} // namespace quant
