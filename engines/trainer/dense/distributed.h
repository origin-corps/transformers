#pragma once
#include "quant/tensor.h"
#include "quant/model.h"
#include <cstdint>
#include <vector>

namespace quant {
namespace dense_engine {

struct DataParallelPlan {
    int ranks = 1;
    int rank = 0;
    int64_t local_batch = 0;
    int64_t global_batch = 0;
};

class DataParallel {
public:
    explicit DataParallel(int ranks = 1, int rank = 0);
    DataParallelPlan plan(int64_t global_batch) const;
    Tensor all_reduce(const Tensor& local) const;
    void scatter(const Tensor& src, std::vector<Tensor>& shards) const;
    Tensor gather(const std::vector<Tensor>& shards, int64_t rows) const;
    int ranks() const { return ranks_; }
    int rank() const { return rank_; }
private:
    int ranks_;
    int rank_;
};

struct ShardSpec {
    int shard_id = 0;
    int num_shards = 1;
    int64_t offset = 0;
    int64_t length = 0;
};

class FSDPWrapper {
public:
    FSDPWrapper(Model* model, int num_shards, int shard_id);
    void shard_parameters();
    void gather_parameters();
    std::vector<ShardSpec> shard_specs(int64_t total) const;
    Model* model() { return model_; }
private:
    Model* model_;
    int num_shards_;
    int shard_id_;
};

} // namespace dense_engine
} // namespace quant
