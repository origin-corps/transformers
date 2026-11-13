#include "sampler.h"
#include <algorithm>
#include <numeric>
#include <random>

namespace quant {
namespace dense_engine {

SequentialSampler::SequentialSampler(int64_t n) : n_(n) {}

std::vector<int64_t> SequentialSampler::indices() {
    std::vector<int64_t> idx((size_t)n_);
    std::iota(idx.begin(), idx.end(), 0);
    return idx;
}

RandomSampler::RandomSampler(int64_t n, bool replacement, uint64_t seed)
    : n_(n), replacement_(replacement), seed_(seed) {}

void RandomSampler::set_epoch(int epoch) { epoch_ = epoch; }

std::vector<int64_t> RandomSampler::indices() {
    std::vector<int64_t> idx((size_t)n_);
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937_64 rng(seed_ ^ (uint64_t)(epoch_ * 0x9E3779B97F4A7C15ull + 1));
    if (replacement_) {
        std::uniform_int_distribution<int64_t> dist(0, n_ > 0 ? n_ - 1 : 0);
        for (int64_t i = 0; i < n_; i++) idx[(size_t)i] = dist(rng);
    } else {
        std::shuffle(idx.begin(), idx.end(), rng);
    }
    return idx;
}

WeightedSampler::WeightedSampler(const std::vector<float>& weights,
                                 int64_t num_samples, bool replacement,
                                 uint64_t seed)
    : num_samples_(num_samples), replacement_(replacement), seed_(seed) {
    cum_.resize(weights.size());
    double acc = 0.0;
    for (size_t i = 0; i < weights.size(); i++) {
        acc += std::max(0.0f, weights[i]);
        cum_[i] = acc;
    }
}

std::vector<int64_t> WeightedSampler::indices() {
    std::vector<int64_t> out;
    if (cum_.empty()) return out;
    std::mt19937_64 rng(seed_);
    std::uniform_real_distribution<double> dist(0.0, cum_.back());
    out.reserve((size_t)num_samples_);
    for (int64_t i = 0; i < num_samples_; i++) {
        double target = dist(rng);
        auto it = std::lower_bound(cum_.begin(), cum_.end(), target);
        int64_t idx = (int64_t)(it - cum_.begin());
        if (idx >= (int64_t)cum_.size()) idx = (int64_t)cum_.size() - 1;
        out.push_back(idx);
    }
    return out;
}

DistributedSampler::DistributedSampler(int64_t n, int num_replicas, int rank,
                                       bool shuffle, uint64_t seed)
    : n_(n), num_replicas_(num_replicas > 0 ? num_replicas : 1),
      rank_(rank >= 0 && rank < num_replicas ? rank : 0),
      shuffle_(shuffle), seed_(seed) {}

int64_t DistributedSampler::size() const {
    return (n_ + num_replicas_ - 1) / num_replicas_;
}

void DistributedSampler::set_epoch(int epoch) { epoch_ = epoch; }

std::vector<int64_t> DistributedSampler::indices() {
    std::vector<int64_t> all((size_t)n_);
    std::iota(all.begin(), all.end(), 0);
    if (shuffle_) {
        std::mt19937_64 rng(seed_ ^ (uint64_t)(epoch_ + 1));
        std::shuffle(all.begin(), all.end(), rng);
    }
    std::vector<int64_t> out;
    for (int64_t i = (int64_t)rank_; i < n_; i += num_replicas_)
        out.push_back(all[(size_t)i]);
    return out;
}

BucketSampler::BucketSampler(const std::vector<int64_t>& lengths,
                             int64_t batch_size, bool shuffle, uint64_t seed)
    : lengths_(lengths), batch_size_(batch_size > 0 ? batch_size : 1),
      shuffle_(shuffle), seed_(seed) {}

std::vector<int64_t> BucketSampler::indices() {
    std::vector<int64_t> idx(lengths_.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int64_t a, int64_t b) {
        return lengths_[(size_t)a] < lengths_[(size_t)b];
    });
    std::mt19937_64 rng(seed_);
    if (shuffle_) {
        for (size_t b = 0; b + (size_t)batch_size_ <= idx.size();
             b += (size_t)batch_size_)
            std::shuffle(idx.begin() + b, idx.begin() + b + batch_size_, rng);
    }
    return idx;
}

CurriculumSampler::CurriculumSampler(const std::vector<float>& difficulties,
                                     int64_t start_count, int64_t end_count,
                                     int total_epochs, uint64_t seed)
    : difficulties_(difficulties), start_count_(start_count),
      end_count_(end_count), total_epochs_(total_epochs > 0 ? total_epochs : 1),
      seed_(seed) {}

void CurriculumSampler::set_epoch(int epoch) { epoch_ = epoch; }

std::vector<int64_t> CurriculumSampler::indices() {
    std::vector<int64_t> idx(difficulties_.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int64_t a, int64_t b) {
        return difficulties_[(size_t)a] < difficulties_[(size_t)b];
    });
    float t = (float)epoch_ / (float)total_epochs_;
    if (t > 1.0f) t = 1.0f;
    int64_t count = (int64_t)((float)start_count_ +
                              ((float)end_count_ - (float)start_count_) * t);
    if (count < 0) count = 0;
    if (count > (int64_t)idx.size()) count = (int64_t)idx.size();
    idx.resize((size_t)count);
    std::mt19937_64 rng(seed_ ^ (uint64_t)(epoch_ + 1));
    std::shuffle(idx.begin(), idx.end(), rng);
    return idx;
}

} // namespace dense_engine
} // namespace quant
