#pragma once
#include <cstdint>
#include <vector>

namespace quant {
namespace dense_engine {

class Sampler {
public:
    virtual ~Sampler() = default;
    virtual std::vector<int64_t> indices() = 0;
    virtual void set_epoch(int epoch) { (void)epoch; }
    virtual int64_t size() const = 0;
};

class SequentialSampler : public Sampler {
public:
    explicit SequentialSampler(int64_t n);
    std::vector<int64_t> indices() override;
    int64_t size() const override { return n_; }
private:
    int64_t n_;
};

class RandomSampler : public Sampler {
public:
    RandomSampler(int64_t n, bool replacement = false, uint64_t seed = 0);
    std::vector<int64_t> indices() override;
    void set_epoch(int epoch) override;
    int64_t size() const override { return n_; }
private:
    int64_t n_;
    bool replacement_;
    uint64_t seed_;
    int epoch_ = 0;
};

class WeightedSampler : public Sampler {
public:
    WeightedSampler(const std::vector<float>& weights, int64_t num_samples,
                    bool replacement = true, uint64_t seed = 0);
    std::vector<int64_t> indices() override;
    int64_t size() const override { return num_samples_; }
private:
    std::vector<double> cum_;
    int64_t num_samples_;
    bool replacement_;
    uint64_t seed_;
};

class DistributedSampler : public Sampler {
public:
    DistributedSampler(int64_t n, int num_replicas, int rank,
                       bool shuffle = true, uint64_t seed = 0);
    std::vector<int64_t> indices() override;
    void set_epoch(int epoch) override;
    int64_t size() const override;
private:
    int64_t n_;
    int num_replicas_;
    int rank_;
    bool shuffle_;
    uint64_t seed_;
    int epoch_ = 0;
};

class BucketSampler : public Sampler {
public:
    BucketSampler(const std::vector<int64_t>& lengths, int64_t batch_size,
                  bool shuffle = true, uint64_t seed = 0);
    std::vector<int64_t> indices() override;
    int64_t size() const override { return (int64_t)lengths_.size(); }
private:
    std::vector<int64_t> lengths_;
    int64_t batch_size_;
    bool shuffle_;
    uint64_t seed_;
};

class CurriculumSampler : public Sampler {
public:
    CurriculumSampler(const std::vector<float>& difficulties,
                      int64_t start_count, int64_t end_count,
                      int total_epochs, uint64_t seed = 0);
    std::vector<int64_t> indices() override;
    void set_epoch(int epoch) override;
    int64_t size() const override { return (int64_t)difficulties_.size(); }
private:
    std::vector<float> difficulties_;
    int64_t start_count_;
    int64_t end_count_;
    int total_epochs_;
    int epoch_ = 0;
    uint64_t seed_;
};

} // namespace dense_engine
} // namespace quant
