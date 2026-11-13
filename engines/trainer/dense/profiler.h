#pragma once
#include "quant/trainer.h"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace quant {
namespace dense_engine {

struct StepProfile {
    int step = 0;
    double forward_us = 0;
    double backward_us = 0;
    double step_us = 0;
    double gflops = 0;
    double memory_mb = 0;
    double tok_per_sec = 0;
};

class StepProfiler {
public:
    StepProfiler();
    void begin_step(int step);
    void end_forward(double gflops, double memory_mb);
    void end_backward();
    void end_step(double tok_per_sec);
    const StepProfile& last() const { return last_; }
    std::vector<StepProfile> history() const { return history_; }
    void clear() { history_.clear(); }
    double average_gflops() const;
    double average_tok_per_sec() const;
private:
    StepProfile last_;
    std::vector<StepProfile> history_;
    double t0_ = 0;
    double fwd_t0_ = 0;
    double bwd_t0_ = 0;
};

struct MemorySnapshot {
    int64_t step = 0;
    double allocated_mb = 0;
    double reserved_mb = 0;
    double peak_mb = 0;
};

class MemoryTracker {
public:
    void record(int64_t step, double allocated_mb, double reserved_mb);
    const std::vector<MemorySnapshot>& snapshots() const { return snaps_; }
    double peak() const { return peak_; }
    void reset();
private:
    std::vector<MemorySnapshot> snaps_;
    double peak_ = 0;
};

} // namespace dense_engine
} // namespace quant
