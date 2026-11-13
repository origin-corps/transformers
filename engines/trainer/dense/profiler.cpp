#include "profiler.h"
#include <chrono>

namespace quant {
namespace dense_engine {

StepProfiler::StepProfiler() {}

void StepProfiler::begin_step(int step) {
    last_ = StepProfile();
    last_.step = step;
    auto now = std::chrono::steady_clock::now();
    t0_ = std::chrono::duration_cast<std::chrono::microseconds>(
              now.time_since_epoch()).count();
    fwd_t0_ = t0_;
    bwd_t0_ = t0_;
}

void StepProfiler::end_forward(double gflops, double memory_mb) {
    auto now = std::chrono::steady_clock::now();
    double us = std::chrono::duration_cast<std::chrono::microseconds>(
                    now.time_since_epoch()).count() - fwd_t0_;
    last_.forward_us = us;
    last_.gflops = gflops;
    last_.memory_mb = memory_mb;
    bwd_t0_ = std::chrono::duration_cast<std::chrono::microseconds>(
                  now.time_since_epoch()).count();
}

void StepProfiler::end_backward() {
    auto now = std::chrono::steady_clock::now();
    double us = std::chrono::duration_cast<std::chrono::microseconds>(
                    now.time_since_epoch()).count() - bwd_t0_;
    last_.backward_us = us;
}

void StepProfiler::end_step(double tok_per_sec) {
    auto now = std::chrono::steady_clock::now();
    double us = std::chrono::duration_cast<std::chrono::microseconds>(
                    now.time_since_epoch()).count() - t0_;
    last_.step_us = us;
    last_.tok_per_sec = tok_per_sec;
    history_.push_back(last_);
}

double StepProfiler::average_gflops() const {
    if (history_.empty()) return 0;
    double s = 0;
    for (auto& h : history_) s += h.gflops;
    return s / (double)history_.size();
}
double StepProfiler::average_tok_per_sec() const {
    if (history_.empty()) return 0;
    double s = 0;
    for (auto& h : history_) s += h.tok_per_sec;
    return s / (double)history_.size();
}

void MemoryTracker::record(int64_t step, double allocated_mb,
                           double reserved_mb) {
    MemorySnapshot s;
    s.step = step;
    s.allocated_mb = allocated_mb;
    s.reserved_mb = reserved_mb;
    s.peak_mb = std::max(allocated_mb, reserved_mb);
    snaps_.push_back(s);
    if (s.peak_mb > peak_) peak_ = s.peak_mb;
}
void MemoryTracker::reset() {
    snaps_.clear();
    peak_ = 0;
}

} // namespace dense_engine
} // namespace quant
