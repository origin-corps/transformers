#include "quant/model.h"
#include "quant/trainer.h"
#include "quant/optimizer.h"
#include "quant/tensor.h"
#include "quant/math.h"
#include "quant/autograd.h"
#include "quant/kernel.h"

#include <iostream>
#include <chrono>
#include <cmath>
#include <vector>
#include <string>
#include <iomanip>
#include <algorithm>
#include <random>

static double now_sec() {
    auto t = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t.time_since_epoch()).count();
}

static double median(std::vector<double>& times) {
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

static void bench_weight_gradient(int tokens, int in, int out) {
    std::mt19937 rng(51);
    std::uniform_real_distribution<float> sample(-0.5f, 0.5f);
    std::vector<float> x((size_t)tokens * in), dy((size_t)tokens * out), dw((size_t)out * in);
    for (auto& v : x) v = sample(rng);
    for (auto& v : dy) v = sample(rng);
    std::vector<double> times;
    for (int i = -1; i < 7; ++i) {
        const double start = now_sec();
        quant::kernel::avx2_gemm_at(dy.data(), x.data(), dw.data(), out, in, tokens);
        const double elapsed = now_sec() - start;
        if (i >= 0) times.push_back(elapsed);
    }
    // Check both edges without allocating a second full expert matrix.
    for (int n : {0, out - 1}) {
        for (int k : {0, in - 1}) {
            double ref = 0;
            for (int t = 0; t < tokens; ++t)
                ref += (double)dy[t * out + n] * x[t * in + k];
            QUANT_CHECK(std::abs(dw[(size_t)n * in + k] - ref) < 1e-4, "benchmark: wrong weight gradient");
        }
    }
    std::cout << "  dW: tokens=" << tokens << " in=" << in << " out=" << out
              << "  " << std::fixed << std::setprecision(3) << median(times) * 1000 << " ms\n";
}

static int64_t count_params(quant::DenseModel& model) {
    return model.param_count();
}

static void bench_forward_throughput() {
    std::cout << "\n=== Forward Throughput ===\n";
    std::vector<quant::DenseModel> models;
    std::vector<int64_t> sizes = {128, 256, 512};
    int64_t seq_len = 128;

    for (int64_t hidden : sizes) {
        quant::TransformerConfig cfg;
        cfg.hidden_size = hidden;
        cfg.num_layers = 4;
        cfg.num_heads = hidden / 64;
        cfg.head_dim = 64;
        cfg.ffn_hidden_size = hidden * 4;
        cfg.vocab_size = 10000;
        cfg.max_seq_len = seq_len;
        cfg.activation = quant::Activation::SiLU;
        quant::DenseModel model(cfg);
        int64_t params = count_params(model);

        quant::Tensor input({1, seq_len}, quant::DType::F32);
        quant::Tensor pos({1, seq_len}, quant::DType::F32);
        float* id = input.data<float>();
        float* pd = pos.data<float>();
        for (int64_t i = 0; i < seq_len; i++) {
            id[i] = (float)(i % cfg.vocab_size);
            pd[i] = (float)i;
        }

        int warmup = 5;
        for (int i = 0; i < warmup; i++)
            model.forward(input, pos);

        int iters = 20;
        double t0 = now_sec();
        for (int i = 0; i < iters; i++)
            model.forward(input, pos);
        double dt = (now_sec() - t0) / iters;

        double tokens_per_sec = seq_len / dt;
        double tflop = 2.0 * (double)params * (double)seq_len / 1e12;
        double util = tflop / dt;

        std::cout << "  hidden=" << std::setw(4) << hidden
                  << "  params=" << std::setw(8) << params
                  << "  " << std::fixed << std::setprecision(0) << tokens_per_sec << " tok/s"
                  << "  " << std::fixed << std::setprecision(3) << dt * 1000 << " ms/step"
                  << "  " << std::fixed << std::setprecision(2) << util << " TFLOP/s\n";
    }
}

static void bench_backward_throughput() {
    std::cout << "\n=== Forward + backward (median, optimizer excluded) ===\n";
    int64_t hidden = 256;
    int64_t seq_len = 64;
    int64_t batch_size = 4;

    quant::TransformerConfig cfg;
    cfg.hidden_size = hidden;
    cfg.num_layers = 4;
    cfg.num_heads = hidden / 64;
    cfg.head_dim = 64;
    cfg.ffn_hidden_size = hidden * 4;
    cfg.vocab_size = 10000;
    cfg.max_seq_len = seq_len;
    cfg.activation = quant::Activation::SiLU;
    quant::DenseModel model(cfg);

    int64_t total_tokens = batch_size * seq_len;
    quant::Tensor input({batch_size, seq_len}, quant::DType::F32);
    quant::Tensor pos({batch_size, seq_len}, quant::DType::F32);
    float* id = input.data<float>();
    float* pd = pos.data<float>();
    for (int64_t i = 0; i < total_tokens; i++) {
        id[i] = (float)(i % cfg.vocab_size);
        pd[i] = (float)(i % seq_len);
    }

    quant::Tensor labels({batch_size * seq_len}, quant::DType::F32);
    float* ld = labels.data<float>();
    for (int64_t i = 0; i < total_tokens; i++)
        ld[i] = (float)((i + 1) % cfg.vocab_size);

    std::vector<quant::Tensor*> params;
    quant::collect_dense_params(&model, params);
    auto& engine = quant::AutogradEngine::instance();
    engine.reset();
    for (auto* p : params) {
        p->requires_grad(true);
        engine.register_parameter(p);
    }
    quant::AutogradEngine::set_enabled(true);
    std::vector<double> forward, backward, full;
    for (int i = -3; i < 9; ++i) {
        for (auto* p : params) p->clear_grad();
        const double start = now_sec();
        auto logits = model.forward(input, pos);
        auto loss = quant::AutogradEngine::cross_entropy_op(logits, labels);
        const double middle = now_sec();
        engine.backward(loss);
        engine.clear();
        const double end = now_sec();
        if (i < 0) continue;
        forward.push_back(middle - start);
        backward.push_back(end - middle);
        full.push_back(end - start);
    }
    engine.reset();
    for (const auto* w : {&model.layers.front()->attention.q_proj.weight, &model.lm_head->weight}) {
        QUANT_CHECK(w->has_grad(), "benchmark: no weight gradient");
        const auto& grad = w->grad();
        const auto* values = grad.data<float>();
        bool nonzero = false;
        for (int64_t i = 0; i < grad.numel(); ++i) {
            QUANT_CHECK(std::isfinite(values[i]), "benchmark: non-finite weight gradient");
            nonzero |= values[i] != 0.0f;
        }
        QUANT_CHECK(nonzero, "benchmark: zero weight gradient");
    }
    const double dt = median(full);
    std::cout << "  batch=" << batch_size << " seq=" << seq_len
              << "  " << std::fixed << std::setprecision(0) << total_tokens / dt << " tok/s"
              << "  " << std::setprecision(3) << dt * 1000 << " ms/pass\n"
              << "  Forward + loss: " << median(forward) * 1000 << " ms\n"
              << "  Backward + graph cleanup: " << median(backward) * 1000 << " ms\n";
}

static void bench_batch_size_scaling() {
    std::cout << "\n=== Batch Size Scaling ===\n";
    int64_t hidden = 192;
    int64_t seq_len = 64;

    quant::TransformerConfig cfg;
    cfg.hidden_size = hidden;
    cfg.num_layers = 3;
    cfg.num_heads = hidden / 64;
    cfg.head_dim = 64;
    cfg.ffn_hidden_size = hidden * 4;
    cfg.vocab_size = 10000;
    cfg.max_seq_len = seq_len;
    cfg.activation = quant::Activation::SiLU;

    std::vector<int> batch_sizes = {1, 2, 4, 8, 16};
    for (int bs : batch_sizes) {
        quant::DenseModel model(cfg);
        int64_t total_tokens = bs * seq_len;
        quant::Tensor input({bs, seq_len}, quant::DType::F32);
        quant::Tensor pos({bs, seq_len}, quant::DType::F32);
        float* id = input.data<float>();
        float* pd = pos.data<float>();
        for (int64_t i = 0; i < total_tokens; i++) {
            id[i] = (float)(i % cfg.vocab_size);
            pd[i] = (float)(i % seq_len);
        }

        int warmup = 3;
        for (int i = 0; i < warmup; i++) model.forward(input, pos);

        int iters = 20;
        double t0 = now_sec();
        for (int i = 0; i < iters; i++) model.forward(input, pos);
        double dt = (now_sec() - t0) / iters;

        double tok_s = total_tokens / dt;
        std::cout << "  batch_size=" << std::setw(2) << bs
                  << "  " << std::fixed << std::setprecision(0) << tok_s << " tok/s"
                  << "  " << std::fixed << std::setprecision(3) << dt * 1000 << " ms\n";
    }
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--weight-gradient") {
        std::cout << "=== CPU FP32 weight gradients (median of 7) ===\n";
        bench_weight_gradient(4096, 512, 512);
        bench_weight_gradient(32, 8192, 16384);
        bench_weight_gradient(32, 16384, 8192);
        return 0;
    }
    const bool gradients_only = argc == 2 && std::string(argv[1]) == "--gradients";
    if (argc != 1 && !gradients_only) {
        std::cerr << "Usage: bench_training [--gradients|--weight-gradient]\n";
        return 1;
    }
    std::cout << "=== Quant Training Benchmarks ===\n";
    if (!gradients_only) bench_forward_throughput();
    bench_backward_throughput();
    if (!gradients_only) bench_batch_size_scaling();
    return 0;
}
