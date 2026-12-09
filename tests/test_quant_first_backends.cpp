// SPDX-License-Identifier: Apache-2.0
// Fusion change notice: new Fusion-authored test (quant-first slice).
// Proves native .quant tensors (Format codes, codebook payloads) execute
// through the dequantize-on-load F32 bridge on every reachable backend:
//   1. real .quant container round-trip (QuantWriter -> QuantReader),
//   2. FusionExecutor on the tensor-core CPU backend,
//   3. FusionExecutor on the tensor-core Vulkan backend (when compiled in;
//      loud-skip only when QUANT_TENSOR_VULKAN=OFF),
//   4. Fusion native ComputeBackend CPU_SCALAR gemm,
//   5. Fusion native ComputeBackend GPU_VULKAN gemm (when compute-ready).
// Reference values are computed in double from the dequantized payload, so
// the check is format->values->backend numeric agreement, not self-consistency.

#include "quant/arch_executor.h"
#include "quant/arch_graph.h"
#include "quant/arch_model.h"
#include "quant/backend.h"
#include "quant/block_codec.h"
#include "quant/quant_format.h"
#include "quant/tensor.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

static int failures = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                 \
        }                                                               \
    } while (0)

namespace {

class StubModel : public quant::FusionArchModelBase {
public:
    StubModel() : quant::FusionArchModelBase(quant::QuantArch::Llama) {}
    void load_arch_hparams(quant::FusionArchLoader &) override {}
    void load_arch_tensors(quant::FusionArchLoader &) override {}
    std::unique_ptr<quant::FusionArchGraphContext> build_arch_graph(
        quant::FusionUbatch, quant::FusionArchCparams) const override {
        return nullptr;
    }
};

double max_abs_diff(const std::vector<float> & got, const std::vector<double> & expected) {
    if (got.size() != expected.size()) return 1e30;
    double m = 0.0;
    for (size_t i = 0; i < got.size(); ++i)
        m = std::max(m, std::abs(static_cast<double>(got[i]) - expected[i]));
    return m;
}

// Deterministic pseudo-random values in [-1, 1] (LCG, no <random> state).
std::vector<float> make_values(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        v[i] = ((s >> 9) & 0xFFFFFF) / float(0x800000) - 1.0f;
    }
    return v;
}

// Quantize+dequantize a flat payload block-wise (256 weights per block, the
// .quant container block size used by QuantWriter callers).
std::vector<float> quant_roundtrip(quant::Format fmt, const std::vector<float> & w) {
    std::vector<float> out(w.size(), 0.0f);
    const int64_t blk = 256;
    for (size_t off = 0; off < w.size(); off += static_cast<size_t>(blk)) {
        const int64_t n = static_cast<int64_t>(std::min<size_t>(static_cast<size_t>(blk), w.size() - off));
        std::vector<uint8_t> idx, cb;
        quant::quantize_block_all(fmt, w.data() + off, static_cast<int>(n), idx, cb);
        quant::dequantize_block_all(fmt, idx.data(), idx.size(), cb.data(), cb.size(),
                                     static_cast<uint32_t>(n), out.data() + off);
    }
    return out;
}

constexpr int64_t kK = 64; // inner dim (executor x size, backend gemm K)
constexpr int64_t kN = 32; // output features

// Scalar reference: y[n] = sum_k Wd[k + n*K] * x[k]  (executor mul_mat layout:
// weight tensor ne=[K,N], i.e. row-major over (n,k) with k fastest).
std::vector<double> ref_matvec(const std::vector<float> & wd, const std::vector<float> & x) {
    std::vector<double> y(static_cast<size_t>(kN), 0.0);
    for (int64_t n = 0; n < kN; ++n)
        for (int64_t k = 0; k < kK; ++k)
            y[static_cast<size_t>(n)] += static_cast<double>(wd[static_cast<size_t>(n * kK + k)]) * x[static_cast<size_t>(k)];
    return y;
}

bool run_executor(const std::vector<float> & wd, const std::vector<float> & x,
                  quant::FusionExecutorBackend backend, std::vector<float> & logits,
                  std::string & error) {
    StubModel model;
    quant::FusionArchGraphContext graph(model);
    auto inp = graph.input_tensor("x", kK);
    auto w = graph.input_tensor("w", kK, kN);
    auto y = graph.mul_mat(w, inp);
    graph.t_logits = y;

    std::unordered_map<std::string, quant::FusionExecutorInput> inputs;
    inputs["x"] = quant::FusionExecutorInput{x.data(), kK};
    inputs["w"] = quant::FusionExecutorInput{wd.data(), static_cast<int64_t>(wd.size())};

    quant::FusionExecutor exec;
    quant::FusionExecutorRunOptions opts;
    opts.backend = backend;
    return exec.run(graph, inputs, logits, &error, nullptr, opts);
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("quant-first backend execution proof\n");

    const auto w_src = make_values(static_cast<size_t>(kK * kN), 12345);
    const auto x = make_values(static_cast<size_t>(kK), 6789);

    const quant::Format formats[] = {
        quant::Format::Q_32, quant::Format::Q_4, quant::Format::Q_G_4,
        quant::Format::Q_8,  quant::Format::Q_G_8, quant::Format::Q_2,
        quant::Format::Q_G_2, quant::Format::Q_6,
    };

    // 1) Real .quant container round-trip (Q_4, one 256-weight block = kK*kN/8 blocks below use flat API; container check uses a 256 block).
    {
        const std::string path = "test_quant_first.quant";
        std::vector<float> blk(256);
        for (int i = 0; i < 256; ++i) blk[static_cast<size_t>(i)] = 0.01f * static_cast<float>(i - 128);
        auto expected = quant_roundtrip(quant::Format::Q_4, blk);
        {
            quant::QuantWriter wr(path);
            quant::QuantHeader h;
            std::memcpy(h.magic, "QUA1", 4);
            h.version = 1;
            h.flags = 0;
            h.config_size = 0;
            wr.write_header(h, nullptr);
            quant::BlockData b;
            b.format = quant::Format::Q_4;
            b.num_weights = 256;
            quant::quantize_block_all(quant::Format::Q_4, blk.data(), 256, b.indices, b.codebook);
            quant::FormatBlockEntry fe;
            fe.block_id = 0;
            fe.format = static_cast<uint8_t>(quant::Format::Q_4);
            fe.cb_bytes = static_cast<uint32_t>(b.codebook.size());
            wr.write_format_table({fe});
            quant::TensorEntry te;
            te.name_len = 1;
            te.block_start = 0;
            te.num_blocks = 1;
            wr.write_tensor_table({te}, {"w"});
            wr.write_block(b);
            wr.close();
        }
        quant::QuantReader rd(path);
        CHECK(rd.valid());
        quant::Tensor t = rd.read_tensor("w");
        CHECK(t.numel() == 256);
        bool exact = t.numel() == 256;
        if (exact) {
            const float * td = t.data<float>();
            for (int i = 0; i < 256; ++i)
                if (td[i] != expected[static_cast<size_t>(i)]) exact = false;
        }
        CHECK(exact);
        std::printf("container round-trip Q_4: %s\n", exact ? "exact" : "MISMATCH");
        std::remove(path.c_str());
    }

    for (quant::Format fmt : formats) {
        const auto wd = quant_roundtrip(fmt, w_src);
        const auto expected = ref_matvec(wd, x);

        // 2) Executor on tensor-core CPU backend.
        {
            std::vector<float> logits;
            std::string error;
            const bool ok = run_executor(wd, x, quant::FusionExecutorBackend::Cpu, logits, error);
            CHECK(ok);
            if (!ok) std::printf("FAIL executor-cpu fmt=%d: %s\n", static_cast<int>(fmt), error.c_str());
            const double err = max_abs_diff(logits, expected);
            CHECK(err < 1e-3);
            std::printf("executor-cpu   fmt=%2d max_abs_err=%.3g\n", static_cast<int>(fmt), err);
        }

        // 3) Executor on tensor-core Vulkan backend (loud-skip only when not compiled in).
        {
            std::vector<float> logits;
            std::string error;
            const bool ok = run_executor(wd, x, quant::FusionExecutorBackend::Vulkan, logits, error);
            if (!ok && error.find("not compiled in") != std::string::npos) {
                std::printf("executor-vulkan fmt=%2d SKIP (tensor-core Vulkan not compiled in)\n", static_cast<int>(fmt));
            } else {
                CHECK(ok);
                if (!ok) std::printf("FAIL executor-vulkan fmt=%d: %s\n", static_cast<int>(fmt), error.c_str());
                const double err = ok ? max_abs_diff(logits, expected) : 1e30;
                CHECK(err < 5e-3);
                std::printf("executor-vulkan fmt=%2d max_abs_err=%.3g\n", static_cast<int>(fmt), err);
            }
        }

        // 4) Fusion native backend gemm. Backend layout: C[M,N]=A[M,K]*B[K,N];
        // use M=1, A=x[1,K], B = wd transposed to [K,N] row-major.
        {
            quant::Tensor A_obj(quant::Shape{1, kK}, quant::DType::F32);
            quant::Tensor B_obj(quant::Shape{kK, kN}, quant::DType::F32);
            quant::Tensor C_obj(quant::Shape{1, kN}, quant::DType::F32);
            std::memcpy(A_obj.data<float>(), x.data(), static_cast<size_t>(kK) * sizeof(float));
            float * bd = B_obj.data<float>();
            for (int64_t n = 0; n < kN; ++n)
                for (int64_t k = 0; k < kK; ++k)
                    bd[static_cast<size_t>(k * kN + n)] = wd[static_cast<size_t>(n * kK + k)];

            quant::backend::BackendConfig cfg;
            cfg.type = quant::backend::BackendType::CPU_SCALAR;
            std::unique_ptr<quant::backend::ComputeBackend> be(
                quant::backend::ComputeBackend::create(cfg));
            CHECK(be != nullptr);
            if (be) {
                be->gemm(1.0f, A_obj, B_obj, 0.0f, C_obj);
                std::vector<float> got(C_obj.data<float>(), C_obj.data<float>() + kN);
                const double err = max_abs_diff(got, expected);
                CHECK(err < 1e-3);
                std::printf("native-cpu     fmt=%2d max_abs_err=%.3g\n", static_cast<int>(fmt), err);
            }
        }
        {
            quant::backend::BackendConfig cfg;
            cfg.type = quant::backend::BackendType::GPU_VULKAN;
            std::unique_ptr<quant::backend::ComputeBackend> be(
                quant::backend::ComputeBackend::create(cfg));
            const bool avail = be && be->is_available();
            if (!avail) {
                std::printf("native-vulkan  fmt=%2d SKIP (backend not compute-ready on this host)\n", static_cast<int>(fmt));
            } else {
                quant::Tensor A_obj(quant::Shape{1, kK}, quant::DType::F32);
                quant::Tensor B_obj(quant::Shape{kK, kN}, quant::DType::F32);
                quant::Tensor C_obj(quant::Shape{1, kN}, quant::DType::F32);
                std::memcpy(A_obj.data<float>(), x.data(), static_cast<size_t>(kK) * sizeof(float));
                float * bd = B_obj.data<float>();
                for (int64_t n = 0; n < kN; ++n)
                    for (int64_t k = 0; k < kK; ++k)
                        bd[static_cast<size_t>(k * kN + n)] = wd[static_cast<size_t>(n * kK + k)];
                bool threw = false;
                try {
                    be->gemm(1.0f, A_obj, B_obj, 0.0f, C_obj);
                } catch (const std::exception & e) {
                    threw = true;
                    std::printf("FAIL native-vulkan fmt=%d threw: %s\n", static_cast<int>(fmt), e.what());
                }
                CHECK(!threw);
                if (!threw) {
                    std::vector<float> got(C_obj.data<float>(), C_obj.data<float>() + kN);
                    const double err = max_abs_diff(got, expected);
                    CHECK(err < 5e-3);
                    std::printf("native-vulkan  fmt=%2d max_abs_err=%.3g\n", static_cast<int>(fmt), err);
                }
            }
        }
    }

    std::printf("%s (%d failures)\n", failures == 0 ? "ALL OK" : "FAILURES", failures);
    return failures == 0 ? 0 : 1;
}
