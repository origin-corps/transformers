// SPDX-License-Identifier: Apache-2.0
// Fusion change notice: new Fusion-authored test. Executes a recorded
// arch graph on the vendored tensor-core CPU backend and checks the
// resulting logits against a hand-computed reference; also exercises the
// seam FusionContext candidate feed.
#include "fusion/common/fusion_core_seam_bindings.h"
#include "quant/arch_executor.h"
#include "quant/arch_graph.h"
#include "quant/arch_model.h"

#include <cmath>
#include <cstdio>
#include <memory>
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
        return nullptr; // not used: test records its graph directly
    }
};

} // namespace

int main() {
    StubModel model;
    quant::FusionArchGraphContext graph(model);

    auto x = graph.input_tensor("x", 4);
    auto w = graph.input_tensor("w", 4, 3);
    auto y = graph.mul_mat(w, x);          // [3]
    auto z = graph.rms_norm(y, 1e-5f);     // [3]
    auto s = graph.scale(graph.silu(z), 2.0f);
    graph.t_logits = s;

    const float x_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float w_data[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    std::unordered_map<std::string, quant::FusionExecutorInput> inputs;
    inputs["x"] = quant::FusionExecutorInput{x_data, 4};
    inputs["w"] = quant::FusionExecutorInput{w_data, 12};

    quant::FusionExecutor exec;
    std::vector<float> logits;
    std::string error;
    const bool ok = exec.run(graph, inputs, logits, &error);
    if (!ok) {
        std::printf("executor failed: %s\n", error.c_str());
    }
    CHECK(ok);
    CHECK(logits.size() == 3);
    if (logits.size() == 3) {
        const double ms = (1.0 + 4.0 + 9.0) / 3.0;
        const double denom = std::sqrt(ms + 1e-5);
        const double in[3] = {1.0, 2.0, 3.0};
        for (int i = 0; i < 3; ++i) {
            const double zn = in[i] / denom;
            const double expected = 2.0 * zn / (1.0 + std::exp(-zn));
            const double got = logits[static_cast<size_t>(i)];
            if (std::abs(got - expected) > 1e-4) {
                std::printf("FAIL logits[%d] got=%f expected=%f\n", i, got, expected);
                ++failures;
            }
        }
    }

    // Seam context: executor logits feed the candidate array; greedy picks argmax.
    if (logits.size() == 3) {
        fusion_context * fctx = fusion_context_create();
        CHECK(fctx != nullptr);
        CHECK(fusion_context_set_logits(fctx, logits.data(), 3));
        const fusion_core_sampler_ops * sops = fusion_core_seam_sampler_ops();
        CHECK(sops != nullptr && sops->get_candidates != nullptr);
        fusion_token_data_array * cand = sops->get_candidates(fctx, 0);
        CHECK(cand != nullptr && cand->size == 3);
        if (cand) {
            fusion_core_sampler * chain = sops->chain_init(nullptr);
            sops->chain_add(chain, sops->init_greedy());
            sops->sampler_apply(chain, cand);
            CHECK(cand->selected >= 0 && cand->data[cand->selected].id == 2);
            fusion_context_set_sampled_token(fctx, cand->data[cand->selected].id);
            CHECK(sops->get_sampled_token(fctx, 0) == 2);
            sops->sampler_free(chain);
        }
        sops->synchronize(fctx);
        fusion_context_destroy(fctx);
    }

    if (failures == 0) {
        std::printf("test_arch_executor: ALL OK\n");
        return 0;
    }
    std::printf("test_arch_executor: %d failure(s)\n", failures);
    return 1;
}
