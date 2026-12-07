// SPDX-License-Identifier: Apache-2.0
// Fusion change notice: new Fusion-authored test. Proves the FusionContext
// path end-to-end WITHOUT grammar (no grammar sampler is constructed or
// applied anywhere in this file; test_fusion_seams' grammar-mask case is
// deliberately not involved):
//
//   executor graph run (quant::FusionExecutor, stub graph as in
//   test_arch_executor.cpp) -> executor logits
//   -> fusion_context_set_logits (include/context/fusion_context.h)
//   -> seam get_candidates read-back (exact copy, ids 0..n-1)
//   -> seam sampler ops (greedy chain; top-k + dist chain)
//   -> fusion_context_set_sampled_token recording
//   -> seam get_sampled_token / fusion_context_last_sampled read-back
//   -> seam synchronize semantics (non-null, null-safe, state-preserving)
//
// Also pins the documented contract edges: null/empty set_logits fails and
// preserves prior state, a successful set_logits clears the sampled token,
// a fresh context serves no candidates, and the seam idx argument is
// ignored by the single-position context.
#include "context/fusion_context.h"
#include "fusion/common/fusion_core_seam_bindings.h"
#include "quant/arch_executor.h"
#include "quant/arch_graph.h"
#include "quant/arch_model.h"

#include <cmath>
#include <cstdio>
#include <limits>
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

// Same stub graph shape as test_arch_executor.cpp: identity-row matmul,
// RMSNorm, SiLU, scale. Only the input weights change between runs.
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

bool near(float got, double expected, double tol) {
    return std::abs(static_cast<double>(got) - expected) <= tol;
}

// Hand-computed reference for scale(2) * silu(rms_norm(in[3])).
bool logits_match(const std::vector<float> & logits, const double in[3]) {
    if (logits.size() != 3) {
        return false;
    }
    const double ms = (in[0] * in[0] + in[1] * in[1] + in[2] * in[2]) / 3.0;
    const double denom = std::sqrt(ms + 1e-5);
    for (int i = 0; i < 3; ++i) {
        const double zn = in[i] / denom;
        const double expected = 2.0 * zn / (1.0 + std::exp(-zn));
        if (!near(logits[static_cast<size_t>(i)], expected, 1e-4)) {
            std::printf("logits[%d] got=%f expected=%f\n", i,
                        static_cast<double>(logits[static_cast<size_t>(i)]), expected);
            return false;
        }
    }
    return true;
}

bool candidates_match(const fusion_token_data_array * cand, const std::vector<float> & logits) {
    if (!cand || cand->size != logits.size()) {
        return false;
    }
    for (size_t i = 0; i < logits.size(); ++i) {
        if (cand->data[i].id != static_cast<fusion_token>(i) || cand->data[i].logit != logits[i]) {
            return false;
        }
    }
    return true;
}

} // namespace

int main() {
    const fusion_core_sampler_ops * sops = fusion_core_seam_sampler_ops();
    CHECK(sops != nullptr);
    if (!sops) {
        std::printf("test_fusion_context_path: no sampler ops table\n");
        return 1;
    }
    // The context seam slots are REAL (non-null), not nullptr-by-design.
    CHECK(sops->get_candidates != nullptr);
    CHECK(sops->get_sampled_token != nullptr);
    CHECK(sops->synchronize != nullptr);
    CHECK(sops->chain_init != nullptr && sops->chain_add != nullptr);
    CHECK(sops->init_greedy != nullptr && sops->init_top_k != nullptr && sops->init_dist != nullptr);
    CHECK(sops->sampler_apply != nullptr && sops->sampler_free != nullptr);

    // ---- null-safety of the whole contract surface ----------------------
    CHECK(fusion_context_last_sampled(nullptr) == FUSION_TOKEN_NULL);
    fusion_context_set_sampled_token(nullptr, 3); // no-op, must not crash
    fusion_context_destroy(nullptr);              // no-op, must not crash
    CHECK(sops->get_candidates(nullptr, 0) == nullptr);
    CHECK(sops->get_sampled_token(nullptr, 0) == FUSION_TOKEN_NULL);
    sops->synchronize(nullptr); // null-safe, must not crash
    const float dummy[1] = {0.0f};
    CHECK(!fusion_context_set_logits(nullptr, dummy, 1));

    // ---- fresh context: no candidates, no sampled token ------------------
    fusion_context * ctx = fusion_context_create();
    CHECK(ctx != nullptr);
    CHECK(fusion_context_last_sampled(ctx) == FUSION_TOKEN_NULL);
    CHECK(sops->get_candidates(ctx, 0) == nullptr);
    CHECK(sops->get_sampled_token(ctx, 0) == FUSION_TOKEN_NULL);
    CHECK(!fusion_context_set_logits(ctx, nullptr, 3));
    CHECK(!fusion_context_set_logits(ctx, dummy, 0));
    CHECK(!fusion_context_set_logits(ctx, dummy, -1));
    CHECK(sops->get_candidates(ctx, 0) == nullptr); // failures stored nothing

    // ---- (a) executor-produced logits ------------------------------------
    StubModel model;
    quant::FusionArchGraphContext graph(model);
    auto x = graph.input_tensor("x", 4);
    auto w = graph.input_tensor("w", 4, 3);
    auto y = graph.mul_mat(w, x); // [3]
    auto z = graph.rms_norm(y, 1e-5f);
    auto s = graph.scale(graph.silu(z), 2.0f);
    graph.t_logits = s;

    const float x_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float w_identity[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    std::unordered_map<std::string, quant::FusionExecutorInput> inputs;
    inputs["x"] = quant::FusionExecutorInput{x_data, 4};
    inputs["w"] = quant::FusionExecutorInput{w_identity, 12};

    quant::FusionExecutor exec;
    std::vector<float> logits1;
    std::string error;
    const bool ok1 = exec.run(graph, inputs, logits1, &error);
    if (!ok1) {
        std::printf("executor run 1 failed: %s\n", error.c_str());
    }
    CHECK(ok1);
    CHECK(logits1.size() == 3);
    const double in1[3] = {1.0, 2.0, 3.0}; // increasing: argmax must be id 2
    CHECK(logits_match(logits1, in1));

    // ---- feed context; synchronize first (sampling-loop order) -----------
    CHECK(fusion_context_set_logits(ctx, logits1.data(), 3));
    sops->synchronize(ctx);

    // ---- (b) read back through seam get_candidates ------------------------
    fusion_token_data_array * cand = sops->get_candidates(ctx, 0);
    CHECK(cand != nullptr);
    CHECK(cand && cand->size == 3);
    CHECK(cand && cand->selected == -1 && !cand->sorted);
    CHECK(candidates_match(cand, logits1)); // exact copy of executor logits
    CHECK(cand && cand->data[0].p == 0.0f && cand->data[1].p == 0.0f && cand->data[2].p == 0.0f);
    // Single-position context: idx is ignored (pinned, documented semantics).
    CHECK(sops->get_candidates(ctx, 5) == cand);

    // ---- (c) sample via seam sampler ops: greedy chain --------------------
    fusion_core_sampler * greedy_chain = sops->chain_init(nullptr);
    CHECK(greedy_chain != nullptr);
    sops->chain_add(greedy_chain, sops->init_greedy());
    sops->sampler_apply(greedy_chain, cand);
    CHECK(cand->selected >= 0 && cand->selected < static_cast<int64_t>(cand->size));
    CHECK(cand->selected >= 0 && cand->data[cand->selected].id == 2);

    // ---- (d) sampled-token recording + synchronize semantics --------------
    const fusion_token picked1 = cand->data[cand->selected].id;
    fusion_context_set_sampled_token(ctx, picked1);
    CHECK(fusion_context_last_sampled(ctx) == 2);
    CHECK(sops->get_sampled_token(ctx, 0) == 2);
    CHECK(sops->get_sampled_token(ctx, 9) == 2); // idx ignored, as documented

    sops->synchronize(ctx); // must preserve candidates and sampled token
    CHECK(sops->get_sampled_token(ctx, 0) == 2);
    fusion_token_data_array * cand_after_sync = sops->get_candidates(ctx, 0);
    CHECK(cand_after_sync == cand && cand_after_sync->size == 3);
    CHECK(cand_after_sync && cand_after_sync->data[2].logit == logits1[2]);

    // Failed set_logits preserves prior candidates and sampled token.
    CHECK(!fusion_context_set_logits(ctx, nullptr, 3));
    CHECK(!fusion_context_set_logits(ctx, logits1.data(), 0));
    CHECK(sops->get_sampled_token(ctx, 0) == 2);
    CHECK(sops->get_candidates(ctx, 0)->data[2].logit == logits1[2]);

    // Recording FUSION_TOKEN_NULL clears the backend-sampled signal.
    fusion_context_set_sampled_token(ctx, FUSION_TOKEN_NULL);
    CHECK(fusion_context_last_sampled(ctx) == FUSION_TOKEN_NULL);
    CHECK(sops->get_sampled_token(ctx, 0) == FUSION_TOKEN_NULL);

    // ---- successful set_logits clears sampled + resets candidate state ----
    fusion_context_set_sampled_token(ctx, 2);
    CHECK(fusion_context_set_logits(ctx, logits1.data(), 3));
    CHECK(fusion_context_last_sampled(ctx) == FUSION_TOKEN_NULL);
    CHECK(sops->get_sampled_token(ctx, 0) == FUSION_TOKEN_NULL);
    cand = sops->get_candidates(ctx, 0);
    CHECK(candidates_match(cand, logits1));
    CHECK(cand && cand->selected == -1 && cand->data[0].p == 0.0f);

    // ---- (c) again: top-k(1) + dist chain deterministically picks argmax --
    fusion_core_sampler * topk_chain = sops->chain_init(nullptr);
    sops->chain_add(topk_chain, sops->init_top_k(1));
    sops->chain_add(topk_chain, sops->init_dist(12345u));
    sops->sampler_apply(topk_chain, cand);
    CHECK(cand->selected >= 0 && cand->data[cand->selected].id == 2);
    int cut = 0;
    for (size_t i = 0; i < cand->size; ++i) {
        if (cand->data[i].logit == -std::numeric_limits<float>::infinity()) {
            ++cut;
        }
    }
    CHECK(cut == 2); // top-k(1) masked both non-argmax candidates
    fusion_context_set_sampled_token(ctx, cand->data[cand->selected].id);
    CHECK(sops->get_sampled_token(ctx, 0) == 2);

    // ---- second executor run: permuted weights, argmax now id 0 ------------
    const float w_reversed[12] = {0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0};
    inputs["w"] = quant::FusionExecutorInput{w_reversed, 12};
    std::vector<float> logits2;
    const bool ok2 = exec.run(graph, inputs, logits2, &error);
    if (!ok2) {
        std::printf("executor run 2 failed: %s\n", error.c_str());
    }
    CHECK(ok2);
    const double in2[3] = {3.0, 2.0, 1.0}; // decreasing: argmax must be id 0
    CHECK(logits_match(logits2, in2));

    CHECK(fusion_context_set_logits(ctx, logits2.data(), 3));
    CHECK(fusion_context_last_sampled(ctx) == FUSION_TOKEN_NULL); // cleared again
    sops->synchronize(ctx);
    cand = sops->get_candidates(ctx, 0);
    CHECK(candidates_match(cand, logits2)); // storage fully replaced, ids reset

    sops->sampler_apply(greedy_chain, cand);
    CHECK(cand->selected >= 0 && cand->data[cand->selected].id == 0);
    fusion_context_set_sampled_token(ctx, cand->data[cand->selected].id);
    CHECK(fusion_context_last_sampled(ctx) == 0);
    CHECK(sops->get_sampled_token(ctx, 0) == 0);

    // ---- cleanup -------------------------------------------------------------
    sops->sampler_free(greedy_chain);
    sops->sampler_free(topk_chain);
    fusion_context_destroy(ctx);

    if (failures == 0) {
        std::printf("test_fusion_context_path: ALL OK\n");
        return 0;
    }
    std::printf("test_fusion_context_path: %d failure(s)\n", failures);
    return 1;
}
