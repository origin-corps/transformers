// test_model_schema_specfields.cpp - Proof that draft-model speculative
// parameters are adjustable per request via the model-completion schema
// (engine marker rounds 2+6, E-109/E-110 in docs/engine-todo-census.md):
// speculative.n_max / n_min / p_min / type apply with hard limits, and
// ngram lookup parameters (size_n/size_m/min_hits) apply as well.
#include "quant/test.h"

#include "model_schema.h"

#include <vector>

static fusion_server_task_params eval_schema(const fusion_server_json & data) {
    fusion_common_params params_base;
    const std::vector<fusion_model_logit_bias> logit_bias_eog;
    return fusion_server_schema::fusion_server_eval_model_cmpl_schema(nullptr, params_base, logit_bias_eog, data);
}

int main() {
    TEST_SUITE("Model Schema Speculative Fields");

    // defaults come from params_base (fusion_common_params defaults)
    {
        const auto params = eval_schema(fusion_server_json::object());
        fusion_common_params base;
        TEST_CHECK(params.speculative.draft.n_max == base.speculative.draft.n_max, "default n_max from base");
        TEST_CHECK(params.speculative.draft.n_min == base.speculative.draft.n_min, "default n_min from base");
        TEST_CHECK(params.speculative.draft.p_min == base.speculative.draft.p_min, "default p_min from base");
    }

    // draft numeric fields apply
    {
        const auto params = eval_schema({{"speculative.n_max", 5},
                                         {"speculative.n_min", 1},
                                         {"speculative.p_min", 0.25}});
        TEST_CHECK(params.speculative.draft.n_max == 5, "speculative.n_max=5 applied");
        TEST_CHECK(params.speculative.draft.n_min == 1, "speculative.n_min=1 applied");
        TEST_CHECK(params.speculative.draft.p_min == 0.25f, "speculative.p_min=0.25 applied");
    }

    // hard limits reject out-of-range values
    {
        bool threw = false;
        try { (void) eval_schema({{"speculative.n_max", -1}}); } catch (const std::exception &) { threw = true; }
        TEST_CHECK(threw, "speculative.n_max=-1 rejected (hard min 0)");
    }
    {
        bool threw = false;
        try { (void) eval_schema({{"speculative.p_min", 1.5}}); } catch (const std::exception &) { threw = true; }
        TEST_CHECK(threw, "speculative.p_min=1.5 rejected (hard max 1)");
    }

    // speculative.type selects the draft method
    {
        const auto params = eval_schema({{"speculative.type", "draft-eagle3"}});
        bool found = false;
        for (auto t : params.speculative.types) {
            if (t == FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3) { found = true; }
        }
        TEST_CHECK(found, "speculative.type=draft-eagle3 applied");
    }

    // ngram lookup parameters are adjustable per request (E-110)
    {
        const auto params = eval_schema({{"speculative.ngram_size_n", 99},
                                         {"speculative.ngram_size_m", 7},
                                         {"speculative.ngram_min_hits", 3}});
        TEST_CHECK(params.speculative.ngram_simple.size_n == 99, "speculative.ngram_size_n applied");
        TEST_CHECK(params.speculative.ngram_simple.size_m == 7, "speculative.ngram_size_m applied");
        TEST_CHECK(params.speculative.ngram_simple.min_hits == 3, "speculative.ngram_min_hits applied");
    }

    return ::quant::test::TestRunner::instance().report();
}
