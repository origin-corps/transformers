// test_model_schema_tmaxprompt.cpp - Proof that the `t_max_prompt_ms` request
// field is registered by the model-completion schema, accepts in-range values,
// keeps the -1 sentinel default, and enforces the hard [-1, INT64_MAX] range.
// Engine TODO completion slice; docs/engine-todo-census.md.
#include "quant/test.h"

#include "model_schema.h"

#include <cstdint>
#include <limits>
#include <vector>

int main() {
    TEST_SUITE("Model Schema t_max_prompt_ms");

    fusion_common_params params_base;
    const std::vector<fusion_model_logit_bias> logit_bias_eog;

    // default: no key in the request -> -1 (unlimited)
    {
        const auto params = fusion_server_schema::fusion_server_eval_model_cmpl_schema(
            nullptr, params_base, logit_bias_eog, fusion_server_json::object());
        TEST_CHECK(params.t_max_prompt_ms == -1, "default t_max_prompt_ms == -1 (unlimited)");
    }

    // in-range value applies
    {
        const auto params = fusion_server_schema::fusion_server_eval_model_cmpl_schema(
            nullptr, params_base, logit_bias_eog, {{"t_max_prompt_ms", 5000}});
        TEST_CHECK(params.t_max_prompt_ms == 5000, "t_max_prompt_ms=5000 accepted");
    }

    // boundary: -1 (unlimited) accepted; 0 accepted; INT64_MAX accepted
    {
        const auto params = fusion_server_schema::fusion_server_eval_model_cmpl_schema(
            nullptr, params_base, logit_bias_eog, {{"t_max_prompt_ms", -1}});
        TEST_CHECK(params.t_max_prompt_ms == -1, "t_max_prompt_ms=-1 accepted");
    }
    {
        const auto params = fusion_server_schema::fusion_server_eval_model_cmpl_schema(
            nullptr, params_base, logit_bias_eog,
            {{"t_max_prompt_ms", std::numeric_limits<int64_t>::max()}});
        TEST_CHECK(params.t_max_prompt_ms == std::numeric_limits<int64_t>::max(),
                   "t_max_prompt_ms=INT64_MAX accepted");
    }
    {
        const auto params = fusion_server_schema::fusion_server_eval_model_cmpl_schema(
            nullptr, params_base, logit_bias_eog, {{"t_max_prompt_ms", 0}});
        TEST_CHECK(params.t_max_prompt_ms == 0, "t_max_prompt_ms=0 accepted");
    }

    // hard lower limit: values < -1 rejected
    {
        bool threw = false;
        try {
            (void) fusion_server_schema::fusion_server_eval_model_cmpl_schema(
                nullptr, params_base, logit_bias_eog, {{"t_max_prompt_ms", -2}});
        } catch (const std::exception &) { threw = true; }
        TEST_CHECK(threw, "t_max_prompt_ms=-2 rejected (hard min -1)");
    }

    return ::quant::test::TestRunner::instance().report();
}
