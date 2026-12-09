// test_model_schema_specfields.cpp - Proof that draft-model speculative
// parameters are adjustable per request via the model-completion schema
// (engine marker rounds 2+6, E-109/E-110 in docs/engine-todo-census.md):
// speculative.n_max / n_min / p_min / type apply with hard limits, and
// ngram lookup parameters (size_n/size_m/min_hits) apply as well.
#include "quant/test.h"

#include "model_schema.h"
#include "model_shim_sampling.h"

#include <cstring>
#include <map>
#include <string>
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

    // GGUF sampling-meta ingestion into shim params (L8-0635): meta
    // defaults apply to ungated fields, user-set fields win, sequence
    // parses through the shared name mapping.
    {
        std::map<std::string, std::string> meta = {
            {"general.sampling.temp",     "0.33"},
            {"general.sampling.top_k",    "11"},
            {"general.sampling.sequence", "temperature;top-k"},
        };
        auto reader = [&meta](const char * key, char * buf, size_t size) -> int32_t {
            auto it = meta.find(key);
            if (it == meta.end()) {
                if (size > 0) { buf[0] = '\0'; }
                return 0;
            }
            const size_t n = std::min(it->second.size(), size - 1);
            std::memcpy(buf, it->second.data(), n);
            buf[n] = '\0';
            return (int32_t) n;
        };

        fusion_common_params_sampling sp;
        fusion_common_init_sampler_from_model(sp, reader);
        TEST_CHECK(sp.temp == 0.33f, "meta temp applied to shim params");
        TEST_CHECK(sp.top_k == 11, "meta top_k applied to shim params");
        TEST_CHECK(sp.samplers.size() == 2 &&
                   sp.samplers[0] == FUSION_COMMON_SAMPLER_TYPE_TEMPERATURE &&
                   sp.samplers[1] == FUSION_COMMON_SAMPLER_TYPE_TOP_K,
                   "meta sequence parsed into shim samplers");

        fusion_common_params_sampling sp2;
        sp2.temp = 0.7f;
        sp2.user_sampling_config = FUSION_COMMON_PARAMS_SAMPLING_CONFIG_TEMP;
        fusion_common_init_sampler_from_model(sp2, reader);
        TEST_CHECK(sp2.temp == 0.7f, "user-set temp wins over meta");
        TEST_CHECK(sp2.top_k == 11, "ungated meta top_k still applied");
    }

    return ::quant::test::TestRunner::instance().report();
}
