// Adapted from the pinned upstream model-server sources (tools/server/server-schema.h @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#pragma once

#include "model_common.h"
#include "model_task.h"

#include "model_shim_sampling.h"
#include "model_shim_misc.h"

#include <climits>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace fusion_server_schema {

struct fusion_server_field_eval_context {
    fusion_server_task_params & params;
    const fusion_model_vocab * vocab = nullptr;
    const std::vector<fusion_model_logit_bias> * logit_bias_eog = nullptr;
    fusion_server_field_eval_context(fusion_server_task_params & params) : params(params) {}
};

using fusion_server_field_handler = std::function<void(fusion_server_field_eval_context &, const fusion_server_json &)>;

struct fusion_server_field {
    std::vector<const char *> name;
    const char * desc = "";
    fusion_server_field_handler custom_handler;
    fusion_server_field() = default;
    fusion_server_field(const char * n) : name({n}) {}
    virtual ~fusion_server_field() = default;
    fusion_server_field * fusion_server_set_desc(const char * s) {
        desc = s;
        return this;
    }
    // if 'name' is present, use it, otherwise look for aliases following the order they were added
    fusion_server_field * fusion_server_add_alias(const char * n) {
        name.push_back(n);
        return this;
    }
    fusion_server_field * fusion_server_set_handler(fusion_server_field_handler h) { this->custom_handler = h; return this; }
    virtual void fusion_server_eval(fusion_server_field_eval_context & ctx, const fusion_server_json & data) = 0;
};

template <typename T = int32_t>
struct fusion_server_field_num : public fusion_server_field {
    T & val;
    T min = std::numeric_limits<T>::lowest();
    T max = std::numeric_limits<T>::max();
    bool is_hard_limit = false; // if true, throw error if the value is invalid
    fusion_server_field_num(const char * n, T & val) : fusion_server_field(n), val(val) {}
    // limits are inclusive, min <= value <= max
    fusion_server_field_num * fusion_server_set_limits(T min, T max) {
        this->min = min;
        this->max = max;
        return this;
    }
    fusion_server_field_num * fusion_server_set_hard_limits(T min, T max) {
        fusion_server_set_limits(min, max);
        is_hard_limit = true;
        return this;
    }
    virtual void fusion_server_eval(fusion_server_field_eval_context & ctx, const fusion_server_json & data) override;
};

struct fusion_server_field_str : public fusion_server_field {
    fusion_server_field_str(const char * n) : fusion_server_field(n) {}
    virtual void fusion_server_eval(fusion_server_field_eval_context & ctx, const fusion_server_json & data) override;
};

struct fusion_server_field_bool : public fusion_server_field {
    bool & val;
    fusion_server_field_bool(const char * n, bool & val) : fusion_server_field(n), val(val) {}
    virtual void fusion_server_eval(fusion_server_field_eval_context & ctx, const fusion_server_json & data) override;
};

struct fusion_server_field_json : public fusion_server_field {
    fusion_server_field_json(const char * n) : fusion_server_field(n) {}
    virtual void fusion_server_eval(fusion_server_field_eval_context & ctx, const fusion_server_json & data) override;
};

struct fusion_server_field_nested : public fusion_server_field {
    std::vector<std::unique_ptr<fusion_server_field>> subfields;
    fusion_server_field_nested(const char * n) : fusion_server_field(n) {}
    fusion_server_field_nested * fusion_server_add_subfield(fusion_server_field * f) {
        subfields.emplace_back(std::unique_ptr<fusion_server_field>(f));
        return this;
    }
    virtual void fusion_server_eval(fusion_server_field_eval_context & ctx, const fusion_server_json & data) override;
};

std::vector<std::unique_ptr<fusion_server_field>> fusion_server_make_model_cmpl_schema(
                    const fusion_common_params & params_base,
                    fusion_server_task_params & params);

fusion_server_task_params fusion_server_eval_model_cmpl_schema(
                    const fusion_model_vocab * vocab,
                    const fusion_common_params & params_base,
                    const std::vector<fusion_model_logit_bias> & logit_bias_eog,
                    const fusion_server_json & data);

std::vector<std::unique_ptr<fusion_server_field>> fusion_server_make_tts_schema(fusion_server_task & task);

// evaluates the /tts request params into task.params and task.tts_inp.data
void fusion_server_eval_tts_schema(
                    const fusion_common_params & params_base,
                    fusion_server_task & task,
                    const fusion_server_json & data);

} // namespace server_schema
