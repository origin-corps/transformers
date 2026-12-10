// Adapted from the pinned upstream model-server sources (tools/server/server-task.cpp @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#include "model_task.h"

#include "model_shim_misc.h"
#include "model_chat.h"
#include "model_shim_chat.h"
#include "model_shim_common.h"
#include "model_shim_misc.h"
#include "model_shim_runtime.h"
#include "model_shim_sampling.h"
#include "model_shim_misc.h"
#include "model_common.h"

#include <sstream>

//
// task_params
//

fusion_server_json fusion_server_task_params::fusion_server_format_logit_bias(const std::vector<fusion_model_logit_bias> & logit_bias) const {
    fusion_server_json data = fusion_server_json::array();
    for (const auto & lb : logit_bias) {
        data.push_back(fusion_server_json{
            {"bias", lb.bias},
            {"token", lb.token},
        });
    }
    return data;
}

fusion_server_json fusion_server_task_params::fusion_server_to_json(bool only_metrics) const {
    std::vector<std::string> samplers;
    samplers.reserve(sampling.samplers.size());
    for (const auto & sampler : sampling.samplers) {
        samplers.emplace_back(fusion_common_sampler_type_to_str(sampler));
    }

    fusion_server_json fusion_server_lora = fusion_server_json::array();
    for (auto & it : this->fusion_server_lora) {
        fusion_server_lora.push_back({{"id", it.first}, {"scale", it.second}});
    }

    if (only_metrics) {
        return fusion_server_json {
            {"seed",                      sampling.seed},
            {"temperature",               sampling.temp},
            {"dynatemp_range",            sampling.dynatemp_range},
            {"dynatemp_exponent",         sampling.dynatemp_exponent},
            {"top_k",                     sampling.top_k},
            {"top_p",                     sampling.top_p},
            {"min_p",                     sampling.min_p},
            {"top_n_sigma",               sampling.top_n_sigma},
            {"xtc_probability",           sampling.xtc_probability},
            {"xtc_threshold",             sampling.xtc_threshold},
            {"typical_p",                 sampling.typ_p},
            {"repeat_last_n",             sampling.penalty_last_n},
            {"repeat_penalty",            sampling.penalty_repeat},
            {"presence_penalty",          sampling.penalty_present},
            {"frequency_penalty",         sampling.penalty_freq},
            {"dry_multiplier",            sampling.dry_multiplier},
            {"dry_base",                  sampling.dry_base},
            {"dry_allowed_length",        sampling.dry_allowed_length},
            {"dry_penalty_last_n",        sampling.dry_penalty_last_n},
            {"mirostat",                  sampling.mirostat},
            {"mirostat_tau",              sampling.mirostat_tau},
            {"mirostat_eta",              sampling.mirostat_eta},
            {"adaptive_target",           sampling.adaptive_target},
            {"adaptive_decay",            sampling.adaptive_decay},
            {"max_tokens",                n_predict},
            {"n_predict",                 n_predict}, // intentional alias key emitting the same value as max_tokens
            {"n_keep",                    n_keep},
            {"n_discard",                 n_discard},
            {"ignore_eos",                sampling.ignore_eos},
            {"stream",                    stream},
            {"n_probs",                   sampling.n_probs},
            {"min_keep",                  sampling.min_keep},
            {"chat_format",               fusion_common_chat_format_name(chat_format)},
            {"reasoning_format",          fusion_common_reasoning_format_name(reasoning_format)},
            {"reasoning_in_content",      stream && reasoning_format == FUSION_COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY},
            {"generation_prompt",         sampling.generation_prompt},
            {"samplers",                  samplers},
            {"speculative.types",         fusion_common_speculative_type_name_str(speculative.types)},
            {"timings_per_token",         timings_per_token},
            {"post_sampling_probs",       post_sampling_probs},
            {"backend_sampling",          sampling.backend_sampling},
            {"lora",                      fusion_server_lora},
        };
    }

    auto grammar_triggers = fusion_server_json::array();
    for (const auto & trigger : sampling.grammar_triggers) {
        fusion_server_grammar_trigger ct(trigger);
        grammar_triggers.push_back(ct.fusion_server_to_json());
    }

    return fusion_server_json {
        {"seed",                      sampling.seed},
        {"temperature",               sampling.temp},
        {"dynatemp_range",            sampling.dynatemp_range},
        {"dynatemp_exponent",         sampling.dynatemp_exponent},
        {"top_k",                     sampling.top_k},
        {"top_p",                     sampling.top_p},
        {"min_p",                     sampling.min_p},
        {"top_n_sigma",               sampling.top_n_sigma},
        {"xtc_probability",           sampling.xtc_probability},
        {"xtc_threshold",             sampling.xtc_threshold},
        {"typical_p",                 sampling.typ_p},
        {"repeat_last_n",             sampling.penalty_last_n},
        {"repeat_penalty",            sampling.penalty_repeat},
        {"presence_penalty",          sampling.penalty_present},
        {"frequency_penalty",         sampling.penalty_freq},
        {"dry_multiplier",            sampling.dry_multiplier},
        {"dry_base",                  sampling.dry_base},
        {"dry_allowed_length",        sampling.dry_allowed_length},
        {"dry_penalty_last_n",        sampling.dry_penalty_last_n},
        {"dry_sequence_breakers",     sampling.dry_sequence_breakers},
        {"mirostat",                  sampling.mirostat},
        {"mirostat_tau",              sampling.mirostat_tau},
        {"mirostat_eta",              sampling.mirostat_eta},
        {"adaptive_target",           sampling.adaptive_target},
        {"adaptive_decay",            sampling.adaptive_decay},
        {"stop",                      antiprompt},
        {"max_tokens",                n_predict},
        {"n_predict",                 n_predict}, // intentional alias key emitting the same value as max_tokens
        {"n_keep",                    n_keep},
        {"n_discard",                 n_discard},
        {"ignore_eos",                sampling.ignore_eos},
        {"stream",                    stream},
        {"logit_bias",                fusion_server_format_logit_bias(sampling.logit_bias)},
        {"n_probs",                   sampling.n_probs},
        {"min_keep",                  sampling.min_keep},
        {"grammar",                   fusion_common_grammar_value(sampling.grammar)},
        {"grammar_lazy",              sampling.grammar_lazy},
        {"grammar_triggers",          grammar_triggers},
        {"preserved_tokens",          sampling.preserved_tokens},
        {"chat_format",               fusion_common_chat_format_name(chat_format)},
        {"reasoning_format",          fusion_common_reasoning_format_name(reasoning_format)},
        {"reasoning_in_content",      stream && reasoning_format == FUSION_COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY},
        {"generation_prompt",         sampling.generation_prompt},
        {"samplers",                  samplers},
        {"speculative.types",         fusion_common_speculative_type_name_str(speculative.types)},
        {"timings_per_token",         timings_per_token},
        {"post_sampling_probs",       post_sampling_probs},
        {"backend_sampling",          sampling.backend_sampling},
        {"lora",                      fusion_server_lora},
    };
}

//
// task_result_state
//
fusion_server_task_result_state::fusion_server_task_result_state(fusion_common_chat_session session)
    : chat_session(std::move(session))
    , chat_msg(chat_session.msg())
    , oai_resp_id("resp_" + fusion_server_random_string())
    , oai_resp_reasoning_id("rs_" + fusion_server_random_string())
    , oai_resp_message_id("msg_" + fusion_server_random_string()) {
}

fusion_common_chat_msg fusion_server_task_result_state::fusion_server_update_chat_msg(
        const fusion_common_chat_input & added,
        bool is_partial,
        std::vector<fusion_common_chat_msg_diff> & diffs,
        bool filter_tool_calls) {
    auto msg_prv_copy = chat_msg;
    auto new_msg = is_partial ? chat_session.feed(added) : chat_session.finish(added);
    if (!new_msg.empty()) {
        new_msg.set_tool_call_ids(generated_tool_call_ids, fusion_server_gen_tool_call_id);
        chat_msg = new_msg;
        auto all_diffs = fusion_common_chat_msg_diff::compute_diffs(msg_prv_copy, chat_msg);

        if (!filter_tool_calls) {
            diffs = std::move(all_diffs);
        } else {
            for (auto & d : all_diffs) {
                // If this is a new type of delta, flush all currently pending tool call names
                for (size_t i = 0; i < chat_msg.tool_calls.size(); ++i) {
                    if (sent_tool_call_names.count(i) || chat_msg.tool_calls[i].name.empty()) {
                        continue;
                    }
                    if (d.tool_call_index != i || !d.tool_call_delta.arguments.empty()) {
                        fusion_common_chat_msg_diff header;
                        header.tool_call_index      = i;
                        header.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                        header.tool_call_delta.name = chat_msg.tool_calls[i].name;
                        diffs.push_back(std::move(header));
                        sent_tool_call_names.insert(i);
                    }
                }

                if (d.tool_call_index == std::string::npos) {
                    diffs.push_back(std::move(d));
                } else {
                    size_t i = d.tool_call_index;
                    if (sent_tool_call_names.count(i)) {
                        if (!d.tool_call_delta.arguments.empty()) {
                            d.tool_call_delta.name = "";
                            d.tool_call_delta.id   = "";
                            diffs.push_back(std::move(d));
                        }
                    } else {
                        // Not sent yet.
                        if (!d.tool_call_delta.arguments.empty() || !is_partial) {
                            d.tool_call_delta.name = chat_msg.tool_calls[i].name;
                            d.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                            diffs.push_back(std::move(d));
                            sent_tool_call_names.insert(i);
                        } else {
                            // Suppress
                        }
                    }
                }
            }
            // Final check at EOF
            if (!is_partial) {
                for (size_t i = 0; i < chat_msg.tool_calls.size(); ++i) {
                    if (!sent_tool_call_names.count(i) && !chat_msg.tool_calls[i].name.empty()) {
                        fusion_common_chat_msg_diff header;
                        header.tool_call_index      = i;
                        header.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                        header.tool_call_delta.name = chat_msg.tool_calls[i].name;
                        diffs.push_back(std::move(header));
                        sent_tool_call_names.insert(i);
                    }
                }
            }
        }
    }
    return chat_msg;
}

//
// result_prompt_progress
//
fusion_server_json fusion_server_result_prompt_progress::fusion_server_to_json() const {
    return fusion_server_json {
        {"total",     total},
        {"cache",     cache},
        {"processed", processed},
        {"time_ms",   time_ms},
    };
}

static inline std::string fusion_server_stop_type_to_str(fusion_server_stop_type type) {
    switch (type) {
        case FUSION_SERVER_STOP_TYPE_EOS:   return "eos";
        case FUSION_SERVER_STOP_TYPE_WORD:  return "word";
        case FUSION_SERVER_STOP_TYPE_LIMIT: return "limit";
        default:              return "none";
    }
}

//
// completion_token_output
//

fusion_server_json fusion_server_completion_token_output::fusion_server_to_json(bool post_sampling_probs) const {
    fusion_server_json probs_for_token = fusion_server_json::array();
    for (const auto & p : probs) {
        std::string txt(p.txt);
        txt.resize(fusion_server_validate_utf8(txt));
        probs_for_token.push_back(fusion_server_json {
            {"id",      p.tok},
            {"token",   txt},
            {"bytes",   fusion_server_str_to_bytes(p.txt)},
            {
                post_sampling_probs ? "prob" : "logprob",
                post_sampling_probs ? p.prob : fusion_server_logarithm(p.prob)
            },
        });
    }
    return probs_for_token;
}

fusion_server_json fusion_server_completion_token_output::fusion_server_probs_vector_to_json(const std::vector<fusion_server_completion_token_output> & probs, bool post_sampling_probs) {
    fusion_server_json out = fusion_server_json::array();
    for (const auto & p : probs) {
        std::string txt(p.text_to_send);
        txt.resize(fusion_server_validate_utf8(txt));
        out.push_back(fusion_server_json {
            {"id",           p.tok},
            {"token",        txt},
            {"bytes",        fusion_server_str_to_bytes(p.text_to_send)},
            {
                post_sampling_probs ? "prob" : "logprob",
                post_sampling_probs ? p.prob : fusion_server_logarithm(p.prob)
            },
            {
                post_sampling_probs ? "top_probs" : "top_logprobs",
                p.fusion_server_to_json(post_sampling_probs)
            },
        });
    }
    return out;
}

float fusion_server_completion_token_output::fusion_server_logarithm(float x) {
    // the JSON library converts -inf to null, so we need to prevent that
    return x == 0.0f ? std::numeric_limits<float>::lowest() : std::log(x);
}

std::vector<unsigned char> fusion_server_completion_token_output::fusion_server_str_to_bytes(const std::string & str) {
    std::vector<unsigned char> bytes;
    for (unsigned char c : str) {
        bytes.push_back(c);
    }
    return bytes;
}

//
// server_task_result_cmpl_final
//
fusion_server_json fusion_server_task_result_cmpl_final::fusion_server_to_json() {
    FUSION_TENSOR_ASSERT(is_updated && "update() must be called before to_json()");
    switch (res_type) {
        case FUSION_SERVER_TASK_RESPONSE_TYPE_NONE:
            return fusion_server_to_json_non_oaicompat();
        case FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_CMPL:
            return to_json_oaicompat();
        case FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_CHAT:
            return stream ? fusion_server_to_json_oaicompat_chat_stream() : fusion_server_to_json_oaicompat_chat();
        case FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_RESP:
            return stream ? fusion_server_to_json_oaicompat_resp_stream() : fusion_server_to_json_oaicompat_resp();
        case FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_ASR:
            return fusion_server_to_json_oaicompat_asr();
        case FUSION_SERVER_TASK_RESPONSE_TYPE_ANTHROPIC:
            return stream ? fusion_server_to_json_anthropic_stream() : fusion_server_to_json_anthropic();
        default:
            FUSION_TENSOR_ASSERT(false && "Invalid task_response_type");
    }
}

fusion_server_json fusion_server_task_result_cmpl_final::fusion_server_to_json_non_oaicompat() {
    fusion_server_json res = fusion_server_json {
        {"index",               index},
        {"content",             content.text},
        {"tokens",              tokens},
        {"id_slot",             id_slot},
        {"stop",                true},
        {"model",               oaicompat_model},
        {"tokens_predicted",    n_decoded},
        {"tokens_evaluated",    n_prompt_tokens},
        {"generation_settings", generation_params.fusion_server_to_json()},
        {"prompt",              prompt},
        {"has_new_line",        has_new_line},
        {"truncated",           truncated},
        {"stop_type",           fusion_server_stop_type_to_str(stop)},
        {"stopping_word",       stopping_word},
        {"tokens_cached",       n_tokens_cached},
        {"timings",             stats.fusion_server_to_json()},
    };
    if (!stream && !probs_output.empty()) {
        res["completion_probabilities"] = fusion_server_completion_token_output::fusion_server_probs_vector_to_json(probs_output, post_sampling_probs);
    }
    return response_fields.empty() ? res : fusion_server_json_get_nested_values(response_fields, res);
}

fusion_server_json fusion_server_task_result_cmpl_final::fusion_server_usage_json_oaicompat() {
    return fusion_server_json {
        {"completion_tokens", n_decoded},
        {"prompt_tokens",     n_prompt_tokens},
        {"total_tokens",      n_decoded + n_prompt_tokens},
        {"prompt_tokens_details", fusion_server_json { {"cached_tokens", n_prompt_tokens_cache} }},
    };
}

fusion_server_json fusion_server_task_result_cmpl_final::to_json_oaicompat() {
    std::time_t t = std::time(0);
    fusion_server_json logprobs = fusion_server_json(nullptr); // OAI default to null
    if (!stream && probs_output.size() > 0) {
        logprobs = fusion_server_json{
            {"content", fusion_server_completion_token_output::fusion_server_probs_vector_to_json(probs_output, post_sampling_probs)},
        };
    }
    fusion_server_json finish_reason = "length";
    if (stop == FUSION_SERVER_STOP_TYPE_WORD || stop == FUSION_SERVER_STOP_TYPE_EOS) {
        finish_reason = "stop";
    }
    fusion_server_json res = fusion_server_json {
        {"choices",            fusion_server_json::array({
            fusion_server_json{
                {"text",          content.text},
                {"index",         index},
                {"logprobs",      logprobs},
                {"finish_reason", finish_reason},
            }
        })},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(fusion_model_build_info())},
        {"object",             "text_completion"},
        {"usage",              fusion_server_usage_json_oaicompat()},
        {"id", oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = fusion_server_to_json_non_oaicompat();
    }
    if (stats.fusion_server_is_set()) {
        res["timings"] = stats.fusion_server_to_json();
    }

    return res;
}

fusion_server_json fusion_server_task_result_cmpl_final::fusion_server_to_json_oaicompat_chat() {
    std::string finish_reason = "length";
    fusion_common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content.text;
    }
    if (stop == FUSION_SERVER_STOP_TYPE_WORD || stop == FUSION_SERVER_STOP_TYPE_EOS) {
        finish_reason = msg.tool_calls.empty() ? "stop" : "tool_calls";
    }

    fusion_server_json choice {
        {"finish_reason", finish_reason},
        {"index", index},
        {"message", msg.to_json_oaicompat()},
    };

    if (!stream && probs_output.size() > 0) {
        choice["logprobs"] = fusion_server_json{
            {"content", fusion_server_completion_token_output::fusion_server_probs_vector_to_json(probs_output, post_sampling_probs)},
        };
    }

    std::time_t t = std::time(0);

    fusion_server_json res = fusion_server_json {
        {"choices",            fusion_server_json::array({choice})},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(fusion_model_build_info())},
        {"object",             "chat.completion"},
        {"usage",              fusion_server_usage_json_oaicompat()},
        {"id", oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = fusion_server_to_json_non_oaicompat();
    }
    if (stats.fusion_server_is_set()) {
        res["timings"] = stats.fusion_server_to_json();
    }

    return res;
}

fusion_server_json fusion_server_task_result_cmpl_final::fusion_server_to_json_oaicompat_chat_stream() {
    std::time_t t = std::time(0);
    std::string finish_reason = "length";
    if (stop == FUSION_SERVER_STOP_TYPE_WORD || stop == FUSION_SERVER_STOP_TYPE_EOS) {
        finish_reason = oaicompat_msg.tool_calls.empty() ? "stop" : "tool_calls";
    }

    fusion_server_json deltas = fusion_server_json::array();
    for (const auto & diff : oaicompat_msg_diffs) {
        deltas.push_back({
            {"choices", fusion_server_json::array({
                fusion_server_json {
                    {"finish_reason", nullptr},
                    {"index", index},
                    {"delta", fusion_server_chat_msg_diff_to_json_oaicompat(diff)},
                },
            })},
            {"created", t},
            {"id", oaicompat_cmpl_id},
            {"model", oaicompat_model},
            {"system_fingerprint", std::string(fusion_model_build_info())},
            {"object", "chat.completion.chunk"},
        });
    }

    deltas.push_back({
        {"choices", fusion_server_json::array({
            fusion_server_json {
                {"finish_reason", finish_reason},
                {"index", index},
                {"delta", fusion_server_json::object()},
            },
        })},
        {"created",            t},
        {"id",                 oaicompat_cmpl_id},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(fusion_model_build_info())},
        {"object",             "chat.completion.chunk"},
    });

    if (include_usage) {
        // OpenAI API spec for chat.completion.chunks specifies an empty `choices` array for the last chunk when including usage
        // https://platform.openai.com/docs/api-reference/chat_streaming/streaming#chat_streaming/streaming-choices
        deltas.push_back({
            {"choices", fusion_server_json::array()},
            {"created",            t},
            {"id",                 oaicompat_cmpl_id},
            {"model",              oaicompat_model},
            {"system_fingerprint", std::string(fusion_model_build_info())},
            {"object",             "chat.completion.chunk"},
            {"usage",              fusion_server_usage_json_oaicompat()},
        });
    }

    if (stats.fusion_server_is_set()) {
        deltas.back()["timings"] = stats.fusion_server_to_json();
    }

    // extra fields for debugging purposes
    if (verbose && !deltas.empty()) {
        deltas.front()["__verbose"] = fusion_server_to_json_non_oaicompat();
    }

    return deltas;
}

fusion_server_json fusion_server_task_result_cmpl_final::fusion_server_to_json_oaicompat_resp() {
    fusion_common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content.text;
    }

    std::vector<fusion_server_json> output;

    if (msg.reasoning_content != "") {
        output.push_back(fusion_server_json {
            {"id",      "rs_" + fusion_server_random_string()},
            {"summary", fusion_server_json::array()},
            {"type",    "reasoning"},
            {"content", fusion_server_json::array({ fusion_server_json {
                {"text", msg.reasoning_content},
                {"type", "reasoning_text"},
            }})},
            {"encrypted_content", ""},
            {"status",            "completed"},
        });
    }

    if (msg.content != "") {
        output.push_back(fusion_server_json {
            {"content", fusion_server_json::array({ fusion_server_json {
                {"type",        "output_text"},
                {"annotations", fusion_server_json::array()},
                {"logprobs",    fusion_server_json::array()},
                {"text",        msg.content},
            }})},
            {"id",     "msg_" + fusion_server_random_string()},
            {"role",   msg.role},
            {"status", "completed"},
            {"type",   "message"},
        });
    }

    for (const fusion_common_chat_tool_call & tool_call : oaicompat_msg.tool_calls) {
        output.push_back(fusion_server_json {
            {"id",        "fc_" + tool_call.id},
            {"type",      "function_call"},
            {"status",    "completed"},
            {"arguments", tool_call.arguments},
            {"call_id",   "call_" + tool_call.id},
            {"name",      tool_call.name},
        });
    }

    std::time_t t = std::time(0);
    fusion_server_json res = {
        {"completed_at", t},
        {"created_at",   t},
        {"id",           oai_resp_id},
        {"model",        oaicompat_model},
        {"object",       "response"},
        {"output",       output},
        {"status",       "completed"},
        {"usage",        fusion_server_json {
            {"input_tokens",  n_prompt_tokens},
            {"output_tokens", n_decoded},
            {"total_tokens",  n_decoded + n_prompt_tokens},
            {"input_tokens_details", fusion_server_json { {"cached_tokens", n_prompt_tokens_cache} }},
        }},
    };

    return res;
}

fusion_server_json fusion_server_task_result_cmpl_final::fusion_server_to_json_oaicompat_resp_stream() {
    std::vector<fusion_server_json> fusion_server_sent_events;
    std::vector<fusion_server_json> output;
    size_t output_index = 0;

    if (oaicompat_msg.reasoning_content != "") {
        const size_t item_output_index = output_index++;
        const fusion_server_json output_item = fusion_server_json {
            {"id",      oai_resp_reasoning_id},
            {"summary", fusion_server_json::array()},
            {"type",    "reasoning"},
            {"content", fusion_server_json::array({ fusion_server_json {
                {"text", oaicompat_msg.reasoning_content},
                {"type", "reasoning_text"},
            }})},
            {"encrypted_content", ""},
        };

        fusion_server_sent_events.push_back(fusion_server_json {
            {"event", "response.output_item.done"},
            {"data", fusion_server_json {
                {"type", "response.output_item.done"},
                {"output_index", item_output_index},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    if (oaicompat_msg.content != "") {
        const size_t item_output_index = output_index++;
        fusion_server_sent_events.push_back(fusion_server_json {
            {"event", "response.output_text.done"},
            {"data", fusion_server_json {
                {"type",    "response.output_text.done"},
                {"item_id", oai_resp_message_id},
                {"output_index", item_output_index},
                {"content_index", 0},
                {"text",    oaicompat_msg.content}
            }}
        });

        const fusion_server_json content_part = {
            {"type",        "output_text"},
            {"annotations", fusion_server_json::array()},
            {"logprobs",    fusion_server_json::array()},
            {"text",        oaicompat_msg.content}
        };

        fusion_server_sent_events.push_back(fusion_server_json {
            {"event", "response.content_part.done"},
            {"data", fusion_server_json {
                {"type",    "response.content_part.done"},
                {"item_id", oai_resp_message_id},
                {"output_index", item_output_index},
                {"content_index", 0},
                {"part",    content_part}
            }}
        });
        const fusion_server_json output_item = {
            {"type",    "message"},
            {"status",  "completed"},
            {"id",      oai_resp_message_id},
            {"content", fusion_server_json::array({content_part})},
            {"role",    "assistant"}
        };

        fusion_server_sent_events.push_back(fusion_server_json {
            {"event", "response.output_item.done"},
            {"data", fusion_server_json {
                {"type", "response.output_item.done"},
                {"output_index", item_output_index},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    for (const fusion_common_chat_tool_call & tool_call : oaicompat_msg.tool_calls) {
        const size_t item_output_index = output_index++;
        const fusion_server_json output_item = {
            {"id",        "fc_" + tool_call.id},
            {"type",      "function_call"},
            {"status",    "completed"},
            {"arguments", tool_call.arguments},
            {"call_id",   "call_" + tool_call.id},
            {"name",      tool_call.name}
        };
        fusion_server_sent_events.push_back(fusion_server_json {
            {"event", "response.output_item.done"},
            {"data", fusion_server_json {
                {"type", "response.output_item.done"},
                {"output_index", item_output_index},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    std::time_t t = std::time(0);
    fusion_server_sent_events.push_back(fusion_server_json {
        {"event", "response.completed"},
        {"data", fusion_server_json {
            {"type", "response.completed"},
            {"response", fusion_server_json {
                {"id",         oai_resp_id},
                {"object",     "response"},
                {"created_at", t},
                {"status",     "completed"},
                {"model",      oaicompat_model},
                {"output",     output},
                {"usage",      fusion_server_json {
                    {"input_tokens",  n_prompt_tokens},
                    {"output_tokens", n_decoded},
                    {"total_tokens",  n_decoded + n_prompt_tokens},
                    {"input_tokens_details", fusion_server_json { {"cached_tokens", n_prompt_tokens_cache} }},
                }}
            }},
        }}
    });

    if (stats.fusion_server_is_set()) {
        fusion_server_sent_events.back().at("data")["timings"] = stats.fusion_server_to_json();
    }

    return fusion_server_sent_events;
}

fusion_server_json fusion_server_task_result_cmpl_final::fusion_server_to_json_oaicompat_asr() {
    fusion_server_json event = fusion_server_json {
        {"type",  "transcript.text.done"},
        {"text",  oaicompat_msg.content},
        {"usage", fusion_server_json {
            {"type",         "tokens"},
            {"input_tokens",  n_prompt_tokens},
            {"output_tokens", n_decoded},
            {"total_tokens",  n_decoded + n_prompt_tokens},
            {"input_tokens_details", fusion_server_json { {"cached_tokens", n_prompt_tokens_cache} }},
        }},
    };
    return event;
}

fusion_server_json fusion_server_task_result_cmpl_final::fusion_server_to_json_anthropic() {
    std::string stop_reason = "max_tokens";
    if (stop == FUSION_SERVER_STOP_TYPE_WORD || stop == FUSION_SERVER_STOP_TYPE_EOS) {
        stop_reason = oaicompat_msg.tool_calls.empty() ? "end_turn" : "tool_use";
    }

    fusion_server_json content_blocks = fusion_server_json::array();

    fusion_common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content.text;
    }

    // thinking block comes first (Anthropic extended thinking format)
    if (!msg.reasoning_content.empty()) {
        content_blocks.push_back({
            {"type", "thinking"},
            {"thinking", msg.reasoning_content},
            {"signature", ""}  // empty signature for local models (no cryptographic verification)
        });
    }

    if (!msg.content.empty()) {
        content_blocks.push_back({
            {"type", "text"},
            {"text", msg.content}
        });
    }

    for (const auto & tool_call : msg.tool_calls) {
        fusion_server_json tool_use_block = {
            {"type", "tool_use"},
            {"id", tool_call.id},
            {"name", tool_call.name}
        };

        try {
            tool_use_block["input"] = fusion_server_json::parse(tool_call.arguments);
        } catch (const std::exception &) {
            tool_use_block["input"] = fusion_server_json::object();
        }

        content_blocks.push_back(tool_use_block);
    }

    fusion_server_json res = {
        {"id", oaicompat_cmpl_id},
        {"type", "message"},
        {"role", "assistant"},
        {"content", content_blocks},
        {"model", oaicompat_model},
        {"stop_reason", stop_reason},
        {"stop_sequence", stopping_word.empty() ? nullptr : fusion_server_json(stopping_word)},
        {"usage", {
            {"cache_read_input_tokens", n_prompt_tokens_cache},
            {"input_tokens", n_prompt_tokens - n_prompt_tokens_cache},
            {"output_tokens", n_decoded}
        }}
    };

    if (stats.fusion_server_is_set()) {
        res["timings"] = stats.fusion_server_to_json();
    }

    return res;
}

fusion_server_json fusion_server_task_result_cmpl_final::fusion_server_to_json_anthropic_stream() {
    fusion_server_json events = fusion_server_json::array();

    std::string stop_reason = "max_tokens";
    if (stop == FUSION_SERVER_STOP_TYPE_WORD || stop == FUSION_SERVER_STOP_TYPE_EOS) {
        stop_reason = oaicompat_msg.tool_calls.empty() ? "end_turn" : "tool_use";
    }

    bool has_thinking = !oaicompat_msg.reasoning_content.empty();
    bool has_text     = !oaicompat_msg.content.empty();
    size_t num_tool_calls = oaicompat_msg.tool_calls.size();

    // content block indices: thinking (0) -> text (0 or 1) -> tool_use (n+)
    size_t thinking_block_index = 0;
    size_t text_block_index     = has_thinking ? 1 : 0;

    bool thinking_block_started = false;
    bool text_block_started     = false;
    std::unordered_set<size_t> tool_calls_started;

    for (const auto & diff : oaicompat_msg_diffs) {
        // handle thinking/reasoning content
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_block_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", thinking_block_index},
                        {"content_block", {
                            {"type", "thinking"},
                            {"thinking", ""}
                        }}
                    }}
                });
                thinking_block_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", thinking_block_index},
                    {"delta", {
                        {"type", "thinking_delta"},
                        {"thinking", diff.reasoning_content_delta}
                    }}
                }}
            });
        }

        // handle regular text content
        if (!diff.content_delta.empty()) {
            if (!text_block_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", text_block_index},
                        {"content_block", {
                            {"type", "text"},
                            {"text", ""}
                        }}
                    }}
                });
                text_block_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", text_block_index},
                    {"delta", {
                        {"type", "text_delta"},
                        {"text", diff.content_delta}
                    }}
                }}
            });
        }

        // handle tool calls
        if (diff.tool_call_index != std::string::npos) {
            size_t content_block_index = (has_thinking ? 1 : 0) + (has_text ? 1 : 0) + diff.tool_call_index;

            if (tool_calls_started.find(diff.tool_call_index) == tool_calls_started.end()) {
                const auto & full_tool_call = oaicompat_msg.tool_calls[diff.tool_call_index];

                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", content_block_index},
                        {"content_block", {
                            {"type", "tool_use"},
                            {"id", full_tool_call.id},
                            {"name", full_tool_call.name}
                        }}
                    }}
                });
                tool_calls_started.insert(diff.tool_call_index);
            }

            if (!diff.tool_call_delta.arguments.empty()) {
                events.push_back({
                    {"event", "content_block_delta"},
                    {"data", {
                        {"type", "content_block_delta"},
                        {"index", content_block_index},
                        {"delta", {
                            {"type", "input_json_delta"},
                            {"partial_json", diff.tool_call_delta.arguments}
                        }}
                    }}
                });
            }
        }
    }

    // close content blocks in order
    if (has_thinking) {
        // Anthropic API requires a signature_delta before closing thinking blocks
        // We use an empty signature since we can't generate a cryptographic signature for local models
        events.push_back({
            {"event", "content_block_delta"},
            {"data", {
                {"type", "content_block_delta"},
                {"index", thinking_block_index},
                {"delta", {
                    {"type", "signature_delta"},
                    {"signature", ""}
                }}
            }}
        });
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", thinking_block_index}
            }}
        });
    }

    if (has_text) {
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", text_block_index}
            }}
        });
    }

    for (size_t i = 0; i < num_tool_calls; i++) {
        size_t content_block_index = (has_thinking ? 1 : 0) + (has_text ? 1 : 0) + i;
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", content_block_index}
            }}
        });
    }

    events.push_back({
        {"event", "message_delta"},
        {"data", {
            {"type", "message_delta"},
            {"delta", {
                {"stop_reason", stop_reason},
                {"stop_sequence", stopping_word.empty() ? nullptr : fusion_server_json(stopping_word)}
            }},
            {"usage", {
                {"output_tokens", n_decoded}
            }}
        }}
    });

    if (stats.fusion_server_is_set()) {
        events.back().at("data")["timings"] = stats.fusion_server_to_json();
    }

    events.push_back({
        {"event", "message_stop"},
        {"data", {
            {"type", "message_stop"}
        }}
    });

    return events;
}

//
// server_task_result_cmpl_partial
//
void fusion_server_task_result_cmpl_partial::update(fusion_server_task_result_state & state) {
    is_updated = true;
    if (is_begin) {
        return; // begin marker only flushes headers, skip parsing
    }
    state.fusion_server_update_chat_msg(content, true, oaicompat_msg_diffs);

    // Copy current state for use in to_json_*() (reflects state BEFORE this chunk)
    thinking_block_started = state.thinking_block_started;
    text_block_started     = state.text_block_started;

    oai_resp_created       = state.oai_resp_created;
    oai_resp_id            = state.oai_resp_id;
    oai_resp_reasoning_id  = state.oai_resp_reasoning_id;
    oai_resp_message_id    = state.oai_resp_message_id;
    oai_resp_fc_id         = state.oai_resp_fc_id;

    // track if the accumulated message has any reasoning content
    anthropic_has_reasoning = !state.chat_msg.reasoning_content.empty();

    if (res_type == FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_RESP && !state.oai_resp_created && (is_progress || n_decoded == 1)) {
        state.oai_resp_created = true;
    }

    // Pre-compute state updates based on diffs (for next chunk)
    for (const fusion_common_chat_msg_diff & diff : oaicompat_msg_diffs) {
        if (!diff.reasoning_content_delta.empty() && !state.thinking_block_started) {
            state.thinking_block_started = true;
        }
        if (!diff.content_delta.empty() && !state.text_block_started) {
            state.text_block_started = true;
        }
        if (!diff.tool_call_delta.name.empty()) {
            state.oai_resp_fc_id = diff.tool_call_delta.id;
        }
    }
}

fusion_server_json fusion_server_task_result_cmpl_partial::fusion_server_to_json() {
    FUSION_TENSOR_ASSERT(is_updated && "update() must be called before to_json()");
    if (is_begin) {
        return nullptr; // simply signal to HTTP handler to send the headers and status code
    }
    switch (res_type) {
        case FUSION_SERVER_TASK_RESPONSE_TYPE_NONE:
            return fusion_server_to_json_non_oaicompat();
        case FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_CMPL:
            return to_json_oaicompat();
        case FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_CHAT:
            return fusion_server_to_json_oaicompat_chat();
        case FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_RESP:
            return fusion_server_to_json_oaicompat_resp();
        case FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_ASR:
            return fusion_server_to_json_oaicompat_asr();
        case FUSION_SERVER_TASK_RESPONSE_TYPE_ANTHROPIC:
            return fusion_server_to_json_anthropic();
        default:
            FUSION_TENSOR_ASSERT(false && "Invalid task_response_type");
    }
}

fusion_server_json fusion_server_task_result_cmpl_partial::fusion_server_to_json_non_oaicompat() {
    // non-OAI-compat JSON
    fusion_server_json res = fusion_server_json {
        {"index",            index},
        {"content",          content.text},
        {"tokens",           tokens},
        {"stop",             false},
        {"id_slot",          id_slot},
        {"tokens_predicted", n_decoded},
        {"tokens_evaluated", n_prompt_tokens},
    };
    // populate the timings object when needed (usually for the last response or with timings_per_token enabled)
    if (stats.fusion_server_is_set()) {
        res["timings"] = stats.fusion_server_to_json();
    }
    if (is_progress) {
        res["prompt_progress"] = progress.fusion_server_to_json();
    }
    if (!prob_output.probs.empty()) {
        res["completion_probabilities"] = fusion_server_completion_token_output::fusion_server_probs_vector_to_json({prob_output}, post_sampling_probs);
    }
    return res;
}

fusion_server_json fusion_server_task_result_cmpl_partial::to_json_oaicompat() {
    std::time_t t = std::time(0);
    fusion_server_json logprobs = fusion_server_json(nullptr); // OAI default to null
    if (prob_output.probs.size() > 0) {
        logprobs = fusion_server_json{
            {"content", fusion_server_completion_token_output::fusion_server_probs_vector_to_json({prob_output}, post_sampling_probs)},
        };
    }
    fusion_server_json res = fusion_server_json {
        {"choices",            fusion_server_json::array({
            fusion_server_json{
                {"text",          content.text},
                {"index",         index},
                {"logprobs",      logprobs},
                {"finish_reason", nullptr},
            }
        })},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(fusion_model_build_info())},
        {"object",             "text_completion"},
        {"id",                 oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = fusion_server_to_json_non_oaicompat();
    }
    if (stats.fusion_server_is_set()) {
        res["timings"] = stats.fusion_server_to_json();
    }
    if (is_progress) {
        res["prompt_progress"] = progress.fusion_server_to_json();
    }

    return res;
}

fusion_server_json fusion_server_task_result_cmpl_partial::fusion_server_to_json_oaicompat_chat() {
    bool first = n_decoded == 1;
    std::time_t t = std::time(0);
    fusion_server_json choices;

    std::vector<fusion_server_json> deltas;
    auto add_delta = [&](const fusion_server_json & delta) {
        deltas.push_back({
            {"choices", fusion_server_json::array({
                fusion_server_json {
                    {"finish_reason", nullptr},
                    {"index", index},
                    {"delta", delta},
                },
            })},
            {"created", t},
            {"id", oaicompat_cmpl_id},
            {"model", oaicompat_model},
            {"system_fingerprint", std::string(fusion_model_build_info())},
            {"object", "chat.completion.chunk"},
        });
    };
    // We have to send an initial update to conform to openai behavior
    if (first || is_progress) {
        add_delta({
            {"role", "assistant"},
            {"content", nullptr},
        });
    }

    for (const auto & diff : oaicompat_msg_diffs) {
        add_delta(fusion_server_chat_msg_diff_to_json_oaicompat(diff));
    }

    if (!deltas.empty()) {
        auto & last_json = deltas[deltas.size() - 1];
        FUSION_TENSOR_ASSERT(last_json.at("choices").size() >= 1);

        if (prob_output.probs.size() > 0) {
            last_json.at("choices").at(0)["logprobs"] = fusion_server_json {
                {"content", fusion_server_completion_token_output::fusion_server_probs_vector_to_json({prob_output}, post_sampling_probs)},
            };
        }

        if (stats.fusion_server_is_set()) {
            last_json["timings"] = stats.fusion_server_to_json();
        }
        if (is_progress) {
            last_json["prompt_progress"] = progress.fusion_server_to_json();
        }
    }

    return deltas;
}

fusion_server_json fusion_server_task_result_cmpl_partial::fusion_server_to_json_oaicompat_resp() {
    std::vector<fusion_server_json> events;

    if (!oai_resp_created) {
        events.push_back(fusion_server_json {
            {"event", "response.created"},
            {"data", fusion_server_json {
                {"type", "response.created"},
                {"response", fusion_server_json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
        events.push_back(fusion_server_json {
            {"event", "response.in_progress"},
            {"data", fusion_server_json {
                {"type", "response.in_progress"},
                {"response", fusion_server_json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
    } else if (is_progress) {
        events.push_back(fusion_server_json {
            {"event", "response.in_progress"},
            {"data", fusion_server_json {
                {"type", "response.in_progress"},
                {"response", fusion_server_json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
    }

    for (const fusion_common_chat_msg_diff & diff : oaicompat_msg_diffs) {
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_block_started) {
                events.push_back(fusion_server_json {
                    {"event", "response.output_item.added"},
                    {"data", fusion_server_json {
                        {"type", "response.output_item.added"},
                        {"output_index", 0},
                        {"item", fusion_server_json {
                            {"id",                oai_resp_reasoning_id},
                            {"summary",           fusion_server_json::array()},
                            {"type",              "reasoning"},
                            {"content",           fusion_server_json::array()},
                            {"encrypted_content", ""},
                            {"status",            "in_progress"},
                        }},
                    }},
                });
                thinking_block_started = true;
            }
            events.push_back(fusion_server_json {
                {"event", "response.reasoning_text.delta"},
                {"data", fusion_server_json {
                    {"type",    "response.reasoning_text.delta"},
                    {"output_index", 0},
                    {"content_index", 0},
                    {"delta",   diff.reasoning_content_delta},
                    {"item_id", oai_resp_reasoning_id},
                }},
            });
        }

        if (!diff.content_delta.empty()) {
            if (!text_block_started) {
                events.push_back(fusion_server_json {
                    {"event", "response.output_item.added"},
                    {"data", fusion_server_json {
                        {"type", "response.output_item.added"},
                        {"output_index", anthropic_has_reasoning ? 1 : 0},
                        {"item", fusion_server_json {
                            {"content", fusion_server_json::array()},
                            {"id",      oai_resp_message_id},
                            {"role",    "assistant"},
                            {"status",  "in_progress"},
                            {"type",    "message"},
                        }},
                    }},
                });
                events.push_back(fusion_server_json {
                    {"event", "response.content_part.added"},
                    {"data", fusion_server_json {
                        {"type",    "response.content_part.added"},
                        {"item_id", oai_resp_message_id},
                        {"output_index", anthropic_has_reasoning ? 1 : 0},
                        {"content_index", 0},
                        {"part", fusion_server_json {
                            {"type", "output_text"},
                            {"text", ""},
                        }},
                    }},
                });
                text_block_started = true;
            }
            events.push_back(fusion_server_json {
                {"event", "response.output_text.delta"},
                {"data", fusion_server_json {
                    {"type",    "response.output_text.delta"},
                    {"item_id", oai_resp_message_id},
                    {"output_index", anthropic_has_reasoning ? 1 : 0},
                    {"content_index", 0},
                    {"delta",   diff.content_delta},
                }},
            });
        }

        if (!diff.tool_call_delta.name.empty()) {
            events.push_back(fusion_server_json {
                {"event", "response.output_item.added"},
                {"data", fusion_server_json {
                    {"type",  "response.output_item.added"},
                    {"output_index", (anthropic_has_reasoning ? 1 : 0) + (text_block_started ? 1 : 0) + diff.tool_call_index},
                    {"item", fusion_server_json {
                        {"id",        "fc_" + diff.tool_call_delta.id},
                        {"arguments", ""},
                        {"call_id",   "call_" + diff.tool_call_delta.id},
                        {"name",      diff.tool_call_delta.name},
                        {"type",      "function_call"},
                        {"status",    "in_progress"},
                    }},
                }},
            });
            oai_resp_fc_id = diff.tool_call_delta.id;
        }

        if (!diff.tool_call_delta.arguments.empty()) {
            events.push_back(fusion_server_json {
                {"event", "response.function_call_arguments.delta"},
                {"data", fusion_server_json {
                    {"type",    "response.function_call_arguments.delta"},
                    {"delta",   diff.tool_call_delta.arguments},
                    {"item_id", "fc_" + oai_resp_fc_id},
                    {"output_index", (anthropic_has_reasoning ? 1 : 0) + (text_block_started ? 1 : 0) + diff.tool_call_index},
                }},
            });
        }
    }

    if (!events.empty()) {
        fusion_server_json & data = events.back().at("data");
        if (stats.fusion_server_is_set()) {
            data["timings"] = stats.fusion_server_to_json();
        }
        if (is_progress) {
            data["prompt_progress"] = progress.fusion_server_to_json();
        }
    }

    return events;
}

fusion_server_json fusion_server_task_result_cmpl_partial::fusion_server_to_json_oaicompat_asr() {
    // only the parsed content is the transcript, e.g. the language-name prefix of Qwen3-ASR is reasoning
    fusion_server_json events = fusion_server_json::array();
    for (const auto & diff : oaicompat_msg_diffs) {
        if (!diff.content_delta.empty()) {
            events.push_back({
                {"type", "transcript.text.delta"},
                {"delta", diff.content_delta},
            });
        }
    }
    return events;
}

fusion_server_json fusion_server_task_result_cmpl_partial::fusion_server_to_json_anthropic() {
    fusion_server_json events = fusion_server_json::array();
    bool first = (n_decoded == 1);
    // use member variables to track block state across streaming calls
    // (anthropic_thinking_block_started, anthropic_text_block_started)

    if (first) {
        events.push_back({
            {"event", "message_start"},
            {"data", {
                {"type", "message_start"},
                {"message", {
                    {"id", oaicompat_cmpl_id},
                    {"type", "message"},
                    {"role", "assistant"},
                    {"content", fusion_server_json::array()},
                    {"model", oaicompat_model},
                    {"stop_reason", nullptr},
                    {"stop_sequence", nullptr},
                    {"usage", {
                        {"cache_read_input_tokens", n_prompt_tokens_cache},
                        {"input_tokens", n_prompt_tokens - n_prompt_tokens_cache},
                        {"output_tokens", 0}
                    }}
                }}
            }}
        });
    }

    // content block indices: thinking (0) -> text (0 or 1) -> tool_use (n+)
    size_t thinking_block_index = 0;
    // use anthropic_has_reasoning (set in update()) to know if ANY reasoning was generated
    size_t text_block_index     = anthropic_has_reasoning ? 1 : 0;

    // use local copies of streaming state (copied from task_result_state in update())
    // these reflect the state BEFORE this chunk was processed
    bool thinking_started = thinking_block_started;
    bool text_started     = text_block_started;

    for (const auto & diff : oaicompat_msg_diffs) {
        // handle thinking/reasoning content
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", thinking_block_index},
                        {"content_block", {
                            {"type", "thinking"},
                            {"thinking", ""}
                        }}
                    }}
                });
                thinking_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", thinking_block_index},
                    {"delta", {
                        {"type", "thinking_delta"},
                        {"thinking", diff.reasoning_content_delta}
                    }}
                }}
            });
        }

        // handle regular text content
        if (!diff.content_delta.empty()) {
            if (!text_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", text_block_index},
                        {"content_block", {
                            {"type", "text"},
                            {"text", ""}
                        }}
                    }}
                });
                text_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", text_block_index},
                    {"delta", {
                        {"type", "text_delta"},
                        {"text", diff.content_delta}
                    }}
                }}
            });
        }

        // handle tool calls
        if (diff.tool_call_index != std::string::npos) {
            // use anthropic_has_reasoning for thinking block count (persists across calls)
            size_t content_block_index = (anthropic_has_reasoning ? 1 : 0) + (text_started ? 1 : 0) + diff.tool_call_index;

            if (!diff.tool_call_delta.name.empty()) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", content_block_index},
                        {"content_block", {
                            {"type", "tool_use"},
                            {"id", diff.tool_call_delta.id},
                            {"name", diff.tool_call_delta.name}
                        }}
                    }}
                });
            }

            if (!diff.tool_call_delta.arguments.empty()) {
                events.push_back({
                    {"event", "content_block_delta"},
                    {"data", {
                        {"type", "content_block_delta"},
                        {"index", content_block_index},
                        {"delta", {
                            {"type", "input_json_delta"},
                            {"partial_json", diff.tool_call_delta.arguments}
                        }}
                    }}
                });
            }
        }
    }

    return events;
}

//
// server_task_result_embd
//
fusion_server_json fusion_server_task_result_embd::fusion_server_to_json() {
    return res_type == FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_EMBD
        ? to_json_oaicompat()
        : fusion_server_to_json_non_oaicompat();
}

fusion_server_json fusion_server_task_result_embd::fusion_server_to_json_non_oaicompat() {
    return fusion_server_json {
        {"index",     index},
        {"embedding", embedding},
    };
}

fusion_server_json fusion_server_task_result_embd::to_json_oaicompat() {
    return fusion_server_json {
        {"index",            index},
        {"embedding",        embedding[0]},
        {"tokens_evaluated", n_tokens},
    };
}

//
// server_task_result_rerank
//
fusion_server_json fusion_server_task_result_rerank::fusion_server_to_json() {
    return fusion_server_json {
        {"index",            index},
        {"score",            score},
        {"tokens_evaluated", n_tokens},
    };
}

//
// server_task_result_tts
//
fusion_server_json fusion_server_task_result_realtime::fusion_server_to_json() {
    return fusion_server_json {
        {"text",          content.text},
        {"n_samples",     audio.size()},
        {"response_done", response_done},
        {"cancelled",     cancelled},
        {"n_decoded",     n_decoded},
    };
}

fusion_server_json fusion_server_task_result_tts::fusion_server_to_json() {
    return fusion_server_json {
        {"sample_rate", sample_rate},
        {"n_bytes",     audio.size()},
        {"final",       final},
    };
}

//
// server_task_result_decision
//
fusion_server_json fusion_server_task_result_decision::fusion_server_to_json() {
    return fusion_server_json {
        {"index",            index},
        {"scores",           scores},
        {"tokens_evaluated", n_tokens},
    };
}

//
// server_task_result_error
//
fusion_server_json fusion_server_task_result_error::fusion_server_to_json() {
    fusion_server_json res = fusion_server_format_error_response(err_msg, err_type);
    if (err_type == FUSION_SERVER_ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
        res["n_prompt_tokens"] = n_prompt_tokens;
        res["n_ctx"]           = n_ctx;
    }
    return res;
}

//
// server_task_result_metrics
//
fusion_server_json fusion_server_task_result_slots::fusion_server_to_json() {
    return slots_data;
}

fusion_server_json fusion_server_task_result_metrics::fusion_server_to_json() {
    // not used, /metrics renders prometheus text via to_metrics()
    return fusion_server_json{};
}

// metrics definition: https://prometheus.io/docs/practices/naming/#metric-names
std::string fusion_server_task_result_metrics::fusion_server_to_metrics() {
    const std::vector<fusion_server_metric_item> counters = {
        {
            "prompt_tokens_total",
            "Number of prompt tokens processed, excluding cached tokens",
            (double) metrics.prompt.count
        }, {
            "prompt_tokens_cached_total",
            "Number of prompt tokens reused from the cache",
            (double) metrics.n_prompt_cached
        }, {
            "prompt_seconds_total",
            "Total time spent processing prompts",
            metrics.prompt.time / 1.e6
        }, {
            "tokens_predicted_total",
            "Number of generation tokens processed",
            (double) metrics.predict.count
        }, {
            "tokens_predicted_seconds_total",
            "Total time spent generating tokens",
            metrics.predict.time / 1.e6
        }, {
            "n_decode_total",
            "Total number of fusion_model_decode() calls, excluding speculative decoding and multimodal decoding",
            (double) metrics.n_decode
        }, {
            "n_tokens_max",
            "Largest observed sequence length (prompt + generation)",
            (double) metrics.n_tokens_max
        }, {
            "spec_decode_num_draft_tokens_total",
            "Speculative: Total draft tokens generated",
            (double) metrics.n_draft_tokens
        }, {
            "spec_decode_num_accepted_tokens_total",
            "Speculative: Total draft tokens accepted by the target model",
            (double) metrics.n_draft_accepted
        }, {
            "spec_decode_num_drafts_total",
            "Speculative: Total speculative decoding verification steps",
            (double) metrics.n_draft_verif_steps
        },
    };

    const std::vector<fusion_server_metric_item> gauges = {
        {
            "prompt_tokens_seconds",
            "Average prompt throughput in tokens/s",
            metrics.prompt_bucket.fusion_server_n_per_second()
        }, {
            "predicted_tokens_seconds",
            "Average generation throughput in tokens/s",
            metrics.predict_bucket.fusion_server_n_per_second()
        }, {
            "requests_processing",
            "Number of requests processing",
            (double) n_processing_slots
        }, {
            "requests_deferred",
            "Number of requests deferred",
            (double) n_tasks_deferred
        }, {
            "n_busy_slots_per_decode",
            "Average number of busy slots per fusion_model_decode() call",
            (double) metrics.n_busy_slots / std::max((double) metrics.n_decode, 1.0)
        },
    };

    std::stringstream prometheus;

    auto add_items = [&prometheus](const char * type, const std::vector<fusion_server_metric_item> & items) {
        for (const auto & item : items) {
            prometheus << "# HELP llamacpp:" << item.name << " " << item.description << "\n"
                       << "# TYPE llamacpp:" << item.name << " " << type             << "\n"
                       << "llamacpp:"        << item.name << " " << item.value       << "\n";
        }
    };

    add_items("counter", counters);
    add_items("gauge",   gauges);

    // labeled counter: one time series per draft position
    if (!metrics.n_accepted_per_pos.empty()) {
        prometheus << "# HELP llamacpp:spec_decode_num_accepted_tokens_per_pos_total"
                      " Accepted tokens per draft position\n"
                   << "# TYPE llamacpp:spec_decode_num_accepted_tokens_per_pos_total counter\n";
        for (size_t i = 0; i < metrics.n_accepted_per_pos.size(); i++) {
            prometheus << "llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\""
                       << i << "\"} " << metrics.n_accepted_per_pos[i] << "\n";
        }
    }

    return prometheus.str();
}

//
// server_task_result_slot_save_load
//
fusion_server_json fusion_server_task_result_slot_save_load::fusion_server_to_json() {
    if (is_save) {
        return fusion_server_json {
            { "id_slot",   id_slot },
            { "filename",  filename },
            { "n_saved",   n_tokens },
            { "n_written", n_bytes },
            { "timings", {
                { "save_ms", t_ms }
            }},
        };
    }

    return fusion_server_json {
        { "id_slot",    id_slot },
        { "filename",   filename },
        { "n_restored", n_tokens },
        { "n_read",     n_bytes },
        { "timings", {
            { "restore_ms", t_ms }
        }},
    };
}

//
// server_task_result_slot_erase
//
fusion_server_json fusion_server_task_result_slot_erase::fusion_server_to_json() {
    return fusion_server_json {
        { "id_slot",  id_slot },
        { "n_erased", n_erased },
    };
}

//
// server_task_result_get_lora
//

fusion_server_json fusion_server_task_result_get_lora::fusion_server_to_json() {
    fusion_server_json result = fusion_server_json::array();
    for (size_t i = 0; i < loras.size(); ++i) {
        auto & fusion_server_lora = loras[i];
        fusion_server_json entry = {
            {"id",            i},
            {"path",          fusion_server_lora.info.path},
            {"scale",         fusion_server_lora.info.scale},
            {"task_name",     fusion_server_lora.info.task_name},
            {"prompt_prefix", fusion_server_lora.info.prompt_prefix},
        };
        if (!fusion_server_lora.alora_invocation_tokens.empty()) {
            entry["alora_invocation_string"] = fusion_server_lora.alora_invocation_string;
            entry["alora_invocation_tokens"] = fusion_server_lora.alora_invocation_tokens;
        }
        result.push_back(std::move(entry));
    }
    return result;
}

//
// server_task_result_apply_lora
//

fusion_server_json fusion_server_task_result_apply_lora::fusion_server_to_json() {
    return fusion_server_json {{ "success", true }};
}

//
// formatting output responses (moved from model_common.cpp; the
// declarations stay in model_common.h so callers are unchanged)
//

fusion_server_json fusion_server_format_embeddings_response_oaicompat(
        const fusion_server_json & request,
        const std::string & model_name,
        const fusion_server_json & embeddings,
        bool use_base64) {
    fusion_server_json data = fusion_server_json::array();
    int32_t n_tokens = 0;
    int i = 0;
    for (const auto & elem : embeddings) {
        fusion_server_json embedding_obj;

        if (use_base64) {
            const auto& vec = fusion_server_json_value(elem, "embedding", fusion_server_json::array()).get<std::vector<float>>();
            const char* data_ptr = reinterpret_cast<const char*>(vec.data());
            size_t data_size = vec.size() * sizeof(float);
            embedding_obj = {
                {"embedding", base64::encode(data_ptr, data_size)},
                {"index", i++},
                {"object", "embedding"},
                {"encoding_format", "base64"}
            };
        } else {
            embedding_obj = {
                {"embedding", fusion_server_json_value(elem, "embedding", fusion_server_json::array())},
                {"index", i++},
                {"object", "embedding"}
            };
        }
        data.push_back(embedding_obj);

        n_tokens += fusion_server_json_value(elem, "tokens_evaluated", 0);
    }

    fusion_server_json res = fusion_server_json {
        {"model", fusion_server_json_value(request, "model", model_name)},
        {"object", "list"},
        {"usage", fusion_server_json {
            {"prompt_tokens", n_tokens},
            {"total_tokens", n_tokens}
        }},
        {"data", data}
    };

    return res;
}
fusion_server_json fusion_server_format_response_rerank(
        const fusion_server_json & request,
        const std::string & model_name,
        const fusion_server_json & ranks,
        bool is_tei_format,
        std::vector<std::string> & texts,
        int top_n) {
    int32_t n_tokens = 0;
    bool return_text = is_tei_format && fusion_server_json_value(request, "return_text", false);
    std::vector<fusion_server_json> elements; // Temporary vector to hold unsorted elements
    std::string score_label = is_tei_format ? "score" : "relevance_score";
    for (const auto & rank : ranks) {
        int index = fusion_server_json_value(rank, "index", 0);
        fusion_server_json elem = fusion_server_json{
            {"index", index},
            {score_label, fusion_server_json_value(rank, "score", 0.0)},
        };
        n_tokens += fusion_server_json_value(rank, "tokens_evaluated", 0);
        if (return_text) {
            elem["text"] = std::move(texts[index]);
        }
        elements.push_back(elem);
    }

    std::sort(elements.begin(), elements.end(), [score_label](const fusion_server_json& a, const fusion_server_json& b) {
        return fusion_server_json_value(a, score_label, 0.0) > fusion_server_json_value(b, score_label, 0.0);
    });

    elements.resize(std::min(top_n, (int)elements.size()));
    fusion_server_json results = elements;

    if (is_tei_format) return results;

    fusion_server_json res = fusion_server_json{
        {"model", fusion_server_json_value(request, "model", model_name)},
        {"object", "list"},
        {"usage", fusion_server_json{
            {"prompt_tokens", n_tokens},
            {"total_tokens", n_tokens}
        }},
        {"results", results}
    };

    return res;
}
fusion_model_tokens fusion_server_format_prompt_infill(
        const fusion_model_vocab * vocab,
        const fusion_server_json & input_prefix,
        const fusion_server_json & input_suffix,
        const fusion_server_json & input_extra,
        const int n_batch,
        const int n_predict,
        const int n_ctx,
        const bool spm_infill,
        const fusion_model_tokens & tokens_prompt,
        const std::string & project_name,
        const std::string & current_filename,
        const int fim_prefix_ratio
    ) {
    // NOT-IMPLEMENTED-TRACKED[E-060]: allocation-heavy by construction (one
    // tokenize per extra chunk); optimizing needs a streaming tokenize API
    // that does not exist in the shim - blocked on that surface.

    // use FIM repo-level pattern:
    // ref: https://arxiv.org/pdf/2409.12186
    //
    // [FIM_REP]myproject
    // [FIM_SEP]filename0
    // extra chunk 0
    // [FIM_SEP]filename1
    // extra chunk 1
    // ...
    // [FIM_SEP]filename
    // [FIM_PRE]prefix[FIM_SUF]suffix[FIM_MID]prompt
    //
    fusion_model_tokens extra_tokens;
    extra_tokens.reserve(n_ctx);

    auto tokens_prefix = fusion_server_tokenize_mixed(vocab, input_prefix, false, false);
    auto tokens_suffix = fusion_server_tokenize_mixed(vocab, input_suffix, false, false);

    if (fusion_model_vocab_fim_rep(vocab) != FUSION_MODEL_TOKEN_NULL) {
        const auto k_fim_repo = fusion_common_tokenize(vocab, project_name + "\n", false, false);

        extra_tokens.push_back(fusion_model_vocab_fim_rep(vocab));
        extra_tokens.insert(extra_tokens.end(), k_fim_repo.begin(), k_fim_repo.end());
    }
    for (const auto & chunk : input_extra) {
        // { "text": string, "filename": string }
        const std::string text     = fusion_server_json_value(chunk, "text",     std::string());
        const std::string filename = fusion_server_json_value(chunk, "filename", std::string("tmp"));

        if (fusion_model_vocab_fim_sep(vocab) != FUSION_MODEL_TOKEN_NULL) {
            const auto k_fim_file = fusion_common_tokenize(vocab, filename + "\n", false, false);

            extra_tokens.insert(extra_tokens.end(), fusion_model_vocab_fim_sep(vocab));
            extra_tokens.insert(extra_tokens.end(), k_fim_file.begin(), k_fim_file.end());
        } else {
            // chunk separator in binary form to avoid confusing the AI
            static const char k_chunk_prefix_str[] = {0x0a, 0x0a, 0x2d, 0x2d, 0x2d, 0x20, 0x73, 0x6e, 0x69, 0x70, 0x70, 0x65, 0x74, 0x20, 0x2d, 0x2d, 0x2d, 0x0a, 0x0a, 0x00};
            static const auto k_chunk_prefix_tokens = fusion_common_tokenize(vocab, k_chunk_prefix_str, false, false);

            extra_tokens.insert(extra_tokens.end(), k_chunk_prefix_tokens.begin(), k_chunk_prefix_tokens.end());
        }

        const auto chunk_tokens = fusion_common_tokenize(vocab, text, false, false);
        extra_tokens.insert(extra_tokens.end(), chunk_tokens.begin(), chunk_tokens.end());
    }

    if (fusion_model_vocab_fim_sep(vocab) != FUSION_MODEL_TOKEN_NULL) {
        const auto k_fim_file = fusion_common_tokenize(vocab, current_filename + "\n", false, false);

        extra_tokens.insert(extra_tokens.end(), fusion_model_vocab_fim_sep(vocab));
        extra_tokens.insert(extra_tokens.end(), k_fim_file.begin(), k_fim_file.end());
    }

    // pick FIM context to fit in a batch (prefix:suffix = fim_prefix_ratio:1)
    const int prefix_ratio = std::max(0, fim_prefix_ratio);
    const int n_prefix_take = std::min<int>(tokens_prefix.size(),                prefix_ratio*(n_batch/4));
    const int n_suffix_take = std::min<int>(tokens_suffix.size(), std::max<int>(0, (n_batch/4) - (2 + tokens_prompt.size())));

    FUSION_SRV_DBG("n_prefix_take = %d, n_suffix_take = %d, total = %d\n", n_prefix_take, n_suffix_take, (n_prefix_take + n_suffix_take));

    // fill the rest of the context with extra chunks
    const int n_extra_take = std::min<int>(std::max<int>(0, n_ctx - (n_batch) - 2*n_predict), extra_tokens.size());

    tokens_prefix.erase(tokens_prefix.begin(), tokens_prefix.begin() + tokens_prefix.size() - n_prefix_take);
    tokens_suffix.resize(n_suffix_take);

    tokens_prefix.insert(tokens_prefix.begin(), fusion_model_vocab_fim_pre(vocab));
    tokens_prefix.insert(tokens_prefix.end(),   tokens_prompt.begin(), tokens_prompt.end());
    tokens_suffix.insert(tokens_suffix.begin(), fusion_model_vocab_fim_suf(vocab));

    auto embd_inp = spm_infill ? tokens_suffix : tokens_prefix;
    auto embd_end = spm_infill ? tokens_prefix : tokens_suffix;

    if (fusion_model_vocab_get_add_bos(vocab)) {
        embd_inp.insert(embd_inp.begin(), fusion_model_vocab_bos(vocab));
    }

    FUSION_SRV_DBG("extra: n_ctx = %d, n_extra_take = %d, n_extra = %d\n", n_ctx, n_extra_take, (int) extra_tokens.size());

    // put the extra context before the FIM prefix
    embd_inp.insert(embd_inp.begin(), extra_tokens.end() - n_extra_take, extra_tokens.end());

    embd_inp.insert(embd_inp.end(), embd_end.begin(), embd_end.end());
    embd_inp.push_back(fusion_model_vocab_fim_mid(vocab));

    return embd_inp;
}
std::string fusion_server_format_rerank_template(
        const std::string & tmpl,
        const std::string & query,
        const std::string & doc) {
    std::string prompt;
    prompt.reserve(tmpl.size());
    for (size_t pos = 0; pos < tmpl.size();) {
        if (tmpl.compare(pos, 7, "{query}") == 0) {
            prompt += query;
            pos += 7;
        } else if (tmpl.compare(pos, 10, "{document}") == 0) {
            prompt += doc;
            pos += 10;
        } else {
            prompt += tmpl[pos++];
        }
    }
    return prompt;
}
