// Adapted from the pinned upstream model-server sources (tools/server/server-schema.cpp @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#include "model_schema.h"

#include "model_shim_misc.h"

#include <unordered_set>

namespace fusion_server_schema {

//
// the pinned upstream server-specific completion schema
//

std::vector<std::unique_ptr<fusion_server_field>> fusion_server_make_model_cmpl_schema(const fusion_common_params & params_base, fusion_server_task_params & params) {
    std::vector<std::unique_ptr<fusion_server_field>> fields;
    auto add = [&](fusion_server_field * f) {
        fields.emplace_back(f);
    };

    add((new fusion_server_field_bool("verbose", params.verbose))
        ->fusion_server_set_desc("Include __verbose field in the response with additional debug information"));

    add((new fusion_server_field_bool("timings_per_token", params.timings_per_token))
        ->fusion_server_set_desc("Include prompt processing and text generation speed information in each response"));

    add((new fusion_server_field_bool("stream", params.stream))
        ->fusion_server_set_desc("Allows receiving each predicted token in real-time instead of waiting for the completion to finish"));

    add((new fusion_server_field_nested("stream_options"))
        ->fusion_server_add_subfield((new fusion_server_field_bool("include_usage", params.include_usage))
            ->fusion_server_set_desc("Whether to include usage information in the stream"))
        ->fusion_server_set_desc("Additional options for streaming responses"));

    add((new fusion_server_field_bool("cache_prompt", params.cache_prompt))
        ->fusion_server_set_desc("Re-use KV cache from a previous request if possible. This way the common prefix does not have to be re-processed, only the suffix that differs between the requests"));

    add((new fusion_server_field_bool("return_tokens", params.return_tokens))
        ->fusion_server_set_desc("Return the raw generated token ids in the `tokens` field"));

    add((new fusion_server_field_bool("return_progress", params.return_progress))
        ->fusion_server_set_desc("Include prompt processing progress events in stream mode"));

    add((new fusion_server_field_num("sse_ping_interval", params.sse_ping_interval))
        ->fusion_server_set_hard_limits(-1, INT32_MAX)
        ->fusion_server_set_desc("Interval in seconds between SSE comment pings emitted while the stream stays silent, -1 disables pings"));

    add((new fusion_server_field_num("n_predict", params.n_predict))
        ->fusion_server_set_hard_limits(-1, INT32_MAX)
        ->fusion_server_add_alias("max_completion_tokens")
        ->fusion_server_add_alias("max_tokens")
        ->fusion_server_set_desc("Set the maximum number of tokens to predict. When 0, no tokens will be generated but the prompt is evaluated into the cache"));

    add((new fusion_server_field_num("n_indent", params.n_indent))
        ->fusion_server_set_hard_limits(0, INT32_MAX)
        ->fusion_server_set_desc("Specify the minimum line indentation for the generated text in number of whitespace characters. Useful for code completion tasks"));

    add((new fusion_server_field_num("n_keep", params.n_keep))
        ->fusion_server_set_hard_limits(-1, INT32_MAX)
        ->fusion_server_set_desc("Specify the number of tokens from the initial prompt to retain when context size is exceeded. Use -1 to retain all tokens from the prompt"));

    add((new fusion_server_field_num("n_discard", params.n_discard))
        ->fusion_server_set_hard_limits(0, INT32_MAX)
        ->fusion_server_set_desc("Number of tokens after n_keep that may be discarded when shifting context (0 = half context)"));

    add((new fusion_server_field_num("n_cmpl", params.n_cmpl))
        ->fusion_server_set_hard_limits(1, params_base.n_parallel)
        ->fusion_server_add_alias("n") // alias "n" as fallback (OpenAI completions API)
        ->fusion_server_set_desc("Number of completions to generate. If the input has multiple prompts, total outputs will be N prompts times n_cmpl"));

    add((new fusion_server_field_num("n_cache_reuse", params.n_cache_reuse))
        ->fusion_server_set_hard_limits(0, INT32_MAX)
        ->fusion_server_set_desc("Min chunk size to attempt reusing from the cache via KV shifting. See --cache-reuse arg"));

    add((new fusion_server_field_num("t_max_prompt_ms", params.t_max_prompt_ms))
        ->fusion_server_set_hard_limits(-1, std::numeric_limits<int64_t>::max())
        ->fusion_server_set_desc("Set a time limit in milliseconds for the prompt-processing phase. The timeout triggers if prompt processing exceeds this time, measured since prompt processing started"));

    add((new fusion_server_field_num("t_max_predict_ms", params.t_max_predict_ms))
        ->fusion_server_set_hard_limits(-1, std::numeric_limits<int64_t>::max())
        ->fusion_server_set_desc("Set a time limit in milliseconds for the prediction phase. The timeout triggers if generation exceeds this time (measured since the first token) and a newline has been generated. Useful for FIM applications"));

    add((new fusion_server_field_json("response_fields"))
        ->fusion_server_set_desc("A list of response fields to return. Missing fields are omitted without error. Fields with a slash are unnested (e.g. generation_settings/n_predict moves n_predict to the root)")
        ->fusion_server_set_handler([&](fusion_server_field_eval_context & ctx, const fusion_server_json & data) {
            ctx.params.response_fields = fusion_server_json_value(data, "response_fields", std::vector<std::string>());
        }));


    //
    // Sampling params
    //

    add((new fusion_server_field_num("top_k", params.sampling.top_k))
        ->fusion_server_set_limits(0, INT32_MAX)
        ->fusion_server_set_desc("Limit the next token selection to the K most probable tokens (0 = disabled)"));

    add((new fusion_server_field_num("top_p", params.sampling.top_p))
        ->fusion_server_set_limits(0.0f, 1.0f)
        ->fusion_server_set_desc("Limit the next token selection to a subset of tokens with cumulative probability above threshold P (1.0 = disabled)"));

    add((new fusion_server_field_num("min_p", params.sampling.min_p))
        ->fusion_server_set_limits(0.0f, 1.0f)
        ->fusion_server_set_desc("The minimum probability for a token to be considered, relative to the probability of the most likely token (0 = disabled)"));

    add((new fusion_server_field_num("top_n_sigma", params.sampling.top_n_sigma))
        ->fusion_server_set_desc("Keep tokens within n standard deviations of the top token logit (< 0 = disabled)"));

    add((new fusion_server_field_num("xtc_probability", params.sampling.xtc_probability))
        ->fusion_server_set_limits(0.0f, 1.0f)
        ->fusion_server_set_desc("Set the chance for token removal via XTC sampler (0 = disabled)"));

    add((new fusion_server_field_num("xtc_threshold", params.sampling.xtc_threshold))
        ->fusion_server_set_limits(0.0f, 1.0f)
        ->fusion_server_set_desc("Set a minimum probability threshold for tokens to be removed via XTC sampler (> 0.5 disables XTC)"));

    add((new fusion_server_field_num("typical_p", params.sampling.typ_p))
        // ->set_limits(0.0f, 1.0f) // what's the valid range?
        ->fusion_server_set_desc("Enable locally typical sampling with parameter p (1.0 = disabled)"));

    add((new fusion_server_field_num("temperature", params.sampling.temp))
        ->fusion_server_set_limits(0.0f, std::numeric_limits<float>::infinity())
        ->fusion_server_set_desc("Adjust the randomness of the generated text (0 = greedy)"));

    add((new fusion_server_field_num("dynatemp_range", params.sampling.dynatemp_range))
        ->fusion_server_set_desc("Dynamic temperature range. The final temperature will be in [temperature - range, temperature + range] (0 = disabled)"));

    add((new fusion_server_field_num("dynatemp_exponent", params.sampling.dynatemp_exponent))
        ->fusion_server_set_desc("Dynamic temperature exponent, controls how entropy maps to temperature"));

    add((new fusion_server_field_num("repeat_last_n", params.sampling.penalty_last_n))
        ->fusion_server_set_hard_limits(0, INT32_MAX)
        ->fusion_server_set_desc("Last n tokens to consider for penalizing repetition (0 = disabled)"));

    add((new fusion_server_field_num("repeat_penalty", params.sampling.penalty_repeat))
        ->fusion_server_add_alias("repetition_penalty")
        ->fusion_server_set_desc("Control the repetition of token sequences in the generated text (1.0 = disabled)"));

    add((new fusion_server_field_num("frequency_penalty", params.sampling.penalty_freq))
        ->fusion_server_set_desc("Repeat alpha frequency penalty (0 = disabled)"));

    add((new fusion_server_field_num("presence_penalty", params.sampling.penalty_present))
        ->fusion_server_set_desc("Repeat alpha presence penalty (0 = disabled)"));

    add((new fusion_server_field_num("dry_multiplier", params.sampling.dry_multiplier))
        ->fusion_server_set_desc("Set the DRY (Don't Repeat Yourself) repetition penalty multiplier (0 = disabled)"));

    add((new fusion_server_field_num("dry_base", params.sampling.dry_base))
        ->fusion_server_set_desc("Set the DRY repetition penalty base value (must be >= 1.0, any values < 1.0 will be replaced with the default value)")
        ->fusion_server_set_handler([&](fusion_server_field_eval_context & ctx, const fusion_server_json & data) {
            float v = data.at("dry_base").get<float>();
            ctx.params.sampling.dry_base = (v < 1.0f) ? params_base.sampling.dry_base : v;
        }));

    add((new fusion_server_field_num("dry_allowed_length", params.sampling.dry_allowed_length))
        ->fusion_server_set_hard_limits(0, INT32_MAX)
        ->fusion_server_set_desc("Tokens that extend repetition beyond this length receive exponentially increasing penalty: multiplier * base ^ (sequence_length - allowed_length)"));

    add((new fusion_server_field_num("dry_penalty_last_n", params.sampling.dry_penalty_last_n))
        ->fusion_server_set_hard_limits(0, INT32_MAX)
        ->fusion_server_set_desc("How many tokens to scan for repetitions (0 = disabled)"));

    add((new fusion_server_field_num("mirostat", params.sampling.mirostat))
        ->fusion_server_set_limits(0, 2)
        ->fusion_server_set_desc("Enable Mirostat sampling, controlling perplexity during text generation (0 = disabled, 1 = Mirostat, 2 = Mirostat 2.0)"));

    add((new fusion_server_field_num("mirostat_tau", params.sampling.mirostat_tau))
        ->fusion_server_set_desc("Set the Mirostat target entropy, parameter tau"));

    add((new fusion_server_field_num("mirostat_eta", params.sampling.mirostat_eta))
        ->fusion_server_set_desc("Set the Mirostat learning rate, parameter eta"));

    add((new fusion_server_field_num("adaptive_target", params.sampling.adaptive_target))
        ->fusion_server_set_limits(-std::numeric_limits<float>::max(), 1.0f)
        ->fusion_server_set_desc("Adaptive sampling target entropy (valid range 0.0 to 1.0; negative = disabled)"));

    add((new fusion_server_field_num("adaptive_decay", params.sampling.adaptive_decay))
        ->fusion_server_set_hard_limits(0.0f, 0.99f)
        ->fusion_server_set_desc("EMA decay for adaptive sampling; history approximates 1/(1-decay) tokens"));

    // seed is uint32_t; field_num uses int32_t so use a handler
    add((new fusion_server_field_num("seed", params.sampling.seed))
        ->fusion_server_set_desc("Set the random number generator (RNG) seed (-1 = random)"));

    add((new fusion_server_field_num("n_probs", params.sampling.n_probs))
        ->fusion_server_add_alias("logprobs") // use "logprobs" if "n_probs" wasn't provided
        ->fusion_server_set_desc("If greater than 0, output the probabilities of top N tokens for each generated token"));

    add((new fusion_server_field_num("min_keep", params.sampling.min_keep))
        ->fusion_server_set_hard_limits(0, INT32_MAX)
        ->fusion_server_set_desc("If greater than 0, force samplers to return at least N possible tokens"));

    add((new fusion_server_field_bool("backend_sampling", params.sampling.backend_sampling))
        ->fusion_server_set_desc("Use backend sampling instead of fusion model sampling"));

    add((new fusion_server_field_bool("post_sampling_probs", params.post_sampling_probs))
        ->fusion_server_set_desc("Return probabilities of top n_probs tokens after applying the sampling chain"));

    //
    // Speculative decoding params
    //

    // Draft-model based speculative parameters are adjustable per request.
    // (Ngram lookup parameters below remain disabled.)
    add((new fusion_server_field_num("speculative.n_max", params.speculative.draft.n_max))
        ->fusion_server_set_hard_limits(0, INT32_MAX)
        ->fusion_server_set_desc("Maximum number of tokens to draft during speculative decoding"));

    add((new fusion_server_field_num("speculative.n_min", params.speculative.draft.n_min))
        ->fusion_server_set_hard_limits(0, INT32_MAX)
        ->fusion_server_set_desc("Minimum number of draft tokens to use for speculative decoding"));

    add((new fusion_server_field_num("speculative.p_min", params.speculative.draft.p_min))
        ->fusion_server_set_hard_limits(0.0f, 1.0f)
        ->fusion_server_set_desc("Minimum speculative decoding probability for draft tokens (0 = greedy)"));


    add((new fusion_server_field_str("speculative.type"))
        ->fusion_server_set_desc("Speculative decoding method (for debugging and research purposes)")
        ->fusion_server_set_handler([&](fusion_server_field_eval_context & ctx, const fusion_server_json & data) {
            ctx.params.speculative.types = { fusion_common_speculative_type_from_name(data.at("speculative.type").get<std::string>()) };
        }));

    add((new fusion_server_field_num("speculative.ngram_size_n", params.speculative.ngram_simple.size_n))
        ->fusion_server_set_desc("Ngram size for lookup in ngram-based speculative decoding"));

    add((new fusion_server_field_num("speculative.ngram_size_m", params.speculative.ngram_simple.size_m))
        ->fusion_server_set_desc("Mgram size for speculative tokens in ngram-based speculative decoding"));

    add((new fusion_server_field_num("speculative.ngram_min_hits", params.speculative.ngram_simple.min_hits))
        ->fusion_server_set_desc("Minimum hits at ngram lookup for mgram to be proposed"));

    add((new fusion_server_field_json("lora"))
        ->fusion_server_set_desc("A list of LoRA adapters to apply to this request. Each entry must have `id` and `scale` fields. Adapters not listed default to scale 0.0")
        ->fusion_server_set_handler([&](fusion_server_field_eval_context & ctx, const fusion_server_json & data) {
            const auto & fusion_server_lora = data.at("lora");
            if (!fusion_server_lora.is_array()) {
                throw std::runtime_error("Error: 'lora' must be an array of objects with 'id' and 'scale' fields");
            }
            ctx.params.fusion_server_lora = fusion_server_parse_lora_request(fusion_server_lora);
        }));

    // sequence breakers for DRY
    // Currently, this is not compatible with TextGen WebUI, Koboldcpp and SillyTavern format
    // Ref: https://github.com/oobabooga/text-generation-webui/blob/d1af7a41ade7bd3c3a463bfa640725edb818ebaf/extensions/openai/typing.py#L39
    add((new fusion_server_field_json("dry_sequence_breakers"))
        ->fusion_server_set_desc("Specify an array of sequence breakers for DRY sampling. Only a JSON array of strings is accepted")
        ->fusion_server_set_handler([&](fusion_server_field_eval_context & ctx, const fusion_server_json & data) {
            ctx.params.sampling.dry_sequence_breakers = fusion_server_json_value(data, "dry_sequence_breakers", std::vector<std::string>());
            if (ctx.params.sampling.dry_sequence_breakers.empty()) {
                throw std::runtime_error("Error: dry_sequence_breakers must be a non-empty array of strings");
            }

            // each distinct breaker costs a full vocabulary scan at sampler init, so dedupe before counting
            std::unordered_set<std::string> seen;
            std::vector<std::string> unique_breakers;

            for (const auto & breaker : ctx.params.sampling.dry_sequence_breakers) {
                if (seen.insert(breaker).second) {
                    unique_breakers.push_back(breaker);
                }
            }

            if (unique_breakers.size() > FUSION_MODEL_DRY_MAX_SEQ_BREAKERS) {
                throw std::runtime_error(fusion_common_string_format(
                    "Error: dry_sequence_breakers must contain at most %d distinct entries", FUSION_MODEL_DRY_MAX_SEQ_BREAKERS));
            }

            ctx.params.sampling.dry_sequence_breakers = std::move(unique_breakers);
        }));

    // handle both "json_schema" and "grammar"
    add((new fusion_server_field_json("json_schema"))
        ->fusion_server_add_alias("grammar")
        ->fusion_server_set_desc("Set a JSON schema (json_schema) or GBNF grammar string (grammar) for constrained generation. json_schema takes precedence if both are provided")
        ->fusion_server_set_handler([&](fusion_server_field_eval_context & ctx, const fusion_server_json & data) {
            auto & params = ctx.params;
            if (data.contains("json_schema") && !data.contains("grammar")) {
                try {
                    auto schema                  = fusion_server_json_value(data, "json_schema", fusion_server_json::object());
                    if (schema.is_object() && schema.empty()) {
                        // an empty schema means any object
                        schema["type"] = "object";
                    }
                    FUSION_SRV_DBG("JSON schema: %s\n", schema.dump(2).c_str());
                    std::string grammar_str      = fusion_common_json_schema_to_grammar(schema);
                    FUSION_SRV_DBG("Converted grammar: %s\n", grammar_str.c_str());
                    params.sampling.grammar      = {FUSION_COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT, std::move(grammar_str)};
                } catch (const std::exception & e) {
                    throw std::runtime_error(std::string("\"json_schema\": ") + e.what());
                }
            } else {
                std::string grammar_str = fusion_server_json_value(data, "grammar", std::string());
                if (!grammar_str.empty()) {
                    // grammar_type key is set by the server when converting chat template grammars
                    std::string grammar_type = fusion_server_json_value(data, "grammar_type", std::string());
                    if (grammar_type == "tool_calls") {
                        params.sampling.grammar = {FUSION_COMMON_GRAMMAR_TYPE_TOOL_CALLS, std::move(grammar_str)};
                    } else {
                        // explicit grammar from the user (API field "grammar")
                        params.sampling.grammar = {FUSION_COMMON_GRAMMAR_TYPE_USER, std::move(grammar_str)};
                    }
                    FUSION_SRV_DBG("Grammar (%s): %s\n", grammar_type.c_str(), fusion_common_grammar_value(params.sampling.grammar).c_str());
                }
            }
        }));

    add((new fusion_server_field_bool("grammar_lazy", params.sampling.grammar_lazy))
        ->fusion_server_set_desc("Whether to apply grammar constraints lazily, only when triggered (instead of at every step)"));

    //
    // Chat parser params
    //

    add((new fusion_server_field_str("reasoning_format"))
        ->fusion_server_set_desc("Reasoning format for chain-of-thought models")
        ->fusion_server_set_handler([&](fusion_server_field_eval_context & ctx, const fusion_server_json & data) {
            ctx.params.reasoning_format = fusion_common_reasoning_format_from_name(data.at("reasoning_format").get<std::string>());
        }));

    add((new fusion_server_field_json("continue_final_message"))
        ->fusion_server_set_desc("Whether to continue the final message of the chat template")
        ->fusion_server_set_handler([&](fusion_server_field_eval_context &, const fusion_server_json & data) {
            fusion_common_chat_continuation_parse(data.at("continue_final_message"));
        }));

    add((new fusion_server_field_json("echo"))
        ->fusion_server_set_desc("Whether to include the continued assistant message in the output")
        ->fusion_server_set_handler([&](fusion_server_field_eval_context &, const fusion_server_json & data) {
            data.at("echo").get<bool>();
        }));

    //
    // Token-level fields (require vocab)
    //

    add((new fusion_server_field_json("preserved_tokens"))
        ->fusion_server_set_desc("List of token strings that must not be split during tokenization")
        ->fusion_server_set_handler([&](fusion_server_field_eval_context & ctx, const fusion_server_json & data) {
            fusion_common_sampling_add_preserved_tokens(ctx.params.sampling, ctx.vocab, data.at("preserved_tokens").get<std::vector<std::string>>());
        }));

    add((new fusion_server_field_json("grammar_triggers"))
        ->fusion_server_set_desc("List of strings or patterns that trigger grammar-constrained generation")
        ->fusion_server_set_handler([&](fusion_server_field_eval_context & ctx, const fusion_server_json & data) {
            std::vector<fusion_common_grammar_trigger> triggers;
            for (const auto & t : data.at("grammar_triggers")) {
                triggers.push_back(fusion_server_grammar_trigger(t).value);
            }
            fusion_common_sampling_add_grammar_triggers(ctx.params.sampling, ctx.vocab, std::move(triggers));
        }));

    add((new fusion_server_field_bool("reasoning_control", params.sampling.reasoning_control))
        ->fusion_server_set_desc("Create the budget sampler on demand so reasoning can be ended at runtime"));

    add((new fusion_server_field_num("reasoning_budget_tokens", params.sampling.reasoning_budget_tokens))
        ->fusion_server_set_hard_limits(-1, INT32_MAX)
        ->fusion_server_set_desc("Number of tokens in the reasoning budget (-1 = disabled)"));

    add((new fusion_server_field_str("reasoning_budget_start_tag"))
        ->fusion_server_set_desc("Token string marking the start of the reasoning budget section")
        ->fusion_server_set_handler([&](fusion_server_field_eval_context & ctx, const fusion_server_json & data) {
            FUSION_TENSOR_ASSERT(ctx.vocab != nullptr);
            ctx.params.sampling.reasoning_budget_start = fusion_common_tokenize(ctx.vocab, data.at("reasoning_budget_start_tag").get<std::string>(), false, true);
        }));

    add((new fusion_server_field_json("reasoning_budget_end_tags"))
        ->fusion_server_add_alias("reasoning_budget_end_tag")
        ->fusion_server_set_desc("Token strings marking the end of the reasoning budget section; the first is forced when the budget expires")
        ->fusion_server_set_handler([&](fusion_server_field_eval_context & ctx, const fusion_server_json & data) {
            FUSION_TENSOR_ASSERT(ctx.vocab != nullptr);
            ctx.params.sampling.reasoning_budget_end.clear();
            if (data.contains("reasoning_budget_end_tags")) {
                for (const auto & t : data.at("reasoning_budget_end_tags")) {
                    std::string tag = t.get<std::string>();
                    if (!tag.empty()) {
                        ctx.params.sampling.reasoning_budget_end.push_back(fusion_common_tokenize(ctx.vocab, tag, false, true));
                    }
                }
            } else if (data.contains("reasoning_budget_end_tag")) {
                std::string tag = data.at("reasoning_budget_end_tag").get<std::string>();
                if (!tag.empty()) {
                    ctx.params.sampling.reasoning_budget_end.push_back(fusion_common_tokenize(ctx.vocab, tag, false, true));
                }
            }
        }));

    add((new fusion_server_field_str("reasoning_budget_message"))
        ->fusion_server_set_desc("Message to prepend to the reasoning budget end tag when forcing it")
        ->fusion_server_set_handler([&](fusion_server_field_eval_context & ctx, const fusion_server_json & data) {
            FUSION_TENSOR_ASSERT(ctx.vocab != nullptr);
            if (!ctx.params.sampling.reasoning_budget_end.empty()) {
                fusion_model_tokens end_tag = ctx.params.sampling.reasoning_budget_end.front();
                std::string message = fusion_server_json_value(data, "reasoning_budget_message", std::string());
                if (!message.empty()) {
                    fusion_model_tokens message_tokens = fusion_common_tokenize(ctx.vocab, message, false, true);
                    end_tag.insert(end_tag.begin(), message_tokens.begin(), message_tokens.end());
                }
                ctx.params.sampling.reasoning_budget_forced = std::move(end_tag);
            }
        }));

    add((new fusion_server_field_json("logit_bias"))
        ->fusion_server_set_desc("Modify the likelihood of specific tokens. Accepts an array of [token, bias] pairs or an object mapping token to bias. Use false as bias to ban a token")
        ->fusion_server_set_handler([&](fusion_server_field_eval_context & ctx, const fusion_server_json & data) {
            FUSION_TENSOR_ASSERT(ctx.vocab != nullptr);
            ctx.params.sampling.logit_bias.clear();
            const auto & logit_bias = data.at("logit_bias");
            const int n_vocab = fusion_model_vocab_n_tokens(ctx.vocab);
            auto parse_bias = [](const fusion_server_json & v, float & bias) -> bool {
                if (v.is_number())                        { bias = v.get<float>(); return true; }
                if (v.is_boolean() && !v.get<bool>())     { bias = -INFINITY;      return true; }
                return false;
            };
            if (logit_bias.is_array()) {
                for (const auto & el : logit_bias) {
                    if (!el.is_array() || el.size() != 2) continue;
                    float bias;
                    if (!parse_bias(el[1], bias)) continue;
                    if (el[0].is_number_integer()) {
                        fusion_model_token tok = el[0].get<fusion_model_token>();
                        if (tok >= 0 && tok < n_vocab) ctx.params.sampling.logit_bias.push_back({tok, bias});
                    } else if (el[0].is_string()) {
                        for (auto tok : fusion_common_tokenize(ctx.vocab, el[0].get<std::string>(), false))
                            ctx.params.sampling.logit_bias.push_back({tok, bias});
                    }
                }
            } else if (logit_bias.is_object()) {
                for (const auto & el : logit_bias.items()) {
                    float bias;
                    if (!parse_bias(el.value(), bias)) continue;
                    char * end;
                    fusion_model_token tok = strtol(el.key().c_str(), &end, 10);
                    if (*end == 0) {
                        if (tok >= 0 && tok < n_vocab) ctx.params.sampling.logit_bias.push_back({tok, bias});
                    } else {
                        for (auto t : fusion_common_tokenize(ctx.vocab, el.key(), false))
                            ctx.params.sampling.logit_bias.push_back({t, bias});
                    }
                }
            }
        }));

    add((new fusion_server_field_bool("ignore_eos", params.sampling.ignore_eos))
        ->fusion_server_set_desc("Ignore the end-of-sequence token and continue generating")
        ->fusion_server_set_handler([&](fusion_server_field_eval_context & ctx, const fusion_server_json & data) {
            FUSION_TENSOR_ASSERT(ctx.logit_bias_eog != nullptr);
            ctx.params.sampling.ignore_eos = data.at("ignore_eos").get<bool>();
            if (ctx.params.sampling.ignore_eos && ctx.logit_bias_eog) {
                ctx.params.sampling.logit_bias.insert(
                    ctx.params.sampling.logit_bias.end(),
                    ctx.logit_bias_eog->begin(), ctx.logit_bias_eog->end());
            }
        }));

    add((new fusion_server_field_json("stop"))
        ->fusion_server_set_desc("Specify stopping strings. Generation stops when one is produced, and the string is not included in the output")
        ->fusion_server_set_handler([&](fusion_server_field_eval_context & ctx, const fusion_server_json & data) {
            ctx.params.antiprompt.clear();
            const auto & stop = data.at("stop");
            if (stop.is_array()) {
                for (const auto & word : stop) {
                    if (!word.empty() && word != "") ctx.params.antiprompt.push_back(word);
                }
            } else if (stop.is_string() && stop != "") {
                ctx.params.antiprompt.push_back(stop.get<std::string>());
            }
            // fall back to CLI defaults if the request provided no effective stop strings
            if (ctx.params.antiprompt.empty()) {
                ctx.params.antiprompt = params_base.antiprompt;
            }
        }));

    add((new fusion_server_field_json("samplers"))
        ->fusion_server_set_desc("The order in which samplers are applied. An array of sampler type names, or a single string of sampler chars")
        ->fusion_server_set_handler([&](fusion_server_field_eval_context & ctx, const fusion_server_json & data) {
            const auto & samplers = data.at("samplers");
            if (samplers.is_array()) {
                ctx.params.sampling.samplers = fusion_common_sampler_types_from_names(samplers.get<std::vector<std::string>>());
            } else if (samplers.is_string()) {
                ctx.params.sampling.samplers = fusion_common_sampler_types_from_chars(samplers.get<std::string>());
            }
        }));

    return fields;
}

fusion_server_task_params fusion_server_eval_model_cmpl_schema(
                const fusion_model_vocab * vocab,
                const fusion_common_params & params_base,
                const std::vector<fusion_model_logit_bias> & logit_bias_eog,
                const fusion_server_json & data) {
    fusion_server_task_params params;

    // Sampling parameter defaults are loaded from the global server context (but individual requests can still override them)
    params.sampling      = params_base.sampling;
    params.speculative   = params_base.speculative;
    params.n_keep        = params_base.n_keep;
    params.n_predict     = params_base.n_predict;
    params.n_cache_reuse = params_base.n_cache_reuse;
    params.cache_prompt  = params_base.cache_prompt;
    params.antiprompt    = params_base.antiprompt;
    params.sse_ping_interval = params_base.sse_ping_interval;

    // enabling this will output extra debug information in the HTTP responses from the server
    params.verbose       = params_base.verbosity > 9;

    params.reasoning_format = params_base.reasoning_format;

    // create context and schema
    fusion_server_field_eval_context ctx(params);
    ctx.vocab          = vocab;
    ctx.logit_bias_eog = &logit_bias_eog;

    auto schema = fusion_server_make_model_cmpl_schema(params_base, params);

    // eval all fields in the schema
    for (const auto & f : schema) {
        f->fusion_server_eval(ctx, data);
    }

    // debugging
    {
        auto budget = params.sampling.reasoning_budget_tokens;
        FUSION_SRV_DBG("reasoning budget: tokens=%d, generation_prompt='%s', start=%zu toks, end=%zu seqs, forced=%zu toks\n",
                budget, params.sampling.generation_prompt.c_str(),
                params.sampling.reasoning_budget_start.size(),
                params.sampling.reasoning_budget_end.size(),
                params.sampling.reasoning_budget_forced.size());
    }

    return params;
}

//
// TTS schema
//

std::vector<std::unique_ptr<fusion_server_field>> fusion_server_make_tts_schema(fusion_server_task & task) {
    std::vector<std::unique_ptr<fusion_server_field>> fields;
    auto add = [&](fusion_server_field * f) {
        fields.emplace_back(f);
    };

    add((new fusion_server_field_num("top_k", task.tts_inp.data.top_k))
        ->fusion_server_set_limits(0, INT32_MAX)
        ->fusion_server_set_desc("Top-k for the backbone sampler and the acoustic code predictor, 0 to use the defaults"));

    add((new fusion_server_field_num("top_p", task.tts_inp.data.top_p))
        ->fusion_server_set_limits(0.0f, 1.0f)
        ->fusion_server_set_desc("Top-p for the backbone sampler and the acoustic code predictor, 0.0 to use the defaults"));

    add((new fusion_server_field_num("temperature", task.tts_inp.data.temp))
        ->fusion_server_set_limits(0.0f, std::numeric_limits<float>::infinity())
        ->fusion_server_set_desc("Temperature for the backbone sampler and the audio frames, for models that support it, 0.0 = greedy"));

    add((new fusion_server_field_num("seed", task.tts_inp.data.seed))
        ->fusion_server_set_desc("RNG seed for the backbone sampler and the codec/vocoder (-1 = random)"));

    add((new fusion_server_field_num("speed", task.tts_inp.data.speed))
        ->fusion_server_set_desc("Speaking speed relative to a typical pace, for models that support it (1.0 = model default)"));

    add((new fusion_server_field_num("loudness", task.tts_inp.data.loudness))
        ->fusion_server_set_desc("Target loudness in LUFS, for models that support it (0.0 = model default)"));

    add((new fusion_server_field_num("cfg_scale", task.tts_inp.data.cfg_scale))
        ->fusion_server_set_desc("Classifier-free guidance scale of the audio codes, for models that support it (0.0 = model default, 1.0 = no guidance)"));

    add((new fusion_server_field_num("flow_steps", task.tts_inp.data.flow_steps))
        ->fusion_server_set_hard_limits(0, 1024)
        ->fusion_server_set_desc("Steps of the flow-matching ODE solver, for models that support it (0 = model default); fewer is faster, less accurate"));

    add((new fusion_server_field_num("n_predict", task.params.n_predict))
        ->fusion_server_set_hard_limits(-1, INT32_MAX)
        ->fusion_server_add_alias("max_tokens")
        ->fusion_server_set_desc("Max number of audio frames to generate"));

    add((new fusion_server_field_num("repeat_penalty", task.params.sampling.penalty_repeat))
        ->fusion_server_add_alias("repetition_penalty")
        ->fusion_server_set_desc("Repetition penalty applied to the backbone sampler over the whole generation"));

    add((new fusion_server_field_bool("stream", task.params.stream))
        ->fusion_server_set_desc("Stream the audio as it becomes available instead of waiting for the full generation"));

    return fields;
}

void fusion_server_eval_tts_schema(const fusion_common_params & params_base, fusion_server_task & task, const fusion_server_json & data) {
    // baseline defaults, individual requests can override them.
    // The 0/0/-1 sentinels below mean "not given": the backbone sampler then
    // keeps params_base values, and the audio side uses the model's own
    // gen_temp/gen_top_k hparams defaults (fusion_mtmd gen defaults) - so
    // per-model defaults already apply downstream; no per-model table here.
    task.params.sampling = params_base.sampling;
    task.params.sampling.penalty_repeat = 1.05f;
    task.params.n_predict = -1;
    task.tts_inp.data.top_k = 0;
    task.tts_inp.data.top_p = 0.0f;
    task.tts_inp.data.temp  = -1.0f; // not given: --temp for the backbone, model default for the audio
    task.tts_inp.data.seed  = params_base.sampling.seed;

    fusion_server_field_eval_context ctx(task.params);

    for (const auto & f : fusion_server_make_tts_schema(task)) {
        f->fusion_server_eval(ctx, data);
    }
}

//
// eval() implementations
//

static void fusion_server_handle_with_catch(const char * name, std::function<void()> func) {
    try {
        func();
    } catch (const std::exception & e) {
        throw std::invalid_argument(fusion_common_string_format("Field '%s': %s", name, e.what()));
    }
}

// treat a null value as absent so clients can send null to request the server default
static bool has_value(const fusion_server_json & data, const char * n) {
    return data.contains(n) && !data.at(n).is_null();
}

template <typename T>
void fusion_server_field_num<T>::fusion_server_eval(fusion_server_field_eval_context & ctx, const fusion_server_json & data) {
    for (const auto & n : name) {
        if (has_value(data, n)) {
            fusion_server_handle_with_catch(n, [&]() {
                if (custom_handler) {
                custom_handler(ctx, data);
                } else if (!is_hard_limit) {
                    val = std::max(min, std::min(max, data.at(n).template get<T>()));
                } else {
                    T tmp = data.at(n).template get<T>();
                    if (tmp < min || tmp > max) {
                        throw std::invalid_argument(std::string("Value must be between ") + std::to_string(min) + " <= value <= " + std::to_string(max) + ", but got " + std::to_string(tmp));
                    }
                    val = tmp;
                }
            });
            return;
        }
    }
}

void fusion_server_field_str::fusion_server_eval(fusion_server_field_eval_context & ctx, const fusion_server_json & data) {
    FUSION_TENSOR_ASSERT(custom_handler);
    for (const auto & n : name) {
        if (has_value(data, n)) {
            fusion_server_handle_with_catch(n, [&]() {
                custom_handler(ctx, data);
            });
            return;
        }
    }
}

void fusion_server_field_bool::fusion_server_eval(fusion_server_field_eval_context & ctx, const fusion_server_json & data) {
    for (const auto & n : name) {
        if (has_value(data, n)) {
            fusion_server_handle_with_catch(n, [&]() {
                if (custom_handler) {
                    custom_handler(ctx, data);
                } else {
                    val = data.at(n).get<bool>();
                }
            });
            return;
        }
    }
}

void fusion_server_field_json::fusion_server_eval(fusion_server_field_eval_context & ctx, const fusion_server_json & data) {
    FUSION_TENSOR_ASSERT(custom_handler);
    for (const auto & n : name) {
        if (has_value(data, n)) {
            fusion_server_handle_with_catch(n, [&]() {
                custom_handler(ctx, data);
            });
            return;
        }
    }
}

void fusion_server_field_nested::fusion_server_eval(fusion_server_field_eval_context & ctx, const fusion_server_json & data) {
    for (const auto & n : name) {
        if (data.contains(n) && data.at(n).is_object()) {
            for (auto & f : subfields) {
                f->fusion_server_eval(ctx, data.at(n));
            }
            return;
        }
    }
}

} // namespace server_schema
