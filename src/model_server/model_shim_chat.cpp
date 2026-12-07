// FUSION-SERVER-SHIM (L3 debt): stub chat templates behind
// model_shim_chat.h. Rendering is a plain "role: content" transcript; the
// real template engine belongs to the common slice (L5).

#include "model_shim_chat.h"

namespace {

std::string render_msg_plain(const fusion_common_chat_msg & msg) {
    std::string out = msg.role;
    out += ": ";
    out += msg.render_content();
    out += "\n";
    return out;
}

fusion_common_chat_prompt render_plain(const std::vector<fusion_common_chat_msg> & messages, bool add_generation_prompt) {
    fusion_common_chat_prompt prompt;
    for (const auto & msg : messages) {
        prompt.append(render_msg_plain(msg), FUSION_COMMON_CHAT_MARK_INPUT);
    }
    if (add_generation_prompt) {
        prompt.append("assistant:", 0);
    }
    return prompt;
}

} // namespace

// ---------------------------------------------------------------------------
// msg helpers
// ---------------------------------------------------------------------------

fusion_common_json fusion_common_chat_msg::to_json_oaicompat(bool concat_typed_text) const {
    fusion_common_json out = fusion_common_json::object();
    out["role"] = role;
    if (!content_parts.empty() && !concat_typed_text) {
        fusion_common_json parts = fusion_common_json::array();
        for (const auto & part : content_parts) {
            fusion_common_json p = fusion_common_json::object();
            p["type"] = part.type;
            if (part.type == "text") {
                p["text"] = part.text;
            }
            parts.push_back(p);
        }
        out["content"] = parts;
    } else {
        out["content"] = content;
    }
    if (!reasoning_content.empty()) {
        out["reasoning_content"] = reasoning_content;
    }
    if (!tool_name.empty()) {
        out["name"] = tool_name;
    }
    if (!tool_calls.empty()) {
        fusion_common_json calls = fusion_common_json::array();
        for (const auto & call : tool_calls) {
            fusion_common_json c = fusion_common_json::object();
            c["id"] = call.id;
            c["type"] = "function";
            c["function"] = {{"name", call.name}, {"arguments", call.arguments}};
            calls.push_back(c);
        }
        out["tool_calls"] = calls;
    }
    return out;
}

std::string fusion_common_chat_msg::render_content(const std::string & delimiter) const {
    if (!content_parts.empty()) {
        std::string out;
        for (const auto & part : content_parts) {
            if (!out.empty() && part.type == "text") {
                out += delimiter;
            }
            out += part.text;
        }
        return out;
    }
    return content;
}

std::vector<fusion_common_chat_msg_diff> fusion_common_chat_msg_diff::compute_diffs(const fusion_common_chat_msg & msg_prv, const fusion_common_chat_msg & msg_new) {
    std::vector<fusion_common_chat_msg_diff> diffs;
    fusion_common_chat_msg_diff diff;
    if (msg_new.content.size() >= msg_prv.content.size() && msg_new.content.rfind(msg_prv.content, 0) == 0) {
        diff.content_delta = msg_new.content.substr(msg_prv.content.size());
    } else {
        diff.content_delta = msg_new.content;
    }
    if (msg_new.reasoning_content.size() >= msg_prv.reasoning_content.size() &&
        msg_new.reasoning_content.rfind(msg_prv.reasoning_content, 0) == 0) {
        diff.reasoning_content_delta = msg_new.reasoning_content.substr(msg_prv.reasoning_content.size());
    } else {
        diff.reasoning_content_delta = msg_new.reasoning_content;
    }
    if (!msg_new.tool_calls.empty()) {
        diff.tool_call_index = msg_prv.tool_calls.empty() ? 0 : msg_prv.tool_calls.size() - 1;
        diff.tool_call_delta = msg_new.tool_calls.back();
    }
    diffs.push_back(std::move(diff));
    return diffs;
}

fusion_common_chat_role fusion_common_chat_role_from_string(const std::string & role) {
    if (role == "system") {
        return FUSION_COMMON_CHAT_ROLE_SYSTEM;
    }
    if (role == "assistant") {
        return FUSION_COMMON_CHAT_ROLE_ASSISTANT;
    }
    if (role == "user") {
        return FUSION_COMMON_CHAT_ROLE_USER;
    }
    if (role == "tool") {
        return FUSION_COMMON_CHAT_ROLE_TOOL;
    }
    return FUSION_COMMON_CHAT_ROLE_UNKNOWN;
}

const char * fusion_common_chat_role_to_string(fusion_common_chat_role role) {
    switch (role) {
        case FUSION_COMMON_CHAT_ROLE_SYSTEM:   return "system";
        case FUSION_COMMON_CHAT_ROLE_ASSISTANT: return "assistant";
        case FUSION_COMMON_CHAT_ROLE_USER:     return "user";
        case FUSION_COMMON_CHAT_ROLE_TOOL:     return "tool";
        default:                               return "unknown";
    }
}

void fusion_common_chat_msg_delimiters::tokenize(const fusion_model_vocab *) {}

fusion_common_chat_msg_spans fusion_common_chat_msg_delimiters::split(const fusion_model_tokens &, const std::map<size_t, size_t> &) const {
    return {};
}

// ---------------------------------------------------------------------------
// chat input / prompt (honest byte-level implementations)
// ---------------------------------------------------------------------------

void fusion_common_chat_input::append(const std::string & piece, fusion_model_token token) {
    text += piece;
    tokens.insert(tokens.end(), piece.size(), token);
}

void fusion_common_chat_input::append(const fusion_common_chat_input & chunk) {
    text += chunk.text;
    tokens.insert(tokens.end(), chunk.tokens.begin(), chunk.tokens.end());
}

void fusion_common_chat_input::prepend(const std::string & prefix) {
    text = prefix + text;
    tokens.insert(tokens.begin(), prefix.size(), FUSION_MODEL_TOKEN_NULL);
}

void fusion_common_chat_input::prepend(const fusion_common_chat_input & prefix) {
    text = prefix.text + text;
    tokens.insert(tokens.begin(), prefix.tokens.begin(), prefix.tokens.end());
}

void fusion_common_chat_input::truncate(size_t pos) {
    text.resize(pos);
    tokens.resize(std::min(pos, tokens.size()));
}

fusion_common_chat_input fusion_common_chat_input::substr(size_t pos, size_t n) const {
    fusion_common_chat_input out;
    out.text = text.substr(pos, n);
    size_t end = std::min(text.size(), pos + n);
    if (pos < tokens.size()) {
        out.tokens.assign(tokens.begin() + (ptrdiff_t) pos, tokens.begin() + (ptrdiff_t) std::min(end, tokens.size()));
    }
    out.tokens.resize(out.text.size(), FUSION_MODEL_TOKEN_NULL);
    return out;
}

fusion_common_chat_input fusion_common_chat_input_tokenize(const fusion_model_vocab *, const std::string & text) {
    return fusion_common_chat_input(text);
}

std::string fusion_common_chat_prompt::str() const {
    std::string out;
    for (const auto & part : parts) {
        out += part.text;
    }
    return out;
}

void fusion_common_chat_prompt::append(const std::string & text, uint32_t mark) {
    parts.push_back({text, mark});
}

void fusion_common_chat_prompt::replace_last(const std::string & from, const std::string & to) {
    for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
        size_t pos = it->text.rfind(from);
        if (pos != std::string::npos) {
            it->text.replace(pos, from.size(), to);
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// templates (stubs)
// ---------------------------------------------------------------------------

struct fusion_common_chat_templates {
    fusion_common_chat_template tmpl;
    bool explicit_template = false;
};

bool fusion_common_chat_verify_template(const std::string &, bool) {
    return true;
}

void fusion_common_chat_templates_free(fusion_common_chat_templates * tmpls) {
    delete tmpls;
}

fusion_common_chat_templates_ptr fusion_common_chat_templates_init(const fusion_model *, const std::string & chat_template_override,
                                                                   const std::string & bos_token_override, const std::string & eos_token_override) {
    auto * tmpls = new fusion_common_chat_templates();
    tmpls->explicit_template = !chat_template_override.empty();
    tmpls->tmpl = fusion_common_chat_template(chat_template_override, bos_token_override, eos_token_override);
    return fusion_common_chat_templates_ptr(tmpls);
}

void fusion_common_chat_templates_set_specials(fusion_common_chat_templates *, fusion_common_peg_tokens) {}

bool fusion_common_chat_templates_was_explicit(const fusion_common_chat_templates * tmpls) {
    return tmpls != nullptr && tmpls->explicit_template;
}

std::string fusion_common_chat_templates_source(const fusion_common_chat_templates * tmpls, const std::string &) {
    return tmpls ? tmpls->tmpl.source() : std::string();
}

fusion_common_chat_params fusion_common_chat_templates_apply(const fusion_common_chat_templates *, const fusion_common_chat_templates_inputs & inputs) {
    fusion_common_chat_params out;
    out.prompt = render_plain(inputs.messages, inputs.add_generation_prompt);
    out.grammar = inputs.grammar;
    out.generation_prompt = "assistant:";
    return out;
}

std::string fusion_common_chat_format_single(const fusion_common_chat_templates *, const std::vector<fusion_common_chat_msg> & past_msg,
                                             const fusion_common_chat_msg & new_msg, bool add_ass, bool) {
    std::string out;
    for (const auto & msg : past_msg) {
        out += render_msg_plain(msg);
    }
    out += render_msg_plain(new_msg);
    if (add_ass) {
        out += "assistant:";
    }
    return out;
}

std::string fusion_common_chat_format_example(const fusion_common_chat_templates *, bool, const std::map<std::string, std::string> &) {
    return "";
}

const char * fusion_common_chat_format_name(fusion_common_chat_format format) {
    switch (format) {
        case FUSION_COMMON_CHAT_FORMAT_CONTENT_ONLY:   return "content_only";
        case FUSION_COMMON_CHAT_FORMAT_PEG_SIMPLE:     return "peg_simple";
        case FUSION_COMMON_CHAT_FORMAT_PEG_NATIVE:     return "peg_native";
        case FUSION_COMMON_CHAT_FORMAT_PEG_GEMMA4:     return "peg_gemma4";
        case FUSION_COMMON_CHAT_FORMAT_PEG_MINIMAX_M3: return "peg_minimax_m3";
        default:                                       return "unknown";
    }
}

fusion_common_chat_msg fusion_common_chat_parse(const fusion_common_chat_input & input, bool, const fusion_common_chat_parser_params &) {
    fusion_common_chat_msg msg;
    msg.role = "assistant";
    msg.content = input.text;
    return msg;
}

fusion_common_chat_msg fusion_common_chat_peg_parse(const fusion_common_peg_arena &, const fusion_common_chat_input & input, bool, const fusion_common_chat_parser_params &) {
    return fusion_common_chat_parse(input, false, {});
}

bool fusion_common_chat_templates_support_enable_thinking(const fusion_common_chat_templates *) {
    return false;
}

fusion_common_json fusion_common_chat_templates_get_caps(const fusion_common_chat_templates *) {
    // Honest capability set for the plain-transcript renderer: string
    // content only, no tools/reasoning/preserve support. Every key the
    // server reads with .at() must be present (context init, chat task
    // conversion and reasoning-effort handling), so the full set is
    // reported rather than an empty object.
    return fusion_common_json{
        {"supports_string_content", true},
        {"supports_typed_content", false},
        {"supports_tools", false},
        {"supports_tool_calls", false},
        {"supports_parallel_tool_calls", false},
        {"supports_system_role", false},
        {"supports_preserve_reasoning", false},
        {"supports_reasoning_effort", false},
        {"supports_object_arguments", false},
        {"reasoning_effort_levels", fusion_common_json::array()},
        {"reasoning_effort_rejected", fusion_common_json::array()},
    };
}

// ---------------------------------------------------------------------------
// session (stub render + plain feed)
// ---------------------------------------------------------------------------

fusion_common_chat_session::fusion_common_chat_session(const fusion_common_chat_templates * tmpls, const fusion_model_vocab *,
                                                       const fusion_common_chat_templates_inputs & inputs,
                                                       const fusion_common_chat_session_params & params) {
    result.role = "assistant";
    templated = tmpls != nullptr;
    media_marker_text = params.media_marker;
    prompt_parts = render_plain(inputs.messages, inputs.add_generation_prompt);
    generation_prompt_text = "assistant:";
    grammar_text = inputs.grammar;
    parser_params.format = FUSION_COMMON_CHAT_FORMAT_CONTENT_ONLY;
}

void fusion_common_chat_session::apply_sampling(fusion_common_params_sampling & sampling) const {
    if (!grammar_text.empty()) {
        sampling.grammar = fusion_common_grammar(FUSION_COMMON_GRAMMAR_TYPE_USER, grammar_text);
    }
    sampling.grammar_lazy = grammar_lazy;
    sampling.grammar_triggers = grammar_triggers;
    sampling.preserved_tokens = preserved_tokens;
    sampling.generation_prompt = generation_prompt_text;
}

const fusion_common_chat_msg & fusion_common_chat_session::feed(const fusion_common_chat_input & chunk) {
    input.append(chunk);
    result.content = input.text;
    return result;
}

const fusion_common_chat_msg & fusion_common_chat_session::finish(const fusion_common_chat_input & chunk) {
    if (!chunk.empty()) {
        feed(chunk);
    }
    finished = true;
    return result;
}

// ---------------------------------------------------------------------------
// reasoning format + oai compat parsing (basic honest versions)
// ---------------------------------------------------------------------------

const char * fusion_common_reasoning_format_name(fusion_common_reasoning_format format) {
    switch (format) {
        case FUSION_COMMON_REASONING_FORMAT_NONE:            return "none";
        case FUSION_COMMON_REASONING_FORMAT_AUTO:            return "auto";
        case FUSION_COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY: return "deepseek_legacy";
        case FUSION_COMMON_REASONING_FORMAT_DEEPSEEK:        return "deepseek";
        default:                                             return "unknown";
    }
}

fusion_common_reasoning_format fusion_common_reasoning_format_from_name(const std::string & format) {
    if (format == "none") {
        return FUSION_COMMON_REASONING_FORMAT_NONE;
    }
    if (format == "auto") {
        return FUSION_COMMON_REASONING_FORMAT_AUTO;
    }
    if (format == "deepseek_legacy") {
        return FUSION_COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY;
    }
    if (format == "deepseek") {
        return FUSION_COMMON_REASONING_FORMAT_DEEPSEEK;
    }
    return FUSION_COMMON_REASONING_FORMAT_NONE;
}

fusion_common_chat_tool_choice fusion_common_chat_tool_choice_parse_oaicompat(const fusion_common_json & tool_choice, const std::vector<fusion_common_chat_tool> &) {
    fusion_common_chat_tool_choice choice;
    if (tool_choice.is_string()) {
        std::string v = tool_choice.get<std::string>();
        if (v == "none") {
            choice.mode = FUSION_COMMON_CHAT_TOOL_CHOICE_NONE;
        } else if (v == "required") {
            choice.mode = FUSION_COMMON_CHAT_TOOL_CHOICE_REQUIRED;
        }
        return choice;
    }
    if (tool_choice.is_object() && tool_choice.contains("function")) {
        choice.mode = FUSION_COMMON_CHAT_TOOL_CHOICE_REQUIRED;
        const auto & fn = tool_choice.at("function");
        if (fn.contains("name") && fn.at("name").is_string()) {
            choice.allowed = {fn.at("name").get<std::string>()};
        }
    }
    return choice;
}

std::vector<fusion_common_chat_msg> fusion_common_chat_msgs_parse_oaicompat(const fusion_common_json & messages) {
    std::vector<fusion_common_chat_msg> out;
    if (!messages.is_array()) {
        return out;
    }
    for (const auto & item : messages) {
        fusion_common_chat_msg msg;
        if (item.contains("role") && item.at("role").is_string()) {
            msg.role = item.at("role").get<std::string>();
        }
        if (item.contains("tool_call_id") && item.at("tool_call_id").is_string()) {
            msg.tool_call_id = item.at("tool_call_id").get<std::string>();
        }
        if (item.contains("name") && item.at("name").is_string()) {
            msg.tool_name = item.at("name").get<std::string>();
        }
        if (item.contains("reasoning_content") && item.at("reasoning_content").is_string()) {
            msg.reasoning_content = item.at("reasoning_content").get<std::string>();
        }
        if (item.contains("content")) {
            const auto & content = item.at("content");
            if (content.is_string()) {
                msg.content = content.get<std::string>();
            } else if (content.is_array()) {
                for (const auto & part : content) {
                    fusion_common_chat_msg_content_part p;
                    if (part.contains("type") && part.at("type").is_string()) {
                        p.type = part.at("type").get<std::string>();
                        if (p.type == "image_url" || p.type == "audio_url" || p.type == "input_audio" || p.type == "input_image") {
                            p.type = "media_marker";
                        }
                    }
                    if (part.contains("text") && part.at("text").is_string()) {
                        p.text = part.at("text").get<std::string>();
                    }
                    msg.content_parts.push_back(std::move(p));
                }
                msg.content = msg.render_content();
            }
        }
        if (item.contains("tool_calls") && item.at("tool_calls").is_array()) {
            for (const auto & call : item.at("tool_calls")) {
                fusion_common_chat_tool_call tc;
                if (call.contains("id") && call.at("id").is_string()) {
                    tc.id = call.at("id").get<std::string>();
                }
                if (call.contains("function")) {
                    const auto & fn = call.at("function");
                    if (fn.contains("name") && fn.at("name").is_string()) {
                        tc.name = fn.at("name").get<std::string>();
                    }
                    if (fn.contains("arguments")) {
                        tc.arguments = fn.at("arguments").is_string() ? fn.at("arguments").get<std::string>()
                                                                      : fn.at("arguments").dump();
                    }
                }
                msg.tool_calls.push_back(std::move(tc));
            }
        }
        out.push_back(std::move(msg));
    }
    return out;
}

std::vector<fusion_common_chat_tool> fusion_common_chat_tools_parse_oaicompat(const fusion_common_json & tools) {
    std::vector<fusion_common_chat_tool> out;
    if (!tools.is_array()) {
        return out;
    }
    for (const auto & item : tools) {
        fusion_common_chat_tool tool;
        const fusion_common_json * fn = &item;
        if (item.contains("function")) {
            fn = &item.at("function");
        }
        if (fn->contains("name") && fn->at("name").is_string()) {
            tool.name = fn->at("name").get<std::string>();
        }
        if (fn->contains("description") && fn->at("description").is_string()) {
            tool.description = fn->at("description").get<std::string>();
        }
        if (fn->contains("parameters")) {
            tool.parameters = fn->at("parameters").dump();
        }
        out.push_back(std::move(tool));
    }
    return out;
}

fusion_common_chat_continuation fusion_common_chat_continuation_parse(const fusion_common_json & value) {
    if (value.is_string()) {
        std::string v = value.get<std::string>();
        if (v == "auto") {
            return FUSION_COMMON_CHAT_CONTINUATION_AUTO;
        }
        if (v == "reasoning") {
            return FUSION_COMMON_CHAT_CONTINUATION_REASONING;
        }
        if (v == "content") {
            return FUSION_COMMON_CHAT_CONTINUATION_CONTENT;
        }
    }
    if (value.is_boolean() && value.get<bool>()) {
        return FUSION_COMMON_CHAT_CONTINUATION_AUTO;
    }
    return FUSION_COMMON_CHAT_CONTINUATION_NONE;
}

fusion_common_json fusion_common_chat_msgs_to_json_oaicompat(const std::vector<fusion_common_chat_msg> & msgs, bool concat_typed_text) {
    fusion_common_json out = fusion_common_json::array();
    for (const auto & msg : msgs) {
        out.push_back(msg.to_json_oaicompat(concat_typed_text));
    }
    return out;
}

fusion_common_json fusion_common_chat_tools_to_json_oaicompat(const std::vector<fusion_common_chat_tool> & tools) {
    fusion_common_json out = fusion_common_json::array();
    for (const auto & tool : tools) {
        fusion_common_json fn = fusion_common_json::object();
        fn["name"] = tool.name;
        fn["description"] = tool.description;
        fn["parameters"] = tool.parameters.empty() ? fusion_common_json::object() : fusion_common_json::parse(tool.parameters);
        fusion_common_json item = fusion_common_json::object();
        item["type"] = "function";
        item["function"] = fn;
        out.push_back(item);
    }
    return out;
}

fusion_common_json fusion_common_chat_tool_parameters(const fusion_common_json & function) {
    if (function.contains("parameters")) {
        return function.at("parameters");
    }
    return fusion_common_json::object();
}

fusion_common_chat_prompt_preset fusion_common_chat_get_asr_prompt(const fusion_common_chat_templates *, const std::string &, double, const std::string &) {
    return {};
}

std::string fusion_common_chat_get_tts_prompt(const fusion_common_chat_templates *, const std::string & text,
                                              const std::string &, const std::string &,
                                              const std::function<std::string(const std::string & word)> & g2p) {
    if (g2p != nullptr) {
        return g2p(text);
    }
    return text;
}

std::string fusion_common_chat_get_speech_system_prompt(const fusion_common_chat_templates *, const std::string &, const std::string &) {
    return "";
}
