// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/chat.cpp @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// Carries: message/tool data + OpenAI-compatible JSON conversions with the
// pinned logic, prompt/input part helpers, and the direct Jinja template
// application path (fusion_jinja lexer/parser/runtime + caps) producing
// the marked prompt parts and generation prompt. Deviations from the
// pinned file, all documented in fusion_chat.h: no automatic PEG parser
// generation, no legacy per-format renderers, no media-marker splitting
// (markers stay in the rendered text), and the caps-based message
// normalizer reduces to content-mode selection + system/developer role
// mapping. The parser-generation path is owned by the grammar slice.

#include "fusion/common/fusion_chat.h"

#include "fusion/common/fusion_common.h"
#include "fusion/common/fusion_log.h"
#include "fusion/common/fusion_schema_grammar.h"
#include "fusion/common/jinja/lexer.h"
#include "fusion/common/jinja/parser.h"

#include <algorithm>
#include <cctype>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <stdexcept>

static std::string fusion_string_diff(const std::string & last, const std::string & current) {
    if (last.empty()) {
        return current;
    }
    if (!string_starts_with(current, last)) {
        if (string_starts_with(last, current)) {
            return "";
        }
        throw std::runtime_error("Invalid diff: '" + last + "' not found at start of '" + current + "'");
    }
    return current.substr(last.size());
}

std::string fusion_chat_msg::render_content(const std::string & delimiter) const {
    if (!content.empty() && !content_parts.empty()) {
        throw std::runtime_error("Cannot specify both content and content_parts");
    }
    if (!content.empty()) {
        return content;
    }
    std::string text;
    for (const auto & part : content_parts) {
        if (part.type == "text") {
            if (!text.empty()) {
                text += delimiter;
            }
            text += part.text;
        }
    }
    return text;
}

fusion_chat_role fusion_chat_role_from_string(const std::string & role) {
    if (role == "system")    { return FUSION_CHAT_ROLE_SYSTEM;    }
    if (role == "assistant") { return FUSION_CHAT_ROLE_ASSISTANT; }
    if (role == "user")      { return FUSION_CHAT_ROLE_USER;      }
    if (role == "tool")      { return FUSION_CHAT_ROLE_TOOL;      }
    return FUSION_CHAT_ROLE_UNKNOWN;
}

const char * fusion_chat_role_to_string(fusion_chat_role role) {
    switch (role) {
        case FUSION_CHAT_ROLE_SYSTEM:    return "system";
        case FUSION_CHAT_ROLE_ASSISTANT: return "assistant";
        case FUSION_CHAT_ROLE_USER:      return "user";
        case FUSION_CHAT_ROLE_TOOL:      return "tool";
        case FUSION_CHAT_ROLE_UNKNOWN:   return "";
    }
    return "";
}

void fusion_chat_msg_delimiters::tokenize(const fusion_vocab * vocab, const fusion_vocab_ops * ops) {
    for (auto & d : delimiters) {
        d.tokens = fusion_tokenize(vocab, ops, d.delimiter, false, true);
    }
}

fusion_chat_msg_spans fusion_chat_msg_delimiters::split(const fusion_tokens & tokens, const std::map<size_t, size_t> & skips) const {
    std::vector<std::pair<fusion_chat_role, size_t>> matches;
    auto skip = skips.begin();
    for (size_t i = 0; i < tokens.size();) {
        if (skip != skips.end() && i == skip->first) {
            i += skip->second;
            ++skip;
            continue;
        }
        for (const auto & d : delimiters) {
            if (i + d.tokens.size() > tokens.size()) {
                continue;
            }
            if (std::equal(d.tokens.begin(), d.tokens.end(), tokens.begin() + i)) {
                matches.emplace_back(d.role, i);
                break;
            }
        }
        i++;
    }
    matches.emplace_back(FUSION_CHAT_ROLE_UNKNOWN, tokens.size());
    fusion_chat_msg_spans spans;
    for (size_t i = 0; i + 1 < matches.size(); i++) {
        const auto & curr = matches[i];
        const auto & next = matches[i + 1];
        spans.add(curr.first, curr.second, next.second - curr.second);
    }
    return spans;
}

fusion_json fusion_chat_msg::to_json_oaicompat(bool concat_typed_text) const {
    if (!content.empty() && !content_parts.empty()) {
        throw std::runtime_error("Cannot specify both content and content_parts");
    }
    fusion_json jmsg { fusion_json::object({{"role", fusion_json(role)}}) };
    if (!content.empty()) {
        jmsg["content"] = content;
    } else if (!content_parts.empty()) {
        if (concat_typed_text || contains_media()) {
            std::string text;
            bool last_was_media_marker = false;
            for (const auto & part : content_parts) {
                bool add_new_line = true;
                if (part.type == "text") {
                    add_new_line = !last_was_media_marker && !text.empty();
                    last_was_media_marker = false;
                } else if (part.type == "media_marker") {
                    add_new_line = false;
                    last_was_media_marker = true;
                } else {
                    FUSION_LOG_WRN("Ignoring content part type: %s\n", part.type.c_str());
                    continue;
                }
                if (add_new_line) {
                    text += '\n';
                }
                text += part.text;
            }
            jmsg["content"] = text;
        } else {
            auto & parts = jmsg["content"] = fusion_json::array();
            for (const auto & part : content_parts) {
                if (part.type == "tool_reference") {
                    parts.push_back(fusion_json::object({
                        {"type", fusion_json(part.type)},
                        {"name", fusion_json(part.name)},
                    }));
                } else {
                    parts.push_back(fusion_json::object({
                        {"type", fusion_json(part.type)},
                        {"text", fusion_json(part.text)},
                    }));
                }
            }
        }
    } else {
        jmsg["content"] = "";
    }
    if (!reasoning_content.empty()) {
        jmsg["reasoning_content"] = reasoning_content;
    }
    if (!tool_name.empty()) {
        jmsg["name"] = tool_name;
    }
    if (!tool_call_id.empty()) {
        jmsg["tool_call_id"] = tool_call_id;
    }
    if (!tool_calls.empty()) {
        jmsg["tool_calls"] = fusion_json::array();
        auto & jtool_calls = jmsg["tool_calls"];
        for (const auto & tool_call : tool_calls) {
            fusion_json tc = fusion_json::object({
                {"type", fusion_json(std::string("function"))},
                {"function", fusion_json::object({
                    {"name", fusion_json(tool_call.name)},
                    {"arguments", fusion_json(tool_call.arguments)},
                })},
            });
            if (!tool_call.id.empty()) {
                tc["id"] = tool_call.id;
            }
            jtool_calls.push_back(tc);
        }
    }
    return jmsg;
}

std::vector<fusion_chat_msg_diff> fusion_chat_msg_diff::compute_diffs(const fusion_chat_msg & msg_prv,
                                                                      const fusion_chat_msg & msg_new) {
    std::vector<fusion_chat_msg_diff> diffs;
    if (msg_prv.reasoning_content != msg_new.reasoning_content) {
        auto & diff                  = diffs.emplace_back();
        diff.reasoning_content_delta = fusion_string_diff(msg_prv.reasoning_content, msg_new.reasoning_content);
    }
    if (msg_prv.content != msg_new.content) {
        auto & diff        = diffs.emplace_back();
        diff.content_delta = fusion_string_diff(msg_prv.content, msg_new.content);
    }
    if (msg_new.tool_calls.size() < msg_prv.tool_calls.size()) {
        throw std::runtime_error("Invalid diff: now finding less tool calls!");
    }
    for (size_t idx = 0; idx < msg_prv.tool_calls.size(); ++idx) {
        const auto & prv = msg_prv.tool_calls[idx];
        const auto & cur = msg_new.tool_calls[idx];
        if (prv.name != cur.name || prv.arguments != cur.arguments || prv.id != cur.id) {
            auto & diff          = diffs.emplace_back();
            diff.tool_call_index = idx;
            diff.tool_call_delta = cur;
        }
    }
    for (size_t idx = msg_prv.tool_calls.size(); idx < msg_new.tool_calls.size(); ++idx) {
        auto & diff          = diffs.emplace_back();
        diff.tool_call_index = idx;
        diff.tool_call_delta = msg_new.tool_calls[idx];
    }
    return diffs;
}

bool fusion_chat_tool_choice::allows(const std::string & name) const {
    return !is_none() && (allowed.empty() || std::find(allowed.begin(), allowed.end(), name) != allowed.end());
}

void fusion_chat_foreach_tool(const fusion_json & tools, const fusion_chat_tool_choice & tool_choice,
                              const std::function<void(size_t, const fusion_json &)> & fn) {
    for (size_t i = 0; i < tools.size(); i++) {
        const auto & tool = tools[i];
        if (tool_choice.allows(tool.at("function").at("name").get<std::string>())) {
            fn(i, tool);
        }
    }
}

fusion_chat_tool_choice fusion_chat_tool_choice_parse_oaicompat(const fusion_json & tool_choice, const std::vector<fusion_chat_tool> & tools) {
    if (tool_choice == "auto") {
        return FUSION_CHAT_TOOL_CHOICE_AUTO;
    }
    if (tool_choice == "none") {
        return FUSION_CHAT_TOOL_CHOICE_NONE;
    }
    if (tool_choice == "required") {
        return FUSION_CHAT_TOOL_CHOICE_REQUIRED;
    }
    fusion_chat_tool_choice choice;
    const auto type = tool_choice.value("type", fusion_json());
    if (type == "function") {
        choice.mode = FUSION_CHAT_TOOL_CHOICE_REQUIRED;
        choice.allowed.push_back(tool_choice.at("function").at("name").get<std::string>());
    } else if (type == "allowed_tools") {
        const auto & allowed = tool_choice.at("allowed_tools");
        const auto & mode = allowed.at("mode");
        const auto & allowed_tools = allowed.at("tools");
        if ((mode != "auto" && mode != "required") || !allowed_tools.is_array()) {
            throw std::invalid_argument("allowed_tools requires mode auto or required and a tools array");
        }
        choice.mode = mode == "required" ? FUSION_CHAT_TOOL_CHOICE_REQUIRED : FUSION_CHAT_TOOL_CHOICE_AUTO;
        for (const auto & tool : allowed_tools) {
            if (tool.value("type", fusion_json()) != "function") {
                throw std::invalid_argument("allowed_tools entries must have type function");
            }
            choice.allowed.push_back(tool.at("function").at("name").get<std::string>());
        }
        if (choice.allowed.empty()) {
            if (mode == "required") {
                throw std::invalid_argument("Required allowed_tools must contain at least one function");
            }
            choice.mode = FUSION_CHAT_TOOL_CHOICE_NONE;
        }
    } else {
        throw std::invalid_argument("Invalid tool_choice: " + tool_choice.dump());
    }
    for (const auto & name : choice.allowed) {
        const auto n_matching = std::count_if(tools.begin(), tools.end(), [&](const fusion_chat_tool & tool) {
            return tool.name == name;
        });
        if (n_matching == 0) {
            throw std::invalid_argument("Invalid tool_choice: tool '" + name + "' not found");
        }
    }
    return choice;
}

fusion_json fusion_chat_tools_to_json_oaicompat(const std::vector<fusion_chat_tool> & tools) {
    if (tools.empty()) {
        return fusion_json();
    }
    auto result = fusion_json::array();
    for (const auto & tool : tools) {
        fusion_json function = fusion_json::object({
            {"name", fusion_json(tool.name)},
            {"description", fusion_json(tool.description)},
            {"parameters", fusion_json::parse(tool.parameters)},
        });
        if (tool.defer_loading) {
            function["defer_loading"] = true;
        }
        result.push_back(fusion_json::object({
            {"type", fusion_json(std::string("function"))},
            {"function", function},
        }));
    }
    return result;
}

fusion_json fusion_chat_msgs_to_json_oaicompat(const std::vector<fusion_chat_msg> & msgs, bool concat_typed_text) {
    fusion_json messages = fusion_json::array();
    for (const auto & msg : msgs) {
        messages.push_back(msg.to_json_oaicompat(concat_typed_text));
    }
    return messages;
}

std::vector<fusion_chat_msg> fusion_chat_msgs_parse_oaicompat(const fusion_json & messages) {
    std::vector<fusion_chat_msg> msgs;
    if (!messages.is_array()) {
        throw std::invalid_argument("Expected 'messages' to be an array, got " + messages.dump());
    }
    for (const auto & message : messages) {
        if (!message.is_object()) {
            throw std::invalid_argument("Expected 'message' to be an object, got " + message.dump());
        }
        fusion_chat_msg msg;
        if (!message.contains("role")) {
            throw std::invalid_argument("Missing 'role' in message: " + message.dump());
        }
        msg.role = message.at("role").get<std::string>();

        const auto has_content    = message.contains("content");
        const auto has_tool_calls = message.contains("tool_calls");
        if (has_content) {
            const auto & content = message.at("content");
            if (content.is_string()) {
                msg.content = content.get<std::string>();
            } else if (content.is_array()) {
                for (const auto & part : content) {
                    if (!part.contains("type")) {
                        throw std::invalid_argument("Missing content part type: " + part.dump());
                    }
                    const auto & type = part.at("type");
                    fusion_chat_msg_content_part msg_part;
                    msg_part.type = type.get<std::string>();
                    if (msg_part.type == "text" || msg_part.type == "media_marker") {
                        msg_part.text = part.value("text", std::string());
                    } else if (msg_part.type == "tool_reference") {
                        msg_part.name = part.at("name").get<std::string>();
                    } else {
                        throw std::invalid_argument("Unsupported content part type: " + type.dump());
                    }
                    msg.content_parts.push_back(msg_part);
                }
            } else if (!content.is_null()) {
                throw std::invalid_argument("Invalid 'content' type: expected string or array, got " + content.dump());
            }
        }
        if (has_tool_calls) {
            for (const auto & tool_call : message.at("tool_calls")) {
                fusion_chat_tool_call tc;
                if (!tool_call.contains("type")) {
                    throw std::invalid_argument("Missing tool call type: " + tool_call.dump());
                }
                if (tool_call.at("type") != "function") {
                    throw std::invalid_argument("Unsupported tool call type: " + tool_call.dump());
                }
                if (!tool_call.contains("function")) {
                    throw std::invalid_argument("Missing tool call function: " + tool_call.dump());
                }
                const auto & fc = tool_call.at("function");
                if (!fc.contains("name")) {
                    throw std::invalid_argument("Missing tool call name: " + tool_call.dump());
                }
                tc.name = fc.at("name").get<std::string>();
                const auto & args = fc.at("arguments");
                if (args.is_string()) {
                    tc.arguments = args.get<std::string>();
                } else {
                    tc.arguments = args.dump();
                }
                if (tool_call.contains("id")) {
                    tc.id = tool_call.at("id").get<std::string>();
                }
                msg.tool_calls.push_back(tc);
            }
        }
        if (!has_content && !has_tool_calls) {
            throw std::invalid_argument("Expected 'content' or 'tool_calls'");
        }
        if (message.contains("reasoning_content")) {
            msg.reasoning_content = message.at("reasoning_content").get<std::string>();
        }
        if (message.contains("name")) {
            msg.tool_name = message.at("name").get<std::string>();
        }
        if (message.contains("tool_call_id")) {
            msg.tool_call_id = message.at("tool_call_id").get<std::string>();
        }
        {
            fusion_json extra = fusion_json::object();
            for (const auto & [k, v] : message.items()) {
                if (k != "role" && k != "content" && k != "tool_calls" && k != "reasoning_content" &&
                    k != "name" && k != "tool_call_id") {
                    extra[k] = v;
                }
            }
            if (has_tool_calls) {
                fusion_json tc_extra = fusion_json::array();
                bool any = false;
                for (const auto & tool_call : message.at("tool_calls")) {
                    fusion_json e = fusion_json::object();
                    for (const auto & [k, v] : tool_call.items()) {
                        if (k != "type" && k != "function" && k != "id") {
                            e[k] = v;
                        }
                    }
                    for (const auto & [k, v] : tool_call.at("function").items()) {
                        if (k != "name" && k != "arguments") {
                            e["function"][k] = v;
                        }
                    }
                    any = any || !e.empty();
                    tc_extra.push_back(e);
                }
                if (any) {
                    extra["__tool_call_extras"] = tc_extra;
                }
            }
            if (!extra.empty()) {
                msg.extra_json = extra.dump();
            }
        }
        msgs.push_back(msg);
    }
    return msgs;
}

std::string fusion_chat_prompt::str() const {
    if (parts.size() == 1) {
        return parts[0].text;
    }
    size_t len = 0;
    for (const auto & part : parts) {
        len += part.text.size();
    }
    std::string out;
    out.reserve(len);
    for (const auto & part : parts) {
        out += part.text;
    }
    return out;
}

void fusion_chat_prompt::append(const std::string & text, uint32_t mark) {
    if (text.empty()) {
        return;
    }
    if (!parts.empty() && parts.back().mark == mark) {
        parts.back().text += text;
    } else {
        parts.push_back({text, mark});
    }
}

void fusion_chat_prompt::replace_last(const std::string & from, const std::string & to) {
    for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
        if (it->is_input()) {
            continue;
        }
        size_t pos = it->text.rfind(from);
        if (pos != std::string::npos) {
            it->text.replace(pos, from.size(), to);
            return;
        }
    }
}

void fusion_chat_input::append(const std::string & piece, fusion_token token) {
    if (piece.empty()) {
        return;
    }
    tokens.push_back(token);
    tokens.resize(tokens.size() + piece.size() - 1, FUSION_TOKEN_NULL);
    text += piece;
}

void fusion_chat_input::append(const fusion_chat_input & chunk) {
    tokens.insert(tokens.end(), chunk.tokens.begin(), chunk.tokens.end());
    text += chunk.text;
}

void fusion_chat_input::truncate(size_t pos) {
    if (pos < text.size()) {
        text.erase(pos);
        tokens.resize(pos);
    }
}

fusion_chat_input fusion_chat_input::substr(size_t pos, size_t n) const {
    fusion_chat_input out;
    out.text = text.substr(pos, n);
    out.tokens.assign(tokens.begin() + (std::ptrdiff_t) pos,
                      tokens.begin() + (std::ptrdiff_t) (pos + out.size()));
    return out;
}

void fusion_chat_input::prepend(const std::string & prefix) {
    tokens.insert(tokens.begin(), prefix.size(), FUSION_TOKEN_NULL);
    text = prefix + text;
}

void fusion_chat_input::prepend(const fusion_chat_input & prefix) {
    tokens.insert(tokens.begin(), prefix.tokens.begin(), prefix.tokens.end());
    text = prefix.text + text;
}

fusion_chat_input fusion_chat_input_tokenize(const fusion_vocab * vocab, const fusion_vocab_ops * ops, const std::string & text) {
    fusion_chat_input input;
    auto tokens = fusion_tokenize(vocab, ops, text, false, true);
    for (size_t i = 0; i < tokens.size(); i++) {
        std::string piece = fusion_token_to_piece(vocab, ops, tokens[i], 0, true);
        if (i == 0 && !piece.empty() && std::isspace((unsigned char) piece[0]) &&
            !text.empty() && !std::isspace((unsigned char) text[0])) {
            continue;
        }
        input.append(piece, tokens[i]);
    }
    if (input.text != text) {
        FUSION_LOG_WRN("%s: tokenized text differs from input text\n", __func__);
    }
    return input;
}

const char * fusion_chat_format_name(fusion_chat_format format) {
    switch (format) {
        case FUSION_CHAT_FORMAT_CONTENT_ONLY:  return "content-only";
        case FUSION_CHAT_FORMAT_PEG_SIMPLE:    return "peg-simple";
        case FUSION_CHAT_FORMAT_PEG_NATIVE:    return "peg-native";
        case FUSION_CHAT_FORMAT_PEG_GEMMA4:    return "peg-gemma4";
        case FUSION_CHAT_FORMAT_PEG_MINIMAX_M3: return "peg-minimax-m3";
        case FUSION_CHAT_FORMAT_COUNT:         return "unknown";
    }
    return "unknown";
}

// ---- templates (direct Jinja path) ----------------------------------------

struct fusion_chat_templates {
    bool has_explicit = false;
    std::string tmpl_str;
    std::string bos_token;
    std::string eos_token;
    fusion_jinja::caps caps;
    fusion_jinja::program prog;
};

void fusion_chat_templates_free(struct fusion_chat_templates * tmpls) {
    delete tmpls;
}

bool fusion_chat_verify_template(const std::string & tmpl, bool use_jinja) {
    if (!use_jinja) {
        // Legacy per-format templates are deferred to the chat-parse slice.
        return false;
    }
    try {
        fusion_jinja::lexer lexer;
        auto res = lexer.tokenize(tmpl);
        (void) fusion_jinja::parse_from_tokens(res);
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

fusion_chat_templates_ptr fusion_chat_templates_init(const std::string & tmpl_str,
                                                     const std::string & bos_token_override,
                                                     const std::string & eos_token_override) {
    auto * tmpls = new fusion_chat_templates();
    tmpls->has_explicit = !tmpl_str.empty();
    tmpls->tmpl_str = tmpl_str.empty() ? std::string("{{bos_token}}{% for message in messages %}{{message.role}}: {{message.content}}{% endfor %}") : tmpl_str;
    tmpls->bos_token = bos_token_override;
    tmpls->eos_token = eos_token_override;
    fusion_jinja::lexer lexer;
    auto res = lexer.tokenize(tmpls->tmpl_str);
    tmpls->prog = fusion_jinja::parse_from_tokens(res);
    tmpls->caps = fusion_jinja::caps_get(tmpls->prog);
    return fusion_chat_templates_ptr(tmpls);
}

bool fusion_chat_templates_was_explicit(const struct fusion_chat_templates * tmpls) {
    return tmpls != nullptr && tmpls->has_explicit;
}

std::string fusion_chat_templates_source(const struct fusion_chat_templates * tmpls, const std::string & variant) {
    (void) variant;
    return tmpls ? tmpls->tmpl_str : std::string();
}

fusion_json fusion_chat_templates_get_caps(const struct fusion_chat_templates * tmpls) {
    fusion_json out = fusion_json::object();
    if (tmpls) {
        for (const auto & [k, v] : tmpls->caps.to_map()) {
            out[k] = v;
        }
    }
    return out;
}

namespace {

fusion_chat_prompt fusion_chat_render(const fusion_chat_templates * tmpls,
                                      const fusion_chat_templates_inputs & inputs,
                                      bool add_generation_prompt) {
    const bool concat = !tmpls->caps.supports_typed_content && tmpls->caps.supports_string_content;
    fusion_json messages = fusion_json::array();
    for (const auto & msg : inputs.messages) {
        messages.push_back(msg.to_json_oaicompat(concat));
    }
    // basic role mapping (documented subset of the upstream normalizer):
    // developer -> system unless the template has channel markers.
    if (tmpls->tmpl_str.find("<|channel|>") == std::string::npos) {
        for (auto & m : messages) {
            if (m.contains("role") && m.at("role") == "developer") {
                m["role"] = "system";
            }
        }
    }

    fusion_json inp = fusion_json::object({
        {"messages", messages},
        {"bos_token", fusion_json(tmpls->bos_token)},
        {"eos_token", fusion_json(tmpls->eos_token)},
        {"enable_thinking", inputs.enable_thinking},
    });
    if (!inputs.tools.empty()) {
        inp["tools"] = fusion_chat_tools_to_json_oaicompat(inputs.tools);
    }
    if (add_generation_prompt) {
        inp["add_generation_prompt"] = true;
    }
    inp["parallel_tool_calls"] = inputs.parallel_tool_calls;
    if (!inputs.json_schema.empty()) {
        inp["json_schema"] = fusion_json::parse(inputs.json_schema);
    }
    for (const auto & [k, v] : inputs.chat_template_kwargs) {
        inp[k] = fusion_json::parse_no_throw(v);
    }
    switch (inputs.tool_choice.mode) {
        case FUSION_CHAT_TOOL_CHOICE_AUTO:     inp["tool_choice"] = "auto"; break;
        case FUSION_CHAT_TOOL_CHOICE_REQUIRED: inp["tool_choice"] = "required"; break;
        case FUSION_CHAT_TOOL_CHOICE_NONE:     inp["tool_choice"] = "none"; break;
    }

    fusion_jinja::context ctx(tmpls->tmpl_str);
    fusion_jinja::global_from_json(ctx, inp, FUSION_CHAT_MARK_INPUT);
    ctx.set_val("bos_token", fusion_jinja::mk_val<fusion_jinja::value_string>(tmpls->bos_token));
    ctx.set_val("eos_token", fusion_jinja::mk_val<fusion_jinja::value_string>(tmpls->eos_token));

    fusion_jinja::runtime runtime(ctx);
    const fusion_jinja::value results = runtime.execute(tmpls->prog);
    auto parts = fusion_jinja::runtime::gather_string_parts(results);

    fusion_chat_prompt result;
    for (auto & part : parts->val_str.parts) {
        result.parts.push_back({std::move(part.val), part.mark});
    }
    if (inputs.add_bos && !result.parts.empty()) {
        auto & first = result.parts.front();
        if (!first.is_input() && string_starts_with(first.text, tmpls->bos_token)) {
            first.text.erase(0, tmpls->bos_token.size());
        }
    }
    if (inputs.add_eos && !result.parts.empty()) {
        auto & last = result.parts.back();
        if (!last.is_input() && string_ends_with(last.text, tmpls->eos_token)) {
            last.text.resize(last.text.size() - tmpls->eos_token.size());
        }
    }
    return result;
}

std::string fusion_chat_generation_prompt_suffix(const fusion_chat_templates * tmpls,
                                                 const fusion_chat_templates_inputs & inputs) {
    std::string no_gen = fusion_chat_render(tmpls, inputs, false).str();
    std::string gen    = fusion_chat_render(tmpls, inputs, true).str();
    size_t prefix_len = 0;
    size_t min_size = std::min(no_gen.size(), gen.size());
    while (prefix_len < min_size && no_gen[prefix_len] == gen[prefix_len]) {
        ++prefix_len;
    }
    return gen.substr(prefix_len);
}

} // namespace

struct fusion_chat_params fusion_chat_templates_apply(const struct fusion_chat_templates *        tmpls,
                                                      const struct fusion_chat_templates_inputs & inputs) {
    FUSION_ASSERT(tmpls != nullptr);
    if (!inputs.use_jinja) {
        throw std::runtime_error("legacy (non-Jinja) chat templates are deferred to the chat-parse slice; use_jinja=true is required in this slice");
    }
    if (inputs.continue_final_message != FUSION_CHAT_CONTINUATION_NONE) {
        // Direct-render continuation: render all messages as-is (the pinned
        // autoparser path splits the final message; deferred with it).
        FUSION_LOG_WRN("%s: continue_final_message uses the direct render path in this slice\n", __func__);
    }
    fusion_chat_params out;
    out.format = FUSION_CHAT_FORMAT_CONTENT_ONLY;
    out.prompt = fusion_chat_render(tmpls, inputs, inputs.add_generation_prompt);
    out.generation_prompt = fusion_chat_generation_prompt_suffix(tmpls, inputs);
    if (!inputs.json_schema.empty()) {
        out.grammar = fusion_schema_to_grammar(fusion_json::parse(inputs.json_schema));
    } else {
        out.grammar = inputs.grammar;
    }
    return out;
}

std::string fusion_chat_format_single(const struct fusion_chat_templates * tmpls,
                                      const std::vector<fusion_chat_msg> & past_msg,
                                      const fusion_chat_msg &              new_msg,
                                      bool                                 add_ass,
                                      bool                                 use_jinja) {
    fusion_chat_templates_inputs inputs;
    inputs.messages = past_msg;
    inputs.messages.push_back(new_msg);
    inputs.add_generation_prompt = add_ass;
    inputs.use_jinja = use_jinja;
    return fusion_chat_templates_apply(tmpls, inputs).prompt.str();
}

std::string fusion_chat_format_example(const struct fusion_chat_templates *       tmpls,
                                       bool                                       use_jinja,
                                       const std::map<std::string, std::string> & chat_template_kwargs) {
    fusion_chat_templates_inputs inputs;
    inputs.messages = {
        {"system", "You are a helpful assistant.", {}, {}, "", "", "", ""},
        {"user", "Hello", {}, {}, "", "", "", ""},
    };
    inputs.add_generation_prompt = true;
    inputs.use_jinja = use_jinja;
    inputs.chat_template_kwargs = chat_template_kwargs;
    return fusion_chat_templates_apply(tmpls, inputs).prompt.str();
}

fusion_chat_msg fusion_chat_parse(const fusion_chat_input & input, bool is_partial, const fusion_chat_parser_params & params) {
    (void) input; (void) is_partial; (void) params;
    throw std::runtime_error("chat output parsing is deferred to the grammar/chat-parse slice in this build");
}
