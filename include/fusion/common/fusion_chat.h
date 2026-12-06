#pragma once
// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/chat.h @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// Message/tool/choice data structures and the OpenAI-compatible JSON
// conversions are carried over with Fusion naming. Template application in
// this slice is the direct Jinja render path (fusion_jinja runtime +
// caps): it produces the prompt (with input marks), the generation prompt
// and any schema grammar. The automatic PEG parser generation and the
// legacy per-format C++ template renderers are deferred to the
// grammar/chat-parse slice (see docs/fusion-common.md "unknowns"); the
// parse entry points they feed are declared for that slice.

#include "fusion/common/fusion_core_seam.h"
#include "fusion/common/fusion_json.h"
#include "fusion/common/fusion_params.h"
#include "fusion/common/jinja/caps.h"

#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

struct fusion_chat_tool_call {
    std::string name;
    std::string arguments;
    std::string id;

    bool operator==(const fusion_chat_tool_call & other) const {
        return name == other.name && arguments == other.arguments && id == other.id;
    }
};

struct fusion_chat_msg_content_part {
    std::string type;
    std::string text;
    std::string name; // tool_reference: name of a tool from the request tools

    bool operator==(const fusion_chat_msg_content_part & other) const {
        return type == other.type && text == other.text && name == other.name;
    }
};

struct fusion_chat_msg {
    std::string                            role;
    std::string                            content;
    std::vector<fusion_chat_msg_content_part> content_parts;
    std::vector<fusion_chat_tool_call>     tool_calls;
    std::string                            reasoning_content;
    std::string                            tool_name;
    std::string                            tool_call_id;
    std::string                            extra_json;

    fusion_json to_json_oaicompat(bool concat_typed_text = false) const;
    std::string render_content(const std::string & delimiter = "\n\n") const;

    bool empty() const {
        return content.empty() && content_parts.empty() && tool_calls.empty() && reasoning_content.empty() &&
               tool_name.empty() && tool_call_id.empty();
    }

    bool contains_media() const {
        for (const auto & part : content_parts) {
            if (part.type == "media_marker") {
                return true;
            }
        }
        return false;
    }

    void set_tool_call_ids(std::vector<std::string> & ids_cache,
                           const std::function<std::string()> & gen_tool_call_id) {
        for (auto i = 0u; i < tool_calls.size(); i++) {
            if (ids_cache.size() <= i) {
                auto id = tool_calls[i].id;
                if (id.empty()) {
                    id = gen_tool_call_id();
                }
                ids_cache.push_back(id);
            }
            tool_calls[i].id = ids_cache[i];
        }
    }

    bool operator==(const fusion_chat_msg & other) const {
        return role == other.role && content == other.content && content_parts == other.content_parts &&
               tool_calls == other.tool_calls && reasoning_content == other.reasoning_content &&
               tool_name == other.tool_name && tool_call_id == other.tool_call_id;
    }

    bool operator!=(const fusion_chat_msg & other) const { return !(*this == other); }
};

struct fusion_chat_msg_diff {
    std::string           reasoning_content_delta;
    std::string           content_delta;
    size_t                tool_call_index = std::string::npos;
    fusion_chat_tool_call tool_call_delta;

    static std::vector<fusion_chat_msg_diff> compute_diffs(const fusion_chat_msg & msg_prv,
                                                           const fusion_chat_msg & msg_new);

    bool operator==(const fusion_chat_msg_diff & other) const {
        return content_delta == other.content_delta && tool_call_index == other.tool_call_index &&
               tool_call_delta == other.tool_call_delta;
    }
};

enum fusion_chat_role {
    FUSION_CHAT_ROLE_UNKNOWN,
    FUSION_CHAT_ROLE_SYSTEM,
    FUSION_CHAT_ROLE_ASSISTANT,
    FUSION_CHAT_ROLE_USER,
    FUSION_CHAT_ROLE_TOOL
};

fusion_chat_role fusion_chat_role_from_string(const std::string & role);
const char *     fusion_chat_role_to_string(fusion_chat_role role);

struct fusion_chat_msg_span {
    fusion_chat_role role = FUSION_CHAT_ROLE_UNKNOWN;
    std::size_t pos = 0;
    std::size_t len = 0;

    bool valid() const {
        return role != FUSION_CHAT_ROLE_UNKNOWN;
    }
};

struct fusion_chat_msg_spans {
    std::vector<fusion_chat_msg_span> spans;

    void add(fusion_chat_role role, size_t pos, size_t len) {
        spans.push_back({ role, pos, len });
    }

    bool is_user_start(int32_t pos) const {
        for (auto it = spans.begin(); it != spans.end(); ++it) {
            if (it->role == FUSION_CHAT_ROLE_USER && pos == (int32_t) it->pos) {
                return true;
            }
        }
        return false;
    }

    int32_t last_user_message_pos() const {
        for (auto it = spans.rbegin(); it != spans.rend(); ++it) {
            if (it->role == FUSION_CHAT_ROLE_USER) {
                return (int32_t) it->pos;
            }
        }
        return -1;
    }
};

struct fusion_chat_msg_delimiter {
    fusion_chat_role role = FUSION_CHAT_ROLE_UNKNOWN;
    std::string      delimiter;
    fusion_tokens    tokens = {};
};

struct fusion_chat_msg_delimiters {
    std::vector<fusion_chat_msg_delimiter> delimiters;

    fusion_chat_msg_delimiters() = default;
    fusion_chat_msg_delimiters(std::initializer_list<fusion_chat_msg_delimiter> delims) : delimiters(delims) {}

    void add(fusion_chat_role role, const std::string & delimiter) {
        delimiters.push_back({ role, delimiter });
    }

    void tokenize(const fusion_vocab * vocab, const fusion_vocab_ops * ops);

    fusion_chat_msg_spans split(const fusion_tokens & tokens, const std::map<size_t, size_t> & skips = {}) const;
};

struct fusion_chat_tool {
    std::string name;
    std::string description;
    std::string parameters;
    bool        defer_loading = false;
};

enum fusion_chat_tool_choice_mode {
    FUSION_CHAT_TOOL_CHOICE_AUTO,
    FUSION_CHAT_TOOL_CHOICE_REQUIRED,
    FUSION_CHAT_TOOL_CHOICE_NONE,
};

struct fusion_chat_tool_choice {
    fusion_chat_tool_choice_mode mode = FUSION_CHAT_TOOL_CHOICE_AUTO;
    std::vector<std::string> allowed;

    fusion_chat_tool_choice() = default;
    fusion_chat_tool_choice(fusion_chat_tool_choice_mode mode) : mode(mode) {}

    bool operator==(fusion_chat_tool_choice_mode other) const { return mode == other; }
    bool operator!=(fusion_chat_tool_choice_mode other) const { return mode != other; }

    bool allows(const std::string & name) const;

    bool is_auto() const { return mode == FUSION_CHAT_TOOL_CHOICE_AUTO; }
    bool is_required() const { return mode == FUSION_CHAT_TOOL_CHOICE_REQUIRED; }
    bool is_none() const { return mode == FUSION_CHAT_TOOL_CHOICE_NONE; }
};

void fusion_chat_foreach_tool(const fusion_json & tools, const fusion_chat_tool_choice & tool_choice,
                              const std::function<void(size_t, const fusion_json &)> & fn);

enum fusion_chat_format {
    FUSION_CHAT_FORMAT_CONTENT_ONLY,
    FUSION_CHAT_FORMAT_PEG_SIMPLE,
    FUSION_CHAT_FORMAT_PEG_NATIVE,
    FUSION_CHAT_FORMAT_PEG_GEMMA4,
    FUSION_CHAT_FORMAT_PEG_MINIMAX_M3,
    FUSION_CHAT_FORMAT_COUNT,
};

enum fusion_chat_continuation {
    FUSION_CHAT_CONTINUATION_NONE,
    FUSION_CHAT_CONTINUATION_AUTO,
    FUSION_CHAT_CONTINUATION_REASONING,
    FUSION_CHAT_CONTINUATION_CONTENT,
};

struct fusion_chat_templates_inputs {
    std::vector<fusion_chat_msg>             messages;
    std::string                              grammar;
    std::string                              json_schema;
    bool                                     add_generation_prompt = true;
    fusion_chat_continuation                 continue_final_message = FUSION_CHAT_CONTINUATION_NONE;
    bool                                     use_jinja = true;
    std::vector<fusion_chat_tool>            tools;
    fusion_chat_tool_choice                  tool_choice = FUSION_CHAT_TOOL_CHOICE_AUTO;
    bool                                     parallel_tool_calls = false;
    fusion_reasoning_format                  reasoning_format = FUSION_REASONING_FORMAT_NONE;
    bool                                     enable_thinking = true;
    std::chrono::system_clock::time_point    now = std::chrono::system_clock::now();
    std::map<std::string, std::string>       chat_template_kwargs;
    bool                                     add_bos = false;
    bool                                     add_eos = false;
    bool                                     force_pure_content = false;
};

// marks of fusion_chat_prompt_part, bit 0 is the same as the jinja input mark
constexpr uint32_t FUSION_CHAT_MARK_INPUT = 1u << 0;
constexpr uint32_t FUSION_CHAT_MARK_MEDIA = 1u << 1;

struct fusion_chat_prompt_part {
    std::string text;
    uint32_t    mark = 0;

    bool is_input() const { return mark != 0; }
    bool is_media() const { return (mark & FUSION_CHAT_MARK_MEDIA) != 0; }
};

struct fusion_chat_prompt {
    std::vector<fusion_chat_prompt_part> parts;

    fusion_chat_prompt() = default;
    explicit fusion_chat_prompt(std::string text) { parts.push_back({std::move(text), 0}); }

    std::string str() const;

    void append(const std::string & text, uint32_t mark = 0);
    void replace_last(const std::string & from, const std::string & to);
};

struct fusion_chat_params {
    fusion_chat_format                  format = FUSION_CHAT_FORMAT_CONTENT_ONLY;
    fusion_chat_prompt                  prompt;
    std::string                         grammar;
    bool                                grammar_lazy = false;
    std::string                         generation_prompt;
    bool                                supports_thinking = false;
    std::string                         thinking_start_tag;
    std::vector<std::string>            thinking_end_tags;
    std::vector<fusion_grammar_trigger> grammar_triggers;
    std::vector<std::string>            preserved_tokens;
    std::vector<std::string>            additional_stops;
    fusion_chat_msg_delimiters          message_delimiters;
};

struct fusion_chat_input {
    std::string     text;
    std::vector<fusion_token> tokens;

    fusion_chat_input() = default;
    explicit fusion_chat_input(std::string text) : text(std::move(text)), tokens(this->text.size(), FUSION_TOKEN_NULL) {}

    size_t size() const { return text.size(); }
    bool empty() const { return text.empty(); }

    void append(const std::string & piece, fusion_token token);
    void append(const fusion_chat_input & chunk);
    void prepend(const std::string & prefix);
    void prepend(const fusion_chat_input & prefix);
    void truncate(size_t pos);
    fusion_chat_input substr(size_t pos, size_t n = std::string::npos) const;
};

fusion_chat_input fusion_chat_input_tokenize(const fusion_vocab * vocab, const fusion_vocab_ops * ops, const std::string & text);

struct fusion_chat_parser_params {
    fusion_chat_format format = FUSION_CHAT_FORMAT_CONTENT_ONLY;
    fusion_chat_input  generation_prompt;
    bool               debug = false;
    fusion_chat_parser_params() = default;
    fusion_chat_parser_params(const fusion_chat_params & chat_params) {
        format  = chat_params.format;
        generation_prompt = fusion_chat_input(chat_params.generation_prompt);
    }
};

// Check if the template supplied via "--chat-template" is supported or not (Jinja path).
bool fusion_chat_verify_template(const std::string & tmpl, bool use_jinja);

struct fusion_chat_templates;
void fusion_chat_templates_free(struct fusion_chat_templates * tmpls);

struct fusion_chat_templates_deleter {
    void operator()(fusion_chat_templates * tmpls) { fusion_chat_templates_free(tmpls); }
};
typedef std::unique_ptr<struct fusion_chat_templates, fusion_chat_templates_deleter> fusion_chat_templates_ptr;

// Build templates from an explicit template string (the core slice supplies
// the string from model metadata; bos/eos overrides are plain strings).
fusion_chat_templates_ptr fusion_chat_templates_init(const std::string & tmpl_str,
                                                     const std::string & bos_token_override = "",
                                                     const std::string & eos_token_override = "");

bool        fusion_chat_templates_was_explicit(const struct fusion_chat_templates * tmpls);
std::string fusion_chat_templates_source(const struct fusion_chat_templates * tmpls, const std::string & variant = "");

struct fusion_chat_params fusion_chat_templates_apply(const struct fusion_chat_templates *        tmpls,
                                                      const struct fusion_chat_templates_inputs & inputs);

std::string fusion_chat_format_single(const struct fusion_chat_templates * tmpls,
                                      const std::vector<fusion_chat_msg> & past_msg,
                                      const fusion_chat_msg &              new_msg,
                                      bool                                 add_ass,
                                      bool                                 use_jinja);

std::string fusion_chat_format_example(const struct fusion_chat_templates *       tmpls,
                                       bool                                       use_jinja,
                                       const std::map<std::string, std::string> & chat_template_kwargs);

const char * fusion_chat_format_name(fusion_chat_format format);

// OpenAI-compatible conversions (pure JSON, no vocab needed)
fusion_json fusion_chat_msgs_to_json_oaicompat(const std::vector<fusion_chat_msg> & msgs, bool concat_typed_text);
fusion_json fusion_chat_tools_to_json_oaicompat(const std::vector<fusion_chat_tool> & tools);
std::vector<fusion_chat_msg> fusion_chat_msgs_parse_oaicompat(const fusion_json & messages);
fusion_chat_tool_choice fusion_chat_tool_choice_parse_oaicompat(const fusion_json & tool_choice, const std::vector<fusion_chat_tool> & tools);
fusion_json fusion_chat_templates_get_caps(const struct fusion_chat_templates * tmpls);

// DEFERRED-CHATPARSE: output parsing entry points owned by the
// grammar/chat-parse slice (PEG parser generation). Declared for the
// server slice; not implemented in this slice.
fusion_chat_msg fusion_chat_parse(const fusion_chat_input & input, bool is_partial, const fusion_chat_parser_params & params);
