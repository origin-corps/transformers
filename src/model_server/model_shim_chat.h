#pragma once

// FUSION-SERVER-SHIM (L3 debt): chat-template surface consumed by the model
// server. Types mirror the pinned upstream chat header at 4f96610 (fields
// the server touches); template application is a plain-text stub render.
// The common slice (L5) owns the real template engine and replaces this.

#include "model_shim_common.h"

#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

struct fusion_common_peg_arena {};
struct fusion_common_peg_tokens {};

// capability flags reported to /props (subset the server reads)
struct fusion_common_chat_template_caps {
    bool has_bos = false;
    bool has_eos = false;
    bool support_system_role = false;
    bool support_tools = false;
    bool support_tool_call = false;
    bool support_parallel_tool_calls = false;
    bool supports_thinking = false;
    bool supports_reasoning = false;
    bool supports_strict_mode = false;
    bool supports_json_schema = false;
};
using chat_template_caps = fusion_common_chat_template_caps;

struct fusion_common_chat_templates;

struct fusion_common_chat_tool_call {
    std::string name;
    std::string arguments;
    std::string id;
    bool operator==(const fusion_common_chat_tool_call & other) const {
        return name == other.name && arguments == other.arguments && id == other.id;
    }
};

struct fusion_common_chat_msg_content_part {
    std::string type;
    std::string text;
    std::string name;
    bool operator==(const fusion_common_chat_msg_content_part & other) const {
        return type == other.type && text == other.text && name == other.name;
    }
};

struct fusion_common_chat_template {
    std::string bos_tok;
    std::string eos_tok;
    std::string src;
    fusion_common_chat_template_caps caps;
    std::string analysis_error;
    fusion_common_chat_template() = default;
    fusion_common_chat_template(const std::string & src_, const std::string & bos_token, const std::string & eos_token)
        : bos_tok(bos_token), eos_tok(eos_token), src(src_) {}
    const std::string & source() const { return src; }
    const std::string & bos_token() const { return bos_tok; }
    const std::string & eos_token() const { return eos_tok; }
    fusion_common_chat_template_caps original_caps() const { return caps; }
};

struct fusion_common_chat_msg {
    std::string role;
    std::string content;
    std::vector<fusion_common_chat_msg_content_part> content_parts;
    std::vector<fusion_common_chat_tool_call> tool_calls;
    std::string reasoning_content;
    std::string tool_name;
    std::string tool_call_id;
    std::string extra_json;

    fusion_common_json to_json_oaicompat(bool concat_typed_text = false) const;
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
    void set_tool_call_ids(std::vector<std::string> & ids_cache, const std::function<std::string()> & gen_tool_call_id) {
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
    bool operator==(const fusion_common_chat_msg & other) const {
        return role == other.role && content == other.content && content_parts == other.content_parts &&
               tool_calls == other.tool_calls && reasoning_content == other.reasoning_content &&
               tool_name == other.tool_name && tool_call_id == other.tool_call_id;
    }
    bool operator!=(const fusion_common_chat_msg & other) const { return !(*this == other); }
};

struct fusion_common_chat_msg_diff {
    std::string reasoning_content_delta;
    std::string content_delta;
    size_t tool_call_index = std::string::npos;
    fusion_common_chat_tool_call tool_call_delta;
    static std::vector<fusion_common_chat_msg_diff> compute_diffs(const fusion_common_chat_msg & msg_prv, const fusion_common_chat_msg & msg_new);
    bool operator==(const fusion_common_chat_msg_diff & other) const {
        return content_delta == other.content_delta && tool_call_index == other.tool_call_index &&
               tool_call_delta == other.tool_call_delta;
    }
};

enum fusion_common_chat_role {
    FUSION_COMMON_CHAT_ROLE_UNKNOWN,
    FUSION_COMMON_CHAT_ROLE_SYSTEM,
    FUSION_COMMON_CHAT_ROLE_ASSISTANT,
    FUSION_COMMON_CHAT_ROLE_USER,
    FUSION_COMMON_CHAT_ROLE_TOOL
};

fusion_common_chat_role fusion_common_chat_role_from_string(const std::string & role);
const char * fusion_common_chat_role_to_string(fusion_common_chat_role role);

struct fusion_common_chat_msg_span {
    fusion_common_chat_role role = FUSION_COMMON_CHAT_ROLE_UNKNOWN;
    std::size_t pos = 0;
    std::size_t len = 0;
    bool valid() const { return role != FUSION_COMMON_CHAT_ROLE_UNKNOWN; }
};

struct fusion_common_chat_msg_spans {
    std::vector<fusion_common_chat_msg_span> spans;
    void add(fusion_common_chat_role role, size_t pos, size_t len) { spans.push_back({role, pos, len}); }
    bool is_user_start(int32_t pos) const {
        for (const auto & span : spans) {
            if (span.role == FUSION_COMMON_CHAT_ROLE_USER && pos == (int32_t) span.pos) {
                return true;
            }
        }
        return false;
    }
    int32_t last_user_message_pos() const {
        for (auto it = spans.rbegin(); it != spans.rend(); ++it) {
            if (it->role == FUSION_COMMON_CHAT_ROLE_USER) {
                return (int32_t) it->pos;
            }
        }
        return -1;
    }
};

struct fusion_common_chat_msg_delimiter {
    fusion_common_chat_role role = FUSION_COMMON_CHAT_ROLE_UNKNOWN;
    std::string delimiter;
    fusion_model_tokens tokens = {};
};

struct fusion_common_chat_msg_delimiters {
    std::vector<fusion_common_chat_msg_delimiter> delimiters;
    fusion_common_chat_msg_delimiters() = default;
    fusion_common_chat_msg_delimiters(std::initializer_list<fusion_common_chat_msg_delimiter> delims) : delimiters(delims) {}
    void add(fusion_common_chat_role role, const std::string & delimiter) { delimiters.push_back({role, delimiter}); }
    void tokenize(const fusion_model_vocab * vocab);
    fusion_common_chat_msg_spans split(const fusion_model_tokens & tokens, const std::map<size_t, size_t> & skips = {}) const;
};

struct fusion_common_chat_tool {
    std::string name;
    std::string description;
    std::string parameters;
    bool defer_loading = false;
};

enum fusion_common_chat_tool_choice_mode {
    FUSION_COMMON_CHAT_TOOL_CHOICE_AUTO,
    FUSION_COMMON_CHAT_TOOL_CHOICE_REQUIRED,
    FUSION_COMMON_CHAT_TOOL_CHOICE_NONE,
};

struct fusion_common_chat_tool_choice {
    fusion_common_chat_tool_choice_mode mode = FUSION_COMMON_CHAT_TOOL_CHOICE_AUTO;
    std::vector<std::string> allowed;
    fusion_common_chat_tool_choice() = default;
    fusion_common_chat_tool_choice(fusion_common_chat_tool_choice_mode mode_) : mode(mode_) {}
    bool operator==(fusion_common_chat_tool_choice_mode other) const { return mode == other; }
    bool operator!=(fusion_common_chat_tool_choice_mode other) const { return mode != other; }
    bool allows(const std::string & name) const {
        return allowed.empty() || std::find(allowed.begin(), allowed.end(), name) != allowed.end();
    }
    bool is_auto() const { return mode == FUSION_COMMON_CHAT_TOOL_CHOICE_AUTO; }
    bool is_required() const { return mode == FUSION_COMMON_CHAT_TOOL_CHOICE_REQUIRED; }
    bool is_none() const { return mode == FUSION_COMMON_CHAT_TOOL_CHOICE_NONE; }
};

enum fusion_common_chat_format {
    FUSION_COMMON_CHAT_FORMAT_CONTENT_ONLY,
    FUSION_COMMON_CHAT_FORMAT_PEG_SIMPLE,
    FUSION_COMMON_CHAT_FORMAT_PEG_NATIVE,
    FUSION_COMMON_CHAT_FORMAT_PEG_GEMMA4,
    FUSION_COMMON_CHAT_FORMAT_PEG_MINIMAX_M3,
    FUSION_COMMON_CHAT_FORMAT_COUNT,
};

enum fusion_common_chat_continuation {
    FUSION_COMMON_CHAT_CONTINUATION_NONE,
    FUSION_COMMON_CHAT_CONTINUATION_AUTO,
    FUSION_COMMON_CHAT_CONTINUATION_REASONING,
    FUSION_COMMON_CHAT_CONTINUATION_CONTENT,
};

struct fusion_common_chat_templates_inputs {
    std::vector<fusion_common_chat_msg> messages;
    std::string grammar;
    std::string json_schema;
    bool add_generation_prompt = true;
    fusion_common_chat_continuation continue_final_message = FUSION_COMMON_CHAT_CONTINUATION_NONE;
    bool use_jinja = true;
    std::vector<fusion_common_chat_tool> tools;
    fusion_common_chat_tool_choice tool_choice = FUSION_COMMON_CHAT_TOOL_CHOICE_AUTO;
    bool parallel_tool_calls = false;
    fusion_common_reasoning_format reasoning_format = FUSION_COMMON_REASONING_FORMAT_NONE;
    bool enable_thinking = true;
    std::chrono::system_clock::time_point now = std::chrono::system_clock::now();
    std::map<std::string, std::string> chat_template_kwargs;
    bool add_bos = false;
    bool add_eos = false;
    bool force_pure_content = false;
};

constexpr uint32_t FUSION_COMMON_CHAT_MARK_INPUT = 1u << 0;
constexpr uint32_t FUSION_COMMON_CHAT_MARK_MEDIA = 1u << 1;

struct fusion_common_chat_prompt_part {
    std::string text;
    uint32_t mark = 0;
    bool is_input() const { return mark != 0; }
    bool is_media() const { return (mark & FUSION_COMMON_CHAT_MARK_MEDIA) != 0; }
};

struct fusion_common_chat_prompt {
    std::vector<fusion_common_chat_prompt_part> parts;
    fusion_common_chat_prompt() = default;
    explicit fusion_common_chat_prompt(std::string text) { parts.push_back({std::move(text), 0}); }
    std::string str() const;
    void append(const std::string & text, uint32_t mark = 0);
    void replace_last(const std::string & from, const std::string & to);
};

struct fusion_common_chat_params {
    fusion_common_chat_format format = FUSION_COMMON_CHAT_FORMAT_CONTENT_ONLY;
    fusion_common_chat_prompt prompt;
    std::string grammar;
    bool grammar_lazy = false;
    std::string generation_prompt;
    bool supports_thinking = false;
    std::string thinking_start_tag;
    std::vector<std::string> thinking_end_tags;
    std::vector<fusion_common_grammar_trigger> grammar_triggers;
    std::vector<std::string> preserved_tokens;
    std::vector<std::string> additional_stops;
    fusion_common_peg_arena parser;
    fusion_common_chat_msg_delimiters message_delimiters;
};

struct fusion_common_chat_input {
    std::string text;
    std::vector<fusion_model_token> tokens;
    fusion_common_chat_input() = default;
    explicit fusion_common_chat_input(std::string text_) : text(std::move(text_)), tokens(text.size(), FUSION_MODEL_TOKEN_NULL) {}
    size_t size() const { return text.size(); }
    bool empty() const { return text.empty(); }
    void append(const std::string & piece, fusion_model_token token);
    void append(const fusion_common_chat_input & chunk);
    void prepend(const std::string & prefix);
    void prepend(const fusion_common_chat_input & prefix);
    void truncate(size_t pos);
    fusion_common_chat_input substr(size_t pos, size_t n = std::string::npos) const;
};

fusion_common_chat_input fusion_common_chat_input_tokenize(const fusion_model_vocab * vocab, const std::string & text);

struct fusion_common_chat_parser_params {
    fusion_common_chat_format format = FUSION_COMMON_CHAT_FORMAT_CONTENT_ONLY;
    fusion_common_chat_input generation_prompt;
    bool debug = false;
    fusion_common_peg_arena parser = {};
    fusion_common_chat_parser_params() = default;
    fusion_common_chat_parser_params(const fusion_common_chat_params & chat_params) {
        format = chat_params.format;
        generation_prompt = fusion_common_chat_input(chat_params.generation_prompt);
    }
};

bool fusion_common_chat_verify_template(const std::string & tmpl, bool use_jinja);

void fusion_common_chat_templates_free(fusion_common_chat_templates * tmpls);
struct fusion_common_chat_templates_deleter {
    void operator()(fusion_common_chat_templates * tmpls) { fusion_common_chat_templates_free(tmpls); }
};
using fusion_common_chat_templates_ptr = std::unique_ptr<fusion_common_chat_templates, fusion_common_chat_templates_deleter>;

fusion_common_chat_templates_ptr fusion_common_chat_templates_init(const fusion_model * model,
                                                                   const std::string & chat_template_override,
                                                                   const std::string & bos_token_override = "",
                                                                   const std::string & eos_token_override = "");
void fusion_common_chat_templates_set_specials(fusion_common_chat_templates * tmpls, fusion_common_peg_tokens specials);
bool fusion_common_chat_templates_was_explicit(const fusion_common_chat_templates * tmpls);
std::string fusion_common_chat_templates_source(const fusion_common_chat_templates * tmpls, const std::string & variant = "");
fusion_common_chat_params fusion_common_chat_templates_apply(const fusion_common_chat_templates * tmpls, const fusion_common_chat_templates_inputs & inputs);
std::string fusion_common_chat_format_single(const fusion_common_chat_templates * tmpls,
                                             const std::vector<fusion_common_chat_msg> & past_msg,
                                             const fusion_common_chat_msg & new_msg,
                                             bool add_ass, bool use_jinja);
std::string fusion_common_chat_format_example(const fusion_common_chat_templates * tmpls, bool use_jinja,
                                              const std::map<std::string, std::string> & chat_template_kwargs);
const char * fusion_common_chat_format_name(fusion_common_chat_format format);
fusion_common_chat_msg fusion_common_chat_parse(const fusion_common_chat_input & input, bool is_partial, const fusion_common_chat_parser_params & params);
fusion_common_chat_msg fusion_common_chat_peg_parse(const fusion_common_peg_arena & src_parser, const fusion_common_chat_input & input, bool is_partial, const fusion_common_chat_parser_params & params);

struct fusion_common_chat_session_params {
    bool echo = false;
    bool debug = false;
    std::string media_marker;
    std::function<fusion_common_chat_input(const std::string &)> tokenize;
};

class fusion_common_chat_session {
  public:
    fusion_common_chat_session() { result.role = "assistant"; }
    fusion_common_chat_session(const fusion_common_chat_templates * tmpls, const fusion_model_vocab * vocab,
                               const fusion_common_chat_templates_inputs & inputs,
                               const fusion_common_chat_session_params & params = {});
    const fusion_common_chat_prompt & prompt() const { return prompt_parts; }
    fusion_common_chat_format format() const { return parser_params.format; }
    const fusion_common_chat_msg & msg() const { return result; }
    const fusion_common_peg_arena & parser() const { return parser_params.parser; }
    const std::string & media_marker() const { return media_marker_text; }
    const std::string & grammar() const { return grammar_text; }
    const std::string & generation_prompt() const { return generation_prompt_text; }
    const std::string & thinking_start_tag() const { return thinking_start; }
    const std::vector<std::string> & thinking_end_tags() const { return thinking_ends; }
    const std::vector<std::string> & additional_stops() const { return stops; }
    const fusion_common_chat_msg_delimiters & message_delimiters() const { return delimiters; }
    void apply_sampling(fusion_common_params_sampling & sampling) const;
    bool has_template() const { return templated; }
    const fusion_common_chat_msg & feed(const fusion_common_chat_input & chunk);
    const fusion_common_chat_msg & finish(const fusion_common_chat_input & chunk = {});

  private:
    fusion_common_chat_prompt prompt_parts;
    std::string grammar_text;
    bool grammar_lazy = false;
    std::vector<fusion_common_grammar_trigger> grammar_triggers;
    std::set<fusion_model_token> preserved_tokens;
    std::vector<std::string> stops;
    std::string generation_prompt_text;
    std::string thinking_start;
    std::vector<std::string> thinking_ends;
    std::string media_marker_text;
    fusion_common_chat_parser_params parser_params;
    fusion_common_chat_msg_delimiters delimiters;
    fusion_common_chat_input input;
    fusion_common_chat_msg result;
    bool templated = false;
    bool finished = false;
};

const char * fusion_common_reasoning_format_name(fusion_common_reasoning_format format);
fusion_common_reasoning_format fusion_common_reasoning_format_from_name(const std::string & format);
fusion_common_chat_tool_choice fusion_common_chat_tool_choice_parse_oaicompat(const fusion_common_json & tool_choice, const std::vector<fusion_common_chat_tool> & tools);
bool fusion_common_chat_templates_support_enable_thinking(const fusion_common_chat_templates * chat_templates);
std::vector<fusion_common_chat_msg> fusion_common_chat_msgs_parse_oaicompat(const fusion_common_json & messages);
std::vector<fusion_common_chat_tool> fusion_common_chat_tools_parse_oaicompat(const fusion_common_json & tools);
fusion_common_chat_continuation fusion_common_chat_continuation_parse(const fusion_common_json & value);
fusion_common_json fusion_common_chat_msgs_to_json_oaicompat(const std::vector<fusion_common_chat_msg> & msgs, bool concat_typed_text = false);
fusion_common_json fusion_common_chat_tools_to_json_oaicompat(const std::vector<fusion_common_chat_tool> & tools);
fusion_common_json fusion_common_chat_tool_parameters(const fusion_common_json & function);
fusion_common_json fusion_common_chat_templates_get_caps(const fusion_common_chat_templates * chat_templates);

struct fusion_common_chat_prompt_preset {
    std::string system;
    std::string user;
    bool has_language = false;
    bool has_context = false;
    bool media_first = false;
    bool needs_audio_length = false;
};

fusion_common_chat_prompt_preset fusion_common_chat_get_asr_prompt(const fusion_common_chat_templates * chat_templates, const std::string & language = "", double audio_length = 0.0, const std::string & context = "");
std::string fusion_common_chat_get_tts_prompt(const fusion_common_chat_templates * chat_templates, const std::string & text,
                                              const std::string & language = "", const std::string & voice = "",
                                              const std::function<std::string(const std::string & word)> & g2p = nullptr);
std::string fusion_common_chat_get_speech_system_prompt(const fusion_common_chat_templates * chat_templates,
                                                        const std::string & language, const std::string & voice);
