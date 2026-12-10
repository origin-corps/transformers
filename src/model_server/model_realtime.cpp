// Adapted from the pinned upstream model-server sources (tools/server/server-realtime.cpp @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#include "model_realtime.h"
#include "model_chat.h"
#include "model_common.h"
#include "model_context.h"
#include "model_task.h"

#include "model_shim_misc.h"
#include "model_shim_chat.h"
#include "model_shim_common.h"
#include "model_shim_misc.h"
#include "model_shim_mtmd.h"
#include "model_shim_mtmd.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <thread>

//
// a realtime conversation, modeled after the OpenAI realtime API (GA)
//
// one slot holds the conversation for the whole session: text and audio go into it as they arrive, so a response
// starts right after the last audio. session.type "realtime" holds a conversation, "transcription" transcribes each
// committed audio buffer on its own.
//

namespace {

// output_modalities of a response, unset: the model switches between text and audio itself
bool parse_output_modalities(const fusion_server_json & j, fusion_mtmd_helper_gen_audio_out_mode & mode, std::string & err) {
    if (j.is_null()) {
        mode = FUSION_MTMD_HELPER_GEN_AUDIO_OUT_AUTO;
        return true;
    }
    if (!j.is_array() || j.empty()) {
        err = "output_modalities must be a non-empty array";
        return false;
    }
    bool text  = false;
    bool audio = false;
    for (const auto & m : j) {
        if (m == "text") {
            text = true;
        } else if (m == "audio") {
            audio = true;
        } else {
            err = "output_modalities: unknown modality " + m.dump();
            return false;
        }
    }
    if (text && audio) {
        mode = FUSION_MTMD_HELPER_GEN_AUDIO_OUT_MIXED;
    } else {
        mode = audio ? FUSION_MTMD_HELPER_GEN_AUDIO_OUT_AUDIO : FUSION_MTMD_HELPER_GEN_AUDIO_OUT_TEXT;
    }
    return true;
}

bool parse_max_output_tokens(const fusion_server_json & j, int32_t & n) {
    if (j == "inf") {
        n = -1;
        return true;
    }
    if (!j.is_number_integer() || j.get<int64_t>() < 1) {
        return false;
    }
    n = (int32_t) std::min<int64_t>(j.get<int64_t>(), INT32_MAX);
    return true;
}

// realtime tools have the format of the Responses API
bool parse_tools(const fusion_server_json & j, std::vector<fusion_common_chat_tool> & tools, std::string & err) {
    try {
        auto parsed = fusion_common_chat_tools_parse_oaicompat(fusion_server_chat_convert_responses_tools(j));
        // reject the schemas that would fail later, when the chat template builds the tool call grammar
        for (const auto & tool : parsed) {
            fusion_common_json_schema_to_grammar(fusion_server_json::parse(tool.parameters));
        }
        tools = std::move(parsed);
    } catch (const std::exception & e) {
        err = std::string("tools: ") + e.what();
        return false;
    }
    return true;
}

bool parse_tool_choice(const fusion_server_json & j, fusion_common_chat_tool_choice & choice, std::string & err) {
    if (!j.is_string()) {
        err = "tool_choice must be \"auto\", \"none\" or \"required\"";
        return false;
    }
    try {
        choice = fusion_common_chat_tool_choice_parse_oaicompat(j, {});
    } catch (const std::exception & e) {
        err = e.what();
        return false;
    }
    return true;
}

const char * tool_choice_str(fusion_common_chat_tool_choice choice) {
    switch (choice.mode) {
        case FUSION_COMMON_CHAT_TOOL_CHOICE_NONE:     return "none";
        case FUSION_COMMON_CHAT_TOOL_CHOICE_REQUIRED: return "required";
        default:                               return "auto";
    }
}

fusion_server_json output_modalities_json(fusion_mtmd_helper_gen_audio_out_mode mode) {
    switch (mode) {
        case FUSION_MTMD_HELPER_GEN_AUDIO_OUT_TEXT:  return fusion_server_json::array({"text"});
        case FUSION_MTMD_HELPER_GEN_AUDIO_OUT_AUDIO: return fusion_server_json::array({"audio"});
        case FUSION_MTMD_HELPER_GEN_AUDIO_OUT_MIXED: return fusion_server_json::array({"text", "audio"});
        default:                 return nullptr;
    }
}

struct realtime_conversation {
    const fusion_server_realtime_deps &  deps;
    fusion_server_http_context::fusion_server_ws_conn & conn;

    std::string id = "sess_" + fusion_server_random_string();

    // session config
    std::string                    type = "realtime";
    std::string                    instructions;
    std::string                    language; // transcription
    std::string                    prompt;   // transcription
    std::string                    out_language;
    std::string                    out_voice;
    fusion_mtmd_helper_gen_audio_out_mode out_mode          = FUSION_MTMD_HELPER_GEN_AUDIO_OUT_AUTO;
    int32_t                        max_output_tokens = -1; // "inf"
    int                            input_rate        = 16000;
    int                            output_rate       = 24000;

    // tools, in the system turn
    fusion_server_json                          tools_json  = fusion_server_json::array(); // as the client sent them
    std::vector<fusion_common_chat_tool> tools;
    fusion_common_chat_tool_choice       tool_choice = FUSION_COMMON_CHAT_TOOL_CHOICE_AUTO;

    // the text around a turn, from the chat template
    std::string first_header; // system prompt + first user header
    std::string user_header;
    std::string user_footer;
    std::string assistant_header;
    std::string assistant_footer;
    std::string tool_header;  // around a tool result
    std::string tool_footer;

    // conversation state, owned by the reader thread
    bool        started   = false; // something went into the slot, the session config is fixed
    bool        turn_open = false; // a user turn is being filled
    bool        has_audio = false; // the open turn has audio not committed yet
    int64_t     n_turn_samples = 0; // audio of the open turn, at the model rate
    bool        tool_results = false; // tool results went in after the last response, the next one answers them
    int         n_turns   = 0;
    std::string next_header;       // text that goes in before the next user turn
    fusion_mtmd_helper::resampler_ptr resampler; // input_rate -> model rate

    // the item or response the results belong to, shared with the result loop
    std::mutex  mutex;
    std::string last_item_id;
    std::string transcribe_item_id; // transcription: the item being transcribed
    std::string transcript;
    std::string response_id;
    std::string response_item_id;
    std::string response_text;
    int         idx_text  = -1;
    int         idx_audio = -1;
    fusion_server_json        parts     = fusion_server_json::array();
    fusion_server_json        output    = fusion_server_json::array(); // items of the response
    int         idx_message = -1;          // output index of the message, added with its first delta
    std::map<size_t, int> call_items;      // tool call -> output index
    std::optional<fusion_server_task_result_state> parse; // the tool call parser, with tools

    std::atomic<bool> closed{false};

    // full duplex: no turns, the first audio opens a response that runs until response.cancel
    const bool              duplex;
    bool                    duplex_open = false; // guarded by mutex
    std::condition_variable duplex_done;         // the cancelled response is done

    realtime_conversation(const fusion_server_realtime_deps & deps, fusion_server_http_context::fusion_server_ws_conn & conn)
        : deps(deps), conn(conn), out_language(deps.params.tts_lang), out_voice(deps.params.tts_voice),
          duplex(deps.cap.audio_duplex) {}

    //
    // events
    //

    void send_event(fusion_server_json ev) {
        ev["event_id"] = "event_" + fusion_server_random_string();
        conn.send(fusion_server_safe_json_to_str(ev));
    }

    void send_error(const std::string & message, const std::string & type_err = "invalid_request_error") {
        send_event({
            {"type",  "error"},
            {"error", {{"type", type_err}, {"code", nullptr}, {"message", message}, {"param", nullptr}}},
        });
    }

    fusion_server_json session_json() const {
        fusion_server_json audio_in = {{"format", {{"type", "audio/pcm"}, {"rate", input_rate}}}, {"turn_detection", nullptr}};
        if (type == "transcription") {
            audio_in["transcription"] = {
                {"model",    deps.meta.model_name},
                {"language", language.empty() ? fusion_server_json(nullptr) : fusion_server_json(language)},
                {"prompt",   prompt},
            };
            return {
                {"id",     id},
                {"object", "realtime.transcription_session"},
                {"type",   "transcription"},
                {"audio",  {{"input", audio_in}}},
            };
        }
        fusion_server_json audio = {{"input", audio_in}};
        if (deps.cap.audio_gen) {
            audio["output"] = {
                {"format",   {{"type", "audio/pcm"}, {"rate", output_rate}}},
                {"voice",    out_voice.empty()    ? fusion_server_json(nullptr) : fusion_server_json(out_voice)},
                {"language", out_language.empty() ? fusion_server_json(nullptr) : fusion_server_json(out_language)},
            };
        }
        return {
            {"id",                id},
            {"object",            "realtime.session"},
            {"type",              "realtime"},
            {"model",             deps.meta.model_name},
            {"instructions",      instructions},
            {"output_modalities", output_modalities_json(out_mode)},
            {"max_output_tokens", max_output_tokens < 0 ? fusion_server_json("inf") : fusion_server_json(max_output_tokens)},
            {"tools",             tools_json},
            {"tool_choice",       tool_choice_str(tool_choice)},
            {"audio",             audio},
        };
    }

    //
    // slot controls, run on the slot in the order they are posted
    //

    bool control(fusion_server_control_action action, std::string text = {}, std::vector<float> audio = {},
                 fusion_server_control_response response = {}) {
        fusion_server_response_reader ctl(deps.queue_tasks, deps.queue_results, 1);
        fusion_server_task task(FUSION_SERVER_TASK_TYPE_CONTROL);
        task.id                       = ctl.fusion_server_get_new_id();
        task.params.control_action    = action;
        task.params.control_cmpl_id   = id;
        task.params.control_text      = std::move(text);
        task.params.control_audio     = std::move(audio);
        task.params.control_response  = response;
        ctl.fusion_server_post_task(std::move(task));
        auto result = ctl.fusion_server_next([this]() { return closed.load() || !conn.is_open(); });
        auto * res = result ? dynamic_cast<fusion_server_task_result_control *>(result.get()) : nullptr;
        return res && res->success;
    }

    // sampling of a response: the server defaults, with the tool call grammar of chat
    fusion_common_params_sampling response_sampling(const fusion_common_chat_session * chat) const {
        fusion_common_params_sampling sampling = deps.params.sampling;
        if (chat) {
            chat->apply_sampling(sampling);
        }
        return sampling;
    }

    //
    // chat template
    //

    fusion_common_chat_templates_inputs chat_inputs(const std::vector<fusion_common_chat_msg> & messages, bool add_generation_prompt) const {
        const auto & chat = deps.meta.chat_params;
        fusion_common_chat_templates_inputs inputs;
        inputs.messages              = messages;
        inputs.add_generation_prompt = add_generation_prompt;
        inputs.use_jinja             = chat.use_jinja;
        inputs.enable_thinking       = false;
        inputs.reasoning_format      = chat.reasoning_format;
        inputs.chat_template_kwargs  = chat.chat_template_kwargs;
        inputs.tools                 = tools;
        return inputs;
    }

    std::string fusion_server_render(const std::vector<fusion_common_chat_msg> & messages, bool add_generation_prompt = false) const {
        return fusion_common_chat_templates_apply(deps.meta.chat_params.tmpls.get(), chat_inputs(messages, add_generation_prompt)).prompt.str();
    }

    // the text around a user and an assistant turn, from placeholder messages
    bool derive_turn_text() {
        const std::string user  = "@@USER@@";
        const std::string reply = "@@REPLY@@";
        auto msg = [](const char * role, const std::string & content) {
            fusion_common_chat_msg m;
            m.role    = role;
            m.content = content;
            return m;
        };
        std::vector<fusion_common_chat_msg> sys;
        if (!instructions.empty()) {
            sys.push_back(msg("system", instructions));
        }
        auto with = [&](std::vector<fusion_common_chat_msg> rest, bool add_generation_prompt = false) {
            std::vector<fusion_common_chat_msg> all = sys;
            all.insert(all.end(), rest.begin(), rest.end());
            return fusion_server_render(all, add_generation_prompt);
        };
        const std::string a = with({msg("user", user)});
        const std::string g = with({msg("user", user)}, true);
        const std::string c = with({msg("user", user), msg("assistant", reply)});
        const std::string d = with({msg("user", user), msg("assistant", reply), msg("user", user)});

        const size_t pa = a.find(user);
        const size_t pc = c.find(reply);
        const size_t pd = d.find(user, c.size());
        if (pa == std::string::npos || pc == std::string::npos || pd == std::string::npos ||
            c.compare(0, a.size(), a) != 0 || d.compare(0, c.size(), c) != 0 || g.compare(0, a.size(), a) != 0 || pc < a.size()) {
            return false;
        }
        // the response opens with the generation prompt, a past turn may render differently (e.g. its think block)
        first_header     = a.substr(0, pa);
        user_footer      = a.substr(pa + user.size());
        assistant_header = g.substr(a.size());
        assistant_footer = c.substr(pc + reply.size());
        user_header      = d.substr(c.size(), pd - c.size());

        // a tool result follows the assistant turn that called the tool
        if (!tools.empty()) {
            const std::string result = "@@RESULT@@";
            fusion_common_chat_msg call = msg("assistant", "");
            call.tool_calls.push_back({tools[0].name, "{}", "call_0"});
            fusion_common_chat_msg res = msg("tool", result);
            res.tool_call_id = "call_0";
            const std::string e  = with({msg("user", user), call});
            const std::string f  = with({msg("user", user), call, res});
            const size_t      pf = f.find(result, e.size());
            if (pf == std::string::npos || f.compare(0, e.size(), e) != 0) {
                return false;
            }
            tool_header = f.substr(e.size(), pf - e.size());
            tool_footer = f.substr(pf + result.size());
        }
        return true;
    }

    //
    // conversation
    //

    // the transcription instruction, built the same way as /v1/audio/transcriptions
    std::string asr_user_text(const fusion_common_chat_prompt_preset & preset) const {
        std::string text = prompt.empty() || preset.has_context ? preset.user : prompt;
        if (!language.empty() && !preset.has_language) {
            text += fusion_common_string_format(" (language: %s)", language.c_str());
        }
        return text;
    }

    // the header of a user turn goes in before its first audio or text
    bool ensure_turn() {
        if (turn_open) {
            return true;
        }
        std::string header = n_turns == 0 ? first_header : next_header + user_header;
        if (type == "transcription") {
            // most models take the instruction before the audio, the others get it in on_commit
            const auto preset = fusion_common_chat_get_asr_prompt(deps.meta.chat_params.tmpls.get(), language, 0.0, prompt);
            if (!preset.media_first) {
                header += asr_user_text(preset);
            }
        }
        if (!control(FUSION_SERVER_CONTROL_ACTION_TEXT_APPEND, header)) {
            return false;
        }
        next_header.clear();
        started   = true;
        turn_open = true;
        return true;
    }

    void on_append(const fusion_server_json & ev) {
        std::string pcm;
        try {
            pcm = base64::decode(fusion_server_json_value(ev, "audio", std::string()));
        } catch (const std::exception &) {
            send_error("invalid base64 audio");
            return;
        }
        std::vector<float> samples(pcm.size() / 2);
        for (size_t i = 0; i < samples.size(); i++) {
            int16_t v;
            memcpy(&v, pcm.data() + 2 * i, sizeof(v));
            samples[i] = v / 32768.0f;
        }
        if (samples.empty()) {
            return;
        }
        if (duplex) {
            if (!resample(samples) || samples.empty()) {
                return;
            }
            bool open = false;
            {
                std::lock_guard<std::mutex> lock(mutex);
                open = !duplex_open;
                duplex_open = true;
            }
            if (open) {
                started = true;
                open_response(FUSION_MTMD_HELPER_GEN_AUDIO_OUT_MIXED);
            }
            control(FUSION_SERVER_CONTROL_ACTION_AUDIO_APPEND, {}, std::move(samples));
            return;
        }
        if (!resample(samples) || samples.empty() || !ensure_turn()) {
            return;
        }
        const int64_t n = (int64_t) samples.size();
        if (control(FUSION_SERVER_CONTROL_ACTION_AUDIO_APPEND, {}, std::move(samples))) {
            has_audio = true;
            n_turn_samples += n;
        }
    }

    bool resample(std::vector<float> & samples) {
        if (!resampler) {
            resampler.reset(fusion_mtmd_helper_resampler_init(input_rate, fusion_mtmd_get_audio_sample_rate(deps.mctx)));
            if (!resampler) {
                send_error("failed to initialize the audio resampler", "server_error");
                return false;
            }
        }
        const float * out = nullptr;
        const int64_t n   = fusion_mtmd_helper_resampler_process(resampler.get(), samples.data(), samples.size(), &out);
        if (n < 0) {
            send_error("failed to resample the audio", "server_error");
            return false;
        }
        if (out != samples.data()) {
            samples.assign(out, out + n);
        }
        return true;
    }

    // ends the audio of the open turn, it becomes a user item
    bool commit() {
        if (!has_audio) {
            send_error("input_audio_buffer.commit: the buffer is empty", "input_audio_buffer_commit_empty");
            return false;
        }
        if (!control(FUSION_SERVER_CONTROL_ACTION_AUDIO_END)) {
            return false;
        }
        has_audio      = false;
        n_turn_samples = 0;

        std::lock_guard<std::mutex> lock(mutex);
        const fusion_server_json prev = last_item_id.empty() ? fusion_server_json(nullptr) : fusion_server_json(last_item_id);
        last_item_id = "item_" + fusion_server_random_string();
        send_event({{"type", "input_audio_buffer.committed"}, {"previous_item_id", prev}, {"item_id", last_item_id}});
        const fusion_server_json item = {{"id", last_item_id}, {"object", "realtime.item"}, {"type", "message"}, {"role", "user"},
                           {"status", "completed"}, {"content", fusion_server_json::array({{{"type", "input_audio"}}})}};
        send_event({{"type", "conversation.item.added"}, {"previous_item_id", prev}, {"item", item}});
        send_event({{"type", "conversation.item.done"},  {"previous_item_id", prev}, {"item", item}});
        return true;
    }

    void on_commit() {
        if (duplex) {
            send_error("input_audio_buffer.commit: the model answers while it listens, there is no turn to commit");
            return;
        }
        const int64_t n_audio = n_turn_samples;
        if (!commit() || type != "transcription") {
            return;
        }
        // transcription: the committed audio is transcribed on its own, then the slot is cleared for the next one
        {
            std::lock_guard<std::mutex> lock(mutex);
            transcribe_item_id = last_item_id;
            transcript.clear();
        }
        // some models (VibeVoice-ASR) take an instruction after the audio, with its length
        const auto * tmpls = deps.meta.chat_params.tmpls.get();
        fusion_common_chat_prompt_preset preset = fusion_common_chat_get_asr_prompt(tmpls, language, 0.0, prompt);
        if (preset.needs_audio_length) {
            preset = fusion_common_chat_get_asr_prompt(tmpls, language, (double) n_audio / fusion_mtmd_get_audio_sample_rate(deps.mctx), prompt);
        }
        const std::string after_audio = preset.media_first ? asr_user_text(preset) : "";

        fusion_server_control_response response;
        response.n_predict = max_output_tokens;
        response.out_mode  = FUSION_MTMD_HELPER_GEN_AUDIO_OUT_TEXT;
        response.sampling  = response_sampling(nullptr);
        if (!control(FUSION_SERVER_CONTROL_ACTION_RESPONSE_CREATE, after_audio + user_footer + assistant_header, {}, response)) {
            return;
        }
        control(FUSION_SERVER_CONTROL_ACTION_CLEAR);
        turn_open = false;
        n_turns   = 0;
    }

    void on_item_create(const fusion_server_json & ev) {
        if (duplex) {
            send_error("conversation.item.create: the model only takes audio");
            return;
        }
        if (type == "transcription") {
            send_error("conversation.item.create: not supported in a transcription session");
            return;
        }
        const fusion_server_json item = ev.value("item", fusion_server_json::object());
        if (fusion_server_json_value(item, "type", std::string()) == "function_call_output") {
            on_tool_output(item);
            return;
        }
        if (fusion_server_json_value(item, "type", std::string()) != "message" || fusion_server_json_value(item, "role", std::string()) != "user") {
            send_error("conversation.item.create: only user messages and function call outputs are supported");
            return;
        }
        std::string text;
        for (const auto & part : item.value("content", fusion_server_json::array())) {
            const std::string t = fusion_server_json_value(part, "type", std::string());
            if (t != "input_text") {
                send_error("conversation.item.create: unsupported content type: " + t);
                return;
            }
            text += fusion_server_json_value(part, "text", std::string());
        }
        if (!ensure_turn() || !control(FUSION_SERVER_CONTROL_ACTION_TEXT_APPEND, text)) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        const fusion_server_json prev = last_item_id.empty() ? fusion_server_json(nullptr) : fusion_server_json(last_item_id);
        last_item_id = item.contains("id") && item["id"].is_string() ? item["id"].get<std::string>() : "item_" + fusion_server_random_string();
        const fusion_server_json out = {{"id", last_item_id}, {"object", "realtime.item"}, {"type", "message"}, {"role", "user"},
                          {"status", "completed"}, {"content", fusion_server_json::array({{{"type", "input_text"}, {"text", text}}})}};
        send_event({{"type", "conversation.item.added"}, {"previous_item_id", prev}, {"item", out}});
        send_event({{"type", "conversation.item.done"},  {"previous_item_id", prev}, {"item", out}});
    }

    // the result of a tool call of the last response, the next response answers it
    void on_tool_output(const fusion_server_json & item) {
        if (tools.empty() || n_turns == 0 || turn_open) {
            send_error("conversation.item.create: a function call output must follow the response that called it");
            return;
        }
        const std::string output = fusion_server_json_value(item, "output", std::string());
        if (!control(FUSION_SERVER_CONTROL_ACTION_TEXT_APPEND, next_header + tool_header + output + tool_footer)) {
            return;
        }
        next_header.clear();
        tool_results = true;

        std::lock_guard<std::mutex> lock(mutex);
        const fusion_server_json prev = last_item_id.empty() ? fusion_server_json(nullptr) : fusion_server_json(last_item_id);
        last_item_id = item.contains("id") && item["id"].is_string() ? item["id"].get<std::string>() : "item_" + fusion_server_random_string();
        const fusion_server_json out = {{"id", last_item_id}, {"object", "realtime.item"}, {"type", "function_call_output"},
                          {"call_id", fusion_server_json_value(item, "call_id", std::string())}, {"output", output}, {"status", "completed"}};
        send_event({{"type", "conversation.item.added"}, {"previous_item_id", prev}, {"item", out}});
        send_event({{"type", "conversation.item.done"},  {"previous_item_id", prev}, {"item", out}});
    }

    void on_response_create(const fusion_server_json & ev) {
        if (duplex) {
            send_error("response.create: the model answers while it listens, its response opens with the first audio");
            return;
        }
        if (type == "transcription") {
            send_error("response.create: not supported in a transcription session");
            return;
        }
        if (!turn_open && !tool_results) {
            send_error("response.create: commit audio or create a message first", "conversation_empty");
            return;
        }
        fusion_mtmd_helper_gen_audio_out_mode mode = out_mode;
        const fusion_server_json resp = ev.value("response", fusion_server_json::object());
        if (resp.contains("output_modalities")) {
            std::string err;
            if (!parse_output_modalities(resp["output_modalities"], mode, err)) {
                send_error("response.create: " + err);
                return;
            }
        }
        if (!deps.cap.audio_gen && mode != FUSION_MTMD_HELPER_GEN_AUDIO_OUT_TEXT && mode != FUSION_MTMD_HELPER_GEN_AUDIO_OUT_AUTO) {
            send_error("response.create: the model cannot generate audio");
            return;
        }
        if (!deps.cap.text_gen && mode != FUSION_MTMD_HELPER_GEN_AUDIO_OUT_AUDIO && mode != FUSION_MTMD_HELPER_GEN_AUDIO_OUT_AUTO) {
            send_error("response.create: the model cannot generate text");
            return;
        }
        // audio not committed yet belongs to this turn
        if (has_audio && !commit()) {
            return;
        }

        fusion_common_chat_tool_choice choice = tool_choice;
        if (resp.contains("tool_choice")) {
            std::string err;
            if (!parse_tool_choice(resp["tool_choice"], choice, err)) {
                send_error("response.create: " + err);
                return;
            }
        }

        // the gen-audio pipeline opens the response in the asked mode, after tool results the assistant turn opens right away
        const std::string prompt = (turn_open ? user_footer : "") + assistant_header;
        fusion_server_control_response response;
        response.n_predict = max_output_tokens;
        if (resp.contains("max_output_tokens") && !parse_max_output_tokens(resp["max_output_tokens"], response.n_predict)) {
            send_error("response.create: max_output_tokens must be an integer or \"inf\"");
            return;
        }
        response.out_mode = mode;
        response.lang     = out_language;
        response.voice    = out_voice;

        // with tools, the output goes through the tool call parser of the chat template and its grammar
        std::optional<fusion_common_chat_session> chat;
        if (!tools.empty()) {
            fusion_common_chat_msg user;
            user.role    = "user";
            user.content = "@@USER@@";
            fusion_common_chat_templates_inputs inputs = chat_inputs({user}, true);
            inputs.tool_choice         = choice;
            inputs.parallel_tool_calls = true;
            try {
                chat.emplace(deps.meta.chat_params.tmpls.get(), deps.vocab, inputs);
            } catch (const std::exception & e) {
                send_error(std::string("response.create: ") + e.what(), "server_error");
                return;
            }
        }
        response.sampling = response_sampling(chat ? &*chat : nullptr);

        open_response(mode, chat ? &*chat : nullptr);
        if (!control(FUSION_SERVER_CONTROL_ACTION_RESPONSE_CREATE, prompt, {}, response)) {
            return;
        }
        // the response ends the turn, its tokens are in the slot; the footer goes in before the next turn
        next_header  = assistant_footer;
        turn_open    = false;
        tool_results = false;
        n_turns++;
    }

    // the results that follow belong to a new response
    void open_response(fusion_mtmd_helper_gen_audio_out_mode mode, fusion_common_chat_session * chat = nullptr) {
        std::lock_guard<std::mutex> lock(mutex);
        response_id      = "resp_" + fusion_server_random_string();
        response_item_id = "item_" + fusion_server_random_string();
        response_text.clear();
        parts       = fusion_server_json::array();
        idx_text    = -1;
        idx_audio   = -1;
        output      = fusion_server_json::array();
        idx_message = -1;
        call_items.clear();
        parse.reset();
        if (chat) {
            parse.emplace(std::move(*chat));
        }
        send_event({{"type", "response.created"}, {"response", {{"id", response_id}, {"object", "realtime.response"},
                    {"status", "in_progress"}, {"output_modalities", output_modalities_json(mode)}, {"output", fusion_server_json::array()}}}});
    }

    void on_session_update(const fusion_server_json & ev) {
        const fusion_server_json session = ev.value("session", fusion_server_json::object());
        if (!session.is_object()) {
            send_error("session.update: session must be an object");
            return;
        }
        if (session.contains("type") && session["type"].is_string() && session["type"] != type) {
            const std::string t = session["type"];
            if (t != "realtime" && t != "transcription") {
                send_error("session.update: unknown session type " + t);
                return;
            }
            if (duplex) {
                send_error("session.update: the model only holds \"realtime\" sessions");
                return;
            }
            if (started) {
                send_error("session.update: the session type cannot change after the first audio or message");
                return;
            }
            type = t;
        }
        if (session.contains("instructions") && session["instructions"].is_string()) {
            if (started) {
                send_error("session.update: instructions cannot change after the first audio or message");
            } else {
                instructions = session["instructions"];
            }
        }
        if (session.contains("output_modalities")) {
            std::string err;
            if (!parse_output_modalities(session["output_modalities"], out_mode, err)) {
                send_error("session.update: " + err);
                return;
            }
        }
        if (session.contains("tools")) {
            std::string err;
            if (started) {
                send_error("session.update: tools cannot change after the first audio or message");
            } else if (!parse_tools(session["tools"], tools, err)) {
                send_error("session.update: " + err);
                return;
            } else {
                tools_json = session["tools"];
            }
        }
        if (session.contains("tool_choice")) {
            std::string err;
            if (!parse_tool_choice(session["tool_choice"], tool_choice, err)) {
                send_error("session.update: " + err);
                return;
            }
        }
        if (session.contains("max_output_tokens") && !parse_max_output_tokens(session["max_output_tokens"], max_output_tokens)) {
            send_error("session.update: max_output_tokens must be an integer or \"inf\"");
            return;
        }
        const fusion_server_json audio = session.value("audio", fusion_server_json::object());
        const fusion_server_json in    = audio.value("input", fusion_server_json::object());
        if (in.contains("format") && in["format"].is_object()) {
            const int rate = fusion_server_json_value(in["format"], "rate", input_rate);
            if (rate < 8000 || rate > 192000) {
                send_error("session.update: the input audio rate must be between 8000 and 192000 Hz");
                return;
            }
            if (rate != input_rate) {
                input_rate = rate;
                resampler.reset();
            }
        }
        if (in.contains("transcription") && in["transcription"].is_object()) {
            language = fusion_server_json_value(in["transcription"], "language", language);
            prompt   = fusion_server_json_value(in["transcription"], "prompt",   prompt);
        }
        const fusion_server_json out = audio.value("output", fusion_server_json::object());
        if (out.contains("voice") || out.contains("language")) {
            std::string voice = out_voice;
            if (out.contains("voice")) {
                // string or {"id": name}
                const fusion_server_json & v = out["voice"];
                voice = v.is_object() ? fusion_server_json_value(v, "id", std::string()) : v.is_string() ? v.get<std::string>() : std::string();
            }
            const std::string lang = fusion_server_json_value(out, "language", out_language);
            const auto & voices = deps.meta.tts_voices;
            if (!voice.empty() && !voices.empty() && std::find(voices.begin(), voices.end(), voice) == voices.end()) {
                send_error("session.update: unknown voice \"" + voice + "\", see \"voices\" in GET /props");
                return;
            }
            if (started && (voice != out_voice || lang != out_language)) {
                send_error("session.update: the output voice and language cannot change after the first audio or message");
                return;
            }
            out_voice    = voice;
            out_language = lang;
        }
        if (!duplex && !started && !configure()) {
            send_error("the chat template does not fit the realtime turn format", "server_error");
            return;
        }
        send_event({{"type", "session.updated"}, {"session", session_json()}});
    }

    // turn text of the session type, before anything went into the slot
    bool configure() {
        const std::string saved = instructions;
        if (type == "transcription") {
            const auto preset = fusion_common_chat_get_asr_prompt(deps.meta.chat_params.tmpls.get(), language);
            instructions = preset.system;
        } else if (deps.cap.audio_gen) {
            const std::string speech = fusion_common_chat_get_speech_system_prompt(deps.meta.chat_params.tmpls.get(), out_language, out_voice);
            if (!speech.empty()) {
                instructions = instructions.empty() ? speech : speech + "\n" + instructions;
            }
        }
        const bool ok = derive_turn_text();
        instructions = saved;
        return ok;
    }

    void handle(const std::string & msg) {
        fusion_server_json ev;
        try {
            ev = fusion_server_json::parse(msg);
        } catch (const std::exception &) {
            send_error("invalid JSON");
            return;
        }
        const std::string t = fusion_server_json_value(ev, "type", std::string());
        if (t == "session.update" || t == "transcription_session.update") {
            on_session_update(ev);
        } else if (t == "input_audio_buffer.append") {
            on_append(ev);
        } else if (t == "input_audio_buffer.commit") {
            on_commit();
        } else if (t == "input_audio_buffer.clear") {
            // the audio already went into the conversation
            send_event({{"type", "input_audio_buffer.cleared"}});
        } else if (t == "conversation.item.create") {
            on_item_create(ev);
        } else if (t == "response.create") {
            on_response_create(ev);
        } else if (t == "response.cancel") {
            control(FUSION_SERVER_CONTROL_ACTION_RESPONSE_CANCEL);
            if (duplex) {
                // the next audio opens another response, once the results of this one are out
                std::unique_lock<std::mutex> lock(mutex);
                duplex_done.wait_for(lock, std::chrono::seconds(10), [this]() { return !duplex_open || closed.load(); });
            }
        } else {
            send_error("unknown event type: " + t);
        }
    }

    //
    // results of the slot
    //

    static std::string fusion_server_encode_pcm16(const std::vector<float> & samples) {
        return base64::encode(fusion_server_pcm_f32_to_s16(samples.data(), samples.size()));
    }

    // the message item of the response is added with its first delta
    void open_message() {
        if (idx_message >= 0) {
            return;
        }
        idx_message = (int) output.size();
        output.push_back({{"id", response_item_id}, {"object", "realtime.item"}, {"type", "message"}, {"role", "assistant"},
                          {"status", "in_progress"}, {"content", fusion_server_json::array()}});
        send_event({{"type", "response.output_item.added"}, {"response_id", response_id}, {"output_index", idx_message},
                    {"item", output[idx_message]}});
    }

    // a part of the message is opened on its first delta, in order of appearance
    int open_part(const char * part_type) {
        open_message();
        fusion_server_json part = std::string(part_type) == "output_text" ? fusion_server_json{{"type", part_type}, {"text", ""}} : fusion_server_json{{"type", part_type}, {"transcript", ""}};
        parts.push_back(part);
        send_event({{"type", "response.content_part.added"}, {"response_id", response_id}, {"item_id", response_item_id},
                    {"output_index", idx_message}, {"content_index", parts.size() - 1}, {"part", part}});
        return (int) parts.size() - 1;
    }

    void on_text(const std::string & text) {
        if (idx_text < 0) {
            idx_text = open_part("output_text");
        }
        response_text += text;
        send_event({{"type", "response.output_text.delta"}, {"response_id", response_id}, {"item_id", response_item_id},
                    {"output_index", idx_message}, {"content_index", idx_text}, {"delta", text}});
    }

    // a tool call is an output item of its own: its name comes first, then its arguments
    void on_tool_call(const fusion_common_chat_msg_diff & diff) {
        auto it = call_items.find(diff.tool_call_index);
        if (it == call_items.end()) {
            const int idx = (int) output.size();
            it = call_items.emplace(diff.tool_call_index, idx).first;
            output.push_back({{"id", "item_" + fusion_server_random_string()}, {"object", "realtime.item"}, {"type", "function_call"},
                              {"status", "in_progress"}, {"name", diff.tool_call_delta.name},
                              {"call_id", diff.tool_call_delta.id}, {"arguments", ""}});
            send_event({{"type", "response.output_item.added"}, {"response_id", response_id}, {"output_index", idx},
                        {"item", output[idx]}});
        }
        if (diff.tool_call_delta.arguments.empty()) {
            return;
        }
        fusion_server_json & item = output[it->second];
        item["arguments"] = item["arguments"].get<std::string>() + diff.tool_call_delta.arguments;
        send_event({{"type", "response.function_call_arguments.delta"}, {"response_id", response_id}, {"item_id", item["id"]},
                    {"output_index", it->second}, {"call_id", item["call_id"]}, {"delta", diff.tool_call_delta.arguments}});
    }

    void on_result(const fusion_server_task_result_realtime & res) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!transcribe_item_id.empty()) {
            if (!res.content.empty()) {
                transcript += res.content.text;
                send_event({{"type", "conversation.item.input_audio_transcription.delta"}, {"item_id", transcribe_item_id},
                            {"content_index", 0}, {"delta", res.content.text}});
            }
            if (res.response_done) {
                send_event({{"type", "conversation.item.input_audio_transcription.completed"}, {"item_id", transcribe_item_id},
                            {"content_index", 0}, {"transcript", transcript}});
                transcribe_item_id.clear();
            }
            return;
        }

        // with tools, the text goes through the parser: content and tool calls
        std::vector<fusion_common_chat_msg_diff> diffs;
        if (parse) {
            if (!res.content.empty() || res.response_done) {
                parse->fusion_server_update_chat_msg(res.content, !res.response_done, diffs, true);
            }
        } else if (!res.content.empty()) {
            diffs.emplace_back();
            diffs.back().content_delta = res.content.text;
        }
        for (const auto & diff : diffs) {
            if (!diff.content_delta.empty()) {
                on_text(diff.content_delta);
            }
            if (diff.tool_call_index != std::string::npos) {
                on_tool_call(diff);
            }
        }
        if (!res.audio.empty()) {
            if (idx_audio < 0) {
                idx_audio = open_part("output_audio");
            }
            send_event({{"type", "response.output_audio.delta"}, {"response_id", response_id}, {"item_id", response_item_id},
                        {"output_index", idx_message}, {"content_index", idx_audio}, {"delta", fusion_server_encode_pcm16(res.audio)}});
        }
        if (!res.response_done) {
            return;
        }

        const std::string status = res.cancelled ? "cancelled" : "completed";
        if (idx_message >= 0) {
            const fusion_server_json base = {{"response_id", response_id}, {"item_id", response_item_id}, {"output_index", idx_message}};
            for (size_t i = 0; i < parts.size(); i++) {
                fusion_server_json ev = base;
                ev["content_index"] = i;
                if ((int) i == idx_text) {
                    parts[i]["text"] = response_text;
                    ev["type"]       = "response.output_text.done";
                    ev["text"]       = response_text;
                } else {
                    ev["type"] = "response.output_audio.done";
                }
                send_event(ev);
                ev.erase("text");
                ev["type"] = "response.content_part.done";
                ev["part"] = parts[i];
                send_event(ev);
            }
            output[idx_message]["content"] = parts;
        }
        for (const auto & [index, idx] : call_items) {
            fusion_server_json & item = output[idx];
            send_event({{"type", "response.function_call_arguments.done"}, {"response_id", response_id}, {"item_id", item["id"]},
                        {"output_index", idx}, {"call_id", item["call_id"]}, {"name", item["name"]}, {"arguments", item["arguments"]}});
        }
        for (size_t i = 0; i < output.size(); i++) {
            output[i]["status"] = status;
            send_event({{"type", "response.output_item.done"}, {"response_id", response_id}, {"output_index", i}, {"item", output[i]}});
            last_item_id = output[i]["id"];
        }
        send_event({{"type", "response.done"}, {"response", {{"id", response_id}, {"object", "realtime.response"}, {"status", status},
                    {"output", output}, {"usage", {{"output_tokens", res.n_decoded}}}}}});
        parse.reset();
        duplex_open = false;
        duplex_done.notify_all();
    }

    //
    // session
    //

    void run() {
        input_rate = fusion_mtmd_get_audio_sample_rate(deps.mctx);
        if (deps.cap.audio_gen) {
            output_rate = fusion_mtmd_gen_audio_get_info(deps.mctx).sample_rate;
        }
        if (!duplex && !configure()) {
            send_error("the chat template does not fit the realtime turn format", "server_error");
            conn.close();
            return;
        }

        fusion_server_response_reader rd(deps.queue_tasks, deps.queue_results, 1);
        {
            fusion_server_task task(FUSION_SERVER_TASK_TYPE_REALTIME);
            task.id                       = rd.fusion_server_get_new_id();
            task.params.sampling          = deps.params.sampling;
            task.params.stream            = true;
            task.params.oaicompat_cmpl_id = id;
            task.params.oaicompat_model   = deps.meta.model_name;
            rd.fusion_server_post_task(std::move(task));
        }
        // the slot answers once it holds the session
        {
            auto result = rd.fusion_server_next([this]() { return !conn.is_open(); });
            if (!result || result->fusion_server_is_error()) {
                if (result) {
                    send_error(fusion_server_json_value(result->fusion_server_to_json(), "message", std::string("server error")), "server_error");
                }
                conn.close();
                return;
            }
        }
        send_event({{"type", "session.created"}, {"session", session_json()}});

        // client events are handled on this thread, results are sent from the loop below
        std::thread reader([this]() {
            std::string msg;
            while (conn.read(msg) != 0) {
                try {
                    handle(msg);
                } catch (const std::exception & e) {
                    send_error(e.what(), "server_error");
                }
            }
            closed = true;
            conn.close();
        });

        while (true) {
            auto result = rd.fusion_server_next([this]() { return !conn.is_open(); });
            if (!result) {
                break;
            }
            if (result->fusion_server_is_error()) {
                send_error(fusion_server_json_value(result->fusion_server_to_json(), "message", std::string("server error")), "server_error");
                break;
            }
            if (auto * res = dynamic_cast<fusion_server_task_result_realtime *>(result.get())) {
                try {
                    on_result(*res);
                } catch (const std::exception & e) {
                    send_error(e.what(), "server_error");
                    break;
                }
            }
        }

        closed = true;
        conn.close();
        reader.join();
    }
};

} // namespace

void fusion_server_realtime_conversation(const fusion_server_realtime_deps & deps, fusion_server_http_context::fusion_server_ws_conn & conn) {
    realtime_conversation session(deps, conn);
    session.run();
}

//
// server_realtime_slot
//

fusion_server_realtime_slot::fusion_server_realtime_slot(fusion_model_context * ctx, fusion_mtmd_context * mctx, fusion_model_seq_id seq_id, int32_t n_ctx,
                                           const fusion_common_params_sampling & sampling, fusion_server_response & queue_results, int id_task)
    : ctx(ctx), model(fusion_model_get_model(ctx)), vocab(fusion_model_model_get_vocab(fusion_model_get_model(ctx))), mctx(mctx), seq_id(seq_id),
      n_ctx(n_ctx), sampling(sampling), queue_results(queue_results), id_task(id_task) {
    if (fusion_mtmd_gen_audio_get_info(mctx).type != FUSION_MTMD_GEN_AUDIO_TYPE_NONE) {
#ifndef FUSION_SERVER_HAS_REAL_MTMD
        gen.init(ctx, mctx);
#else
        // Gen-audio init stays a loud shim stub in the real build;
        // skip (is_supported-equivalent checks fail downstream).
        (void) ctx;
#endif
    }
    duplex = fusion_mtmd_helper_get_capabilities(model, mctx).audio_duplex;
}

void fusion_server_realtime_slot::push(fusion_server_realtime_op && op) {
    ops.push_back(std::move(op));
}

void fusion_server_realtime_slot::fusion_server_cancel() {
    if (duplex) {
        // in order with the audio: the response of a full duplex model may still be opening
        ops.push_back({FUSION_SERVER_CONTROL_ACTION_RESPONSE_CANCEL, {}, {}, {}});
        return;
    }
    cancelled = responding;
}

bool fusion_server_realtime_slot::fusion_server_is_idle() const {
    if (duplex) {
        // a full duplex response waits for the next audio
        return ops.empty() && !(responding && duplex_pending);
    }
    return ops.empty() && !responding;
}

bool fusion_server_realtime_slot::fail(const std::string & msg, enum fusion_server_error_type type) {
    error      = msg;
    fusion_server_error_type = type;
    return false;
}

void fusion_server_realtime_slot::fusion_server_send_result(fusion_common_chat_input content, std::vector<float> audio, bool response_done) {
    auto res = std::make_unique<fusion_server_task_result_realtime>();
    res->id            = id_task;
    res->content       = std::move(content);
    res->audio         = std::move(audio);
    res->response_done = response_done;
    res->cancelled     = response_done && cancelled;
    res->n_decoded     = n_decoded;
    queue_results.send(std::move(res));
}

// appends tokens or embedding rows to the conversation, logits of the last one if asked
bool fusion_server_realtime_slot::decode(const fusion_model_token * tokens, const float * rows, int32_t n, bool logits_last) {
    const int32_t n_embd  = fusion_model_model_n_embd_inp(model);
    const int32_t n_batch = fusion_model_n_batch(ctx);
    // a full duplex model attends to a sliding window, its stream has no end
    if (!duplex && n_past + n >= n_ctx) {
        return fail("the conversation does not fit in the context", FUSION_SERVER_ERROR_TYPE_EXCEED_CONTEXT_SIZE);
    }
    fusion_common_batch batch(ctx);
    for (int32_t i = 0; i < n; i++) {
        const fusion_model_pos pos    = n_past + i;
        const bool      output = logits_last && i == n - 1;
        if (rows) {
            const fusion_model_embd e = { rows + (size_t) i * n_embd, 1, (size_t) n_embd };
            batch.add_embd(e, &pos, seq_id, output);
        } else {
            batch.add(tokens[i], pos, seq_id, output);
        }
    }
    for (int32_t i = 0; i < n; i += n_batch) {
        const int32_t n_cur = std::min(n_batch, n - i);
        if (fusion_model_process(ctx, FUSION_MODEL_PROCESS_TYPE_DECODE, batch.get_sub_batch(i, n_cur)) != 0) {
            return fail("failed to decode the conversation");
        }
    }
    n_past += n;
    return true;
}

// decodes the rows the audio stream has ready
bool fusion_server_realtime_slot::fusion_server_audio_rows() {
    while (true) {
        const int32_t n = fusion_mtmd_audio_stream_step(stream.get(), FUSION_MODEL_TOKEN_NULL);
        if (n == -2) {
            return fail("audio stream error");
        }
        if (n <= 0) {
            return true;
        }
        if (!decode(nullptr, fusion_mtmd_audio_stream_get_output_embd(stream.get()), n, false)) {
            return false;
        }
    }
}

// samples the next text token of a response from the logits of the slot's own last decode; several slots
// respond in turns on the same context, so this runs before any other slot decodes
void fusion_server_realtime_slot::fusion_server_sample_next() {
    sampled = FUSION_MODEL_TOKEN_NULL;
    if (gen.valid() && !gen.next_is_text()) {
        return;
    }
    sampled = fusion_common_sampler_sample(smpl.get(), ctx, -1);
    fusion_common_sampler_accept(smpl.get(), sampled, true);
}

bool fusion_server_realtime_slot::fusion_server_response_start(const fusion_server_realtime_op & op) {
    auto sparams = op.response.sampling;
    n_predict = op.response.n_predict;
    n_decoded = 0;
    cancelled = false;

    if (gen.valid()) {
        // the gen-audio pipeline continues the conversation and follows the model's text/audio switching
        fusion_mtmd_helper::gen_audio::inp inp;
        inp.set_prompt(op.text);
        inp.data.seq_id   = seq_id;
        inp.data.n_past   = n_past;
        inp.data.seed     = sampling.seed;
        inp.data.stream   = true;
        inp.data.out_type = FUSION_MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
        inp.data.out_mode = op.response.out_mode;
        inp.set_lang(op.response.lang);
        // predefined voice -> speaker ref, LFM3 uses the system prompt instead
        if (!op.response.voice.empty() && fusion_mtmd_gen_audio_get_info(mctx).n_voices > 0) {
            fusion_mtmd::bitmap_ptr voice(fusion_mtmd_gen_audio_get_voice(mctx, op.response.voice.c_str()));
            if (!voice) {
                return fail("unknown voice \"" + op.response.voice + "\"", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
            }
            inp.set_speaker_ref(std::move(voice));
        }
        if (gen.set_input(inp.get()) != 0) {
            return fail("failed to start the response");
        }
        // the pipeline may bias some text tokens, e.g. the switch to audio of a text-only response
        for (const auto & b : gen.logit_bias()) {
#ifndef FUSION_SERVER_HAS_REAL_MTMD
            sparams.logit_bias.push_back(b);
#else
            fusion_model_logit_bias lb;
            lb.token = (fusion_model_token) b.token;
            lb.bias = b.bias;
            sparams.logit_bias.push_back(lb);
#endif
        }
        int32_t ret;
        while ((ret = gen.step_prompt(fusion_model_n_batch(ctx))) > 0) {
        }
        if (ret < 0) {
            return fail("failed to start the response");
        }
        const float * h = fusion_model_get_embeddings_ith(ctx, -1);
        h_state.assign(h, h + fusion_model_model_n_embd(model));
    } else {
        const fusion_model_tokens toks = fusion_common_tokenize(vocab, op.text, false, true);
        if (toks.empty()) {
            return fail("failed to start the response");
        }
        if (!decode(toks.data(), nullptr, (int32_t) toks.size(), true)) {
            return false;
        }
    }
    smpl.reset(fusion_common_sampler_init(model, sparams));
    preserved = sparams.preserved_tokens;
    // the logits of the last decode are this slot's only until another slot decodes
    fusion_server_sample_next();
    responding = true;
    return true;
}

// control tokens stay out of the text, except the preserved ones the client parses (tool calls)
std::string fusion_server_realtime_slot::fusion_server_piece(fusion_model_token tok) const {
    const bool p = preserved.count(tok) > 0;
    return p || !fusion_model_vocab_is_control(vocab, tok) ? fusion_common_token_to_piece(vocab, tok, p) : "";
}

// one text token or audio frame of the response being generated
bool fusion_server_realtime_slot::fusion_server_response_step() {
    bool stop = false;
    fusion_common_chat_input content;
    std::vector<float> audio;

    if (gen.valid()) {
        const float * h_next = nullptr;
        if (gen.step_gen(sampled, h_state.data(), &h_next, &stop) != 0) {
            return fail("response generation failed");
        }
        if (sampled != FUSION_MODEL_TOKEN_NULL && !stop) {
            content.append(fusion_server_piece(sampled), sampled);
        }
        if (h_next) {
            h_state.assign(h_next, h_next + fusion_model_model_n_embd(model));
        }
    } else {
        stop = fusion_model_vocab_is_eog(vocab, sampled);
        if (!stop) {
            content.append(fusion_server_piece(sampled), sampled);
            if (!decode(&sampled, nullptr, 1, true)) {
                return false;
            }
        }
    }
    n_decoded++;

    // the pipeline decodes on its own, the response ends before the context is full
    const bool ctx_full = gen.valid() ?
        fusion_model_memory_seq_pos_max(fusion_model_get_memory(ctx), seq_id) + 2 >= n_ctx :
        n_past + 1 >= n_ctx;
    const bool done = stop || cancelled || ctx_full || (n_predict > 0 && n_decoded >= n_predict);
    if (!done) {
        fusion_server_sample_next();
    }
    if (gen.valid()) {
        if (done) {
            gen.flush();
        }
        int32_t sample_rate = 0;
        const char * data   = nullptr;
        size_t data_len     = 0;
        if (gen.get_output(&sample_rate, &data, &data_len) == 0 && data_len > 0) {
            audio.assign((const float *) data, (const float *) data + data_len / sizeof(float));
        }
    }
    if (!content.empty() || !audio.empty()) {
        fusion_server_send_result(std::move(content), std::move(audio));
    }
    if (done) {
        if (gen.valid()) {
            // the pipeline decoded the response, the sequence ends where it stopped
            n_past = fusion_model_memory_seq_pos_max(fusion_model_get_memory(ctx), seq_id) + 1;
        }
        fusion_server_response_end();
    }
    return true;
}

void fusion_server_realtime_slot::fusion_server_response_end() {
    fusion_server_send_result({}, {}, true);
    responding = false;
    cancelled  = false;
}

//
// full duplex (e.g. Hibiki): one row per frame of input audio, the model speaks while it listens
// row = the stream row (input audio + previous text token) + the embedding of the audio generated at the previous frame
//

bool fusion_server_realtime_slot::fusion_server_duplex_start() {
    // the cells past the window are reused, the window itself must fit
    const int32_t n_swa = fusion_model_model_n_swa(model);
    if (n_ctx < n_swa) {
        return fail("the context of a slot (" + std::to_string(n_ctx) + ") must hold the attention window of the model (" +
                    std::to_string(n_swa) + "), see -c and -np");
    }
    stream.reset(fusion_mtmd_audio_stream_init(mctx, fusion_mtmd_audio_stream_params_default()));
    if (!stream) {
        return fail("failed to initialize the audio stream");
    }
    fusion_mtmd_helper::gen_audio::inp inp;
    inp.data.seq_id   = seq_id;
    inp.data.seed     = sampling.seed;
    inp.data.stream   = true;
    inp.data.out_type = FUSION_MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
    if (gen.set_input(inp.get()) != 0 || gen.step_prompt(fusion_model_n_batch(ctx)) != 0) {
        return fail("failed to start the response");
    }
    fusion_model_memory_seq_rm(fusion_model_get_memory(ctx), seq_id, -1, -1);
    n_past    = 0;
    n_decoded = 0;
    sampled   = FUSION_MODEL_TOKEN_NULL;
    h_state.assign(fusion_model_model_n_embd_inp(model), 0.0f);
    smpl.reset(fusion_common_sampler_init(model, sampling));
    responding = true;
    cancelled  = false;
    return true;
}

bool fusion_server_realtime_slot::fusion_server_duplex_frame() {
    const int32_t n = fusion_mtmd_audio_stream_step(stream.get(), sampled);
    if (n == -2) {
        return fail("audio stream error");
    }
    if (n <= 0) {
        duplex_pending = false;
        return true;
    }
    FUSION_TENSOR_ASSERT(n == 1);

    // the model was trained on streams no longer than its window, so it always saw their start (it acts as an attention sink)
    // once the window is full: the first rows stay, the oldest rows after them go and the rest shifts back, like StreamingLLM
    fusion_model_memory_t mem   = fusion_model_get_memory(ctx);
    const int32_t  n_swa = fusion_model_model_n_swa(model);
    if (n_swa > 0 && n_past >= n_swa && fusion_model_memory_can_shift(mem)) {
        const int32_t n_discard = n_swa / duplex_discard_div;
        fusion_model_memory_seq_rm (mem, seq_id, duplex_n_keep, duplex_n_keep + n_discard);
        fusion_model_memory_seq_add(mem, seq_id, duplex_n_keep + n_discard, -1, -n_discard);
        n_past -= n_discard;
    }

    const float * row = fusion_mtmd_audio_stream_get_output_embd(stream.get());
    std::vector<float> inp(row, row + h_state.size());
    for (size_t i = 0; i < inp.size(); i++) {
        inp[i] += h_state[i];
    }
    if (!decode(nullptr, inp.data(), 1, true)) {
        return false;
    }
    sampled = fusion_common_sampler_sample(smpl.get(), ctx, -1);
    fusion_common_sampler_accept(smpl.get(), sampled, true);

    // copy the hidden state before any other slot decodes
    const float * h = fusion_model_get_embeddings_ith(ctx, -1);
    std::vector<float> h_cur(h, h + fusion_model_model_n_embd(model));
    const float * fb = nullptr;
    if (gen.step_gen(sampled, h_cur.data(), &fb) != 0 || fb == nullptr) {
        return fail("response generation failed");
    }
    h_state.assign(fb, fb + h_state.size());
    n_decoded++;

    fusion_common_chat_input content;
    content.append(fusion_server_piece(sampled), sampled);
    std::vector<float> audio;
    int32_t sample_rate = 0;
    const char * data   = nullptr;
    size_t data_len     = 0;
    if (gen.get_output(&sample_rate, &data, &data_len) == 0 && data_len > 0) {
        audio.assign((const float *) data, (const float *) data + data_len / sizeof(float));
    }
    if (!content.empty() || !audio.empty()) {
        fusion_server_send_result(std::move(content), std::move(audio));
    }
    return true;
}

bool fusion_server_realtime_slot::fusion_server_duplex_update() {
    while (!ops.empty()) {
        fusion_server_realtime_op op = std::move(ops.front());
        ops.pop_front();
        switch (op.action) {
            case FUSION_SERVER_CONTROL_ACTION_AUDIO_APPEND:
                {
                    // the first audio opens the response
                    if (!responding && !fusion_server_duplex_start()) {
                        return false;
                    }
                    fusion_mtmd_audio_stream_push(stream.get(), op.audio.data(), op.audio.size());
                    duplex_pending = true;
                } break;
            case FUSION_SERVER_CONTROL_ACTION_RESPONSE_CANCEL:
                {
                    // the audio after it opens another response
                    if (responding) {
                        stream.reset();
                        gen.reset();
                        duplex_pending = false;
                        cancelled      = true;
                        fusion_server_response_end();
                    }
                } break;
            default:
                break;
        }
    }
    return !responding || !duplex_pending || fusion_server_duplex_frame();
}

bool fusion_server_realtime_slot::update() {
    fusion_model_set_embeddings(ctx, gen.valid());

    if (duplex) {
        return fusion_server_duplex_update();
    }

    if (responding) {
        return fusion_server_response_step();
    }

    while (!ops.empty() && !responding) {
        fusion_server_realtime_op op = std::move(ops.front());
        ops.pop_front();
        switch (op.action) {
            case FUSION_SERVER_CONTROL_ACTION_TEXT_APPEND:
                {
                    const fusion_model_tokens toks = fusion_common_tokenize(vocab, op.text, false, true);
                    if (!toks.empty() && !decode(toks.data(), nullptr, (int32_t) toks.size(), false)) {
                        return false;
                    }
                } break;
            case FUSION_SERVER_CONTROL_ACTION_AUDIO_APPEND:
                {
                    if (!stream) {
                        stream.reset(fusion_mtmd_audio_stream_init(mctx, fusion_mtmd_audio_stream_params_default()));
                        if (!stream) {
                            return fail("failed to initialize the audio stream");
                        }
                    }
                    fusion_mtmd_audio_stream_push(stream.get(), op.audio.data(), op.audio.size());
                    if (!fusion_server_audio_rows()) {
                        return false;
                    }
                } break;
            case FUSION_SERVER_CONTROL_ACTION_AUDIO_COMMIT:
            case FUSION_SERVER_CONTROL_ACTION_AUDIO_END:
                {
                    // the end of the audio of a turn
                    if (stream) {
                        fusion_mtmd_audio_stream_flush(stream.get(), true);
                        if (!fusion_server_audio_rows()) {
                            return false;
                        }
                        stream.reset();
                    }
                } break;
            case FUSION_SERVER_CONTROL_ACTION_RESPONSE_CREATE:
                {
                    if (!fusion_server_response_start(op)) {
                        return false;
                    }
                } break;
            case FUSION_SERVER_CONTROL_ACTION_CLEAR:
                {
                    fusion_model_memory_seq_rm(fusion_model_get_memory(ctx), seq_id, -1, -1);
                    stream.reset();
                    n_past = 0;
                } break;
            default:
                break;
        }
    }
    return true;
}
