// Adapted from the pinned upstream model-server sources (tools/server/server-common.cpp @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#include "model_shim_arg.h"
#include "model_shim_common.h"
#include "model_shim_misc.h"
#include "model_shim_log.h"
#include "model_shim_runtime.h"
#include "model_shim_mtmd.h"
#include "model_shim_mtmd.h"
#include "model_shim_chat.h"
#include "model_shim_misc.h"
#include "model_shim_misc.h"

#include "model_common.h"

#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <sstream>
#include <fstream>
#include <limits>
#include <cstring>
#include <type_traits>
#include <atomic>
#include <chrono>
#include <iostream>
#include <thread>

#ifdef _WIN32
// windows.h defines min and max as macros, which breaks std::min and std::max
#define FUSION_SERVER_WIN32_LEAN_AND_MEAN
#ifndef FUSION_SERVER_NOMINMAX
#   define FUSION_SERVER_NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#else
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
#define FUSION_SERVER_WIN32_LEAN_AND_MEAN
#ifndef FUSION_SERVER_NOMINMAX
#   define FUSION_SERVER_NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__) && defined(__MACH__)
#include <mach-o/dyld.h>
#include <limits.h>
#else
#include <unistd.h>
#endif

std::filesystem::path fusion_server_get_server_exec_path() {
#if defined(_WIN32)
    wchar_t buf[32768] = { 0 };  // Large buffer to handle long paths
    DWORD len = GetModuleFileNameW(nullptr, buf, _countof(buf));
    if (len == 0 || len >= _countof(buf)) {
        throw std::runtime_error("GetModuleFileNameW failed or path too long");
    }
    return std::filesystem::path(buf);
#elif defined(__APPLE__) && defined(__MACH__)
    char small_path[PATH_MAX];
    uint32_t size = sizeof(small_path);

    if (_NSGetExecutablePath(small_path, &size) == 0) {
        // resolve any symlinks to get absolute path
        try {
            return std::filesystem::canonical(std::filesystem::path(small_path));
        } catch (...) {
            return std::filesystem::path(small_path);
        }
    } else {
        // buffer was too small, allocate required size and call again
        std::vector<char> buf(size);
        if (_NSGetExecutablePath(buf.data(), &size) == 0) {
            try {
                return std::filesystem::canonical(std::filesystem::path(buf.data()));
            } catch (...) {
                return std::filesystem::path(buf.data());
            }
        }
        throw std::runtime_error("_NSGetExecutablePath failed after buffer resize");
    }
#else
    char path[FILENAME_MAX];
    ssize_t count = readlink("/proc/self/exe", path, FILENAME_MAX);
    if (count <= 0) {
        throw std::runtime_error("failed to resolve /proc/self/exe");
    }
    return std::filesystem::path(std::string(path, count));
#endif
}

fusion_server_json fusion_server_format_error_response(const std::string & message, const enum fusion_server_error_type type) {
    std::string type_str;
    int code = 500;
    switch (type) {
        case FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST:
            type_str = "invalid_request_error";
            code = 400;
            break;
        case FUSION_SERVER_ERROR_TYPE_AUTHENTICATION:
            type_str = "authentication_error";
            code = 401;
            break;
        case FUSION_SERVER_ERROR_TYPE_NOT_FOUND:
            type_str = "not_found_error";
            code = 404;
            break;
        case FUSION_SERVER_ERROR_TYPE_SERVER:
            type_str = "server_error";
            code = 500;
            break;
        case FUSION_SERVER_ERROR_TYPE_PERMISSION:
            type_str = "permission_error";
            code = 403;
            break;
        case FUSION_SERVER_ERROR_TYPE_NOT_SUPPORTED:
            type_str = "not_supported_error";
            code = 501;
            break;
        case FUSION_SERVER_ERROR_TYPE_UNAVAILABLE:
            type_str = "unavailable_error";
            code = 503;
            break;
        case FUSION_SERVER_ERROR_TYPE_EXCEED_CONTEXT_SIZE:
            type_str = "exceed_context_size_error";
            code = 400;
            break;
    }
    return fusion_server_json {
        {"code", code},
        {"message", message},
        {"type", type_str},
    };
}

//
// server_slot_stats
//

fusion_server_json fusion_server_slot_stats::fusion_server_to_json() const {
    fusion_server_json base = {
        {"cache_n",                n_prompt_cached},

        {"prompt_n",               n_prompt_processed},
        {"prompt_ms",              fusion_server_t_prompt_ms()},
        {"prompt_per_token_ms",    fusion_server_t_prompt_per_token_ms()},
        {"prompt_per_second",      fusion_server_n_prompt_tps()},

        {"predicted_n",            n_gen},
        {"predicted_ms",           fusion_server_t_gen_ms()},
        {"predicted_per_token_ms", fusion_server_t_gen_per_token_ms()},
        {"predicted_per_second",   fusion_server_n_gen_tps()},
    };

    if (n_draft_tokens > 0) {
        base["draft_n"]          = n_draft_tokens;
        base["draft_n_accepted"] = n_draft_accepted;
    }

    return base;
}

//
// random string / id
//

std::string fusion_server_random_string() {
    static const std::string str("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz");

    std::random_device rd;
    std::mt19937 generator(rd());

    std::string result(32, ' ');

    for (int i = 0; i < 32; ++i) {
        result[i] = str[generator() % str.size()];
    }

    return result;
}

std::string fusion_server_gen_chatcmplid() {
    return "chatcmpl-" + fusion_server_random_string();
}

std::string fusion_server_gen_tool_call_id() {
    return fusion_server_random_string();
}

std::string fusion_server_get_media_marker(bool use_global) {
    if (!use_global) {
        return std::string("<__media_") + fusion_server_random_string() + "__>";
    }
    static const std::string marker = []() {
        // allow user to pin a reproducible marker via env var
        const char * env = getenv("LLAMA_MEDIA_MARKER");
        if (env && env[0] != '\0') {
            return std::string(env);
        }
        return fusion_server_get_media_marker(false);
    }();
    return marker;
}

//
// audio utils
//

std::string fusion_server_pcm_f32_to_s16(const float * samples, size_t n) {
    std::string bytes(n * sizeof(int16_t), '\0');
    for (size_t i = 0; i < n; i++) {
        const int16_t v = (int16_t) std::lround(std::max(-1.0f, std::min(1.0f, samples[i])) * 32767.0f);
        memcpy(&bytes[2 * i], &v, sizeof(v));
    }
    return bytes;
}

//
// model output modalities
//

std::vector<std::string> fusion_server_model_output_modalities(fusion_common_decision_type decision_type, bool has_cap_chat, bool has_cap_tts) {
    std::vector<std::string> out;
    switch (decision_type) {
        case FUSION_COMMON_DECISION_TYPE_OPENJEV:
        case FUSION_COMMON_DECISION_TYPE_LEV:
        case FUSION_COMMON_DECISION_TYPE_KEV:
        case FUSION_COMMON_DECISION_TYPE_NIMBLE:
        case FUSION_COMMON_DECISION_TYPE_LAYA:
        case FUSION_COMMON_DECISION_TYPE_CLEF:
        case FUSION_COMMON_DECISION_TYPE_PPLX_DECIDER:
        case FUSION_COMMON_DECISION_TYPE_VLLM_DECISION2:
        case FUSION_COMMON_DECISION_TYPE_VLLM_D3:
        case FUSION_COMMON_DECISION_TYPE_LFM2_D1:
        case FUSION_COMMON_DECISION_TYPE_LFM2_D1_OMNI:
        case FUSION_COMMON_DECISION_TYPE_H2O_LIGHTNING:
        case FUSION_COMMON_DECISION_TYPE_MINICPM_OCR_JEV:
        case FUSION_COMMON_DECISION_TYPE_LFM3_D1:
        case FUSION_COMMON_DECISION_TYPE_LFM3_D1_OMNI:
        case FUSION_COMMON_DECISION_TYPE_CLEF_OMNI:
            out = {"decisions"};
            break;
        case FUSION_COMMON_DECISION_TYPE_GRANITE_SWITCH:
            out = {"text", "decisions"};
            break;
        default:
            // a tts-only model cannot generate text
            if (has_cap_chat || !has_cap_tts) {
                // fallback when there is no decision type or the metadata is bad
                out = {"text"};
            }
            break;
    }
    if (has_cap_tts) {
        out.push_back("audio");
    }
    return out;
}

std::vector<std::string> fusion_server_model_output_modalities(const fusion_model * model, bool has_cap_chat, bool has_cap_tts) {
    return fusion_server_model_output_modalities(fusion_common_get_decision_type(model), has_cap_chat, has_cap_tts);
}

fusion_server_json fusion_server_model_architecture_json(
        bool inp_image,
        bool inp_audio,
        bool inp_video,
        const std::vector<std::string> & output_modalities) {
    std::vector<std::string> input_modalities = {"text"};
    if (inp_image) {
        input_modalities.push_back("image");
    }
    if (inp_audio) {
        input_modalities.push_back("audio");
    }
    if (inp_video) {
        input_modalities.push_back("video");
    }

    return {
        {"input_modalities",  input_modalities},
        {"output_modalities", output_modalities},
    };
}

//
// lora utils
//

bool fusion_server_lora_all_alora(const std::vector<fusion_common_adapter_lora_info> & loras) {
    bool found_alora = false;
    for (const auto & fusion_server_lora : loras) {
        if (fusion_server_lora.scale != 0) {
            if (fusion_model_adapter_get_alora_n_invocation_tokens(fusion_server_lora.ptr) == 0) {
                return false;
            }
            found_alora = true;
        }
    }
    return found_alora;
}

bool fusion_server_lora_should_clear_cache(
        const std::vector<fusion_common_adapter_lora_info> & current,
        const std::vector<fusion_common_adapter_lora_info> & fusion_server_next) {

    if (fusion_server_are_lora_equal(current, fusion_server_next)) {
        return false;
    }

    return (
        !(fusion_server_lora_get_enabled_ids(current).empty() || fusion_server_lora_all_alora(current)) ||
        !fusion_server_lora_all_alora(fusion_server_next));
}

std::map<int, float> fusion_server_parse_lora_request(const fusion_server_json & data) {
    std::map<int, float> fusion_server_lora;

    // set value
    for (const auto & entry : data) {
        int id      = fusion_server_json_value(entry, "id", -1);
        float scale = fusion_server_json_value(entry, "scale", 0.0f);
        fusion_server_lora[id] = scale;
    }

    return fusion_server_lora;
}

bool fusion_server_are_lora_equal(
        const std::vector<fusion_common_adapter_lora_info> & l1,
        const std::vector<fusion_common_adapter_lora_info> & l2) {
    if (l1.size() != l2.size()) {
        return false;
    }
    for (size_t i = 0; i < l1.size(); ++i) {
        // we don't check lora.path to reduce the time complexity
        if (l1[i].scale != l2[i].scale || l1[i].ptr != l2[i].ptr) {
            return false;
        }
    }
    return true;
}

std::vector<size_t> fusion_server_lora_get_enabled_ids(const std::vector<fusion_common_adapter_lora_info> & loras) {
    std::vector<size_t> enabled_ids;
    for (size_t i = 0; i < loras.size(); ++i) {
        if (loras[i].scale > 0) {
            enabled_ids.push_back(i);
        }
    }
    return enabled_ids;
}

//
// base64 utils (NOT-IMPLEMENTED-TRACKED[E-056]: use the base64::decode from base64.hpp)
//

static const std::string base64_chars =
             "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
             "abcdefghijklmnopqrstuvwxyz"
             "0123456789+/";

static inline bool fusion_server_is_base64(uint8_t c) {
    return (isalnum(c) || (c == '+') || (c == '/'));
}

static inline fusion_server_raw_buffer fusion_server_base64_decode_impl(const std::string & encoded_string) {
    int i = 0;
    int j = 0;
    int in_ = 0;

    int in_len = encoded_string.size();

    uint8_t char_array_4[4];
    uint8_t char_array_3[3];

    fusion_server_raw_buffer ret;

    while (in_len-- && (encoded_string[in_] != '=') && fusion_server_is_base64(encoded_string[in_])) {
        char_array_4[i++] = encoded_string[in_]; in_++;
        if (i == 4) {
            for (i = 0; i < 4; i++) {
                char_array_4[i] = base64_chars.find(char_array_4[i]);
            }

            char_array_3[0] = ((char_array_4[0]      ) << 2) + ((char_array_4[1] & 0x30) >> 4);
            char_array_3[1] = ((char_array_4[1] & 0xf) << 4) + ((char_array_4[2] & 0x3c) >> 2);
            char_array_3[2] = ((char_array_4[2] & 0x3) << 6) +   char_array_4[3];

            for (i = 0; (i < 3); i++) {
                ret.push_back(char_array_3[i]);
            }

            i = 0;
        }
    }

    if (i) {
        for (j = i; j < 4; j++) {
            char_array_4[j] = 0;
        }

        for (j = 0; j < 4; j++) {
            char_array_4[j] = base64_chars.find(char_array_4[j]);
        }

        char_array_3[0] = ((char_array_4[0]      ) << 2) + ((char_array_4[1] & 0x30) >> 4);
        char_array_3[1] = ((char_array_4[1] & 0xf) << 4) + ((char_array_4[2] & 0x3c) >> 2);
        char_array_3[2] = ((char_array_4[2] & 0x3) << 6) +   char_array_4[3];

        for (j = 0; j < i - 1; j++) {
            ret.push_back(char_array_3[j]);
        }
    }

    return ret;
}

//
// server_tokens implementation
//

namespace {

constexpr uint32_t FUSION_SERVER_TOKENS_STATE_VERSION = 1;

uint32_t fusion_server_tokens_state_u32(size_t value) {
    if (value > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("Server tokens state is too large");
    }
    return value;
}

class fusion_server_tokens_state_writer {
public:
    template <typename T>
    void write(T value) {
        static_assert(std::is_trivially_copyable<T>::value, "T must be trivially copyable");
        const auto * ptr = reinterpret_cast<const char *>(&value);
        data.insert(data.end(), ptr, ptr + sizeof(value));
    }

    template <typename T>
    void write(const std::vector<T> & values) {
        static_assert(std::is_trivially_copyable<T>::value, "T must be trivially copyable");
        write(fusion_server_tokens_state_u32(values.size()));
        if (values.empty()) {
            return;
        }
        const auto * ptr = reinterpret_cast<const char *>(values.data());
        data.insert(data.end(), ptr, ptr + values.size() * sizeof(T));
    }

    void write_media_chunk(const fusion_mtmd_input_chunk * chunk) {
        size_t chunk_size = 0;
        if (fusion_mtmd_input_chunk_save(chunk, nullptr, 0, &chunk_size) != 0 || chunk_size == 0) {
            throw std::runtime_error("Cannot serialize media chunk in server tokens");
        }
        std::vector<char> chunk_data(fusion_server_tokens_state_u32(chunk_size));
        if (fusion_mtmd_input_chunk_save(chunk, chunk_data.data(), chunk_data.size(), nullptr) != 0) {
            throw std::runtime_error("Cannot serialize media chunk in server tokens");
        }
        write(chunk_data);
    }

    std::vector<char> take() {
        data.resize((data.size() + sizeof(fusion_model_token) - 1) / sizeof(fusion_model_token) * sizeof(fusion_model_token), 0);
        return std::move(data);
    }

private:
    std::vector<char> data;
};

class fusion_server_tokens_state_reader {
public:
    fusion_server_tokens_state_reader(const char * data, size_t size) : data(data), size(size) {}

    template <typename T>
    T read() {
        static_assert(std::is_trivially_copyable<T>::value, "T must be trivially copyable");
        if (size - pos < sizeof(T)) {
            throw std::runtime_error("Unexpected end of server tokens state");
        }
        T value;
        std::memcpy(&value, data + pos, sizeof(value));
        pos += sizeof(value);
        return value;
    }

    template <typename T>
    std::vector<T> read_vector() {
        static_assert(std::is_trivially_copyable<T>::value, "T must be trivially copyable");
        const uint32_t n_values = read<uint32_t>();
        // reject before resizing, so that a small corrupted payload cannot request a huge allocation
        if (n_values > remaining() / sizeof(T)) {
            throw std::runtime_error("Unexpected end of server tokens state");
        }
        std::vector<T> values(n_values);
        if (n_values > 0) {
            std::memcpy(values.data(), data + pos, values.size() * sizeof(T));
            pos += values.size() * sizeof(T);
        }
        return values;
    }

    size_t remaining() const {
        return size - pos;
    }

private:
    const char * data;
    size_t size;
    size_t pos = 0;
};

} // namespace

fusion_server_tokens::fusion_server_tokens(fusion_mtmd::input_chunks & fusion_mtmd_chunks, bool has_mtmd) : has_mtmd(has_mtmd) {
    for (size_t i = 0; i < fusion_mtmd_chunks.size(); ++i) {
        push_back(fusion_mtmd_chunks[i]);
    }
}

fusion_server_tokens::fusion_server_tokens(const fusion_model_tokens & tokens, bool has_mtmd) : has_mtmd(has_mtmd), tokens(tokens) {
    fusion_server_update_hashes();
}

fusion_model_pos fusion_server_tokens::fusion_server_pos_next(int64_t n_tokens) const {
    if (!has_mtmd) {
        if (n_tokens < 0) {
            return tokens.size();
        }

        return n_tokens;
    }

    if (n_tokens < 0) {
        fusion_model_pos res = tokens.size();

        for (auto it = map_idx_to_media.begin(); it != map_idx_to_media.end(); ++it) {
            const auto & chunk = it->second;
            res += fusion_mtmd_input_chunk_get_n_pos(chunk.get()) - fusion_mtmd_input_chunk_get_n_tokens(chunk.get());
        }

        return res;
    }

    int64_t idx = 0;
    fusion_model_pos pos = 0;

    FUSION_TENSOR_ASSERT(n_tokens <= (int64_t)tokens.size());

    while (idx < n_tokens) {
        const auto media_it = map_idx_to_media.find(idx);
        if (media_it != map_idx_to_media.end()) {
            const auto & chunk = media_it->second;
            const fusion_model_pos n_pos = fusion_mtmd_input_chunk_get_n_pos(chunk.get());
            const size_t n_tok = fusion_mtmd_input_chunk_get_n_tokens(chunk.get());

            pos += n_pos;
            idx += n_tok;
        } else {
            pos++;
            idx++;
        }
    }

    return pos;
}

size_t fusion_server_tokens::fusion_server_size_up_to_pos(fusion_model_pos max_pos) const {
    if (!has_mtmd) {
        return std::min((size_t)max_pos, tokens.size());
    }

    size_t idx = 0;
    fusion_model_pos pos = 0;

    while (idx < tokens.size()) {
        const auto media_it = map_idx_to_media.find(idx);
        if (media_it != map_idx_to_media.end()) {
            const auto & chunk = media_it->second;
            const fusion_model_pos n_pos = fusion_mtmd_input_chunk_get_n_pos(chunk.get());
            const size_t n_tok = fusion_mtmd_input_chunk_get_n_tokens(chunk.get());

            pos += n_pos;
            idx += n_tok;
        } else {
            pos++;
            idx++;
        }

        if (pos >= max_pos) {
            break;
        }
    }

    return idx;
}

std::string fusion_server_tokens::str() const {
    std::ostringstream oss;
    oss << "tokens: ";
    for (size_t idx = 0; idx < tokens.size(); ++idx) {
        fusion_model_token t = tokens[idx];
        oss << "idx:" << idx << " ";
        if (t == FUSION_MODEL_TOKEN_NULL) {
            oss << "<embd> ";
        } else {
            oss << t << " ";
        }
    }
    oss << "\n";
    oss << "image idx: ";
    for (const auto & it : map_idx_to_media) {
        oss << it.first << ", ";
    }
    return oss.str();
}

const fusion_mtmd::input_chunk_ptr & fusion_server_tokens::fusion_server_find_chunk(size_t idx) const {
    auto it = map_idx_to_media.find(idx);
    if (it != map_idx_to_media.end()) {
        return it->second;
    }
    throw std::runtime_error("Chunk not found");
}

std::pair<const fusion_mtmd::input_chunk_ptr *, size_t> fusion_server_tokens::fusion_server_find_next_media_chunk(size_t idx) const {
    auto it = map_idx_to_media.upper_bound(idx);
    if (it != map_idx_to_media.end()) {
        return { &it->second, it->first };
    }
    return { nullptr, 0 };
}

void fusion_server_tokens::push_back(fusion_model_token tok) {
    if (tok == FUSION_MODEL_TOKEN_NULL) {
        throw std::runtime_error("Invalid token");
    }
    tokens.emplace_back(tok);
    fusion_server_update_hashes();
}

void fusion_server_tokens::push_back(const fusion_mtmd_input_chunk * chunk) {
    auto type = fusion_mtmd_input_chunk_get_type(chunk);
    if (type == FUSION_MTMD_INPUT_CHUNK_TYPE_IMAGE || type == FUSION_MTMD_INPUT_CHUNK_TYPE_AUDIO) {
        FUSION_TENSOR_ASSERT(has_mtmd);
        const size_t n_tokens = fusion_mtmd_input_chunk_get_n_tokens(chunk);
        size_t start_idx = tokens.size();
        for (size_t i = 0; i < n_tokens; ++i) {
            tokens.emplace_back(FUSION_MODEL_TOKEN_NULL);
        }
        fusion_mtmd::input_chunk_ptr new_chunk(fusion_mtmd_input_chunk_copy(chunk));
        map_idx_to_media[start_idx] = std::move(new_chunk);
        fusion_server_update_hashes();
    } else if (type == FUSION_MTMD_INPUT_CHUNK_TYPE_TEXT) {
        size_t n_tokens;
        const auto * text_tokens = fusion_mtmd_input_chunk_get_tokens_text(chunk, &n_tokens);
        for (size_t i = 0; i < n_tokens; ++i) {
            push_back(text_tokens[i]);
        }
    } else {
        FUSION_TENSOR_ABORT("Invalid chunk type");
    }
}

void fusion_server_tokens::fusion_server_push_back_placeholder(const fusion_mtmd_input_chunk * chunk) {
    auto type = fusion_mtmd_input_chunk_get_type(chunk);
    if (type == FUSION_MTMD_INPUT_CHUNK_TYPE_IMAGE || type == FUSION_MTMD_INPUT_CHUNK_TYPE_AUDIO) {
        FUSION_TENSOR_ASSERT(has_mtmd);
        fusion_mtmd::input_chunk_ptr new_chunk(fusion_mtmd_input_chunk_get_placeholder(chunk));
        FUSION_TENSOR_ASSERT(new_chunk != nullptr && "failed to create placeholder chunk");
        const size_t n_tokens = fusion_mtmd_input_chunk_get_n_tokens(chunk);
        size_t start_idx = tokens.size();
        for (size_t i = 0; i < n_tokens; ++i) {
            tokens.emplace_back(FUSION_MODEL_TOKEN_NULL);
        }
        map_idx_to_media[start_idx] = std::move(new_chunk);
        fusion_server_update_hashes();
    } else {
        push_back(chunk);
    }
}

void fusion_server_tokens::push_back(fusion_server_tokens & tokens) {
    size_t start_idx = size();
    for (size_t i = 0; i < tokens.size(); i++) {
        push_back(tokens[i]);
    }
    if (tokens.has_mtmd) {
        // Assert if we are copying MTMD chunks to a server_tokens that does not have mtmd.
        // We could also just check, but this will prevent silently dropping MTMD data.
        FUSION_TENSOR_ASSERT(has_mtmd);
        for (auto it = tokens.map_idx_to_media.begin(); it != tokens.map_idx_to_media.end(); ) {
            auto * chunk = tokens.map_idx_to_media[it->first].get();
            fusion_mtmd::input_chunk_ptr new_chunk(fusion_mtmd_input_chunk_copy(chunk));
            map_idx_to_media[start_idx + it->first] = std::move(new_chunk);
        }
    }
}

void fusion_server_tokens::insert(const fusion_model_tokens & inp_tokens) {
    tokens.insert(tokens.end(), inp_tokens.begin(), inp_tokens.end());
    fusion_server_update_hashes();
}

const fusion_model_tokens & fusion_server_tokens::fusion_server_get_tokens() const {
    FUSION_TENSOR_ASSERT(!has_mtmd);
    return tokens;
}

std::vector<char> fusion_server_tokens::fusion_server_serialize() const {
    static_assert(sizeof(fusion_model_token) == sizeof(uint32_t), "unexpected fusion_model_token size");

    fusion_server_tokens_state_writer writer;
    writer.write((fusion_model_token) FUSION_MODEL_TOKEN_NULL);
    writer.write(FUSION_SERVER_TOKENS_STATE_VERSION);
    writer.write(tokens);

    std::vector<uint32_t> media_keys;
    media_keys.reserve(map_idx_to_media.size());
    for (const auto & item : map_idx_to_media) {
        media_keys.push_back(fusion_server_tokens_state_u32(item.first));
    }
    writer.write(media_keys);

    for (const auto & item : map_idx_to_media) {
        writer.write_media_chunk(item.second.get());
    }

    return writer.take();
}

fusion_server_tokens fusion_server_tokens::fusion_server_deserialize(const fusion_model_tokens & packed, bool has_mtmd) {
    static_assert(sizeof(fusion_model_token) == sizeof(uint32_t), "unexpected fusion_model_token size");

    if (packed.empty() || packed[0] != FUSION_MODEL_TOKEN_NULL) {
        // plain token list, as written by older versions
        return fusion_server_tokens(packed, has_mtmd);
    }

    fusion_server_tokens_state_reader reader(reinterpret_cast<const char *>(packed.data()), packed.size() * sizeof(fusion_model_token));
    reader.read<fusion_model_token>(); // format marker
    if (reader.read<uint32_t>() != FUSION_SERVER_TOKENS_STATE_VERSION) {
        throw std::runtime_error("Unsupported server tokens state version");
    }

    const fusion_model_tokens tokens = reader.read_vector<fusion_model_token>();

    // the media start indices, followed by the media chunks in the same order
    const std::vector<uint32_t> media_keys = reader.read_vector<uint32_t>();
    if (!media_keys.empty() && !has_mtmd) {
        throw std::runtime_error("Cannot restore media tokens without an mmproj");
    }

    fusion_server_tokens result(tokens, has_mtmd);

    for (const uint32_t key : media_keys) {
        const size_t start_idx = key;
        const std::vector<char> chunk_data = reader.read_vector<char>();
        if (chunk_data.empty()) {
            throw std::runtime_error("Cannot load media chunk from server tokens state");
        }

        fusion_mtmd::input_chunk_ptr chunk(fusion_mtmd_input_chunk_load(chunk_data.data(), chunk_data.size()));
        if (!chunk) {
            throw std::runtime_error("Cannot load media chunk from server tokens state");
        }
        result.map_idx_to_media[start_idx] = std::move(chunk);
    }

    // the hashes from the constructor do not include the media chunks
    result.hashes.clear();
    result.fusion_server_update_hashes();

    if (reader.remaining() >= sizeof(fusion_model_token)) {
        throw std::runtime_error("Trailing data in server tokens state");
    }

    return result;
}

fusion_model_tokens fusion_server_tokens::fusion_server_get_text_tokens() const {
    fusion_model_tokens res;
    res.reserve(tokens.size());
    for (fusion_model_token t : tokens) {
        if (t != FUSION_MODEL_TOKEN_NULL) {
            res.push_back(t);
        }
    }
    return res;
}

void fusion_server_tokens::fusion_server_set_token(fusion_model_pos pos, fusion_model_token id) {
    FUSION_TENSOR_ASSERT(!has_mtmd); // only allow this if mtmd is disabled
    tokens[pos] = id;
    hashes.resize(std::min(hashes.size(), (size_t) pos / hash_block_size));
}

void fusion_server_tokens::fusion_server_keep_first(size_t n) {
    FUSION_TENSOR_ASSERT(n <= tokens.size());
    if (has_mtmd) {
        if (n == tokens.size()) {
            return; // nothing to do
        }
        // we throw an error if we try to remove a token in the middle of an image
        // for ex. with input of 5 text tokens and 2 images:
        //    [0] [1] [2] [3] [4] [img0] [img0] [img0] [img1] [img1]
        // n  1   2   3   4   5   6      7      8      9      10
        // allowed to resize      ^                    ^
        // disallowed to resize          ^      ^             ^
        if (n > 0) {
            // make sure we never remove tokens in the middle of an image
            // note that the case where we keep a full image at the end is allowed:
            //   tokens[n - 1] == FUSION_MODEL_TOKEN_NULL && tokens[n] != FUSION_MODEL_TOKEN_NULL
            if (tokens[n - 1] == FUSION_MODEL_TOKEN_NULL && tokens[n] == FUSION_MODEL_TOKEN_NULL) {
                fusion_server_find_chunk(n); // will throw an error if the cut is not at a chunk boundary
            }
        }
        // remove all image chunks that are not used anymore
        for (auto it = map_idx_to_media.begin(); it != map_idx_to_media.end(); ) {
            size_t idx = it->first;
            if (idx >= n) {
                it = map_idx_to_media.erase(it);
            } else {
                ++it;
            }
        }
    }
    tokens.resize(n);
    hashes.resize(std::min(hashes.size(), n / hash_block_size));
}

std::string fusion_server_tokens::fusion_server_detokenize(const fusion_model_context * ctx, bool special) const {
    fusion_model_tokens text_tokens;
    text_tokens.reserve(tokens.size());
    for (const auto & t : tokens) {
        if (t != FUSION_MODEL_TOKEN_NULL) {
            text_tokens.push_back(t);
        }
    }
    return fusion_common_detokenize(ctx, text_tokens, special);
}

size_t fusion_server_tokens::fusion_server_get_common_prefix(const fusion_server_tokens & b) const {
    const size_t max_idx = std::min(tokens.size(), b.tokens.size());

    // the blocks with equal hashes are not compared again
    const size_t min_idx = fusion_server_get_common_prefix_lower(b.fusion_server_get_prefix_hashes());

    if (!has_mtmd) {
        for (size_t i = min_idx; i < max_idx; ++i) {
            if (tokens[i] == b.tokens[i]) {
                continue;
            }

            return i;
        }

        return max_idx;
    }

    for (size_t i = min_idx; i < max_idx; ++i) {
        const fusion_model_token ai =   tokens[i];
        const fusion_model_token bi = b.tokens[i];

        if (ai == FUSION_MODEL_TOKEN_NULL && bi == FUSION_MODEL_TOKEN_NULL) {
            const auto & a_chunk =   fusion_server_find_chunk(i);
            const auto & b_chunk = b.fusion_server_find_chunk(i);

            FUSION_TENSOR_ASSERT(a_chunk && b_chunk);

            const std::string id_ai = fusion_mtmd_input_chunk_get_id(a_chunk.get());
            const std::string id_bi = fusion_mtmd_input_chunk_get_id(b_chunk.get());

            const size_t n_tok_a = fusion_mtmd_input_chunk_get_n_tokens(a_chunk.get());
            const size_t n_tok_b = fusion_mtmd_input_chunk_get_n_tokens(b_chunk.get());

            if (id_ai == id_bi && n_tok_a == n_tok_b) {
                FUSION_TENSOR_ASSERT(n_tok_a > 0 && "Invalid media chunk"); // should never happen
                i += n_tok_a - 1; // will be +1 by the for loop
                continue;
            }

            return i;
        }

        if (ai == bi) {
            continue;
        }

        return i;
    }

    return max_idx; // all tokens are equal
}

void fusion_server_tokens::fusion_server_update_hashes() {
    const size_t n_blocks = tokens.size() / hash_block_size;

    std::string buf;
    const auto append = [&buf](const void * data, size_t len) {
        buf.append((const char *) data, len);
    };

    for (size_t k = hashes.size(); k < n_blocks; k++) {
        const size_t i_begin = k * hash_block_size;
        const size_t i_end   = i_begin + hash_block_size;

        // the previous hash comes first, zeros for the first block
        const fusion_server_prefix_hash prev = k > 0 ? hashes[k - 1] : fusion_server_prefix_hash{};

        buf.clear();
        append(prev.data(), prev.size());
        append(tokens.data() + i_begin, hash_block_size * sizeof(fusion_model_token));

        // a media chunk is hashed in the block of its first token, it can span over many blocks
        for (auto it = map_idx_to_media.lower_bound(i_begin); it != map_idx_to_media.end() && it->first < i_end; ++it) {
            const std::string_view id = fusion_mtmd_input_chunk_get_id(it->second.get());
            const uint64_t fields[]   = { it->first, fusion_mtmd_input_chunk_get_n_tokens(it->second.get()), id.size() };
            append(fields, sizeof(fields));
            append(id.data(), id.size());
        }

        hashes.push_back(fusion_common_hash_sha256(buf.data(), buf.size()));
    }
}

size_t fusion_server_tokens::fusion_server_get_common_prefix_lower(const std::vector<fusion_server_prefix_hash> & b_hashes) const {
    const auto & a_hashes = hashes;

    // a hash covers all the tokens before it, so the equal entries come first
    size_t lo = 0;
    size_t hi = std::min(a_hashes.size(), b_hashes.size());
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (a_hashes[mid] == b_hashes[mid]) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    size_t n = lo * hash_block_size;

    // do not cut a media chunk, go back to its start
    auto it = map_idx_to_media.upper_bound(n);
    if (it != map_idx_to_media.begin()) {
        --it;
        if (it->first < n && n < it->first + fusion_mtmd_input_chunk_get_n_tokens(it->second.get())) {
            n = it->first;
        }
    }

    return n;
}

fusion_common_chat_msg_spans fusion_server_tokens::fusion_server_find_message_spans(const fusion_common_chat_msg_delimiters & delims) const {
    std::map<size_t, size_t> skips;
    for (const auto & it : map_idx_to_media) {
        skips[it.first] = fusion_mtmd_input_chunk_get_n_tokens(it.second.get());
    }
    return delims.split(tokens, skips);
}

bool fusion_server_tokens::fusion_server_validate(const struct fusion_model_context * ctx) const {
    const fusion_model * model = fusion_model_get_model(ctx);
    const fusion_model_vocab * vocab = fusion_model_model_get_vocab(model);
    const int32_t n_vocab = fusion_model_vocab_n_tokens(vocab);
    size_t n_media = 0;

    for (size_t i = 0; i < tokens.size(); ++i) {
        const auto & t = tokens[i];
        if (t == FUSION_MODEL_TOKEN_NULL) {
            try {
                const auto & chunk = fusion_server_find_chunk(i);
                if (fusion_mtmd_input_chunk_get_type(chunk.get()) == FUSION_MTMD_INPUT_CHUNK_TYPE_TEXT) {
                    return false;
                }
                const size_t n_tokens = fusion_mtmd_input_chunk_get_n_tokens(chunk.get());
                const fusion_model_pos n_pos = fusion_mtmd_input_chunk_get_n_pos(chunk.get());
                if (n_tokens == 0 || n_pos <= 0 || n_tokens > tokens.size() - i) {
                    return false;
                }
                for (size_t j = i; j < i + n_tokens; ++j) {
                    if (tokens[j] != FUSION_MODEL_TOKEN_NULL) {
                        return false;
                    }
                }
                ++n_media;
                i += n_tokens - 1;
            } catch (const std::exception & e) {
                return false;
            }
        } else if (t < 0 || t >= n_vocab) {
            return false;
        }
    }
    return n_media == map_idx_to_media.size();
}

fusion_server_tokens fusion_server_tokens::clone() const {
    fusion_server_tokens res;
    res.has_mtmd = has_mtmd;
    res.tokens   = tokens;
    res.hashes   = hashes;
    for (auto it = map_idx_to_media.begin(); it != map_idx_to_media.end(); ++it) {
        size_t idx = it->first;
        const fusion_mtmd::input_chunk_ptr & chunk = it->second;
        res.map_idx_to_media[idx] = fusion_mtmd::input_chunk_ptr(fusion_mtmd_input_chunk_copy(chunk.get()));
    }
    return res;
}

//
// tokenizer and input processing utils
//

bool fusion_server_json_is_array_of_numbers(const fusion_server_json & data) {
    if (data.is_array()) {
        for (const auto & e : data) {
            if (!e.is_number_integer()) {
                return false;
            }
        }
        return true;
    }
    return false;
}

bool fusion_server_json_is_array_of_mixed_numbers_strings(const fusion_server_json & data) {
    bool seen_string = false;
    bool seen_number = false;
    if (data.is_array()) {
        for (const auto & e : data) {
            seen_string |= e.is_string();
            seen_number |= e.is_number_integer();
            if (seen_number && seen_string) {
                return true;
            }
        }
    }
    return false;
}

bool fusion_server_json_is_array_and_contains_numbers(const fusion_server_json & data) {
    if (data.is_array()) {
        for (const auto & e : data) {
            if (e.is_number_integer()) {
                return true;
            }
        }
        return false;
    }
    return false;
}

fusion_server_json fusion_server_json_get_nested_values(const std::vector<std::string> & paths, const fusion_server_json & js) {
    fusion_server_json result = fusion_server_json::object();

    for (const std::string & path : paths) {
        fusion_server_json current = js;
        const auto keys = fusion_common_string_split<std::string>(path, /*separator*/ '/');
        bool valid_path = true;
        for (const std::string & k : keys) {
            if (valid_path && current.is_object() && current.contains(k)) {
                current = current[k];
            } else {
                valid_path = false;
            }
        }
        if (valid_path) {
            result[path] = current;
        }
    }
    return result;
}

fusion_model_tokens fusion_server_tokenize_mixed(const fusion_model_vocab * vocab, const fusion_server_json & json_prompt, bool add_special, bool parse_special) {
    // If `add_bos` is true, we only add BOS, when json_prompt is a string,
    // or the first element of the json_prompt array is a string.
    fusion_model_tokens prompt_tokens;

    if (json_prompt.is_array()) {
        bool first = true;
        for (const auto & p : json_prompt) {
            if (p.is_string()) {
                auto s = p.template get<std::string>();

                fusion_model_tokens p;
                if (first) {
                    p = fusion_common_tokenize(vocab, s, add_special, parse_special);
                    first = false;
                } else {
                    p = fusion_common_tokenize(vocab, s, false, parse_special);
                }

                prompt_tokens.insert(prompt_tokens.end(), p.begin(), p.end());
            } else {
                if (first) {
                    first = false;
                }

                prompt_tokens.push_back(p.template get<fusion_model_token>());
            }
        }
    } else {
        auto s = json_prompt.template get<std::string>();
        prompt_tokens = fusion_common_tokenize(vocab, s, add_special, parse_special);
    }

    return prompt_tokens;
}

size_t fusion_server_validate_utf8(const std::string& text) {
    size_t len = text.size();
    if (len == 0) return 0;

    // Check the last few bytes to see if a multi-byte character is cut off
    for (size_t i = 1; i <= 4 && i <= len; ++i) {
        unsigned char c = text[len - i];
        // Check for start of a multi-byte sequence from the end
        if ((c & 0xE0) == 0xC0) {
            // 2-byte character start: 110xxxxx
            // Needs at least 2 bytes
            if (i < 2) return len - i;
        } else if ((c & 0xF0) == 0xE0) {
            // 3-byte character start: 1110xxxx
            // Needs at least 3 bytes
            if (i < 3) return len - i;
        } else if ((c & 0xF8) == 0xF0) {
            // 4-byte character start: 11110xxx
            // Needs at least 4 bytes
            if (i < 4) return len - i;
        }
    }

    // If no cut-off multi-byte character is found, return full length
    return len;
}

static void fusion_server_load_mtmd_bitmaps(
        fusion_mtmd_context * mctx,
        const std::vector<fusion_server_raw_buffer> & files,
        const fusion_mtmd_helper_init_opt & init_opt,
        bool is_placeholder,
        fusion_mtmd::bitmaps & bitmaps,
        std::vector<fusion_mtmd_helper::video_ptr> & videos) {
    for (auto & file : files) {
        auto out = fusion_mtmd_helper_bitmap_init_from_buf(mctx, file.data(), file.size(), is_placeholder, init_opt);
        if (!out.bitmap) {
            throw std::runtime_error("Failed to load image or audio file");
        }
        bitmaps.entries.emplace_back(out.bitmap);
        if (out.video_ctx) {
            videos.emplace_back(out.video_ctx);
        }
    }
}

fusion_server_tokens fusion_server_process_mtmd_chat_prompt(
        fusion_mtmd_context * mctx,
        const fusion_common_chat_session & session,
        const std::vector<fusion_server_raw_buffer> & files,
        const fusion_mtmd_helper_init_opt & init_opt,
        bool is_placeholder) {
    const fusion_common_chat_prompt & prompt = session.prompt();
    const std::string & marker = session.media_marker();

    // text segments are joined, so text tokenization is the same as with a single string
    struct segment {
        bool        is_media;
        std::string text;
    };
    std::vector<segment> segs;
    auto add_text = [&](const std::string & text) {
        if (!segs.empty() && !segs.back().is_media) {
            segs.back().text += text;
        } else {
            segs.push_back({ false, text });
        }
    };
    for (const auto & part : prompt.parts) {
        if (!part.is_media()) {
            add_text(part.text);
            continue;
        }
        size_t start = 0;
        size_t pos;
        while ((pos = part.text.find(marker, start)) != std::string::npos) {
            if (pos > start) {
                add_text(part.text.substr(start, pos - start));
            }
            segs.push_back({ true, "" });
            start = pos + marker.size();
        }
        if (start < part.text.size()) {
            add_text(part.text.substr(start));
        }
    }

    const size_t n_media = std::count_if(segs.begin(), segs.end(), [](const segment & s) { return s.is_media; });
    if (n_media != files.size()) {
        throw std::runtime_error(fusion_common_string_format("number of media markers in the prompt (%zu) does not match number of media files (%zu)", n_media, files.size()));
    }

    // these will be freed upon going out of scope
    fusion_mtmd::bitmaps bitmaps;
    std::vector<fusion_mtmd_helper::video_ptr> videos;
    fusion_server_load_mtmd_bitmaps(mctx, files, init_opt, is_placeholder, bitmaps, videos);

    std::vector<fusion_mtmd_input_text> texts(segs.size());
    std::vector<fusion_mtmd_input_part> parts(segs.size());
    std::vector<const fusion_mtmd_input_part *> parts_ptr(segs.size());
    size_t i_bm = 0;
    for (size_t i = 0; i < segs.size(); i++) {
        if (segs[i].is_media) {
            parts[i] = { nullptr, bitmaps.entries[i_bm++].ptr.get() };
        } else {
            texts[i] = { segs[i].text.data(), segs[i].text.size(), /* add_special */ true, /* parse_special */ true };
            parts[i] = { &texts[i], nullptr };
        }
        parts_ptr[i] = &parts[i];
    }

    fusion_mtmd::input_chunks chunks(fusion_mtmd_input_chunks_init());
    if (fusion_mtmd_tokenize_from_parts(mctx, chunks.ptr.get(), parts_ptr.data(), parts_ptr.size(), /* add_special */ true) != 0) {
        throw std::runtime_error("Failed to tokenize prompt");
    }
    return fusion_server_tokens(chunks, true);
}

fusion_server_tokens fusion_server_process_mtmd_prompt(
        fusion_mtmd_context * mctx,
        const std::string & prompt,
        const std::vector<fusion_server_raw_buffer> & files,
        const fusion_mtmd_helper_init_opt & init_opt,
        bool is_placeholder) {
    // these will be freed upon going out of scope
    fusion_mtmd::bitmaps bitmaps;
    std::vector<fusion_mtmd_helper::video_ptr> videos;
    fusion_server_load_mtmd_bitmaps(mctx, files, init_opt, is_placeholder, bitmaps, videos);
    // process prompt
    std::vector<fusion_server_tokens> inputs;
    // multimodal
    fusion_mtmd_input_text inp_txt = {
        prompt.data(),
        prompt.size(),
        /* add_special */   true,
        /* parse_special */ true,
    };
    fusion_mtmd::input_chunks chunks(fusion_mtmd_input_chunks_init());
    auto bitmaps_c_ptr = bitmaps.c_ptr();
    int32_t tokenized = fusion_mtmd_tokenize(mctx,
                                      chunks.ptr.get(),
                                      &inp_txt,
                                      bitmaps_c_ptr.data(),
                                      bitmaps_c_ptr.size());
    if (tokenized != 0) {
        throw std::runtime_error("Failed to tokenize prompt");
    }
    auto result = fusion_server_tokens(chunks, true);
    return result;
}

/**
 * tokenize a single input "prompt" object
 * use tokenize_input_prompts() if the input could be an array.
 * this supports these cases:
 * - "prompt": "string"
 * - "prompt": [12, 34, 56]
 * - "prompt": [12, 34, "string", 56, 78]
 * - "prompt": { "prompt_string": "string", "multimodal_data": [ "base64" ] }
 */
fusion_server_tokens fusion_server_tokenize_input_subprompt(const fusion_model_vocab * vocab, fusion_mtmd_context * mctx, const fusion_server_json & json_prompt, bool add_special, bool parse_special, const fusion_mtmd_helper_init_opt & init_opt) {
    constexpr char JSON_STRING_PROMPT_KEY[] = "prompt_string";
    constexpr char JSON_MTMD_DATA_KEY[] = "multimodal_data";
    const bool has_mtmd = mctx != nullptr;
    if (json_prompt.is_string() || fusion_server_json_is_array_of_mixed_numbers_strings(json_prompt)) {
        // string or mixed
        fusion_model_tokens tmp = fusion_server_tokenize_mixed(vocab, json_prompt, add_special, parse_special);
        return fusion_server_tokens(tmp, false);
    } else if (fusion_server_json_is_array_of_numbers(json_prompt)) {
        // array of tokens
        fusion_model_tokens tmp = json_prompt.get<fusion_model_tokens>();
        return fusion_server_tokens(tmp, false);
    } else if (json_prompt.contains(JSON_STRING_PROMPT_KEY)) {
        // JSON object with prompt key.
        if (json_prompt.contains(JSON_MTMD_DATA_KEY)) {
            if (!has_mtmd)
                throw std::runtime_error("Multimodal data provided, but model does not support multimodal requests.");

            // JSON object with prompt and multimodal key.
            std::vector<fusion_server_raw_buffer> files;
            for (const auto & entry : json_prompt.at(JSON_MTMD_DATA_KEY)) {
                files.push_back(fusion_server_base64_decode_impl(entry));
            }
            return fusion_server_process_mtmd_prompt(mctx, json_prompt.at(JSON_STRING_PROMPT_KEY), files, init_opt);
        } else {
            // Not multimodal, but contains a subobject.
            fusion_model_tokens tmp = fusion_server_tokenize_mixed(vocab, json_prompt.at(JSON_STRING_PROMPT_KEY), add_special, parse_special);
            return fusion_server_tokens(tmp, false);
        }
   } else {
       throw std::invalid_argument("\"prompt\" elements must be a string, a list of tokens, a JSON object containing a prompt string, or a list of mixed strings & tokens.");
   }
}

std::vector<fusion_server_tokens> fusion_server_tokenize_input_prompts(const fusion_model_vocab * vocab, fusion_mtmd_context * mctx, const fusion_server_json & json_prompt, bool add_special, bool parse_special, const fusion_mtmd_helper_init_opt & init_opt) {
    std::vector<fusion_server_tokens> result;
    if (json_prompt.is_array() && !fusion_server_json_is_array_and_contains_numbers(json_prompt)) {
        result.reserve(json_prompt.size());
        for (const auto & p : json_prompt) {
            result.push_back(fusion_server_tokenize_input_subprompt(vocab, mctx, p, add_special, parse_special, init_opt));
        }
    } else {
        result.push_back(fusion_server_tokenize_input_subprompt(vocab, mctx, json_prompt, add_special, parse_special, init_opt));
    }
    if (result.empty()) {
        throw std::invalid_argument("\"prompt\" must not be empty");
    }
    return result;
}

//
// OAI utils
//

// used by /completions endpoint
fusion_server_json fusion_server_oaicompat_completion_params_parse(const fusion_server_json & body) {
    fusion_server_json fusion_model_params;

    if (!body.contains("prompt")) {
        throw std::runtime_error("\"prompt\" is required");
    }

    // Handle "stop" field
    if (body.contains("stop") && body.at("stop").is_string()) {
        fusion_model_params["stop"] = fusion_server_json::array({body.at("stop").get<std::string>()});
    } else {
        fusion_model_params["stop"] = fusion_server_json_value(body, "stop", fusion_server_json::array());
    }

    // Handle "echo" field
    if (fusion_server_json_value(body, "echo", false)) {
        throw std::runtime_error("Only no echo is supported");
    }

    // Params supported by OAI but unsupported by the pinned upstream server
    static const std::vector<std::string> unsupported_params { "best_of", "suffix" };
    for (const auto & param : unsupported_params) {
        if (body.contains(param)) {
            throw std::runtime_error("Unsupported param: " + param);
        }
    }

    // Copy remaining properties to the params object
    for (const auto & item : body.items()) {
        // Exception: if "n_predict" is present, we overwrite the value specified earlier by "max_tokens"
        if (!fusion_model_params.contains(item.key()) || item.key() == "n_predict") {
            fusion_model_params[item.key()] = item.value();
        }
    }

    return fusion_model_params;
}

// url can be
// - http(s):// for remote files
// - file:// for local files (only allowed if media_path is set)
// - data: for base64 encoded data with uri scheme (e.g. data:image/png;base64,...)
// - raw base64 encoded data
static bool fusion_server_ipv4_is_public(const unsigned char * b) {
    return !(b[0] == 0 || b[0] == 10 || b[0] == 127 || b[0] >= 224 // this network, private, loopback, multicast, reserved
        || (b[0] == 100 && (b[1] & 0xc0) == 64)                    // 100.64.0.0/10 CGNAT
        || (b[0] == 169 && b[1] == 254)                            // link-local, cloud metadata
        || (b[0] == 172 && (b[1] & 0xf0) == 16)                    // 172.16.0.0/12
        || (b[0] == 192 && b[1] == 168)                            // 192.168.0.0/16
        || (b[0] == 192 && b[1] == 0 && b[2] == 0)                 // 192.0.0.0/24
        || (b[0] == 198 && (b[1] & 0xfe) == 18));                  // 198.18.0.0/15
}

bool fusion_server_addr_is_public(const std::string & addr) {
    unsigned char b[16];
    if (inet_pton(AF_INET, addr.c_str(), b) == 1) {
        return fusion_server_ipv4_is_public(b);
    }
    if (inet_pton(AF_INET6, addr.c_str(), b) != 1) {
        return false; // e.g. scoped address "fe80::1%eth0"
    }
    static const unsigned char v4_mapped[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
    static const unsigned char nat64[12]     = {0, 0x64, 0xff, 0x9b, 0, 0, 0, 0, 0, 0, 0, 0};
    static const unsigned char zero[12]      = {};
    if (memcmp(b, v4_mapped, 12) == 0 || memcmp(b, nat64, 12) == 0) {
        return fusion_server_ipv4_is_public(b + 12);
    }
    return memcmp(b, zero, 12) != 0                 // ::/96: unspecified, loopback, IPv4-compatible
        && (b[0] & 0xfe) != 0xfc                    // fc00::/7 unique local
        && !(b[0] == 0xfe && (b[1] & 0x80) == 0x80) // fe80::/10 link-local, fec0::/10 site-local
        && b[0] != 0xff;                            // multicast
}

std::string fusion_server_resolve_public_addr(const std::string & host, bool allow_private) {
    std::vector<std::string> addrs;
    httplib::hosted_at(host, addrs);
    if (addrs.empty()) {
        throw std::invalid_argument("cannot resolve host: " + host);
    }
    for (const auto & addr : addrs) {
        if (!allow_private && !fusion_server_addr_is_public(addr)) {
            throw std::invalid_argument("host is not a public address: " + host);
        }
    }
    return addrs[0];
}

void fusion_server_handle_media(
        std::vector<fusion_server_raw_buffer> & out_files,
        const std::string & url,
        const std::string & media_path,
        bool allow_private_urls) {
    if (!media_path.empty()) {
        // should already be enforced by arg.cpp, but checking just in case
        FUSION_TENSOR_ASSERT(media_path.back() == DIRECTORY_SEPARATOR);
    }

    if (fusion_common_string_starts_with(url, "http")) {
        // download remote image
        // NOT-IMPLEMENTED-TRACKED[E-057] @ngxson : maybe make these params configurable
        fusion_common_remote_params params;
        params.max_size = 1024 * 1024 * 10; // 10MB
        params.timeout  = 10; // seconds
        params.resolve_host = [allow_private_urls](const std::string & host) {
            return fusion_server_resolve_public_addr(host, allow_private_urls);
        };
        FUSION_SRV_INF("downloading image from '%s'\n", url.c_str());
        auto res = fusion_common_remote_get_content(url, params);
        if (200 <= res.first && res.first < 300) {
            FUSION_SRV_INF("downloaded %zu bytes\n", res.second.size());
            fusion_server_raw_buffer data;
            data.insert(data.end(), res.second.begin(), res.second.end());
            out_files.push_back(data);
        } else {
            throw std::runtime_error("Failed to download image");
        }

    } else if (fusion_common_string_starts_with(url, "file://")) {
        if (media_path.empty()) {
            throw std::invalid_argument("file:// URLs are not allowed unless --media-path is specified");
        }
        // load local image file
        std::string file_path = url.substr(7); // remove "file://"
        fusion_server_raw_buffer data;
        if (!fs_validate_filename(file_path, true)) {
            throw std::invalid_argument("file path is not allowed: " + file_path);
        }
        FUSION_SRV_INF("loading image from local file '%s'\n", (media_path + file_path).c_str());
        std::ifstream file(media_path + file_path, std::ios::binary);
        if (!file) {
            throw std::invalid_argument("file does not exist or cannot be opened: " + file_path);
        }
        data.assign((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        out_files.push_back(data);

    } else if (fusion_common_string_starts_with(url, "data:")) {
        // try to decode base64 image, video, or audio
        std::vector<std::string> parts = fusion_common_string_split<std::string>(url, /*separator*/ ',');
        if (parts.size() != 2) {
            throw std::invalid_argument("Invalid uri-encoded base64 value");
        } else if (!fusion_common_string_starts_with(parts[0], "data:image/")
                && !fusion_common_string_starts_with(parts[0], "data:video/")
                && !fusion_common_string_starts_with(parts[0], "data:audio/")) {
            throw std::invalid_argument("Invalid uri format: " + parts[0]);
        } else if (!fusion_common_string_ends_with(parts[0], "base64")) {
            throw std::invalid_argument("uri must be base64 encoded");
        } else {
            auto base64_data = parts[1];
            auto decoded_data = fusion_server_base64_decode_impl(base64_data);
            out_files.push_back(decoded_data);
        }

    } else {
        // try as raw base64 string
        auto decoded_data = fusion_server_base64_decode_impl(url);
        if (decoded_data.empty()) {
            throw std::runtime_error("Invalid base64 value");
        }
        out_files.push_back(decoded_data);
    }
}
// load media files from an OAI content array, then replace each media part with a media marker text part
static void fusion_server_oaicompat_content_load_media(fusion_server_json & content, const fusion_server_chat_params & opt, std::vector<fusion_server_raw_buffer> & out_files, const std::string & marker, bool allow_media_marker_parts = false) {
    for (auto & p : content) {
        std::string type = fusion_server_json_value(p, "type", std::string());
        if (type == "media_marker" && allow_media_marker_parts) {
            // the caller already put the file in out_files
            p["text"] = marker;

        } else if (type == "image_url") {
            if (!opt.allow_image) {
                throw std::runtime_error("image input is not supported - hint: if this is unexpected, you may need to provide the mmproj");
            }

            fusion_server_json image_url = fusion_server_json_value(p, "image_url", fusion_server_json::object());
            std::string url = fusion_server_json_value(image_url, "url", std::string());
            fusion_server_handle_media(out_files, url, opt.media_path, opt.media_allow_private_urls);

            p["type"] = "media_marker";
            p["text"] = marker;
            p.erase("image_url");

        } else if (type == "input_audio") {
            if (!opt.allow_audio) {
                throw std::runtime_error("audio input is not supported - hint: if this is unexpected, you may need to provide the mmproj");
            }

            // note: don't need to validate "format", it's redundant
            fusion_server_json input_audio = fusion_server_json_value(p, "input_audio", fusion_server_json::object());
            std::string url  = fusion_server_json_value(input_audio, "data",
                                    fusion_server_json_value(input_audio, "url", std::string()));
            fusion_server_handle_media(out_files, url, opt.media_path, opt.media_allow_private_urls);

            p["type"] = "media_marker";
            p["text"] = marker;
            p.erase("input_audio");

        } else if (type == "input_video" || type == "video_url") {
            if (!opt.allow_video) {
                throw std::runtime_error("video input is not supported - hint: if this is unexpected, you may need to provide the mmproj");
            }

            // accept the OpenAI-style "video_url" key as an alias of "input_video"
            fusion_server_json input_video = fusion_server_json_value(p, type, fusion_server_json::object());
            std::string url  = fusion_server_json_value(input_video, "data",
                                    fusion_server_json_value(input_video, "url", std::string()));
            fusion_server_handle_media(out_files, url, opt.media_path, opt.media_allow_private_urls);

            p["type"] = "media_marker";
            p["text"] = marker;
            p.erase("input_video");
            p.erase("video_url");

        } else if (type != "text" && type != "tool_reference") {
            throw std::invalid_argument("unsupported content[].type");
        }
    }
}

fusion_server_tokens fusion_server_tokenize_oai_content_array(const fusion_model_vocab * vocab, fusion_mtmd_context * mctx, const fusion_server_chat_params & opt, fusion_server_json content, bool add_special, bool parse_special, const fusion_mtmd_helper_init_opt & init_opt) {
    if (!content.is_array()) {
        throw std::invalid_argument("\"content\" must be an array");
    }

    std::vector<fusion_server_raw_buffer> files;
    fusion_server_oaicompat_content_load_media(content, opt, files, fusion_server_get_media_marker());

    std::string prompt;
    for (const auto & p : content) {
        prompt += fusion_server_json_value(p, "text", std::string());
    }

    if (files.empty()) {
        return fusion_server_tokens(fusion_common_tokenize(vocab, prompt, add_special, parse_special), false);
    }

    return fusion_server_process_mtmd_prompt(mctx, prompt, files, init_opt);
}

// used by /chat/completions endpoint
fusion_server_json fusion_server_oaicompat_chat_params_parse(
    const fusion_model_vocab * vocab,
    fusion_server_json & body, /* openai api json semantics */
    const fusion_server_chat_params & opt,
    std::vector<fusion_server_raw_buffer> & out_files,
    fusion_common_chat_session & out_session,
    bool allow_media_marker_parts)
{
    fusion_server_json fusion_model_params;

    auto tools = fusion_server_json_value(body, "tools", fusion_server_json());
    auto has_tools = tools.is_array() && !tools.empty();
    auto stream = fusion_server_json_value(body, "stream", false);
    auto tool_choice = fusion_server_json_value(body, "tool_choice", fusion_server_json("auto"));

    if (!opt.use_jinja) {
        if (has_tools) {
            throw std::runtime_error("tools param requires --jinja flag");
        }
        if (tool_choice != "auto") {
            throw std::runtime_error("tool_choice param requires --jinja flag");
        }
    }

    // Handle "stop" field
    if (body.contains("stop") && body.at("stop").is_string()) {
        fusion_model_params["stop"] = fusion_server_json::array({body.at("stop").get<std::string>()});
    } else {
        fusion_model_params["stop"] = fusion_server_json_value(body, "stop", fusion_server_json::array());
    }

    auto json_schema = fusion_server_json_value(body, "json_schema", fusion_server_json());
    auto grammar = fusion_server_json_value(body, "grammar", std::string());
    if (!json_schema.is_null() && !grammar.empty()) {
        throw std::runtime_error("Cannot use both json_schema and grammar");
    }

    // Handle "response_format" field
    if (body.contains("response_format")) {
        fusion_server_json response_format      = fusion_server_json_value(body, "response_format", fusion_server_json::object());
        std::string response_type = fusion_server_json_value(response_format, "type", std::string());
        if (response_type == "json_object") {
            if (response_format.contains("schema") || json_schema.empty()) {
                json_schema = fusion_server_json_value(response_format, "schema", fusion_server_json::object());
            }
        } else if (response_type == "json_schema") {
            if (response_format.contains("json_schema")) {
                auto schema_wrapper = fusion_server_json_value(response_format, "json_schema", fusion_server_json::object());
                json_schema = fusion_server_json_value(schema_wrapper, "schema", fusion_server_json::object());
            } else {
                json_schema = fusion_server_json_value(response_format, "schema", fusion_server_json::object());
            }
        } else if (!response_type.empty() && response_type != "text") {
            throw std::invalid_argument("response_format type must be one of \"text\", \"json_object\" or \"json_schema\", but got: " + response_type);
        }
    }

    // fall back to --json-schema if the request doesn't overwrite it
    bool use_tools = has_tools && tool_choice != "none";
    if (!opt.json_schema.empty() && !use_tools && json_schema.is_null() && grammar.empty() && !body.contains("response_format")) {
        json_schema = fusion_server_json::parse(opt.json_schema);
    }

    // an absent or empty schema means any object
    if (json_schema.is_object() && json_schema.empty()) {
        json_schema["type"] = "object";
    }

    // get input files
    if (!body.contains("messages")) {
        throw std::invalid_argument("'messages' is required");
    }
    fusion_server_json & messages = body.at("messages");
    if (!messages.is_array()) {
        throw std::invalid_argument("Expected 'messages' to be an array");
    }
    // new marker for each request, so the user cannot type it in the message text
    const std::string media_marker = fusion_server_get_media_marker(false);
    for (auto & msg : messages) {
        std::string role = fusion_server_json_value(msg, "role", std::string());
        if (role != "assistant" && !msg.contains("content")) {
            throw std::invalid_argument("All non-assistant messages must contain 'content'");
        }
        if (role == "assistant") {
            if (!msg.contains("content") && !msg.contains("tool_calls")) {
                throw std::invalid_argument("Assistant message must contain either 'content' or 'tool_calls'!");
            }
            if (!msg.contains("content")) {
                continue; // avoid errors with no content
            }
        }
        fusion_server_json & content = msg.at("content");
        if (content.is_string() || content.is_null()) {
            continue;
        }

        if (!content.is_array()) {
            throw std::invalid_argument("Expected 'content' to be a string or an array");
        }

        fusion_server_oaicompat_content_load_media(content, opt, out_files, media_marker, allow_media_marker_parts);
    }

    auto caps = fusion_common_chat_templates_get_caps(opt.tmpls.get());

    fusion_common_chat_templates_inputs inputs;
    inputs.messages               = fusion_common_chat_msgs_parse_oaicompat(messages);
    inputs.tools                  = fusion_common_chat_tools_parse_oaicompat(tools);
    inputs.tool_choice            = fusion_common_chat_tool_choice_parse_oaicompat(tool_choice, inputs.tools);
    inputs.json_schema            = json_schema.is_null() ? "" : json_schema.dump();
    inputs.grammar                = grammar;
    inputs.use_jinja              = opt.use_jinja;
    inputs.parallel_tool_calls    = fusion_server_json_value(body, "parallel_tool_calls", caps.at("supports_parallel_tool_calls").get<bool>());
    inputs.add_generation_prompt  = fusion_server_json_value(body, "add_generation_prompt", true);
    inputs.continue_final_message = body.contains("continue_final_message") ?
        fusion_common_chat_continuation_parse(body.at("continue_final_message")) :
        FUSION_COMMON_CHAT_CONTINUATION_NONE;
    if (inputs.continue_final_message == FUSION_COMMON_CHAT_CONTINUATION_NONE && opt.prefill_assistant
        && !inputs.messages.empty() && inputs.messages.back().role == "assistant") {
        if (inputs.messages.size() >= 2 && inputs.messages[inputs.messages.size() - 2].role == "assistant") {
            throw std::invalid_argument("Cannot have 2 or more assistant messages at the end of the list.");
        }
        inputs.continue_final_message = FUSION_COMMON_CHAT_CONTINUATION_AUTO;
        inputs.add_generation_prompt  = false;
    }
    if (inputs.continue_final_message != FUSION_COMMON_CHAT_CONTINUATION_NONE && inputs.add_generation_prompt) {
        throw std::invalid_argument("Cannot set both add_generation_prompt and continue_final_message to true.");
    }
    if (inputs.continue_final_message != FUSION_COMMON_CHAT_CONTINUATION_NONE
        && !inputs.messages.empty()
        && inputs.messages.back().role == "assistant"
        && !inputs.messages.back().tool_calls.empty()) {
        throw std::invalid_argument("Cannot continue an assistant message that contains tool calls.");
    }
    inputs.reasoning_format = opt.reasoning_format;
    if (body.contains("reasoning_format")) {
        inputs.reasoning_format = fusion_common_reasoning_format_from_name(body.at("reasoning_format").get<std::string>());
    }
    inputs.enable_thinking = opt.enable_thinking;
    if (!inputs.tools.empty() && inputs.tool_choice != FUSION_COMMON_CHAT_TOOL_CHOICE_NONE) {
        if (body.contains("grammar")) {
            throw std::invalid_argument("Cannot use custom grammar constraints with tools.");
        }
        if (!json_schema.is_null()) {
            // only a few models natively support response_format and tools, but none have support yet
            throw std::invalid_argument("Cannot use response_format or json_schema with tools.");
        }
    }

    // merge the template args provided from command line with the args provided in the user request
    auto chat_template_kwargs_object = fusion_server_json_value(body, "chat_template_kwargs", fusion_server_json::object());
    inputs.chat_template_kwargs = opt.chat_template_kwargs;
    for (const auto & item : chat_template_kwargs_object.items()) {
        inputs.chat_template_kwargs[item.key()] = item.value().dump();
    }

    // parse the "enable_thinking" kwarg to override the default value
    auto enable_thinking_kwarg = fusion_server_json_value(inputs.chat_template_kwargs, "enable_thinking", std::string(""));
    if (enable_thinking_kwarg == "true") {
        inputs.enable_thinking = true;
    } else if (enable_thinking_kwarg == "false") {
        inputs.enable_thinking = false;
    } else if (!enable_thinking_kwarg.empty() && enable_thinking_kwarg[0] == '"') {
        throw std::invalid_argument("invalid type for \"enable_thinking\" (expected boolean, got string)");
    }

    // Parse the OAI "reasoning_effort" field; "none" (or "off") disables reasoning.
    if (body.contains("reasoning_effort")) {
        auto reasoning_effort = fusion_server_json_value(body, "reasoning_effort", std::string(""));
        const auto levels = caps.at("reasoning_effort_levels").get<std::vector<std::string>>();
        if (reasoning_effort == "none" || reasoning_effort == "off") {
            inputs.enable_thinking = false;
            // Some models use reasoning_effort = none and some throw an exception, so check the model's list of effort levels first
            if (std::find(levels.begin(), levels.end(), reasoning_effort) != levels.end()) {
                inputs.chat_template_kwargs["reasoning_effort"] = fusion_server_json(reasoning_effort).dump();
            } else {
                inputs.chat_template_kwargs.erase("reasoning_effort");
            }
        } else if (!reasoning_effort.empty()) {
            const auto rejected = caps.at("reasoning_effort_rejected").get<std::vector<std::string>>();
            if (std::find(rejected.begin(), rejected.end(), reasoning_effort) != rejected.end()) {
                throw std::invalid_argument("reasoning_effort \"" + reasoning_effort + "\" is not supported by the chat template, supported levels: " + fusion_common_string_join(levels, ", "));
            }
            inputs.chat_template_kwargs["reasoning_effort"] = fusion_server_json(reasoning_effort).dump();
        }
    }

    inputs.force_pure_content = opt.force_pure_content;

    // Apply chat template to the list of messages
    fusion_common_chat_session_params session_params;
    session_params.echo = fusion_server_json_value(body, "echo", false);
    session_params.media_marker = media_marker;
    out_session = fusion_common_chat_session(opt.tmpls.get(), vocab, inputs, session_params);

    fusion_model_params["prompt"] = out_session.prompt().str();

    // Reasoning budget: pass parameters through to sampling layer
    {
        int reasoning_budget = fusion_server_json_value(body, "reasoning_budget_tokens",
                               fusion_server_json_value(body, "thinking_budget_tokens", -1));
        if (reasoning_budget == -1) {
            reasoning_budget = opt.reasoning_budget;
        }

        if (!out_session.thinking_end_tags().empty()) {
            fusion_model_params["reasoning_budget_tokens"] = reasoning_budget;
            fusion_model_params["reasoning_budget_start_tag"] = out_session.thinking_start_tag();
            fusion_model_params["reasoning_budget_end_tags"] = out_session.thinking_end_tags();
            fusion_model_params["reasoning_budget_message"] = fusion_server_json_value(body, "reasoning_budget_message", opt.reasoning_budget_message);
            fusion_model_params["reasoning_control"] = fusion_server_json_value(body, "reasoning_control", false);
        }
    }

    // Handle "logprobs" field
    // NOT-IMPLEMENTED-TRACKED[E-058]: The response format of this option is not yet OAI-compatible, but seems like no one really using it; We may need to fix it in the future
    if (fusion_server_json_value(body, "logprobs", false)) {
        if (has_tools && stream) {
            throw std::invalid_argument("logprobs is not supported with tools + stream");
        }
        fusion_model_params["n_probs"] = fusion_server_json_value(body, "top_logprobs", 20);
    } else if (body.contains("top_logprobs") && !body.at("top_logprobs").is_null()) {
        throw std::invalid_argument("top_logprobs requires logprobs to be set to true");
    }

    // Copy remaining properties to the params object
    // This allows user to use the pinned upstream server-specific params like "mirostat", ... via OAI endpoint.
    // See "launch_slot_with_task()" for a complete list of params supported by the pinned upstream server
    for (const auto & item : body.items()) {
        // Exception: if "n_predict" is present, we overwrite the value specified earlier by "max_tokens"
        if (!fusion_model_params.contains(item.key()) || item.key() == "n_predict") {
            fusion_model_params[item.key()] = item.value();
        }
    }

    // the session owns these, the server applies them with server_task::apply_chat_session()
    for (const char * key : { "grammar_lazy", "grammar_triggers", "preserved_tokens" }) {
        fusion_model_params.erase(key);
    }
    if (!out_session.grammar().empty()) {
        fusion_model_params.erase("grammar");
        fusion_model_params.erase("json_schema");
    }

    return fusion_model_params;
}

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


//
// other utils
//

std::vector<fusion_model_token_data> fusion_server_get_token_probabilities(fusion_model_context * ctx, int idx, size_t n_top) {
    std::vector<fusion_model_token_data> cur;

    const auto * logits = fusion_model_get_logits_ith(ctx, idx);
    const fusion_model_token * sampled_ids = fusion_model_get_sampled_candidates_ith(ctx, idx);

    const int n_logits = fusion_model_get_sampled_logits_count_ith(ctx, idx);

    cur.resize(n_logits);
    if (sampled_ids) {
        for (int i = 0; i < n_logits; i++) {
            cur[i] = fusion_model_token_data{sampled_ids[i], logits[i], 0.0f};
        }
    } else {
        for (fusion_model_token token_id = 0; token_id < n_logits; token_id++) {
            cur[token_id] = fusion_model_token_data{token_id, logits[token_id], 0.0f};
        }
    }

    // sort tokens by logits (partial: only the leading `n_top` need ordering)
    if (n_top > cur.size()) {
        n_top = cur.size();
    }
    if (n_top > 0) {
        std::partial_sort(cur.begin(), cur.begin() + n_top, cur.end(),
            [](const fusion_model_token_data & a, const fusion_model_token_data & b) {
                return a.logit > b.logit;
            });
    }

    // apply softmax
    float max_l = -std::numeric_limits<float>::infinity();
    if (n_top > 0) {
        max_l = cur[0].logit; // partial_sort guarantees the absolute maximum is at index 0
    } else {
        for (const auto & t : cur) {
            max_l = std::max(max_l, t.logit);
        }
    }
    float cum_sum = 0.0f;
    for (auto & t : cur) {
        float p = expf(t.logit - max_l);
        t.p = p;
        cum_sum += p;
    }
    for (auto & t : cur) {
        t.p /= cum_sum;
    }

    return cur;
}

std::string fusion_server_safe_json_to_str(const fusion_server_json & data) {
    // ADAPT-L3-JSON: dump_safe() replacement from the JSON shim.
    return fusion_common_json_dump_safe(data);
}

// NOT-IMPLEMENTED-TRACKED[E-059]: reuse fusion_model_detokenize
template <class Iter>
static std::string fusion_server_tokens_to_str(const fusion_model_vocab * ctx, Iter begin, Iter end) {
    std::string ret;
    for (; begin != end; ++begin) {
        ret += fusion_common_token_to_piece(ctx, *begin);
    }

    return ret;
}

std::string fusion_server_tokens_to_str(fusion_model_context * ctx, const fusion_model_tokens & tokens) {
    auto model = fusion_model_get_model(ctx);
    return fusion_server_tokens_to_str(fusion_model_model_get_vocab(model), tokens.begin(), tokens.end());
}

std::string fusion_server_tokens_to_str(const fusion_model_vocab * vocab, const fusion_model_tokens & tokens) {
    return fusion_server_tokens_to_str(vocab, tokens.begin(), tokens.end());
}

// format incomplete utf-8 multibyte character for output
std::string fusion_server_tokens_to_output_formatted_string(const fusion_model_context * ctx, const fusion_model_token token) {
    std::string out = token == FUSION_MODEL_TOKEN_NULL ? "" : fusion_common_token_to_piece(ctx, token);

    // if the size is 1 and first bit is 1, meaning it's a partial character
    //   (size > 1 meaning it's already a known token)
    if (out.size() == 1 && (out[0] & 0x80) == 0x80) {
        std::stringstream ss;
        ss << std::hex << (out[0] & 0xff);
        std::string res(ss.str());
        out = "byte: \\x" + res;
    }

    return out;
}

// format server-sent event (SSE), return the formatted string to send
// note: if data is a json array, it will be sent as multiple events, one per item
std::string fusion_server_format_oai_sse(const fusion_server_json & data) {
    std::ostringstream ss;
    auto send_single = [&ss](const fusion_server_json & data) {
        ss << "data: " <<
            fusion_server_safe_json_to_str(data) <<
            "\n\n"; // required by RFC 8895 - A message is terminated by a blank line (two line terminators in a row).
    };

    if (data.is_array()) {
        for (const auto & item : data) {
            send_single(item);
        }
    } else {
        send_single(data);
    }

    return ss.str();
}

std::string fusion_server_format_oai_resp_sse(const fusion_server_json & data) {
    std::ostringstream ss;
    auto send_single = [&ss](const fusion_server_json & event_obj) {
        ss << "event: " << event_obj.at("event").get<std::string>() << "\n";
        ss << "data: " << fusion_server_safe_json_to_str(event_obj.at("data")) << "\n\n";
    };

    if (data.is_array()) {
        for (const auto & item : data) {
            send_single(item);
        }
    } else {
        send_single(data);
    }

    return ss.str();
}

std::string fusion_server_format_anthropic_sse(const fusion_server_json & data) {
    std::ostringstream ss;

    auto send_event = [&ss](const fusion_server_json & event_obj) {
        if (event_obj.contains("event") && event_obj.contains("data")) {
            ss << "event: " << event_obj.at("event").get<std::string>() << "\n";
            ss << "data: " << fusion_server_safe_json_to_str(event_obj.at("data")) << "\n\n";
        } else {
            ss << "data: " << fusion_server_safe_json_to_str(event_obj) << "\n\n";
        }
    };

    if (data.is_array()) {
        for (const auto & event : data) {
            send_event(event);
        }
    } else {
        send_event(data);
    }

    return ss.str();
}

bool fusion_server_is_valid_utf8(const std::string & str) {
    const unsigned char* bytes = reinterpret_cast<const unsigned char*>(str.data());
    const unsigned char* end = bytes + str.length();

    while (bytes < end) {
        if (*bytes <= 0x7F) {
            // 1-byte sequence (0xxxxxxx)
            bytes++;
        } else if ((*bytes & 0xE0) == 0xC0) {
            // 2-byte sequence (110xxxxx 10xxxxxx)
            if (end - bytes < 2 || (bytes[1] & 0xC0) != 0x80)
                return false;
            bytes += 2;
        } else if ((*bytes & 0xF0) == 0xE0) {
            // 3-byte sequence (1110xxxx 10xxxxxx 10xxxxxx)
            if (end - bytes < 3 || (bytes[1] & 0xC0) != 0x80 || (bytes[2] & 0xC0) != 0x80)
                return false;
            bytes += 3;
        } else if ((*bytes & 0xF8) == 0xF0) {
            // 4-byte sequence (11110xxx 10xxxxxx 10xxxxxx 10xxxxxx)
            if (end - bytes < 4 || (bytes[1] & 0xC0) != 0x80 ||
                (bytes[2] & 0xC0) != 0x80 || (bytes[3] & 0xC0) != 0x80)
                return false;
            bytes += 4;
        } else {
            // Invalid UTF-8 lead byte
            return false;
        }
    }

    return true;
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
        const fusion_model_tokens & tokens_prompt
    ) {
    // NOT-IMPLEMENTED-TRACKED[E-060]: optimize this block by reducing memory allocations and movement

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
        // NOT-IMPLEMENTED-TRACKED[E-061]: make project name an input
        static const auto k_fim_repo = fusion_common_tokenize(vocab, "myproject\n", false, false);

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
        // NOT-IMPLEMENTED-TRACKED[E-062]: current filename
        static const auto k_fim_file = fusion_common_tokenize(vocab, "filename\n", false, false);

        extra_tokens.insert(extra_tokens.end(), fusion_model_vocab_fim_sep(vocab));
        extra_tokens.insert(extra_tokens.end(), k_fim_file.begin(), k_fim_file.end());
    }

    // for now pick FIM context to fit in a batch (ratio prefix:suffix = 3:1, NOT-IMPLEMENTED-TRACKED[E-063]: configurable?)
    const int n_prefix_take = std::min<int>(tokens_prefix.size(),                3*(n_batch/4));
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

fusion_server_tokens fusion_server_format_prompt_rerank(
        const struct fusion_model * model,
        const struct fusion_model_vocab * vocab,
        fusion_mtmd_context * mctx,
        const std::string & query,
        const std::string & doc,
        const std::vector<fusion_server_raw_buffer> & query_files,
        const std::vector<fusion_server_raw_buffer> & doc_files,
        const fusion_mtmd_helper_init_opt & init_opt) {
    fusion_server_tokens result = {};

    // media must be spliced through the mtmd pipeline
    if ((!query_files.empty() || !doc_files.empty()) && mctx == nullptr) {
        throw std::invalid_argument("multimodal rerank input requires --mmproj");
    }

    const char * rerank_prompt = fusion_model_model_chat_template(model, "rerank");

    if (rerank_prompt != nullptr) {
        // multimodal: append one media marker per image (arrays already flattened by caller)
        std::string q = query;
        for (size_t i = 0; i < query_files.size(); i++) {
            q += fusion_server_get_media_marker();
        }
        std::string d = doc;
        for (size_t i = 0; i < doc_files.size(); i++) {
            d += fusion_server_get_media_marker();
        }

        std::string prompt = fusion_server_format_rerank_template(rerank_prompt, q, d);

        if (query_files.empty() && doc_files.empty()) {
            fusion_server_tokens tokens = fusion_server_tokenize_input_subprompt(vocab, mctx, prompt, false, true, init_opt);
            result.push_back(tokens);
        } else {
            // process_mtmd_prompt returns a complete mtmd server_tokens; return it directly
            // (push_back into a non-mtmd result would hit the NULL placeholder tokens)
            std::vector<fusion_server_raw_buffer> files;
            files.insert(files.end(), query_files.begin(), query_files.end());
            files.insert(files.end(), doc_files.begin(),   doc_files.end());
            return fusion_server_process_mtmd_prompt(mctx, prompt, files, init_opt);
        }
    } else {
        if (!query_files.empty() || !doc_files.empty()) {
            throw std::invalid_argument("multimodal rerank input requires a model with a rerank chat template");
        }

        // Get EOS token - use SEP token as fallback if EOS is not available
        fusion_server_tokens query_tokens = fusion_server_tokenize_input_subprompt(vocab, mctx, query, false, false, init_opt);
        fusion_server_tokens doc_tokens   = fusion_server_tokenize_input_subprompt(vocab, mctx, doc,   false, false, init_opt);
        fusion_model_token eos_token = fusion_model_vocab_eos(vocab);
        if (eos_token == FUSION_MODEL_TOKEN_NULL) {
            eos_token = fusion_model_vocab_sep(vocab);
        }

        if (fusion_model_vocab_get_add_bos(vocab)) {
            result.push_back(fusion_model_vocab_bos(vocab));
        }
        result.push_back(query_tokens);
        if (fusion_model_vocab_get_add_eos(vocab)) {
            result.push_back(eos_token);
        }
        if (fusion_model_vocab_get_add_sep(vocab)) {
            result.push_back(fusion_model_vocab_sep(vocab));
        }
        result.push_back(doc_tokens);
        if (fusion_model_vocab_get_add_eos(vocab)) {
            result.push_back(eos_token);
        }
    }

    return result;
}

//
// server_subproc
//

FILE * fusion_server_reserve_stdout() {
    fflush(stdout);
    // the reserved stream is not inherited, grandchildren get stdout and stderr of their own
#ifdef _WIN32
    int fd = _dup(_fileno(stdout));
    FUSION_TENSOR_ASSERT(fd >= 0);
    SetHandleInformation((HANDLE) _get_osfhandle(fd), HANDLE_FLAG_INHERIT, 0);
    _dup2(_fileno(stderr), _fileno(stdout));
    SetStdHandle(STD_OUTPUT_HANDLE, GetStdHandle(STD_ERROR_HANDLE));
    FILE * f = _fdopen(fd, "w");
#else
    int fd = fcntl(fileno(stdout), F_DUPFD_CLOEXEC, 0);
    FUSION_TENSOR_ASSERT(fd >= 0);
    dup2(fileno(stderr), fileno(stdout));
    FILE * f = fdopen(fd, "w");
#endif
    FUSION_TENSOR_ASSERT(f);
    return f;
}

bool fusion_server_subproc::fusion_server_has_output() {
    FILE * files[FUSION_SERVER_SUBPROC_STREAMS] = { sproc.stdout_file(), sproc.stderr_file() };
    for (int i = 0; i < FUSION_SERVER_SUBPROC_STREAMS; i++) {
        if (out_handles[i] >= 0) {
            continue;
        }
        if (!files[i]) {
            return false;
        }
#ifdef _WIN32
        HANDLE h = (HANDLE) _get_osfhandle(_fileno(files[i]));
        if (h == INVALID_HANDLE_VALUE) {
            return false;
        }
        out_handles[i] = (intptr_t) h;
#else
        int fd = fileno(files[i]);
        if (fd < 0) {
            return false;
        }
        fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
        out_handles[i] = fd;
#endif
    }
    return true;
}

bool fusion_server_subproc::fusion_server_output_closed() const {
    return out_closed[FUSION_SERVER_SUBPROC_STDOUT] && out_closed[FUSION_SERVER_SUBPROC_STDERR];
}

int fusion_server_subproc::fusion_server_read_output(fusion_server_subproc_stream stream, char * buf, size_t len) {
    if (out_closed[stream]) {
        return -1;
    }
    if (!fusion_server_has_output()) {
        out_closed[stream] = true;
        return -1;
    }
#ifdef _WIN32
    HANDLE h     = (HANDLE) out_handles[stream];
    DWORD  avail = 0;
    if (!PeekNamedPipe(h, NULL, 0, NULL, &avail, NULL)) {
        out_closed[stream] = true; // pipe broken, child gone
        return -1;
    }
    if (avail == 0) {
        return 0;
    }
    DWORD to_read = avail < (DWORD) len ? avail : (DWORD) len;
    DWORD got     = 0;
    if (!ReadFile(h, buf, to_read, &got, NULL) || got == 0) {
        out_closed[stream] = true;
        return -1;
    }
    return (int) got;
#else
    while (true) {
        ssize_t r = read((int) out_handles[stream], buf, len);
        if (r > 0) {
            return (int) r;
        }
        if (r < 0 && errno == EINTR) {
            continue;
        }
        if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            return 0;
        }
        out_closed[stream] = true; // EOF or error
        return -1;
    }
#endif
}

fusion_server_fd_waiter::fusion_server_fd_waiter() {
#ifndef _WIN32
    int fds[2];
    FUSION_TENSOR_ASSERT(pipe(fds) == 0);
    for (int fd : fds) {
        fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
    }
    wake_fd[0] = fds[0];
    wake_fd[1] = fds[1];
#endif
}

fusion_server_fd_waiter::~fusion_server_fd_waiter() {
#ifndef _WIN32
    close((int) wake_fd[0]);
    close((int) wake_fd[1]);
#endif
}

void fusion_server_fd_waiter::wake() {
#ifndef _WIN32
    char c = 1;
    (void) !write((int) wake_fd[1], &c, 1);
#endif
}

void fusion_server_signal_notify(fusion_server_fd_waiter & fusion_server_waiter, std::atomic<int> & received, int sig) {
    const int saved_errno = errno; // write() in wake() may change it
    received.store(sig);
    fusion_server_waiter.wake();
    errno = saved_errno;
}

void fusion_server_signal_exit(const char * msg) {
#ifdef _WIN32
    fputs(msg, stderr);
#else
    (void) !write(STDERR_FILENO, msg, strlen(msg));
#endif
    std::_Exit(1);
}

void fusion_server_fd_waiter::wait(const std::vector<fusion_server_subproc *> & procs, std::vector<bool> & ready, int64_t timeout_ms) {
    ready.assign(procs.size(), false);
#ifdef _WIN32
    // no waitable wait exists for anonymous pipes, so poll them in 50 ms steps
    bool any = false;
    for (size_t i = 0; i < procs.size(); i++) {
        fusion_server_subproc * p = procs[i];
        ready[i] = !p->fusion_server_has_output();
        for (int s = 0; s < FUSION_SERVER_SUBPROC_STREAMS && !ready[i]; s++) {
            DWORD avail = 0;
            if (!p->out_closed[s] && (!PeekNamedPipe((HANDLE) p->out_handles[s], NULL, 0, NULL, &avail, NULL) || avail > 0)) {
                ready[i] = true; // data or broken pipe, read_output() tells which
            }
        }
        any = any || ready[i];
    }
    if (!any) {
        int64_t step = timeout_ms < 0 ? 50 : std::min<int64_t>(timeout_ms, 50);
        std::this_thread::sleep_for(std::chrono::milliseconds(step));
    }
#else
    std::vector<pollfd> pfds;
    pfds.reserve(procs.size() * FUSION_SERVER_SUBPROC_STREAMS + 1);
    pfds.push_back({ (int) wake_fd[0], POLLIN, 0 });
    for (auto * p : procs) {
        const bool open = p->fusion_server_has_output();
        for (int s = 0; s < FUSION_SERVER_SUBPROC_STREAMS; s++) {
            pfds.push_back({ open && !p->out_closed[s] ? (int) p->out_handles[s] : -1, POLLIN, 0 }); // poll() skips negative fds
        }
    }
    int timeout = timeout_ms < 0 ? -1 : (int) std::min<int64_t>(timeout_ms, std::numeric_limits<int>::max());
    int r = poll(pfds.data(), pfds.size(), timeout);
    if (r < 0 && errno != EINTR) {
        FUSION_LOG_ERR("%s: poll() failed: %s\n", __func__, strerror(errno));
    }
    if (pfds[0].revents) {
        char buf[64];
        while (read((int) wake_fd[0], buf, sizeof(buf)) > 0) {}
    }
    for (size_t i = 0; i < procs.size(); i++) {
        ready[i] = !procs[i]->fusion_server_has_output();
        for (int s = 0; s < FUSION_SERVER_SUBPROC_STREAMS; s++) {
            ready[i] = ready[i] || pfds[1 + i * FUSION_SERVER_SUBPROC_STREAMS + s].revents != 0;
        }
    }
#endif
}

//
// server_role
//

fusion_server_role::fusion_server_role() {
    if (fusion_server_is_managed_by_router()) {
        cmd_out = fusion_server_reserve_stdout();
    }
}

fusion_server_role::~fusion_server_role() {
    if (cmd_out) {
        fclose(cmd_out);
    }
}

std::string fusion_server_get_model_name(const fusion_common_params & params) {
    if (!params.model_alias.empty()) {
        // backward compat: use first alias as model name
        return *params.model_alias.begin();
    }
    if (!params.model.get_name().empty()) {
        return params.model.get_name();
    }
    if (!params.model.url.empty()) {
        // -mu before the download: the path the model will be stored at
        return fusion_common_get_default_local_path(params.model.url);
    }
    // fallback: derive model name from file name
    return std::filesystem::path(params.model.path).filename().string();
}

bool fusion_server_role::fusion_server_is_managed_by_router() {
    return std::getenv(FUSION_SERVER_ENV_ROUTER_PORT) != nullptr;
}

fusion_server_role_type fusion_server_role::fusion_server_get_role() {
    const char * role = std::getenv(FUSION_SERVER_ENV_CHILD_ROLE);
    return fusion_server_role_type_from_str(role ? role : "");
}

std::thread fusion_server_role::fusion_server_setup(const std::function<void(int)> & shutdown_handler) {
    // setup thread for monitoring stdin
    return std::thread([shutdown_handler]() {
        // wait for EOF on stdin
        FUSION_SRV_INF("%s", "child server monitoring thread started, waiting for EOF on stdin...\n");
        bool eof = false;
        while (true) {
            std::string line;
            if (!std::getline(std::cin, line)) {
                // EOF detected, that means the router server is unexpectedly exit or killed
                eof = true;
                break;
            }
            if (line.find(FUSION_SERVER_CMD_ROUTER_TO_CHILD_EXIT) != std::string::npos) {
                FUSION_SRV_INF("%s", "exit command received, exiting...\n");
                shutdown_handler(0);
                break;
            }
        }
        if (eof) {
            FUSION_SRV_INF("%s", "EOF on stdin detected, forcing shutdown...\n");
            exit(1);
        }
    });
}

void fusion_server_role::fusion_server_notify_to_router(const std::string & state, const fusion_server_json & payload) {
    fusion_server_json data = {
        {"state", state},
        {"payload", payload},
    };
    std::lock_guard<std::mutex> lk(mtx_stdout);
    fprintf(cmd_out, "%s%s\n", FUSION_SERVER_CMD_CHILD_TO_ROUTER_STATE, fusion_server_safe_json_to_str(data).c_str());
    fflush(cmd_out);
}
