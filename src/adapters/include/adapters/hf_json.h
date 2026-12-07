// ============================================================================
// hf_json.h — shared minimal JSON DOM/parser for HF directory adapters
// ----------------------------------------------------------------------------
// Translation notice: rewritten in C++20 for Transformers-Fusion. This is
// the single JSON parser used by the HF converter, the HF config reader
// (hf_config.h) and the fast-tokenizer spec loader (hf_tokenizer_spec.h);
// no per-file copies remain. It was extracted verbatim (semantics
// unchanged) from the private parser that previously lived inside
// hf_model_converter.cpp, so converter behaviour is preserved.
// Numbers are parsed by copying only the number token (never the document
// suffix), which keeps parsing a large tokenizer vocabulary linear.
// Object order is preserved (vocabulary id assignment depends on it).
// ============================================================================
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace quant {
namespace adapters {

struct Json {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string str;
    std::vector<Json> array;
    std::vector<std::pair<std::string, Json>> object;

    [[nodiscard]] const Json* find(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        for (const auto& entry : object) {
            if (entry.first == key) return &entry.second;
        }
        return nullptr;
    }
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;
    bool ok = true;

    void ws() { while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }

    Json value() {
        ws();
        Json out;
        if (p >= end) { ok = false; return out; }
        switch (*p) {
            case '{': {
                out.type = Json::Type::Object;
                ++p;
                ws();
                if (p < end && *p == '}') { ++p; return out; }
                while (true) {
                    Json key = value();
                    if (key.type != Json::Type::String) { ok = false; return out; }
                    ws();
                    if (p >= end || *p != ':') { ok = false; return out; }
                    ++p;
                    Json val = value();
                    out.object.emplace_back(std::move(key.str), std::move(val));
                    ws();
                    if (p < end && *p == ',') { ++p; continue; }
                    if (p < end && *p == '}') { ++p; return out; }
                    ok = false;
                    return out;
                }
            }
            case '[': {
                out.type = Json::Type::Array;
                ++p;
                ws();
                if (p < end && *p == ']') { ++p; return out; }
                while (true) {
                    out.array.push_back(value());
                    ws();
                    if (p < end && *p == ',') { ++p; continue; }
                    if (p < end && *p == ']') { ++p; return out; }
                    ok = false;
                    return out;
                }
            }
            case '"': {
                out.type = Json::Type::String;
                ++p;
                while (p < end && *p != '"') {
                    if (*p == '\\' && p + 1 < end) {
                        ++p;
                        switch (*p) {
                            case 'n': out.str.push_back('\n'); break;
                            case 't': out.str.push_back('\t'); break;
                            case 'r': out.str.push_back('\r'); break;
                            case 'b': out.str.push_back('\b'); break;
                            case 'f': out.str.push_back('\f'); break;
                            case 'u': {
                                if (p + 4 >= end) { ok = false; return out; }
                                unsigned code = 0;
                                for (int i = 1; i <= 4; ++i) {
                                    char c = p[i];
                                    code <<= 4;
                                    if (c >= '0' && c <= '9') code += static_cast<unsigned>(c - '0');
                                    else if (c >= 'a' && c <= 'f') code += static_cast<unsigned>(c - 'a' + 10);
                                    else if (c >= 'A' && c <= 'F') code += static_cast<unsigned>(c - 'A' + 10);
                                    else { ok = false; return out; }
                                }
                                p += 4;
                                // Encode as UTF-8 (BMP only; surrogate pairs in
                                // tokenizer strings are not expected in-scope).
                                if (code < 0x80) {
                                    out.str.push_back(static_cast<char>(code));
                                } else if (code < 0x800) {
                                    out.str.push_back(static_cast<char>(0xC0 | (code >> 6)));
                                    out.str.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                                } else {
                                    out.str.push_back(static_cast<char>(0xE0 | (code >> 12)));
                                    out.str.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                                    out.str.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                                }
                                break;
                            }
                            default: out.str.push_back(*p); break;
                        }
                        ++p;
                    } else {
                        out.str.push_back(*p);
                        ++p;
                    }
                }
                if (p >= end) { ok = false; return out; }
                ++p;
                return out;
            }
            case 't':
                if (end - p >= 4 && std::strncmp(p, "true", 4) == 0) { p += 4; out.type = Json::Type::Bool; out.boolean = true; return out; }
                ok = false;
                return out;
            case 'f':
                if (end - p >= 5 && std::strncmp(p, "false", 5) == 0) { p += 5; out.type = Json::Type::Bool; out.boolean = false; return out; }
                ok = false;
                return out;
            case 'n':
                if (end - p >= 4 && std::strncmp(p, "null", 4) == 0) { p += 4; return out; }
                ok = false;
                return out;
            default: {
                // Copy only the number token (JSON number characters), never
                // the rest of the document: copying the suffix per number made
                // parsing a large tokenizer vocabulary quadratic.
                const char* token_end = p;
                while (token_end < end) {
                    const char c = *token_end;
                    if ((c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') {
                        ++token_end;
                    } else {
                        break;
                    }
                }
                char buffer[64];
                const size_t token_len = static_cast<size_t>(token_end - p);
                if (token_len == 0 || token_len >= sizeof(buffer)) { ok = false; return out; }
                std::memcpy(buffer, p, token_len);
                buffer[token_len] = '\0';
                char* stop = nullptr;
                const double v = std::strtod(buffer, &stop);
                if (stop != buffer + token_len) { ok = false; return out; }
                p = token_end;
                out.type = Json::Type::Number;
                out.number = v;
                return out;
            }
        }
    }
};

inline std::optional<Json> parse_json_text(const std::string& text) {
    JsonParser parser{text.data(), text.data() + text.size(), true};
    Json value = parser.value();
    parser.ws();
    if (!parser.ok || parser.p != parser.end) return std::nullopt;
    return value;
}

inline std::optional<std::string> read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return std::nullopt;
    const std::streamoff size = in.tellg();
    if (size < 0) return std::nullopt;
    in.seekg(0, std::ios::beg);
    std::string text(static_cast<size_t>(size), '\0');
    if (size > 0 && !in.read(text.data(), size)) return std::nullopt;
    return text;
}

inline bool file_exists(const std::string& path) {
    std::error_code ec;
    return std::filesystem::is_regular_file(path, ec);
}

inline std::optional<uint64_t> json_u64(const Json* value) {
    if (value == nullptr || value->type != Json::Type::Number) return std::nullopt;
    if (value->number < 0 || std::floor(value->number) != value->number) return std::nullopt;
    return static_cast<uint64_t>(value->number);
}

inline std::optional<double> json_f64(const Json* value) {
    if (value == nullptr || value->type != Json::Type::Number) return std::nullopt;
    return value->number;
}

inline std::optional<std::string> json_str(const Json* value) {
    if (value == nullptr || value->type != Json::Type::String) return std::nullopt;
    return value->str;
}

inline std::optional<bool> json_bool(const Json* value) {
    if (value == nullptr || value->type != Json::Type::Bool) return std::nullopt;
    return value->boolean;
}

} // namespace adapters
} // namespace quant
