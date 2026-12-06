#pragma once

// Change notice: ported from the pinned reference implementation (4f96610e),
// Unicode code-point helpers. Identifiers renamed to the quant namespace.
// Codepoint flags are a plain uint16_t wrapper (no bitfields, no endian
// reinterpretation): construct from/get the raw mask explicitly.

#include <cstdint>
#include <string>
#include <vector>

namespace quant::text {

size_t len_utf8(char src);

std::string codepoint_to_utf8(uint32_t cpt);
uint32_t codepoint_from_utf8(const std::string & utf8, size_t & offset);
std::vector<uint32_t> codepoints_from_utf8(const std::string & utf8);

std::vector<uint32_t> normalize_nfd(const std::vector<uint32_t> & cpts);
std::vector<uint32_t> normalize_nfc(const std::vector<uint32_t> & cpts);

// Category/helper flags for one code point, stored as a plain uint16_t mask.
struct CodepointFlags {
    enum : uint16_t {
        kUndefined = 0x0001,
        kNumber = 0x0002,        // regex: \p{N}
        kLetter = 0x0004,        // regex: \p{L}
        kSeparator = 0x0008,     // regex: \p{Z}
        kAccentMark = 0x0010,    // regex: \p{M}
        kPunctuation = 0x0020,   // regex: \p{P}
        kSymbol = 0x0040,        // regex: \p{S}
        kControl = 0x0080,       // regex: \p{C}
        kMaskCategories = 0x00FF,
        kWhitespace = 0x0100,
        kLowercase = 0x0200,     // regex: \p{Ll}
        kUppercase = 0x0400,     // regex: \p{Lu}
        kNfd = 0x0800,
    };

    uint16_t value = 0;

    CodepointFlags() = default;
    CodepointFlags(uint16_t flags) : value(flags) {} // NOLINT: mask wrap is the point

    uint16_t as_uint() const { return value; }
    uint16_t category_flag() const { return value & kMaskCategories; }
    explicit operator bool() const { return value != 0; }

    bool is_undefined() const { return (value & kUndefined) != 0; }
    bool is_number() const { return (value & kNumber) != 0; }
    bool is_letter() const { return (value & kLetter) != 0; }
    bool is_separator() const { return (value & kSeparator) != 0; }
    bool is_accent_mark() const { return (value & kAccentMark) != 0; }
    bool is_punctuation() const { return (value & kPunctuation) != 0; }
    bool is_symbol() const { return (value & kSymbol) != 0; }
    bool is_control() const { return (value & kControl) != 0; }
    bool is_whitespace() const { return (value & kWhitespace) != 0; }
    bool is_lowercase() const { return (value & kLowercase) != 0; }
    bool is_uppercase() const { return (value & kUppercase) != 0; }
    bool is_nfd() const { return (value & kNfd) != 0; }

    void set_is_undefined(bool on) { value = on ? uint16_t(value | kUndefined) : uint16_t(value & ~kUndefined); }
    void set_is_number(bool on) { value = on ? uint16_t(value | kNumber) : uint16_t(value & ~kNumber); }
    void set_is_letter(bool on) { value = on ? uint16_t(value | kLetter) : uint16_t(value & ~kLetter); }
    void set_is_separator(bool on) { value = on ? uint16_t(value | kSeparator) : uint16_t(value & ~kSeparator); }
    void set_is_accent_mark(bool on) { value = on ? uint16_t(value | kAccentMark) : uint16_t(value & ~kAccentMark); }
    void set_is_punctuation(bool on) { value = on ? uint16_t(value | kPunctuation) : uint16_t(value & ~kPunctuation); }
    void set_is_symbol(bool on) { value = on ? uint16_t(value | kSymbol) : uint16_t(value & ~kSymbol); }
    void set_is_control(bool on) { value = on ? uint16_t(value | kControl) : uint16_t(value & ~kControl); }
    void set_is_whitespace(bool on) { value = on ? uint16_t(value | kWhitespace) : uint16_t(value & ~kWhitespace); }
    void set_is_lowercase(bool on) { value = on ? uint16_t(value | kLowercase) : uint16_t(value & ~kLowercase); }
    void set_is_uppercase(bool on) { value = on ? uint16_t(value | kUppercase) : uint16_t(value & ~kUppercase); }
    void set_is_nfd(bool on) { value = on ? uint16_t(value | kNfd) : uint16_t(value & ~kNfd); }
};

CodepointFlags flags_from_codepoint(uint32_t cpt);
CodepointFlags flags_from_utf8(const std::string & utf8);

// Byte <-> code-point maps used by byte-level (GPT-2 style) encoding.
const std::string & byte_to_utf8(uint8_t byte);
uint8_t utf8_to_byte(const std::string & utf8);
uint8_t codepoint_to_byte(uint32_t cpt);

uint32_t to_lower_codepoint(uint32_t cpt);
bool is_han_codepoint(uint32_t cpt);

// Split text by the first matching regex expression (Unicode-aware custom
// splitters handle the well-known pre-tokenizer patterns); optionally
// byte-encode each piece.
std::vector<std::string> regex_split(const std::string & text, const std::vector<std::string> & regex_exprs, bool byte_encode = true);

} // namespace quant::text
