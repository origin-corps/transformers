#pragma once

// Change notice: ported from the pinned reference implementation (4f96610e),
// streaming UTF-8 helpers. Identifiers renamed to the quant namespace;
// behavior preserved.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace quant::text {

// Result of parsing a single code point from a UTF-8 byte stream.
// bytes_consumed is the valid prefix length when status != Success.
struct Utf8ParseResult {
    uint32_t codepoint = 0;
    size_t bytes_consumed = 0;
    enum Status : uint8_t { Success, Incomplete, Invalid };
    Status status = Incomplete;

    Utf8ParseResult() = default;
    Utf8ParseResult(Status s, uint32_t cp = 0, size_t bytes = 0)
        : codepoint(cp), bytes_consumed(bytes), status(s) {}
};

// Expected length (1-4) of a UTF-8 sequence from its first byte.
size_t utf8_sequence_length(unsigned char first_byte);

// True when the string does not end inside an incomplete UTF-8 sequence.
bool utf8_is_complete(const std::string & s);

// Parse one code point at offset. Incomplete input reports Incomplete with
// the length of the valid prefix; malformed input reports Invalid.
Utf8ParseResult parse_utf8_codepoint(std::string_view input, size_t offset = 0);

// Encode helpers. codepoint_to_utf8 throws std::invalid_argument when the
// code point is outside the valid Unicode scalar range.
std::string codepoint_to_utf8(uint32_t cpt);
std::string codepoints_to_utf8(const std::vector<uint32_t> & cps);

} // namespace quant::text
