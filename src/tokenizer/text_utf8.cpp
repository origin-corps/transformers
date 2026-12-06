// Change notice: ported from the pinned reference implementation (4f96610e), streaming UTF-8 helpers.
// Identifiers renamed to the quant namespace; behavior preserved except where noted.
#include "quant/text_utf8.h"

#include <algorithm>
#include <stdexcept>

namespace quant::text {


// Streaming UTF-8 helpers (see text_utf8.h).

size_t utf8_sequence_length(unsigned char first_byte) {
    const size_t lookup[] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4 };
    uint8_t highbits = static_cast<uint8_t>(first_byte) >> 4;
    return lookup[highbits];
}

Utf8ParseResult parse_utf8_codepoint(std::string_view input, size_t offset) {
    if (offset >= input.size()) {
        return Utf8ParseResult(Utf8ParseResult::Incomplete);
    }

    // ASCII fast path
    if (!(input[offset] & 0x80)) {
        return Utf8ParseResult(Utf8ParseResult::Success, input[offset], 1);
    }

    // Invalid: continuation byte as first byte
    if (!(input[offset] & 0x40)) {
        return Utf8ParseResult(Utf8ParseResult::Invalid, 0, 1);
    }

    // 2-byte sequence
    if (!(input[offset] & 0x20)) {
        if (offset + 1 >= input.size()) {
            return Utf8ParseResult(Utf8ParseResult::Incomplete, 0, 1);
        }
        if ((input[offset + 1] & 0xc0) != 0x80) {
            return Utf8ParseResult(Utf8ParseResult::Invalid, 0, 1);
        }
        auto result = ((input[offset] & 0x1f) << 6) | (input[offset + 1] & 0x3f);
        return Utf8ParseResult(Utf8ParseResult::Success, result, 2);
    }

    // 3-byte sequence
    if (!(input[offset] & 0x10)) {
        // Check one byte at a time so a bad byte is reported before a short input
        for (size_t i = 1; i < 3; i++) {
            if (offset + i >= input.size()) {
                return Utf8ParseResult(Utf8ParseResult::Incomplete, 0, i);
            }
            if ((input[offset + i] & 0xc0) != 0x80) {
                return Utf8ParseResult(Utf8ParseResult::Invalid, 0, i);
            }
        }
        auto result = ((input[offset] & 0x0f) << 12) | ((input[offset + 1] & 0x3f) << 6) | (input[offset + 2] & 0x3f);
        return Utf8ParseResult(Utf8ParseResult::Success, result, 3);
    }

    // 4-byte sequence
    if (!(input[offset] & 0x08)) {
        for (size_t i = 1; i < 4; i++) {
            if (offset + i >= input.size()) {
                return Utf8ParseResult(Utf8ParseResult::Incomplete, 0, i);
            }
            if ((input[offset + i] & 0xc0) != 0x80) {
                return Utf8ParseResult(Utf8ParseResult::Invalid, 0, i);
            }
        }
        auto result = ((input[offset] & 0x07) << 18) | ((input[offset + 1] & 0x3f) << 12) | ((input[offset + 2] & 0x3f) << 6) | (input[offset + 3] & 0x3f);
        return Utf8ParseResult(Utf8ParseResult::Success, result, 4);
    }

    // Invalid first byte
    return Utf8ParseResult(Utf8ParseResult::Invalid, 0, 1);
}

bool utf8_is_complete(const std::string & s) {
    if (s.empty()) {
        return true;
    }
    for (int i = 1; i <= std::min(4, (int)s.size()); i++) {
        unsigned char c = s[s.size() - i];
        if ((c & 0xC0) != 0x80) {
            int expected = (c >= 0xF0) ? 4 : (c >= 0xE0) ? 3 : (c >= 0xC0) ? 2 : 1;
            return i >= expected;
        }
    }
    return false;
}

std::string codepoints_to_utf8(const std::vector<uint32_t> & cps) {
    std::string result;
    for (size_t i = 0; i < cps.size(); ++i) {
        result.append(codepoint_to_utf8(cps[i]));
    }
    return result;
}

std::string codepoint_to_utf8(uint32_t cpt) {
    std::string result;

    if (/* 0x00 <= cpt && */ cpt <= 0x7f) {
        result.push_back(cpt);
        return result;
    }
    if (0x80 <= cpt && cpt <= 0x7ff) {
        result.push_back(0xc0 | ((cpt >> 6) & 0x1f));
        result.push_back(0x80 | (cpt & 0x3f));
        return result;
    }
    if (0x800 <= cpt && cpt <= 0xffff) {
        result.push_back(0xe0 | ((cpt >> 12) & 0x0f));
        result.push_back(0x80 | ((cpt >> 6) & 0x3f));
        result.push_back(0x80 | (cpt & 0x3f));
        return result;
    }
    if (0x10000 <= cpt && cpt <= 0x10ffff) {
        result.push_back(0xf0 | ((cpt >> 18) & 0x07));
        result.push_back(0x80 | ((cpt >> 12) & 0x3f));
        result.push_back(0x80 | ((cpt >> 6) & 0x3f));
        result.push_back(0x80 | (cpt & 0x3f));
        return result;
    }

    throw std::invalid_argument("invalid codepoint");
}



} // namespace quant::text
