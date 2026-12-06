// New tests for the streaming UTF-8 helpers (quant/text_utf8.h).
#include "quant/text_utf8.h"
#include "quant/text_unicode.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace quant;

static int failures = 0;
static void check(bool cond, const char * what) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

int main() {
    // Sequence lengths by leading byte.
    check(text::utf8_sequence_length(0x41) == 1, "ascii len 1");
    check(text::utf8_sequence_length(0xC3) == 2, "2-byte len 2");
    check(text::utf8_sequence_length(0xE2) == 3, "3-byte len 3");
    check(text::utf8_sequence_length(0xF0) == 4, "4-byte len 4");

    // Streaming parse: complete, incomplete prefix, invalid continuation.
    {
        std::string s = "a\xC3\xA9"; // a + U+00E9
        auto r0 = text::parse_utf8_codepoint(s, 0);
        check(r0.status == text::Utf8ParseResult::Success && r0.codepoint == 'a' && r0.bytes_consumed == 1, "ascii parse");
        auto r1 = text::parse_utf8_codepoint(s, 1);
        check(r1.status == text::Utf8ParseResult::Success && r1.codepoint == 0xE9 && r1.bytes_consumed == 2, "2-byte parse");
    }
    {
        std::string s = "\xE2\x82"; // truncated 3-byte sequence
        auto r = text::parse_utf8_codepoint(s, 0);
        check(r.status == text::Utf8ParseResult::Incomplete, "truncated is incomplete");
        check(text::utf8_is_complete(s) == false, "truncated not complete");
        check(text::utf8_is_complete("abc") == true, "ascii complete");
        check(text::utf8_is_complete("\xC3\xA9") == true, "2-byte complete");
        check(text::utf8_is_complete("") == true, "empty complete");
    }
    {
        std::string s = "\xC3\x28"; // bad continuation
        auto r = text::parse_utf8_codepoint(s, 0);
        check(r.status == text::Utf8ParseResult::Invalid, "bad continuation invalid");
        std::string cont = "\x80"; // lone continuation byte
        auto r2 = text::parse_utf8_codepoint(cont, 0);
        check(r2.status == text::Utf8ParseResult::Invalid, "lone continuation invalid");
    }
    {
        // Round trip through the encode helpers.
        std::string enc = text::codepoint_to_utf8(0x1F600);
        check(enc.size() == 4, "emoji encodes to 4 bytes");
        auto r = text::parse_utf8_codepoint(enc, 0);
        check(r.status == text::Utf8ParseResult::Success && r.codepoint == 0x1F600, "emoji round trip");
        std::string all = text::codepoints_to_utf8({ 'a', 0xE9, 0x20AC });
        check(text::codepoints_from_utf8(all) == std::vector<uint32_t>({ 'a', 0xE9, 0x20AC }), "codepoints round trip");
        bool threw = false;
        try { (void)text::codepoint_to_utf8(0x110000); } catch (const std::invalid_argument &) { threw = true; }
        check(threw, "out-of-range codepoint throws");
    }
    {
        // Flags wrapper: mask round trip without bitfields.
        auto f = text::flags_from_codepoint('A');
        check(f.is_uppercase() && f.is_letter() && !f.is_lowercase(), "A flags");
        check(text::CodepointFlags(f.as_uint()).as_uint() == f.as_uint(), "flags mask round trip");
        check(f.category_flag() == (f.as_uint() & text::CodepointFlags::kLetter), "category flag");
        auto g = text::flags_from_utf8("\xC3\xA9"); // U+00E9 lowercase letter
        check(g.is_lowercase() && g.is_letter(), "e-acute flags from utf8");
        check(text::to_lower_codepoint('A') == 'a', "tolower A");
        check(text::is_han_codepoint(0x4E2D) == true, "han check true");
        check(text::is_han_codepoint('a') == false, "han check false");
        check(text::byte_to_utf8('a') == "a", "byte map identity for printable");
        check(text::utf8_to_byte(text::byte_to_utf8(0x00)) == 0x00, "byte map round trip 0");
        {
            size_t off = 0;
            const uint32_t cpt = text::codepoint_from_utf8(text::byte_to_utf8(0xFF), off);
            check(text::codepoint_to_byte(cpt) == 0xFF, "codepoint byte round trip");
        }
    }
    if (failures == 0) fprintf(stderr, "test_text_utf8: all checks passed\n");
    return failures ? 1 : 0;
}
