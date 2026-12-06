// test_unicode_portable.cpp - portable subset of the reference Unicode test,
// translated to this tree's UnicodeUtil API (C++20).
//
// Covered (deps exist in base): valid UTF-8 decoding of 1/2/3/4-byte sequences
// at their boundaries, wrapped in 'a'...'b' exactly like the reference cases,
// plus decode->encode round-trip through quant::UnicodeUtil.
//
// Disabled-tracked (no silent drop): NFC normalization cases and the
// regex-split cases (unicode_regex_split / \p{...} classes) from the
// reference test. quant::UnicodeUtil in this tree has no NFC normalizer and
// no Unicode-property regex splitter yet; those cases stay listed here and
// in the L6 report until the tokenizer/unicode layer grows those APIs.
#undef NDEBUG
#include "quant/bpe_tokenizer.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

static bool check_utf8(const std::string& text, const std::vector<int>& expected) {
    std::vector<int> want;
    want.push_back('a');
    want.insert(want.end(), expected.begin(), expected.end());
    want.push_back('b');
    const std::vector<int> got = quant::UnicodeUtil::utf8_to_codepoints("a" + text + "b");
    if (got != want) {
        std::fprintf(stderr, "unexpected UTF-8 decoding for bytes:");
        for (const unsigned char byte : text) {
            std::fprintf(stderr, " %02x", byte);
        }
        std::fprintf(stderr, "\n");
        return false;
    }
    return true;
}

int main() {
    bool success = true;

    // Valid-input boundary cases (reference test-unicode utf8_tests, valid half).
    const std::vector<std::pair<std::string, std::vector<int>>> utf8_tests = {
        {"\x7f",             {0x7f}},
        {"\xc2\x80",         {0x80}},
        {"\xdf\xbf",         {0x7ff}},
        {"\xe0\xa0\x80",     {0x800}},
        {"\xef\xbf\xbf",     {0xffff}},
        {"\xf0\x90\x80\x80", {0x10000}},
        {"\xf4\x8f\xbf\xbf", {0x10ffff}},
    };
    for (const auto& test : utf8_tests) {
        success = check_utf8(test.first, test.second) && success;
    }

    // Round-trip: codepoints -> UTF-8 -> codepoints is the identity on the
    // valid range exercised above.
    const std::vector<int> cps = {0x41, 0x80, 0x7ff, 0x800, 0xffff, 0x10000, 0x10ffff, 0x20ac};
    const std::string encoded = quant::UnicodeUtil::codepoints_to_utf8(cps);
    const std::vector<int> decoded = quant::UnicodeUtil::utf8_to_codepoints(encoded);
    if (decoded != cps) {
        std::fprintf(stderr, "UTF-8 round-trip mismatch\n");
        success = false;
    }

    // DISABLED-TRACKED (see header): reference NFC normalization pairs
    // ({0x65,0x301}->{0xE9}, Hangul jamo composition, ...) and regex-split
    // cases require APIs this tree does not expose yet.
    std::printf("test_unicode_portable: %s\n", success ? "OK" : "FAILED");
    assert(success);
    return success ? 0 : 1;
}
