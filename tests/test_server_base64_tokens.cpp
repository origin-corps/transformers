// test_server_base64_tokens.cpp - Round-2 proof for two engine-marker items
// (docs/engine-todo-census.md):
//   E-056: fusion_server_base64_decode_impl now uses fusion_base64::decode
//          (whitespace-tolerant, stops at padding, throws on invalid chars).
//   E-064: fusion_server_tokens is copyable with independent snapshot copies.
#include "quant/test.h"

#include "model_common.h"

#include <string>

static std::string as_str(const fusion_server_raw_buffer & buf) {
    return std::string(buf.begin(), buf.end());
}

int main() {
    TEST_SUITE("Server Base64 + Tokens Copy");

    // --- base64 (E-056) ---
    TEST_CHECK(as_str(fusion_server_base64_decode_impl("aGVsbG8=")) == "hello",
               "base64 with padding decodes");
    TEST_CHECK(as_str(fusion_server_base64_decode_impl("aGVsbG8")) == "hello",
               "base64 without padding decodes");
    TEST_CHECK(as_str(fusion_server_base64_decode_impl("aGVs\nbG8=")) == "hello",
               "base64 with embedded newline decodes (whitespace stripped)");
    TEST_CHECK(as_str(fusion_server_base64_decode_impl("  aGVsbG8=  ")) == "hello",
               "base64 with surrounding whitespace decodes");
    TEST_CHECK(as_str(fusion_server_base64_decode_impl("QQ==")) == "A",
               "single-byte base64 decodes");
    TEST_CHECK(fusion_server_base64_decode_impl("").empty(), "empty input decodes to empty");

    {
        bool threw = false;
        try {
            (void) fusion_server_base64_decode_impl("aGVs!bG8=");
        } catch (const std::exception &) { threw = true; }
        TEST_CHECK(threw, "invalid base64 character throws (no silent truncation)");
    }

    // --- server_tokens copyable (E-064) ---
    {
        fusion_model_tokens toks = {11, 22, 33};
        fusion_server_tokens orig(toks, false);

        fusion_server_tokens copy = orig; // copy-construction must compile and snapshot
        TEST_CHECK(copy.size() == 3 && copy[0] == 11 && copy[1] == 22 && copy[2] == 33,
                   "copy-construction snapshots tokens");

        fusion_server_tokens assigned;
        assigned = orig; // copy-assignment must compile
        TEST_CHECK(assigned.size() == 3 && assigned[2] == 33, "copy-assignment snapshots tokens");

        copy.fusion_server_set_token(0, 99);
        TEST_CHECK(copy[0] == 99 && orig[0] == 11, "mutating the copy does not touch the original");
    }

    return ::quant::test::TestRunner::instance().report();
}
