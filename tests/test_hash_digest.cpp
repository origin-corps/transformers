// test_hash_digest.cpp — known-answer tests for the in-tree xxHash64 and SHA-1.
//
// Every expected value below is a published/environment-external value, not a
// value produced by this implementation:
//   - xxHash64: the reference test vectors quoted in the xxHash project
//     (`"" -> ef46db3751d8e999`, `"abc" -> 44bc2cf5ad770999`,
//     `"Nobody inspects the spammish repetition" -> fbcea83c8a378bf1`) plus a
//     sweep of pattern-buffer digests cross-checked with the independent
//     Python `xxhash` package. The sweep covers the tail paths (0..31 bytes),
//     the striped path (>=32 bytes), the 8/4/1-byte lane tails, and non-zero
//     seeds.
//   - SHA-1: FIPS 180-1 appendix vectors: `"abc"`, the two-block 56-byte
//     message, the empty string, and the 1,000,000 x 'a' stress vector.
//   - UUIDv5: RFC 9562 layout, cross-checked with Python `uuid.uuid5` for the
//     documented Fusion namespace.
#include "quant/hash_digest.h"
#include "quant/test.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

using namespace quant;

namespace {

// Deterministic pattern used by the vector sweep: byte i = (i*37+11) & 0xFF.
std::vector<uint8_t> pattern(size_t n) {
    std::vector<uint8_t> out(n);
    for (size_t i = 0; i < n; i++) {
        out[i] = uint8_t((i * 37 + 11) & 0xFF);
    }
    return out;
}

// 16-byte Fusion project namespace for UUIDv5 (documented in the example).
constexpr uint8_t kFusionNamespace[16] = {0x4f, 0x9c, 0x1a, 0x7e, 0x2b, 0x66, 0x5a, 0x11,
                                          0x9e, 0x0b, 0xf1, 0x5a, 0x1d, 0x7c, 0x9a, 0x11};

} // namespace

static void test_xxh64_published_vectors() {
    TEST_SUITE("xxh64: published reference vectors (seed 0)");
    TEST_CHECK(xxh64_hex("", 0) == "ef46db3751d8e999", "empty string");
    TEST_CHECK(xxh64_hex("a", 1) == "d24ec4f1a98c6e5b", "'a'");
    TEST_CHECK(xxh64_hex("abc", 3) == "44bc2cf5ad770999", "'abc'");
    TEST_CHECK(xxh64_hex("Nobody inspects the spammish repetition", 39) == "fbcea83c8a378bf1",
               "39-byte spammish repetition (striped path)");
}

static void test_xxh64_tail_sweep() {
    TEST_SUITE("xxh64: tail/stride boundary sweep (external cross-check)");
    TEST_CHECK(xxh64_hex(pattern(31).data(), 31) == "e4a0e629e519a4ae", "31 bytes: 4+4+... tail");
    TEST_CHECK(xxh64_hex(pattern(32).data(), 32) == "cc6b8aaada790b2d", "32 bytes: one stripe");
    TEST_CHECK(xxh64_hex(pattern(33).data(), 33) == "35ec49850475a832", "33 bytes: stripe + 1");
    TEST_CHECK(xxh64_hex(pattern(64).data(), 64) == "155ccce4bf32befc", "64 bytes: two stripes");
    TEST_CHECK(xxh64_hex(pattern(1000).data(), 1000) == "128da10cfbdc59d9",
               "1000 bytes: long striped path");
}

static void test_xxh64_seeds() {
    TEST_SUITE("xxh64: non-zero seeds");
    TEST_CHECK(xxh64_hex(pattern(40).data(), 40, 1) == "02b36b2a4a9c196a", "seed 1, 40 bytes");
    TEST_CHECK(xxh64_hex(pattern(7).data(), 7, 0x9E3779B185EBCA87ull) == "eb83e677abc7457f",
               "prime seed, 7 bytes");
}

static void test_xxh64_streaming() {
    TEST_SUITE("xxh64: streaming equals one-shot across odd chunk boundaries");
    const std::vector<uint8_t> data = pattern(1000);
    for (size_t chunk : {1u, 3u, 7u, 31u, 32u, 33u, 63u, 64u, 65u, 333u}) {
        Xxh64 s;
        s.reset();
        for (size_t off = 0; off < data.size(); off += chunk) {
            const size_t n = std::min(chunk, data.size() - off);
            s.update(data.data() + off, n);
        }
        TEST_CHECK(s.digest() == xxh64(data.data(), data.size()),
                   ("chunked update equals one-shot, chunk=" + std::to_string(chunk)).c_str());
    }
    // Empty updates must not disturb the state.
    Xxh64 s;
    s.reset();
    s.update(nullptr, 0);
    s.update(data.data(), 5);
    s.update(nullptr, 0);
    s.update(data.data() + 5, data.size() - 5);
    TEST_CHECK(s.digest() == xxh64(data.data(), data.size()), "zero-length updates are no-ops");
}

static void test_sha1_published_vectors() {
    TEST_SUITE("sha1: FIPS 180-1 vectors");
    TEST_CHECK(sha1_hex("", 0) == "da39a3ee5e6b4b0d3255bfef95601890afd80709", "empty message");
    TEST_CHECK(sha1_hex("abc", 3) == "a9993e364706816aba3e25717850c26c9cd0d89d", "'abc'");
    const char* two_block = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    TEST_CHECK(sha1_hex(two_block, 56) == "84983e441c3bd26ebaae4aa1f95129e5e54670f1",
               "56-byte two-block message");
    TEST_CHECK(sha1_hex(pattern(130).data(), 130) == "ee8120e7f5787120dce7a850d22547f1fe197c72",
               "130 bytes: two full blocks + padding block");
}

static void test_sha1_million_a() {
    TEST_SUITE("sha1: 1,000,000 x 'a' stress vector");
    std::string a(1000, 'a');
    Sha1 s;
    s.reset();
    for (int i = 0; i < 1000; i++) {
        s.update(a.data(), a.size());
    }
    const auto digest = s.digest();
    TEST_CHECK(hex_bytes(digest.data(), digest.size()) ==
                   "34aa973cd4c4daa4f61eeb2bdbad27316534016f",
               "million-a streaming digest");
}

static void test_sha1_streaming_and_copy() {
    TEST_SUITE("sha1: streaming, empty updates, digest() is non-destructive");
    const std::vector<uint8_t> data = pattern(1000);
    for (size_t chunk : {1u, 5u, 55u, 56u, 63u, 64u, 65u, 128u, 999u}) {
        Sha1 s;
        s.reset();
        for (size_t off = 0; off < data.size(); off += chunk) {
            const size_t n = std::min(chunk, data.size() - off);
            s.update(data.data() + off, n);
        }
        TEST_CHECK(s.digest() == sha1(data.data(), data.size()),
                   ("chunked update equals one-shot, chunk=" + std::to_string(chunk)).c_str());
    }

    Sha1 s;
    s.reset();
    s.update(data.data(), 1000);
    const auto first = s.digest();
    const auto second = s.digest();
    TEST_CHECK(first == second, "digest() repeated on the same state returns the same value");
    s.update(data.data(), 1000);
    TEST_CHECK(s.digest() != first, "state still extends after digest()");
}

static void test_uuid_v5_layout() {
    TEST_SUITE("uuidv5: RFC 9562 bit layout + documented namespace");
    Sha1 s;
    s.reset();
    s.update(kFusionNamespace, sizeof(kFusionNamespace));
    const std::vector<uint8_t> payload = pattern(1000);
    s.update(payload.data(), payload.size());
    const std::string uuid = uuid_v5_from_sha1(s.digest());
    TEST_CHECK(uuid.size() == 36, "canonical 36-char rendering");
    TEST_CHECK(uuid[8] == '-' && uuid[13] == '-' && uuid[18] == '-' && uuid[23] == '-',
               "dashes at 8/13/18/23");
    TEST_CHECK(uuid[14] == '5', "version nibble is 5");
    TEST_CHECK(uuid[19] == '8' || uuid[19] == '9' || uuid[19] == 'a' || uuid[19] == 'b',
               "variant nibble is 0b10xx");
    TEST_CHECK(uuid == "bd07b1e2-a905-55e5-88fb-b7ffb2dd8f15",
               "matches the independent uuid5 reference for this namespace+payload");
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("Transformers-Fusion - hash digest (xxh64/sha1) known-answer suite\n");
    printf("===============================================================\n");

    test_xxh64_published_vectors();
    test_xxh64_tail_sweep();
    test_xxh64_seeds();
    test_xxh64_streaming();
    test_sha1_published_vectors();
    test_sha1_million_a();
    test_sha1_streaming_and_copy();
    test_uuid_v5_layout();

    printf("\n===============================================================\n");
    return TEST_REPORT() > 0 ? 1 : 0;
}
