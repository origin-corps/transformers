// ============================================================================
// hash_digest.h — in-tree streaming digests: xxHash64 and SHA-1
// ----------------------------------------------------------------------------
// Written from the published specifications, not copied from a vendored tree:
//   - xxHash64: the reference algorithm (XXH64) as specified in the xxHash
//     specification (primes, round function, lane tail, avalanche). Seed and
//     byte order match the reference so digests interoperate with published
//     test vectors.
//   - SHA-1: FIPS PUB 180-1 (big-endian message schedule, 80 rounds, 64-bit
//     bit-length padding).
// Both are streaming (chunked update) so file/tensor hashes do not require the
// whole payload in one buffer. SHA-256 already exists in
// third_party/fusion_mtmd_hash (public domain) and is not duplicated here.
//
// Not cryptographic for SHA-1: it is provided for format compatibility
// (manifest tooling, UUIDv5 derivation), not for security decisions.
// ============================================================================

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace quant {

// Streaming xxHash64 (XXH64). reset(seed) must precede update().
class Xxh64 {
public:
    static constexpr uint64_t kDefaultSeed = 0;

    void reset(uint64_t seed = kDefaultSeed);
    void update(const void* data, size_t len);
    // Finish the digest. The state is not reusable until reset().
    uint64_t digest() const;

private:
    uint64_t v1_ = 0, v2_ = 0, v3_ = 0, v4_ = 0;
    uint64_t total_ = 0;      // bytes consumed
    uint64_t seed_ = 0;
    uint8_t  buf_[32] = {};   // partial stripe
    size_t   buf_len_ = 0;
    bool     large_ = false;  // at least one 32-byte stripe was consumed
};

// Streaming SHA-1. reset() must precede update().
class Sha1 {
public:
    static constexpr size_t kDigestBytes = 20;

    void reset();
    void update(const void* data, size_t len);
    std::array<uint8_t, kDigestBytes> digest() const;

private:
    uint32_t h_[5] = {0x67452301u, 0xEFCDAB89u, 0x98BADCFEu, 0x10325476u, 0xC3D2E1F0u};
    uint64_t total_ = 0;
    uint8_t  buf_[64] = {};
    size_t   buf_len_ = 0;
};

// One-shot helpers.
uint64_t xxh64(const void* data, size_t len, uint64_t seed = Xxh64::kDefaultSeed);
std::array<uint8_t, Sha1::kDigestBytes> sha1(const void* data, size_t len);

// Lowercase hex rendering: 16 hex chars for xxh64, 40 for sha1.
std::string hex_u64(uint64_t value);
std::string hex_bytes(const uint8_t* data, size_t len);

// Convenience wrappers over byte ranges.
std::string xxh64_hex(const void* data, size_t len, uint64_t seed = Xxh64::kDefaultSeed);
std::string sha1_hex(const void* data, size_t len);

// RFC 9562 UUIDv5 from a 20-byte SHA-1 digest: the digest's first 16 bytes,
// with version 5 in the high nibble of byte 6 and variant 0b10 in byte 8.
// Rendering is the canonical 8-4-4-4-12 lowercase form.
std::string uuid_v5_from_sha1(const std::array<uint8_t, Sha1::kDigestBytes>& digest);

} // namespace quant
