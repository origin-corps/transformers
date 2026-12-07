// hash_digest.cpp — implementation of the streaming digests declared in
// quant/hash_digest.h. Written from the published specifications:
//   xxHash64 (xxHash spec), SHA-1 (FIPS PUB 180-1). See the header for the
// provenance note. No third-party source is copied here.

#include "quant/hash_digest.h"

#include <cstring>

namespace quant {
namespace {

// xxHash64 primes, per the specification.
constexpr uint64_t kP1 = 0x9E3779B185EBCA87ull;
constexpr uint64_t kP2 = 0xC2B2AE3D27D4EB4Full;
constexpr uint64_t kP3 = 0x165667B19E3779F9ull;
constexpr uint64_t kP4 = 0x85EBCA77C2B2AE63ull;
constexpr uint64_t kP5 = 0x27D4EB2F165667C5ull;

inline uint64_t rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

inline uint64_t read64(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v)); // host is little-endian on every supported target
    return v;
}

inline uint32_t read32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t round64(uint64_t acc, uint64_t lane) {
    acc += lane * kP2;
    acc = rotl64(acc, 31);
    acc *= kP1;
    return acc;
}

inline uint64_t merge_round64(uint64_t acc, uint64_t lane) {
    acc ^= round64(0, lane);
    acc = acc * kP1 + kP4;
    return acc;
}

inline uint64_t avalanche64(uint64_t h) {
    h ^= h >> 33;
    h *= kP2;
    h ^= h >> 29;
    h *= kP3;
    h ^= h >> 32;
    return h;
}

inline uint32_t rotl32(uint32_t x, int r) {
    return (x << r) | (x >> (32 - r));
}

inline uint32_t read32be(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

// One SHA-1 compression pass over a 64-byte big-endian block.
void sha1_block(uint32_t h[5], const uint8_t block[64]) {
    uint32_t w[80];
    for (int i = 0; i < 16; i++) {
        w[i] = read32be(block + 4 * i);
    }
    for (int i = 16; i < 80; i++) {
        w[i] = rotl32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    }

    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
    for (int i = 0; i < 80; i++) {
        uint32_t f = 0, k = 0;
        if (i < 20) {
            f = (b & c) | (~b & d);
            k = 0x5A827999u;
        } else if (i < 40) {
            f = b ^ c ^ d;
            k = 0x6ED9EBA1u;
        } else if (i < 60) {
            f = (b & c) | (b & d) | (c & d);
            k = 0x8F1BBCDCu;
        } else {
            f = b ^ c ^ d;
            k = 0xCA62C1D6u;
        }
        const uint32_t temp = rotl32(a, 5) + f + e + k + w[i];
        e = d;
        d = c;
        c = rotl32(b, 30);
        b = a;
        a = temp;
    }

    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
}

constexpr char kHexDigits[] = "0123456789abcdef";

} // namespace

void Xxh64::reset(uint64_t seed) {
    seed_ = seed;
    total_ = 0;
    buf_len_ = 0;
    large_ = false;
    v1_ = seed + kP1 + kP2;
    v2_ = seed + kP2;
    v3_ = seed;
    v4_ = seed - kP1;
}

void Xxh64::update(const void* data, size_t len) {
    if (len == 0) {
        return;
    }
    const uint8_t* p = static_cast<const uint8_t*>(data);
    total_ += len;

    if (buf_len_ > 0) {
        const size_t need = 32 - buf_len_;
        const size_t take = len < need ? len : need;
        std::memcpy(buf_ + buf_len_, p, take);
        buf_len_ += take;
        p += take;
        len -= take;
        if (buf_len_ < 32) {
            return;
        }
        v1_ = round64(v1_, read64(buf_ + 0));
        v2_ = round64(v2_, read64(buf_ + 8));
        v3_ = round64(v3_, read64(buf_ + 16));
        v4_ = round64(v4_, read64(buf_ + 24));
        large_ = true;
        buf_len_ = 0;
    }

    while (len >= 32) {
        v1_ = round64(v1_, read64(p + 0));
        v2_ = round64(v2_, read64(p + 8));
        v3_ = round64(v3_, read64(p + 16));
        v4_ = round64(v4_, read64(p + 24));
        large_ = true;
        p += 32;
        len -= 32;
    }

    if (len > 0) {
        std::memcpy(buf_, p, len);
        buf_len_ = len;
    }
}

uint64_t Xxh64::digest() const {
    uint64_t h = 0;
    if (large_) {
        h = rotl64(v1_, 1) + rotl64(v2_, 7) + rotl64(v3_, 12) + rotl64(v4_, 18);
        h = merge_round64(h, v1_);
        h = merge_round64(h, v2_);
        h = merge_round64(h, v3_);
        h = merge_round64(h, v4_);
    } else {
        h = seed_ + kP5;
    }

    h += total_;

    const uint8_t* p = buf_;
    size_t len = buf_len_;
    while (len >= 8) {
        h ^= round64(0, read64(p));
        h = rotl64(h, 27) * kP1 + kP4;
        p += 8;
        len -= 8;
    }
    if (len >= 4) {
        h ^= uint64_t(read32(p)) * kP1;
        h = rotl64(h, 23) * kP2 + kP3;
        p += 4;
        len -= 4;
    }
    while (len > 0) {
        h ^= uint64_t(*p) * kP5;
        h = rotl64(h, 11) * kP1;
        ++p;
        --len;
    }
    return avalanche64(h);
}

void Sha1::reset() {
    h_[0] = 0x67452301u;
    h_[1] = 0xEFCDAB89u;
    h_[2] = 0x98BADCFEu;
    h_[3] = 0x10325476u;
    h_[4] = 0xC3D2E1F0u;
    total_ = 0;
    buf_len_ = 0;
}

void Sha1::update(const void* data, size_t len) {
    if (len == 0) {
        return;
    }
    const uint8_t* p = static_cast<const uint8_t*>(data);
    total_ += len;

    if (buf_len_ > 0) {
        const size_t need = 64 - buf_len_;
        const size_t take = len < need ? len : need;
        std::memcpy(buf_ + buf_len_, p, take);
        buf_len_ += take;
        p += take;
        len -= take;
        if (buf_len_ < 64) {
            return;
        }
        sha1_block(h_, buf_);
        buf_len_ = 0;
    }

    while (len >= 64) {
        sha1_block(h_, p);
        p += 64;
        len -= 64;
    }

    if (len > 0) {
        std::memcpy(buf_, p, len);
        buf_len_ = len;
    }
}

std::array<uint8_t, Sha1::kDigestBytes> Sha1::digest() const {
    // Work on a copy: digest() must not consume the streaming state.
    uint32_t h[5];
    std::memcpy(h, h_, sizeof(h));
    uint8_t tail[128] = {};
    const size_t tail_len = buf_len_;
    std::memcpy(tail, buf_, tail_len);
    tail[tail_len] = 0x80;

    // Message length in bits, big-endian at the end of the padded block(s).
    const uint64_t bits = total_ * 8;
    const size_t padded = (tail_len + 1 + 8 <= 64) ? 64 : 128;
    for (int i = 0; i < 8; i++) {
        tail[padded - 1 - i] = uint8_t((bits >> (8 * i)) & 0xFF);
    }
    sha1_block(h, tail);
    if (padded == 128) {
        sha1_block(h, tail + 64);
    }

    std::array<uint8_t, kDigestBytes> out{};
    for (int i = 0; i < 5; i++) {
        out[4 * i + 0] = uint8_t((h[i] >> 24) & 0xFF);
        out[4 * i + 1] = uint8_t((h[i] >> 16) & 0xFF);
        out[4 * i + 2] = uint8_t((h[i] >> 8) & 0xFF);
        out[4 * i + 3] = uint8_t(h[i] & 0xFF);
    }
    return out;
}

uint64_t xxh64(const void* data, size_t len, uint64_t seed) {
    Xxh64 s;
    s.reset(seed);
    s.update(data, len);
    return s.digest();
}

std::array<uint8_t, Sha1::kDigestBytes> sha1(const void* data, size_t len) {
    Sha1 s;
    s.reset();
    s.update(data, len);
    return s.digest();
}

std::string hex_u64(uint64_t value) {
    std::string out(16, '0');
    for (int i = 15; i >= 0; i--) {
        out[size_t(i)] = kHexDigits[value & 0xF];
        value >>= 4;
    }
    return out;
}

std::string hex_bytes(const uint8_t* data, size_t len) {
    std::string out(len * 2, '0');
    for (size_t i = 0; i < len; i++) {
        out[2 * i] = kHexDigits[data[i] >> 4];
        out[2 * i + 1] = kHexDigits[data[i] & 0xF];
    }
    return out;
}

std::string xxh64_hex(const void* data, size_t len, uint64_t seed) {
    return hex_u64(xxh64(data, len, seed));
}

std::string sha1_hex(const void* data, size_t len) {
    const auto digest = sha1(data, len);
    return hex_bytes(digest.data(), digest.size());
}

std::string uuid_v5_from_sha1(const std::array<uint8_t, Sha1::kDigestBytes>& digest) {
    uint8_t uuid[16];
    std::memcpy(uuid, digest.data(), sizeof(uuid));
    uuid[6] = uint8_t((uuid[6] & 0x0F) | 0x50); // version 5
    uuid[8] = uint8_t((uuid[8] & 0x3F) | 0x80); // RFC 9562 variant 0b10

    std::string out(36, '-');
    size_t pos = 0;
    for (size_t i = 0; i < 16; i++) {
        if (i == 4 || i == 6 || i == 8 || i == 10) {
            pos++; // keep the dash
        }
        out[pos++] = kHexDigits[uuid[i] >> 4];
        out[pos++] = kHexDigits[uuid[i] & 0xF];
    }
    return out;
}

} // namespace quant
