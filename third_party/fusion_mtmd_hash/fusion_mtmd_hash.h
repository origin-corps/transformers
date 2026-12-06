#pragma once

// C++ wrapper for the vendored SHA-256 functions in this directory.
// Change notice: renamed from the upstream vendor hash wrapper
// (pinned 4f96610ea3b7f35e27e16664dd5f3ece21cde843) --
// hash_sha256/hash_sha256_hex became fusion_mtmd_hash_sha256 /
// fusion_mtmd_hash_sha256_hex, file renamed to fusion_mtmd_hash.*.
// The underlying sha256.c/sha256.h are public-domain (see LICENSE here).

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

// returns the raw SHA-256 digest
std::array<uint8_t, 32> fusion_mtmd_hash_sha256(const void * data, size_t len);

// returns the SHA-256 digest as a lowercase hex string
std::string fusion_mtmd_hash_sha256_hex(const void * data, size_t len);
