// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/ngram-mod.h @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// Renamed to Fusion symbols/headers (fusion_*); includes rewired to the fusion-common layout.
#pragma once

#include <cstdint>
#include <vector>
#include <cstddef>

//
// fusion_ngram_mod
// (see docs/fusion-common.md for the algorithm note)
//

// basic n-gram hasher
struct fusion_ngram_mod {
    using entry_t = int32_t;

    static constexpr entry_t EMPTY = -1;

    fusion_ngram_mod(uint16_t n, size_t size);

    size_t  idx(const entry_t * tokens) const;
    void    add(const entry_t * tokens);
    entry_t get(const entry_t * tokens) const; // return -1 if not found

    void reset();

    size_t get_n()    const;
    size_t get_used() const;

    size_t size()       const;
    size_t size_bytes() const;

private:
    size_t n; // ngram size to hash

    size_t used;

    std::vector<entry_t> entries;
};
