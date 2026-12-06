// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/ngram-mod.cpp @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// Renamed to Fusion symbols/headers (fusion_*); includes rewired to the fusion-common layout.
#include "fusion/common/fusion_ngram_mod.h"

#include <algorithm>

//
// fusion_ngram_mod
//

fusion_ngram_mod::fusion_ngram_mod(uint16_t n, size_t size) : n(n), used(0) {
    entries.resize(size);

    reset();
}

size_t fusion_ngram_mod::idx(const entry_t * tokens) const {
    size_t res = 0;

    for (size_t i = 0; i < n; ++i) {
        res = res*6364136223846793005ULL + tokens[i];
    }

    res = res % entries.size();

    return res;
}

void fusion_ngram_mod::add(const entry_t * tokens) {
    const size_t i = idx(tokens);

    if (entries[i] == EMPTY) {
        used++;
    }

    entries[i] = tokens[n];
}

fusion_ngram_mod::entry_t fusion_ngram_mod::get(const entry_t * tokens) const {
    const size_t i = idx(tokens);

    return entries[i];
}

void fusion_ngram_mod::reset() {
    std::fill(entries.begin(), entries.end(), EMPTY);
    used = 0;
}

size_t fusion_ngram_mod::get_n() const {
    return n;
}

size_t fusion_ngram_mod::get_used() const {
    return used;
}

size_t fusion_ngram_mod::size() const {
    return entries.size();
}

size_t fusion_ngram_mod::size_bytes() const {
    return entries.size() * sizeof(entries[0]);
}
