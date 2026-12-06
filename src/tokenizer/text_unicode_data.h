// text_unicode_data.h - generated Unicode tables (detail namespace).
// Change notice: ported from the pinned reference implementation (4f96610e):
// generated table declarations moved into quant::text::detail, identifiers
// renamed, no algorithm change. Unicode 16.0.0 normalization tables are
// verified by the ported normalization tests; general-category flag and
// case-mapping tables are presumed correct as generated (not independently
// re-derived here).
#pragma once
#include <cstdint>
#include <initializer_list>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace quant::text::detail {


struct RangeNfd {
    uint32_t first;
    uint32_t last;
    uint32_t nfd;
};

extern const std::unordered_map<uint32_t, uint8_t> combining_class;
extern const std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> decomposition;
extern const std::unordered_map<uint64_t, uint32_t> composition;

static const uint32_t kMaxCodepoints = 0x110000;

extern const std::initializer_list<std::pair<uint32_t, uint16_t>> ranges_flags;
extern const std::unordered_set<uint32_t> set_whitespace;
extern const std::initializer_list<std::pair<uint32_t, uint32_t>> map_lowercase;
extern const std::initializer_list<std::pair<uint32_t, uint32_t>> map_uppercase;
extern const std::initializer_list<RangeNfd> ranges_nfd;
} // namespace quant::text::detail
