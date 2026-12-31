#pragma once
#include <cstdint>
#include <limits>
#include <cstddef>
#include <string>
#include <vector>
#include <functional>
#include <stdexcept>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <cassert>
namespace quant {
enum class Activation : uint8_t { None, ReLU, GELU, SiLU, SwiGLU, GeGLU };
enum class RoPEScalingMode : uint8_t { None, Linear, NTK, YARN };
// ============================================================
// Format enum - Fusion canonical quantization formats (Operation Clean).
//
// Contract (docs/operation-clean/LADDER.md; K-shift wave D-34..D-41):
// 138 live formats, every name == nominal == wire BPW, every wire BPW on the
// .0 / .25 / .50 / .75 grid.
//   base = exact integer BPW | K_L = base + 0.25 | K_M = base + 0.50
//   K_H = base + 0.75 (D-36/D-37)
//   Q_1 = binary at exact 1.00 (G-1)
//   Q_1_K_M = PURE TERNARY at exact 1.50 - ternary's only home (G-2)
//   GRP base is rewired DOWN to its exact integer BPW (G-5: the layout
//   comes down to the name, never the name up to the wire)
//   MX formats are QUARANTINED (below industrial parity, D-13)
//
// 36 ids are RETIRED: they stay addressable (ids are stored raw in
// .quant files with no version tag) but are not valid formats - writers
// never emit them, readers remap or reject (include/quant/format_compat.h).
// The 98 legacy spellings (Q1, QG2, Q1_5, QG_MX_*, ...) are REMOVED:
// canonical names only.
// ============================================================
// K-shift ladder (T-KS1): 138 live formats on the .00/.25/.50/.75 grid.
// 54 renames keep ids and wire; old spellings are non-parseable
// formerly-known-as aliases (D-36). New formats are LOCKED (D-35).
enum class Format : uint8_t {
    Q_1              = 0,   // 1.00
    Q_2              = 1,   // 2.00
    Q_3              = 2,   // 3.00
    Q_4              = 3,   // 4.00
    Q_6              = 4,   // 6.00
    Q_8              = 5,   // 8.00
    Q_12             = 6,   // 12.00
    Q_16             = 7,   // 16.00
    Q_24             = 8,   // 24.00
    Q_32             = 9,   // 32.00
    // --- retired/reserved ids gap ---
    Q_1_K_L          = 11,   // 1.25
    Q_1_K_M          = 12,   // 1.50
    // --- retired/reserved ids gap ---
    Q_2_K_L          = 14,   // 2.25
    Q_2_K_M          = 15,   // 2.50
    // --- retired/reserved ids gap ---
    Q_3_K_L          = 17,   // 3.25
    Q_3_K_M          = 18,   // 3.50
    // --- retired/reserved ids gap ---
    Q_4_K_L          = 20,   // 4.25
    Q_4_K_M          = 21,   // 4.50
    // --- retired/reserved ids gap ---
    Q_6_K_L          = 23,   // 6.25
    Q_6_K_M          = 24,   // 6.50
    // --- retired/reserved ids gap ---
    Q_8_K_L          = 26,   // 8.25
    Q_8_K_M          = 27,   // 8.50
    // --- retired/reserved ids gap ---
    Q_12_K_L         = 29,   // 12.25
    Q_12_K_M         = 30,   // 12.50
    // --- retired/reserved ids gap ---
    Q_16_K_L         = 32,   // 16.25
    Q_16_K_M         = 33,   // 16.50
    // --- retired/reserved ids gap ---
    Q_24_K_L         = 35,   // 24.25
    Q_24_K_M         = 36,   // 24.50
    Q_G_1            = 37,   // 1.00
    Q_G_2            = 38,   // 2.00
    Q_G_3            = 39,   // 3.00
    Q_G_4            = 40,   // 4.00
    Q_G_6            = 41,   // 6.00
    Q_G_8            = 42,   // 8.00
    Q_G_12           = 43,   // 12.00
    Q_G_16           = 44,   // 16.00
    Q_G_24           = 45,   // 24.00
    // --- retired/reserved ids gap ---
    Q_G_1_K_L        = 47,   // 1.25
    Q_G_1_K_M        = 48,   // 1.50
    // --- retired/reserved ids gap ---
    Q_G_2_K_L        = 50,   // 2.25
    Q_G_2_K_M        = 51,   // 2.50
    // --- retired/reserved ids gap ---
    Q_G_3_K_L        = 53,   // 3.25
    Q_G_3_K_M        = 54,   // 3.50
    // --- retired/reserved ids gap ---
    Q_G_4_K_L        = 56,   // 4.25
    Q_G_4_K_M        = 57,   // 4.50
    // --- retired/reserved ids gap ---
    Q_G_6_K_L        = 59,   // 6.25
    Q_G_6_K_M        = 60,   // 6.50
    // --- retired/reserved ids gap ---
    Q_G_8_K_L        = 62,   // 8.25
    Q_G_8_K_M        = 63,   // 8.50
    // --- retired/reserved ids gap ---
    Q_G_12_K_L       = 65,   // 12.25
    Q_G_12_K_M       = 66,   // 12.50
    // --- retired/reserved ids gap ---
    Q_G_16_K_L       = 68,   // 16.25
    Q_G_16_K_M       = 69,   // 16.50
    // --- retired/reserved ids gap ---
    Q_G_24_K_L       = 71,   // 24.25
    Q_G_24_K_M       = 72,   // 24.50
    Q_1_K_H          = 73,   // 1.75  LOCKED
    Q_2_K_H          = 74,   // 2.75  LOCKED
    Q_3_K_H          = 75,   // 3.75  LOCKED
    Q_4_K_H          = 76,   // 4.75  LOCKED
    Q_6_K_H          = 77,   // 6.75  LOCKED
    Q_8_K_H          = 78,   // 8.75  LOCKED
    Q_12_K_H         = 79,   // 12.75  LOCKED
    Q_16_K_H         = 80,   // 16.75  LOCKED
    Q_24_K_H         = 81,   // 24.75  LOCKED
    Q_G_1_K_H        = 82,   // 1.75  LOCKED
    Q_G_2_K_H        = 83,   // 2.75  LOCKED
    Q_G_3_K_H        = 84,   // 3.75  LOCKED
    Q_G_4_K_H        = 85,   // 4.75  LOCKED
    Q_G_6_K_H        = 86,   // 6.75  LOCKED
    Q_G_8_K_H        = 87,   // 8.75  LOCKED
    Q_G_12_K_H       = 88,   // 12.75  LOCKED
    Q_G_16_K_H       = 89,   // 16.75  LOCKED
    Q_G_24_K_H       = 90,   // 24.75  LOCKED
    Q_MX_3_K_M       = 91,   // 3.50  LOCKED
    Q_MX_4_K_M       = 92,   // 4.50  LOCKED
    Q_MX_6_K_M       = 93,   // 6.50  LOCKED
    Q_MX_8_K_M       = 94,   // 8.50  LOCKED
    Q_MX_12_K_M      = 95,   // 12.50  LOCKED
    Q_MX_16_K_M      = 96,   // 16.50  LOCKED
    Q_MX_24_K_M      = 97,   // 24.50  LOCKED
    Q_G_MX_3_K_M     = 98,   // 3.50  LOCKED
    Q_G_MX_4_K_M     = 99,   // 4.50  LOCKED
    Q_G_MX_6_K_M     = 100,   // 6.50  LOCKED
    Q_G_MX_8_K_M     = 101,   // 8.50  LOCKED
    Q_G_MX_12_K_M    = 102,   // 12.50  LOCKED
    Q_G_MX_16_K_M    = 103,   // 16.50  LOCKED
    Q_G_MX_24_K_M    = 104,   // 24.50  LOCKED
    Q_5              = 105,   // 5.00  LOCKED
    Q_5_K_L          = 106,   // 5.25  LOCKED
    Q_5_K_M          = 107,   // 5.50  LOCKED
    Q_5_K_H          = 108,   // 5.75  LOCKED
    Q_G_5            = 109,   // 5.00  LOCKED
    Q_G_5_K_L        = 110,   // 5.25  LOCKED
    Q_MX_3_0         = 111,   // 3.00  LOCKED
    Q_MX_4_0         = 112,   // 4.00  LOCKED
    Q_MX_6_0         = 113,   // 6.00  LOCKED
    Q_MX_8_0         = 114,   // 8.00  LOCKED
    Q_MX_12_0        = 115,   // 12.00  LOCKED
    Q_MX_16_0        = 116,   // 16.00  LOCKED
    Q_MX_24_0        = 117,   // 24.00  LOCKED
    Q_MX_3_K_L       = 118,   // 3.25  LOCKED
    Q_MX_4_K_L       = 119,   // 4.25  LOCKED
    Q_MX_6_K_L       = 120,   // 6.25  LOCKED
    Q_MX_8_K_L       = 121,   // 8.25  LOCKED
    Q_MX_12_K_L      = 122,   // 12.25  LOCKED
    Q_MX_16_K_L      = 123,   // 16.25  LOCKED
    Q_MX_24_K_L      = 124,   // 24.25  LOCKED
    Q_MX_3_K_H       = 125,   // 3.75  LOCKED
    Q_MX_4_K_H       = 126,   // 4.75  LOCKED
    Q_MX_6_K_H       = 127,   // 6.75  LOCKED
    Q_MX_8_K_H       = 128,   // 8.75  LOCKED
    Q_MX_12_K_H      = 129,   // 12.75  LOCKED
    Q_MX_16_K_H      = 130,   // 16.75  LOCKED
    Q_MX_24_K_H      = 131,   // 24.75  LOCKED
    Q_G_MX_3_0       = 132,   // 3.00  LOCKED
    Q_G_MX_4_0       = 133,   // 4.00  LOCKED
    Q_G_MX_6_0       = 134,   // 6.00  LOCKED
    Q_G_MX_8_0       = 135,   // 8.00  LOCKED
    Q_G_MX_12_0      = 136,   // 12.00  LOCKED
    Q_G_MX_16_0      = 137,   // 16.00  LOCKED
    Q_G_MX_24_0      = 138,   // 24.00  LOCKED
    Q_G_MX_3_K_L     = 139,   // 3.25  LOCKED
    Q_G_MX_4_K_L     = 140,   // 4.25  LOCKED
    Q_G_MX_6_K_L     = 141,   // 6.25  LOCKED
    Q_G_MX_8_K_L     = 142,   // 8.25  LOCKED
    Q_G_MX_12_K_L    = 143,   // 12.25  LOCKED
    Q_G_MX_16_K_L    = 144,   // 16.25  LOCKED
    Q_G_MX_24_K_L    = 145,   // 24.25  LOCKED
    Q_G_MX_3_K_H     = 146,   // 3.75  LOCKED
    Q_G_MX_4_K_H     = 147,   // 4.75  LOCKED
    Q_G_MX_6_K_H     = 148,   // 6.75  LOCKED
    Q_G_MX_8_K_H     = 149,   // 8.75  LOCKED
    Q_G_MX_12_K_H    = 150,   // 12.75  LOCKED
    Q_G_MX_16_K_H    = 151,   // 16.75  LOCKED
    Q_G_MX_24_K_H    = 152,   // 24.75  LOCKED
    Q_MX_1_K_H       = 153,   // 1.75  LOCKED
    // --- retired/reserved ids gap ---
    Q_F8_E4M3        = 173,   // 8.00  LOCKED
    Q_F8_E5M2        = 174,   // 8.00  LOCKED
    // --- D-59 completion (2026-12-10): ids appended after 174, no renumber.
    // MX base-1 completion + MX base-2 full family (plain + GRP). 1.00/1.25
    // at base-1 are provably uniform (zero metadata bits at 1.00 BPW); the
    // rest are group-map quad mixes (see block_codec.cpp fusion_group_mix).
    Q_MX_1_0         = 175,   // 1.00 (uniform by proof)
    Q_MX_1_K_L       = 176,   // 1.25 (uniform by proof)
    Q_MX_1_K_M       = 177,   // 1.50 (group-map mix)
    Q_G_MX_1_0       = 178,   // 1.00 (uniform by proof)
    Q_G_MX_1_K_L     = 179,   // 1.25 (uniform by proof)
    Q_G_MX_1_K_M     = 180,   // 1.50 (group-map mix)
    Q_G_MX_1_K_H     = 181,   // 1.75 (group-map mix)
    Q_MX_2_0         = 182,   // 2.00 (group-map mix)
    Q_MX_2_K_L       = 183,   // 2.25 (group-map mix)
    Q_MX_2_K_M       = 184,   // 2.50 (group-map mix)
    Q_MX_2_K_H       = 185,   // 2.75 (group-map mix)
    Q_G_MX_2_0       = 186,   // 2.00 (group-map mix)
    Q_G_MX_2_K_L     = 187,   // 2.25 (group-map mix)
    Q_G_MX_2_K_M     = 188,   // 2.50 (group-map mix)
    Q_G_MX_2_K_H     = 189,   // 2.75 (group-map mix)
    // --- D-66 sparse sub-1BPW member (2026-12-11): ids appended after 189.
    // Q_SPIRE_075 (0.75 BPW): 16-group zero-map (1 bit/group) + per-16w
    // RMS scale (FP16, slot-funded) + 1 sign bit per kept weight. Exists so
    // fusion-imatrix has a member CHEAPER than Q_1: at target 1.00 BPW the
    // allocator can now spend ~0.25 BPW of downgrade savings on real
    // upgrades (Q_2/Q_3) instead of collapsing every block to uniform Q_1.
    Q_SPIRE_075      = 190,   // 0.75 (group-sparse sign)
    // --- D-68 deeper sparse members (2026-12-11, operator order): same
    // spire wire at lower claimed BPW (0.50 / 0.25). The claimed BPW only
    // changes how many groups the encoder keeps under the budget guard;
    // the wire layout is identical, so decode is rate-agnostic. Exists so
    // the allocator can spend LESS on near-irrelevant groups and more on
    // the sensitive ones (0.001-class members are the same idea at the
    // limit: keep almost nothing).
    Q_SPIRE_050      = 191,   // 0.50 (group-sparse sign, deeper)
    Q_SPIRE_025      = 192,   // 0.25 (group-sparse sign, deepest)
};

// FORMAT_ID_SLOTS: size of the raw id address space - never shrinks.
// FORMAT_COUNT: number of LIVE formats (the ladder). D-59: 138 -> 153
// (ids 175-189 appended after 174; no renumbering; slots 180 -> 195).
constexpr int FORMAT_ID_SLOTS = 195;
constexpr int FORMAT_COUNT    = 156;  // D-68: +Q_SPIRE_050/025 (was 154 D-66, was 153 D-59)

// Validity table - the single truth for "is this a live format". Replaces
// every id-range predicate and every `wire_fmt < FORMAT_COUNT` clamp site.
constexpr bool kFormatValid[FORMAT_ID_SLOTS] = {
    true, true, true, true, true, true, true, true, true, true,
    false, true, true, false, true, true, false, true, true, false,
    true, true, false, true, true, false, true, true, false, true,
    true, false, true, true, false, true, true, true, true, true,
    true, true, true, true, true, true, false, true, true, false,
    true, true, false, true, true, false, true, true, false, true,
    true, false, true, true, false, true, true, false, true, true,
    false, true, true, true, true, true, true, true, true, true,
    true, true, true, true, true, true, true, true, true, true,
    true, true, true, true, true, true, true, true, true, true,
    true, true, true, true, true, true, true, true, true, true,
    true, true, true, true, true, true, true, true, true, true,
    true, true, true, true, true, true, true, true, true, true,
    true, true, true, true, true, true, true, true, true, true,
    true, true, true, true, true, true, true, true, true, true,
    true, true, true, true, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false,
    false, false, false, true, true, true, true, true, true, true,
    true, true, true, true, true, true, true, true, true, true,
    true, true, true, false, false,
};
inline bool format_is_valid(Format f) {
    const int v = (int)f;
    return v >= 0 && v < FORMAT_ID_SLOTS && kFormatValid[v];
}

// FUSION naming layer (R-3, 2026-12-11; ruling FUSION-FORMATS-2026-12-09):
// the MX family is named FUSION because more than one format is mixed
// inside it. Naming layer ONLY: ids and wire layouts are unchanged
// (ids are raw bytes in .quant with no version tag). format_name()
// returns the canonical MX spelling (wire truth, unchanged — every
// existing test/file keeps working); format_fusion_name() returns the
// FUSION display name; format_name_is_fusion_alias() accepts the MX
// spelling as a formerly-known-as alias for FUSION names in parsers.
inline const char* format_name(Format f) {
    switch (f) {
        case Format::Q_1: return "Q_1";
        case Format::Q_2: return "Q_2";
        case Format::Q_3: return "Q_3";
        case Format::Q_4: return "Q_4";
        case Format::Q_6: return "Q_6";
        case Format::Q_8: return "Q_8";
        case Format::Q_12: return "Q_12";
        case Format::Q_16: return "Q_16";
        case Format::Q_24: return "Q_24";
        case Format::Q_32: return "Q_32";
        case Format::Q_1_K_L: return "Q_1_K_L";
        case Format::Q_1_K_M: return "Q_1_K_M";
        case Format::Q_2_K_L: return "Q_2_K_L";
        case Format::Q_2_K_M: return "Q_2_K_M";
        case Format::Q_3_K_L: return "Q_3_K_L";
        case Format::Q_3_K_M: return "Q_3_K_M";
        case Format::Q_4_K_L: return "Q_4_K_L";
        case Format::Q_4_K_M: return "Q_4_K_M";
        case Format::Q_6_K_L: return "Q_6_K_L";
        case Format::Q_6_K_M: return "Q_6_K_M";
        case Format::Q_8_K_L: return "Q_8_K_L";
        case Format::Q_8_K_M: return "Q_8_K_M";
        case Format::Q_12_K_L: return "Q_12_K_L";
        case Format::Q_12_K_M: return "Q_12_K_M";
        case Format::Q_16_K_L: return "Q_16_K_L";
        case Format::Q_16_K_M: return "Q_16_K_M";
        case Format::Q_24_K_L: return "Q_24_K_L";
        case Format::Q_24_K_M: return "Q_24_K_M";
        case Format::Q_G_1: return "Q_G_1";
        case Format::Q_G_2: return "Q_G_2";
        case Format::Q_G_3: return "Q_G_3";
        case Format::Q_G_4: return "Q_G_4";
        case Format::Q_G_6: return "Q_G_6";
        case Format::Q_G_8: return "Q_G_8";
        case Format::Q_G_12: return "Q_G_12";
        case Format::Q_G_16: return "Q_G_16";
        case Format::Q_G_24: return "Q_G_24";
        case Format::Q_G_1_K_L: return "Q_G_1_K_L";
        case Format::Q_G_1_K_M: return "Q_G_1_K_M";
        case Format::Q_G_2_K_L: return "Q_G_2_K_L";
        case Format::Q_G_2_K_M: return "Q_G_2_K_M";
        case Format::Q_G_3_K_L: return "Q_G_3_K_L";
        case Format::Q_G_3_K_M: return "Q_G_3_K_M";
        case Format::Q_G_4_K_L: return "Q_G_4_K_L";
        case Format::Q_G_4_K_M: return "Q_G_4_K_M";
        case Format::Q_G_6_K_L: return "Q_G_6_K_L";
        case Format::Q_G_6_K_M: return "Q_G_6_K_M";
        case Format::Q_G_8_K_L: return "Q_G_8_K_L";
        case Format::Q_G_8_K_M: return "Q_G_8_K_M";
        case Format::Q_G_12_K_L: return "Q_G_12_K_L";
        case Format::Q_G_12_K_M: return "Q_G_12_K_M";
        case Format::Q_G_16_K_L: return "Q_G_16_K_L";
        case Format::Q_G_16_K_M: return "Q_G_16_K_M";
        case Format::Q_G_24_K_L: return "Q_G_24_K_L";
        case Format::Q_G_24_K_M: return "Q_G_24_K_M";
        case Format::Q_1_K_H: return "Q_1_K_H";
        case Format::Q_2_K_H: return "Q_2_K_H";
        case Format::Q_3_K_H: return "Q_3_K_H";
        case Format::Q_4_K_H: return "Q_4_K_H";
        case Format::Q_6_K_H: return "Q_6_K_H";
        case Format::Q_8_K_H: return "Q_8_K_H";
        case Format::Q_12_K_H: return "Q_12_K_H";
        case Format::Q_16_K_H: return "Q_16_K_H";
        case Format::Q_24_K_H: return "Q_24_K_H";
        case Format::Q_G_1_K_H: return "Q_G_1_K_H";
        case Format::Q_G_2_K_H: return "Q_G_2_K_H";
        case Format::Q_G_3_K_H: return "Q_G_3_K_H";
        case Format::Q_G_4_K_H: return "Q_G_4_K_H";
        case Format::Q_G_6_K_H: return "Q_G_6_K_H";
        case Format::Q_G_8_K_H: return "Q_G_8_K_H";
        case Format::Q_G_12_K_H: return "Q_G_12_K_H";
        case Format::Q_G_16_K_H: return "Q_G_16_K_H";
        case Format::Q_G_24_K_H: return "Q_G_24_K_H";
        case Format::Q_MX_3_K_M: return "Q_MX_3_K_M";
        case Format::Q_MX_4_K_M: return "Q_MX_4_K_M";
        case Format::Q_MX_6_K_M: return "Q_MX_6_K_M";
        case Format::Q_MX_8_K_M: return "Q_MX_8_K_M";
        case Format::Q_MX_12_K_M: return "Q_MX_12_K_M";
        case Format::Q_MX_16_K_M: return "Q_MX_16_K_M";
        case Format::Q_MX_24_K_M: return "Q_MX_24_K_M";
        case Format::Q_G_MX_3_K_M: return "Q_G_MX_3_K_M";
        case Format::Q_G_MX_4_K_M: return "Q_G_MX_4_K_M";
        case Format::Q_G_MX_6_K_M: return "Q_G_MX_6_K_M";
        case Format::Q_G_MX_8_K_M: return "Q_G_MX_8_K_M";
        case Format::Q_G_MX_12_K_M: return "Q_G_MX_12_K_M";
        case Format::Q_G_MX_16_K_M: return "Q_G_MX_16_K_M";
        case Format::Q_G_MX_24_K_M: return "Q_G_MX_24_K_M";
        case Format::Q_5: return "Q_5";
        case Format::Q_5_K_L: return "Q_5_K_L";
        case Format::Q_5_K_M: return "Q_5_K_M";
        case Format::Q_5_K_H: return "Q_5_K_H";
        case Format::Q_G_5: return "Q_G_5";
        case Format::Q_G_5_K_L: return "Q_G_5_K_L";
        case Format::Q_MX_3_0: return "Q_MX_3_0";
        case Format::Q_MX_4_0: return "Q_MX_4_0";
        case Format::Q_MX_6_0: return "Q_MX_6_0";
        case Format::Q_MX_8_0: return "Q_MX_8_0";
        case Format::Q_MX_12_0: return "Q_MX_12_0";
        case Format::Q_MX_16_0: return "Q_MX_16_0";
        case Format::Q_MX_24_0: return "Q_MX_24_0";
        case Format::Q_MX_3_K_L: return "Q_MX_3_K_L";
        case Format::Q_MX_4_K_L: return "Q_MX_4_K_L";
        case Format::Q_MX_6_K_L: return "Q_MX_6_K_L";
        case Format::Q_MX_8_K_L: return "Q_MX_8_K_L";
        case Format::Q_MX_12_K_L: return "Q_MX_12_K_L";
        case Format::Q_MX_16_K_L: return "Q_MX_16_K_L";
        case Format::Q_MX_24_K_L: return "Q_MX_24_K_L";
        case Format::Q_MX_3_K_H: return "Q_MX_3_K_H";
        case Format::Q_MX_4_K_H: return "Q_MX_4_K_H";
        case Format::Q_MX_6_K_H: return "Q_MX_6_K_H";
        case Format::Q_MX_8_K_H: return "Q_MX_8_K_H";
        case Format::Q_MX_12_K_H: return "Q_MX_12_K_H";
        case Format::Q_MX_16_K_H: return "Q_MX_16_K_H";
        case Format::Q_MX_24_K_H: return "Q_MX_24_K_H";
        case Format::Q_G_MX_3_0: return "Q_G_MX_3_0";
        case Format::Q_G_MX_4_0: return "Q_G_MX_4_0";
        case Format::Q_G_MX_6_0: return "Q_G_MX_6_0";
        case Format::Q_G_MX_8_0: return "Q_G_MX_8_0";
        case Format::Q_G_MX_12_0: return "Q_G_MX_12_0";
        case Format::Q_G_MX_16_0: return "Q_G_MX_16_0";
        case Format::Q_G_MX_24_0: return "Q_G_MX_24_0";
        case Format::Q_G_MX_3_K_L: return "Q_G_MX_3_K_L";
        case Format::Q_G_MX_4_K_L: return "Q_G_MX_4_K_L";
        case Format::Q_G_MX_6_K_L: return "Q_G_MX_6_K_L";
        case Format::Q_G_MX_8_K_L: return "Q_G_MX_8_K_L";
        case Format::Q_G_MX_12_K_L: return "Q_G_MX_12_K_L";
        case Format::Q_G_MX_16_K_L: return "Q_G_MX_16_K_L";
        case Format::Q_G_MX_24_K_L: return "Q_G_MX_24_K_L";
        case Format::Q_G_MX_3_K_H: return "Q_G_MX_3_K_H";
        case Format::Q_G_MX_4_K_H: return "Q_G_MX_4_K_H";
        case Format::Q_G_MX_6_K_H: return "Q_G_MX_6_K_H";
        case Format::Q_G_MX_8_K_H: return "Q_G_MX_8_K_H";
        case Format::Q_G_MX_12_K_H: return "Q_G_MX_12_K_H";
        case Format::Q_G_MX_16_K_H: return "Q_G_MX_16_K_H";
        case Format::Q_G_MX_24_K_H: return "Q_G_MX_24_K_H";
        case Format::Q_MX_1_K_H: return "Q_MX_1_K_H";
        case Format::Q_F8_E4M3: return "Q_F8_E4M3";
        case Format::Q_F8_E5M2: return "Q_F8_E5M2";
        case Format::Q_MX_1_0: return "Q_MX_1_0";
        case Format::Q_MX_1_K_L: return "Q_MX_1_K_L";
        case Format::Q_MX_1_K_M: return "Q_MX_1_K_M";
        case Format::Q_G_MX_1_0: return "Q_G_MX_1_0";
        case Format::Q_G_MX_1_K_L: return "Q_G_MX_1_K_L";
        case Format::Q_G_MX_1_K_M: return "Q_G_MX_1_K_M";
        case Format::Q_G_MX_1_K_H: return "Q_G_MX_1_K_H";
        case Format::Q_MX_2_0: return "Q_MX_2_0";
        case Format::Q_MX_2_K_L: return "Q_MX_2_K_L";
        case Format::Q_MX_2_K_M: return "Q_MX_2_K_M";
        case Format::Q_MX_2_K_H: return "Q_MX_2_K_H";
        case Format::Q_G_MX_2_0: return "Q_G_MX_2_0";
        case Format::Q_G_MX_2_K_L: return "Q_G_MX_2_K_L";
        case Format::Q_G_MX_2_K_M: return "Q_G_MX_2_K_M";
        case Format::Q_G_MX_2_K_H: return "Q_G_MX_2_K_H";
        case Format::Q_SPIRE_075: return "Q_SPIRE_075";
        case Format::Q_SPIRE_050: return "Q_SPIRE_050";
        case Format::Q_SPIRE_025: return "Q_SPIRE_025";
        default: return nullptr;
    }
}

// FUSION display name (R-3): identical to format_name() except the MX
// family reads FUSION. Returns nullptr for retired/unknown ids (same
// contract as format_name). Wire truth unchanged.
inline const char* format_fusion_name(Format f) {
    const char* n = format_name(f);
    if (!n) return nullptr;
    // Strip "Q_" prefix, replace "_MX_" with "_FUSION_".
    static thread_local char buf[64];
    const char* mx = std::strstr(n, "_MX_");
    if (!mx) return n;
    const size_t pre = (size_t)(mx - n);  // e.g. "Q" or "Q_G"
    std::snprintf(buf, sizeof(buf), "%.*s_FUSION_%s", (int)pre, n, mx + 4);
    return buf;
}
inline bool format_is_fusion_family(Format f) {
    const char* n = format_name(f);
    return n && std::strstr(n, "_MX_") != nullptr;
}

// format_bpw = WIRE truth (G-5: the name says X => the wire costs exactly
// X). Retired ids report 0: they are not selectable, encodable or writable.
inline float format_bpw(Format f) {
    switch (f) {
        case Format::Q_1: return 1.00f;
        case Format::Q_2: return 2.00f;
        case Format::Q_3: return 3.00f;
        case Format::Q_4: return 4.00f;
        case Format::Q_6: return 6.00f;
        case Format::Q_8: return 8.00f;
        case Format::Q_12: return 12.00f;
        case Format::Q_16: return 16.00f;
        case Format::Q_24: return 24.00f;
        case Format::Q_32: return 32.00f;
        case Format::Q_1_K_L: return 1.25f;
        case Format::Q_1_K_M: return 1.50f;
        case Format::Q_2_K_L: return 2.25f;
        case Format::Q_2_K_M: return 2.50f;
        case Format::Q_3_K_L: return 3.25f;
        case Format::Q_3_K_M: return 3.50f;
        case Format::Q_4_K_L: return 4.25f;
        case Format::Q_4_K_M: return 4.50f;
        case Format::Q_6_K_L: return 6.25f;
        case Format::Q_6_K_M: return 6.50f;
        case Format::Q_8_K_L: return 8.25f;
        case Format::Q_8_K_M: return 8.50f;
        case Format::Q_12_K_L: return 12.25f;
        case Format::Q_12_K_M: return 12.50f;
        case Format::Q_16_K_L: return 16.25f;
        case Format::Q_16_K_M: return 16.50f;
        case Format::Q_24_K_L: return 24.25f;
        case Format::Q_24_K_M: return 24.50f;
        case Format::Q_G_1: return 1.00f;
        case Format::Q_G_2: return 2.00f;
        case Format::Q_G_3: return 3.00f;
        case Format::Q_G_4: return 4.00f;
        case Format::Q_G_6: return 6.00f;
        case Format::Q_G_8: return 8.00f;
        case Format::Q_G_12: return 12.00f;
        case Format::Q_G_16: return 16.00f;
        case Format::Q_G_24: return 24.00f;
        case Format::Q_G_1_K_L: return 1.25f;
        case Format::Q_G_1_K_M: return 1.50f;
        case Format::Q_G_2_K_L: return 2.25f;
        case Format::Q_G_2_K_M: return 2.50f;
        case Format::Q_G_3_K_L: return 3.25f;
        case Format::Q_G_3_K_M: return 3.50f;
        case Format::Q_G_4_K_L: return 4.25f;
        case Format::Q_G_4_K_M: return 4.50f;
        case Format::Q_G_6_K_L: return 6.25f;
        case Format::Q_G_6_K_M: return 6.50f;
        case Format::Q_G_8_K_L: return 8.25f;
        case Format::Q_G_8_K_M: return 8.50f;
        case Format::Q_G_12_K_L: return 12.25f;
        case Format::Q_G_12_K_M: return 12.50f;
        case Format::Q_G_16_K_L: return 16.25f;
        case Format::Q_G_16_K_M: return 16.50f;
        case Format::Q_G_24_K_L: return 24.25f;
        case Format::Q_G_24_K_M: return 24.50f;
        case Format::Q_1_K_H: return 1.75f;
        case Format::Q_2_K_H: return 2.75f;
        case Format::Q_3_K_H: return 3.75f;
        case Format::Q_4_K_H: return 4.75f;
        case Format::Q_6_K_H: return 6.75f;
        case Format::Q_8_K_H: return 8.75f;
        case Format::Q_12_K_H: return 12.75f;
        case Format::Q_16_K_H: return 16.75f;
        case Format::Q_24_K_H: return 24.75f;
        case Format::Q_G_1_K_H: return 1.75f;
        case Format::Q_G_2_K_H: return 2.75f;
        case Format::Q_G_3_K_H: return 3.75f;
        case Format::Q_G_4_K_H: return 4.75f;
        case Format::Q_G_6_K_H: return 6.75f;
        case Format::Q_G_8_K_H: return 8.75f;
        case Format::Q_G_12_K_H: return 12.75f;
        case Format::Q_G_16_K_H: return 16.75f;
        case Format::Q_G_24_K_H: return 24.75f;
        case Format::Q_MX_3_K_M: return 3.50f;
        case Format::Q_MX_4_K_M: return 4.50f;
        case Format::Q_MX_6_K_M: return 6.50f;
        case Format::Q_MX_8_K_M: return 8.50f;
        case Format::Q_MX_12_K_M: return 12.50f;
        case Format::Q_MX_16_K_M: return 16.50f;
        case Format::Q_MX_24_K_M: return 24.50f;
        case Format::Q_G_MX_3_K_M: return 3.50f;
        case Format::Q_G_MX_4_K_M: return 4.50f;
        case Format::Q_G_MX_6_K_M: return 6.50f;
        case Format::Q_G_MX_8_K_M: return 8.50f;
        case Format::Q_G_MX_12_K_M: return 12.50f;
        case Format::Q_G_MX_16_K_M: return 16.50f;
        case Format::Q_G_MX_24_K_M: return 24.50f;
        case Format::Q_5: return 5.00f;
        case Format::Q_5_K_L: return 5.25f;
        case Format::Q_5_K_M: return 5.50f;
        case Format::Q_5_K_H: return 5.75f;
        case Format::Q_G_5: return 5.00f;
        case Format::Q_G_5_K_L: return 5.25f;
        case Format::Q_MX_3_0: return 3.00f;
        case Format::Q_MX_4_0: return 4.00f;
        case Format::Q_MX_6_0: return 6.00f;
        case Format::Q_MX_8_0: return 8.00f;
        case Format::Q_MX_12_0: return 12.00f;
        case Format::Q_MX_16_0: return 16.00f;
        case Format::Q_MX_24_0: return 24.00f;
        case Format::Q_MX_3_K_L: return 3.25f;
        case Format::Q_MX_4_K_L: return 4.25f;
        case Format::Q_MX_6_K_L: return 6.25f;
        case Format::Q_MX_8_K_L: return 8.25f;
        case Format::Q_MX_12_K_L: return 12.25f;
        case Format::Q_MX_16_K_L: return 16.25f;
        case Format::Q_MX_24_K_L: return 24.25f;
        case Format::Q_MX_3_K_H: return 3.75f;
        case Format::Q_MX_4_K_H: return 4.75f;
        case Format::Q_MX_6_K_H: return 6.75f;
        case Format::Q_MX_8_K_H: return 8.75f;
        case Format::Q_MX_12_K_H: return 12.75f;
        case Format::Q_MX_16_K_H: return 16.75f;
        case Format::Q_MX_24_K_H: return 24.75f;
        case Format::Q_G_MX_3_0: return 3.00f;
        case Format::Q_G_MX_4_0: return 4.00f;
        case Format::Q_G_MX_6_0: return 6.00f;
        case Format::Q_G_MX_8_0: return 8.00f;
        case Format::Q_G_MX_12_0: return 12.00f;
        case Format::Q_G_MX_16_0: return 16.00f;
        case Format::Q_G_MX_24_0: return 24.00f;
        case Format::Q_G_MX_3_K_L: return 3.25f;
        case Format::Q_G_MX_4_K_L: return 4.25f;
        case Format::Q_G_MX_6_K_L: return 6.25f;
        case Format::Q_G_MX_8_K_L: return 8.25f;
        case Format::Q_G_MX_12_K_L: return 12.25f;
        case Format::Q_G_MX_16_K_L: return 16.25f;
        case Format::Q_G_MX_24_K_L: return 24.25f;
        case Format::Q_G_MX_3_K_H: return 3.75f;
        case Format::Q_G_MX_4_K_H: return 4.75f;
        case Format::Q_G_MX_6_K_H: return 6.75f;
        case Format::Q_G_MX_8_K_H: return 8.75f;
        case Format::Q_G_MX_12_K_H: return 12.75f;
        case Format::Q_G_MX_16_K_H: return 16.75f;
        case Format::Q_G_MX_24_K_H: return 24.75f;
        case Format::Q_MX_1_K_H: return 1.75f;
        case Format::Q_F8_E4M3: return 8.00f;
        case Format::Q_F8_E5M2: return 8.00f;
        case Format::Q_MX_1_0: return 1.00f;
        case Format::Q_MX_1_K_L: return 1.25f;
        case Format::Q_MX_1_K_M: return 1.50f;
        case Format::Q_G_MX_1_0: return 1.00f;
        case Format::Q_G_MX_1_K_L: return 1.25f;
        case Format::Q_G_MX_1_K_M: return 1.50f;
        case Format::Q_G_MX_1_K_H: return 1.75f;
        case Format::Q_MX_2_0: return 2.00f;
        case Format::Q_MX_2_K_L: return 2.25f;
        case Format::Q_MX_2_K_M: return 2.50f;
        case Format::Q_MX_2_K_H: return 2.75f;
        case Format::Q_G_MX_2_0: return 2.00f;
        case Format::Q_G_MX_2_K_L: return 2.25f;
        case Format::Q_G_MX_2_K_M: return 2.50f;
        case Format::Q_G_MX_2_K_H: return 2.75f;
        case Format::Q_SPIRE_075: return 0.75f;
        case Format::Q_SPIRE_050: return 0.50f;
        case Format::Q_SPIRE_025: return 0.25f;
        default: return 0.0f;
    }
}
// D-13 quarantine: the 14 MX (4-tier mix) formats are kept and their wire /
// persistence contracts still hold, but they are NOT eligible for a dominance
// or quality claim: their 2-iteration-LS tier allocator measures -21..-37 dB
// against industrial references at the same BPW. They are marked here (single
// truth), carried through the registry, and excluded from the dominance
// tables; an adaptive rework of the allocator is a separate, later effort.
//
// This is the ONLY place the quarantine set is defined.
// Gate-Lift (D-35): LOCKED = valid id, writer-refuse, registry-skip until the
// format's implementation wave lands (T-KS3/T-KS4). LOCKED set: the new K_H
// tiers (73-90), the renamed MX family (91-104), ExoSpan base-5 (105-110),
// the MX full grid (111-152), Q_MX_1_K_H (153) and Q_F8_* (173-174).
inline bool format_is_quarantined(Format f) {
    const int v = (int)f;
    if (!format_is_valid(f)) return false;
    // test_mx_quarantine contract: EXACTLY the 14 MX ids are quarantined;
    // non-MX ids (incl. new K-shift K_H/Locked, FP8, etc.) are NOT
    // "MX quarantined" by this predicate. (D-35 LOCKED/writer-refuse is a
    // separate concern; format_is_quarantined here == MX-quarantine set.)
    return v >= 91 && v <= 104 && format_is_valid(f);
}

inline float format_nominal_bpw(Format f) { return format_bpw(f); }

// D-35 Gate-Lift LOCKED lifecycle set: valid id + writer-refuse + registry-skip
// in find_closest_single until the format's implementation wave lands
// (T-KS3/T-KS4). LOCKED set per D-35: new K_H tiers (73-90), renamed MX family
// (91-104), ExoSpan base-5 (105-110), MX full grid (111-152), Q_MX_1_K_H (153)
// and Q_F8_* (173-174). LOCKED is independent of `format_is_quarantined`
// (D-13/D-35 separate axes) and does NOT imply codec absence; see
// format_codec_available. NOTE: this is the honest LOCKED set; current
// registry/writer wiring is tracked separately (open D-35 reconciliation).
inline bool format_is_locked(Format f) {
    const int v = (int)f;
    if (!format_is_valid(f)) return false;
    return (v >= 73 && v <= 90) || (v >= 91 && v <= 104) ||
           (v >= 105 && v <= 153) || v == 173 || v == 174 ||
           (v >= 175 && v <= 189);
}

// Is a real quantize_block_all / dequantize_block_all codec wired for this id?
// T-KS3: honest codec now wired for ALL live ids - originals + MX14 + K-shift
// K_H +0.75 (73-90) + Q_5 family (D-34) + Q_F8 E4M3/E5M2 (D-39) +
// Q_MX_1_K_H (D-40 1.75) + K-shift MX full grid (D-38). "Codec available" is a
// SEPARATE axis from format_is_locked (D-35 LOCKED/writer-refuse; find_closest
// _single registry-skip; GATED->LIVE needs T-KS4 benches) and from
// format_is_quarantined (D-13; exactly the 14 MX ids). NOT a dominance claim.
// MX full-grid ids emit honest uniform-K-tier wire at identical claimed BPW;
// TRUE 4-tier mixed-region allocator (D-43/T-KS4) is NOT claimed (see block_codec).
inline bool format_codec_available(Format f) {
    return format_is_valid(f);   // honest wired codec for every live id; LOCKED is separate
}

// The BASE family's uniform quantization bit width — the number of levels the
// base codec uses. A K/GRP tier refines the base payload with a refinement
// region that is NOT a uniform-bit quantizer, so the STE levels stay at the
// base width while the tier's WIRE budget stays at base + 0.25 / + 0.50.
//
// This is the SINGLE ladder truth for "how many bits does this format's base
// quantizer use". It replaces the hand-maintained duplicate that
// src/codec/ste_quantizer.cpp used to carry (which had drifted and silently
// defaulted unknown ids to 8 bits).
//
// Returns 0 for a retired / unknown id — callers must fail loud, never
// substitute a default bit width.
inline int format_base_bits(Format f) {
    const int v = (int)f;
    // Retired / unknown ids are never a base width; fail loud (return 0).
    // Checked first so retired in-range ids (e.g. 13, 49) cannot fall through
    // a family range. (CodeRabbit review, PR #43.)
    if (!format_is_valid(f)) return 0;
    static const int kBase[10]   = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32};
    static const int kFamily[9]  = {1, 2, 3, 4, 6, 8, 12, 16, 24};
    if (v >= 0 && v <= 9) return kBase[v];              // base Q_1 .. Q_32
    if (v >= 11 && v <= 36) return kFamily[(v - 11) / 3];   // plain M/H tiers
    if (v >= 37 && v <= 45) return kFamily[v - 37];     // GRP base
    if (v >= 47 && v <= 72) return kFamily[(v - 47) / 3];   // GRP M/H tiers
    if (v >= 91 && v <= 104) {                          // MX mixes (quarantined)
        static const int kMx[14] = {3, 4, 6, 8, 12, 16, 24,
                                    3, 4, 6, 8, 12, 16, 24};
        return kMx[v - 91];
    }
    // --- K-shift wave (D-34..D-41, T-KS1): new LOCKED ids keep the base-family
    // width; only the WIRE budget grows (+0.25 K_L / +0.50 K_M / +0.75 K_H).
    // Base-width truth follows the format-name base + D-34/D-36/D-38/D-39/D-40
    // conventions. The new codecs themselves are NOT implemented yet (T-KS3+):
    // this extends ladder truth only, never claims codec support. ---
    static const int kK9[9]  = {1, 2, 3, 4, 6, 8, 12, 16, 24};
    static const int kMxB[7] = {3, 4, 6, 8, 12, 16, 24};
    if (v >= 73 && v <= 81) return kK9[v - 73];         // Q_*_K_H base
    if (v >= 82 && v <= 90) return kK9[v - 82];         // Q_G_*_K_H base
    if (v >= 105 && v <= 108) return 5;                 // Q_5 + Q_5_K_L/K_M/K_H (D-34)
    if (v == 109 || v == 110) return 5;                 // Q_G_5 + Q_G_5_K_L (D-34)
    if (v >= 111 && v <= 117) return kMxB[(v - 111) % 7];   // Q_MX_*_0 (D-38)
    if (v >= 118 && v <= 124) return kMxB[(v - 118) % 7];   // Q_MX_*_K_L (D-38)
    if (v >= 125 && v <= 131) return kMxB[(v - 125) % 7];   // Q_MX_*_K_H (D-38)
    if (v >= 132 && v <= 138) return kMxB[(v - 132) % 7];   // Q_G_MX_*_0 (D-38)
    if (v >= 139 && v <= 145) return kMxB[(v - 139) % 7];   // Q_G_MX_*_K_L (D-38)
    if (v >= 146 && v <= 152) return kMxB[(v - 146) % 7];   // Q_G_MX_*_K_H (D-38)
    if (v == 153) return 1;                             // Q_MX_1_K_H (D-40)
    if (v == 173 || v == 174) return 8;                 // Q_F8_E4M3 / Q_F8_E5M2 (D-39)
    // D-59 (2026-12-10): base-1 completion + base-2 family.
    if (v >= 175 && v <= 181) return 1;                 // Q_MX_1_* / Q_G_MX_1_*
    if (v >= 182 && v <= 189) return 2;                 // Q_MX_2_* / Q_G_MX_2_*
    if (v >= 190 && v <= 192) return 1;                 // Q_SPIRE_* (D-66/D-68): sign bit on kept weights
    return 0;                                            // retired / unknown
}

// Class predicates. All gated on format_is_valid (retired ids are not
// selectable, enumerable, or writable).
inline bool format_is_base(Format f) {
    const int v = (int)f;
    return v >= 0 && v <= 9 && format_is_valid(f);
}
inline bool format_is_k(Format f) {
    const int v = (int)f;
    const bool plain = (v >= 11 && v <= 36) && ((v - 11) % 3 != 2);
    const bool grp = (v >= 47 && v <= 72) && ((v - 47) % 3 != 2);
    return (plain || grp) && format_is_valid(f);
}
inline bool format_is_grp(Format f) {
    const int v = (int)f;
    return ((v >= 37 && v <= 72) || (v >= 98 && v <= 104)) && format_is_valid(f);
}
inline bool format_is_half(Format f) { (void)f; return false; }
inline bool format_is_mx(Format f) {
    const int v = (int)f;
    return v >= 91 && v <= 104 && format_is_valid(f);
}
inline bool format_is_mx_plain(Format f) {
    const int v = (int)f;
    return v >= 91 && v <= 97 && format_is_valid(f);
}
inline bool format_is_mixed(Format f) { return format_is_mx(f); }
inline bool format_is_twi_mix(Format f) { (void)f; return false; }
inline bool format_is_quad_mix(Format f) { return format_is_mx(f); }

// Base-family bit width of a format (0 for the MX mixes).


enum class DType : uint8_t { I64,I32,U8,U4,U16,F16,F32 };
inline size_t dtype_size(DType dt){ switch(dt){case DType::I64:return 8;case DType::I32:return 4;case DType::U8:return 1;case DType::U4:return 1;case DType::U16:return 2;case DType::F16:return 2;case DType::F32:return 4;default:return 0;}}

struct Shape{int64_t dims[8];int rank;Shape():rank(0){dims[0]=dims[1]=dims[2]=dims[3]=dims[4]=dims[5]=dims[6]=dims[7]=0;}explicit Shape(int64_t d0):rank(1){dims[0]=d0;dims[1]=dims[2]=dims[3]=dims[4]=dims[5]=dims[6]=dims[7]=0;}Shape(int64_t d0,int64_t d1):rank(2){dims[0]=d0;dims[1]=d1;dims[2]=dims[3]=dims[4]=dims[5]=dims[6]=dims[7]=0;}Shape(int64_t d0,int64_t d1,int64_t d2):rank(3){dims[0]=d0;dims[1]=d1;dims[2]=d2;dims[3]=dims[4]=dims[5]=dims[6]=dims[7]=0;}Shape(std::initializer_list<int64_t> l):rank((int)l.size()){dims[0]=dims[1]=dims[2]=dims[3]=dims[4]=dims[5]=dims[6]=dims[7]=0;if(rank>8)throw std::runtime_error("Shape: rank exceeds maximum of 8");int i=0;for(auto x:l)dims[i++]=x;}int64_t& operator[](int i){if(i<0||i>=rank)throw std::out_of_range("Shape index out of range");return dims[i];}const int64_t& operator[](int i) const{if(i<0||i>=rank)throw std::out_of_range("Shape index out of range");return dims[i];}int64_t numel() const{int64_t n=1;for(int i=0;i<rank;i++){const int64_t d=dims[i];if(d<0)throw std::invalid_argument("Shape::numel: negative dimension");if(d==0)return 0;if(n>std::numeric_limits<int64_t>::max()/d)throw std::overflow_error("Shape::numel: element count overflows int64");n*=d;}return n;}bool operator==(const Shape& o) const{if(rank!=o.rank)return false;for(int i=0;i<rank;i++)if(dims[i]!=o.dims[i])return false;return true;}bool operator!=(const Shape& o) const{return !(*this==o);}std::string to_string() const{std::string s="[";for(int i=0;i<rank;i++){if(i)s+=",";s+=std::to_string(dims[i]);}s+="]";return s;}};
struct Status{bool ok;std::string msg;Status():ok(true){}Status(const std::string& e):ok(false),msg(e){}static Status error(const std::string& m){return Status(m);}static Status success(){return Status();}explicit operator bool() const{return ok;}};
struct Config{int num_threads=1;uint64_t seed=42;size_t pool_size=64*1024*1024;bool verbose=false;};
class Error:public std::runtime_error{public:explicit Error(const std::string& m):std::runtime_error(m){}};
#ifdef QUANT_THROW_ABORT
#define QUANT_CHECK(cond,msg) do{if(!(cond)){fprintf(stderr,"QUANT_CHECK FAIL: %s\n",std::string(msg).c_str());fflush(stderr);std::abort();}}while(0)
#else
#define QUANT_CHECK(cond,msg) do{if(!(cond))throw quant::Error(msg);}while(0)
#endif
} // namespace quant
