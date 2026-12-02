#pragma once
// ============================================================================
// format_compat.h - legacy format-id remapping and the wire-validity gate
// (Operation Clean, rule G-5 / decision D-08).
//
// types.h owns the validity table (kFormatValid / format_is_valid); this
// header owns the READ path for retired ids and the single gate every
// wire-byte consumer must use.
//
// History: v3 stored raw uint8 format ids in .quant files with no version
// tag. Operation Clean retired 36 of the 105 v3 ids (plain K_L tiers, GRP
// K_L tiers, the half-BPW families). The id space never shrinks
// (FORMAT_ID_SLOTS = 105) so old bytes stay addressable; readers decide what
// a retired id means.
//
// Reading rule (G-5: never misdecode):
//   * plain  Q_x_K_L   -> remap to Q_x       (payloads were byte-identical)
//   * GRP    Q_G_x_K_L  -> remap to Q_G_x    (same reason)
//   * half   Q_x_5     -> remap to Q_x_K_H  (the half row's BPW equals the H
//                                          tier's BPW; the payload layout
//                                          changed, so this is best-effort
//                                          and the caller logs it)
//   * half   Q_G_x_5   -> remap to Q_G_x_K_H
// Writers must assert validity before writing (see the QuantWriter call
// sites in src/codec/quant_format.cpp).
// ============================================================================
#include "quant/types.h"
#include <cstdint>

namespace quant {

// The single gate for a wire format byte read off disk. Every consumer that
// used the old `wire_fmt < FORMAT_COUNT && wire_fmt != 19` predicate calls
// this instead.
inline bool wire_format_valid(uint8_t wire_fmt) {
    return wire_fmt < FORMAT_ID_SLOTS && kFormatValid[wire_fmt];
}

// Remap a retired wire byte to the format to decode with. Live ids pass
// through untouched.
//
//   plain  K_L  ids 10,13,...,34   -> base ids 0,1,...,8
//   GRP    K_L  ids 46,49,...,70   -> GRP base ids 37,38,...,45
//   half   Q_x_5    ids 73..81     -> H tiers 12,15,...,36
//   half   Q_G_x_5  ids 82..90     -> GRP H tiers 48,51,...,72
inline Format legacy_format_id_remap(uint8_t wire_fmt) {
    if (wire_fmt >= FORMAT_ID_SLOTS) return Format::Q_32;
    // K-shift id-space reuse conflict (CodeRabbit review, PR #43): T-KS1 marks
    // ids 73..81 / 82..90 LIVE as Q_*_K_H / Q_G_*_K_H, but pre-K-shift v3 files
    // carry raw half-BPW Q_x_5 / Q_G_x_5 bytes in those same ids and the file
    // has NO version tag. The new K_H ids are LOCKED (writer-refuse) and have
    // no codec yet (T-KS3), so no valid new K_H payload can occupy these ids;
    // therefore remap legacy-half ids to K_M BEFORE the live-id passthrough so
    // old bytes are not silently dispatched to a new live format. (Open D-35
    // ruling on a policy choice; this picks "remap legacy first", not a
    // version-marker / retired-73 scheme, which would need a wire format
    // change. Best-effort per the half-BPW note above.)
    if (wire_fmt >= 73 && wire_fmt <= 81)
        return (Format)(12 + 3 * (wire_fmt - 73));              // plain half -> K_M
    if (wire_fmt >= 82 && wire_fmt <= 90)
        return (Format)(48 + 3 * (wire_fmt - 82));              // GRP half -> GRP K_M
    if (kFormatValid[wire_fmt]) return (Format)wire_fmt;
    if (wire_fmt >= 10 && wire_fmt <= 34 && ((wire_fmt - 10) % 3) == 0)
        return (Format)((wire_fmt - 10) / 3);                  // plain K_L -> base
    if (wire_fmt >= 46 && wire_fmt <= 70 && ((wire_fmt - 46) % 3) == 0)
        return (Format)(37 + (wire_fmt - 46) / 3);              // GRP K_L -> GRP base
    return Format::Q_32;  // caller logs once per file
}

// True when the remap is exact (the payload bytes are unchanged). The K_L
// rows are exact; the half-BPW rows are best-effort (the layout changed)
// and the caller logs them.
inline bool legacy_remap_is_exact(uint8_t wire_fmt) {
    if (wire_fmt >= FORMAT_ID_SLOTS) return false;
    // Half-BPW legacy ids 73..81 / 82..90 are remapped best-effort (layout
    // changed); they are not exact even though those ids are now live K_H.
    if (wire_fmt >= 73 && wire_fmt <= 90) return false;
    if (kFormatValid[wire_fmt]) return true;
    return (wire_fmt >= 10 && wire_fmt <= 34 && ((wire_fmt - 10) % 3) == 0) ||
           (wire_fmt >= 46 && wire_fmt <= 70 && ((wire_fmt - 46) % 3) == 0);
}

} // namespace quant
