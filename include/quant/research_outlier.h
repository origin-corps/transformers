#pragma once
// ============================================================================
// EXPERIMENTAL — sparse-outlier channel prototype (D-44 shape, DRAFT §7).
//
// Scope, honestly: a STANDALONE block codec for measurement, not a wire
// format. It does not touch block_codec.cpp, types.h or the 138-format
// ladder. It exists so the D-44 design question ("does a separate residual
// stream for rare large values beat spending the same bytes inside the
// plain block?") gets a measured answer on this host before any ladder
// change is proposed.
//
// Wire (all integers little-endian, floats are IEEE-754 binary32):
//   [u32 n][u32 K][f32 scale][u8 codes * ceil(n/2)][u8 bitmap * ceil(n/8)]
//   [ (u32 index, f32 residual) * K ]   (8 bytes per outlier record)
// Codes are 4-bit two's-complement magnitudes in [0,15] (see below); the
// bitmap marks the K positions whose residual is stored. K is chosen by the
// encoder to minimise measured MSE; ties and "no outliers" are legal (K=0).
//
// Why 4-bit codes: D-44 names Q_1-family + outlier = the 1.0-BPW combo, but
// a 1-bit slot-sign block has no "clipped value" representation to repair —
// every weight is exactly +/-scale, so an outlier residual would have to
// replace the slot, not refine it. The honest prototype therefore uses a
// 4-bit signed integer block (the smallest Fusion-style block where an
// outlier channel is well defined) and reports effective BPW including ALL
// overhead (header, bitmap, residual records). The plain-INT comparator in
// the test uses the same 4-bit codes + scale with NO bitmap/residuals and
// the same fit procedure, differing only in the outlier stream — so any MSE
// win is attributable to the channel, priced at its true byte cost.
//
// EXPERIMENTAL: header layout is a research sketch. Do not persist files
// produced by this codec as project artifacts.
// ============================================================================

#include <cstdint>
#include <cstddef>
#include <vector>

namespace quant::research {

// Result of encoding one block. `bytes` is the complete wire payload.
struct OutlierEncoded {
    std::vector<uint8_t> bytes;
    int outliers = 0;        // K
    float scale = 0.0f;
    double mse = 0.0;        // measured MSE of the decode against the input
    double eff_bpw = 0.0;    // bytes*8/n, all overhead included
};

// Encode `w[0..n)` (n>0). Throws quant::Error on n==0 / null input.
// The encoder is deterministic: K minimises measured MSE over 0..n
// (full scan; this is a correctness-first experiment, not a fast path).
OutlierEncoded outlier_encode(const float* w, int n);

// Decode a payload produced by outlier_encode back into out[0..n).
// Malformed/truncated payloads throw quant::Error (loud, never silent 0s).
void outlier_decode(const uint8_t* bytes, size_t nbytes, int n, float* out);

// Plain 4-bit comparator: symmetric 4-bit codes + optimal MSE scale, same
// fit procedure as above but no bitmap/residual stream. Returns the payload
// (no header semantics needed by the test beyond byte counting) and stats
// through the out-parameters when non-null.
struct PlainEncoded {
    std::vector<uint8_t> bytes;
    float scale = 0.0f;
    double mse = 0.0;
    double eff_bpw = 0.0;
};
PlainEncoded plain4_encode(const float* w, int n);
void plain4_decode(const uint8_t* bytes, size_t nbytes, int n, float* out);

} // namespace quant::research
