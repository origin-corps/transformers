#pragma once
// ============================================================================
// EXPERIMENTAL — codebook merger experiment (DRAFT §16.2, R-11).
//
// Question from the operator programme: "ternary {0,-1,+1} vs binary {0,1} —
// can ONE encoder emit both from a shared codebook header?" This module is
// the measured answer at block scale: one header (alphabet, scale policy,
// symmetric flag) + one encoder; the alphabet selects the per-weight symbol
// set. It does NOT replace block_codec's Q_1 / Q_1_K_M (those stay the
// shipped wire); it proves or refutes the merger properties with round-trip
// tests and a same-scale MSE comparison.
//
// Alphabets:
//   Binary  {0,1}      symbols 0/1 -> values {0, +scale}
//   Signed2 {-1,+1}    symbols 0/1 -> values {-scale, +scale} (no zero)
//   Ternary {-1,0,+1}  symbols 0/1/2 -> values {-scale, 0, +scale}
// Symbols are packed 2 bits each (NOT entropy packed): this experiment asks
// about *one encoder / one header*, not about beating log2(3). The ternary
// mode therefore costs 2.00 BPW here vs the shipped Q_1_K_M's 1.50 — that
// gap is the merger's known weakness and is stated, not hidden.
//
// EXPERIMENTAL: standalone header+payload; not a ladder format.
// ============================================================================

#include <cstdint>
#include <cstddef>
#include <vector>

namespace quant::research {

enum class MergerAlphabet : uint8_t {
    Binary01 = 0,   // {0, +1} * scale
    SignedPM = 1,   // {-1, +1} * scale
    Ternary  = 2,   // {-1, 0, +1} * scale
};

struct MergerHeader {
    MergerAlphabet alphabet = MergerAlphabet::Ternary;
    bool symmetric = true;      // true: values centred on 0 (all three modes)
    float scale = 0.0f;         // MSE-optimal scale for this block/alphabet
    uint32_t n = 0;
};

// Shared header, 12 bytes: [u8 alphabet][u8 flags][u16 reserved=0]
// [f32 scale][u32 n]. flags bit0 = symmetric.
constexpr size_t kMergerHeaderBytes = 12;

struct MergerEncoded {
    MergerHeader header;
    std::vector<uint8_t> payload;  // 2 bits/symbol, LSB-first, zero padded
    double mse = 0.0;
    double eff_bpw = 0.0;          // (header+payload)*8/n
};

// Encode with the requested alphabet; scale is fit by exhaustive MSE search
// over 256 octave candidates (same style as block_codec's ternary fitter).
// Throws quant::Error on n==0 / null input.
MergerEncoded merger_encode(const float* w, int n, MergerAlphabet alphabet);

// Decode a payload produced by merger_encode (header parsed from bytes[0..12)).
// Throws quant::Error on malformed/short payloads or unknown alphabet.
void merger_decode(const uint8_t* bytes, size_t nbytes, float* out, uint32_t* n_out);

// Parse just the header (for tests/inspection). Throws on short input.
MergerHeader merger_parse_header(const uint8_t* bytes, size_t nbytes);

} // namespace quant::research
