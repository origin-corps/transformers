// EXL3 classic-trellis checkpoint dequantizer — clean-room C++20.
//
// Scalar spec (read as a document, no code transcribed):
//   .ref/exllamav3/tests/testlib/trellis.py — "Independent NumPy/torch
//   references for the EXL3 trellis format: codebook decode, the packed
//   bitstream layout, tile element order and dense dequantization."
//   - ring bitstream: position i advances D(i) bits (K, or KA + bit(i&15 of
//     0xAAAA) for half-integer K); window(i) = ring bits [S(i)-16, S(i))
//     MSB-first, wrapping mod R (tail-biting);
//   - packed tile: uint32 words little-endian from uint16 pairs, ring bit 0
//     at the MSB of word 0 (16*K uint16 per tile);
//   - codebooks decode(idx) formulas for 3inst / mcg / mul1 below;
//   - tile_perm: ring position i holds row-major tile element tile_perm()[i];
//   - dense weight: W = diag(suh) H W_hat H diag(svh), H the 128x128
//     Sylvester Hadamard / sqrt(128) per 128-block on both dims.
// Tensor names/geometry cross-checked in
// .ref/exllamav3/exllamav3/modules/quant/exl3.py (K = trellis width / 16,
// half-integer rates require mul1, suh/svh fp16 or packed su/sv via
// unpack_bf) and .ref/auto_gptq/gptqmodel/exllamav3/modules/quant/
// exl3_lib/quantize.py reconstruct_exl3_tensors (required trellis/suh/svh,
// codebook by mcg/mul1 marker presence). q4nx/r4nx variants are NOT covered.
#include "quant_format_adapters/hf_quant_adapters.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace quant_format_adapters {
namespace {

double fp16_bits_to_double(uint16_t bits) {
    const uint16_t sign = static_cast<uint16_t>((bits >> 15) & 1u);
    const uint16_t exp = static_cast<uint16_t>((bits >> 10) & 0x1Fu);
    const uint16_t mant = static_cast<uint16_t>(bits & 0x3FFu);
    double v;
    if (exp == 0) {
        v = std::ldexp(static_cast<double>(mant), -24); // subnormal: mant * 2^-24
    } else if (exp == 31) {
        v = mant == 0 ? INFINITY : NAN;
    } else {
        v = std::ldexp(1024.0 + static_cast<double>(mant), static_cast<int>(exp) - 25);
    }
    return sign != 0 ? -v : v;
}

// Round-to-nearest-even double -> fp16 bits (single rounding, matching the
// reference `astype(np.float16)` on float64 values).
uint16_t f64_to_fp16_bits(double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 63) << 15);
    const int exp = static_cast<int>((bits >> 52) & 0x7FFu) - 1023;
    const uint64_t mant = bits & ((1ULL << 52) - 1ULL);
    if (std::isnan(v)) return static_cast<uint16_t>(sign | 0x7E00u);
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u); // overflow -> inf
    if (exp >= -14) {
        uint64_t kept = mant >> 42;
        const uint64_t dropped = mant & ((1ULL << 42) - 1ULL);
        const uint64_t half = 1ULL << 41;
        if (dropped > half || (dropped == half && (kept & 1ULL) != 0ULL)) ++kept;
        int e = exp;
        if (kept == 1024ULL) {
            kept = 0;
            ++e;
            if (e > 15) return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | static_cast<uint16_t>((e + 15) << 10) |
                                     static_cast<uint16_t>(kept));
    }
    // Subnormal fp16 (or zero): units of 2^-24.
    const int shift = 28 - exp; // kept = mfull >> shift, mfull has implicit bit
    if (shift >= 64) return sign;
    const uint64_t mfull = (1ULL << 52) | mant;
    uint64_t kept = mfull >> shift;
    const uint64_t dropped = mfull & ((shift >= 64) ? ~0ULL : ((1ULL << shift) - 1ULL));
    const uint64_t half = 1ULL << (shift - 1);
    if (dropped > half || (dropped == half && (kept & 1ULL) != 0ULL)) ++kept;
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(kept));
}

double round_to_fp16(double v) { return fp16_bits_to_double(f64_to_fp16_bits(v)); }

double decode_window_double(uint16_t window, Exl3Codebook codebook) {
    uint64_t x = window;
    if (codebook == Exl3Codebook::Mul1) {
        x = (x * 0x83DCD12DULL) & 0xFFFFFFFFULL;
        uint64_t bsum = 0;
        for (int s = 0; s < 32; s += 8) bsum += (x >> s) & 0xFFULL;
        const double h = 1024.0 + static_cast<double>(bsum);
        const double k_inv = fp16_bits_to_double(0x1EEE);
        const double k_bias = fp16_bits_to_double(0xC931);
        return round_to_fp16(h * k_inv + k_bias);
    }
    if (codebook == Exl3Codebook::Mcg) {
        x = (x * 0xCBAC1FEDULL) & 0xFFFFFFFFULL;
    } else {
        x = (x * 89226354ULL + 64248484ULL) & 0xFFFFFFFFULL;
    }
    x = (x & 0x8FFF8FFFULL) ^ 0x3B603B60ULL;
    const double lo = fp16_bits_to_double(static_cast<uint16_t>(x & 0xFFFFULL));
    const double hi = fp16_bits_to_double(static_cast<uint16_t>((x >> 16) & 0xFFFFULL));
    return round_to_fp16(lo + hi);
}

// In-place natural-order FWHT along one axis of a row-major [rows, cols]
// double matrix (axis 0 = per-column, axis 1 = per-row), block size 128,
// scaled by 1/sqrt(128). Equivalent to multiplying by the Sylvester matrix.
void hadamard128(std::vector<double>& m, uint64_t rows, uint64_t cols, bool along_rows) {
    const double scale = 1.0 / std::sqrt(128.0);
    std::vector<double> col(rows == 0 ? 0 : rows);
    if (along_rows) {
        // Transform each 128-row block of every column.
        for (uint64_t c = 0; c < cols; ++c) {
            for (uint64_t base = 0; base < rows; base += 128) {
                for (int i = 0; i < 128; ++i) col[static_cast<size_t>(i)] = m[(base + i) * cols + c];
                for (int len = 1; len < 128; len *= 2) {
                    for (int i = 0; i < 128; i += 2 * len) {
                        for (int j = 0; j < len; ++j) {
                            const double u = col[static_cast<size_t>(i + j)];
                            const double v = col[static_cast<size_t>(i + j + len)];
                            col[static_cast<size_t>(i + j)] = u + v;
                            col[static_cast<size_t>(i + j + len)] = u - v;
                        }
                    }
                }
                for (int i = 0; i < 128; ++i)
                    m[(base + static_cast<uint64_t>(i)) * cols + c] = col[static_cast<size_t>(i)] * scale;
            }
        }
    } else {
        for (uint64_t r = 0; r < rows; ++r) {
            double* row = m.data() + r * cols;
            std::vector<double> buf(row, row + cols);
            for (uint64_t base = 0; base < cols; base += 128) {
                for (int len = 1; len < 128; len *= 2) {
                    for (int i = 0; i < 128; i += 2 * len) {
                        for (int j = 0; j < len; ++j) {
                            const double u = buf[static_cast<size_t>(base + i + j)];
                            const double v = buf[static_cast<size_t>(base + i + j + len)];
                            buf[static_cast<size_t>(base + i + j)] = u + v;
                            buf[static_cast<size_t>(base + i + j + len)] = u - v;
                        }
                    }
                }
            }
            for (uint64_t j = 0; j < cols; ++j) row[j] = buf[static_cast<size_t>(j)] * scale;
        }
    }
}

} // namespace

float exl3_decode_window(uint16_t window, Exl3Codebook codebook) {
    return static_cast<float>(decode_window_double(window, codebook));
}

bool unpack_exl3_bf(const std::vector<uint16_t>& words, std::vector<float>& values) {
    values.clear();
    values.resize(words.size() * 16);
    for (size_t w = 0; w < words.size(); ++w) {
        for (int b = 0; b < 16; ++b) {
            const bool bit = ((words[w] >> b) & 1u) != 0u;
            values[w * 16 + static_cast<size_t>(b)] = bit ? -1.0f : 1.0f;
        }
    }
    return true;
}

bool dequant_exl3(const Exl3Input& in, std::vector<float>& out, std::string& error) {
    out.clear();
    const uint64_t tk = in.tiles_k;
    const uint64_t tn = in.tiles_n;
    const uint64_t W = in.tile_words;
    if (tk == 0 || tn == 0 || W == 0) {
        error = "exl3 adapter: tile geometry must be positive";
        return false;
    }
    if (W < 16 || W % 8 != 0) {
        error = "exl3 adapter: trellis tile width must be 16*K uint16 (K integer or .5 steps)";
        return false;
    }
    const bool frac = (W % 16) != 0;
    if (frac && in.codebook != Exl3Codebook::Mul1) {
        error = "exl3 adapter: half-integer bitrate requires the mul1 codebook";
        return false;
    }
    const uint64_t k = tk * 16;
    const uint64_t n = tn * 16;
    if (in.suh.size() != k || in.svh.size() != n) {
        error = "exl3 adapter: suh/svh sizes must match trellis tile counts * 16";
        return false;
    }
    if (in.trellis.size() != tk * tn * W) {
        error = "exl3 adapter: trellis word count must equal tiles_k * tiles_n * tile_words";
        return false;
    }
    if (k % 128 != 0 || n % 128 != 0) {
        error = "exl3 adapter: in/out features must be multiples of 128 (Hadamard block)";
        return false;
    }

    // Step widths D(i) and prefix ends S(i); R = ring bits = 16*W.
    const int ka = static_cast<int>(W / 16); // floor(K)
    int ends[256];
    {
        int s = 0;
        for (int i = 0; i < 256; ++i) {
            int d = ka;
            if (frac) d += static_cast<int>((0xAAAAu >> (i & 15)) & 1u);
            s += d;
            ends[i] = s;
        }
    }
    const uint64_t R = 16ULL * W;
    if (static_cast<uint64_t>(ends[255]) != R) {
        error = "exl3 adapter: trellis ring length disagrees with tile width";
        return false;
    }

    // tile_perm: ring position -> row-major tile element index.
    uint16_t perm[256];
    for (int t = 0; t < 32; ++t) {
        for (int j = 0; j < 8; ++j) {
            const int r = (t % 4) * 2 + (j & 1) + ((j & 2) != 0 ? 8 : 0);
            const int c = (t / 4) + ((j & 4) != 0 ? 8 : 0);
            perm[t * 8 + j] = static_cast<uint16_t>(r * 16 + c);
        }
    }

    std::vector<double> w(static_cast<size_t>(k * n), 0.0);
    auto ring_bit = [&](const uint16_t* tile, uint64_t t) -> uint32_t {
        const uint64_t j = t >> 5;
        const uint32_t u32 = static_cast<uint32_t>(tile[2 * j]) |
                             (static_cast<uint32_t>(tile[2 * j + 1]) << 16);
        return (u32 >> (31u - static_cast<uint32_t>(t & 31u))) & 1u;
    };

    for (uint64_t tile_k = 0; tile_k < tk; ++tile_k) {
        for (uint64_t tile_n = 0; tile_n < tn; ++tile_n) {
            const uint16_t* tile = in.trellis.data() + (tile_k * tn + tile_n) * W;
            for (int i = 0; i < 256; ++i) {
                const uint64_t start =
                    static_cast<uint64_t>((ends[i] - 16) % static_cast<int>(R) +
                                          (ends[i] - 16 < 0 ? static_cast<int>(R) : 0)) %
                    R;
                uint32_t window = 0;
                for (int b = 0; b < 16; ++b) {
                    window = (window << 1) | ring_bit(tile, (start + static_cast<uint64_t>(b)) % R);
                }
                const double v = decode_window_double(static_cast<uint16_t>(window), in.codebook);
                const uint32_t dest = perm[i];
                const uint64_t rr = tile_k * 16 + (dest >> 4);
                const uint64_t cc = tile_n * 16 + (dest & 0xFu);
                w[static_cast<size_t>(rr * n + cc)] = v;
            }
        }
    }

    hadamard128(w, k, n, true);  // left Hadamard (rows / in-features)
    hadamard128(w, k, n, false); // right Hadamard (cols / out-features)
    for (uint64_t r = 0; r < k; ++r) {
        const double su = static_cast<double>(in.suh[static_cast<size_t>(r)]);
        for (uint64_t c = 0; c < n; ++c) {
            w[static_cast<size_t>(r * n + c)] *= su * static_cast<double>(in.svh[static_cast<size_t>(c)]);
        }
    }

    out.assign(static_cast<size_t>(n * k), 0.0f);
    for (uint64_t r = 0; r < k; ++r) {
        for (uint64_t c = 0; c < n; ++c) {
            out[static_cast<size_t>(c * k + r)] = static_cast<float>(w[static_cast<size_t>(r * n + c)]);
        }
    }
    return true;
}

} // namespace quant_format_adapters
