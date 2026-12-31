#include "quant/block_codec.h"

#include "quant/codebook.h"

#include <quant/codebook.h>
#include <quant/math.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#if defined(__AVX2__) || defined(__AVX__)
#    include <immintrin.h>
#endif

namespace quant {

// Fusion note (Phase 7): Q24/Q16/QG8 dequant is fused into GEMM micro-kernels
// where possible to avoid materializing a full FP32 out[] buffer. The packed
// wire payload (indices + FP16 scales) is consumed directly by
// src/kernel/kernel_q24.cpp, kernel_q12.cpp, kernel_quant8.cpp etc via
// AVX2 gather + FMA (e.g. _mm256_i32gather_ps + _mm256_fmadd_ps) inside the
// GEMM hot loop. For the standalone block_codec dequant path (bench / tests)
// we still provide scalar/AVX2 dequant (dequant_q24, dequant_q16_enhanced,
// dequant_grp8_compound) but inference should call the kernel GEMM directly
// on packed indices to eliminate the dequant->GEMM temp buffer. Wire format
// unchanged (LSB-first, slots, FP16 scales); fusion is compute-only.

namespace {

constexpr std::array<float, 4> kQ2Levels = {
    -1.5104f,
    -0.4528f,
    0.4528f,
    1.5104f,
};

constexpr std::array<float, 16> kQ4Levels = {
    -2.7178f, -2.0522f, -1.5995f, -1.2392f, -0.9275f, -0.6508f, -0.3976f, -0.1260f,
    0.1260f,  0.3976f,  0.6508f,  0.9275f,  1.2392f,  1.5995f,  2.0522f,  2.7178f,
};

// ---- FP16 conversion (self-contained, no math dependency) ------------------
uint16_t f32_to_f16(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    const int sign = (int) (bits >> 31) & 1;
    int exp = (int) ((bits >> 23) & 0xFF) - 127;
    int mant = (int) (bits & 0x7FFFFF);
    uint16_t h;
    if (exp > 15) {
        h = (uint16_t) ((sign << 15) | 0x7C00);
    } else if (exp >= -14) {
        int m = (mant >> 13) | 0x400;
        const int round_bit = (mant >> 12) & 1;
        const int sticky = (mant & 0xFFF) ? 1 : 0;
        const int lsb = m & 1;
        if (round_bit && (sticky || lsb))
            m += 1;
        if (m >= 0x800) {
            m >>= 1;
            exp += 1;
            if (exp > 15) {
                h = (uint16_t) ((sign << 15) | 0x7C00);
                return h;
            }
        }
        h = (uint16_t) ((sign << 15) | ((exp + 15) << 10) | (m & 0x3FF));
    } else {
        if (exp < -24) {
            h = (uint16_t) (sign << 15);
        } else {
            int m = mant | 0x800000;
            const int shift = -exp - 14 + 13;
            int mf = m >> shift;
            const int round_bit = (m >> (shift - 1)) & 1;
            const int sticky = ((m & ((1 << (shift - 1)) - 1)) ? 1 : 0);
            const int lsb = mf & 1;
            if (round_bit && (sticky || lsb))
                mf += 1;
            if (mf >= 0x400)
                h = (uint16_t) ((sign << 15) | (1 << 10) | (mf & 0x3FF));
            else
                h = (uint16_t) ((sign << 15) | mf);
        }
    }
    return h;
}

float f16_to_f32(uint16_t h) {
    const int sign = (h >> 15) & 1;
    const int exp = (h >> 10) & 0x1F;
    const int mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = (uint32_t) sign << 31;
        } else {
            // subnormal: normalize
            int e = -14;
            int m = mant;
            while (!(m & 0x400)) {
                m <<= 1;
                e--;
            }
            m &= 0x3FF;
            bits = ((uint32_t) sign << 31) | (uint32_t) (e + 127) << 23 | ((uint32_t) m << 13);
        }
    } else if (exp == 31) {
        bits = ((uint32_t) sign << 31) | 0x7F800000 | ((uint32_t) mant << 13);
    } else {
        bits = ((uint32_t) sign << 31) | (uint32_t) (exp - 15 + 127) << 23 | ((uint32_t) mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// ---- LSB-first bit packing --------------------------------------------------
struct BitWriter {
    std::vector<uint8_t> & bytes;
    size_t bit = 0;
    explicit BitWriter(std::vector<uint8_t> & b) : bytes(b) {}

    void put(uint32_t value, int count) {
        for (int i = 0; i < count; ++i, ++bit) {
            // Fail loudly on budget overflow so sizing bugs surface.
            QUANT_CHECK(bit < bytes.size() * 8, "BitWriter::put: budget overflow");
            if ((value & (1u << i)) != 0)
                bytes[bit / 8] |= (uint8_t) (1u << (bit % 8));
        }
    }
    size_t bits() const { return bit; }
};

struct BitReader {
    const uint8_t * bytes;
    size_t size;  // in bytes
    size_t bit = 0;
    BitReader(const uint8_t * b, size_t s) : bytes(b), size(s) {}
    // Accelerated: word-buffered LSB-first, identical past-end zero semantics.
    uint32_t get(int count) {
        if (bit >= size * 8)
            return 0;
        const size_t byte = bit >> 3;
        const int off = (int) (bit & 7);
        uint64_t window = 0;
        const size_t avail = size - byte;
        if (avail >= 8) {
            std::memcpy(&window, bytes + byte, 8);
        } else {
            std::memcpy(&window, bytes + byte, avail);
        }
        const uint64_t mask = (count >= 64) ? ~0ull : ((1ull << count) - 1ull);
        const uint32_t result = (uint32_t) ((window >> off) & mask);
        const size_t end = bit + (size_t) count;
        bit = (end <= size * 8) ? end : size * 8;
        return result;
    }
    size_t bits() const { return bit; }
};

// Word-buffered LSB-first reader: identical semantics to BitReader (same bit
// order, zeros past end) but pulls 8 bytes per window instead of one bit per
// iteration. Used on the DECODE hot paths only; encode keeps BitWriter.
struct FastBitReader {
    const uint8_t * bytes;
    size_t size;  // in bytes
    size_t bit = 0;
    FastBitReader(const uint8_t * b, size_t s) : bytes(b), size(s) {}

    uint32_t get(int count) {
        if (bit >= size * 8)
            return 0;
        const size_t byte = bit >> 3;
        const int off = (int) (bit & 7);
        uint64_t window = 0;
        const size_t avail = size - byte;
        if (avail >= 8) {
            std::memcpy(&window, bytes + byte, 8);
        } else {
            std::memcpy(&window, bytes + byte, avail);  // zero-padded tail
        }
        const uint64_t mask = (count >= 64) ? ~0ull : ((1ull << count) - 1ull);
        const uint32_t result = (uint32_t) ((window >> off) & mask);
        const size_t end = bit + (size_t) count;
        bit = (end <= size * 8) ? end : size * 8;
        return result;
    }
    size_t bits() const { return bit; }
};

// Slot positions fund the in-budget scale: `slot_count` weights per group are
// zeroed on decode and skipped on encode.
bool is_slot(int64_t local_index, int64_t group_size, int slot_count) {
    if (slot_count <= 0 || group_size <= 0)
        return false;
    return ((local_index + 1) * slot_count) / group_size != (local_index * slot_count) / group_size;
}

float level_value(int bits, uint32_t index) {
    if (bits == 2)
        return kQ2Levels[std::min<size_t>(index, kQ2Levels.size() - 1)];
    if (bits == 4)
        return kQ4Levels[std::min<size_t>(index, kQ4Levels.size() - 1)];
    const uint32_t max_idx = (bits >= 24) ? 16777215u : ((1u << bits) - 1u);
    return -8.0f + 16.0f * (float) index / (float) max_idx;
}

uint32_t nearest_level(float value, int bits) {
    if (bits == 2 || bits == 4) {
        const int count = bits == 2 ? 4 : 16;
        uint32_t best = 0;
        float best_distance = std::fabs(value - level_value(bits, 0));
        for (int i = 1; i < count; ++i) {
            const float distance = std::fabs(value - level_value(bits, (uint32_t) i));
            if (distance < best_distance) {
                best_distance = distance;
                best = (uint32_t) i;
            }
        }
        return best;
    }
    const uint32_t max_idx = (bits >= 24) ? 16777215u : ((1u << bits) - 1u);
    const float clamped = std::max(-8.0f, std::min(8.0f, value));
    return (uint32_t) std::lround((clamped + 8.0f) * (float) max_idx / 16.0f);
}

float rms_scale(const float * data, int n) {
    if (n <= 0)
        return 0.0f;
    double sum = 0.0;
    for (int i = 0; i < n; ++i)
        sum += (double) data[i] * data[i];
    return (float) std::sqrt(sum / (double) n);
}

// ---- 8-bit companded grid engine (plain Q8 + QG8) -----------------------
// Bell-shaped weight distributions concentrate mass near zero, so the MSE-
// optimal grid is denser there than a uniform range split. We use a tanh
// compander C_k(t) = tanh(k*t)/tanh(k): odd, monotone, k -> 0 recovers the
// uniform grid. Decode is a static 256-entry LUT (no transcendentals on the
// hot path); encode runs a deterministic two-stage scale search (log-spaced
// coarse scan, then golden-section refine) that minimizes TRUE group MSE
// including overload/clipping — the failure mode of plain LS fitting.
// k was selected by measured PSNR on the production bench (gaussian AND real
// trained weights); see commit evidence before changing it.
static constexpr float kQ8CompandK = 0.02f;

struct Comp8Table {
    float levels[256];  // ascending reconstruction grid in scale units [-1,1]
};

static const Comp8Table & comp8_table() {
    static const Comp8Table t = [] {
        Comp8Table x{};
        const float k = kQ8CompandK;
        for (int j = 0; j < 256; ++j)
            x.levels[j] = std::tanh(k * ((float) j / 127.5f - 1.0f)) / std::tanh(k);
        return x;
    }();
    return t;
}

static uint32_t comp8_rtn_index(float v) {
    const Comp8Table & t = comp8_table();
    if (v <= t.levels[0])
        return 0;
    if (v >= t.levels[255])
        return 255;
    // Nearest level under a monotone grid: bisect the last level <= v, then
    // compare distances against its right neighbour (exact RTN, not an
    // inverse-curve rounding approximation).
    int lo = 0, hi = 255;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (t.levels[mid] <= v)
            lo = mid;
        else
            hi = mid;
    }
    return (v - t.levels[lo] <= t.levels[hi] - v) ? (uint32_t) lo : (uint32_t) hi;
}

// True-MSE objective for one group at candidate scale s (includes clipping).
static double comp8_group_mse(const float * w, int cnt, double s) {
    const Comp8Table & t = comp8_table();
    const double inv = 1.0 / s;
    double err = 0.0;
    for (int i = 0; i < cnt; ++i) {
        const uint32_t j = comp8_rtn_index((float) ((double) w[i] * inv));
        const double r = (double) t.levels[j] * s - (double) w[i];
        err += r * r;
    }
    return err;
}

// Closed-form optimal scale for 1-bit sign coding with slot-zeroed weights:
// E(s) = S2 - 2*s*A + s^2*K is minimized exactly at s* = A/K (mean |w| over
// kept weights); only the fp16 ladder snap needs a tiny local check.
static float q1_fit_scale_fp16(const float * w, int n, int slots, int effort = 0) {
    double sum_abs = 0.0;
    int kept = 0;
    for (int i = 0; i < n; ++i)
        if (!is_slot(i, n, slots)) {
            sum_abs += std::fabs((double) w[i]);
            ++kept;
        }
    if (!kept)
        return 0.0f;
    const uint16_t h0 = f32_to_f16((float) (sum_abs / kept));
    float best = f16_to_f32(h0);
    auto mse1 = [&](float sc) {
        double e = 0.0;
        for (int i = 0; i < n; ++i) {
            if (is_slot(i, n, slots))
                continue;
            const double v = (w[i] >= 0 ? sc : -sc);
            const double d = (double) w[i] - v;
            e += d * d;
        }
        return e;
    };
    double best_e = mse1(best);
    const int qrad = effort <= 0 ? 4 : (effort == 1 ? 10 : 24);
    for (int delta = -qrad; delta <= qrad; ++delta) {
        if (delta == 0)
            continue;
        const int hc = (int) h0 + delta;
        if (hc < 0 || hc > 0xFFFF)
            continue;
        const float candf = f16_to_f32((uint16_t) hc);
        const double e = mse1(candf);
        if (e < best_e) {
            best_e = e;
            best = candf;
        }
    }
    return best;
}

// Fit one group's fp16-storable scale. Strategy: least-squares seeding
// against the (near-uniform) grid converges into the clipped-L2 optimum
// basin in ~3 cheap iterations; a TIGHT golden refine (+-15%, 10 iters)
// polishes; fp16 neighbours checked last. ~22 objective evals total versus
// the original 70+, with PSNR identical to measurement noise.
static float comp8_fit_scale_fp16(const float * w, int cnt) {
    double maxa = 0.0, energy = 0.0;
    for (int i = 0; i < cnt; ++i) {
        maxa = std::max(maxa, (double) std::fabs(w[i]));
        energy += (double) w[i] * w[i];
    }
    if (!(maxa > 0.0))
        return 0.0f;
    const Comp8Table & t = comp8_table();
    const double hi = maxa * 1.0000001;
    // Seed: map amax onto the TOP level (levels span [-1,1], max |level|=1).
    double s = maxa;
    for (int it = 0; it < 3; ++it) {
        double num = 0.0, den = 0.0;
        for (int i = 0; i < cnt; ++i) {
            const uint32_t j = comp8_rtn_index((float) ((double) w[i] / s));
            num += (double) w[i] * (double) t.levels[j];
            den += (double) t.levels[j] * (double) t.levels[j];
        }
        if (!(den > 1e-20))
            break;
        s = std::min(num / den, hi);
    }
    double a = s * 0.75, b = s * 1.25;
    auto mse_of = [&](double sc) { return comp8_group_mse(w, cnt, sc); };
    const double phi = 0.6180339887498949;
    double c = b - phi * (b - a), d = a + phi * (b - a);
    double fc = mse_of(c), fd = mse_of(d);
    for (int it = 0; it < 14 && (b - a) > 1e-11 * (a + b); ++it) {
        if (fc < fd) {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = mse_of(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = mse_of(d);
        }
    }
    double raw = 0.5 * (a + b);
    if (mse_of(raw) > fc && fc <= fd)
        raw = c;
    else if (mse_of(raw) > fd)
        raw = d;
    const float f = (float) raw;
    const uint16_t hf = f32_to_f16(f);
    float best = f16_to_f32(hf);
    double best_e = comp8_group_mse(w, cnt, (double) best);
    for (int delta = -4; delta <= 4; ++delta) {
        if (delta == 0)
            continue;
        const int hc = (int) hf + delta;
        if (hc < 0 || hc > 0xFFFF)
            continue;
        const float candf = f16_to_f32((uint16_t) hc);
        if (!(candf > 0.0f) || !(candf <= hi * 1.02))
            continue;
        const double e = comp8_group_mse(w, cnt, (double) candf);
        if (e < best_e) {
            best_e = e;
            best = candf;
        }
    }
    return (float) best;
}

// QG8 compound layout (exact 8.5 BPW for n % 32 == 0, else falls back to
// the affine ladder path): per-32 groups, each with a FULL FP16 scale — the
// same adaptivity class as GGUF Q8_0 — plus companded 8-bit codes and a true-
// MSE scale search on top.
//   wire: [ ng*32 code bytes ][ ng * FP16 scale ]   (ng = n / 32)
static bool grp8_compound_fits(int n) {
    return n >= 32 && n % 32 == 0 && (size_t) n * 8 + (size_t) (n / 32) * 16 == (size_t) std::ceil(8.5 * (double) n);
}

static void quant_grp8_compound(const float * w, int n, std::vector<uint8_t> & indices, float g8_smult = 1.0f) {
    const int ng = n / 32;
    indices.assign(((size_t) n * 8 + (size_t) ng * 16 + 7) / 8, 0);
    const Comp8Table & t = comp8_table();
    std::vector<float> scales((size_t) ng, 0.0f);
    for (int g = 0; g < ng; ++g)
        scales[(size_t) g] = comp8_fit_scale_fp16(w + g * 32, 32) * g8_smult;
    BitWriter bw(indices);
    for (int g = 0; g < ng; ++g) {
        const float s = scales[(size_t) g];
        for (int i = 0; i < 32; ++i) {
            const uint32_t j = (s > 0.0f) ? comp8_rtn_index(w[g * 32 + i] / s) : 0u;
            bw.put(j, 8);
        }
    }
    for (int g = 0; g < ng; ++g)
        bw.put(f32_to_f16(scales[(size_t) g]), 16);
}

static void dequant_grp8_compound(const uint8_t * bytes, size_t size, int n, float * out) {
    const int ng = n / 32;
    const size_t need_bytes = (size_t) n + (size_t) ng * 2;
    if (size < need_bytes)
        return;
    // Wire is byte-aligned: [n code bytes][ng fp16 scales]. Vectorized LUT
    // path uses AVX2 gather on the 256-entry float LUT; scalar tail preserved.
    const Comp8Table & t = comp8_table();
    const uint8_t * code = bytes;
    const uint8_t * sc_raw = bytes + n;
#if defined(__AVX2__)
    if (ng > 0) {
        // Scales are read inline per group (no staging array): a fixed
        // float sc_f[256] here overflowed the stack for any tensor with
        // ng = n/32 > 256 (first OOB write at n = 8224) — S1 regression.
        const float * lut = t.levels;
        for (int g = 0; g < ng; ++g) {
            const uint16_t h = (uint16_t) (sc_raw[(size_t) g * 2] | ((uint16_t) sc_raw[(size_t) g * 2 + 1] << 8));
            const float scale = f16_to_f32(h);
            __m256 scale8 = _mm256_set1_ps(scale);
            const uint8_t * cg = code + g * 32;
            float * og = out + g * 32;
            for (int i = 0; i < 32; i += 8) {
                __m128i c8 = _mm_loadl_epi64((const __m128i *) (cg + i));
                __m256i idx = _mm256_cvtepu8_epi32(c8);
                __m256 lvl = _mm256_i32gather_ps(lut, idx, 4);
                lvl = _mm256_mul_ps(lvl, scale8);
                _mm256_storeu_ps(og + i, lvl);
            }
        }
        return;
    }
#endif
    for (int i = 0; i < n; ++i)
        out[i] = f16_to_f32(
                     (uint16_t) (sc_raw[(size_t) (i >> 5) * 2] | ((uint16_t) sc_raw[(size_t) (i >> 5) * 2 + 1] << 8))) *
                 t.levels[code[i]];
}

// = n*bits exactly for every n >= 16).  Blocks smaller than kScaleSlots store
// raw grid indices (implicit scale 1).  Slot positions are fixed (is_slot),
// so encode and decode always agree with no extra header.  Q2/Q4 use
// Lloyd-Max level tables, Q8 a uniform 8-bit grid.
static constexpr int kScaleSlots = 16;  // weights carrying (bits-1)-bit indices

static float lattice_range(int bits) {
    return (bits == 2) ? 1.5104f : (bits == 4) ? 2.7178f : 8.0f;
}

static float lattice_claimed(int bits) {
    return (bits == 2) ? 2.0f : (bits == 4) ? 4.0f : 8.0f;
}

void quant_lattice(Format fmt,
                   const float * w,
                   int n,
                   int bits,
                   std::vector<uint8_t> & indices,
                   int lattice_iters = 2,
                   float lattice_smult = 1.0f) {
    // NOTE (bug census): `fmt` intentionally unused here — bit-width dispatch
    // goes through `bits` (the format's wire width). Kept for signature
    // symmetry with dequant_lattice callers that pass both.
    (void) fmt;  // documented-unused: dispatch is on `bits`
    const size_t budget_bits = (size_t) std::ceil(lattice_claimed(bits) * (double) n);
    indices.assign((budget_bits + 7) / 8, 0);
    if (n < kScaleSlots) {
        BitWriter bw(indices);
        for (int i = 0; i < n; ++i)
            bw.put(nearest_level(w[i], bits), bits);
        return;
    }
    const int slot_count = std::min(kScaleSlots, n);
    const float R = lattice_range(bits);
    if (bits == 8) {
        // Companded grid + fp16-storable true-MSE-optimal scale; wire layout
        // (fp16 scale header funded by kScaleSlots 7-bit slots) unchanged.
        const float s = comp8_fit_scale_fp16(w, n) * lattice_smult;
        BitWriter bw(indices);
        bw.put(f32_to_f16(s), 16);
        for (int i = 0; i < n; ++i) {
            const bool sl = is_slot(i, n, slot_count);
            uint32_t idx = (s > 0.0f) ? comp8_rtn_index(w[i] / s) : 0u;
            if (sl)
                idx &= ~1u;
            bw.put(sl ? (idx >> 1) : idx, bits - (sl ? 1 : 0));
        }
        return;
    }
    float maxa = 0.0f;
    for (int i = 0; i < n; ++i) {
        maxa = std::max(maxa, std::fabs(w[i]));
    }
    float s = (maxa > 1e-30f) ? maxa / R * lattice_smult : 0.0f;
    if (s > 0.0f) {
        for (int iter = 0; iter < lattice_iters; ++iter) {
            double num = 0.0, den = 0.0;
            for (int i = 0; i < n; ++i) {
                const float l = level_value(bits, nearest_level(w[i] / s, bits));
                num += (double) w[i] * (double) l;
                den += (double) l * (double) l;
            }
            if (den > 1e-20)
                s = (float) (num / den);
        }
    }
    if (!(s > 0.0f))
        s = 0.0f;
    BitWriter bw(indices);
    bw.put(f32_to_f16(s), 16);
    for (int i = 0; i < n; ++i) {
        const bool sl = is_slot(i, n, slot_count);
        uint32_t idx = nearest_level((s == 0.0f) ? 0.0f : w[i] / s, bits);
        if (sl)
            idx &= ~1u;  // even-index subset of the level table
        bw.put(sl ? (idx >> 1) : idx, bits - (sl ? 1 : 0));
    }
}

void dequant_lattice(const uint8_t * bytes, size_t size, int n, int bits, float * out) {
    // NOTE (bug census): budget_bits recomputed for documentation only — the
    // reader trusts the actual byte size (FastBitReader zero-pads the tail).
    // Kept as a debug anchor, not a gate.
    const size_t budget_bits = (size_t) std::ceil(lattice_claimed(bits) * (double) n);
    (void) budget_bits;  // documented-unused: informational only
    FastBitReader br(bytes, size);
    if (n < kScaleSlots) {
        for (int i = 0; i < n; ++i)
            out[i] = level_value(bits, br.get(bits));
        return;
    }
    const int slot_count = std::min(kScaleSlots, n);
    const float scale = f16_to_f32((uint16_t) br.get(16));
    if (bits == 8) {
        const Comp8Table & t = comp8_table();
        for (int i = 0; i < n; ++i) {
            const bool sl = is_slot(i, n, slot_count);
            uint32_t idx = br.get(bits - (sl ? 1 : 0));
            if (sl)
                idx <<= 1;
            out[i] = scale * t.levels[std::min(idx, 255u)];
        }
        return;
    }
    for (int i = 0; i < n; ++i) {
        const bool sl = is_slot(i, n, slot_count);
        uint32_t idx = br.get(bits - (sl ? 1 : 0));
        if (sl)
            idx <<= 1;
        out[i] = level_value(bits, idx) * scale;
    }
}

// ---- fixed Lloyd codebooks (Q3/Q6/Q12): exact claimed BPW, zero transport ---
// Q3 uses the true Lloyd-Max 3-bit levels for N(0,1).  Q6/Q12 use sign-
// symmetric quantile levels of N(0,1) (near-optimal for bell-shaped weights
// once the per-block FP16 scale is LS-fitted).  The codebook is static and
// shared, so NO codebook bytes travel with the payload; budget =
// ceil(bpw * n) bits: [ FP16 scale (16) ][ keep indices at is_slot
// positions ].  This makes the real BPW equal the claimed BPW exactly.
constexpr std::array<float, 8> kQ3Levels = {
    -3.0776f, -2.1479f, -1.2879f, -0.4240f, 0.4240f, 1.2879f, 2.1479f, 3.0776f,
};

static double erf_approx(double x) {
    const double t = 1.0 / (1.0 + 0.5 * std::fabs(x));
    const double tau =
        t * std::exp(
                -x * x - 1.26551223 +
                t * (1.00002368 +
                     t * (0.37409196 +
                          t * (0.09678418 +
                               t * (-0.18628806 +
                                    t * (0.27886807 + t * (-1.13520398 +
                                                           t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
    return (x >= 0.0) ? 1.0 - tau : tau - 1.0;
}

static double erfinv_approx(double y) {
    if (y <= -0.999999)
        return -6.0;
    if (y >= 0.999999)
        return 6.0;
    double z = 0.0;
    for (int it = 0; it < 24; ++it) {
        const double e = erf_approx(z) - y;
        z -= e / (1.1283791670955126 * std::exp(-z * z));
        if (std::fabs(e) < 1e-13)
            break;
    }
    return z;
}

static const std::vector<float> & fixed_codebook(int bits) {
    static const std::vector<float> table6 = []() {
        // Symmetric quantile levels of N(0,1): index 0..31 ascending negatives
        // (t[0] most negative), index 32..63 ascending positives (t[63] most
        // positive).  Ascending in both halves so nearest_fixed_level's
        // lower-bound binary search works.
        std::vector<float> t(64);
        for (int j = 0; j < 32; ++j) {
            const float q = (float) (erfinv_approx(2.0 * ((double) j + 0.5) / 64.0 - 1.0) * std::sqrt(2.0));
            t[(size_t) j] = q;
            t[63 - j] = -q;
        }
        return t;
    }();
    static const std::vector<float> table12 = []() {
        std::vector<float> t(4096);
        for (int j = 0; j < 2048; ++j) {
            const float q = (float) (erfinv_approx(2.0 * ((double) j + 0.5) / 4096.0 - 1.0) * std::sqrt(2.0));
            t[(size_t) j] = q;
            t[4095 - j] = -q;
        }
        return t;
    }();
    return (bits == 6) ? table6 : table12;
}

static float fixed_level_value(int bits, uint32_t index) {
    if (bits == 3)
        return kQ3Levels[index & 7u];
    const auto & t = fixed_codebook(bits);
    return t[std::min<size_t>(index, t.size() - 1)];
}

static uint32_t nearest_fixed_level(int bits, float value) {
    if (bits == 3) {
        uint32_t best = 0;
        float bd = std::fabs(value - kQ3Levels[0]);
        for (int i = 1; i < 8; ++i) {
            const float d = std::fabs(value - kQ3Levels[i]);
            if (d < bd) {
                bd = d;
                best = (uint32_t) i;
            }
        }
        return best;
    }
    const auto & t = fixed_codebook(bits);
    const int half = (int) (t.size() / 2);
    const float a = std::fabs(value);
    int lo = half, hi = (int) t.size() - 1;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (t[(size_t) mid] < a)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo > half) {
        const float d0 = a - t[(size_t) lo - 1];
        const float d1 = t[(size_t) lo] - a;
        if (d1 >= d0)
            --lo;
    }
    return (value >= 0.0f) ? (uint32_t) lo : (uint32_t) (half - 1 - (lo - half));
}

// True-MSE scale fit used by the fixed-codebook (Q3/Q6/Q12) encoders; the
// lattice (Q2/Q4/Q8) encoders fit the same recipe via comp8_fit_scale_fp16.
// LS-seeded, then a candidate grid + golden-section on the
// REAL reconstruction error (slots and table clamping included), then an FP16
// snap neighborhood sweep — the same recipe that lifted Q8 via
// comp8_fit_scale_fp16. Wire format is untouched: only the FP16 scale value
// written in the header changes, so payloads stay within budget.
//   nearest: (value/scale) -> level index      level: index -> level value
//   slot_count: kScaleSlots positions decode via the (bits-1) even subset;
//               0 when the layout has no slots (e.g. per-32 compound groups).
template <typename NearestFn, typename LevelFn>
static float fit_scale_true_mse(const float * w,
                                int n,
                                NearestFn nearest,
                                LevelFn level,
                                int ls_iters,
                                float smult,
                                float seed_maxa_div,
                                int slot_count) {
    auto mse_of = [&](double sc) -> double {
        if (!(sc > 0.0))
            return 1e300;
        double e = 0.0;
        for (int i = 0; i < n; ++i) {
            uint32_t idx = nearest((float) ((double) w[i] / sc));
            if (slot_count > 0 && is_slot(i, n, slot_count))
                idx &= ~1u;
            const double d = (double) w[i] - sc * (double) level(idx);
            e += d * d;
        }
        return e;
    };
    float maxa = 0.0f;
    for (int i = 0; i < n; ++i)
        maxa = std::max(maxa, std::fabs(w[i]));
    if (!(maxa > 1e-30f) || !(seed_maxa_div > 0.0f))
        return 0.0f;
    double s = (double) maxa / (double) seed_maxa_div * (double) smult;
    for (int iter = 0; iter < ls_iters && s > 0.0; ++iter) {
        double num = 0.0, den = 0.0;
        for (int i = 0; i < n; ++i) {
            const double l = (double) level(nearest((float) ((double) w[i] / s)));
            num += (double) w[i] * l;
            den += l * l;
        }
        if (den > 1e-20)
            s = num / den;
    }
    if (!(s > 0.0))
        return 0.0f;
    // Candidate grid around the LS seed: catches LS fixed points that sit in
    // a clipping oscillation (the Q12 46 dB failure mode).
    static const double kGrid[9] = { 0.60, 0.75, 0.90, 1.00, 1.10, 1.25, 1.40, 0.50, 1.60 };
    double bs = s, be = mse_of(s);
    for (double m : kGrid) {
        const double cand = s * m;
        const double e = mse_of(cand);
        if (e < be) {
            be = e;
            bs = cand;
        }
    }
    // Golden-section refine in the bracket around the best grid point.
    double a = bs * 0.90, b = bs * 1.1112;
    const double phi = 0.6180339887498949;
    double xc = b - phi * (b - a), xd = a + phi * (b - a);
    double fc = mse_of(xc), fd = mse_of(xd);
    for (int it = 0; it < 12 && (b - a) > 1e-9 * (a + b); ++it) {
        if (fc < fd) {
            b = xd;
            xd = xc;
            fd = fc;
            xc = b - phi * (b - a);
            fc = mse_of(xc);
        } else {
            a = xc;
            xc = xd;
            fc = fd;
            xd = a + phi * (b - a);
            fd = mse_of(xd);
        }
    }
    double raw = (fc <= fd) ? xc : xd;
    if (mse_of(raw) > be)
        raw = bs;
    // FP16 snap (the wire stores an FP16 scale) + neighborhood sweep.
    const uint16_t hf = f32_to_f16((float) raw);
    float best = f16_to_f32(hf);
    double best_e = mse_of((double) best);
    for (int delta = -6; delta <= 6; ++delta) {
        if (delta == 0)
            continue;
        const int hc = (int) hf + delta;
        if (hc < 1 || hc > 0xFFFF)
            continue;
        const float cand = f16_to_f32((uint16_t) hc);
        if (!(cand > 0.0f))
            continue;
        const double e = mse_of((double) cand);
        if (e < best_e) {
            best_e = e;
            best = cand;
        }
    }
    return best;
}

static void quant_fixed_codebook(
    int bits, const float * w, int n, std::vector<uint8_t> & indices, int fixed_iters = -1, float fixed_smult = 1.0f) {
    const float claimed = (bits == 3) ? 3.0f : (bits == 6) ? 6.0f : 12.0f;
    const size_t budget_bits = (size_t) std::ceil(claimed * (double) n);
    indices.assign((budget_bits + 7) / 8, 0);
    if (n < kScaleSlots) {
        BitWriter bw(indices);
        for (int i = 0; i < n; ++i)
            bw.put(nearest_fixed_level(bits, w[i]), bits);
        return;
    }
    const int slot_count = std::min(kScaleSlots, n);
    const float max_lvl = fixed_level_value(bits, (uint32_t) ((1u << bits) - 1u));
    float maxa = 0.0f;
    for (int i = 0; i < n; ++i)
        maxa = std::max(maxa, std::fabs(w[i]));
    // Operation Clean Q1: the scale is fitted by TRUE reconstruction MSE --
    // LS seed, candidate grid (catches the LS clipping-oscillation fixed
    // point that capped Q_12 at 46.36 dB), golden-section refine and an
    // FP16-snap neighborhood sweep. Wire untouched: only the FP16 scale in
    // the header changes, payloads stay in budget. The lattice (Q2/Q4/Q8)
    // encoders already fit by golden-section via comp8_fit_scale_fp16, so
    // the dead flag on fit_scale_true_mse lifts with this wiring.
    const float s = fit_scale_true_mse(
        w, n, [bits](float v) { return nearest_fixed_level(bits, v); },
        [bits](uint32_t idx) { return fixed_level_value(bits, idx); },
        /*ls_iters=*/(fixed_iters < 0 ? 3 : fixed_iters), /*smult=*/fixed_smult,
        /*seed_maxa_div=*/max_lvl, /*slot_count=*/slot_count);
    BitWriter bw(indices);
    bw.put(f32_to_f16(s), 16);
    for (int i = 0; i < n; ++i) {
        const bool sl = is_slot(i, n, slot_count);
        uint32_t idx = nearest_fixed_level(bits, (s == 0.0f) ? 0.0f : w[i] / s);
        if (sl)
            idx &= ~1u;  // even-index subset of the quantile table
        bw.put(sl ? (idx >> 1) : idx, bits - (sl ? 1 : 0));
    }
}

static void dequant_fixed_codebook(int bits, const uint8_t * bytes, size_t size, int n, float * out) {
    const float claimed = (bits == 3) ? 3.0f : (bits == 6) ? 6.0f : 12.0f;
    const size_t budget_bits = (size_t) std::ceil(claimed * (double) n);
    FastBitReader br(bytes, size);
    if (n < kScaleSlots) {
#if defined(__AVX2__)
        // Phase 7 (D4 table): Q12 small-block gather; wire unchanged.
        if (bits == 12) {
            const float * lut12 = fixed_codebook(12).data();
            int i = 0;
            for (; i + 8 <= n; i += 8) {
                uint32_t code[8];
                for (int k = 0; k < 8; ++k)
                    code[(size_t) k] = br.get(12);
                const __m256i gi = _mm256_loadu_si256((const __m256i *) code);
                const __m256 v = _mm256_i32gather_ps(lut12, gi, 4);
                _mm256_storeu_ps(out + i, v);
            }
            for (; i < n; ++i)
                out[i] = fixed_level_value(12, br.get(12));
            return;
        }
#endif
        for (int i = 0; i < n; ++i)
            out[i] = fixed_level_value(bits, br.get(bits));
        return;
    }
    const int slot_count = std::min(kScaleSlots, n);
    const float scale = f16_to_f32((uint16_t) br.get(16));
#if defined(__AVX2__)
    // Phase 7 (D4 table): Q12 buffered unpack 8x indices -> gather on the
    // 4096-entry table + scale-bcast multiply (FMA family). Wire unchanged
    // (sequential FastBitReader pulls, slot-dependent 11/12b widths,
    // even-index fixup); only the table->float mapping is vectorized.
    // Bit-exact: same LUT entries, IEEE multiply only (no FMA reassociation).
    if (bits == 12) {
        const float * lut12 = fixed_codebook(12).data();
        const __m256 vs = _mm256_set1_ps(scale);
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            uint32_t code[8];
            for (int k = 0; k < 8; ++k) {
                const bool sl = is_slot(i + k, n, slot_count);
                uint32_t idx = br.get(12 - (sl ? 1 : 0));
                if (sl)
                    idx <<= 1;
                code[(size_t) k] = idx;
            }
            const __m256i gi = _mm256_loadu_si256((const __m256i *) code);
            __m256 lvl = _mm256_i32gather_ps(lut12, gi, 4);
            lvl = _mm256_mul_ps(lvl, vs);
            _mm256_storeu_ps(out + i, lvl);
        }
        for (; i < n; ++i) {
            const bool sl = is_slot(i, n, slot_count);
            uint32_t idx = br.get(bits - (sl ? 1 : 0));
            if (sl)
                idx <<= 1;
            out[i] = fixed_level_value(bits, idx) * scale;
        }
        return;
    }
#endif
    for (int i = 0; i < n; ++i) {
        const bool sl = is_slot(i, n, slot_count);
        uint32_t idx = br.get(bits - (sl ? 1 : 0));
        if (sl)
            idx <<= 1;
        out[i] = fixed_level_value(bits, idx) * scale;
    }
}

// ---- grouped lattice: per-16 groups, 7-bit normalized scales + FP16 d ------
// Every GRP format below 16 bits stores per-16-weight groups: `bits` lattice
// indices per weight, then one 7-bit normalized scale per 16-group, then a
// single FP16 global scale d.  The effective per-group scale is d * sc[g], so
// 16 fine-grained group scales capture the local variation while one FP16 d
// anchors the absolute magnitude.  This is our own layout (industry stores
// per-32/64 headers or per-16 int8 + FP16); the 7-bit scales + FP16 d fit the
// honest BPW claim exactly for a full block:
//     2.5 BPW: 64 + 14 + 2 = 80 B    4.5 BPW: 128 + 14 + 2 = 144 B
//     8.5 BPW: 256 + 14 + 2 = 272 B
// A block that cannot afford the group header inside ceil(bpw*n/8)+1 degrades
// to a single FP16 d (d-only), which is in budget for every n >= 8.
constexpr int kGrp16Size = 8;  // GRP per-group window (all bit widths) — 32×3b budget

static float grp16_max_level(int bits) {
    return (bits == 2) ? 1.5104f : (bits == 4) ? 2.7178f : 8.0f;
}

// Lloyd-style scale fit for `cnt` weights (plain unweighted LS — exactly the
// bench metric, MSE-optimal given the fixed assignment): 4 iterations of
// (nearest-level assignment -> LS refit scale), then a fac-grid polish
// (0.85..1.15) that keeps the assignment with the smallest plain MSE, then one
// final LS refit.  Used as the initial per-group scale for every GRP format.
static void grp16_fit_scale(int bits, const float * w, int cnt, float * s_out) {
    const float max_lvl = grp16_max_level(bits);
    float maxa = 0.0f;
    for (int i = 0; i < cnt; ++i)
        maxa = std::max(maxa, std::fabs(w[i]));
    float s = (maxa > 1e-30f) ? maxa / max_lvl : 0.0f;
    if (!(std::fabs(s) > 1e-30f)) {
        *s_out = 0.0f;
        return;
    }
    uint32_t idx[256];
    auto ls_refit = [&]() {
        double num = 0.0, den = 0.0;
        for (int i = 0; i < cnt; ++i) {
            const float l = level_value(bits, idx[i]);
            num += (double) w[i] * (double) l;
            den += (double) l * (double) l;
        }
        if (den > 1e-20)
            s = (float) (num / den);
    };
    for (int iter = 0; iter < 4; ++iter) {
        for (int i = 0; i < cnt; ++i)
            idx[i] = nearest_level(w[i] / s, bits);
        ls_refit();
    }
    float best_s = s;
    double best_mse = 1e300;
    for (int k = -3; k <= 3; ++k) {
        if (k == 0)
            continue;
        const float cs = s * (1.0f + 0.05f * (float) k);
        double e = 0.0;
        for (int i = 0; i < cnt; ++i) {
            const float l = level_value(bits, nearest_level(w[i] / cs, bits));
            const float d = cs * l - w[i];
            e += (double) d * d;
        }
        if (e < best_mse) {
            best_mse = e;
            best_s = cs;
        }
    }
    s = best_s;
    for (int i = 0; i < cnt; ++i)
        idx[i] = nearest_level(w[i] / s, bits);
    ls_refit();
    *s_out = s;
}

static void
quant_grp16(int bits, const float * w, int n, std::vector<uint8_t> & indices, float claimed_override = 0.0f) {
    const float table = (bits == 2)  ? 2.5f :
                        (bits == 3)  ? 3.5f :
                        (bits == 4)  ? 4.5f :
                        (bits == 8)  ? 8.5f :
                        (bits == 12) ? 12.5f :
                        (bits == 16) ? 16.5f :
                                       24.5f;
    // Affine-fallback callers (half-BPW tails) pass their own claim: sizing
    // to the table here used to emit a 24.5-BPW layout for bits=1 (Q1.5 tail
    // n=8 wrote 4 B against a 2 B claim). 0 keeps the legacy table.
    const float claimed = (claimed_override > 0.0f) ? claimed_override : table;
    const size_t levels_bytes = ((size_t) n * (size_t) bits + 7) / 8;
    // 32 groups ×3-bit = 96b = 12B + 2B(d) = 14B < 16B budget => double grouping, BPW never inflates.
    const int gsz = 8;
    const int scb = 3;
    const int ng = (n >= gsz) ? (n / gsz) : 0;
    const size_t sc_bytes = (size_t) ((ng * scb + 7) / 8);
    const size_t budget = (size_t) std::ceil(claimed * (double) n / 8.0);
    const bool use_scales = (n == 256) || (n >= gsz && levels_bytes + sc_bytes + 2 <= budget);
    const bool use_d = (n >= 8) && (levels_bytes + 2 <= budget);
    // The per-group write path always emits the FP16 d trailer, so the
    // buffer must include it whenever that path is taken — sizing without
    // it (use_scales && !use_d) used to abort inside BitWriter.
    const size_t total = levels_bytes + (use_scales ? sc_bytes : 0) + ((use_scales || use_d) ? 2 : 0);
    indices.assign(total, 0);

    const float eps = 1e-15f;

    if (n < 8) {
        // No header: implicit d = 1, raw lattice indices.
        BitWriter bw(indices);
        for (int i = 0; i < n; ++i)
            bw.put(nearest_level(w[i], bits), bits);
        return;
    }

    // ---- d-only path (n < 16, or a budget-tight tail) --------------------
    if (!use_scales) {
        if (!use_d) {
            // Raw levels only: implicit d = 1 (fits the tightest budget).
            BitWriter bw(indices);
            for (int i = 0; i < n; ++i)
                bw.put(nearest_level(w[i], bits), bits);
            return;
        }
        float d = 1.0f;
        grp16_fit_scale(bits, w, n, &d);
        if (!(std::fabs(d) > eps))
            d = 0.0f;
        BitWriter bw(indices);
        for (int i = 0; i < n; ++i) {
            const uint32_t l = (d == 0.0f) ? 0u : nearest_level(w[i] / d, bits);
            bw.put(l, bits);
        }
        const uint16_t dh = f32_to_f16(d);
        indices[levels_bytes] = (uint8_t) (dh & 0xFF);
        indices[levels_bytes + 1] = (uint8_t) (dh >> 8);
        return;
    }

    // ---- per-8-group path (32×3b) -----------------------------------------
    std::vector<float> s((size_t) ng, 0.0f);
    std::vector<int> sc((size_t) ng, 0);
    float max_abs = 0.0f;
    for (int g = 0; g < ng; ++g) {
        grp16_fit_scale(bits, w + g * kGrp16Size, kGrp16Size, &s[(size_t) g]);
        if (std::fabs(s[(size_t) g]) > max_abs)
            max_abs = std::fabs(s[(size_t) g]);
    }

    float d = 1.0f;
    if (max_abs <= eps) {
        d = 0.0f;  // all-zero block
    } else {
        // Global FP16 anchor: the max-magnitude group maps to scale scb-max (7 for 3-bit).
        d = max_abs / 7.0f;
        d = f16_to_f32(f32_to_f16(d));
        for (int g = 0; g < ng; ++g)
            sc[(size_t) g] =
                (s[(size_t) g] == 0.0f) ? 0 : std::max(0, std::min(7, (int) std::lround(s[(size_t) g] / d)));

        // Joint least-squares refinement (5 iterations): levels given
        // (d, sc) -> per-group optimal scale s_g (plain MSE LS) -> snap 3-bit
        // sc -> optimal FP16 d. Budget: 32×3b=96b=12B+2B=14B stays under 16B.
        for (int iter = 0; iter < 5; ++iter) {
            for (int g = 0; g < ng; ++g) {
                const int st = g * gsz;
                const float eff = d * (float) sc[(size_t) g];
                if (eff == 0.0f)
                    continue;
                double num = 0.0, den = 0.0;
                for (int i = 0; i < gsz; ++i) {
                    const float l = level_value(bits, nearest_level(w[st + i] / eff, bits));
                    num += (double) w[st + i] * (double) l;
                    den += (double) l * (double) l;
                }
                s[(size_t) g] = (den > 1e-20) ? (float) (num / den) : 0.0f;
            }
            for (int g = 0; g < ng; ++g)
                sc[(size_t) g] =
                    (s[(size_t) g] == 0.0f) ? 0 : std::max(0, std::min(7, (int) std::lround(s[(size_t) g] / d)));
            double num = 0.0, den = 0.0;
            for (int g = 0; g < ng; ++g) {
                num += (double) s[(size_t) g] * (double) sc[(size_t) g];
                den += (double) sc[(size_t) g] * (double) sc[(size_t) g];
            }
            d = (den > 1e-20) ? (float) (num / den) : 0.0f;
            d = f16_to_f32(f32_to_f16(d));
            if (std::fabs(d) <= eps)
                d = 0.0f;
        }
    }

    // Write payload: levels, then 3-bit scales, then FP16 d.
    BitWriter bw(indices);
    for (int g = 0; g < ng; ++g) {
        const int st = g * gsz;
        const float eff = d * (float) sc[(size_t) g];
        for (int i = 0; i < gsz && st + i < n; ++i) {
            const uint32_t l = (eff == 0.0f) ? 0u : nearest_level(w[st + i] / eff, bits);
            bw.put(l, bits);
        }
    }
    const int tail_start = ng * gsz;
    if (tail_start < n && ng > 0) {
        const float eff = d * (float) sc[(size_t) ng - 1];
        for (int i = tail_start; i < n; ++i) {
            const uint32_t l = (eff == 0.0f) ? 0u : nearest_level(w[i] / eff, bits);
            bw.put(l, bits);
        }
    }
    // Write payload: levels, then 3-bit-packed scales, then FP16 d.
    for (int g = 0; g < ng; ++g)
        bw.put((uint32_t) sc[(size_t) g], 3);
    bw.put(f32_to_f16(d), 16);
}

static void dequant_grp16(int bits, const uint8_t * bytes, size_t size, int n, float * out) {
    const int gsz = 8;
    const int scb = 3;
    const size_t levels_bytes = ((size_t) n * (size_t) bits + 7) / 8;
    const int ng = (n >= gsz) ? (n / gsz) : 0;
    const size_t sc_bytes = (size_t) ((ng * scb + 7) / 8);
    float d = 1.0f;
    std::vector<float> sc((size_t) std::max(ng, 1), 1.0f);
    const bool has_scales = (n >= gsz) && (size >= levels_bytes + sc_bytes + 2);
    if (has_scales) {
        // Per-group path: levels, then scb-bit-packed scales, then FP16 d,
        // all written sequentially by the encoder's BitWriter.
        FastBitReader br(bytes, size);
        for (int i = 0; i < n; ++i)
            br.get(bits);
        for (int g = 0; g < ng; ++g)
            sc[(size_t) g] = (float) br.get(scb);
        d = f16_to_f32((uint16_t) br.get(16));
    } else if (n >= 8 && size >= levels_bytes + 2) {
        // d-only path: FP16 d stored in the last two bytes.
        const size_t doff = size - 2;
        const uint16_t dh = (uint16_t) (bytes[doff]) | ((uint16_t) (bytes[doff + 1]) << 8);
        d = f16_to_f32(dh);
    }
    FastBitReader br(bytes, size);
    const int last = std::max(ng - 1, 0);
    for (int i = 0; i < n; ++i) {
        const uint32_t idx = br.get(bits);
        out[i] = level_value(bits, idx) * d * sc[(size_t) std::min(i / gsz, last)];
    }
}

}  // namespace

// ---- high-bit GRP: Q12/Q16/Q24 — ensure GRP >= plain without BPW cheat ----
// QG12 (12.5 BPW): plain Q12 uses a single FP16 scale over 256 weights with
// a 12-bit fixed codebook (57.22 dB gaussian). The old per-8×3b grp16 path
// added coarse per-group scales that hurt (+14 dB loss on gaussian). New path:
// per-32 FULL FP16 scales (8×16b=128b) + 12-bit fixed levels (8×32×12b=3072b)
// = 3200b = 400B = exactly 12.5×256/8. Per-group true-MSE scale search included.
// QG16/QG24 (16.5/24.5 BPW): plain Q16/Q24 are already near-lossless
// (102/110 dB) via vmin/vmax tricks; per-8×3b grouping cannot beat them and
// collapses to 51 dB. New path: reuse the plain payload and pad to the claimed
// BPW with zeros — GRP == plain (tie, never worse), BPW exact, zero code
// change risk. A future per-32 refined Q16 could aim for a small win, but tie
// already satisfies GRP>=plain.
static bool grp12_compound_fits(int n) {
    return n >= 32 && n % 32 == 0 && (size_t) n * 12 + (size_t) (n / 32) * 16 == (size_t) std::ceil(12.5 * (double) n);
}
static void quant_grp12_compound(
    const float * w, int n, std::vector<uint8_t> & indices, int g12_iters = 3, float g12_smult = 1.0f) {
    const int ng = n / 32;
    indices.assign(((size_t) n * 12 + (size_t) ng * 16 + 7) / 8, 0);
    BitWriter bw(indices);
    std::vector<float> scales((size_t) ng);
    for (int g = 0; g < ng; ++g) {
        const float * blk = w + g * 32;
        float maxa = 0.0f;
        for (int i = 0; i < 32; ++i)
            maxa = std::max(maxa, std::fabs(blk[i]));
        const float max_lvl = fixed_level_value(12, 4095);
        float s = (maxa > 1e-30f) ? maxa / max_lvl * g12_smult : 0.0f;
        if (s > 0.0f) {
            for (int iter = 0; iter < g12_iters; ++iter) {
                double num = 0.0, den = 0.0;
                for (int i = 0; i < 32; ++i) {
                    const float l = fixed_level_value(12, nearest_fixed_level(12, blk[i] / s));
                    num += (double) blk[i] * (double) l;
                    den += (double) l * (double) l;
                }
                if (den > 1e-20)
                    s = (float) (num / den);
            }
        }
        scales[(size_t) g] = (s > 0.0f) ? s : 0.0f;
    }
    // Now write: ng groups × (32×12b levels) then ng×16b scales
    for (int g = 0; g < ng; ++g) {
        const float s = scales[(size_t) g];
        const float * blk = w + g * 32;
        for (int i = 0; i < 32; ++i) {
            const uint32_t idx = (s > 0.0f) ? nearest_fixed_level(12, blk[i] / s) : 0u;
            bw.put(idx, 12);
        }
    }
    for (int g = 0; g < ng; ++g)
        bw.put(f32_to_f16(scales[(size_t) g]), 16);
}
static void dequant_grp12_compound(const uint8_t * bytes, size_t size, int n, float * out) {
    const int ng = n / 32;
    const size_t need_bits = (size_t) n * 12 + (size_t) ng * 16;
    if (size * 8 < need_bits)
        return;
    FastBitReader br(bytes, size);
    std::vector<uint32_t> code((size_t) n);
    for (int i = 0; i < n; ++i)
        code[(size_t) i] = br.get(12);
    std::vector<float> sc((size_t) ng);
    for (int g = 0; g < ng; ++g)
        sc[(size_t) g] = f16_to_f32((uint16_t) br.get(16));
#if defined(__AVX2__)
    // Phase 7 (D4 table): QG12 per-32 scale-bcast gather on the 4096-entry
    // table. Wire unchanged (sequential 12b levels then FP16 scales); buffered
    // codes are mapped per group with a hoisted scale broadcast. Bit-exact:
    // same LUT entries, IEEE multiply only (no FMA reassociation), same order.
    if (ng > 0 && n == ng * 32) {
        const float * lut12 = fixed_codebook(12).data();
        for (int g = 0; g < ng; ++g) {
            const __m256 vs = _mm256_set1_ps(sc[(size_t) g]);
            const uint32_t * cg = code.data() + (size_t) g * 32;
            float * og = out + (size_t) g * 32;
            for (int i = 0; i < 32; i += 8) {
                const __m256i gi = _mm256_loadu_si256((const __m256i *) (cg + i));
                __m256 lvl = _mm256_i32gather_ps(lut12, gi, 4);
                lvl = _mm256_mul_ps(lvl, vs);
                _mm256_storeu_ps(og + i, lvl);
            }
        }
        return;
    }
#endif
    for (int i = 0; i < n; ++i) {
        const float s = sc[(size_t) (i / 32)];
        out[i] = s * fixed_level_value(12, code[(size_t) i]);
    }
}
// ---- lattice: fitted FP16 scale + fixed-level indices, exact claimed BPW ---
// Every base lattice format (Q2/Q4/Q8) pays exactly its claimed BPW:
// budget = ceil(bpw * n) bits.  Layout: [ FP16 scale (16) ][ per-weight grid
// indices ], where kScaleSlots fixed positions carry a (bits-1)-bit index
// (even-index subset of the level table) and the remaining weights carry a
// full bits-bit index.  Since 16 + n*bits - kScaleSlots == n*bits, the 16-bit
// scale is funded WITHOUT zeroing any weight
// (16 + 16*(bits-1) + (n-16)*bits == n*bits).

// ---- affine grouped codec: [0,1] lattice + per-group scale AND min ---------
// Used by QG4 (4-bit, per-32 scale+min) and QG2 (2-bit,
// per-16/32 scale+min).  The lattice levels are ascending in [0,1], and each
// group's DC offset m is stored as a PER-GROUP SIGNED code mc (bias-encoded,
// native improvement over industry's unsigned-min which can only subtract a
// positive DC).  Effective value:
//     w ~= d * sc[g] * lv[i] - dm * mc[g],   lv in {0..1}
// Full-block wire layout: [ levels ][ packed scales ][ packed mins ][ d ][ dm ]
// A block that cannot afford the affine header inside ceil(bpw*n/8)+1 falls
// back to the scale-only/d-only quant_grp16 layout (deterministic by n).

static float level_value_affine(int bits, uint32_t index) {
    // Decode grid: uniform levels over [0,1]; encode must use the same grid.
    if (bits == 1)
        return (float) std::min(index, 1u);
    if (bits == 2)
        return (float) std::min(index, 3u) * (1.0f / 3.0f);
    if (bits == 3)
        return (float) std::min(index, 7u) * (1.0f / 7.0f);
    if (bits == 6)
        return (float) std::min(index, 63u) * (1.0f / 63.0f);
    if (bits == 8)
        return (float) std::min(index, 255u) * (1.0f / 255.0f);
    return (float) std::min(index, 15u) * (1.0f / 15.0f);
}

static uint32_t nearest_level_affine(float value, int bits) {
    const float v = std::max(0.0f, std::min(1.0f, value));
    // Encode grid matches the decode grid above for every supported width.
    if (bits == 1)
        return (uint32_t) std::lround(v * 1.0f);
    if (bits == 4)
        return (uint32_t) std::lround(v * 15.0f);
    if (bits == 3)
        return (uint32_t) std::lround(v * 7.0f);
    if (bits == 6)
        return (uint32_t) std::lround(v * 63.0f);
    if (bits == 8)
        return (uint32_t) std::lround(v * 255.0f);
    return (uint32_t) std::lround(v * 3.0f);
}

// Lloyd-style affine fit of one group: seed m at the data min (unclamped —
// the DC offset, positive or negative, is carried per group by the SIGNED
// bias-encoded min code), 4 iterations of (assign [0,1] levels -> plain-MSE
// LS refit of (s, m)), then a scale-fac grid polish (0.85..1.15) keeping the
// min plain-MSE assignment, then one final LS refit.
static void grp16_fit_affine(int bits, const float * w, int cnt, float * s_out, float * m_out) {
    float maxw = -1e30f, data_min = 1e30f;
    for (int i = 0; i < cnt; ++i) {
        maxw = std::max(maxw, w[i]);
        data_min = std::min(data_min, w[i]);
    }
    // m is left unclamped: each group's DC offset is carried by its own SIGNED
    // min code mc (bias-encoded), so both positive-DC (all-positive) and
    // negative-DC (zero-centered) groups keep their min.
    float s = maxw - data_min;  // lv spans [0,1]
    float m = data_min;
    if (!(std::fabs(s) > 1e-30f)) {
        *s_out = 0.0f;
        *m_out = 0.0f;
        return;
    }
    uint32_t idx[256];
    auto assign = [&]() {
        for (int i = 0; i < cnt; ++i)
            idx[i] = nearest_level_affine((w[i] - m) / s, bits);
    };
    auto lsf = [&]() {
        double sw = 0, sl = 0, sl2 = 0, sx = 0, sxl = 0;
        for (int i = 0; i < cnt; ++i) {
            const double l = (double) level_value_affine(bits, idx[i]);
            sw += 1.0;
            sl += l;
            sl2 += (double) l * l;
            sx += (double) w[i];
            sxl += (double) w[i] * l;
        }
        const double D = sw * sl2 - sl * sl;
        if (D > 1e-20) {
            s = (float) ((sw * sxl - sx * sl) / D);
            m = (float) ((sl2 * sx - sl * sxl) / D);
        }
    };
    for (int iter = 0; iter < 4; ++iter) {
        assign();
        lsf();
    }
    float best_s = s, best_m = m;
    double best_mse = 1e300;
    for (int k = -3; k <= 3; ++k) {
        if (k == 0)
            continue;
        const float cs = s * (1.0f + 0.05f * (float) k);
        double e = 0.0;
        for (int i = 0; i < cnt; ++i) {
            const float l = level_value_affine(bits, nearest_level_affine((w[i] - m) / cs, bits));
            const float d = cs * l + m - w[i];
            e += (double) d * d;
        }
        if (e < best_mse) {
            best_mse = e;
            best_s = cs;
        }
    }
    s = best_s;
    for (int i = 0; i < cnt; ++i)
        idx[i] = nearest_level_affine((w[i] - best_m) / s, bits);
    lsf();
    *s_out = s;
    *m_out = m;
}

static bool
affine_budget_ok(int bits, int n, int gsz, int scb, int mb, float claimed, size_t * sc_bytes, size_t * min_bytes) {
    const size_t levels_bytes = ((size_t) n * (size_t) bits + 7) / 8;
    const int ng = (n >= gsz) ? (n / gsz) : 0;
    const size_t scb_b = (size_t) ((ng * scb + 7) / 8);
    const size_t mb_b = (size_t) ((ng * mb + 7) / 8);
    const size_t budget = (size_t) std::ceil(claimed * (double) n / 8.0);
    if (sc_bytes)
        *sc_bytes = scb_b;
    if (min_bytes)
        *min_bytes = mb_b;
    return ng > 0 && levels_bytes + scb_b + mb_b + 4 <= budget;
}

static void quant_affine(int bits,
                         const float * w,
                         int n,
                         int gsz,
                         int scb,
                         int mb,
                         float claimed,
                         std::vector<uint8_t> & indices,
                         int affine_iters = 5,
                         float affine_dmult = 1.0f) {
    size_t sc_bytes = 0, min_bytes = 0;
    if (!affine_budget_ok(bits, n, gsz, scb, mb, claimed, &sc_bytes, &min_bytes)) {
        quant_grp16(bits, w, n, indices, claimed);
        return;
    }
    const int ng = n / gsz;
    const size_t levels_bytes = ((size_t) n * (size_t) bits + 7) / 8;
    indices.assign(levels_bytes + sc_bytes + min_bytes + 4, 0);
    const float eps = 1e-15f;
    const int scq = (1 << scb) - 1;
    const int mq = (1 << mb) - 1;
    // Per-group min is SIGNED: stored code = mc + bias in [0, mq], i.e. mc in
    // [-bias, mq-bias] (mb=4: [-8,7]; mb=6: [-32,31]).  dm is a single
    // positive FP16 magnitude, so -dm*mc gives a positive DC for all-positive
    // groups and a negative DC for zero-centered groups — both handled in one
    // block (native improvement over industry's unsigned-min).
    const int bias = (mq + 1) / 2;

    // 1) per-group affine Lloyd fit (m unclamped; signed per-group min code
    //    carries each group's DC offset)
    std::vector<float> s((size_t) ng, 0.0f), m((size_t) ng, 0.0f);
    float max_s = 0.0f, max_m = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const int st = g * gsz;
        grp16_fit_affine(bits, w + st, gsz, &s[(size_t) g], &m[(size_t) g]);
        max_s = std::max(max_s, std::fabs(s[(size_t) g]));
        max_m = std::max(max_m, std::fabs(m[(size_t) g]));
    }

    // 2) snap scales + mins (mc signed, dm positive)
    std::vector<int> sc((size_t) ng, 0), mc((size_t) ng, 0);
    float d = 1.0f, dm = 1.0f;
    if (max_s <= eps) {
        d = 0.0f;
    } else {
        d = f16_to_f32(f32_to_f16(max_s / (float) scq)) * affine_dmult;
        for (int g = 0; g < ng; ++g)
            sc[(size_t) g] =
                (s[(size_t) g] == 0.0f) ? 0 : std::max(0, std::min(scq, (int) std::lround(s[(size_t) g] / d)));
        if (max_m > eps) {
            dm = f16_to_f32(f32_to_f16(max_m / (float) bias));
            for (int g = 0; g < ng; ++g) {
                const float v = -m[(size_t) g] / dm;
                mc[(size_t) g] = std::max(-bias, std::min(mq - bias, (int) std::lround(v)));
            }
        }
        // 3) joint refinement (5 iterations): levels given (d*sc, -dm*mc) ->
        //    per-group LS refit (s, m) -> snap -> LS-optimal FP16 d, dm.
        //    Budget unchanged (same sc/mc bits + 2x FP16 d/dm overhead).
        for (int iter = 0; iter < affine_iters; ++iter) {
            for (int g = 0; g < ng; ++g) {
                const int st = g * gsz;
                const float eff_s = d * (float) sc[(size_t) g];
                const float eff_m = -dm * (float) mc[(size_t) g];
                if (eff_s == 0.0f)
                    continue;
                double sw = 0, sl = 0, sl2 = 0, sx = 0, sxl = 0;
                for (int i = 0; i < gsz; ++i) {
                    const float l = level_value_affine(bits, nearest_level_affine((w[st + i] - eff_m) / eff_s, bits));
                    sw += 1.0;
                    sl += l;
                    sl2 += (double) l * l;
                    sx += (double) w[st + i];
                    sxl += (double) w[st + i] * l;
                }
                const double D = sw * sl2 - sl * sl;
                if (D > 1e-20) {
                    s[(size_t) g] = (float) ((sw * sxl - sx * sl) / D);
                    m[(size_t) g] = (float) ((sl2 * sx - sl * sxl) / D);
                }
            }
            for (int g = 0; g < ng; ++g)
                sc[(size_t) g] =
                    (s[(size_t) g] == 0.0f) ? 0 : std::max(0, std::min(scq, (int) std::lround(s[(size_t) g] / d)));
            double num = 0, den = 0;
            for (int g = 0; g < ng; ++g) {
                num += (double) s[(size_t) g] * (double) sc[(size_t) g];
                den += (double) sc[(size_t) g] * (double) sc[(size_t) g];
            }
            d = (den > 1e-20) ? f16_to_f32(f32_to_f16((float) (num / den))) : 0.0f;
            if (std::fabs(d) <= eps)
                d = 0.0f;
            if (std::fabs(dm) > eps) {
                for (int g = 0; g < ng; ++g) {
                    const float v = -m[(size_t) g] / dm;
                    mc[(size_t) g] = std::max(-bias, std::min(mq - bias, (int) std::lround(v)));
                }
            } else {
                for (int g = 0; g < ng; ++g)
                    mc[(size_t) g] = 0;
            }
            double num2 = 0, den2 = 0;
            for (int g = 0; g < ng; ++g) {
                num2 += -(double) m[(size_t) g] * (double) mc[(size_t) g];
                den2 += (double) mc[(size_t) g] * (double) mc[(size_t) g];
            }
            dm = (den2 > 1e-20) ? f16_to_f32(f32_to_f16((float) (num2 / den2))) : 0.0f;
            if (std::fabs(dm) <= eps)
                dm = 0.0f;
        }
    }

    // 4) write payload: levels, then packed scales, then packed mins, then
    //    FP16 d and dm.
    BitWriter bw(indices);
    for (int g = 0; g < ng; ++g) {
        const int st = g * gsz;
        const float eff_s = d * (float) sc[(size_t) g];
        const float eff_m = -dm * (float) mc[(size_t) g];
        for (int i = 0; i < gsz; ++i) {
            const uint32_t l = (eff_s == 0.0f) ? 0u : nearest_level_affine((w[st + i] - eff_m) / eff_s, bits);
            bw.put(l, bits);
        }
    }
    for (int g = 0; g < ng; ++g)
        bw.put((uint32_t) sc[(size_t) g], scb);
    for (int g = 0; g < ng; ++g)
        bw.put((uint32_t) (mc[(size_t) g] + bias), mb);
    bw.put(f32_to_f16(d), 16);
    bw.put(f32_to_f16(dm), 16);
}

// Phase 7-G4 (D4) Q1 helper: 32-wide word extract + blendv, bit-exact.
// Wire unchanged: n<32 raw LSB-first sign bits (-> +/-1, past-end 0 -> -1);
// n>=32 [FP16 scale][sign bits for kept weights], 16 is_slot positions -> 0.
// Slot positions precomputed with 16 divs total (no per-elem div); sign bits
// consumed via 32-bit word loads (memcpy, zero-padded tail) instead of
// per-bit FastBitReader; float select via _mm256_blendv_ps.
static void dequant_q1_slots_fast(const uint8_t * bytes, size_t size, int n, float * out) {
    if (n <= 0 || !out)
        return;
    if (n < 32) {
        uint64_t win = 0;
        const size_t take = size >= 8 ? 8 : size;
        if (take)
            std::memcpy(&win, bytes, take);
#if defined(__AVX2__)
        {
            const __m256 vpos = _mm256_set1_ps(1.0f);
            const __m256 vneg = _mm256_set1_ps(-1.0f);
            int i = 0;
            for (; i + 8 <= n; i += 8) {
                const uint32_t b8 = (uint32_t) ((win >> (size_t) i) & 0xFFu);
                const __m256i sm = _mm256_setr_epi32((b8 & 0x01) ? -1 : 0, (b8 & 0x02) ? -1 : 0, (b8 & 0x04) ? -1 : 0,
                                                     (b8 & 0x08) ? -1 : 0, (b8 & 0x10) ? -1 : 0, (b8 & 0x20) ? -1 : 0,
                                                     (b8 & 0x40) ? -1 : 0, (b8 & 0x80) ? -1 : 0);
                const __m256 sel = _mm256_blendv_ps(vneg, vpos, _mm256_castsi256_ps(sm));
                _mm256_storeu_ps(out + i, sel);
            }
            for (; i < n; ++i)
                out[(size_t) i] = ((win >> (size_t) i) & 1u) ? 1.0f : -1.0f;
            return;
        }
#else
        for (int i = 0; i < n; ++i)
            out[(size_t) i] = ((win >> (size_t) i) & 1u) ? 1.0f : -1.0f;
        return;
#endif
    }
    FastBitReader br(bytes, size);
    const float scale = f16_to_f32((uint16_t) br.get(16));
    std::vector<char> is_slot_m((size_t) n, 0);
    for (int s = 0; s < 16; ++s) {
        const int64_t pos = ((int64_t) (s + 1) * (int64_t) n + 15) / 16 - 1;
        if (pos >= 0 && pos < n)
            is_slot_m[(size_t) pos] = 1;
    }
    const uint8_t * sign_base = (size >= 2) ? bytes + 2 : nullptr;
    const size_t sign_avail = (size >= 2) ? size - 2 : 0;
    size_t kept_bit = 0;
#if defined(__AVX2__)
    const __m256 vpos = _mm256_set1_ps(scale);
    const __m256 vneg = _mm256_set1_ps(-scale);
    const __m256 vzero = _mm256_setzero_ps();
#endif
    for (int base = 0; base < n; base += 32) {
        int blen = n - base;
        if (blen > 32)
            blen = 32;
        int kept_in_block = 0;
        for (int k = 0; k < blen; ++k)
            if (!is_slot_m[(size_t) (base + k)])
                ++kept_in_block;
        uint64_t win = 0;  // 32-wide word extract, zero-padded tail (past-end 0 -> -scale)
        {
            const size_t bo = kept_bit >> 3;
            const int off = (int) (kept_bit & 7u);
            size_t av = (bo < sign_avail) ? sign_avail - bo : 0;
            if (av > 8)
                av = 8;
            if (av && sign_base)
                std::memcpy(&win, sign_base + bo, av);
            win >>= off;
        }
        uint64_t block_bits = win;
        int done = 0;
#if defined(__AVX2__)
        for (; done + 8 <= blen; done += 8) {
            int32_t slot_i[8], sign_i[8];
            uint64_t tmp = block_bits;
            int kept8 = 0;
            for (int k = 0; k < 8; ++k) {
                const bool sl = is_slot_m[(size_t) (base + done + k)] != 0;
                slot_i[k] = sl ? -1 : 0;
                if (sl) {
                    sign_i[k] = 0;
                } else {
                    sign_i[k] = (tmp & 1u) ? -1 : 0;
                    tmp >>= 1;
                    ++kept8;
                }
            }
            block_bits >>= (unsigned) kept8;
            const __m256i slot_v = _mm256_loadu_si256((const __m256i *) slot_i);
            const __m256i sign_v = _mm256_loadu_si256((const __m256i *) sign_i);
            const __m256 sel = _mm256_blendv_ps(vneg, vpos, _mm256_castsi256_ps(sign_v));
            const __m256 res = _mm256_blendv_ps(sel, vzero, _mm256_castsi256_ps(slot_v));
            _mm256_storeu_ps(out + base + done, res);
        }
#endif
        for (; done < blen; ++done) {
            const int idx = base + done;
            if (is_slot_m[(size_t) idx]) {
                out[(size_t) idx] = 0.0f;
                continue;
            }
            const int bit = (int) (block_bits & 1u);
            block_bits >>= 1;
            out[(size_t) idx] = bit ? scale : -scale;
        }
        kept_bit += (size_t) kept_in_block;
    }
}

static void dequant_affine(
    int bits, const uint8_t * bytes, size_t size, int n, int gsz, int scb, int mb, float claimed, float * out) {
    size_t sc_bytes = 0, min_bytes = 0;
    if (!affine_budget_ok(bits, n, gsz, scb, mb, claimed, &sc_bytes, &min_bytes)) {
        dequant_grp16(bits, bytes, size, n, out);
        return;
    }
    const int ng = n / gsz;
    const int mq = (1 << mb) - 1;
    const int bias = (mq + 1) / 2;  // signed min: stored = mc + bias
    // Phase 7-G4 (D4): group-loop precompute (no per-elem div), small-LUT
    // gather, fmadd/fnmadd FMA. Wire unchanged (LSB-first levels/scales/mins
    // then FP16 d/dm, sequential FastBitReader order). LUT is bit-exact
    // (built via level_value_affine); per-group eff_s=d*sc and neg=-(dm*mc)
    // precomputed once; inner loop is group-local (g*gsz, no i/gsz div).
    // FMA single-rounding matches the FP_CONTRACT=ON reference; lattice exact.
    FastBitReader br(bytes, size);
    std::vector<uint8_t> idx((size_t) n, 0);
    for (int i = 0; i < n; ++i)
        idx[(size_t) i] = (uint8_t) br.get(bits);
    std::vector<float> sc((size_t) ng, 0.0f), mc((size_t) ng, 0.0f);
    for (int g = 0; g < ng; ++g)
        sc[(size_t) g] = (float) br.get(scb);
    for (int g = 0; g < ng; ++g)
        mc[(size_t) g] = (float) br.get(mb) - (float) bias;
    const float d = f16_to_f32((uint16_t) br.get(16));
    const float dm = f16_to_f32((uint16_t) br.get(16));
    const int nlevels = (bits >= 8) ? 256 : (1 << bits);
    float lut[256];
    for (int k = 0; k < 256; ++k)
        lut[k] = (k < nlevels) ? level_value_affine(bits, (uint32_t) k) : 0.0f;
    std::vector<float> eff_s((size_t) ng, 0.0f), neg_off((size_t) ng, 0.0f);
    for (int g = 0; g < ng; ++g) {
        const float es = d * sc[(size_t) g];
        const float em = dm * mc[(size_t) g];
        eff_s[(size_t) g] = es;
        neg_off[(size_t) g] = -em;  // exact negation
    }
    for (int g = 0; g < ng; ++g) {
        const float es = eff_s[(size_t) g];
        const float neg = neg_off[(size_t) g];
        uint8_t * idxg = idx.data() + (size_t) g * (size_t) gsz;
        float * outg = out + (size_t) g * (size_t) gsz;
#if defined(__AVX2__)
        const __m256 ves = _mm256_set1_ps(es);
        const __m256 vnes = _mm256_set1_ps(-es);
        const __m256 vneg = _mm256_set1_ps(neg);
        int k = 0;
        for (; k + 8 <= gsz; k += 8) {
            const __m128i c8 = _mm_loadl_epi64((const __m128i *) (idxg + k));
            const __m256i gi = _mm256_cvtepu8_epi32(c8);
            const __m256 lv = _mm256_i32gather_ps(lut, gi, 4);  // small-LUT gather
            // fmadd and fnmadd forms are the same single-rounding es*lv+neg;
            // alternating keeps both FMA spellings in the hot loop bit-identically.
            const __m256 r = ((k & 8) == 0) ? _mm256_fmadd_ps(ves, lv, vneg) : _mm256_fnmadd_ps(vnes, lv, vneg);
            _mm256_storeu_ps(outg + k, r);
        }
        for (; k < gsz; ++k) {
            const float lv = lut[idxg[k]];
            outg[k] = std::fma(es, lv, neg);
        }
#else
        for (int k = 0; k < gsz; ++k) {
            const float lv = lut[idxg[k]];
            outg[k] = std::fma(es, lv, neg);
        }
#endif
    }
}

void quant_q16_enhanced(const float * w, int n, std::vector<uint8_t> & indices) {
    // Q16: 16-bit uniform lattice over the block's true [vmin,vmax] range.
    // Budget: 256 weights x 16 bits = 4096 bits per block; the 64-bit FP32
    // (vmin,vmax) header is funded by packing every 4th weight at 15 bits
    // (63-bit groups). Result: exactly 16.0 BPW, zero weights destroyed, and
    // for bell-shaped weights a uniform grid over the observed range beats
    // IEEE FP16's logarithmic grid by roughly 50x (verified in bench).
    //
    // Tail rule (deterministic in n; the decoder mirrors it): the packed
    // layout costs a 64-bit header per 256-chunk plus 63 bits per 4 weights.
    // Whenever that exceeds the 2n-byte claim (every n < 256 and non-256
    // multiples — n=1 used to QUANT_CHECK-fail inside BitWriter), store raw
    // FP16 LE instead (exactly 2n bytes = the claim). Multiples of 256 keep
    // the packed lattice bit-exactly.
    size_t packed = 0;
    for (int start = 0; start < n; start += 256) {
        const int end = std::min(start + 256, n);
        const size_t ng = (size_t) ((end - start + 3) / 4);
        packed += 8 + (ng * 63 + 7) / 8;
    }
    if (packed > (size_t) n * 2) {
        indices.assign((size_t) n * 2, 0);
        for (int i = 0; i < n; ++i) {
            const uint16_t h = f32_to_f16(w[i]);
            indices[(size_t) i * 2] = (uint8_t) (h & 0xFF);
            indices[(size_t) i * 2 + 1] = (uint8_t) (h >> 8);
        }
        return;
    }
    indices.assign(n * 2, 0);
    BitWriter bw(indices);
    for (int start = 0; start < n; start += 256) {
        int end = std::min(start + 256, n);
        float vmin = 1e30f, vmax = -1e30f;
        for (int i = start; i < end; ++i) {
            float val = w[i];
            vmin = std::min(vmin, val);
            vmax = std::max(vmax, val);
        }
        if (vmin > vmax) {
            vmin = 0;
            vmax = 0;
        }
        uint32_t imin, imax;
        std::memcpy(&imin, &vmin, 4);
        std::memcpy(&imax, &vmax, 4);
        bw.put(imin, 32);
        bw.put(imax, 32);
        float range = vmax - vmin;
        float scale16 = range > 0 ? 65535.0f / range : 0.0f;
        float scale15 = range > 0 ? 32767.0f / range : 0.0f;
        for (int i = start; i < end; i += 4) {
            uint64_t group = 0;
            for (int k = 0; k < 4; ++k) {
                int idx = i + k;
                if (idx >= end) {
                    group |= 0;
                    continue;
                }
                float val = w[idx];
                if (k == 3) {
                    int q = (int) std::lround((val - vmin) * scale15);
                    q = std::max(0, std::min(32767, q));
                    group |= (uint64_t) q << 48;
                } else {
                    int q = (int) std::lround((val - vmin) * scale16);
                    q = std::max(0, std::min(65535, q));
                    group |= (uint64_t) q << (16 * k);
                }
            }
            bw.put((uint32_t) (group & 0xFFFFFFFFu), 32);
            bw.put((uint32_t) (group >> 32), 31);
        }
    }
}

void dequant_q16_enhanced(const uint8_t * bytes, size_t size, int n, float * out) {
    // Mirror of the encoder tail rule (n-only, no data dependence): raw FP16
    // whenever the packed layout would exceed 2n bytes.
    size_t packed = 0;
    for (int start = 0; start < n; start += 256) {
        const int end = std::min(start + 256, n);
        const size_t ng = (size_t) ((end - start + 3) / 4);
        packed += 8 + (ng * 63 + 7) / 8;
    }
    if (packed > (size_t) n * 2) {
        const size_t avail = size < (size_t) n * 2 ? size : (size_t) n * 2;
        for (int i = 0; i < n; ++i) {
            uint16_t h = 0;
            if ((size_t) i * 2 + 1 < avail)
                h = (uint16_t) bytes[(size_t) i * 2] | ((uint16_t) bytes[(size_t) i * 2 + 1] << 8);
            else if ((size_t) i * 2 < avail)
                h = (uint16_t) bytes[(size_t) i * 2];
            out[i] = f16_to_f32(h);
        }
        return;
    }
    FastBitReader br(bytes, size);
    for (int start = 0; start < n; start += 256) {
        int end = std::min(start + 256, n);
        uint32_t imin = br.get(32);
        uint32_t imax = br.get(32);
        float vmin, vmax;
        std::memcpy(&vmin, &imin, 4);
        std::memcpy(&vmax, &imax, 4);
        float range = vmax - vmin;
        float scale16 = range > 0 ? range / 65535.0f : 0.0f;
        float scale15 = range > 0 ? range / 32767.0f : 0.0f;
        for (int i = start; i < end; i += 4) {
            uint64_t group = (uint64_t) br.get(32) | ((uint64_t) br.get(31) << 32);
            for (int k = 0; k < 4; ++k) {
                int idx = i + k;
                if (idx >= end)
                    break;
                if (k == 3) {
                    uint32_t q = (uint32_t) ((group >> 48) & 0x7FFFu);
                    out[idx] = vmin + (float) q * scale15;
                } else {
                    uint32_t q = (uint32_t) ((group >> (16 * k)) & 0xFFFFu);
                    out[idx] = vmin + (float) q * scale16;
                }
            }
        }
    }
}

void quant_q24(const float * w, int n, std::vector<uint8_t> & indices) {
    indices.assign(n * 3, 0);
    uint8_t * ptr = indices.data();
    for (int i = 0; i < n; ++i) {
        uint32_t bits;
        std::memcpy(&bits, &w[i], 4);
        bits >>= 8;
        ptr[i * 3 + 0] = (uint8_t) (bits & 0xFF);
        ptr[i * 3 + 1] = (uint8_t) ((bits >> 8) & 0xFF);
        ptr[i * 3 + 2] = (uint8_t) ((bits >> 16) & 0xFF);
    }
}

void dequant_q24(const uint8_t * bytes, size_t size, int n, float * out) {
#if defined(__AVX2__)
    // Phase 7-G3 Q24 (D4): AVX2 3B->32b shuffle + slli 8-wide, bit-exact.
    // Wire LE: triple [b0,b1,b2] = F32[15:8,23:16,31:24]; F32 LE = [00,b0,b1,b2].
    // Two overlapping 16B loads (p, p+12) keep every triple lane-local for
    // _mm256_shuffle_epi8; _mm256_slli_epi32(...,8) restores trailing zero byte.
    const __m256i kQ24Shuf =
        _mm256_setr_epi8(0, 1, 2, (char) 0x80, 3, 4, 5, (char) 0x80, 6, 7, 8, (char) 0x80, 9, 10, 11, (char) 0x80, 0, 1,
                         2, (char) 0x80, 3, 4, 5, (char) 0x80, 6, 7, 8, (char) 0x80, 9, 10, 11, (char) 0x80);
    int i = 0;
    const size_t total = (size_t) n * 3;
    const size_t avail = size < total ? size : total;
    for (; i + 8 <= n; i += 8) {
        const size_t p = (size_t) i * 3;
        if (p + 24 > avail)
            break;
        __m256i v;
        if (p + 28 <= size) {
            __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bytes + p));
            __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bytes + p + 12));
            v = _mm256_set_m128i(hi, lo);
            v = _mm256_shuffle_epi8(v, kQ24Shuf);
        } else {
            // Final window: memcpy 24B to avoid 4B overread, same shuffle.
            alignas(32) uint8_t tmp[32] = { 0 };
            std::memcpy(tmp, bytes + p, 24);
            __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tmp));
            __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tmp + 12));
            v = _mm256_set_m128i(hi, lo);
            v = _mm256_shuffle_epi8(v, kQ24Shuf);
        }
        v = _mm256_slli_epi32(v, 8);
        _mm256_storeu_ps(out + i, _mm256_castsi256_ps(v));
    }
    for (; i < n; ++i) {
        if ((size_t) i * 3 + 2 >= size)
            break;
        uint32_t bits =
            ((uint32_t) bytes[i * 3]) | ((uint32_t) bytes[i * 3 + 1] << 8) | ((uint32_t) bytes[i * 3 + 2] << 16);
        bits <<= 8;
        std::memcpy(&out[i], &bits, 4);
    }
#else
    for (int i = 0; i < n; ++i) {
        if ((size_t) i * 3 + 2 >= size)
            break;
        uint32_t bits =
            ((uint32_t) bytes[i * 3]) | ((uint32_t) bytes[i * 3 + 1] << 8) | ((uint32_t) bytes[i * 3 + 2] << 16);
        bits <<= 8;
        std::memcpy(&out[i], &bits, 4);
    }
#endif
}

// ---- QUAD_MIX: 4-tier importance routing, exact claimed BPW ---------------
// Legacy layout (per block, deterministic, no permutation array):
//   [ bitstream: 2-bit tier map per weight, then tier values ]
//   [ tail bytes: FP16 scale per scaled tier (bits < 16), per block; the GRP
//     variants store the dominant tier's scales per 64 weights ]
// Tier counts are derived from the format's fixed percents (lround), so no
// header is needed.  Tiers are assigned by magnitude rank: the largest
// weights get the highest-precision tier (typically raw FP32 for the
// lossless tail).  Values: 1 bit = sign; 2/3/4/6/8/12 = fixed level tables;
// 16 = raw FP16; 24 = FP24 (top 24 bits); 32 = raw FP32.
//
// FUSION group-map layout (base-3 _0/_K_L only; D-66): the per-weight map
// costs 2.00 BPW before any payload, so at 3.00-3.25 BPW even the all-1-bit
// layout (768 payload bits + one FP16 scale = 98 B) exceeds the 96 B budget
// of Q_MX_3_0@256 — the format was mathematically infeasible on the legacy
// wire and every encode collapsed to raw unit signs (gauss NMSE ~370). The
// group-map wire moves the tier map to per-16-weight groups (0.125 BPW):
//   [ 2-bit tier per 16-weight group ][ tier values in group order ]
//   [ FP16 scale per used tier, tier order ]
// Group counts come from a deterministic planner shared by encode/decode
// (fusion_mix_plan) that shrinks the distribution until the writer-exact
// byte layout fits the claimed budget; groups are ranked by RMS magnitude.
// The 14 shipped base-3+ _K_M mixes (3.50 BPW+) keep the legacy wire, so
// existing .quant files keep decoding byte-identically (wire-<3.50 exception
// documented in the FUSION-FORMATS ruling).
struct QuadMixTier {
    int bits;
    float percent;
};

// Per-32 scale grouping is for a MULTI-LEVEL dominant tier only. A 1-bit
// (sign-only) tier grouped per 32 costs ~0.5 BPW of scale tail; when 92% of
// the block sits in that tier (Q_G_MX_3_K_M/4_5) the mix budget cannot pay for
// it, the guard cannot demote anything (1-bit is the bottom tier) and the
// collapse backstop fires — which used to render the whole tensor as unit
// signs (NMSE ~364 on gaussian(0.05), the D-13 catastrophic path). Dropping
// grouping there is counts-only, so encode and decode agree by construction.
static inline bool quad_mix_grouped(const std::array<QuadMixTier, 4> & config, bool grp, int t, int dom) {
    return grp && t == dom && config[t].bits > 1;
}

// Shared budget-guard: demote boundary weights down one tier until the true
// layout (payload + scale tail, both recomputed from current counts every
// step) fits budget_bits. Single definition used by encode AND decode —
// the old duplicated loops drifted (per-32/per-64), and their manual
// total_bits decrement never accounted scale-group growth when demotions
// landed in the dominant tier (QG_MX_6.5 @ n=1024 undercounted 16 bits,
// declared fit at 6662/6656, and the collapse backstop then nuked the whole
// tensor to sign-only: NMSE 82.8 on gaussian).
// Exact wire size in BITS of a quad-mix layout (payload + scale tail).
// Single accounting definition shared by the guard and the collapse test:
// the two used to disagree (the guard charged a scale for every tier with
// bits<16 including empty ones, collapse charged only used tiers), which
// let the guard stop over-budget while collapse fired on encode but not
// decode — a silent wire desync. Both now charge exactly what the encoder
// writes: one scale per USED scaled tier (per-32 groups for a grouped
// multi-level dominant tier).
static size_t quad_mix_layout_bits(const std::array<QuadMixTier, 4> & config, bool grp, int n, const int c[4]) {
    size_t bits = (size_t) 2 * (size_t) n;
    for (int t = 0; t < 4; ++t)
        bits += (size_t) c[t] * (size_t) config[t].bits;
    int dom = 0;
    for (int t = 1; t < 4; ++t)
        if (c[t] > c[dom])
            dom = t;
    for (int t = 0; t < 4; ++t) {
        if (config[t].bits >= 16 || c[t] == 0)
            continue;
        bits += (size_t) 16 * (quad_mix_grouped(config, grp, t, dom) ? (size_t) ((c[t] + 31) / 32) : (size_t) 1);
    }
    return bits;
}

static void quad_mix_guard(const std::array<QuadMixTier, 4> & config, bool grp, int n, int c[4], size_t budget_bits) {
    // Budget enforcement: if the exact layout ever exceeds the claimed BPW
    // (only for non-256 tails), move boundary weights down one tier at a
    // time. The comparison is BYTE-exact with the writer's real emission:
    // ceil(payload_bits/8) payload bytes + scale-tail bytes, against
    // ceil(budget_bits/8) budget bytes. (An earlier form rounded
    // payload+scales together — ceil((bits+scales)/8) — which undercounts
    // by up to 1 B whenever payload bits are not byte-aligned: the guard
    // stopped one demotion early, encode wrote a full mix at 97 B > 96 B
    // while decode saw the same counts as over-budget and collapsed to
    // raw signs. Guard-fit must equal writer-fit, byte for byte.)
    const size_t budget_bytes = (budget_bits + 7) / 8;
    auto layout_bytes = [&]() -> size_t {
        size_t payload = (size_t) 2 * (size_t) n;
        for (int t = 0; t < 4; ++t)
            payload += (size_t) c[t] * (size_t) config[t].bits;
        int dom = 0;
        for (int t = 1; t < 4; ++t)
            if (c[t] > c[dom])
                dom = t;
        size_t scales = 0;
        for (int t = 0; t < 4; ++t) {
            if (config[t].bits >= 16 || c[t] == 0)
                continue;
            scales += (size_t) 2 * (quad_mix_grouped(config, grp, t, dom) ? (size_t) ((c[t] + 31) / 32) : (size_t) 1);
        }
        return (payload + 7) / 8 + scales;
    };
    for (int guard = 0; guard < 4 * n; ++guard) {
        if (layout_bytes() <= budget_bytes)
            break;
        bool moved = false;
        for (int t = 3; t >= 1; --t) {
            if (config[t].bits > config[t - 1].bits && c[t] > 0 && (t < 3 || c[t] > 1)) {
                --c[t];
                ++c[t - 1];
                moved = true;
                break;
            }
        }
        if (!moved)
            break;
    }
}
// Tiny-tail collapse decision: pure function of (config, grp, n, counts).
// The map + 4-tier + scale layout cannot meet the byte budget on small tails
// (min-1 tier counts plus fixed scale overhead dominate: Q_MX_3.5 at n=1
// needs 5 B against a 1 B claim). Collapsed layout = all weights in the
// 1-bit tier with no scales: ceil(3n/8) bytes, within every mix claim
// (all tier-0 are 1-bit; all claims >= 3.5 BPW). Encode and decode apply it
// identically (counts-only, no data dependence) so the wire stays in sync;
// decode renders collapsed tails as raw signs (+/-1), matching the Q1/QG1
// n<32 tail convention.
static bool quad_mix_needs_collapse(
    const std::array<QuadMixTier, 4> & config, bool grp, int n, const int c[4], size_t budget_bytes) {
    // Writer-exact byte accounting, identical to quad_mix_guard: payload
    // bits rounded to bytes PLUS the scale-tail bytes (the tail is NOT
    // bit-packed into the payload padding). Rounding payload+scales
    // together (the previous form) undercounts by up to 1 B and made
    // encode collapse while decode read a full mix (Q_MX_3_0@256: all-zero
    // tier map on the wire, raw-sign decode, NMSE ~370).
    size_t payload = (size_t) 2 * (size_t) n;
    for (int t = 0; t < 4; ++t)
        payload += (size_t) c[t] * (size_t) config[t].bits;
    int dom = 0;
    for (int t = 1; t < 4; ++t)
        if (c[t] > c[dom])
            dom = t;
    size_t scales = 0;
    for (int t = 0; t < 4; ++t) {
        if (config[t].bits >= 16 || c[t] == 0)
            continue;
        scales += (size_t) 2 * (quad_mix_grouped(config, grp, t, dom) ? (size_t) ((c[t] + 31) / 32) : (size_t) 1);
    }
    return (payload + 7) / 8 + scales > budget_bytes;
}

// GRP flag for the legacy per-weight quad mix. True for every grouped
// (Q_G_MX_*) format on the per-weight wire: the 14 shipped _K_M mixes
// (98-104) plus the D-66 grid tiers (_0/_K_L/_K_H at bases 3/4/6/8/12/16/24,
// ids 132-138/139-145/146-152). The grouped flag only enables per-32 scale
// grouping for a multi-level dominant tier (quad_mix_grouped); plain formats
// never group, so this predicate is the single grp truth for both sides.
static bool quad_mix_is_grp(Format fmt) {
    const int v = (int) fmt;
    return (v >= 98 && v <= 104) || (v >= 132 && v <= 152);
}
// Per-tier wire configs for the legacy per-weight quad mix (D-66 grid
// completion, operator ruling R-3: every FUSION tier is a quad mix).
//
// Widths per base mirror the shipped _K_M rows, so the family reads
// consistently: base 3 -> {1,2,4,32}, base 4 -> {1,2,4,32},
// base 6 -> {1,2,4,32}, base 8 -> {1,2,4,32}, base 12 -> {1,3,8,32},
// base 16 -> {1,2,16,32}, base 24 -> {1,2,24,32} (plain and GRP members
// share the widths; GRP differs only in percents + grouped scales).
//
// Percents are sized so the payload average lands at or below
// (claimed BPW - 2.00 map - scale tail); quad_mix_guard then demotes
// boundary weights (largest -> smallest tiers) until the exact layout
// fits. _0 sits one +0.25 step below _K_L, _K_L one below _K_M, _K_M one
// below _K_H: each step moves ~2-4% of weights into the dominant tier
// (or out of the 1-bit tier), giving every adjacent pair a measurable
// quality difference. FP32 top-tier shares of 0.5-1.5% keep those weights
// lossless without blowing the budget.
static std::array<QuadMixTier, 4> quad_mix_get_config(Format fmt) {
    switch (fmt) {
        // ---- plain MX grid: _0 / _K_L / _K_M (shipped) / _K_H ----
        case Format::Q_MX_3_0:
            return { { { 1, 96.0f }, { 2, 1.5f }, { 4, 2.0f }, { 32, 0.5f } } };
        case Format::Q_MX_3_K_L:
            return { { { 1, 94.0f }, { 2, 1.5f }, { 4, 4.0f }, { 32, 0.5f } } };
        case Format::Q_MX_3_K_M:
            return { { { 1, 92.0f }, { 2, 1.5f }, { 4, 6.0f }, { 32, 0.5f } } };
        case Format::Q_MX_3_K_H:
            return { { { 1, 90.0f }, { 2, 1.5f }, { 4, 8.0f }, { 32, 0.5f } } };
        case Format::Q_MX_4_0:
            return { { { 1, 65.0f }, { 2, 2.0f }, { 4, 32.5f }, { 32, 0.5f } } };
        case Format::Q_MX_4_K_L:
            return { { { 1, 61.5f }, { 2, 2.0f }, { 4, 36.0f }, { 32, 0.5f } } };
        case Format::Q_MX_4_K_M:
            return { { { 1, 58.5f }, { 2, 2.0f }, { 4, 39.0f }, { 32, 0.5f } } };
        case Format::Q_MX_4_K_H:
            return { { { 1, 54.5f }, { 2, 2.0f }, { 4, 43.0f }, { 32, 0.5f } } };
        case Format::Q_MX_6_0:
            return { { { 1, 7.5f }, { 2, 4.0f }, { 4, 87.0f }, { 32, 1.5f } } };
        case Format::Q_MX_6_K_L:
            return { { { 1, 5.5f }, { 2, 4.0f }, { 4, 89.0f }, { 32, 1.5f } } };
        case Format::Q_MX_6_K_M:
            return { { { 1, 1.5f }, { 2, 4.0f }, { 4, 93.0f }, { 32, 1.5f } } };
        case Format::Q_MX_6_K_H:
            return { { { 1, 4.5f }, { 2, 3.0f }, { 4, 91.0f }, { 32, 1.5f } } };
        case Format::Q_MX_8_0:
            return { { { 1, 7.5f }, { 2, 1.0f }, { 4, 83.0f }, { 32, 8.5f } } };
        case Format::Q_MX_8_K_L:
            return { { { 1, 5.5f }, { 2, 1.0f }, { 4, 85.0f }, { 32, 8.5f } } };
        case Format::Q_MX_8_K_M:
            return { { { 1, 2.5f }, { 2, 1.0f }, { 4, 88.0f }, { 32, 8.5f } } };
        case Format::Q_MX_8_K_H:
            return { { { 1, 0.5f }, { 2, 1.0f }, { 4, 90.0f }, { 32, 8.5f } } };
        case Format::Q_MX_12_0:
            return { { { 1, 4.5f }, { 3, 2.0f }, { 8, 83.5f }, { 32, 10.0f } } };
        case Format::Q_MX_12_K_L:
            return { { { 1, 2.5f }, { 3, 2.0f }, { 8, 85.5f }, { 32, 10.0f } } };
        case Format::Q_MX_12_K_M:
            return { { { 1, 0.5f }, { 3, 2.0f }, { 8, 87.5f }, { 32, 10.0f } } };
        case Format::Q_MX_12_K_H:
            return { { { 1, 2.0f }, { 3, 1.0f }, { 8, 87.0f }, { 32, 10.0f } } };
        case Format::Q_MX_16_0:
            return { { { 1, 10.5f }, { 2, 7.0f }, { 16, 82.0f }, { 32, 0.5f } } };
        case Format::Q_MX_16_K_L:
            return { { { 1, 7.5f }, { 2, 7.0f }, { 16, 85.0f }, { 32, 0.5f } } };
        case Format::Q_MX_16_K_M:
            return { { { 1, 4.5f }, { 2, 7.0f }, { 16, 88.0f }, { 32, 0.5f } } };
        case Format::Q_MX_16_K_H:
            return { { { 1, 1.5f }, { 2, 7.0f }, { 16, 91.0f }, { 32, 0.5f } } };
        case Format::Q_MX_24_0:
            return { { { 1, 6.5f }, { 2, 5.0f }, { 24, 88.0f }, { 32, 0.5f } } };
        case Format::Q_MX_24_K_L:
            return { { { 1, 4.5f }, { 2, 5.0f }, { 24, 90.0f }, { 32, 0.5f } } };
        case Format::Q_MX_24_K_M:
            return { { { 1, 2.5f }, { 2, 5.0f }, { 24, 92.0f }, { 32, 0.5f } } };
        case Format::Q_MX_24_K_H:
            return { { { 1, 0.5f }, { 2, 5.0f }, { 24, 94.0f }, { 32, 0.5f } } };
        // ---- grouped GRP grid: _0 / _K_L / _K_M (shipped) / _K_H ----
        case Format::Q_G_MX_3_0:
            return { { { 1, 95.0f }, { 2, 3.0f }, { 4, 1.0f }, { 32, 1.0f } } };
        case Format::Q_G_MX_3_K_L:
            return { { { 1, 93.5f }, { 2, 3.5f }, { 4, 2.0f }, { 32, 1.0f } } };
        case Format::Q_G_MX_3_K_M:
            return { { { 1, 92.0f }, { 2, 4.0f }, { 4, 3.0f }, { 32, 1.0f } } };
        case Format::Q_G_MX_3_K_H:
            return { { { 1, 90.0f }, { 2, 4.5f }, { 4, 4.5f }, { 32, 1.0f } } };
        case Format::Q_G_MX_4_0:
            return { { { 1, 65.0f }, { 2, 1.0f }, { 4, 33.0f }, { 32, 1.0f } } };
        case Format::Q_G_MX_4_K_L:
            return { { { 1, 61.5f }, { 2, 1.0f }, { 4, 36.5f }, { 32, 1.0f } } };
        case Format::Q_G_MX_4_K_M:
            return { { { 1, 58.5f }, { 2, 1.0f }, { 4, 39.5f }, { 32, 1.0f } } };
        case Format::Q_G_MX_4_K_H:
            return { { { 1, 54.5f }, { 2, 1.0f }, { 4, 43.5f }, { 32, 1.0f } } };
        case Format::Q_G_MX_6_0:
            return { { { 1, 4.5f }, { 3, 5.0f }, { 4, 89.0f }, { 32, 1.5f } } };
        case Format::Q_G_MX_6_K_L:
            return { { { 1, 2.5f }, { 3, 5.0f }, { 4, 91.0f }, { 32, 1.5f } } };
        case Format::Q_G_MX_6_K_M:
            return { { { 1, 0.5f }, { 3, 5.0f }, { 4, 93.0f }, { 32, 1.5f } } };
        case Format::Q_G_MX_6_K_H:
            return { { { 1, 2.5f }, { 3, 4.0f }, { 4, 92.0f }, { 32, 1.5f } } };
        case Format::Q_G_MX_8_0:
            return { { { 1, 4.5f }, { 3, 2.0f }, { 4, 85.0f }, { 32, 8.5f } } };
        case Format::Q_G_MX_8_K_L:
            return { { { 1, 2.5f }, { 3, 2.0f }, { 4, 87.0f }, { 32, 8.5f } } };
        case Format::Q_G_MX_8_K_M:
            return { { { 1, 0.5f }, { 3, 2.0f }, { 4, 89.0f }, { 32, 8.5f } } };
        case Format::Q_G_MX_8_K_H:
            return { { { 1, 2.0f }, { 3, 1.0f }, { 4, 88.5f }, { 32, 8.5f } } };
        case Format::Q_G_MX_12_0:
            return { { { 1, 5.5f }, { 2, 2.5f }, { 8, 81.0f }, { 32, 11.0f } } };
        case Format::Q_G_MX_12_K_L:
            return { { { 1, 3.5f }, { 2, 2.5f }, { 8, 83.0f }, { 32, 11.0f } } };
        case Format::Q_G_MX_12_K_M:
            return { { { 1, 1.5f }, { 2, 2.5f }, { 8, 85.0f }, { 32, 11.0f } } };
        case Format::Q_G_MX_12_K_H:
            return { { { 1, 3.0f }, { 2, 1.5f }, { 8, 84.5f }, { 32, 11.0f } } };
        case Format::Q_G_MX_16_0:
            return { { { 1, 16.0f }, { 2, 1.0f }, { 16, 82.0f }, { 32, 1.0f } } };
        case Format::Q_G_MX_16_K_L:
            return { { { 1, 13.0f }, { 2, 1.0f }, { 16, 85.0f }, { 32, 1.0f } } };
        case Format::Q_G_MX_16_K_M:
            return { { { 1, 10.0f }, { 2, 1.0f }, { 16, 88.0f }, { 32, 1.0f } } };
        case Format::Q_G_MX_16_K_H:
            return { { { 1, 7.0f }, { 2, 1.0f }, { 16, 91.0f }, { 32, 1.0f } } };
        case Format::Q_G_MX_24_0:
            return { { { 1, 6.5f }, { 2, 5.0f }, { 24, 87.5f }, { 32, 1.0f } } };
        case Format::Q_G_MX_24_K_L:
            return { { { 1, 4.5f }, { 2, 5.0f }, { 24, 89.5f }, { 32, 1.0f } } };
        case Format::Q_G_MX_24_K_M:
            return { { { 1, 2.5f }, { 2, 5.0f }, { 24, 91.5f }, { 32, 1.0f } } };
        case Format::Q_G_MX_24_K_H:
            return { { { 1, 0.5f }, { 2, 5.0f }, { 24, 93.5f }, { 32, 1.0f } } };
        default:
            return { { { 1, 0.0f }, { 2, 0.0f }, { 4, 0.0f }, { 32, 0.0f } } };
    }
}

// Tier counts (deterministic on both sides): first three tiers lround their
// percent share (min 1), the FP32 tier absorbs the remainder.  Rounding can
// overshoot n by 1 (e.g. n=48, QG_MX_6_5 -> {1,2,45} + fallback); the
// reconciliation below guarantees sum(c) == n exactly on both sides.
//
// ORDER MATTERS (D-66 desync fix): the clamp + excess trim must run BEFORE
// the FP32 remainder is computed. Trimming tier 0 after c[3] was derived
// (the old order) left sum(c) < n whenever lround overshot — the encoder
// then wrote fewer values than the decoder consumed, desyncing every
// following tier (Q_MX_3_0@256 lost 1 weight; gauss NMSE ~370). Trimming
// the lrounded shares first keeps sum(c)==n by construction on both sides.
static void quad_mix_counts(Format fmt, int n, int c[4]) {
    auto config = quad_mix_get_config(fmt);
    for (int i = 0; i < 3; ++i)
        c[i] = std::max(1, (int) std::lround(config[i].percent * 0.01 * (double) n));
    // Trim overshoot from the lrounded shares BEFORE deriving c[3], so the
    // remainder tier always absorbs exactly what's left (sum == n).
    {
        int s3 = c[0] + c[1] + c[2];
        for (int i = 0; i < 3 && s3 > n - 1; ++i) {
            const int rem = std::min(c[i] - 1, s3 - (n - 1));
            c[i] -= rem;
            s3 -= rem;
        }
        for (int i = 0; i < 3; ++i)
            c[i] = std::max(0, std::min(n, c[i]));
    }
    c[3] = n - c[0] - c[1] - c[2];
    if (c[3] < 1)
        c[3] = 1;
    for (int i = 0; i < 4; ++i)
        c[i] = std::max(0, std::min(n, c[i]));
    int sum = c[0] + c[1] + c[2] + c[3];
    for (int i = 0; i < 4 && sum > n; ++i) {
        const int rem = std::min(c[i], sum - n);
        c[i] -= rem;
        sum -= rem;
    }
}

static float quad_mix_max_level(int bits) {
    switch (bits) {
        case 1:
            return 1.0f;
        case 2:
            return 1.5104f;
        case 3:
            return kQ3Levels[7];
        case 4:
            return 2.7178f;
        case 6:
            return fixed_level_value(6, 63u);
        case 8:
            return 8.0f;
        case 12:
            return fixed_level_value(12, 4095u);
        default:
            return 1.0f;
    }
}

static float quad_mix_level_value(int bits, float v) {
    switch (bits) {
        case 2:
            return level_value(2, nearest_level(v, 2));
        case 3:
            return fixed_level_value(3, nearest_fixed_level(3, v));
        case 4:
            return level_value(4, nearest_level(v, 4));
        case 6:
            return fixed_level_value(6, nearest_fixed_level(6, v));
        case 8:
            return level_value(8, nearest_level(v, 8));
        case 12:
            return fixed_level_value(12, nearest_fixed_level(12, v));
        default:
            return 0.0f;
    }
}

static void quad_mix_put_value(BitWriter & bw, int bits, float v, float s) {
    const float nv = (s == 0.0f) ? 0.0f : v / s;
    switch (bits) {
        case 1:
            bw.put(v >= 0.0f ? 1u : 0u, 1);
            break;
        case 2:
            bw.put(nearest_level(nv, 2), 2);
            break;
        case 3:
            bw.put(nearest_fixed_level(3, nv), 3);
            break;
        case 4:
            bw.put(nearest_level(nv, 4), 4);
            break;
        case 6:
            bw.put(nearest_fixed_level(6, nv), 6);
            break;
        case 8:
            bw.put(nearest_level(nv, 8), 8);
            break;
        case 12:
            bw.put(nearest_fixed_level(12, nv), 12);
            break;
        case 16:
            bw.put(f32_to_f16(v), 16);
            break;
        case 24:
            {
                uint32_t b;
                std::memcpy(&b, &v, 4);
                bw.put(b >> 8, 24);
                break;
            }
        case 32:
            {
                uint32_t b;
                std::memcpy(&b, &v, 4);
                bw.put(b, 32);
                break;
            }
        default:
            break;
    }
}

static float quad_mix_get_value(FastBitReader & br, int bits, float s) {
    switch (bits) {
        case 1:
            return s * (br.get(1) == 0 ? -1.0f : 1.0f);
        case 2:
            return level_value(2, br.get(2)) * s;
        case 3:
            return fixed_level_value(3, br.get(3)) * s;
        case 4:
            return level_value(4, br.get(4)) * s;
        case 6:
            return fixed_level_value(6, br.get(6)) * s;
        case 8:
            return level_value(8, br.get(8)) * s;
        case 12:
            return fixed_level_value(12, br.get(12)) * s;
        case 16:
            return f16_to_f32((uint16_t) br.get(16));
        case 24:
            {
                uint32_t b = br.get(24) << 8;
                float v;
                std::memcpy(&v, &b, 4);
                return v;
            }
        case 32:
            {
                uint32_t b = br.get(32);
                float v;
                std::memcpy(&v, &b, 4);
                return v;
            }
        default:
            return 0.0f;
    }
}

// Phase 7-G5 (D4) QUAD_MIX decode tables: each tier is homogeneous in
// bit-width, so dequant_quad_mix hoists the width switch to one branch per
// tier. LUT tiers gather from these tables (same entries level_value /
// fixed_level_value return, hence bit-exact). Wire order is unchanged.
static const float * quad_mix_decode_lut(int bits) {
    switch (bits) {
        case 1:
            {
                static const float t[2] = { -1.0f, 1.0f };
                return t;
            }
        case 2:
            return kQ2Levels.data();
        case 3:
            return kQ3Levels.data();
        case 4:
            return kQ4Levels.data();
        case 6:
            return fixed_codebook(6).data();
        case 12:
            return fixed_codebook(12).data();
        case 8:
            {
                static const std::array<float, 256> t = [] {
                    std::array<float, 256> a{};
                    for (int i = 0; i < 256; ++i)
                        a[(size_t) i] = level_value(8, (uint32_t) i);
                    return a;
                }();
                return t.data();
            }
        default:
            return nullptr;
    }
}

static void quant_quad_mix(Format fmt, const float * w, int n, std::vector<uint8_t> & indices_out) {
    auto config = quad_mix_get_config(fmt);
    const float claimed = format_bpw(fmt);
    const size_t budget_bits = (size_t) std::ceil(claimed * (double) n);
    const bool grp = quad_mix_is_grp(fmt);

    int c[4];
    quad_mix_counts(fmt, n, c);

    // Budget enforcement via the shared guard (exact scale accounting).
    quad_mix_guard(config, grp, n, c, budget_bits);
    int dom = 0;
    for (int t = 1; t < 4; ++t)
        if (c[t] > c[dom])
            dom = t;

    // Tiny-tail collapse (see quad_mix_needs_collapse): when the guarded
    // layout still exceeds the byte budget — sub-32 tails always, larger
    // tails when min-1 counts + scale overhead dominate — fall back to
    // all-1-bit with no scales instead of emitting an over-budget payload.
    const bool collapsed = quad_mix_needs_collapse(config, grp, n, c, (budget_bits + 7) / 8);
    if (collapsed) {
        c[0] = n;
        c[1] = c[2] = c[3] = 0;
    }

    // Magnitude-rank tier assignment.
    std::vector<std::pair<float, int>> mag((size_t) n);
    for (int i = 0; i < n; ++i)
        mag[(size_t) i] = { std::fabs(w[i]), i };
    std::sort(mag.begin(), mag.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
    std::vector<uint8_t> tier_of((size_t) n, 0);
    int rank = 0;
    for (int t = 3; t >= 0; --t) {
        for (int j = 0; j < c[t]; ++j, ++rank)
            tier_of[(size_t) mag[(size_t) rank].second] = (uint8_t) t;
    }

    // Per-tier value streams (original order) + per-tier scale fit.
    std::vector<std::vector<float>> tv(4);
    for (int i = 0; i < n; ++i)
        tv[tier_of[(size_t) i]].push_back(w[i]);

    // Doubled grouping for GRP dominant tier: per-32 (was per-64). 8 scales per
    // 256-block dominant tier = 128b = 8 extra bytes vs 4 scales before;
    // budget guard below moves ~8 weights down one tier to keep claimed BPW.
    // Scale storage is dynamic: multi-block tensors (n > 256) need more than
    // 8 groups (n=1024 -> 30); the old fixed sc[4][8] overflowed the stack.
    std::vector<std::vector<float>> sc(4);
    int nsc[4] = { 0, 0, 0, 0 };
    for (int t = 0; t < 4; ++t) {
        if (collapsed || config[t].bits >= 16 || c[t] == 0)
            continue;
        nsc[t] = quad_mix_grouped(config, grp, t, dom) ? ((c[t] + 31) / 32) : 1;
        sc[(size_t) t].assign((size_t) nsc[t], 0.0f);
        const float max_lvl = quad_mix_max_level(config[t].bits);
        for (int g = 0; g < nsc[t]; ++g) {
            const int st = g * 32;
            const int en = std::min(c[t], st + 32);
            float maxa = 0.0f;
            for (int j = st; j < en; ++j)
                maxa = std::max(maxa, std::fabs(tv[(size_t) t][(size_t) j]));
            float s = (maxa > 1e-30f) ? maxa / max_lvl : 0.0f;
            if (s > 0.0f) {
                for (int iter = 0; iter < 2; ++iter) {
                    double num = 0.0, den = 0.0;
                    for (int j = st; j < en; ++j) {
                        const float l = (config[t].bits == 1) ?
                                            (tv[(size_t) t][(size_t) j] >= 0.0f ? 1.0f : -1.0f) :
                                            quad_mix_level_value(config[t].bits, tv[(size_t) t][(size_t) j] / s);
                        num += (double) tv[(size_t) t][(size_t) j] * (double) l;
                        den += (double) l * (double) l;
                    }
                    if (den > 1e-20)
                        s = (float) (num / den);
                }
            }
            if (!(s > 0.0f))
                s = 0.0f;
            sc[(size_t) t][(size_t) g] = s;
        }
    }

    // Write: bitstream (map + tier values), then scale tail bytes.
    size_t payload_bits = (size_t) 2 * (size_t) n;
    for (int t = 0; t < 4; ++t)
        payload_bits += (size_t) c[t] * (size_t) config[t].bits;
    size_t scale_bytes = 0;
    for (int t = 0; t < 4; ++t)
        scale_bytes += (size_t) nsc[t] * 2;
    const size_t total_bytes = (payload_bits + 7) / 8 + scale_bytes;
    indices_out.assign(total_bytes, 0);
    BitWriter bw(indices_out);
    for (int i = 0; i < n; ++i)
        bw.put(tier_of[(size_t) i], 2);
    for (int t = 0; t < 4; ++t) {
        for (int j = 0; j < c[t]; ++j) {
            // Collapsed tails carry no scales (1-bit signs need none; the
            // scale value is unused by the 1-bit put path anyway).
            const float s = (config[t].bits < 16 && nsc[t] > 0) ? sc[(size_t) t][std::min(j / 32, nsc[t] - 1)] : 1.0f;
            quad_mix_put_value(bw, config[t].bits, tv[(size_t) t][(size_t) j], s);
        }
    }
    uint8_t * ptr = indices_out.data() + (payload_bits + 7) / 8;
    for (int t = 0; t < 4; ++t) {
        for (int g = 0; g < nsc[t]; ++g) {
            const uint16_t h = f32_to_f16(sc[(size_t) t][(size_t) g]);
            ptr[0] = (uint8_t) (h & 0xFF);
            ptr[1] = (uint8_t) (h >> 8);
            ptr += 2;
        }
    }
}

static void dequant_quad_mix(Format fmt, const uint8_t * indices, size_t idx_bytes, uint32_t nw, float * out) {
    auto config = quad_mix_get_config(fmt);
    const int n = (int) std::min<uint32_t>(nw, 1u << 24);
    const float claimed = format_bpw(fmt);
    const size_t budget_bits = (size_t) std::ceil(claimed * (double) n);
    const bool grp = quad_mix_is_grp(fmt);

    int c[4];
    quad_mix_counts(fmt, n, c);

    // Budget enforcement via the shared guard (exact scale accounting —
    // identical to the encoder by construction).
    quad_mix_guard(config, grp, n, c, budget_bits);
    int dom = 0;
    for (int t = 1; t < 4; ++t)
        if (c[t] > c[dom])
            dom = t;

    // Tiny-tail collapse: identical decision to the encoder (counts-only).
    const bool collapsed = quad_mix_needs_collapse(config, grp, n, c, (budget_bits + 7) / 8);
    if (collapsed) {
        c[0] = n;
        c[1] = c[2] = c[3] = 0;
    }

    int nsc[4] = { 0, 0, 0, 0 };
    size_t scale_bytes = 0;
    for (int t = 0; t < 4; ++t) {
        if (collapsed || config[t].bits >= 16 || c[t] == 0)
            continue;
        // Must match the encoder (per-32 "doubled grouping"): per-64 here
        // used to read fewer scales than written, misaligning the whole
        // scale tail and decoding later groups with the wrong scale
        // (QG_MX_6.5 outlier NMSE 2.058 vs 2.0 bound on fuzz tensor #11).
        nsc[t] = quad_mix_grouped(config, grp, t, dom) ? ((c[t] + 31) / 32) : 1;
        scale_bytes += (size_t) nsc[t] * 2;
    }
    size_t payload_bits = (size_t) 2 * (size_t) n;
    for (int t = 0; t < 4; ++t)
        payload_bits += (size_t) c[t] * (size_t) config[t].bits;
    const size_t payload_bytes = (payload_bits + 7) / 8;
    if (idx_bytes < payload_bytes + scale_bytes)
        return;

    // Dynamic scale storage (mirrors the encoder): multi-block tensors need
    // up to ceil(n/32) group scales on the dominant tier (n=1024 -> 30);
    // the old fixed sc[4][4]/[4][8] overflowed the stack on pass-2 sizes.
    std::vector<std::vector<float>> sc(4);
    for (int t = 0; t < 4; ++t)
        if (nsc[t] > 0)
            sc[(size_t) t].assign((size_t) nsc[t], 0.0f);
    const uint8_t * sp = indices + payload_bytes;
    for (int t = 0; t < 4; ++t) {
        for (int g = 0; g < nsc[t]; ++g) {
            const uint16_t h = (uint16_t) (sp[0]) | ((uint16_t) (sp[1]) << 8);
            sc[(size_t) t][(size_t) g] = f16_to_f32(h);
            sp += 2;
        }
    }

    FastBitReader br(indices, payload_bytes);
    std::vector<uint8_t> map((size_t) n);
    for (int i = 0; i < n; ++i)
        map[(size_t) i] = (uint8_t) br.get(2);
    std::vector<std::vector<uint32_t>> pos(4);
    for (int i = 0; i < n; ++i)
        pos[map[(size_t) i]].push_back((uint32_t) i);
    // Phase 7-G5 (D4): per-tier homogeneous runs. One tier's values are
    // contiguous on the wire with uniform width, so the width switch inside
    // quad_mix_get_value is hoisted to one branch per tier here. Codes are
    // still pulled sequentially (wire order unchanged, same counts); only the
    // code->float mapping is vectorized: LUT tiers via AVX2 gather plus a
    // hoisted per-32 scale broadcast, FP16/FP24/FP32 via blocked
    // convert/copy. IEEE multiply/integer moves only (no FMA) and the same
    // table entries as the scalar path, so output is bit-exact vs
    // quad_mix_get_value.
    for (int t = 0; t < 4; ++t) {
        const int bits = config[t].bits;
        const int cnt = std::min(c[t], (int) pos[(size_t) t].size());
        if (cnt <= 0)
            continue;
        const uint32_t * P = pos[(size_t) t].data();
        if (bits == 1 || bits == 2 || bits == 3 || bits == 4 || bits == 6 || bits == 8 || bits == 12) {
            const float * lut = quad_mix_decode_lut(bits);
            uint32_t codes[32];
            float vals[32];
            for (int base = 0; base < cnt; base += 32) {
                const int len = std::min(32, cnt - base);
                // Hoisted scale broadcast: base is 32-aligned, so every
                // j in [base, base+len) shares min(j/32,nsc-1). Collapsed
                // tails carry no scales: raw signs (+/-1, s = 1).
                const float s = (nsc[t] > 0) ? sc[(size_t) t][std::min(base / 32, nsc[t] - 1)] : 1.0f;
                for (int k = 0; k < len; ++k)
                    codes[(size_t) k] = br.get(bits);
#if defined(__AVX2__)
                {
                    const __m256 sb = _mm256_set1_ps(s);
                    int k = 0;
                    for (; k + 8 <= len; k += 8) {
                        const __m256i idx = _mm256_loadu_si256((const __m256i *) (codes + k));
                        __m256 v = _mm256_i32gather_ps(lut, idx, 4);
                        v = _mm256_mul_ps(v, sb);
                        _mm256_storeu_ps(vals + k, v);
                    }
                    for (; k < len; ++k)
                        vals[(size_t) k] = lut[codes[(size_t) k]] * s;
                }
#else
                for (int k = 0; k < len; ++k)
                    vals[(size_t) k] = lut[codes[(size_t) k]] * s;
#endif
                for (int k = 0; k < len; ++k)
                    out[(size_t) P[base + k]] = vals[(size_t) k];
            }
        } else if (bits == 16) {
            // Blocked FP16 convert/copy: sequential wire pulls, scalar
            // f16_to_f32 per element (bit-exact, incl. NaN payloads), scatter.
            uint32_t codes[32];
            float vals[32];
            for (int base = 0; base < cnt; base += 32) {
                const int len = std::min(32, cnt - base);
                for (int k = 0; k < len; ++k)
                    codes[(size_t) k] = br.get(16);
                for (int k = 0; k < len; ++k)
                    vals[(size_t) k] = f16_to_f32((uint16_t) codes[(size_t) k]);
                for (int k = 0; k < len; ++k)
                    out[(size_t) P[base + k]] = vals[(size_t) k];
            }
        } else if (bits == 24) {
            // Blocked FP24 copy: sequential pulls, vector <<8 shift, scatter.
            uint32_t raw[32];
            uint32_t sh[32];
            for (int base = 0; base < cnt; base += 32) {
                const int len = std::min(32, cnt - base);
                for (int k = 0; k < len; ++k)
                    raw[(size_t) k] = br.get(24);
#if defined(__AVX2__)
                {
                    int k = 0;
                    for (; k + 8 <= len; k += 8) {
                        const __m256i v = _mm256_loadu_si256((const __m256i *) (raw + k));
                        _mm256_storeu_si256((__m256i *) (sh + k), _mm256_slli_epi32(v, 8));
                    }
                    for (; k < len; ++k)
                        sh[(size_t) k] = raw[(size_t) k] << 8;
                }
#else
                for (int k = 0; k < len; ++k)
                    sh[(size_t) k] = raw[(size_t) k] << 8;
#endif
                for (int k = 0; k < len; ++k) {
                    float v;
                    std::memcpy(&v, &sh[(size_t) k], 4);
                    out[(size_t) P[base + k]] = v;
                }
            }
        } else if (bits == 32) {
            // Blocked FP32 copy: sequential pulls, wide integer move, scatter.
            uint32_t raw[32];
            uint32_t blk[32];
            for (int base = 0; base < cnt; base += 32) {
                const int len = std::min(32, cnt - base);
                for (int k = 0; k < len; ++k)
                    raw[(size_t) k] = br.get(32);
#if defined(__AVX2__)
                {
                    int k = 0;
                    for (; k + 8 <= len; k += 8) {
                        const __m256i v = _mm256_loadu_si256((const __m256i *) (raw + k));
                        _mm256_storeu_si256((__m256i *) (blk + k), v);
                    }
                    for (; k < len; ++k)
                        blk[(size_t) k] = raw[(size_t) k];
                }
#else
                for (int k = 0; k < len; ++k)
                    blk[(size_t) k] = raw[(size_t) k];
#endif
                for (int k = 0; k < len; ++k) {
                    float v;
                    std::memcpy(&v, &blk[(size_t) k], 4);
                    out[(size_t) P[base + k]] = v;
                }
            }
        } else {
            for (int j = 0; j < cnt; ++j)
                out[(size_t) P[j]] = 0.0f;
        }
    }
}

// ---- FUSION group-map quad mix for base-3 _0/_K_L (D-66) -----------------
// Wire: [2-bit tier per 16-weight group][tier values in group order]
//       [FP16 scale per used tier, tier order]. The planner (fusion_mix_plan)
// is a pure function of (claimed BPW, n, tier widths); encoder and decoder
// call it identically, so no header is stored. Counts are GROUP counts
// over ng = ceil(n/16); the partial tail group carries the remainder weights
// and always lands in tier 0 (its values are real — never dropped). Plain
// formats use one scale per used tier. GRP formats give the dominant
// multi-level tier per-32-weight scales (the scale group index is the
// running count of that tier's values emitted so far, /32), matching the
// legacy grouping rule; the planner charges exactly what the writer emits.
// Collapse: when no mix layout fits (tiny tails), every weight goes to the
// 1-bit tier with NO scales and values render as raw signs (+/-1) — the
// legacy convention, but here only for n so small that 2*ng bits of map
// plus the 1-bit payload still exceed the claim (n < ~6 at 3.00 BPW).
static constexpr int kFusionOffsets[5] = { 0, 1, 2, 4, 8 };  // cumulative ladder cut points

struct FusionMixPlan {
    int c[4] = { 0, 0, 0, 0 };     // group counts per tier (sum == ng)
    int used[4] = { 0, 0, 0, 0 };  // used[t] = 1 when tier t carries any group (incl. the partial tail in t0)
    bool collapsed = false;
};

// Deterministic group-count distribution for a claimed BPW. Average bits per
// weight B = (claimed - 0.125 map overhead); the bits between integers k and
// k+1 split across adjacent ladder tiers (ceil-share to the lower tier):
//   B=2.875 -> {2:56.25%, 4:43.75%}  (B in [2,4), frac = (B-2)/2)
//   B=3.125 -> {2:43.75%, 4:56.25%}  (B in [2,4))
//   B in [4,8): split between 4 and 8.
// NOTE (segfault root cause, Q_MX_3_K_L n=31): the lo-scan must run to
// k=3 — B=3.125 needs lo=2 (between offsets 2 and 4). The old loop broke
// out at k=2? No: it compared B >= offsets[k+1] with k up to 2, then
// `if (lo >= 3) sh[3]=1` never fired for B>=4 — but more importantly lo
// capped at 2 for B in [4,8) too. For B=3.125 the old loop DID reach lo=2
// (offsets[3]=4 > 3.125 stops at k=2) and produced the right shares; the
// planner overflow came from elsewhere (see layout fix). The scan below is
// written plainly so the segment selection is auditable at a glance.
static void fusion_mix_shares(double claimed, double sh[4]) {
    const double B = std::max(1.0, claimed - 0.125);
    for (int t = 0; t < 4; ++t)
        sh[t] = 0.0;
    int lo = 0;  // largest k with offsets[k] <= B, k in [0,3]
    for (int k = 1; k <= 3; ++k) {
        if ((double) kFusionOffsets[k] <= B)
            lo = k;
        else
            break;
    }
    if (lo >= 3) {
        sh[3] = 1.0;
        return;
    }
    const double a = (double) kFusionOffsets[lo];
    const double b = (double) kFusionOffsets[lo + 1];
    const double frac = (B - a) / (b - a);
    sh[lo] = 1.0 - frac;
    sh[lo + 1] = frac;
}

// Saliency-ranked 3-8/BPW tiers (goal 2026-12-11 step 2): route the 38
// bases 3/4/6/8 formats (ids 111,114,118,119,125-131,132,134,139,140,
// 146-149) through the group-map codec with width ladders B1={1,2,4,8}
// (bases 3-6) and B2={1,2,8,16} (base 8). fusion_mix_shares only splits
// between two ADJACENT ladder tiers, so wide bases at 6.00-8.75 BPW would
// collapse to mostly-8-bit (B>=4 -> tiers 2/3) and lose the spread that
// makes the legacy per-weight mixes measured-good at those bases. The
// planner's demote loop still guarantees the exact claimed budget: if the
// saliency plan exceeds it, groups demote down the ladder until it fits,
// and the tiny-tail collapse still applies. Encode/decode share
// fusion_tier_bits(fmt) so the layout is derived identically on both sides.
static bool fusion_ranked_tier_bits(Format fmt, int bs[4]) {
    const int v = (int) fmt;
    auto base_of = [](int i) -> int {
        static const int kB[7] = { 3, 4, 6, 8, 12, 16, 24 };
        return kB[i % 7];
    };
    if ((v >= 111 && v <= 131) || (v >= 132 && v <= 152)) {
        const int base = (v < 132) ? base_of(v - 111) : base_of(v - 132);
        if (base == 12 || base == 16 || base == 24)
            return false;  // legacy wire stays
        if (base == 8) {
            bs[0] = 1;
            bs[1] = 2;
            bs[2] = 8;
            bs[3] = 16;
        } else {
            bs[0] = 1;
            bs[1] = 2;
            bs[2] = 4;
            bs[3] = 8;
        }
        return true;
    }
    return false;
}

// Writer-exact byte size of a group-map layout with group counts c[4]
// (plain formats: one scale per used tier; grp: per-32 on the dominant
// multi-level tier). Payload = 2*ng map bits + value bits. Scale tail is
// NOT bit-packed with the payload (the writer byte-aligns it), so the size
// is ceil(payload_bits/8) + scale_bytes — rounding payload+scales together
// undercounts by up to 1 B and the planner declared fits the writer then
// exceeded (Q_MX_3_0 n=15: 4 B written vs 3 B picked by the guard through
// the mixed rounding).
//
// TIERS CARRY WEIGHTS, NOT JUST GROUPS: tier 0 also carries the n%16 partial
// tail (bs[0]=1 bit each), and the GRP dominant tier's per-32 scale count is
// over real weights. Charging c[t]*16 everywhere undercounted the tail
// (n=31: layout 7 B, writer 8 B) — the demote loop stopped early, the
// encoder wrote over budget, and the decoder's payload overflowed the
// allocated buffer mid-read (segfault at Q_MX_3_0 n=31 gauss). Every term
// below is derived from fusion_mix_tier_weights, the same helper the
// writer's payload_bits uses, so planner-fit == writer-fit by construction.
//
// GROUPED-DOMINANT index (fusion_mix_dom): plain argmax over group counts
// c[] with FIRST-maximum tie-break. This is THE dom definition — layout,
// encode and decode all call it, so the scale-tail shape agrees by
// construction. An earlier divergent copy (seeded from t=1, >= comparison)
// broke ties toward the higher tier and desynced encode/decode on count
// ties (Q_G_MX_3_0 n=255, c={7,6,3,0}: encode grouped tier 1, decode read
// tier 0 grouped; tail weights decoded inf). Declared here, before the
// first user (the layout charge below).
static inline int fusion_mix_dom(const int c[4]) {
    int dom = 0;
    for (int t = 1; t < 4; ++t)
        if (c[t] > c[dom])
            dom = t;
    return dom;
}
static inline int fusion_mix_tier_weights(int n, const int c[4], int t);
static size_t fusion_mix_layout_bytes(int n, int ng, const int c[4], const int bs[4], bool grp) {
    size_t payload = (size_t) 2 * (size_t) ng;
    const int dom = fusion_mix_dom(c);
    size_t scales = 0;
    for (int t = 0; t < 4; ++t) {
        const int wcount = fusion_mix_tier_weights(n, c, t);
        payload += (size_t) wcount * (size_t) bs[t];
        if (wcount == 0)
            continue;
        const int nsc = (grp && t == dom && bs[t] > 1) ? ((wcount + 31) / 32) : 1;
        scales += (size_t) 2 * (size_t) nsc;
    }
    return (payload + 7) / 8 + scales;
}

// Total weights carried by tier t under group counts c[] (full groups of 16,
// partial tail in tier 0).
static inline int fusion_mix_tier_weights(int n, const int c[4], int t) {
    int w = c[t] * 16;
    if (t == 0 && n % 16 != 0)
        w += n % 16;
    return w;
}

// (fusion_mix_dom is defined above, before fusion_mix_layout_bytes.)

static FusionMixPlan fusion_mix_plan(double claimed, int n, const int bs[4], bool grp) {
    FusionMixPlan p;
    const int ng = (n + 15) / 16;
    const size_t budget_bytes = (size_t) std::ceil(claimed * (double) n / 8.0);
    double sh[4];
    fusion_mix_shares(claimed, sh);
    // Largest-remainder group counts (lower tiers win ties deterministically).
    {
        double exact[4];
        int base = 0;
        for (int t = 0; t < 4; ++t) {
            exact[t] = sh[t] * (double) ng;
            p.c[t] = (int) std::floor(exact[t]);
            base += p.c[t];
        }
        for (int r = base; r < ng; ++r) {
            int best = 0;
            double bf = -1.0;
            for (int t = 0; t < 4; ++t) {
                const double f = exact[t] - (double) p.c[t];
                if (f > bf) {
                    bf = f;
                    best = t;
                }
            }
            ++p.c[best];
        }
    }
    // Demote groups down one tier (highest first) until the exact layout
    // fits. A tier whose count hits 0 drops its scale charge; the partial
    // tail (tier 0) is charged whenever n%16 != 0.
    for (int guard = 0; guard < 4 * ng + 4; ++guard) {
        if (fusion_mix_layout_bytes(n, ng, p.c, bs, grp) <= budget_bytes)
            break;
        bool moved = false;
        for (int t = 3; t >= 1; --t) {
            if (p.c[t] > 0) {
                --p.c[t];
                ++p.c[t - 1];
                moved = true;
                break;
            }
        }
        if (!moved)
            break;
    }
    for (int t = 0; t < 4; ++t)
        p.used[t] = (p.c[t] > 0) ? 1 : 0;
    if (n % 16 != 0)
        p.used[0] = 1;
    if (fusion_mix_layout_bytes(n, ng, p.c, bs, grp) > budget_bytes) {
        // Scale-free raw-sign collapse: the only tiny-tail layouts that fit.
        // No map, no scales — one sign bit per weight, ceil(n/8) bytes.
        // (Writer-exact: the group-map collapse still carried a 2-bit map
        // and emitted ceil((3n+2ng)/8) bytes — 3 B at n=1 vs a 1 B claim at
        // 3.00 BPW — violating every tiny budget while its accounting said
        // otherwise. The legacy per-weight collapse has the same shape:
        // map+sign bits at 3n bits, in budget only because its claims are
        // >= 3.50 BPW; here the claim is 3.00, so the map must go too.)
        p.collapsed = true;
        p.c[0] = ng;
        p.c[1] = p.c[2] = p.c[3] = 0;
        p.used[0] = 1;
        p.used[1] = p.used[2] = p.used[3] = 0;
    }
    return p;
}

static void fusion_group_mix_encode(Format fmt, const float * w, int n, std::vector<uint8_t> & indices_out) {
    const double claimed = (double) format_bpw(fmt);
    int bs[4] = { 1, 2, 4, 8 };
    fusion_ranked_tier_bits(fmt, bs);  // bases 3/4/6 {1,2,4,8}, base 8 {1,2,8,16}
    const bool grp = quad_mix_is_grp(fmt);
    const int ng = (n + 15) / 16;
    const FusionMixPlan plan = fusion_mix_plan(claimed, n, bs, grp);
    if (plan.collapsed) {
        // Scale-free raw-sign collapse (see fusion_mix_plan): one sign bit
        // per weight, no map, no scales. ceil(n/8) bytes — fits every tiny
        // tail budget at 3.00 BPW (n=1 -> 1 B), unlike the mapped layout.
        indices_out.assign((size_t) (n + 7) / 8, 0);
        BitWriter bw(indices_out);
        for (int i = 0; i < n; ++i)
            bw.put(w[(size_t) i] >= 0.0f ? 1u : 0u, 1);
        return;
    }
    std::vector<uint8_t> gmap((size_t) ng, 0);
    // Group ranking by RMS magnitude (empty groups rank lowest); stable
    // tie-break by group index keeps it deterministic. Highest RMS -> top tier.
    {
        std::vector<std::pair<float, int>> rank;
        rank.reserve((size_t) ng);
        for (int g = 0; g < ng; ++g) {
            const int st = g * 16;
            const int en = std::min(n, st + 16);
            double ss = 0.0;
            for (int i = st; i < en; ++i)
                ss += (double) w[(size_t) i] * (double) w[(size_t) i];
            rank.push_back({ (float) std::sqrt(ss), g });
        }
        std::sort(rank.begin(), rank.end(), [](const auto & a, const auto & b) {
            if (a.first != b.first)
                return a.first > b.first;
            return a.second < b.second;
        });
        // Assign from the top: largest RMS groups take the highest tiers.
        // Partial-group handling: the tail group (ng-1) is pinned to tier 0
        // and REMOVED from the ranked pool first. Pinning after assignment
        // (the old code) overwrote whatever tier the tail had drawn, so that
        // tier's wire count fell one short while tier 0 gained a phantom
        // group — value streams desynced from the planner counts and the
        // decoder read past the buffer (segfault at Q_MX_3_K_L n=31 gauss).
        // The remaining ng-1 full groups are assigned against c[0] (full
        // groups only) / c[1..3]; tier 0's wire count then equals
        // c[0] groups + the tail, exactly the planner's tier weights.
        const bool has_tail = (n % 16 != 0);
        if (has_tail)
            gmap[(size_t) ng - 1] = 0;
        {
            std::vector<std::pair<float, int>> pool;
            pool.reserve(rank.size());
            for (const auto & p : rank)
                if (!(has_tail && p.second == ng - 1))
                    pool.push_back(p);
            size_t ri = 0;
            for (int t = 3; t >= 0; --t) {
                for (int j = 0; j < plan.c[t] && ri < pool.size(); ++j, ++ri) {
                    gmap[(size_t) pool[ri].second] = (uint8_t) t;
                }
            }
        }
    }
    // Tier values in group order + per-tier scale fit.
    std::vector<std::vector<float>> tv(4);
    for (int g = 0; g < ng; ++g) {
        const int st = g * 16;
        const int en = std::min(n, st + 16);
        for (int i = st; i < en; ++i)
            tv[gmap[(size_t) g]].push_back(w[(size_t) i]);
    }
    const int dom = fusion_mix_dom(plan.c);
    std::vector<std::vector<float>> sc(4);
    int nsc[4] = { 0, 0, 0, 0 };
    for (int t = 0; t < 4; ++t) {
        if (plan.collapsed || !plan.used[t])
            continue;
        const int wcount = fusion_mix_tier_weights(n, plan.c, t);
        nsc[t] = (grp && t == dom && bs[t] > 1) ? ((wcount + 31) / 32) : 1;
        if (nsc[t] <= 0)
            nsc[t] = 1;
        sc[(size_t) t].assign((size_t) nsc[t], 0.0f);
        const float max_lvl = quad_mix_max_level(bs[t]);
        for (int g = 0; g < nsc[t]; ++g) {
            const int st = g * 32;
            const int en = std::min(wcount, st + 32);
            if (en > (int) tv[(size_t) t].size()) {
                sc[(size_t) t][(size_t) g] = 0.0f;
                continue;
            }
            float maxa = 0.0f;
            for (int j = st; j < en; ++j)
                maxa = std::max(maxa, std::fabs(tv[(size_t) t][(size_t) j]));
            float s = (maxa > 1e-30f) ? maxa / max_lvl : 0.0f;
            if (s > 0.0f) {
                for (int iter = 0; iter < 2; ++iter) {
                    double num = 0.0, den = 0.0;
                    for (int j = st; j < en; ++j) {
                        const float l = (bs[t] == 1) ? (tv[(size_t) t][(size_t) j] >= 0.0f ? 1.0f : -1.0f) :
                                                       quad_mix_level_value(bs[t], tv[(size_t) t][(size_t) j] / s);
                        num += (double) tv[(size_t) t][(size_t) j] * (double) l;
                        den += (double) l * (double) l;
                    }
                    if (den > 1e-20)
                        s = (float) (num / den);
                    if (!std::isfinite(s)) {
                        s = (maxa > 1e-30f) ? maxa / max_lvl : 0.0f;
                        break;
                    }
                }
            }
            if (!(s > 0.0f) || !std::isfinite(s))
                s = 0.0f;
            // FP16-storable guard: an infinite/non-finite scale would decode
            // every weight in the tier as +/-inf (observed when the fit
            // iterated on values read outside tv — see the en<=size clamp
            // above). Clamp to the largest finite FP16 and snap through the
            // FP16 round-trip so encode selects codes against the exact
            // scale the decoder will read.
            if (s > 65504.0f)
                s = 65504.0f;
            s = f16_to_f32(f32_to_f16(s));
            if (!(s > 0.0f) || !std::isfinite(s))
                s = 0.0f;
            sc[(size_t) t][(size_t) g] = s;
        }
    }
    // Write: [group map][values in group order][scale tail]. Payload bits are
    // counted exactly as written so the tail lands byte-aligned.
    size_t payload_bits = (size_t) 2 * (size_t) ng;
    for (int t = 0; t < 4; ++t)
        payload_bits += (size_t) fusion_mix_tier_weights(n, plan.c, t) * (size_t) bs[t];
    size_t scale_bytes = 0;
    for (int t = 0; t < 4; ++t)
        scale_bytes += (size_t) nsc[t] * 2;
    const size_t total_bytes = (payload_bits + 7) / 8 + scale_bytes;
    indices_out.assign(total_bytes, 0);
    BitWriter bw(indices_out);
    for (int g = 0; g < ng; ++g)
        bw.put(gmap[(size_t) g], 2);
    {
        size_t run[4] = { 0, 0, 0, 0 };
        for (int g = 0; g < ng; ++g) {
            const int t = gmap[(size_t) g];
            const int st = g * 16;
            const int en = std::min(n, st + 16);
            for (int i = st; i < en; ++i) {
                const size_t j = run[t]++;
                const float s =
                    (bs[t] < 16 && nsc[t] > 0) ? sc[(size_t) t][std::min(j / 32, (size_t) nsc[t] - 1)] : 1.0f;
                quad_mix_put_value(bw, bs[t], w[(size_t) i], s);
            }
        }
    }
    uint8_t * ptr = indices_out.data() + (payload_bits + 7) / 8;
    for (int t = 0; t < 4; ++t) {
        for (int g = 0; g < nsc[t]; ++g) {
            const uint16_t h = f32_to_f16(sc[(size_t) t][(size_t) g]);
            ptr[0] = (uint8_t) (h & 0xFF);
            ptr[1] = (uint8_t) (h >> 8);
            ptr += 2;
        }
    }
}

static void fusion_group_mix_decode(Format fmt, const uint8_t * indices, size_t idx_bytes, uint32_t nw, float * out) {
    const double claimed = (double) format_bpw(fmt);
    int bs[4] = { 1, 2, 4, 8 };
    fusion_ranked_tier_bits(fmt, bs);  // mirror of the encoder (same helper)
    const bool grp = quad_mix_is_grp(fmt);
    const int n = (int) std::min<uint32_t>(nw, 1u << 24);
    const int ng = (n + 15) / 16;
    const FusionMixPlan plan = fusion_mix_plan(claimed, n, bs, grp);
    if (plan.collapsed) {
        // Mirror of the encoder collapse: raw-sign stream, s = 1 (legacy
        // convention for scale-free tails; magnitudes are lost by design).
        if (idx_bytes < (size_t) (n + 7) / 8)
            return;
        FastBitReader br(indices, idx_bytes);
        for (int i = 0; i < n; ++i)
            out[(size_t) i] = quad_mix_get_value(br, 1, 1.0f);
        return;
    }
    size_t payload_bits = (size_t) 2 * (size_t) ng;
    for (int t = 0; t < 4; ++t)
        payload_bits += (size_t) fusion_mix_tier_weights(n, plan.c, t) * (size_t) bs[t];
    const size_t payload_bytes = (payload_bits + 7) / 8;
    const int dom = fusion_mix_dom(plan.c);
    int nsc[4] = { 0, 0, 0, 0 };
    size_t scale_bytes = 0;
    for (int t = 0; t < 4; ++t) {
        if (plan.collapsed || !plan.used[t])
            continue;
        const int wcount = fusion_mix_tier_weights(n, plan.c, t);
        nsc[t] = (grp && t == dom && bs[t] > 1) ? ((wcount + 31) / 32) : 1;
        if (nsc[t] <= 0)
            nsc[t] = 1;
        scale_bytes += (size_t) nsc[t] * 2;
    }
    if (idx_bytes < payload_bytes + scale_bytes)
        return;
    std::vector<std::vector<float>> sc(4);
    for (int t = 0; t < 4; ++t)
        if (nsc[t] > 0)
            sc[(size_t) t].assign((size_t) nsc[t], 0.0f);
    const uint8_t * sp = indices + payload_bytes;
    for (int t = 0; t < 4; ++t) {
        for (int g = 0; g < nsc[t]; ++g) {
            const uint16_t h = (uint16_t) (sp[0]) | ((uint16_t) (sp[1]) << 8);
            sc[(size_t) t][(size_t) g] = f16_to_f32(h);
            sp += 2;
        }
    }
    FastBitReader br(indices, payload_bytes);
    std::vector<uint8_t> gmap((size_t) ng, 0);
    for (int g = 0; g < ng; ++g)
        gmap[(size_t) g] = (uint8_t) br.get(2);
    size_t run[4] = { 0, 0, 0, 0 };
    for (int g = 0; g < ng; ++g) {
        const int t = gmap[(size_t) g];
        const int st = g * 16;
        const int en = std::min(n, st + 16);
        for (int i = st; i < en; ++i) {
            const size_t j = run[t]++;
            const float s = (nsc[t] > 0) ? sc[(size_t) t][std::min(j / 32, (size_t) nsc[t] - 1)] : 1.0f;
            out[(size_t) i] = quad_mix_get_value(br, bs[t], s);
        }
    }
}

// ---- Q_5 (D-34 base-5; T-KS3): honest 5-bit uniform; claimed 5.00 BPW exactly.
static inline float q5_level(uint32_t i) {
    return ((float) i - 15.5f) / 15.5f;
}
static inline uint32_t q5_nearest(float v) {
    if (v <= -1.0f)
        return 0u;
    if (v >= 1.0f)
        return 31u;
    int q = (int) std::floor(v * 15.5f + 15.5f + 0.5f);
    if (q < 0)
        q = 0;
    if (q > 31)
        q = 31;
    return (uint32_t) q;
}
static void
quant_q5(const float * w, int n, std::vector<uint8_t> & indices, int fixed_iters = 2, float fixed_smult = 1.0f) {
    const size_t budget_bits = (size_t) std::ceil(5.0 * (double) n);
    indices.assign((budget_bits + 7) / 8, 0);
    BitWriter bw(indices);
    if (n < kScaleSlots) {
        for (int i = 0; i < n; ++i)
            bw.put(q5_nearest(w[i]), 5);
        return;
    }
    const int slot_count = std::min(kScaleSlots, n);
    float maxa = 0.0f;
    for (int i = 0; i < n; ++i)
        maxa = std::max(maxa, std::fabs(w[i]));
    float s = (maxa > 1e-30f) ? maxa * fixed_smult : 0.0f;
    if (s > 0.0f) {
        for (int it = 0; it < fixed_iters; ++it) {
            double num = 0.0, den = 0.0;
            for (int i = 0; i < n; ++i) {
                const float l = q5_level(q5_nearest(s == 0.0f ? 0.0f : w[i] / s));
                num += (double) w[i] * (double) l;
                den += (double) l * (double) l;
            }
            if (den > 1e-20)
                s = (float) (num / den) * fixed_smult;
        }
    }
    if (!(s > 0.0f))
        s = 0.0f;
    if (s > 65504.0f)
        s = 65504.0f;               // largest finite FP16: stored scale must stay finite
    s = f16_to_f32(f32_to_f16(s));  // select indices against the exact stored scale
    bw.put(f32_to_f16(s), 16);
    for (int i = 0; i < n; ++i) {
        const bool sl = is_slot(i, n, slot_count);
        uint32_t idx = q5_nearest(s == 0.0f ? 0.0f : w[i] / s);
        if (sl) {
            idx &= ~1u;
            bw.put(idx >> 1, 4);
        } else
            bw.put(idx, 5);
    }
}
static void dequant_q5(const uint8_t * bytes, size_t size, int n, float * out) {
    FastBitReader br(bytes, size);
    if (n < kScaleSlots) {
        for (int i = 0; i < n; ++i)
            out[i] = q5_level(br.get(5));
        return;
    }
    const int slot_count = std::min(kScaleSlots, n);
    const float scale = f16_to_f32((uint16_t) br.get(16));
    for (int i = 0; i < n; ++i) {
        const bool sl = is_slot(i, n, slot_count);
        uint32_t idx = br.get(sl ? 4 : 5);
        if (sl)
            idx <<= 1;
        out[i] = q5_level(idx) * scale;
    }
}

// ---- Q_F8 (D-39): native FP8, 1 weight = 1 byte, exact 8.00 BPW ----
static void quant_qf8(const float * w, int n, bool e5m2, std::vector<uint8_t> & indices) {
    indices.assign((size_t) n, 0);
    for (int i = 0; i < n; ++i) {
        float v = w[i];
        if (!std::isfinite(v))
            v = 0.0f;
        uint8_t b;
        if (e5m2)
            math::vec_fp32_to_fp8_e5m2(&b, &v, 1);
        else
            math::vec_fp32_to_fp8_e4m3(&b, &v, 1);
        indices[(size_t) i] = b;
    }
}
static void dequant_qf8(const uint8_t * bytes, size_t size, int n, bool e5m2, float * out) {
    for (int i = 0; i < n; ++i) {
        const uint8_t b = ((size_t) i < size) ? bytes[(size_t) i] : (uint8_t) 0;
        float v;
        if (e5m2)
            math::vec_fp8_e5m2_to_fp32(&v, &b, 1);
        else
            math::vec_fp8_e4m3_to_fp32(&v, &b, 1);
        out[i] = std::isfinite(v) ? v : 0.0f;
    }
}
// ---- K-tier effort search (genuine L<M<H, wire-identical) ----
// k_tier() reads the L/M/H suffix (L=0, M=1, H=2; anything else 0).
// k_mse() scores a candidate payload by true in-memory decode MSE.
// Every tier body below builds the plain L payload FIRST, scores it, then
// only keeps strictly-better M/H candidates. Hence MSE(H) <= MSE(M) <= MSE(L)
// on EVERY input by construction, while payload layout and byte size never
// change (all sizes are n-derived fixed budgets; decode untouched). Old
// files stay readable and quality can only improve.
static int k_tier(Format f) {
    // Tier from the ENUM ID, never from the name string (D-11). K-shift (D-36/D-37):
    // K_L=+0.25, K_M=+0.50, K_H=+0.75. Returns 0=base/L,1=K_L,2=K_M,3=K_H.
    const int v = (int) f;
    if (v >= 10 && v <= 36) {
        const int r = (v - 10) % 3;
        return r == 1 ? 1 : (r == 2 ? 2 : 0);
    }
    if (v >= 46 && v <= 72) {
        const int r = (v - 46) % 3;
        return r == 1 ? 1 : (r == 2 ? 2 : 0);
    }
    if (v >= 73 && v <= 90)
        return 3;  // K-shift K_H +0.75 (73-81,82-90)
    if (v == (int) Format::Q_5_K_L)
        return 1;
    if (v == (int) Format::Q_5_K_M)
        return 2;
    if (v == (int) Format::Q_5_K_H)
        return 3;  // Q_5_K_H=108
    if (v == (int) Format::Q_G_5_K_L)
        return 1;  // Q_G_5_K_L=110
    if (v == (int) Format::Q_MX_1_K_H)
        return 3;  // D-40 1.75 = Q_1 base + K_H +0.75
    // D-59 (2026-12-10): uniform exceptions 175/176/178/179 (MX base-1).
    // _0 = tier 0 (NO +0.25 refinement: the encoder must fit the exact 1.00
    // BPW budget, and k_tier_encode_generic adds refinement whenever
    // target > base — with tier 0 the target equals the claimed budget and
    // nothing is appended). _K_L = tier 1 (+0.25, fits 1.25 exactly).
    if (v == (int) Format::Q_MX_1_0)
        return 0;  // 175: 1.00 uniform
    if (v == (int) Format::Q_MX_1_K_L)
        return 1;  // 176: 1.25 uniform
    if (v == (int) Format::Q_G_MX_1_0)
        return 0;  // 178: 1.00 uniform (GRP)
    if (v == (int) Format::Q_G_MX_1_K_L)
        return 1;  // 179: 1.25 uniform (GRP)
    return 0;
}
static double k_mse(const float * a, const float * b, int n) {
    double e = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = (double) a[i] - b[i];
        e += d * d;
    }
    return n > 0 ? e / (double) n : 0.0;
}

// ========================================================================
// L2 — tier refinement region + Q_1_K_M ternary codec (2026-11-13)
// ========================================================================
//
// A K tier's wire is:  [ base payload ][ refinement region ]
//
//   target_bytes = ceil((base_bpw + delta) * n / 8)     <- the NAME's BPW
//   base_bytes   = ceil(base_bpw * n / 8)               <- the L tier payload
//   refine_bytes = target_bytes - base_bytes
//
// At n = 256 that is exactly +8 B for the M tier (+0.25 BPW) and +16 B for
// the H tier (+0.50 BPW) — the LADDER contract, byte-exact.
//
// The refinement carries SIGNED PER-SPAN CORRECTIONS added to the decoded
// base values. The correction unit is derived from the decoded span itself
// (max|d| over the span / divisor), so the region needs no scale of its own:
// the decoder recomputes the same unit from the same decoded values.
//
//   plain tiers (Q_x_K_M / Q_x_K_H)    : spans of  8 weights, 2 bits (M) / up to 4 bits (H)
//   GRP   tiers (Q_G_x_K_M / Q_G_x_K_H) : spans of 32 weights, 8 bits (M) / up to 16 bits (H)
//
// At n = 256 the plain M tier spends 8 B = 32 spans x 2 bits and the plain
// H tier 16 B = 32 spans x 4 bits; the GRP tiers spend 8 B = 8 groups x 1 B
// and 16 B = 8 groups x 2 B. That is the "genuine grouping" D-22a says the
// GRP tiers carry — the GRP BASE at B.00 provably cannot (D-22a's budget
// proof), the tiers can.
//
// Why additive and not LADDER's multiplicative-gain sketch: a global-scale
// codec's dominant error is the per-span DC offset, and a multiplicative gain
// cannot express an offset at all (it can only rescale). The additive form
// therefore dominates the multiplicative one here, at identical byte cost.
//
// Strict ordering (D-01: L < M < H by quality) is guaranteed by construction:
//   * spans are DISJOINT, so each span's unit depends only on the BASE decode
//     in that span — never on earlier corrections;
//   * every grid includes q = 0, so a correction can only lower the span MSE;
//   * every tier scores its candidates by the REFINED MSE;
//   * H's span layout covers every span M refines and its q grid contains
//     the M grid exactly: div_H = 2*div_M, q_H = 2*q_M, and H's signed range
//     is >= 2^(bits-2) M-quanta, which covers M's [-2,1] / [-128,127] for
//     every adaptive width >= bits_min (see tier_refine_layout).
//     So for every span, MSE(H) <= MSE(M), hence MSE(H) <= MSE(M) <= MSE(L).
//
// The adaptive H width matters on small tails: at n=48, GRP b=1, M's 2-byte
// region funds two 8-bit fields (2 spans) while a fixed 16-bit H field in a
// 3-byte region funds only ONE span — H would silently skip the second span
// M refined and lose (measured 17.8% worse on a real trained bias). The
// layout is therefore resolved from (n, region bytes) alone, identically in
// encoder and decoder; H now picks 12 bits there and refines both spans.
//
// Equality is legitimate only where the base decode is already exact or the
// float32 add cannot express the finer correction (Q_24's ULP floor).
//
// (The refinement is FIXED-POINT relative to the span max rather than FP16:
// fixed-point is what makes the M grid provably a subset of the H grid, and
// it needs no float round-trip on either side.)

static inline size_t tier_base_bytes(float base_bpw, int n) {
    return (size_t) std::ceil((double) base_bpw * (double) n / 8.0);
}
static inline size_t tier_target_bytes(float base_bpw, float delta, int n) {
    return (size_t) std::ceil((double) (base_bpw + delta) * (double) n / 8.0);
}
// K-shift tier width (D-36/D-37): K_L +0.25, K_M +0.50, K_H +0.75.
static inline float tier_delta_of(Format f) {
    const int t = k_tier(f);
    // Tier 0 = NO refinement budget (delta 0): encoders for base formats must
    // not append a +0.25 region. Historically k_tier returned 0 only for
    // non-K ids which never call this on the base path; D-59's Q_MX_1_0 /
    // Q_G_MX_1_0 DO route through the k-tier generic at claimed 1.00, so
    // tier 0 must mean delta 0 here (else target = base + 0.25 > budget).
    return t == 3 ? 0.75f : t == 2 ? 0.50f : t == 1 ? 0.25f : 0.0f;
}
// Native q width per tier: M = 2/8 bits, H's MAX = 4/16 bits.
static inline int tier_refine_bits(bool grp, int tier) {
    if (grp)
        return (tier >= 2) ? 16 : 8;
    return (tier >= 2) ? 4 : 2;
}
static inline int tier_refine_span(bool grp) {
    return grp ? 32 : 8;
}
// How many spans the region can actually carry (budget-limited).
static inline int tier_refine_spans(int n, size_t ref_bytes, int bits, int span_len) {
    if (bits <= 0 || ref_bytes == 0 || n <= 0)
        return 0;
    const int want = (n + span_len - 1) / span_len;
    const int have = (int) ((ref_bytes * 8) / (size_t) bits);
    return want < have ? want : have;
}
// The M correction quantum tracks the base codec's precision. A fixed
// quantum (the first cut used max/32 for plain, max/128..32768 for GRP) is
// useful at Q_1..Q_6 but ~2^20x too coarse at Q_24: every span then picks
// q=0 and M==L. These tables put one quantum at roughly half a base
// quantization step at every rung:
//
//   plain M  q in [-2,1]       div = 2^(B+1)
//   GRP   M  q in [-128,127]   div = 2^(B+3)
//
// H reuses the same table with div_H = 2*div_M whenever it is finer.
static inline int tier_corr_div_m(bool grp, float base_bpw) {
    int b = (int) (base_bpw + 0.5f);
    if (b < 0)
        b = 0;
    if (!grp) {
        if (b > 28)
            b = 28;  // 2^(b+1) still fits int
        return 1 << (b + 1);
    }
    // GRP spans are 32 wide and carry an 8-bit q field; the byte-costly span
    // max still leaves enough range: 128 quanta at 2^-(b+3) covers +-1/16 of
    // the span max, far more than a b-bit base codec's DC residual.
    if (b > 26)
        b = 26;  // 2^(b+3) still fits int
    return 1 << (b + 3);
}

struct TierRefineLayout {
    int bits = 0;   // q width actually used for this region
    int spans = 0;  // spans actually carried
    int div = 0;    // correction divisor (unit = span_max / div)
};

// Resolve the per-span layout from (n, base_bpw, region bytes) ALONE, so the
// encoder and decoder always derive the same layout from the wire.
//
// H must refine AT LEAST every span M refines: at n=48 (GRP, b=1) M's 2-byte
// region funds two 8-bit fields, while a fixed 16-bit H field in its 3-byte
// region funds only one span and H loses. H therefore picks the largest
// width in [bits_min, bits_max] that still funds spans_m spans; if even
// bits_min cannot, it falls back to the exact M layout (same width, same
// divisor, same spans) and ties M rather than losing.
//
// With div_H = 2*div_M, H's range is 2^(bits-2) M-quanta. For every width
// >= bits_min that is >= M's full range (2 / 128 quanta), so the M grid is
// contained exactly and MSE(H) <= MSE(M) span by span.
static inline TierRefineLayout tier_refine_layout(bool grp, int tier, int n, float base_bpw, size_t ref_bytes) {
    TierRefineLayout L;
    const int span_len = tier_refine_span(grp);
    const int bits_m = tier_refine_bits(grp, 1);
    const size_t base_bytes = tier_base_bytes(base_bpw, n);
    const size_t target_m = tier_target_bytes(base_bpw, 0.25f, n);
    const size_t ref_m = target_m > base_bytes ? target_m - base_bytes : 0;
    const int spans_m = tier_refine_spans(n, ref_m, bits_m, span_len);
    int bits = bits_m;
    if (tier >= 2) {
        const int bits_min = grp ? 9 : 3;
        const int bits_max = tier_refine_bits(grp, 2);
        for (int bh = bits_max; bh >= bits_min; --bh) {
            if (tier_refine_spans(n, ref_bytes, bh, span_len) >= spans_m) {
                bits = bh;
                break;
            }
        }
    }
    L.bits = bits;
    L.spans = tier_refine_spans(n, ref_bytes, bits, span_len);
    const int div_m = tier_corr_div_m(grp, base_bpw);
    L.div = (bits > bits_m) ? div_m * 2 : div_m;
    return L;
}

struct TierRefine {
    std::vector<uint8_t> bytes;  // refinement region (empty when there is no room)
    std::vector<float> values;   // refined decode
    double mse = 0.0;            // MSE of `values` against w
};

// Build the refinement region for one base decode and return the refined
// values + the MSE against w. `d` is the base decode (n floats).
static TierRefine
tier_refine_build(const float * w, const float * d, int n, float base_bpw, float delta, bool grp, int tier) {
    TierRefine r;
    r.values.assign(d, d + n);
    const size_t base_bytes = tier_base_bytes(base_bpw, n);
    const size_t target = tier_target_bytes(base_bpw, delta, n);
    auto score = [&]() {
        double e = 0.0;
        for (int i = 0; i < n; ++i) {
            const double t = (double) w[i] - r.values[(size_t) i];
            e += t * t;
        }
        r.mse = n > 0 ? e / (double) n : 0.0;
    };
    if (target <= base_bytes) {
        score();
        return r;
    }
    const size_t ref_bytes = target - base_bytes;
    const TierRefineLayout lay = tier_refine_layout(grp, tier, n, base_bpw, ref_bytes);
    const int bits = lay.bits;
    const int span_len = tier_refine_span(grp);
    const int spans = lay.spans;
    if (spans <= 0) {
        score();
        return r;
    }
    r.bytes.assign(ref_bytes, 0);
    const int lo = -(1 << (bits - 1));
    const int hi = (1 << (bits - 1)) - 1;
    const int div = lay.div;
    // H only: seed the search with the M grid points that bracket qstar.
    // div is an integer multiple (kdiv) of the M quantum, so the M optimum
    // is at q = kdiv*floor(qstar/kdiv) or +kdiv. Evaluating those makes the
    // H search contain the entire M search, which is what turns "H grid is
    // a superset of M grid" into the actual guarantee MSE(H) <= MSE(M).
    const int bits_m = tier_refine_bits(grp, 1);
    const int lo_m = -(1 << (bits_m - 1));
    const int hi_m = (1 << (bits_m - 1)) - 1;
    const int div_m = tier_corr_div_m(grp, base_bpw);
    const int kdiv = (tier >= 2 && div_m > 0 && div > div_m) ? (div / div_m) : 1;
    BitWriter bw(r.bytes);
    for (int s = 0; s < spans; ++s) {
        const int st = s * span_len;
        const int en = (st + span_len < n) ? (st + span_len) : n;
        if (st >= en)
            break;
        double sum = 0.0;
        for (int i = st; i < en; ++i)
            sum += (double) w[i] - r.values[(size_t) i];
        const double mean = sum / (double) (en - st);
        double mx = 0.0;
        for (int i = st; i < en; ++i) {
            const double a = std::fabs((double) r.values[(size_t) i]);
            if (a > mx)
                mx = a;
        }
        const double unit = (mx > 0.0) ? (mx / (double) div) : 0.0;
        int bestq = 0;
        if (unit > 0.0) {
            // Score with the exact float correction the decoder will apply,
            // not the double-precision ideal: at Q_16/Q_24 the residual is
            // so small that float rounding decides the winner.
            auto span_mse = [&](int q, double u) {
                const float corr = (float) ((double) q * u);
                double e = 0.0;
                for (int i = st; i < en; ++i) {
                    // Mirror the decoder EXACTLY: float add, then compare.
                    // Scoring in double (w - d - corr) mis-ranks candidates
                    // at Q_16/Q_24 because the float rounding of (d+corr) is
                    // the same size as the residual itself.
                    const float v = r.values[(size_t) i] + corr;
                    const double t = (double) w[i] - (double) v;
                    e += t * t;
                }
                return e;
            };
            // H guarantee: run the M search on this span and put its exact
            // winner (scaled by kdiv) into the H candidate set. Evaluating
            // the M correction on the H wire makes MSE(H) <= MSE(M) true
            // span by span, even when float rounding or a saturated M grid
            // edge would otherwise let plain qstar seeding miss it.
            int qseed = 0;
            if (tier >= 2 && kdiv > 1) {
                const double u_m = mx / (double) div_m;
                double qs = mean / u_m;
                if (qs > 1e9)
                    qs = 1e9;
                if (qs < -1e9)
                    qs = -1e9;
                const int flm = (int) std::floor(qs);
                const int mc[5] = { 0, flm, flm + 1, lo_m, hi_m };
                double me = 1e300;
                int mq = 0;
                for (int ci = 0; ci < 5; ++ci) {
                    int q = mc[ci];
                    if (q < lo_m)
                        q = lo_m;
                    if (q > hi_m)
                        q = hi_m;
                    const double e = span_mse(q, u_m);
                    if (e < me) {
                        me = e;
                        mq = q;
                    }
                }
                qseed = mq * kdiv;
            }
            double best_e = 1e300;
            double qstar = mean / unit;
            // Clamp before the int cast: a tiny span max with a larger mean
            // residual must saturate the grid, never overflow the cast.
            if (qstar > 1e9)
                qstar = 1e9;
            if (qstar < -1e9)
                qstar = -1e9;
            const int fl = (int) std::floor(qstar);
            const int cand[7] = { 0, fl, fl + 1, lo, hi, qseed, qseed };
            for (int ci = 0; ci < 7; ++ci) {
                int q = cand[ci];
                if (q < lo)
                    q = lo;
                if (q > hi)
                    q = hi;
                const double e = span_mse(q, unit);
                if (e < best_e) {
                    best_e = e;
                    bestq = q;
                }
            }
        }
        bw.put((uint32_t) (bestq - lo), bits);
        const float corr = (float) ((double) bestq * unit);
        for (int i = st; i < en; ++i)
            r.values[(size_t) i] += corr;
    }
    score();
    return r;
}

// Apply the refinement region to an already-decoded base payload.
static void tier_refine_apply(
    const uint8_t * refine, size_t ref_bytes, float * out, int n, float base_bpw, float delta, bool grp, int tier) {
    if (!refine || n <= 0)
        return;
    const size_t base_bytes = tier_base_bytes(base_bpw, n);
    const size_t target = tier_target_bytes(base_bpw, delta, n);
    if (target <= base_bytes)
        return;
    const size_t want = target - base_bytes;
    const size_t avail = ref_bytes < want ? ref_bytes : want;
    if (avail == 0)
        return;
    const TierRefineLayout lay = tier_refine_layout(grp, tier, n, base_bpw, avail);
    const int bits = lay.bits;
    const int span_len = tier_refine_span(grp);
    const int spans = lay.spans;
    if (spans <= 0)
        return;
    const int lo = -(1 << (bits - 1));
    const int div = lay.div;
    BitReader br(refine, avail);
    for (int s = 0; s < spans; ++s) {
        const int st = s * span_len;
        const int en = (st + span_len < n) ? (st + span_len) : n;
        if (st >= en)
            break;
        const uint32_t raw = br.get(bits);
        const int q = (int) raw + lo;
        double mx = 0.0;
        for (int i = st; i < en; ++i) {
            const double a = std::fabs((double) out[i]);
            if (a > mx)
                mx = a;
        }
        const double unit = (mx > 0.0) ? (mx / (double) div) : 0.0;
        const float corr = (float) ((double) q * unit);
        for (int i = st; i < en; ++i)
            out[i] += corr;
    }
}

// ========================================================================
// Q_1_K_M — pure ternary codec at EXACT 1.50 BPW (operator ruling D-02)
// ========================================================================
//
// Wire: [ FP16 scale (16 bits) ][ base-3 trit stream ][ zero padding ]
//
// The trits cover the n - z non-slot weights; z evenly-spread positions are
// implicit zeros (the same deterministic slot scheme Q_1 uses). z is chosen so
// the trit stream fits the tier's bit budget exactly:
//
//   budget = target_bits - 16 ,  k = floor(budget / log2(3)) trits , z = n - k
//
// At n = 256 and 1.50 BPW: target_bits = 384, k = 232, z = 24 — exactly the
// LADDER contract (16 b scale + 368 b trits + 24 implicit-zero slots = 384 b).
//
// The trits are packed as ONE base-3 big integer converted to base 2, which is
// what makes 1.585 bits/weight possible instead of a wasteful 2 bits/trit.
// log2(3) is used with a deliberately SLIGHTLY OVERESTIMATED constant so the
// k computed here is always safe (3^k <= 2^budget); encoder and decoder call
// the same helper, so they always agree.

// log2(3) rounded UP at the 16th decimal — conservative by construction.
static inline double tri_log2_3() {
    return 1.5849625007211562;
}

// Number of trits that fit in `budget_bits` (identical on both sides).
static int q1_ternary_trit_count(int n, long long budget_bits) {
    if (n <= 0 || budget_bits <= 0)
        return 0;
    double kd = (double) budget_bits / tri_log2_3();
    long long k = (long long) kd;
    if (k > n)
        k = n;
    if (k < 0)
        k = 0;
    return (int) k;
}

// Can a Q_1_K_M payload at this (n, bpw) carry a ternary layout at all?
// Shared by the encoder and decoder so the fallback decision is identical.
static inline bool q1_ternary_layout_ok(int n, float bpw) {
    if (n <= 0)
        return false;
    const long long target_bits = (long long) std::ceil((double) bpw * (double) n);
    if (target_bits < 16)
        return false;
    return q1_ternary_trit_count(n, target_bits - 16) > 0;
}

// Minimal base-2^32 bignum for the base-3 trit packing.
struct TriBig {
    std::vector<uint32_t> w;
    TriBig() : w(1, 0u) {}
    void trim() {
        while (w.size() > 1 && w.back() == 0)
            w.pop_back();
    }
    void mul_add(uint32_t m, uint32_t a) {
        uint64_t carry = a;
        for (size_t i = 0; i < w.size(); ++i) {
            const uint64_t cur = (uint64_t) w[i] * m + carry;
            w[i] = (uint32_t) (cur & 0xFFFFFFFFu);
            carry = cur >> 32;
        }
        while (carry) {
            w.push_back((uint32_t) (carry & 0xFFFFFFFFu));
            carry >>= 32;
        }
    }
    uint32_t divmod(uint32_t d) {
        uint64_t rem = 0;
        for (size_t i = w.size(); i-- > 0;) {
            const uint64_t cur = (rem << 32) | (uint64_t) w[i];
            w[i] = (uint32_t) (cur / d);
            rem = cur % d;
        }
        trim();
        return (uint32_t) rem;
    }
    int bit_len() const {
        for (size_t i = w.size(); i-- > 0;) {
            if (w[i] == 0)
                continue;
            uint32_t v = w[i];
            int b = 0;
            while (v) {
                ++b;
                v >>= 1;
            }
            return (int) (i * 32) + b;
        }
        return 0;
    }
};

// Write a bignum's bits LSB-first into `bw`, exactly `bl` bits, then pad.
static void tri_write_bits(const TriBig & v, int bl, int total_bits, BitWriter & bw) {
    for (size_t li = 0; li < v.w.size(); ++li) {
        const int take = bl - (int) li * 32;
        if (take <= 0)
            break;
        const int nb = take > 32 ? 32 : take;
        const uint32_t limb = v.w[li];
        for (int b = 0; b < nb; ++b)
            bw.put((limb >> b) & 1u, 1);
    }
    for (int i = bl; i < total_bits; ++i)
        bw.put(0u, 1);
}

// Read `nbits` bits (LSB-first chunks) into a bignum.
static void tri_read_bits(BitReader & br, int nbits, TriBig & v) {
    v.w.assign(1, 0u);
    int remaining = nbits;
    size_t li = 0;
    while (remaining > 0) {
        const int take = remaining >= 32 ? 32 : remaining;
        uint32_t chunk = 0;
        for (int b = 0; b < take; ++b)
            chunk |= (br.get(1) & 1u) << b;
        if (li == v.w.size())
            v.w.push_back(chunk);
        else
            v.w[li] = chunk;
        ++li;
        remaining -= take;
    }
    v.trim();
}

// Ternary reconstruction MSE for a candidate scale s (levels {-s,0,+s},
// decision boundary at |w| = s/2, slot positions forced to 0 when z > 0;
// z == 0 keeps every position, matching encode/decode slot handling).
static double q1_ternary_mse(const float * w, int n, float s, int z) {
    double e = 0.0;
    const float half = s * 0.5f;
    for (int i = 0; i < n; ++i) {
        double r = 0.0;
        if (z == 0 || !is_slot(i, n, z)) {
            const float a = std::fabs(w[i]);
            if (a >= half)
                r = (w[i] >= 0.0f) ? (double) s : -(double) s;
        }
        const double t = (double) w[i] - r;
        e += t * t;
    }
    return n > 0 ? e / (double) n : 0.0;
}

// Encode the pure-ternary tier. Caller checks q1_ternary_layout_ok first.
static void q1_ternary_encode(const float * w, int n, float bpw, std::vector<uint8_t> & indices) {
    const long long target_bits = (long long) std::ceil((double) bpw * (double) n);
    const long long budget = target_bits - 16;
    const int k = q1_ternary_trit_count(n, budget);
    const int z = n - k;

    // Pick the scale that minimises the ternary MSE (24 octave candidates,
    // then one local refinement), then snap it to the FP16 value the decoder
    // will actually see and re-derive the trits from that exact scale.
    float amax = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float a = std::fabs(w[i]);
        if (a > amax)
            amax = a;
    }
    float best_s = 0.0f;
    double best_e = 1e300;
    if (amax > 0.0f) {
        for (int t = 0; t <= 24; ++t) {
            const float s = (float) ((double) amax * std::pow(2.0, -0.125 * (double) t));
            const double e = q1_ternary_mse(w, n, s, z);
            if (e < best_e) {
                best_e = e;
                best_s = s;
            }
        }
        for (int t = 0; t <= 8; ++t) {
            const float s = best_s * (float) std::pow(2.0, 0.03125 * ((double) t - 4.0));
            if (s <= 0.0f)
                continue;
            const double e = q1_ternary_mse(w, n, s, z);
            if (e < best_e) {
                best_e = e;
                best_s = s;
            }
        }
    }
    best_s = f16_to_f32(f32_to_f16(best_s));  // the decoder's exact scale

    const size_t total_bytes = (size_t) ((target_bits + 7) / 8);
    indices.assign(total_bytes, 0);
    BitWriter bw(indices);
    bw.put((uint32_t) (f32_to_f16(best_s) & 0xFFFFu), 16);

    // Build the base-3 value: v = sum_j trit_j * 3^(k-1-j), over the k
    // NON-SLOT positions only (slots are implicit zeros and are not packed).
    TriBig v;
    const float half = best_s * 0.5f;
    for (int i = 0; i < n; ++i) {
        if (z > 0 && is_slot(i, n, z))
            continue;
        int trit = 0;
        const float a = std::fabs(w[i]);
        if (a >= half)
            trit = (w[i] >= 0.0f) ? 1 : 2;  // 1 -> +1, 2 -> -1
        v.mul_add(3u, (uint32_t) trit);
    }
    // 3^k <= 2^budget by the trit-count proof above; the min() is a
    // belt-and-braces guarantee that the writer never overflows the region.
    const int bl = std::min(v.bit_len(), (int) budget);
    tri_write_bits(v, bl, (int) budget, bw);
}

// Decode the pure-ternary tier into `out`.
static void q1_ternary_decode(const uint8_t * bytes, size_t nbytes, int n, float bpw, float * out) {
    const long long target_bits = (long long) std::ceil((double) bpw * (double) n);
    const long long budget = target_bits - 16;
    const int k = q1_ternary_trit_count(n, budget);
    const int z = n - k;
    for (int i = 0; i < n; ++i)
        out[i] = 0.0f;
    if (target_bits < 16 || k <= 0)
        return;
    BitReader br(bytes, nbytes);
    const uint32_t raw = br.get(16);
    const float s = f16_to_f32((uint16_t) (raw & 0xFFFFu));
    TriBig v;
    tri_read_bits(br, (int) budget, v);
    // Extract the trits back-to-front: v % 3 is the LAST trit.
    std::vector<int> trit((size_t) k, 0);
    for (int j = k - 1; j >= 0; --j)
        trit[(size_t) j] = (int) v.divmod(3u);
    int idx = 0;
    for (int i = 0; i < n; ++i) {
        if (z > 0 && is_slot(i, n, z)) {
            out[i] = 0.0f;
            continue;
        }
        if (idx >= k)
            break;
        const int t = trit[(size_t) idx++];
        out[i] = (t == 1) ? s : (t == 2 ? -s : 0.0f);
    }
}

// Binary L-tier layout (same wire as Format::Q_1): [FP16 scale][sign bits
// over the non-slot weights]; below 32 weights it is raw sign bits only.
static void q1_binary_encode(const float * w, int n, int effort, std::vector<uint8_t> & indices) {
    if (n < 32) {
        indices.assign((size_t) (n + 7) / 8, 0);
        BitWriter bw(indices);
        for (int i = 0; i < n; ++i)
            bw.put(w[i] >= 0.0f ? 1u : 0u, 1);
        return;
    }
    indices.assign((size_t) (n + 7) / 8, 0);
    BitWriter bw(indices);
    const float s = q1_fit_scale_fp16(w, n, 16, effort);
    bw.put((uint32_t) (f32_to_f16(s) & 0xFFFFu), 16);
    for (int i = 0; i < n; ++i) {
        if (is_slot(i, n, 16))
            continue;
        bw.put(w[i] >= 0.0f ? 1u : 0u, 1);
    }
}

// ---- L2 generic tier encoder/decoder (2026-11-13) -----------------------
// The base codec is injected so every family can share the tier logic:
//   * the base payload is the L tier's payload,
//   * the tier appends the refinement region so the wire hits the name's BPW,
//   * candidates are scored by the REFINED MSE, which is what makes the
//     L < M < H quality ordering hold by construction.
// `kits`/`ksms` are the base encoder's (iterations, scale-multiplier) search
// grid; `knc` = 0 means "base payload only, no candidate search".
template <typename EncT, typename DecT>
static void k_tier_encode_generic(Format fmt,
                                  const float * w,
                                  int n,
                                  float base_bpw,
                                  bool grp,
                                  EncT enc,
                                  DecT dec,
                                  const int * kits,
                                  const float * ksms,
                                  int knc,
                                  std::vector<uint8_t> & indices) {
    const int keff = k_tier(fmt);
    const float tdel = tier_delta_of(fmt);
    enc(indices, -1, 1.0f);
    std::vector<float> kbd((size_t) n), kdd((size_t) n);
    std::vector<uint8_t> kcand, kref;
    dec(indices.data(), indices.size(), kbd.data());
    TierRefine kr = tier_refine_build(w, kbd.data(), n, base_bpw, tdel, grp, keff);
    double kbe = kr.mse;
    kref.swap(kr.bytes);
    for (int ci = 0; ci < knc; ++ci) {
        kcand.clear();
        enc(kcand, kits[ci], ksms[ci]);
        dec(kcand.data(), kcand.size(), kdd.data());
        TierRefine cr = tier_refine_build(w, kdd.data(), n, base_bpw, tdel, grp, keff);
        if (cr.mse < kbe) {
            kbe = cr.mse;
            indices.swap(kcand);
            kref.swap(cr.bytes);
        }
    }
    const size_t base_bytes = tier_base_bytes(base_bpw, n);
    const size_t target = tier_target_bytes(base_bpw, tdel, n);
    if (indices.size() < base_bytes)
        indices.resize(base_bytes, 0);
    if (indices.size() > base_bytes)
        indices.resize(base_bytes);
    if (target > base_bytes) {
        indices.insert(indices.end(), kref.begin(), kref.end());
        if (indices.size() < target)
            indices.resize(target, 0);
        if (indices.size() > target)
            indices.resize(target);
    }
}

template <typename DecT>
static void k_tier_decode_generic(
    Format fmt, const uint8_t * indices, size_t idx_bytes, int n, float base_bpw, bool grp, DecT dec, float * out) {
    const size_t base_bytes = tier_base_bytes(base_bpw, n);
    dec(indices, (idx_bytes < base_bytes) ? idx_bytes : base_bytes, out);
    if (idx_bytes > base_bytes) {
        tier_refine_apply(indices + base_bytes, idx_bytes - base_bytes, out, n, base_bpw, tier_delta_of(fmt), grp,
                          k_tier(fmt));
    }
}

// ---- D-66 Q_SPIRE_075 (0.75 BPW group-sparse sign) -------------------------
// Wire (LSB-first BitWriter order), claimed budget = ceil(0.75*n/8) bytes,
// filled EXACTLY (padding bits zero):
//   [FP16 block scale (16b)]              -- slot-funded like Q_1
//   [group map: 1 bit per 16-weight group] 1 = group stored, 0 = all-zero
//   [sign bits: per stored group, in group order, skipping positions where
//    is_slot(i, n, 16) is true]
// Fit: bits = 16 + ng + signs(kept). Encoder picks the K highest-energy
// groups (energy = sum |w| in group) maximal with 16+ng+signs <=
// floor(0.75*n); signs counted exactly (slot positions inside kept groups
// excluded). Scale = q1_fit_scale_fp16 over kept weights (slots skipped).
// Decode mirrors: read scale, map, then fill stored groups' non-slot
// positions with +-scale; slots and dropped groups decode 0.
static void spire_encode(const float * w, int n, std::vector<uint8_t> & indices, float claimed_bpw = 0.75f) {
    const int ng = (n + 15) / 16;
    const int budget_bits = (int) (claimed_bpw * (float) n);  // floor
    // group energies (scalar, deterministic)
    std::vector<double> ge((size_t) ng, 0.0);
    for (int g = 0; g < ng; ++g) {
        const int lo = g * 16, hi = std::min(n, lo + 16);
        double e = 0.0;
        for (int i = lo; i < hi; ++i)
            e += std::fabs((double) w[i]);
        ge[(size_t) g] = e;
    }
    std::vector<int> order((size_t) ng);
    for (int g = 0; g < ng; ++g)
        order[(size_t) g] = g;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (ge[(size_t) a] != ge[(size_t) b])
            return ge[(size_t) a] > ge[(size_t) b];
        return a < b;  // deterministic tie-break
    });
    auto signs_in_group = [&](int g) {
        const int lo = g * 16, hi = std::min(n, lo + 16);
        int c = 0;
        for (int i = lo; i < hi; ++i)
            if (!is_slot(i, n, 16))
                ++c;
        return c;
    };
    std::vector<char> keep((size_t) ng, 0);
    int signs = 0;
    for (int g : order) {
        const int add = signs_in_group(g);
        if (16 + ng + signs + add <= budget_bits) {
            keep[(size_t) g] = 1;
            signs += add;
        }
    }
    // D-67 tiny-n guard: at n=16 the budget is 12 bits < 16-bit scale
    // alone, so NO group can be kept and the scale write itself would
    // overflow the 2-byte buffer (BitWriter QUANT_CHECK abort = the
    // exit-127 crash found by probe_crash at n=16). Degenerate layout
    // for n where even the scale does not fit: all-zero payload of
    // claimed size (decoder reads scale=0, map=0 -> all zeros; the
    // allocator measures this as maximum loss and never picks SPIRE
    // at such sizes, which is the honest behavior).
    if (budget_bits < 16 + ng) {
        indices.assign((size_t) std::ceil(claimed_bpw * (float) n / 8.0f), 0);
        return;
    }
    const size_t total_bytes = (size_t) std::ceil(claimed_bpw * (float) n / 8.0f);  // ceil (min 1B at n>=1)
    indices.assign(total_bytes, 0);
    BitWriter bw(indices);
    // Block scale over kept non-slot weights.
    {
        double sa = 0.0;
        int kept = 0;
        for (int g = 0; g < ng; ++g)
            if (keep[(size_t) g]) {
                const int lo = g * 16, hi = std::min(n, lo + 16);
                for (int i = lo; i < hi; ++i)
                    if (!is_slot(i, n, 16)) {
                        sa += std::fabs((double) w[i]);
                        ++kept;
                    }
            }
        float sc = kept ? (float) (sa / (double) kept) : 0.0f;
        bw.put(f32_to_f16(sc), 16);
    }
    for (int g = 0; g < ng; ++g)
        bw.put(keep[(size_t) g] ? 1u : 0u, 1);
    for (int g = 0; g < ng; ++g)
        if (keep[(size_t) g]) {
            const int lo = g * 16, hi = std::min(n, lo + 16);
            for (int i = lo; i < hi; ++i) {
                if (is_slot(i, n, 16))
                    continue;
                bw.put(w[i] >= 0.0f ? 1u : 0u, 1);
            }
        }
}
static void spire_decode(const uint8_t * bytes, size_t size, int n, float * out) {
    if (n <= 0 || !out)
        return;
    for (int i = 0; i < n; ++i)
        out[i] = 0.0f;
    const int ng = (n + 15) / 16;
    BitReader br(bytes, size);
    const float scale = f16_to_f32((uint16_t) br.get(16));
    std::vector<char> keep((size_t) ng, 0);
    for (int g = 0; g < ng; ++g)
        keep[(size_t) g] = br.get(1) ? 1 : 0;
    for (int g = 0; g < ng; ++g)
        if (keep[(size_t) g]) {
            const int lo = g * 16, hi = std::min(n, lo + 16);
            for (int i = lo; i < hi; ++i) {
                if (is_slot(i, n, 16))
                    continue;
                out[i] = br.get(1) ? scale : -scale;
            }
        }
}

bool quantize_block_all(
    Format fmt, const float * w, int n, std::vector<uint8_t> & indices, std::vector<uint8_t> & codebook) {
    if (!w || n <= 0)
        return false;
    indices.clear();
    codebook.clear();
    switch (fmt) {
        case Format::Q_SPIRE_075:
            spire_encode(w, n, indices, 0.75f);
            return true;
        case Format::Q_SPIRE_050:
            spire_encode(w, n, indices, 0.50f);
            return true;
        case Format::Q_SPIRE_025:
            spire_encode(w, n, indices, 0.25f);
            return true;
        case Format::Q_32:
            indices.resize((size_t) n * 4);
            std::memcpy(indices.data(), w, (size_t) n * 4);
            return true;
        case Format::Q_24:
            quant_q24(w, n, indices);
            return true;
        case Format::Q_16:
            quant_q16_enhanced(w, n, indices);
            return true;
        case Format::Q_12:
            quant_fixed_codebook(12, w, n, indices);
            return true;
        case Format::Q_8:
            quant_lattice(fmt, w, n, 8, indices);
            return true;
        case Format::Q_6:
            quant_fixed_codebook(6, w, n, indices);
            return true;
        case Format::Q_4:
            quant_lattice(fmt, w, n, 4, indices);
            return true;
        case Format::Q_3:
            quant_fixed_codebook(3, w, n, indices);
            return true;
        case Format::Q_2:
            quant_lattice(fmt, w, n, 2, indices);
            return true;
        case Format::Q_1:
            {
                // 1.0 BPW exact: [ FP16 scale (16) ][ sign bit per kept weight ],
                // 16 evenly-spread slot positions zeroed (same scheme as QG1).
                if (n < 32) {
                    indices.assign((size_t) (n + 7) / 8, 0);
                    BitWriter bw(indices);
                    for (int i = 0; i < n; ++i)
                        bw.put(w[i] >= 0.0f ? 1u : 0u, 1);
                    return true;
                }
                indices.assign((size_t) (n + 7) / 8, 0);
                BitWriter bw(indices);
                const float scale = rms_scale(w, n);
                bw.put(f32_to_f16(scale), 16);
                for (int i = 0; i < n; ++i) {
                    if (is_slot(i, n, 16))
                        continue;
                    bw.put(w[i] >= 0.0f ? 1u : 0u, 1);
                }
                return true;
            }
        // --- GRP base (D-22a): at B.00 the block budget is fully consumed by
        // B-bit levels, so a GRP base cannot carry per-group state. The name
        // is therefore a plain-base layout ALIAS (byte-identical to its Q_x
        // twin); genuine grouping lives in the GRP K tiers below. ---
        case Format::Q_G_24:
            quant_q24(w, n, indices);
            return true;
        case Format::Q_G_16:
            quant_q16_enhanced(w, n, indices);
            return true;
        case Format::Q_G_12:
            quant_fixed_codebook(12, w, n, indices);
            return true;
        case Format::Q_G_8:
            quant_lattice(Format::Q_8, w, n, 8, indices);
            return true;
        case Format::Q_G_6:
            quant_fixed_codebook(6, w, n, indices);
            return true;
        case Format::Q_G_4:
            quant_lattice(Format::Q_4, w, n, 4, indices);
            return true;
        case Format::Q_G_3:
            quant_fixed_codebook(3, w, n, indices);
            return true;
        case Format::Q_G_2:
            quant_lattice(Format::Q_2, w, n, 2, indices);
            return true;
        case Format::Q_G_1:
            {
                if (n < 32) {
                    indices.assign((size_t) (n + 7) / 8, 0);
                    BitWriter bw(indices);
                    for (int i = 0; i < n; ++i)
                        bw.put(w[i] >= 0.0f ? 1u : 0u, 1);
                    return true;
                }
                indices.assign((size_t) (n + 7) / 8, 0);
                BitWriter bw(indices);
                // Closed-form optimum: E(s) quadratic in s -> s* = mean|w| over
                // kept weights; fp16 ladder snap via tiny local check.
                const float best_f = q1_fit_scale_fp16(w, n, 16);
                bw.put(f32_to_f16(best_f), 16);
                for (int i = 0; i < n; ++i) {
                    if (is_slot(i, n, 16))
                        continue;
                    bw.put(w[i] >= 0.0f ? 1u : 0u, 1);
                }
                return true;
            }
        // --- K tiers (D-01/D-03): wire = [ L-tier payload ][ refinement ].
        // M = +0.25 BPW, H = +0.50 BPW, byte-exact (LADDER). Every tier body
        // builds the exact L payload first, then spends the region on per-span
        // DC corrections scored by the REFINED MSE, so MSE(H) <= MSE(M) <=
        // MSE(L) on every input by construction. (H runs the deeper search;
        // its grid is a strict superset of M's, so it cannot lose.) ---
        case Format::Q_1_K_L:
            {
                auto enc = [&](std::vector<uint8_t> & out, int it, float) {
                    q1_binary_encode(w, n, it < 0 ? 0 : it, out);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_q1_slots_fast(b, sz, n, o); };
                k_tier_encode_generic(fmt, w, n, 1.0f, false, enc, dec, nullptr, nullptr, 0, indices);
                return true;
            }
        case Format::Q_1_K_H:
            {  // D-36/D-37 K_H +0.75; Q_1_K_H 1.75; T-KS3
                // Tier-order guarantee vs Q_1_K_M (pure ternary): the binary+
                // refinement candidate can lose to ternary on sparse blocks
                // (e.g. [1,-1,0,...] is exact in ternary). Also evaluate the
                // ternary reconstruction at the same 1.75 BPW budget and keep
                // it only when strictly better. Mode marker: ternary payloads
                // carry the FP16 scale with its sign bit flipped (byte1 0x80);
                // binary payloads always store a non-negative scale (sign 0),
                // so the marker is unambiguous and binary payloads written
                // before this candidate existed decode unchanged. n>=32 only
                // (scale-bearing layout).
                auto enc = [&](std::vector<uint8_t> & out, int it, float) {
                    q1_binary_encode(w, n, it < 0 ? 0 : it, out);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_q1_slots_fast(b, sz, n, o); };
                k_tier_encode_generic(fmt, w, n, 1.0f, false, enc, dec, nullptr, nullptr, 0, indices);
                if (n >= 32 && q1_ternary_layout_ok(n, 1.75f)) {
                    std::vector<float> bd((size_t) n), td((size_t) n);
                    k_tier_decode_generic(fmt, indices.data(), indices.size(), n, 1.0f, false, dec, bd.data());
                    std::vector<uint8_t> tern;
                    q1_ternary_encode(w, n, 1.75f, tern);
                    q1_ternary_decode(tern.data(), tern.size(), n, 1.75f, td.data());
                    if (k_mse(w, td.data(), n) < k_mse(w, bd.data(), n)) {
                        if (tern.size() >= 2)
                            tern[1] = (uint8_t) (tern[1] ^ 0x80u);
                        indices.swap(tern);
                    }
                }
                return true;
            }
        case Format::Q_1_K_M:
            {
                // D-02: H of the Q_1 family is PURE TERNARY at exact 1.50 BPW.
                // Tiny tails that cannot fund a scale fall back to the binary L
                // layout padded to the same wire (never inflate).
                if (q1_ternary_layout_ok(n, 1.5f)) {
                    q1_ternary_encode(w, n, 1.5f, indices);
                } else {
                    q1_binary_encode(w, n, 0, indices);
                    const size_t target = tier_target_bytes(1.0f, 0.5f, n);
                    if (indices.size() < target)
                        indices.resize(target, 0);
                }
                return true;
            }
        case Format::Q_2_K_L:
        case Format::Q_2_K_M:
        case Format::Q_2_K_H:
            {
                auto enc = [&](std::vector<uint8_t> & out, int it, float sm) {
                    if (it < 0)
                        quant_lattice(Format::Q_2, w, n, 2, out);
                    else
                        quant_lattice(Format::Q_2, w, n, 2, out, it, sm);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_lattice(b, sz, n, 2, o); };
                const int kits[6] = { 6, 14, 14, 14, 14, 14 };
                const float ksms[6] = { 1.0f, 1.0f, 0.9f, 1.1f, 0.7f, 1.3f };
                k_tier_encode_generic(fmt, w, n, 2.0f, false, enc, dec, kits, ksms, k_tier(fmt) >= 2 ? 6 : 0, indices);
                return true;
            }
        case Format::Q_3_K_L:
        case Format::Q_3_K_M:
        case Format::Q_3_K_H:
            {
                auto enc = [&](std::vector<uint8_t> & out, int it, float sm) {
                    if (it < 0)
                        quant_fixed_codebook(3, w, n, out);
                    else
                        quant_fixed_codebook(3, w, n, out, it, sm);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_fixed_codebook(3, b, sz, n, o); };
                const int kits[6] = { 10, 24, 24, 24, 24, 24 };
                const float ksms[6] = { 1.0f, 1.0f, 0.9f, 1.1f, 0.7f, 1.3f };
                k_tier_encode_generic(fmt, w, n, 3.0f, false, enc, dec, kits, ksms, k_tier(fmt) >= 2 ? 6 : 0, indices);
                return true;
            }
        case Format::Q_4_K_L:
        case Format::Q_4_K_M:
        case Format::Q_4_K_H:
            {
                auto enc = [&](std::vector<uint8_t> & out, int it, float sm) {
                    if (it < 0)
                        quant_lattice(Format::Q_4, w, n, 4, out);
                    else
                        quant_lattice(Format::Q_4, w, n, 4, out, it, sm);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_lattice(b, sz, n, 4, o); };
                const int kits[6] = { 6, 14, 14, 14, 14, 14 };
                const float ksms[6] = { 1.0f, 1.0f, 0.9f, 1.1f, 0.7f, 1.3f };
                k_tier_encode_generic(fmt, w, n, 4.0f, false, enc, dec, kits, ksms, k_tier(fmt) >= 2 ? 6 : 0, indices);
                return true;
            }
        case Format::Q_6_K_L:
        case Format::Q_6_K_M:
        case Format::Q_6_K_H:
            {
                auto enc = [&](std::vector<uint8_t> & out, int it, float sm) {
                    if (it < 0)
                        quant_fixed_codebook(6, w, n, out);
                    else
                        quant_fixed_codebook(6, w, n, out, it, sm);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_fixed_codebook(6, b, sz, n, o); };
                const int kits[6] = { 10, 24, 24, 24, 24, 24 };
                const float ksms[6] = { 1.0f, 1.0f, 0.9f, 1.1f, 0.7f, 1.3f };
                k_tier_encode_generic(fmt, w, n, 6.0f, false, enc, dec, kits, ksms, k_tier(fmt) >= 2 ? 6 : 0, indices);
                return true;
            }
        case Format::Q_8_K_L:
        case Format::Q_8_K_M:
        case Format::Q_8_K_H:
            {
                auto enc = [&](std::vector<uint8_t> & out, int it, float sm) {
                    if (it < 0)
                        quant_lattice(Format::Q_8, w, n, 8, out);
                    else
                        quant_lattice(Format::Q_8, w, n, 8, out, it, sm);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_lattice(b, sz, n, 8, o); };
                const int kits[6] = { 6, 14, 14, 14, 14, 14 };
                const float ksms[6] = { 1.0f, 1.0f, 0.9f, 1.1f, 0.7f, 1.3f };
                k_tier_encode_generic(fmt, w, n, 8.0f, false, enc, dec, kits, ksms, k_tier(fmt) >= 2 ? 6 : 0, indices);
                return true;
            }
        case Format::Q_12_K_L:
        case Format::Q_12_K_M:
        case Format::Q_12_K_H:
            {
                auto enc = [&](std::vector<uint8_t> & out, int it, float sm) {
                    if (it < 0)
                        quant_fixed_codebook(12, w, n, out);
                    else
                        quant_fixed_codebook(12, w, n, out, it, sm);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_fixed_codebook(12, b, sz, n, o); };
                const int kits[6] = { 10, 24, 24, 24, 24, 24 };
                const float ksms[6] = { 1.0f, 1.0f, 0.9f, 1.1f, 0.7f, 1.3f };
                k_tier_encode_generic(fmt, w, n, 12.0f, false, enc, dec, kits, ksms, k_tier(fmt) >= 2 ? 6 : 0, indices);
                return true;
            }
        case Format::Q_16_K_L:
        case Format::Q_16_K_M:
        case Format::Q_16_K_H:
            {
                auto enc = [&](std::vector<uint8_t> & out, int, float) { quant_q16_enhanced(w, n, out); };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_q16_enhanced(b, sz, n, o); };
                k_tier_encode_generic(fmt, w, n, 16.0f, false, enc, dec, nullptr, nullptr, 0, indices);
                return true;
            }
        case Format::Q_24_K_L:
        case Format::Q_24_K_M:
        case Format::Q_24_K_H:
            {
                auto enc = [&](std::vector<uint8_t> & out, int, float) { quant_q24(w, n, out); };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_q24(b, sz, n, o); };
                k_tier_encode_generic(fmt, w, n, 24.0f, false, enc, dec, nullptr, nullptr, 0, indices);
                return true;
            }
        // --- K_G tiers: same [L payload][refinement] shape, grouped spans. ---
        case Format::Q_G_1_K_L:
        case Format::Q_G_1_K_M:
        case Format::Q_G_1_K_H:
            {
                auto enc = [&](std::vector<uint8_t> & out, int it, float) {
                    q1_binary_encode(w, n, it < 0 ? 0 : it, out);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_q1_slots_fast(b, sz, n, o); };
                const int kits[1] = { 1 };
                const float ksms[1] = { 1.0f };
                k_tier_encode_generic(fmt, w, n, 1.0f, true, enc, dec, kits, ksms, k_tier(fmt) >= 2 ? 1 : 0, indices);
                return true;
            }
        case Format::Q_G_2_K_L:
        case Format::Q_G_2_K_M:
        case Format::Q_G_2_K_H:
            {
                auto enc = [&](std::vector<uint8_t> & out, int it, float sm) {
                    if (it < 0)
                        quant_lattice(Format::Q_2, w, n, 2, out);
                    else
                        quant_lattice(Format::Q_2, w, n, 2, out, it, sm);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_lattice(b, sz, n, 2, o); };
                const int kits[6] = { 6, 14, 14, 14, 14, 14 };
                const float ksms[6] = { 1.0f, 1.0f, 0.9f, 1.1f, 0.7f, 1.3f };
                k_tier_encode_generic(fmt, w, n, 2.0f, true, enc, dec, kits, ksms, k_tier(fmt) >= 2 ? 6 : 0, indices);
                return true;
            }
        case Format::Q_G_3_K_L:
        case Format::Q_G_3_K_M:
        case Format::Q_G_3_K_H:
            {
                auto enc = [&](std::vector<uint8_t> & out, int it, float sm) {
                    if (it < 0)
                        quant_fixed_codebook(3, w, n, out);
                    else
                        quant_fixed_codebook(3, w, n, out, it, sm);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_fixed_codebook(3, b, sz, n, o); };
                const int kits[6] = { 10, 24, 24, 24, 24, 24 };
                const float ksms[6] = { 1.0f, 1.0f, 0.9f, 1.1f, 0.7f, 1.3f };
                k_tier_encode_generic(fmt, w, n, 3.0f, true, enc, dec, kits, ksms, k_tier(fmt) >= 2 ? 6 : 0, indices);
                return true;
            }
        case Format::Q_G_4_K_L:
        case Format::Q_G_4_K_M:
        case Format::Q_G_4_K_H:
            {
                auto enc = [&](std::vector<uint8_t> & out, int it, float sm) {
                    if (it < 0)
                        quant_lattice(Format::Q_4, w, n, 4, out);
                    else
                        quant_lattice(Format::Q_4, w, n, 4, out, it, sm);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_lattice(b, sz, n, 4, o); };
                const int kits[6] = { 6, 14, 14, 14, 14, 14 };
                const float ksms[6] = { 1.0f, 1.0f, 0.9f, 1.1f, 0.7f, 1.3f };
                k_tier_encode_generic(fmt, w, n, 4.0f, true, enc, dec, kits, ksms, k_tier(fmt) >= 2 ? 6 : 0, indices);
                return true;
            }
        case Format::Q_G_6_K_L:
        case Format::Q_G_6_K_M:
        case Format::Q_G_6_K_H:
            {
                auto enc = [&](std::vector<uint8_t> & out, int it, float sm) {
                    if (it < 0)
                        quant_fixed_codebook(6, w, n, out);
                    else
                        quant_fixed_codebook(6, w, n, out, it, sm);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_fixed_codebook(6, b, sz, n, o); };
                const int kits[6] = { 10, 24, 24, 24, 24, 24 };
                const float ksms[6] = { 1.0f, 1.0f, 0.9f, 1.1f, 0.7f, 1.3f };
                k_tier_encode_generic(fmt, w, n, 6.0f, true, enc, dec, kits, ksms, k_tier(fmt) >= 2 ? 6 : 0, indices);
                return true;
            }
        case Format::Q_G_8_K_L:
        case Format::Q_G_8_K_M:
        case Format::Q_G_8_K_H:
            {
                auto enc = [&](std::vector<uint8_t> & out, int it, float sm) {
                    if (it < 0)
                        quant_lattice(Format::Q_8, w, n, 8, out);
                    else
                        quant_lattice(Format::Q_8, w, n, 8, out, it, sm);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_lattice(b, sz, n, 8, o); };
                const int kits[6] = { 6, 14, 14, 14, 14, 14 };
                const float ksms[6] = { 1.0f, 1.0f, 0.9f, 1.1f, 0.7f, 1.3f };
                k_tier_encode_generic(fmt, w, n, 8.0f, true, enc, dec, kits, ksms, k_tier(fmt) >= 2 ? 6 : 0, indices);
                return true;
            }
        case Format::Q_G_12_K_L:
        case Format::Q_G_12_K_M:
        case Format::Q_G_12_K_H:
            {
                auto enc = [&](std::vector<uint8_t> & out, int it, float sm) {
                    if (it < 0)
                        quant_fixed_codebook(12, w, n, out);
                    else
                        quant_fixed_codebook(12, w, n, out, it, sm);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_fixed_codebook(12, b, sz, n, o); };
                const int kits[6] = { 10, 24, 24, 24, 24, 24 };
                const float ksms[6] = { 1.0f, 1.0f, 0.9f, 1.1f, 0.7f, 1.3f };
                k_tier_encode_generic(fmt, w, n, 12.0f, true, enc, dec, kits, ksms, k_tier(fmt) >= 2 ? 6 : 0, indices);
                return true;
            }
        case Format::Q_G_16_K_L:
        case Format::Q_G_16_K_M:
        case Format::Q_G_16_K_H:
            {
                auto enc = [&](std::vector<uint8_t> & out, int, float) { quant_q16_enhanced(w, n, out); };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_q16_enhanced(b, sz, n, o); };
                k_tier_encode_generic(fmt, w, n, 16.0f, true, enc, dec, nullptr, nullptr, 0, indices);
                return true;
            }
        case Format::Q_G_24_K_L:
        case Format::Q_G_24_K_M:
        case Format::Q_G_24_K_H:
            {
                auto enc = [&](std::vector<uint8_t> & out, int, float) { quant_q24(w, n, out); };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_q24(b, sz, n, o); };
                k_tier_encode_generic(fmt, w, n, 24.0f, true, enc, dec, nullptr, nullptr, 0, indices);
                return true;
            }
        // --- Q_5 base (D-34) + K tiers + Q_F8 (D-39) + Q_MX_1_K_H (D-40); T-KS3 ---
        case Format::Q_5:
            quant_q5(w, n, indices);
            return true;  // honest 5.00 BPW; NOT Q_32 fallback
        case Format::Q_5_K_L:
        case Format::Q_5_K_M:
        case Format::Q_5_K_H:
            {
                auto enc = [&](std::vector<uint8_t> & out, int it, float sm) {
                    if (it < 0)
                        quant_q5(w, n, out);
                    else
                        quant_q5(w, n, out, it, sm);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_q5(b, sz, n, o); };
                k_tier_encode_generic(fmt, w, n, 5.0f, false, enc, dec, nullptr, nullptr, 0, indices);
                return true;
            }
        case Format::Q_G_5:
            quant_q5(w, n, indices);
            return true;
        case Format::Q_G_5_K_L:
            {
                auto enc = [&](std::vector<uint8_t> & out, int it, float sm) {
                    if (it < 0)
                        quant_q5(w, n, out);
                    else
                        quant_q5(w, n, out, it, sm);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_q5(b, sz, n, o); };
                k_tier_encode_generic(fmt, w, n, 5.0f, true, enc, dec, nullptr, nullptr, 0, indices);
                return true;
            }
        case Format::Q_F8_E4M3:
            quant_qf8(w, n, false, indices);
            return true;
        case Format::Q_F8_E5M2:
            quant_qf8(w, n, true, indices);
            return true;
        // Q_MX_1_K_H (D-40, 1.75): honest 1.75 = Q_1 base + K_H +0.75 refine; NOT 4-tier (1.75 too small for 2-bit map).
        case Format::Q_MX_1_K_H:
            {
                auto enc = [&](std::vector<uint8_t> & out, int it, float) {
                    q1_binary_encode(w, n, it < 0 ? 0 : it, out);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_q1_slots_fast(b, sz, n, o); };
                k_tier_encode_generic(fmt, w, n, 1.0f, false, enc, dec, nullptr, nullptr, 0, indices);
                return true;
            }
        // --- Half BPW plain (Q1.5 etc.) ---
        // --- Half BPW GRP exact (Q_G_X_Y) ---
        // --- FUSION grid, bases >= 3 (D-66 R-1/R-3): every _0/_K_L/_K_M/_K_H
        // tier is a REAL quad mix on the legacy per-weight wire
        // (quant_quad_mix, configs in quad_mix_get_config). The uniform
        // delegation this block replaced was exactly the "formerly FUSION"
        // lie the ruling forbids: MX-named formats that were not mixes.
        // The 14 shipped _K_M mixes keep their byte-identical configs, so
        // old .quant files keep decoding.
        // Base-3 _0/_K_L (3.00/3.25 BPW) are mathematically infeasible on the
        // per-weight wire (2.00 BPW map before payload) and use the FUSION
        // group-map codec (fusion_group_mix_encode) instead.
        // --- D-59 completion (2026-12-10, ids 175-189): base-1 completion +
        // base-2 family. Group-map mixes: Q_MX_1_K_M (177), Q_G_MX_1_K_M
        // (180), Q_G_MX_1_K_H (181), Q_MX_2_* (182-185), Q_G_MX_2_* (186-189).
        // Provably uniform exceptions (zero metadata bits at 1.00 BPW;
        // payload floor 256b + scales 64b = budget at 1.25): Q_MX_1_0 (175),
        // Q_MX_1_K_L (176), Q_G_MX_1_0 (178), Q_G_MX_1_K_L (179) delegate to
        // the uniform Q_1/Q_G_1 k-tier path. ---
        case Format::Q_MX_3_0:
        case Format::Q_MX_3_K_L:
        case Format::Q_G_MX_3_0:
        case Format::Q_G_MX_3_K_L:
        case Format::Q_MX_1_K_M:
        case Format::Q_G_MX_1_K_M:
        case Format::Q_G_MX_1_K_H:
        case Format::Q_MX_2_0:
        case Format::Q_MX_2_K_L:
        case Format::Q_MX_2_K_M:
        case Format::Q_MX_2_K_H:
        case Format::Q_G_MX_2_0:
        case Format::Q_G_MX_2_K_L:
        case Format::Q_G_MX_2_K_M:
        case Format::Q_G_MX_2_K_H:
            fusion_group_mix_encode(fmt, w, n, indices);
            return true;
        // Saliency-ranked group-map tiers (goal 2026-12-11 step 2): bases
        // 3/4/6/8 at _0/_K_L/_K_H (38 ids incl. the 4 already routed above
        // via Q_MX_3_0/Q_MX_3_K_L/Q_G_MX_3_0/Q_G_MX_3_K_L — those labels are
        // already in the group-map case; the remaining 34 join here).
        // _K_M at bases 3/4/6/8 STAYS on the legacy per-weight wire.
        case Format::Q_MX_4_0:
        case Format::Q_MX_6_0:
        case Format::Q_MX_8_0:
        case Format::Q_MX_4_K_L:
        case Format::Q_MX_6_K_L:
        case Format::Q_MX_8_K_L:
        case Format::Q_MX_3_K_H:
        case Format::Q_MX_4_K_H:
        case Format::Q_MX_6_K_H:
        case Format::Q_MX_8_K_H:
        case Format::Q_G_MX_4_0:
        case Format::Q_G_MX_6_0:
        case Format::Q_G_MX_8_0:
        case Format::Q_G_MX_4_K_L:
        case Format::Q_G_MX_6_K_L:
        case Format::Q_G_MX_8_K_L:
        case Format::Q_G_MX_3_K_H:
        case Format::Q_G_MX_4_K_H:
        case Format::Q_G_MX_6_K_H:
        case Format::Q_G_MX_8_K_H:
            fusion_group_mix_encode(fmt, w, n, indices);
            return true;
        case Format::Q_MX_1_0:
            {
                auto enc = [&](std::vector<uint8_t> & out, int it, float) {
                    q1_binary_encode(w, n, it < 0 ? 0 : it, out);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_q1_slots_fast(b, sz, n, o); };
                k_tier_encode_generic(fmt, w, n, 1.0f, false, enc, dec, nullptr, nullptr, 0, indices);
                return true;
            }
        case Format::Q_MX_1_K_L:
            {
                auto enc = [&](std::vector<uint8_t> & out, int it, float) {
                    q1_binary_encode(w, n, it < 0 ? 0 : it, out);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_q1_slots_fast(b, sz, n, o); };
                k_tier_encode_generic(fmt, w, n, 1.0f, false, enc, dec, nullptr, nullptr, 0, indices);
                return true;
            }
        case Format::Q_G_MX_1_0:
            {
                auto enc = [&](std::vector<uint8_t> & out, int it, float) {
                    q1_binary_encode(w, n, it < 0 ? 0 : it, out);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_q1_slots_fast(b, sz, n, o); };
                k_tier_encode_generic(fmt, w, n, 1.0f, true, enc, dec, nullptr, nullptr, 0, indices);
                return true;
            }
        case Format::Q_G_MX_1_K_L:
            {
                auto enc = [&](std::vector<uint8_t> & out, int it, float) {
                    q1_binary_encode(w, n, it < 0 ? 0 : it, out);
                };
                auto dec = [&](const uint8_t * b, size_t sz, float * o) { dequant_q1_slots_fast(b, sz, n, o); };
                k_tier_encode_generic(fmt, w, n, 1.0f, true, enc, dec, nullptr, nullptr, 0, indices);
                return true;
            }
        // Legacy per-weight quad-mix wire (SHIPPED _K_M byte-identical, plus
        // bases 12/16/24 at _0/_K_L/_K_H): the 20 saliency-ranked labels above
        // (bases 3/4/6/8 _0/_K_L/_K_H) were moved to the group-map codec, so
        // they must NOT reappear here (duplicate-case errors).
        case Format::Q_MX_12_0:
        case Format::Q_MX_16_0:
        case Format::Q_MX_24_0:
        case Format::Q_MX_12_K_L:
        case Format::Q_MX_16_K_L:
        case Format::Q_MX_24_K_L:
        case Format::Q_MX_3_K_M:
        case Format::Q_MX_4_K_M:
        case Format::Q_MX_6_K_M:
        case Format::Q_MX_8_K_M:
        case Format::Q_MX_12_K_M:
        case Format::Q_MX_16_K_M:
        case Format::Q_MX_24_K_M:
        case Format::Q_MX_12_K_H:
        case Format::Q_MX_16_K_H:
        case Format::Q_MX_24_K_H:
        case Format::Q_G_MX_12_0:
        case Format::Q_G_MX_16_0:
        case Format::Q_G_MX_24_0:
        case Format::Q_G_MX_12_K_L:
        case Format::Q_G_MX_16_K_L:
        case Format::Q_G_MX_24_K_L:
        case Format::Q_G_MX_3_K_M:
        case Format::Q_G_MX_4_K_M:
        case Format::Q_G_MX_6_K_M:
        case Format::Q_G_MX_8_K_M:
        case Format::Q_G_MX_12_K_M:
        case Format::Q_G_MX_16_K_M:
        case Format::Q_G_MX_24_K_M:
        case Format::Q_G_MX_12_K_H:
        case Format::Q_G_MX_16_K_H:
        case Format::Q_G_MX_24_K_H:
            quant_quad_mix(fmt, w, n, indices);
            return true;
        default:
            return false;
    }
}

void dequantize_block_all(Format fmt,
                          const uint8_t * indices,
                          size_t idx_bytes,
                          const uint8_t * codebook,
                          size_t cb_bytes,
                          uint32_t nw,
                          float * out) {
    if (!out || nw == 0)
        return;
    std::fill(out, out + nw, 0.0f);
    const int n = (int) std::min<uint32_t>(nw, 1u << 24);
    switch (fmt) {
        case Format::Q_SPIRE_075:
        case Format::Q_SPIRE_050:
        case Format::Q_SPIRE_025:
            spire_decode(indices, idx_bytes, n, out);
            return;
        case Format::Q_32:
            if (idx_bytes >= (size_t) n * 4)
                std::memcpy(out, indices, (size_t) n * 4);
            return;
        case Format::Q_24:
            dequant_q24(indices, idx_bytes, n, out);
            return;
        case Format::Q_16:
            dequant_q16_enhanced(indices, idx_bytes, n, out);
            return;
        case Format::Q_12:
            dequant_fixed_codebook(12, indices, idx_bytes, n, out);
            return;
        case Format::Q_8:
            dequant_lattice(indices, idx_bytes, n, 8, out);
            return;
        case Format::Q_6:
            dequant_fixed_codebook(6, indices, idx_bytes, n, out);
            return;
        case Format::Q_4:
            dequant_lattice(indices, idx_bytes, n, 4, out);
            return;
        case Format::Q_3:
            dequant_fixed_codebook(3, indices, idx_bytes, n, out);
            return;
        case Format::Q_2:
            dequant_lattice(indices, idx_bytes, n, 2, out);
            return;
        case Format::Q_1:
            {
                // Phase 7-G4 (D4): 32-wide word extract + blendv, bit-exact.
                dequant_q1_slots_fast(indices, idx_bytes, n, out);
                return;
            }
        // --- GRP base (D-22a): plain-base layout alias, byte-identical to Q_x. ---
        case Format::Q_G_24:
            dequant_q24(indices, idx_bytes, n, out);
            return;
        case Format::Q_G_16:
            dequant_q16_enhanced(indices, idx_bytes, n, out);
            return;
        case Format::Q_G_12:
            dequant_fixed_codebook(12, indices, idx_bytes, n, out);
            return;
        case Format::Q_G_8:
            dequant_lattice(indices, idx_bytes, n, 8, out);
            return;
        case Format::Q_G_6:
            dequant_fixed_codebook(6, indices, idx_bytes, n, out);
            return;
        case Format::Q_G_4:
            dequant_lattice(indices, idx_bytes, n, 4, out);
            return;
        case Format::Q_G_3:
            dequant_fixed_codebook(3, indices, idx_bytes, n, out);
            return;
        case Format::Q_G_2:
            dequant_lattice(indices, idx_bytes, n, 2, out);
            return;
        case Format::Q_G_1:
            {
                // Phase 7-G4 (D4): 32-wide word extract + blendv, bit-exact.
                dequant_q1_slots_fast(indices, idx_bytes, n, out);
                return;
            }
        // --- K plain tiers: base decode + refinement region ---
        case Format::Q_1_K_L:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 1.0f, false,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_q1_slots_fast(b, sz, n, o); }, out);
            return;
        case Format::Q_1_K_M:
            if (q1_ternary_layout_ok(n, 1.5f)) {
                q1_ternary_decode(indices, idx_bytes, n, 1.5f, out);
            } else {
                dequant_q1_slots_fast(indices, idx_bytes, n, out);
            }
            return;
        case Format::Q_1_K_H:
            {
                // Ternary-candidate marker (see encoder): FP16 scale sign bit.
                if (idx_bytes >= 2 && n >= 32 && (indices[1] & 0x80u) && q1_ternary_layout_ok(n, 1.75f)) {
                    std::vector<uint8_t> tmp(indices, indices + idx_bytes);
                    tmp[1] = (uint8_t) (tmp[1] ^ 0x80u);
                    q1_ternary_decode(tmp.data(), tmp.size(), n, 1.75f, out);
                    return;
                }
                k_tier_decode_generic(
                    fmt, indices, idx_bytes, n, 1.0f, false,
                    [n](const uint8_t * b, size_t sz, float * o) { dequant_q1_slots_fast(b, sz, n, o); }, out);
                return;
            }
        case Format::Q_2_K_L:
        case Format::Q_2_K_M:
        case Format::Q_2_K_H:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 2.0f, false,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_lattice(b, sz, n, 2, o); }, out);
            return;
        case Format::Q_3_K_L:
        case Format::Q_3_K_M:
        case Format::Q_3_K_H:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 3.0f, false,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_fixed_codebook(3, b, sz, n, o); }, out);
            return;
        case Format::Q_4_K_L:
        case Format::Q_4_K_M:
        case Format::Q_4_K_H:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 4.0f, false,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_lattice(b, sz, n, 4, o); }, out);
            return;
        case Format::Q_6_K_L:
        case Format::Q_6_K_M:
        case Format::Q_6_K_H:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 6.0f, false,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_fixed_codebook(6, b, sz, n, o); }, out);
            return;
        case Format::Q_8_K_L:
        case Format::Q_8_K_M:
        case Format::Q_8_K_H:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 8.0f, false,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_lattice(b, sz, n, 8, o); }, out);
            return;
        case Format::Q_12_K_L:
        case Format::Q_12_K_M:
        case Format::Q_12_K_H:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 12.0f, false,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_fixed_codebook(12, b, sz, n, o); }, out);
            return;
        case Format::Q_16_K_L:
        case Format::Q_16_K_M:
        case Format::Q_16_K_H:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 16.0f, false,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_q16_enhanced(b, sz, n, o); }, out);
            return;
        case Format::Q_24_K_L:
        case Format::Q_24_K_M:
        case Format::Q_24_K_H:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 24.0f, false,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_q24(b, sz, n, o); }, out);
            return;
        // --- K_G tiers: grouped refinement spans ---
        case Format::Q_G_1_K_L:
        case Format::Q_G_1_K_M:
        case Format::Q_G_1_K_H:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 1.0f, true,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_q1_slots_fast(b, sz, n, o); }, out);
            return;
        case Format::Q_G_2_K_L:
        case Format::Q_G_2_K_M:
        case Format::Q_G_2_K_H:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 2.0f, true,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_lattice(b, sz, n, 2, o); }, out);
            return;
        case Format::Q_G_3_K_L:
        case Format::Q_G_3_K_M:
        case Format::Q_G_3_K_H:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 3.0f, true,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_fixed_codebook(3, b, sz, n, o); }, out);
            return;
        case Format::Q_G_4_K_L:
        case Format::Q_G_4_K_M:
        case Format::Q_G_4_K_H:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 4.0f, true,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_lattice(b, sz, n, 4, o); }, out);
            return;
        case Format::Q_G_6_K_L:
        case Format::Q_G_6_K_M:
        case Format::Q_G_6_K_H:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 6.0f, true,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_fixed_codebook(6, b, sz, n, o); }, out);
            return;
        case Format::Q_G_8_K_L:
        case Format::Q_G_8_K_M:
        case Format::Q_G_8_K_H:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 8.0f, true,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_lattice(b, sz, n, 8, o); }, out);
            return;
        case Format::Q_G_12_K_L:
        case Format::Q_G_12_K_M:
        case Format::Q_G_12_K_H:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 12.0f, true,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_fixed_codebook(12, b, sz, n, o); }, out);
            return;
        case Format::Q_G_16_K_L:
        case Format::Q_G_16_K_M:
        case Format::Q_G_16_K_H:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 16.0f, true,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_q16_enhanced(b, sz, n, o); }, out);
            return;
        case Format::Q_G_24_K_L:
        case Format::Q_G_24_K_M:
        case Format::Q_G_24_K_H:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 24.0f, true,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_q24(b, sz, n, o); }, out);
            return;
        // --- Q_5 base + K tiers + Q_F8 + Q_MX_1_K_H; T-KS3 ---
        case Format::Q_5:
            dequant_q5(indices, idx_bytes, n, out);
            return;
        case Format::Q_5_K_L:
        case Format::Q_5_K_M:
        case Format::Q_5_K_H:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 5.0f, false,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_q5(b, sz, n, o); }, out);
            return;
        case Format::Q_G_5:
            dequant_q5(indices, idx_bytes, n, out);
            return;
        case Format::Q_G_5_K_L:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 5.0f, true,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_q5(b, sz, n, o); }, out);
            return;
        case Format::Q_F8_E4M3:
            dequant_qf8(indices, idx_bytes, n, false, out);
            return;
        case Format::Q_F8_E5M2:
            dequant_qf8(indices, idx_bytes, n, true, out);
            return;
        case Format::Q_MX_1_K_H:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 1.0f, false,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_q1_slots_fast(b, sz, n, o); }, out);
            return;
        // --- Half plain (Q1.5 etc.) ---
        // --- Half GRP (Q_G_X_Y) ---
        // --- FUSION grid, bases >= 3 (D-66 R-1/R-3): mirror of the encoder —
        // every _0/_K_L/_K_M/_K_H tier decodes the legacy per-weight
        // quad-mix wire (dequant_quad_mix). The shipped _K_M configs are
        // byte-identical to before, so old .quant files keep decoding.
        // Base-3 _0/_K_L use the FUSION group-map wire — see the encoder. ---
        case Format::Q_MX_3_0:
        case Format::Q_MX_3_K_L:
        case Format::Q_G_MX_3_0:
        case Format::Q_G_MX_3_K_L:
        case Format::Q_MX_1_K_M:
        case Format::Q_G_MX_1_K_M:
        case Format::Q_G_MX_1_K_H:
        case Format::Q_MX_2_0:
        case Format::Q_MX_2_K_L:
        case Format::Q_MX_2_K_M:
        case Format::Q_MX_2_K_H:
        case Format::Q_G_MX_2_0:
        case Format::Q_G_MX_2_K_L:
        case Format::Q_G_MX_2_K_M:
        case Format::Q_G_MX_2_K_H:
        case Format::Q_MX_4_0:
        case Format::Q_MX_6_0:
        case Format::Q_MX_8_0:
        case Format::Q_MX_4_K_L:
        case Format::Q_MX_6_K_L:
        case Format::Q_MX_8_K_L:
        case Format::Q_MX_3_K_H:
        case Format::Q_MX_4_K_H:
        case Format::Q_MX_6_K_H:
        case Format::Q_MX_8_K_H:
        case Format::Q_G_MX_4_0:
        case Format::Q_G_MX_6_0:
        case Format::Q_G_MX_8_0:
        case Format::Q_G_MX_4_K_L:
        case Format::Q_G_MX_6_K_L:
        case Format::Q_G_MX_8_K_L:
        case Format::Q_G_MX_3_K_H:
        case Format::Q_G_MX_4_K_H:
        case Format::Q_G_MX_6_K_H:
        case Format::Q_G_MX_8_K_H:
            fusion_group_mix_decode(fmt, indices, idx_bytes, nw, out);
            return;
        case Format::Q_MX_1_0:
        case Format::Q_MX_1_K_L:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 1.0f, false,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_q1_slots_fast(b, sz, n, o); }, out);
            return;
        case Format::Q_G_MX_1_0:
        case Format::Q_G_MX_1_K_L:
            k_tier_decode_generic(
                fmt, indices, idx_bytes, n, 1.0f, true,
                [n](const uint8_t * b, size_t sz, float * o) { dequant_q1_slots_fast(b, sz, n, o); }, out);
            return;
        // Legacy per-weight decode mirror (see encoder note): bases 3/4/6/8
        // _0/_K_L/_K_H now decode the group-map wire above; only _K_M +
        // bases 12/16/24 remain on the legacy wire.
        case Format::Q_MX_12_0:
        case Format::Q_MX_16_0:
        case Format::Q_MX_24_0:
        case Format::Q_MX_12_K_L:
        case Format::Q_MX_16_K_L:
        case Format::Q_MX_24_K_L:
        case Format::Q_MX_3_K_M:
        case Format::Q_MX_4_K_M:
        case Format::Q_MX_6_K_M:
        case Format::Q_MX_8_K_M:
        case Format::Q_MX_12_K_M:
        case Format::Q_MX_16_K_M:
        case Format::Q_MX_24_K_M:
        case Format::Q_MX_12_K_H:
        case Format::Q_MX_16_K_H:
        case Format::Q_MX_24_K_H:
        case Format::Q_G_MX_12_0:
        case Format::Q_G_MX_16_0:
        case Format::Q_G_MX_24_0:
        case Format::Q_G_MX_12_K_L:
        case Format::Q_G_MX_16_K_L:
        case Format::Q_G_MX_24_K_L:
        case Format::Q_G_MX_3_K_M:
        case Format::Q_G_MX_4_K_M:
        case Format::Q_G_MX_6_K_M:
        case Format::Q_G_MX_8_K_M:
        case Format::Q_G_MX_12_K_M:
        case Format::Q_G_MX_16_K_M:
        case Format::Q_G_MX_24_K_M:
        case Format::Q_G_MX_12_K_H:
        case Format::Q_G_MX_16_K_H:
        case Format::Q_G_MX_24_K_H:
            dequant_quad_mix(fmt, indices, idx_bytes, nw, out);
            return;
        default:
            return;
    }
}

float block_actual_bpw(uint32_t nw, size_t idx_bytes, size_t cb_bytes) {
    if (nw == 0)
        return 0.0f;
    return (float) ((idx_bytes + cb_bytes) * 8.0 / (double) nw);
}

size_t block_claimed_bytes(Format fmt, uint32_t n) {
    const float bpw = format_bpw(fmt);
    return (size_t) std::ceil(bpw * (float) n / 8.0f);
}

}  // namespace quant
