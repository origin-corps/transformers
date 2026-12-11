// EXPERIMENTAL — see include/quant/research_outlier.h. Standalone prototype.

#include "quant/research_outlier.h"
#include "quant/types.h"

#include <cmath>
#include <cstring>
#include <algorithm>
#include <limits>

namespace quant::research {
namespace {

void put_u32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back((uint8_t)(x & 0xFF));
    v.push_back((uint8_t)((x >> 8) & 0xFF));
    v.push_back((uint8_t)((x >> 16) & 0xFF));
    v.push_back((uint8_t)((x >> 24) & 0xFF));
}
void put_f32(std::vector<uint8_t>& v, float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    put_u32(v, u);
}
uint32_t get_u32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}
float get_f32(const uint8_t* p) {
    uint32_t u = get_u32(p);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// 4-bit signed codes in [-8, +7] (magnitudes 0..15 stored offset by +8).
int clamp_code(double r) {
    long c = std::lround(r);
    if (c < -8) c = -8;
    if (c > 7) c = 7;
    return (int)c;
}

double block_mse(const float* w, const float* rec, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = (double)w[i] - (double)rec[i];
        s += d * d;
    }
    return n > 0 ? s / n : 0.0;
}

// Fit the MSE-optimal symmetric scale for 4-bit codes by octave search.
float fit_scale4(const float* w, int n) {
    double amax = 0.0;
    for (int i = 0; i < n; ++i) amax = std::max(amax, (double)std::fabs(w[i]));
    if (amax <= 0.0 || !std::isfinite(amax)) return 1.0f;
    float best = 1.0f;
    double best_e = std::numeric_limits<double>::max();
    for (int e = -32; e <= 32; ++e) {
        float s = (float)(amax / 8.0 * std::ldexp(1.0, e / 8.0));
        if (!(s > 0.0f) || !std::isfinite(s)) continue;
        double err = 0.0;
        for (int i = 0; i < n; ++i) {
            double d = (double)w[i] - (double)clamp_code((double)w[i] / s) * s;
            err += d * d;
        }
        if (err < best_e) { best_e = err; best = s; }
    }
    return best;
}

void require_block(const float* w, int n, const char* fn) {
    if (w == nullptr || n <= 0)
        throw Error(std::string(fn) + ": n must be > 0 and w non-null");
}

} // namespace

PlainEncoded plain4_encode(const float* w, int n) {
    require_block(w, n, "plain4_encode");
    PlainEncoded r;
    r.scale = fit_scale4(w, n);
    r.bytes.push_back(0);  // no header semantics; byte count only
    put_f32(r.bytes, r.scale);
    std::vector<float> rec((size_t)n);
    // bytes currently holds [0][scale:4] = 5 bytes; codes start at offset 5.
    for (int i = 0; i < n; ++i) {
        int c = clamp_code((double)w[i] / r.scale);
        rec[(size_t)i] = (float)c * r.scale;
        uint8_t mag = (uint8_t)(c + 8);
        if (i % 2 == 0) r.bytes.push_back((uint8_t)(mag << 4));
        else r.bytes[r.bytes.size() - 1] = (uint8_t)(r.bytes.back() | mag);
    }
    r.mse = block_mse(w, rec.data(), n);
    r.eff_bpw = (double)r.bytes.size() * 8.0 / n;
    return r;
}

void plain4_decode(const uint8_t* bytes, size_t nbytes, int n, float* out) {
    if (bytes == nullptr || out == nullptr || n <= 0 || nbytes < 5)
        throw Error("plain4_decode: bad arguments/short payload");
    float s = get_f32(bytes + 1);
    for (int i = 0; i < n; ++i) {
        size_t byte = 1 + 4 + (size_t)i / 2;
        uint8_t mag = (byte < nbytes)
            ? (uint8_t)(((i % 2 == 0) ? (bytes[byte] >> 4) : (bytes[byte] & 0xF)))
            : (uint8_t)8;
        out[i] = (float)((int)mag - 8) * s;
    }
}

OutlierEncoded outlier_encode(const float* w, int n) {
    require_block(w, n, "outlier_encode");
    OutlierEncoded r;
    r.scale = fit_scale4(w, n);

    // Per-position error of the plain code (same scale as plain4 for a fair
    // attribution: the outlier stream repairs plain-code errors).
    std::vector<double> err((size_t)n);
    std::vector<float> plain_rec((size_t)n);
    for (int i = 0; i < n; ++i) {
        int c = clamp_code((double)w[i] / r.scale);
        plain_rec[(size_t)i] = (float)c * r.scale;
        double d = (double)w[i] - (double)plain_rec[(size_t)i];
        err[(size_t)i] = d * d;
    }
    // Rank positions by error desc; repairing a position zeroes its error
    // (residual stored exactly). Cost per outlier = 8 bytes (u32 idx + f32
    // residual) + ceil(n/8) bitmap bytes once. Choose K minimising MSE at
    // its true cost: adding an outlier always reduces MSE (residual exact),
    // so K is chosen as the largest K whose marginal MSE gain is still
    // positive — i.e. K = #positions with err>0, capped... that would make
    // the stream degenerate. Honest rule instead: K minimises MSE subject
    // to eff_bpw <= 8.5 (the plain comparator's ceiling is 4 + 40/n BPW);
    // report eff_bpw so the trade is visible. If no K fits, K=0.
    std::vector<int> order((size_t)n);
    for (int i = 0; i < n; ++i) order[(size_t)i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return err[(size_t)a] > err[(size_t)b]; });
    double total_err = block_mse(w, plain_rec.data(), n) * n;
    const double kBpwCap = 8.5;
    int best_k = 0;
    double best_mse = total_err / n;
    double cum = total_err;
    const size_t header = 4 + 4 + 4 + (size_t)((n + 1) / 2) + (size_t)((n + 7) / 8);
    for (int k = 0; k < n; ++k) {
        cum -= err[(size_t)order[(size_t)k]];
        double mse = cum / n;
        double bpw = (double)(header + 8ull * (size_t)(k + 1)) * 8.0 / n;
        if (bpw <= kBpwCap && mse < best_mse) { best_mse = mse; best_k = k + 1; }
    }
    r.outliers = best_k;

    // Emit wire.
    put_u32(r.bytes, (uint32_t)n);
    put_u32(r.bytes, (uint32_t)best_k);
    put_f32(r.bytes, r.scale);
    for (int i = 0; i < n; ++i) {
        int c = clamp_code((double)w[i] / r.scale);
        uint8_t mag = (uint8_t)(c + 8);
        if (i % 2 == 0) r.bytes.push_back((uint8_t)(mag << 4));
        else r.bytes[r.bytes.size() - 1] = (uint8_t)(r.bytes.back() | mag);
    }
    std::vector<char> is_out((size_t)n, 0);
    for (int k = 0; k < best_k; ++k) is_out[(size_t)order[(size_t)k]] = 1;
    for (int b = 0; b < (n + 7) / 8; ++b) {
        uint8_t byte = 0;
        for (int bit = 0; bit < 8; ++bit) {
            int idx = b * 8 + bit;
            if (idx < n && is_out[(size_t)idx]) byte |= (uint8_t)(1u << bit);
        }
        r.bytes.push_back(byte);
    }
    // Residuals in the same ranked order (decoder is order-independent:
    // index+residual pairs).
    for (int k = 0; k < best_k; ++k) {
        int idx = order[(size_t)k];
        put_u32(r.bytes, (uint32_t)idx);
        put_f32(r.bytes, (float)((double)w[idx] - (double)plain_rec[(size_t)idx]));
    }
    r.mse = best_mse;
    r.eff_bpw = (double)r.bytes.size() * 8.0 / n;
    return r;
}

void outlier_decode(const uint8_t* bytes, size_t nbytes, int n, float* out) {
    if (bytes == nullptr || out == nullptr || n <= 0)
        throw Error("outlier_decode: bad arguments");
    const size_t header = 12 + (size_t)((n + 1) / 2);
    if (nbytes < header)
        throw Error("outlier_decode: truncated payload (short header/codes)");
    uint32_t hn = get_u32(bytes);
    uint32_t K = get_u32(bytes + 4);
    if ((int)hn != n)
        throw Error("outlier_decode: n mismatch between header and caller");
    float s = get_f32(bytes + 8);
    const size_t bitmap_off = header;
    const size_t bitmap_bytes = (size_t)((n + 7) / 8);
    if (nbytes < header + bitmap_bytes + 8ull * K)
        throw Error("outlier_decode: truncated payload (bitmap/residuals)");
    for (int i = 0; i < n; ++i) {
        size_t byte = 12 + (size_t)i / 2;
        uint8_t mag = (bytes[byte] >> ((i % 2 == 0) ? 4 : 0)) & 0xF;
        out[i] = (float)((int)mag - 8) * s;
    }
    const uint8_t* rec_off = bytes + header + bitmap_bytes;
    for (uint32_t k = 0; k < K; ++k) {
        uint32_t idx = get_u32(rec_off + 8ull * k);
        float resid = get_f32(rec_off + 8ull * k + 4);
        if (idx >= (uint32_t)n)
            throw Error("outlier_decode: residual index out of range");
        int bit = (int)idx % 8;
        if (!((bytes[bitmap_off + (size_t)idx / 8] >> bit) & 1u))
            throw Error("outlier_decode: residual index not marked in bitmap");
        out[idx] += resid;
    }
}

} // namespace quant::research
