// EXPERIMENTAL — see include/quant/research_codebook_merger.h.

#include "quant/research_codebook_merger.h"
#include "quant/types.h"

#include <cmath>
#include <cstring>
#include <algorithm>
#include <limits>

namespace quant::research {
namespace {

const char* kFn = "research_codebook_merger";

int symbol_count(MergerAlphabet a) {
    switch (a) {
        case MergerAlphabet::Binary01: return 2;
        case MergerAlphabet::SignedPM: return 2;
        case MergerAlphabet::Ternary:  return 3;
    }
    throw Error(std::string(kFn) + ": unknown alphabet");
}

// Value grid for an alphabet at scale s, indexed by symbol.
float grid_value(MergerAlphabet a, int sym, float s) {
    switch (a) {
        case MergerAlphabet::Binary01: return sym == 0 ? 0.0f : s;
        case MergerAlphabet::SignedPM: return sym == 0 ? -s : s;
        case MergerAlphabet::Ternary:  return sym == 0 ? -s : (sym == 1 ? 0.0f : s);
    }
    throw Error(std::string(kFn) + ": unknown alphabet");
}

int nearest_symbol(MergerAlphabet a, float w, float s) {
    if (!(s > 0.0f)) return 0;
    double best = std::numeric_limits<double>::max();
    int bs = 0;
    for (int sym = 0; sym < symbol_count(a); ++sym) {
        double d = (double)w - (double)grid_value(a, sym, s);
        double e = d * d;
        if (e < best) { best = e; bs = sym; }
    }
    return bs;
}

void put_u16(std::vector<uint8_t>& v, uint16_t x) {
    v.push_back((uint8_t)(x & 0xFF));
    v.push_back((uint8_t)((x >> 8) & 0xFF));
}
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
uint16_t get_u16(const uint8_t* p) { return (uint16_t)(p[0] | ((uint16_t)p[1] << 8)); }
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

} // namespace

MergerHeader merger_parse_header(const uint8_t* bytes, size_t nbytes) {
    if (bytes == nullptr || nbytes < kMergerHeaderBytes)
        throw Error(std::string(kFn) + ": short header");
    MergerHeader h;
    uint8_t a = bytes[0];
    if (a > 2) throw Error(std::string(kFn) + ": unknown alphabet id");
    h.alphabet = (MergerAlphabet)a;
    h.symmetric = (bytes[1] & 1u) != 0;
    h.scale = get_f32(bytes + 4);
    h.n = get_u32(bytes + 8);
    if (h.n == 0) throw Error(std::string(kFn) + ": header n must be > 0");
    if (!std::isfinite(h.scale)) throw Error(std::string(kFn) + ": non-finite scale");
    return h;
}

MergerEncoded merger_encode(const float* w, int n, MergerAlphabet alphabet) {
    if (w == nullptr || n <= 0)
        throw Error(std::string(kFn) + ": n must be > 0 and w non-null");
    double amax = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(w[i]))
            throw Error(std::string(kFn) + ": non-finite input weight");
        amax = std::max(amax, (double)std::fabs((double)w[i]));
    }
    // Exhaustive octave scale search (256 candidates), MSE-minimal.
    float best_s = 1.0f;
    double best_e = std::numeric_limits<double>::max();
    if (amax > 0.0) {
        for (int e = -128; e < 128; ++e) {
            float s = (float)(amax * std::ldexp(1.0, e / 8.0));
            if (!(s > 0.0f) || !std::isfinite(s)) continue;
            double err = 0.0;
            for (int i = 0; i < n; ++i) {
                double d = (double)w[i] - (double)grid_value(alphabet, nearest_symbol(alphabet, w[i], s), s);
                err += d * d;
            }
            if (err < best_e) { best_e = err; best_s = s; }
        }
    }
    MergerEncoded r;
    r.header.alphabet = alphabet;
    r.header.symmetric = true;
    r.header.scale = best_s;
    r.header.n = (uint32_t)n;
    // Header bytes.
    r.payload.push_back((uint8_t)alphabet);
    r.payload.push_back(1u);  // flags: symmetric
    put_u16(r.payload, 0);
    put_f32(r.payload, best_s);
    put_u32(r.payload, (uint32_t)n);
    // Symbols, 2 bits each LSB-first.
    size_t sym_bytes = ((size_t)n * 2 + 7) / 8;
    size_t base = r.payload.size();
    r.payload.resize(base + sym_bytes, 0);
    double mse_sum = 0.0;
    for (int i = 0; i < n; ++i) {
        int sym = nearest_symbol(alphabet, w[i], best_s);
        size_t byte = base + (size_t)i / 4;
        int shift = (i % 4) * 2;
        r.payload[byte] |= (uint8_t)((sym & 3) << shift);
        double d = (double)w[i] - (double)grid_value(alphabet, sym, best_s);
        mse_sum += d * d;
    }
    r.mse = mse_sum / n;
    r.eff_bpw = (double)r.payload.size() * 8.0 / n;
    return r;
}

void merger_decode(const uint8_t* bytes, size_t nbytes, float* out, uint32_t* n_out) {
    if (out == nullptr) throw Error(std::string(kFn) + ": null out");
    MergerHeader h = merger_parse_header(bytes, nbytes);
    size_t need = kMergerHeaderBytes + ((size_t)h.n * 2 + 7) / 8;
    if (nbytes < need) throw Error(std::string(kFn) + ": truncated payload");
    int nsym = symbol_count(h.alphabet);
    for (uint32_t i = 0; i < h.n; ++i) {
        size_t byte = kMergerHeaderBytes + (size_t)i / 4;
        int shift = (int)(i % 4) * 2;
        int sym = (bytes[byte] >> shift) & 3;
        if (sym >= nsym)
            throw Error(std::string(kFn) + ": symbol out of alphabet range");
        out[i] = grid_value(h.alphabet, sym, h.scale);
    }
    if (n_out != nullptr) *n_out = h.n;
}

} // namespace quant::research
