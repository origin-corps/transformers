// Shared GGUF wire-tensor dequantize-on-load decoder (see
// include/quant/wire_dequant.h).
//
// Every decode below follows the pinned tensor-core block layouts and
// dequantize_row_* arithmetic in third_party/tensor-core
// (src/quant_tensor_common.h struct layouts, src/quant_tensor_quants.c
// kernels), rewritten over raw little-endian payload bytes with Fusion
// naming. Float operation order mirrors the pinned kernels branch for
// branch so decoded F32 values are bit-identical to the reference
// dequantizers. Codebook tables live in wire_dequant_tables.inc
// (mechanical extraction of the pinned format tables).
//
// OPTIMIZATION PASS 1 (dispatch): one layout table drives the size
// check; per-type kernels are straight-line block loops with no
// per-element branching beyond the kernel arithmetic itself.
// OPTIMIZATION PASS 2 (allocation): output vectors are sized once and
// written in place; no intermediate payload copies.
// OPTIMIZATION PASS 3 (scalar loads): all multi-byte reads go through
// memcpy helpers the compiler turns into plain loads on LE hosts.

#include "quant/wire_dequant.h"

#include <cmath>
#include <cstring>
#include <limits>

namespace quant {
namespace {

#include "wire_dequant_tables.inc"

uint16_t rd_u16le(const uint8_t * p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

uint32_t rd_u32le(const uint8_t * p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

float rd_f32le(const uint8_t * p) {
    float v = 0.0f;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

float fp16_to_f32(uint16_t h) {
    const int sign = (h >> 15) & 1;
    const int exp = (h >> 10) & 0x1F;
    const int mant = h & 0x3FF;
    float v = 0.0f;
    if (exp == 0) {
        v = static_cast<float>(mant) * 5.9604644775390625e-08f; // 2^-24 subnormal
    } else if (exp == 31) {
        v = mant != 0 ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    } else {
        v = std::ldexp(static_cast<float>(mant | 0x400) / 1024.0f, exp - 15);
    }
    return sign != 0 ? -v : v;
}

float f16_at(const uint8_t * block, size_t off) {
    return fp16_to_f32(rd_u16le(block + off));
}

// E8M0 scale halved (the doubled E2M1 table convention this pairs with
// divides the usual E8M0 value by two).
float e8m0_half_to_f32(uint8_t x) {
    uint32_t bits = 0;
    if (x < 2) {
        bits = 0x00200000u << x;
    } else {
        bits = static_cast<uint32_t>(x - 1) << 23;
    }
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(float));
    return result;
}

// Unsigned E4M3 scale, halved to match the doubled E2M1 table.
float ue4m3_half_to_f32(uint8_t x) {
    if (x == 0 || x == 0x7F) {
        return 0.0f;
    }
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    float raw = 0.0f;
    if (exp == 0) {
        raw = std::ldexp(static_cast<float>(man), -9);
    } else {
        raw = std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
    }
    return raw * 0.5f;
}

float f8_e4m3_to_f32(uint8_t x) {
    const uint8_t ax = x & 0x7F;
    if (ax == 0x7F) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const uint32_t exp = (ax >> 3) & 0xF;
    const uint32_t man = ax & 0x7;
    float value = 0.0f;
    if (exp == 0) {
        value = static_cast<float>(man) * (1.0f / 512.0f);
    } else {
        const uint32_t bits = ((exp + 120) << 23) | (man << 20);
        std::memcpy(&value, &bits, sizeof(float));
    }
    uint32_t vbits = 0;
    std::memcpy(&vbits, &value, sizeof(float));
    vbits |= (static_cast<uint32_t>(x & 0x80) << 24);
    std::memcpy(&value, &vbits, sizeof(float));
    return value;
}

void scale_min_k4(int j, const uint8_t * scales, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = scales[j] & 63;
        m = scales[j + 4] & 63;
    } else {
        d = static_cast<uint8_t>((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

// ---- per-block kernels (block pointer, output pointer) ----

void block_q1_0(const uint8_t * b, float * y) {
    const float d = f16_at(b, 0);
    const float neg_d = -d;
    const uint8_t * qs = b + 2;
    for (int j = 0; j < 128; ++j) {
        const uint8_t bit = static_cast<uint8_t>((qs[j / 8] >> (j % 8)) & 1);
        y[j] = bit ? d : neg_d;
    }
}

void block_q2_0(const uint8_t * b, float * y) {
    const float d = f16_at(b, 0);
    const uint8_t * qs = b + 2;
    for (int j = 0; j < 64; ++j) {
        const uint8_t q = static_cast<uint8_t>((qs[j / 4] >> ((j % 4) * 2)) & 0x03);
        y[j] = ((int) q - 1) * d;
    }
}

void block_q4_0(const uint8_t * b, float * y) {
    const float d = f16_at(b, 0);
    const uint8_t * qs = b + 2;
    for (int j = 0; j < 16; ++j) {
        const int x0 = (qs[j] & 0x0F) - 8;
        const int x1 = (qs[j] >> 4) - 8;
        y[j] = x0 * d;
        y[j + 16] = x1 * d;
    }
}

void block_q4_1(const uint8_t * b, float * y) {
    const float d = f16_at(b, 0);
    const float m = f16_at(b, 2);
    const uint8_t * qs = b + 4;
    for (int j = 0; j < 16; ++j) {
        const int x0 = qs[j] & 0x0F;
        const int x1 = qs[j] >> 4;
        y[j] = x0 * d + m;
        y[j + 16] = x1 * d + m;
    }
}

void block_q5_0(const uint8_t * b, float * y) {
    const float d = f16_at(b, 0);
    const uint32_t qh = rd_u32le(b + 2);
    const uint8_t * qs = b + 6;
    for (int j = 0; j < 16; ++j) {
        const uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10);
        const uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10);
        const int32_t x0 = static_cast<int32_t>((qs[j] & 0x0F) | xh0) - 16;
        const int32_t x1 = static_cast<int32_t>((qs[j] >> 4) | xh1) - 16;
        y[j] = x0 * d;
        y[j + 16] = x1 * d;
    }
}

void block_q5_1(const uint8_t * b, float * y) {
    const float d = f16_at(b, 0);
    const float m = f16_at(b, 2);
    const uint32_t qh = rd_u32le(b + 4);
    const uint8_t * qs = b + 8;
    for (int j = 0; j < 16; ++j) {
        const uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10);
        const uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10);
        const int x0 = (qs[j] & 0x0F) | xh0;
        const int x1 = (qs[j] >> 4) | xh1;
        y[j] = x0 * d + m;
        y[j + 16] = x1 * d + m;
    }
}

void block_q8_0(const uint8_t * b, float * y) {
    const float d = f16_at(b, 0);
    const int8_t * qs = reinterpret_cast<const int8_t *>(b + 2);
    for (int j = 0; j < 32; ++j) {
        y[j] = qs[j] * d;
    }
}

void block_q8_1(const uint8_t * b, float * y) {
    const float d = f16_at(b, 0);
    const float s = f16_at(b, 2);
    const int8_t * qs = reinterpret_cast<const int8_t *>(b + 4);
    for (int j = 0; j < 32; ++j) {
        y[j] = qs[j] * d + s;
    }
}

void block_q2_k(const uint8_t * b, float * y) {
    const float d = f16_at(b, 80);
    const float min = f16_at(b, 82);
    const uint8_t * scales = b;
    const uint8_t * q = b + 16;
    int is = 0;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc = scales[is++];
            float dl = d * static_cast<float>(sc & 0xF);
            float ml = min * static_cast<float>(sc >> 4);
            for (int l = 0; l < 16; ++l) {
                *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l] >> shift) & 3)) - ml;
            }
            sc = scales[is++];
            dl = d * static_cast<float>(sc & 0xF);
            ml = min * static_cast<float>(sc >> 4);
            for (int l = 0; l < 16; ++l) {
                *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l + 16] >> shift) & 3)) - ml;
            }
            shift += 2;
        }
        q += 32;
    }
}

void block_q3_k(const uint8_t * b, float * y) {
    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;
    const float d_all = f16_at(b, 108);
    const uint8_t * q = b + 32;
    const uint8_t * hm = b;
    uint8_t m = 1;
    uint32_t aux[4] = {0, 0, 0, 0};
    std::memcpy(aux, b + 96, 12);
    const int8_t * scales = reinterpret_cast<const int8_t *>(aux);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    int is = 0;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            float dl = d_all * static_cast<float>(scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
                *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
            }
            dl = d_all * static_cast<float>(scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
                *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
            }
            shift += 2;
            m = static_cast<uint8_t>(m << 1);
        }
        q += 32;
    }
}

void block_q4_k(const uint8_t * b, float * y) {
    const uint8_t * q = b + 16;
    const float d = f16_at(b, 0);
    const float min = f16_at(b, 2);
    const uint8_t * scales = b + 4;
    int is = 0;
    uint8_t sc = 0, m = 0;
    for (int j = 0; j < 256; j += 64) {
        scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * sc;
        const float m1 = min * m;
        scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * sc;
        const float m2 = min * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>(q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>(q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
}

void block_q5_k(const uint8_t * b, float * y) {
    const uint8_t * ql = b + 48;
    const uint8_t * qh = b + 16;
    const float d = f16_at(b, 0);
    const float min = f16_at(b, 2);
    const uint8_t * scales = b + 4;
    int is = 0;
    uint8_t sc = 0, m = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * sc;
        const float m1 = min * m;
        scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * sc;
        const float m2 = min * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
        ql += 32;
        is += 2;
        u1 = static_cast<uint8_t>(u1 << 2);
        u2 = static_cast<uint8_t>(u2 << 2);
    }
}

void block_q6_k(const uint8_t * b, float * y) {
    const float d = f16_at(b, 208);
    const uint8_t * ql = b;
    const uint8_t * qh = b + 128;
    const int8_t * sc = reinterpret_cast<const int8_t *>(b + 192);
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = static_cast<int8_t>((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = static_cast<int8_t>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

void block_q8_k(const uint8_t * b, float * y) {
    const float d = rd_f32le(b);
    const int8_t * qs = reinterpret_cast<const int8_t *>(b + 4);
    for (int j = 0; j < 256; ++j) {
        *y++ = d * static_cast<float>(qs[j]);
    }
}

void block_iq2_xxs(const uint8_t * b, float * y) {
    const float d = f16_at(b, 0);
    const uint8_t * qs = b + 2;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux32[2] = {0, 0};
        // qs is a uint16 array in the pinned layout: each 32-element
        // group consumes 4 uint16 codes = 8 bytes.
        std::memcpy(aux32, qs + 8 * ib32, 2 * sizeof(uint32_t));
        const uint8_t * aux8 = reinterpret_cast<const uint8_t *>(aux32);
        const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t * grid = reinterpret_cast<const uint8_t *>(&kWireGridIq2Xxs[aux8[l]]);
            const uint8_t signs = kWireIq2Signs[(aux32[1] >> 7 * l) & 127];
            for (int j = 0; j < 8; ++j) {
                y[j] = db * static_cast<float>(grid[j]) * (signs & kWireIq2Mask[j] ? -1.f : 1.f);
            }
            y += 8;
        }
    }
}

void block_iq2_xs(const uint8_t * b, float * y) {
    const float d = f16_at(b, 0);
    const uint8_t * qs = b + 2;
    const uint8_t * scales = b + 66;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db0 = d * (0.5f + (scales[ib32] & 0xf)) * 0.25f;
        const float db1 = d * (0.5f + (scales[ib32] >> 4)) * 0.25f;
        const float db[2] = {db0, db1};
        for (int l = 0; l < 4; ++l) {
            const uint16_t code = rd_u16le(qs + 2 * (4 * ib32 + l));
            const uint8_t * grid = reinterpret_cast<const uint8_t *>(&kWireGridIq2Xs[code & 511]);
            const uint8_t signs = kWireIq2Signs[code >> 9];
            for (int j = 0; j < 8; ++j) {
                y[j] = db[l / 2] * static_cast<float>(grid[j]) * (signs & kWireIq2Mask[j] ? -1.f : 1.f);
            }
            y += 8;
        }
    }
}

void block_iq2_s(const uint8_t * b, float * y) {
    const float d = f16_at(b, 0);
    const uint8_t * qs = b + 2;
    const uint8_t * qh = b + 66;
    const uint8_t * scales = b + 74;
    const uint8_t * signs_base = qs + 32;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db0 = d * (0.5f + (scales[ib32] & 0xf)) * 0.25f;
        const float db1 = d * (0.5f + (scales[ib32] >> 4)) * 0.25f;
        const float db[2] = {db0, db1};
        for (int l = 0; l < 4; ++l) {
            const float dl = db[l / 2];
            const uint8_t * grid = reinterpret_cast<const uint8_t *>(&kWireGridIq2S[(qs[l] | (qh[ib32] << (8 - 2 * l) & 0x300))]);
            const uint8_t signs = signs_base[l];
            for (int j = 0; j < 8; ++j) {
                y[j] = dl * static_cast<float>(grid[j]) * (signs & kWireIq2Mask[j] ? -1.f : 1.f);
            }
            y += 8;
        }
        qs += 4;
        signs_base += 4;
    }
}

void block_iq3_xxs(const uint8_t * b, float * y) {
    const float d = f16_at(b, 0);
    const uint8_t * qs = b + 2;
    const uint8_t * scales_and_signs = qs + 64;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux32 = 0;
        std::memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(uint32_t));
        const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = kWireIq2Signs[(aux32 >> 7 * l) & 127];
            const uint8_t * grid1 = reinterpret_cast<const uint8_t *>(&kWireGridIq3Xxs[qs[2 * l + 0]]);
            const uint8_t * grid2 = reinterpret_cast<const uint8_t *>(&kWireGridIq3Xxs[qs[2 * l + 1]]);
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db * static_cast<float>(grid1[j]) * (signs & kWireIq2Mask[j + 0] ? -1.f : 1.f);
                y[j + 4] = db * static_cast<float>(grid2[j]) * (signs & kWireIq2Mask[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qs += 8;
    }
}

void block_iq3_s(const uint8_t * b, float * y) {
    const float d = f16_at(b, 0);
    const uint8_t * qs = b + 2;
    const uint8_t * qh = b + 66;
    const uint8_t * signs = b + 74;
    const uint8_t * scales = b + 106;
    for (int ib32 = 0; ib32 < 8; ib32 += 2) {
        const float db1 = d * (1 + 2 * (scales[ib32 / 2] & 0xf));
        const float db2 = d * (1 + 2 * (scales[ib32 / 2] >> 4));
        for (int l = 0; l < 4; ++l) {
            const uint8_t * grid1 = reinterpret_cast<const uint8_t *>(&kWireGridIq3S[(qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256))]);
            const uint8_t * grid2 = reinterpret_cast<const uint8_t *>(&kWireGridIq3S[(qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256))]);
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db1 * static_cast<float>(grid1[j]) * (signs[l] & kWireIq2Mask[j + 0] ? -1.f : 1.f);
                y[j + 4] = db1 * static_cast<float>(grid2[j]) * (signs[l] & kWireIq2Mask[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qs += 8;
        signs += 4;
        for (int l = 0; l < 4; ++l) {
            const uint8_t * grid1 = reinterpret_cast<const uint8_t *>(&kWireGridIq3S[(qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256))]);
            const uint8_t * grid2 = reinterpret_cast<const uint8_t *>(&kWireGridIq3S[(qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256))]);
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db2 * static_cast<float>(grid1[j]) * (signs[l] & kWireIq2Mask[j + 0] ? -1.f : 1.f);
                y[j + 4] = db2 * static_cast<float>(grid2[j]) * (signs[l] & kWireIq2Mask[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qh += 2;
        qs += 8;
        signs += 4;
    }
}

void block_iq1_s(const uint8_t * b, float * y) {
    const float d = f16_at(b, 0);
    const uint8_t * qs = b + 2;
    const uint8_t * qh = b + 34;
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t qhb = rd_u16le(qh + 2 * ib);
        const float dl = d * (2 * ((qhb >> 12) & 7) + 1);
        const float delta = qhb & 0x8000 ? -0.125f : 0.125f;
        for (int l = 0; l < 4; ++l) {
            const int8_t * grid = reinterpret_cast<const int8_t *>(&kWireGridIq1S[(qs[l] | (((qhb >> 3 * l) & 7) << 8))]);
            for (int j = 0; j < 8; ++j) {
                y[j] = dl * (static_cast<float>(grid[j]) + delta);
            }
            y += 8;
        }
        qs += 4;
    }
}

void block_iq1_m(const uint8_t * b, float * y) {
    const uint8_t * qs = b;
    const uint8_t * qh = b + 32;
    const uint8_t * scb = b + 48;
    auto sc_at = [&](int i) { return rd_u16le(scb + 2 * i); };
    uint16_t scale_u16 = 0;
    scale_u16 = static_cast<uint16_t>((sc_at(0) >> 12) | ((sc_at(1) >> 8) & 0x00f0) | ((sc_at(2) >> 4) & 0x0f00) | (sc_at(3) & 0xf000));
    const float d = fp16_to_f32(scale_u16);
    for (int ib = 0; ib < 8; ++ib) {
        const float dl1 = d * (2 * ((sc_at(ib / 2) >> (6 * (ib % 2) + 0)) & 0x7) + 1);
        const float dl2 = d * (2 * ((sc_at(ib / 2) >> (6 * (ib % 2) + 3)) & 0x7) + 1);
        uint16_t idx[4] = {0, 0, 0, 0};
        float delta[4] = {0, 0, 0, 0};
        idx[0] = static_cast<uint16_t>(qs[0] | ((qh[0] << 8) & 0x700));
        idx[1] = static_cast<uint16_t>(qs[1] | ((qh[0] << 4) & 0x700));
        idx[2] = static_cast<uint16_t>(qs[2] | ((qh[1] << 8) & 0x700));
        idx[3] = static_cast<uint16_t>(qs[3] | ((qh[1] << 4) & 0x700));
        delta[0] = qh[0] & 0x08 ? -0.125f : 0.125f;
        delta[1] = qh[0] & 0x80 ? -0.125f : 0.125f;
        delta[2] = qh[1] & 0x08 ? -0.125f : 0.125f;
        delta[3] = qh[1] & 0x80 ? -0.125f : 0.125f;
        for (int l = 0; l < 2; ++l) {
            const int8_t * grid = reinterpret_cast<const int8_t *>(&kWireGridIq1S[idx[l]]);
            for (int j = 0; j < 8; ++j) {
                y[j] = dl1 * (static_cast<float>(grid[j]) + delta[l]);
            }
            y += 8;
        }
        for (int l = 2; l < 4; ++l) {
            const int8_t * grid = reinterpret_cast<const int8_t *>(&kWireGridIq1S[idx[l]]);
            for (int j = 0; j < 8; ++j) {
                y[j] = dl2 * (static_cast<float>(grid[j]) + delta[l]);
            }
            y += 8;
        }
        qs += 4;
        qh += 2;
    }
}

void block_iq4_nl(const uint8_t * b, float * y) {
    const float d = f16_at(b, 0);
    const uint8_t * qs = b + 2;
    for (int j = 0; j < 16; ++j) {
        y[j] = d * static_cast<float>(kWireValuesIq4Nl[qs[j] & 0xf]);
        y[j + 16] = d * static_cast<float>(kWireValuesIq4Nl[qs[j] >> 4]);
    }
}

void block_iq4_xs(const uint8_t * b, float * y) {
    const float d = f16_at(b, 0);
    const uint16_t scales_h = rd_u16le(b + 2);
    const uint8_t * scales_l = b + 4;
    const uint8_t * qs = b + 8;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((scales_h >> 2 * ib) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        for (int j = 0; j < 16; ++j) {
            y[j + 0] = dl * static_cast<float>(kWireValuesIq4Nl[qs[j] & 0xf]);
            y[j + 16] = dl * static_cast<float>(kWireValuesIq4Nl[qs[j] >> 4]);
        }
        y += 32;
        qs += 16;
    }
}

void block_tq1_0(const uint8_t * b, float * y) {
    static const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
    const float d = f16_at(b, 52);
    const uint8_t * qs = b;
    const uint8_t * qh = b + 48;
    for (size_t j = 0; j < 48 - 48 % 32; j += 32) {
        for (size_t n = 0; n < 5; ++n) {
            for (size_t m = 0; m < 32; ++m) {
                const uint8_t q = static_cast<uint8_t>(qs[j + m] * pow3[n]);
                const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3) >> 8);
                *y++ = static_cast<float>(xi - 1) * d;
            }
        }
    }
    for (size_t j = 48 - 48 % 32; j < 48; j += 16) {
        for (size_t n = 0; n < 5; ++n) {
            for (size_t m = 0; m < 16; ++m) {
                const uint8_t q = static_cast<uint8_t>(qs[j + m] * pow3[n]);
                const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3) >> 8);
                *y++ = static_cast<float>(xi - 1) * d;
            }
        }
    }
    for (size_t n = 0; n < 4; ++n) {
        for (size_t j = 0; j < 4; ++j) {
            const uint8_t q = static_cast<uint8_t>(qh[j] * pow3[n]);
            const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3) >> 8);
            *y++ = static_cast<float>(xi - 1) * d;
        }
    }
}

void block_tq2_0(const uint8_t * b, float * y) {
    const float d = f16_at(b, 64);
    const uint8_t * qs = b;
    for (size_t j = 0; j < 64; j += 32) {
        for (size_t l = 0; l < 4; ++l) {
            for (size_t m = 0; m < 32; ++m) {
                const int8_t q = static_cast<int8_t>((qs[j + m] >> (l * 2)) & 3);
                *y++ = static_cast<float>(q - 1) * d;
            }
        }
    }
}

void block_mxfp4(const uint8_t * b, float * y) {
    const float d = e8m0_half_to_f32(b[0]);
    const uint8_t * qs = b + 1;
    for (int j = 0; j < 16; ++j) {
        const int8_t x0 = kWireValuesFp4[qs[j] & 0x0F];
        const int8_t x1 = kWireValuesFp4[qs[j] >> 4];
        y[j] = x0 * d;
        y[j + 16] = x1 * d;
    }
}

void block_nvfp4(const uint8_t * b, float * y) {
    const uint8_t * scales = b;
    const uint8_t * qs = b + 4;
    for (int s = 0; s < 4; ++s) {
        const float d = ue4m3_half_to_f32(scales[s]);
        float * yb = y + s * 16;
        for (int j = 0; j < 8; ++j) {
            const int8_t v0 = kWireValuesFp4[qs[s * 8 + j] & 0x0F];
            const int8_t v1 = kWireValuesFp4[qs[s * 8 + j] >> 4];
            yb[j] = v0 * d;
            yb[j + 8] = v1 * d;
        }
    }
}

struct LayoutEntry {
    uint32_t code;
    uint64_t elems_per_block;
    uint64_t bytes_per_block;
    const char * name;
    void (*kernel)(const uint8_t *, float *); // nullptr for scalar-handled codes
};

const LayoutEntry kLayouts[] = {
    {0, 1, 4, "F32", nullptr},
    {1, 1, 2, "F16", nullptr},
    {2, 32, 18, "Q4_0", block_q4_0},
    {3, 32, 20, "Q4_1", block_q4_1},
    {6, 32, 22, "Q5_0", block_q5_0},
    {7, 32, 24, "Q5_1", block_q5_1},
    {8, 32, 34, "Q8_0", block_q8_0},
    {9, 32, 36, "Q8_1", block_q8_1},
    {10, 256, 84, "Q2_K", block_q2_k},
    {11, 256, 110, "Q3_K", block_q3_k},
    {12, 256, 144, "Q4_K", block_q4_k},
    {13, 256, 176, "Q5_K", block_q5_k},
    {14, 256, 210, "Q6_K", block_q6_k},
    {15, 256, 292, "Q8_K", block_q8_k},
    {16, 256, 66, "IQ2_XXS", block_iq2_xxs},
    {17, 256, 74, "IQ2_XS", block_iq2_xs},
    {18, 256, 98, "IQ3_XXS", block_iq3_xxs},
    {19, 256, 50, "IQ1_S", block_iq1_s},
    {20, 32, 18, "IQ4_NL", block_iq4_nl},
    {21, 256, 110, "IQ3_S", block_iq3_s},
    {22, 256, 82, "IQ2_S", block_iq2_s},
    {23, 256, 136, "IQ4_XS", block_iq4_xs},
    {24, 1, 1, "I8", nullptr},
    {25, 1, 2, "I16", nullptr},
    {26, 1, 4, "I32", nullptr},
    {27, 1, 8, "I64", nullptr},
    {28, 1, 8, "F64", nullptr},
    {29, 256, 56, "IQ1_M", block_iq1_m},
    {30, 1, 2, "BF16", nullptr},
    {34, 256, 54, "TQ1_0", block_tq1_0},
    {35, 256, 66, "TQ2_0", block_tq2_0},
    {39, 32, 17, "MXFP4", block_mxfp4},
    {40, 64, 36, "NVFP4", block_nvfp4},
    {41, 128, 18, "Q1_0", block_q1_0},
    {42, 64, 18, "Q2_0", block_q2_0},
    {43, 1, 1, "F8_E4M3", nullptr},
};

bool is_removed_code(uint32_t code) {
    // Removed from the pinned type table (block size 0): no valid
    // payload layout exists for these codes.
    switch (code) {
        case 4: case 5: case 31: case 32: case 33: case 36: case 37: case 38:
            return true;
        default:
            return false;
    }
}

const LayoutEntry * find_layout(uint32_t code) {
    for (const LayoutEntry & e : kLayouts) {
        if (e.code == code) return &e;
    }
    return nullptr;
}

} // namespace

bool wire_tensor_layout(uint32_t wire_type, uint64_t & elems_per_block, uint64_t & bytes_per_block) {
    const LayoutEntry * e = find_layout(wire_type);
    if (!e) return false;
    elems_per_block = e->elems_per_block;
    bytes_per_block = e->bytes_per_block;
    return true;
}

bool wire_tensor_expected_bytes(uint32_t wire_type, uint64_t elems, uint64_t & bytes_out) {
    const LayoutEntry * e = find_layout(wire_type);
    if (!e) return false;
    if (e->elems_per_block != 0 && elems % e->elems_per_block != 0) return false;
    const uint64_t blocks = e->elems_per_block == 0 ? 0 : elems / e->elems_per_block;
    if (e->bytes_per_block != 0 && blocks > std::numeric_limits<uint64_t>::max() / e->bytes_per_block) {
        return false;
    }
    bytes_out = blocks * e->bytes_per_block;
    return true;
}

const char * wire_tensor_type_name(uint32_t wire_type) {
    const LayoutEntry * e = find_layout(wire_type);
    if (e) return e->name;
    if (is_removed_code(wire_type)) return "REMOVED";
    return "UNKNOWN";
}

bool dequantize_wire_tensor(uint32_t wire_type, uint64_t elems, const uint8_t * bytes, uint64_t nbytes,
                            std::vector<float> & f32_out, std::vector<int32_t> & i32_out, bool & is_i32,
                            std::string & error) {
    is_i32 = false;
    f32_out.clear();
    i32_out.clear();
    const LayoutEntry * e = find_layout(wire_type);
    if (!e) {
        error = "unsupported GGUF tensor wire type " + std::to_string(wire_type) + " (" + wire_tensor_type_name(wire_type) +
                "; missing op: dequantizer for wire type " + std::to_string(wire_type) + ")";
        return false;
    }
    if (elems % e->elems_per_block != 0) {
        error = "element count " + std::to_string(elems) + " not divisible by block size " +
                std::to_string(e->elems_per_block) + " (wire type " + std::to_string(wire_type) + " " + e->name + ")";
        return false;
    }
    uint64_t expect = 0;
    if (!wire_tensor_expected_bytes(wire_type, elems, expect)) {
        error = "payload size overflow (wire type " + std::to_string(wire_type) + " " + e->name + ")";
        return false;
    }
    if (nbytes != expect) {
        error = "payload size mismatch (wire type " + std::to_string(wire_type) + " " + e->name + " expects " +
                std::to_string(expect) + " bytes for " + std::to_string(elems) + " elements, file carries " +
                std::to_string(nbytes) + ")";
        return false;
    }
    if (elems > 0 && bytes == nullptr) {
        error = "null payload for non-empty wire tensor (wire type " + std::to_string(wire_type) + " " + e->name + ")";
        return false;
    }

    if (wire_type == 26) { // I32 keeps its integer type
        is_i32 = true;
        i32_out.resize(static_cast<size_t>(elems));
        if (elems > 0) std::memcpy(i32_out.data(), bytes, static_cast<size_t>(nbytes));
        return true;
    }

    f32_out.resize(static_cast<size_t>(elems));
    float * out = f32_out.data();
    switch (wire_type) {
        case 0: // F32
            if (elems > 0) std::memcpy(out, bytes, static_cast<size_t>(nbytes));
            return true;
        case 1: // F16
            for (uint64_t i = 0; i < elems; ++i) out[i] = fp16_to_f32(rd_u16le(bytes + i * 2));
            return true;
        case 30: // BF16
            for (uint64_t i = 0; i < elems; ++i) {
                const uint32_t bits = static_cast<uint32_t>(rd_u16le(bytes + i * 2)) << 16;
                std::memcpy(&out[i], &bits, sizeof(float));
            }
            return true;
        case 24: // I8 decoded as float values (executor inputs are F32)
            for (uint64_t i = 0; i < elems; ++i) out[i] = static_cast<float>(static_cast<int8_t>(bytes[i]));
            return true;
        case 25: // I16
            for (uint64_t i = 0; i < elems; ++i) out[i] = static_cast<float>(static_cast<int16_t>(rd_u16le(bytes + i * 2)));
            return true;
        case 27: // I64 (values beyond float precision round as in any float cast)
            for (uint64_t i = 0; i < elems; ++i) {
                uint64_t u = 0;
                std::memcpy(&u, bytes + i * 8, sizeof(u));
                out[i] = static_cast<float>(static_cast<int64_t>(u));
            }
            return true;
        case 28: // F64
            for (uint64_t i = 0; i < elems; ++i) {
                double d = 0.0;
                std::memcpy(&d, bytes + i * 8, sizeof(double));
                out[i] = static_cast<float>(d);
            }
            return true;
        case 43: // F8_E4M3
            for (uint64_t i = 0; i < elems; ++i) out[i] = f8_e4m3_to_f32(bytes[i]);
            return true;
        default:
            break;
    }

    // Block-kernel types.
    const uint64_t blocks = elems / e->elems_per_block;
    for (uint64_t blk = 0; blk < blocks; ++blk) {
        e->kernel(bytes + blk * e->bytes_per_block, out + blk * e->elems_per_block);
    }
    return true;
}

} // namespace quant
