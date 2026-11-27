#include "quant/ste_quantizer.h"
#include "quant/types.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace quant {

STEQuantizer::STEQuantizer(Format target_format) : target_format_(target_format) {}

void STEQuantizer::set_target_format(Format fmt) {
    target_format_ = fmt;
}

Format STEQuantizer::target_format() const {
    return target_format_;
}

Tensor STEQuantizer::forward(const Tensor& fp32_weight) {
    // Real STE: quantize → dequantize → return
    // Forward pass sees quantization noise
    // Backward (STE): gradient flows through unchanged
    int64_t n = fp32_weight.numel();
    const float* src = (const float*)fp32_weight.data();
    Tensor result(Shape{n}, DType::F32);
    float* rd = (float*)result.data();

    switch (target_format_) {
        case Format::Q_1: {
            std::vector<uint8_t> packed((n + 7) / 8);
            float scale;
            quantize_Q1(src, packed.data(), &scale, n);
            for (int64_t i = 0; i < n; i++) {
                int v = (packed[(size_t)i / 8] >> (i % 8)) & 1;
                rd[i] = (float)(v == 0 ? -1 : 1) * scale;
            }
            break;
        }
        case Format::Q_2: {
            std::vector<uint8_t> packed((n + 3) / 4);
            float scale;
            quantize_quant(src, packed.data(), &scale, n);
            for (int64_t i = 0; i < n; i++) {
                int v = (packed[(size_t)i / 4] >> (2 * (i % 4))) & 3;
                rd[i] = (float)(v == 1 ? 1 : v == 2 ? -1 : 0) * scale;
            }
            break;
        }
        case Format::Q_3: {
            CodebookQ3 cb3;
            cb3.train(src, (size_t)n);
            for (int64_t i = 0; i < n; i++)
                rd[i] = cb3.dequantize(cb3.quantize(src[i]));
            break;
        }
        case Format::Q_8: {
            CodebookQ8 cb8;
            cb8.train(src, (size_t)n);
            for (int64_t i = 0; i < n; i++)
                rd[i] = cb8.dequantize(cb8.quantize(src[i]));
            break;
        }
        case Format::Q_4: {
            CodebookQ4 cb4;
            cb4.train(src, (size_t)n);
            for (int64_t i = 0; i < n; i++)
                rd[i] = cb4.dequantize(cb4.quantize(src[i]));
            break;
        }
        case Format::Q_6: {
            CodebookQ6 cb6;
            cb6.train(src, (size_t)n);
            for (int64_t i = 0; i < n; i++)
                rd[i] = cb6.dequantize(cb6.quantize(src[i]));
            break;
        }
        case Format::Q_12: {
            CodebookQ12 cb12;
            cb12.train(src, (size_t)n);
            for (int64_t i = 0; i < n; i++)
                rd[i] = cb12.dequantize(cb12.quantize(src[i]));
            break;
        }
        case Format::Q_16: {
            // Explicit high-precision passthrough (never falls to default).
            std::memcpy(rd, src, (size_t)n * sizeof(float));
            break;
        }
        case Format::Q_24: {
            // Undecided high-BPW passthrough (explicit, not silent default).
            std::memcpy(rd, src, (size_t)n * sizeof(float));
            break;
        }
        case Format::Q_32: {
            std::memcpy(rd, src, (size_t)n * sizeof(float));
            break;
        }
        default: {
            // ONLY Q32 (+ undecided high-BPW) may memcpy silently above.
            // K/GRP/half/MX aliases have no STE kernel: log + passthrough.
            std::fprintf(stderr,
                "[STEQuantizer::forward] unhandled format %s (%d) "
                "[k=%d grp=%d half=%d mx=%d]; passthrough memcpy\n",
                format_name(target_format_), (int)target_format_,
                (int)format_is_k(target_format_), (int)format_is_grp(target_format_),
                (int)format_is_half(target_format_), (int)format_is_mx(target_format_));
            std::memcpy(rd, src, (size_t)n * sizeof(float));
            break;
        }
    }
    return result;
}

float STEQuantizer::find_scale(const float* data, int64_t n) {
    float max_abs = 0;
    for (int64_t i = 0; i < n; i++) {
        float a = std::fabs(data[i]);
        if (a > max_abs) max_abs = a;
    }
    return max_abs > 1e-10f ? max_abs : 1.0f;
}

Tensor STEQuantizer::quantize_with_codebook(const Tensor& fp32_weight, CodebookQ8& codebook) {
    int64_t n = fp32_weight.numel();
    const float* src = (const float*)fp32_weight.data();

    // Unconditional per-tensor train (no needs_train heuristic).
    codebook.train(src, (size_t)n);

    Tensor quantized(Shape{n}, DType::U8);
    uint8_t* dst = (uint8_t*)quantized.data();

    for (int64_t i = 0; i < n; i++) {
        dst[i] = (uint8_t)codebook.quantize(src[i]);
    }

    // Dequantize back to fp32 for STE (differentiable approximation)
    Tensor result(Shape{n}, DType::F32);
    float* rd = (float*)result.data();
    for (int64_t i = 0; i < n; i++) {
        rd[i] = codebook.dequantize(dst[i]);
    }

    return result;
}

Tensor STEQuantizer::quantize_with_codebook(const Tensor& fp32_weight, CodebookQ4& codebook) {
    int64_t n = fp32_weight.numel();
    const float* src = (const float*)fp32_weight.data();

    // Unconditional per-tensor train (no needs_train heuristic).
    codebook.train(src, (size_t)n);

    int packed_bytes = (int)((n + 1) / 2);
    Tensor quantized(Shape{packed_bytes}, DType::U4);
    uint8_t* dst = (uint8_t*)quantized.data();
    std::memset(dst, 0, (size_t)packed_bytes);

    for (int64_t i = 0; i < n; i++) {
        uint8_t idx = (uint8_t)codebook.quantize(src[i]);
        if (i % 2 == 0) {
            dst[i / 2] = (dst[i / 2] & 0xF0) | (idx & 0x0F);
        } else {
            dst[i / 2] = (dst[i / 2] & 0x0F) | ((idx & 0x0F) << 4);
        }
    }

    Tensor result(Shape{n}, DType::F32);
    float* rd = (float*)result.data();
    for (int64_t i = 0; i < n; i++) {
        uint8_t idx;
        if (i % 2 == 0) idx = dst[i / 2] & 0x0F;
        else idx = (dst[i / 2] >> 4) & 0x0F;
        rd[i] = codebook.dequantize(idx);
    }

    return result;
}

Tensor STEQuantizer::forward_mixed(const Tensor& weights, const std::vector<Format>& per_block_formats, int block_size) {
    int64_t n = weights.numel();
    const float* src = (const float*)weights.data();
    Tensor result(Shape{n}, DType::F32);
    float* rd = (float*)result.data();

    int64_t num_blocks = (int64_t)per_block_formats.size();

    for (int64_t b = 0; b < num_blocks; b++) {
        int64_t block_start = b * block_size;
        int64_t block_end = std::min(block_start + block_size, n);
        int64_t block_n = block_end - block_start;
        if (block_n <= 0) break;

        Format fmt = per_block_formats[(size_t)b];

        switch (fmt) {
        case Format::Q_2: {
                std::vector<uint8_t> packed((block_n + 3) / 4);
                float scale;
                quantize_quant(src + block_start, packed.data(), &scale, block_n);
                for (int64_t i = 0; i < block_n; i++) {
                    int v = (packed[(size_t)i / 4] >> (2 * (i % 4))) & 3;
                    rd[block_start + i] = (float)(v == 1 ? 1 : v == 2 ? -1 : 0) * scale;
                }
                break;
            }
            case Format::Q_1: {
                std::vector<uint8_t> packed((block_n + 7) / 8);
                float scale;
                quantize_Q1(src + block_start, packed.data(), &scale, block_n);
                for (int64_t i = 0; i < block_n; i++) {
                    int v = (packed[(size_t)i / 8] >> (i % 8)) & 1;
                    rd[block_start + i] = (float)(v == 0 ? -1 : 1) * scale;
                }
                break;
            }
            case Format::Q_3: {
                CodebookQ3 cb;
                cb.train(src + block_start, (size_t)block_n);
                for (int64_t i = 0; i < block_n; i++)
                    rd[block_start + i] = cb.dequantize(cb.quantize(src[block_start + i]));
                break;
            }
            case Format::Q_8: {
                CodebookQ8 cb;
                cb.train(src + block_start, (size_t)block_n);
                for (int64_t i = 0; i < block_n; i++)
                    rd[block_start + i] = cb.dequantize(cb.quantize(src[block_start + i]));
                break;
            }
            case Format::Q_4: {
                CodebookQ4 cb;
                cb.train(src + block_start, (size_t)block_n);
                for (int64_t i = 0; i < block_n; i++)
                    rd[block_start + i] = cb.dequantize(cb.quantize(src[block_start + i]));
                break;
            }
            case Format::Q_6: {
                CodebookQ6 cb;
                cb.train(src + block_start, (size_t)block_n);
                for (int64_t i = 0; i < block_n; i++)
                    rd[block_start + i] = cb.dequantize(cb.quantize(src[block_start + i]));
                break;
            }
            case Format::Q_12: {
                CodebookQ12 cb;
                cb.train(src + block_start, (size_t)block_n);
                for (int64_t i = 0; i < block_n; i++)
                    rd[block_start + i] = cb.dequantize(cb.quantize(src[block_start + i]));
                break;
            }
            case Format::Q_16: {
                // Explicit high-precision passthrough (never falls to default).
                std::memcpy(rd + block_start, src + block_start, (size_t)block_n * sizeof(float));
                break;
            }
            case Format::Q_24: {
                // Undecided high-BPW passthrough (explicit, not silent default).
                std::memcpy(rd + block_start, src + block_start, (size_t)block_n * sizeof(float));
                break;
            }
            case Format::Q_32: {
                std::memcpy(rd + block_start, src + block_start, (size_t)block_n * sizeof(float));
                break;
            }
            default: {
                // ONLY Q32 (+ undecided high-BPW) may memcpy silently above.
                // K/GRP/half/MX aliases have no per-block STE kernel: log + passthrough.
                std::fprintf(stderr,
                    "[STEQuantizer::forward_mixed] unhandled format %s (%d) "
                    "[k=%d grp=%d half=%d mx=%d]; passthrough memcpy\n",
                    format_name(fmt), (int)fmt,
                    (int)format_is_k(fmt), (int)format_is_grp(fmt),
                    (int)format_is_half(fmt), (int)format_is_mx(fmt));
                std::memcpy(rd + block_start, src + block_start, (size_t)block_n * sizeof(float));
                break;
            }
        }
    }
    return result;
}

void STEQuantizer::quantize_quant(const float* src, uint8_t* dst, float* scale, int64_t n) {
    float s = find_scale(src, n);
    float threshold = s * 0.5f;
    *scale = s;

    int packed_size = (int)((n + 3) / 4);
    std::memset(dst, 0, (size_t)packed_size);

    for (int64_t i = 0; i < n; i++) {
        uint8_t val;
        if (src[i] > threshold) {
            val = 1;
        } else if (src[i] < -threshold) {
            val = 2; // -1 mapped to 2 in 2-bit encoding
        } else {
            val = 0;
        }
        dst[i / 4] |= (val & 0x03) << (2 * (i % 4));
    }
}

void STEQuantizer::quantize_Q1(const float* src, uint8_t* dst, float* scale, int64_t n) {
    float s = find_scale(src, n);
    *scale = s;

    int packed_size = (int)((n + 7) / 8);
    std::memset(dst, 0, (size_t)packed_size);

    for (int64_t i = 0; i < n; i++) {
        if (src[i] > 0) {
            dst[i / 8] |= (1 << (i % 8));
        }
    }
}

int STEQuantizer::bits_for_format(Format f) const {
    // L3: the base codec's level count comes from the SINGLE ladder truth in
    // quant/types.h. This used to be a hand-maintained 70-line duplicate that
    // had drifted from the ladder and silently returned 8 for any unknown id;
    // a retired / unknown format now yields 0 and the callers fail loud.
    return quant::format_base_bits(f);
}

Tensor STEQuantizer::fake_quantize_qat(const Tensor& fp32_weight, float scale_override) {
    int bits = bits_for_format(target_format_);
    QUANT_CHECK(bits > 0, "STEQuantizer::fake_quantize_qat: format has no base bit width (retired id?)");
    int qmin, qmax;
    qat::get_qrange_bits(bits, true, false, qmin, qmax);
    float scale = scale_override;
    if (scale <= 1e-8f) {
        int64_t n = fp32_weight.numel();
        const float* d = fp32_weight.data<float>();
        float mx = 0;
        for (int64_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(d[i]));
        if (mx < 1e-8f) mx = 1.0f;
        scale = mx / (float)qmax;
    }
    // STE node: forward = round/clamp, backward = identity
    return qat::fake_quantize(fp32_weight, scale, qmin, qmax);
}

Tensor STEQuantizer::lsq_quantize(const Tensor& fp32_weight, Tensor& scale_param) {
    int bits = bits_for_format(target_format_);
    QUANT_CHECK(bits > 0, "STEQuantizer::lsq_quantize: format has no base bit width (retired id?)");
    int qmin, qmax;
    qat::get_qrange_bits(bits, true, false, qmin, qmax);
    return qat::lsq_fake_quantize(fp32_weight, scale_param, qmin, qmax);
}

Tensor STEQuantizer::fake_quantize_with_observer(const Tensor& fp32_weight, qat::Observer& obs, int bits) {
    int b = bits > 0 ? bits : bits_for_format(target_format_);
    QUANT_CHECK(b > 0, "STEQuantizer::fake_quantize_with_observer: format has no base bit width (retired id?)");
    return qat::fake_quantize_with_observer(fp32_weight, obs, b, true);
}

} // namespace quant
