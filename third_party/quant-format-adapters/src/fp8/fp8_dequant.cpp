// FP8 safetensors adapter — clean-room implementation (see header/README).
// E4M3FN follows the torch float8_e4m3fn definition used by HF FP8
// checkpoints (no infinity; S.1111.111 is NaN; max 448). E5M2 follows the
// IEEE-like float8_e5m2 definition (Inf/NaN encodings exist). Scale pairing
// semantics (scalar / per-row [out,1..] / 2-D block grid, sidecar names
// ".weight_scale", ".weight_scale_inv") cross-checked against the pinned
// llama.cpp conversion reference (.ref/llama.cpp/conversion/base.py:502-569).
#include "quant_format_adapters/hf_quant_adapters.h"

#include <cmath>

namespace quant_format_adapters {

float fp8_e4m3fn_to_float(uint8_t x) {
    const int sign = (x >> 7) & 1;
    const int exp = (x >> 3) & 0xF;
    const int mant = x & 0x7;
    float value = 0.0f;
    if (exp == 0) {
        value = std::ldexp(static_cast<float>(mant) / 8.0f, -6);
    } else if (exp == 15 && mant == 7) {
        value = std::nanf("");
    } else {
        value = std::ldexp(static_cast<float>(mant | 0x8) / 8.0f, exp - 7);
    }
    return sign != 0 ? -value : value;
}

float fp8_e5m2_to_float(uint8_t x) {
    const int sign = (x >> 7) & 1;
    const int exp = (x >> 2) & 0x1F;
    const int mant = x & 0x3;
    float value = 0.0f;
    if (exp == 0) {
        value = std::ldexp(static_cast<float>(mant) / 4.0f, -14);
    } else if (exp == 31) {
        value = mant != 0 ? std::nanf("") : INFINITY;
    } else {
        value = std::ldexp(static_cast<float>(mant | 0x4) / 4.0f, exp - 15);
    }
    return sign != 0 ? -value : value;
}

bool dequant_fp8(const std::vector<uint8_t>& codes, uint64_t rows, uint64_t cols, bool use_e4m3,
                 Fp8ScaleMode mode, const std::vector<float>& scales, uint64_t block_rows,
                 uint64_t block_cols, std::vector<float>& out, std::string& error) {
    out.clear();
    if (rows == 0 || cols == 0 || codes.size() != rows * cols) {
        error = "fp8 adapter: codes must hold exactly rows*cols bytes";
        return false;
    }
    uint64_t grid_rows = 1;
    uint64_t grid_cols = 1;
    switch (mode) {
        case Fp8ScaleMode::None:
            break;
        case Fp8ScaleMode::Scalar:
            if (scales.size() != 1) {
                error = "fp8 adapter: scalar mode requires exactly one scale";
                return false;
            }
            break;
        case Fp8ScaleMode::PerRow:
            if (scales.size() != rows) {
                error = "fp8 adapter: per-row mode requires one scale per row";
                return false;
            }
            break;
        case Fp8ScaleMode::Block2D:
            if (block_rows == 0 || block_cols == 0) {
                error = "fp8 adapter: block mode requires positive block dimensions";
                return false;
            }
            grid_rows = (rows + block_rows - 1) / block_rows;
            grid_cols = (cols + block_cols - 1) / block_cols;
            if (scales.size() != grid_rows * grid_cols) {
                error = "fp8 adapter: block scale grid size disagrees with the block dimensions";
                return false;
            }
            break;
        case Fp8ScaleMode::FlatBlock:
            if (block_rows == 0) {
                error = "fp8 adapter: flat-block mode requires a positive block length";
                return false;
            }
            if (scales.size() != (rows * cols + block_rows - 1) / block_rows) {
                error = "fp8 adapter: flat-block scale count disagrees with the block length";
                return false;
            }
            break;
    }

    out.resize(codes.size());
    for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t c = 0; c < cols; ++c) {
            const uint64_t idx = r * cols + c;
            float scale = 1.0f;
            switch (mode) {
                case Fp8ScaleMode::None: break;
                case Fp8ScaleMode::Scalar: scale = scales[0]; break;
                case Fp8ScaleMode::PerRow: scale = scales[static_cast<size_t>(r)]; break;
                case Fp8ScaleMode::Block2D:
                    scale = scales[static_cast<size_t>((r / block_rows) * grid_cols +
                                                       (c / block_cols))];
                    break;
                case Fp8ScaleMode::FlatBlock:
                    scale = scales[static_cast<size_t>(idx / block_rows)];
                    break;
            }
            const float decoded = use_e4m3 ? fp8_e4m3fn_to_float(codes[static_cast<size_t>(idx)])
                                           : fp8_e5m2_to_float(codes[static_cast<size_t>(idx)]);
            out[static_cast<size_t>(idx)] = decoded * scale;
        }
    }
    return true;
}

} // namespace quant_format_adapters
