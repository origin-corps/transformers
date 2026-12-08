// bitsandbytes 4-bit adapter — clean-room implementation (see header/README).
// NF4 codebook: the public NF4 definition (QLoRA) — 16 quantile-normalized
// levels of a standard normal, scaled to [-1, 1]. No .ref checkout in this
// workspace carries the table (searched .ref/transformers, .ref/mlx-lm,
// .ref/exllamav3, .ref/llama.cpp for the constants and for "nf4"), so the
// table is reproduced here from the public NF4 definition and a
// checkpoint-provided quant_map always overrides it. FP4 built-in: FP4
// e2m1 magnitudes [0, .5, 1, 1.5, 2, 3, 4, 6] with the code MSB as sign.
// Nibble order (even flat index in the high nibble) is the canonical
// bitsandbytes packing; it is assumption-tagged in the README because no
// .ref source spells it out — the checkpoint quant_map/absmax pairing does
// not disambiguate it, so a flipped-nibble checkpoint would dequantize to a
// permuted-code matrix and must be caught by downstream quality checks.
#include "quant_format_adapters/hf_quant_adapters.h"

namespace quant_format_adapters {
namespace {

const std::vector<float>& nf4_table() {
    static const std::vector<float> table = {
        -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
        -0.28444138145358365f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
        0.07958029955625534f, 0.16093020141124725f, 0.2461123017578125f, 0.33791524171829224f,
        0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f};
    return table;
}

const std::vector<float>& fp4_table() {
    static const std::vector<float> table = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    return table;
}

} // namespace

const std::vector<float>& bnb_nf4_codebook() { return nf4_table(); }
const std::vector<float>& bnb_fp4_codebook() { return fp4_table(); }

bool dequant_bnb_4bit(const BnbInput& in, std::vector<float>& out, std::string& error) {
    out.clear();
    if (in.rows == 0 || in.cols == 0 || in.blocksize <= 0) {
        error = "bnb adapter: rows/cols/blocksize must be positive";
        return false;
    }
    const uint64_t n = in.rows * in.cols;
    const uint64_t packed_needed = (n + 1) / 2;
    if (in.packed.size() < packed_needed) {
        error = "bnb adapter: packed tensor too small for rows*cols 4-bit codes";
        return false;
    }
    const std::vector<float>& map =
        in.quant_map.empty() ? (in.nf4 ? nf4_table() : fp4_table()) : in.quant_map;
    if (map.size() != 16) {
        error = "bnb adapter: quant_map must hold exactly 16 entries";
        return false;
    }
    const uint64_t blocks = (n + static_cast<uint64_t>(in.blocksize) - 1) /
                            static_cast<uint64_t>(in.blocksize);

    std::vector<float> absmax;
    const std::vector<float>* absmax_ptr = &in.absmax;
    if (in.double_quant) {
        if (in.absmax_codes.size() != blocks) {
            error = "bnb adapter: double-quant absmax codes must cover every primary block";
            return false;
        }
        if (in.nested_quant_map.size() < 256 || in.nested_blocksize <= 0) {
            error = "bnb adapter: double quant requires a 256-entry nested quant map";
            return false;
        }
        const uint64_t nested_blocks =
            (blocks + static_cast<uint64_t>(in.nested_blocksize) - 1) /
            static_cast<uint64_t>(in.nested_blocksize);
        if (in.nested_absmax.size() != nested_blocks ||
            in.nested_absmax_offset.size() != nested_blocks) {
            error = "bnb adapter: nested absmax/offset counts disagree with the block count";
            return false;
        }
        absmax.resize(static_cast<size_t>(blocks));
        for (uint64_t j = 0; j < blocks; ++j) {
            const uint64_t nb = j / static_cast<uint64_t>(in.nested_blocksize);
            absmax[static_cast<size_t>(j)] =
                in.nested_quant_map[in.absmax_codes[static_cast<size_t>(j)]] *
                    in.nested_absmax[static_cast<size_t>(nb)] +
                in.nested_absmax_offset[static_cast<size_t>(nb)];
        }
        absmax_ptr = &absmax;
    } else if (in.absmax.size() != blocks) {
        error = "bnb adapter: absmax count must be ceil(rows*cols/blocksize)";
        return false;
    }

    out.resize(static_cast<size_t>(n));
    const uint64_t bs = static_cast<uint64_t>(in.blocksize);
    for (uint64_t idx = 0; idx < n; ++idx) {
        const uint8_t byte = in.packed[static_cast<size_t>(idx / 2)];
        const uint32_t code = (idx % 2 == 0) ? (byte >> 4) : (byte & 0x0F);
        out[static_cast<size_t>(idx)] =
            map[code] * (*absmax_ptr)[static_cast<size_t>(idx / bs)];
    }
    return true;
}

bool dequant_bnb_8bit(const Bnb8Input& in, std::vector<float>& out, std::string& error) {
    out.clear();
    if (in.rows == 0 || in.cols == 0) {
        error = "bnb 8bit adapter: rows/cols must be positive";
        return false;
    }
    if (in.codes.size() != in.rows * in.cols) {
        error = "bnb 8bit adapter: codes must hold rows*cols int8 values";
        return false;
    }
    if (in.row_scales.size() != in.rows) {
        error = "bnb 8bit adapter: row_scales must hold one absmax per row";
        return false;
    }
    out.resize(static_cast<size_t>(in.rows * in.cols));
    for (uint64_t r = 0; r < in.rows; ++r) {
        const double scale = static_cast<double>(in.row_scales[static_cast<size_t>(r)]);
        for (uint64_t c = 0; c < in.cols; ++c) {
            const size_t idx = static_cast<size_t>(r * in.cols + c);
            out[idx] = static_cast<float>(static_cast<double>(in.codes[idx]) * scale / 127.0);
        }
    }
    return true;
}

} // namespace quant_format_adapters
