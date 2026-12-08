// GPTQ checkpoint adapter — clean-room implementation (see header/README).
// Packing semantics cross-checked against the pinned llama.cpp conversion
// reference (.ref/llama.cpp/conversion/base.py:426-466: sequential LSB-first
// shifts for bits 2/4/8, qzeros += 1 for checkpoint_format "gptq", g_idx
// group lookup, final transpose to [out, in]). Bits=3 uses the same
// LSB-first bitstream extended across word boundaries.
#include "quant_format_adapters/hf_quant_adapters.h"

namespace quant_format_adapters {
namespace {

// Value `index` of the LSB-first bitstream formed by one packed row of
// `words_per_row` consecutive words (row_stride apart starts). Values may
// cross a word boundary (bits=3).
inline uint32_t read_packed(const uint32_t* row_words, uint64_t index, int bits) {
    const uint64_t bitpos = index * static_cast<uint64_t>(bits);
    const uint64_t word = bitpos / 32;
    const uint32_t shift = static_cast<uint32_t>(bitpos % 32);
    uint64_t value = row_words[word];
    if (shift + static_cast<uint32_t>(bits) > 32) {
        value |= static_cast<uint64_t>(row_words[word + 1]) << 32;
    }
    const uint32_t mask = (1u << bits) - 1u;
    return static_cast<uint32_t>((value >> shift) & mask);
}

} // namespace

bool dequant_gptq(const GptqInput& in, std::vector<float>& out, std::string& error) {
    out.clear();
    if (in.bits != 2 && in.bits != 3 && in.bits != 4 && in.bits != 8) {
        error = "gptq adapter: bits must be 2, 3, 4 or 8";
        return false;
    }
    if (in.in_features == 0 || in.out_features == 0) {
        error = "gptq adapter: in/out features must be non-zero";
        return false;
    }
    if (in.qweight.shape.size() != 2) {
        error = "gptq adapter: qweight must be a 2-D [in_words, out] tensor";
        return false;
    }
    const uint64_t words_per_col = (in.in_features * static_cast<uint64_t>(in.bits) + 31) / 32;
    if (in.qweight.shape[0] != words_per_col || in.qweight.shape[1] != in.out_features ||
        in.qweight.words.size() != words_per_col * in.out_features) {
        error = "gptq adapter: qweight shape disagrees with in/out features and bits";
        return false;
    }
    if (in.scale_groups == 0 || in.scales.size() != in.scale_groups * in.out_features) {
        error = "gptq adapter: scales must hold [groups, out] values";
        return false;
    }
    if (in.group_size == -1 && in.scale_groups != 1) {
        error = "gptq adapter: group_size -1 (per-channel) requires exactly one scale group";
        return false;
    }
    if (in.has_g_idx && in.g_idx.size() != in.in_features) {
        error = "gptq adapter: g_idx must hold one group index per input feature";
        return false;
    }
    const uint64_t groups = in.scale_groups;
    const uint64_t zero_words = (in.out_features * static_cast<uint64_t>(in.bits) + 31) / 32;
    if (in.has_qzeros) {
        if (in.qzeros.shape.size() != 2 || in.qzeros.shape[0] != groups ||
            in.qzeros.shape[1] != zero_words ||
            in.qzeros.words.size() != groups * zero_words) {
            error = "gptq adapter: qzeros shape disagrees with groups/out/bits";
            return false;
        }
    } else if (!in.sym) {
        error = "gptq adapter: qzeros tensor is absent but the checkpoint is not symmetric "
                "(sym=false); refusing to invent a zero point";
        return false;
    }

    const float fixed_zero = static_cast<float>(1u << (in.bits - 1));
    out.assign(static_cast<size_t>(in.out_features * in.in_features), 0.0f);
    const uint32_t* qw = in.qweight.words.data();
    // Decode the [groups, out] zero matrix once (it does not depend on i).
    std::vector<float> zeros;
    if (in.has_qzeros) {
        zeros.assign(static_cast<size_t>(groups * in.out_features), fixed_zero);
        for (uint64_t g = 0; g < groups; ++g) {
            const uint32_t* zrow = in.qzeros.words.data() + g * zero_words;
            for (uint64_t o = 0; o < in.out_features; ++o) {
                float z = static_cast<float>(read_packed(zrow, o, in.bits));
                if (in.zeros_plus_one) z += 1.0f;
                zeros[static_cast<size_t>(g * in.out_features + o)] = z;
            }
        }
    }

    for (uint64_t i = 0; i < in.in_features; ++i) {
        uint64_t group = 0;
        if (in.has_g_idx) {
            const int64_t g = in.g_idx[static_cast<size_t>(i)];
            if (g < 0 || static_cast<uint64_t>(g) >= groups) {
                error = "gptq adapter: g_idx entry out of range for the scale groups";
                out.clear();
                return false;
            }
            group = static_cast<uint64_t>(g);
        } else if (in.group_size > 0) {
            group = i / static_cast<uint64_t>(in.group_size);
            if (group >= groups) {
                error = "gptq adapter: input feature maps past the last scale group";
                out.clear();
                return false;
            }
        }
        const float* scale_row = in.scales.data() + group * in.out_features;
        const float* zero_row =
            zeros.empty() ? nullptr : zeros.data() + group * in.out_features;
        // Column o values sit one per word-row slice: word-row for input i
        // is (i*bits)/32 rows down, column o across.
        const uint64_t bitpos = i * static_cast<uint64_t>(in.bits);
        const uint64_t wrow = bitpos / 32;
        const uint32_t shift = static_cast<uint32_t>(bitpos % 32);
        const bool crosses = shift + static_cast<uint32_t>(in.bits) > 32;
        for (uint64_t o = 0; o < in.out_features; ++o) {
            uint64_t packed = qw[wrow * in.out_features + o];
            if (crosses) {
                packed |= static_cast<uint64_t>(qw[(wrow + 1) * in.out_features + o]) << 32;
            }
            const uint32_t code =
                static_cast<uint32_t>((packed >> shift) & ((1u << in.bits) - 1u));
            const float zero = zero_row != nullptr ? zero_row[static_cast<size_t>(o)] : fixed_zero;
            out[static_cast<size_t>(o * in.in_features + i)] =
                (static_cast<float>(code) - zero) * scale_row[static_cast<size_t>(o)];
        }
    }
    return true;
}

} // namespace quant_format_adapters
