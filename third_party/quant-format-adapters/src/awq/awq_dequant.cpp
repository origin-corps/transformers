// AWQ checkpoint adapter ("gemm" version) — clean-room implementation.
// Packing semantics cross-checked against the pinned mlx-lm reference
// (.ref/mlx-lm/mlx_lm/utils.py:108-186: qweight [in, out/pack], interleaved
// unpack shifts [0,4,1,5,2,6,3,7]*bits for 4-bit, qzeros unpacked the same
// way, symmetric fallback zero 2^(bits-1), dequant (q-zero)*scale then
// transpose to [out, in]). The interleave order generalizes to other pack
// factors as interleave(first half, second half); that generalization for
// bits 2/3 is assumption-tagged in the README (the reference only accepts
// 4-bit). The "gemv" packing (dequant_awq_gemv below) follows AutoAWQ
// WQLinear_GEMV.from_linear: row-wise identity packing, 4-bit only upstream.
#include "quant_format_adapters/hf_quant_adapters.h"

namespace quant_format_adapters {
namespace {

// Bit slot holding output element `elem` of one packed word. The reference
// unpack extracts flat position k at shift O[k]*bits with
// O = [0,4,1,5,2,6,3,7] at 4-bit (interleave first/second halves), so
// element e lives at slot O[e]: even e -> e/2, odd e -> half + e/2.
inline uint32_t slot_of_element(uint32_t elem, uint32_t pack) {
    const uint32_t half = (pack + 1) / 2;
    return (elem % 2 == 0) ? (elem / 2) : (half + elem / 2);
}

} // namespace

bool dequant_awq(const AwqInput& in, std::vector<float>& out, std::string& error) {
    out.clear();
    if (in.bits != 2 && in.bits != 3 && in.bits != 4) {
        error = "awq adapter: bits must be 2, 3 or 4";
        return false;
    }
    const uint32_t pack = 32u / static_cast<uint32_t>(in.bits);
    if (in.in_features == 0 || in.out_features == 0 || in.out_features % pack != 0) {
        error = "awq adapter: out_features must be a non-zero multiple of the pack factor";
        return false;
    }
    const uint64_t packed_out = in.out_features / pack;
    if (in.qweight.shape.size() != 2 || in.qweight.shape[0] != in.in_features ||
        in.qweight.shape[1] != packed_out ||
        in.qweight.words.size() != in.in_features * packed_out) {
        error = "awq adapter: qweight shape must be [in, out/pack]";
        return false;
    }
    if (in.scale_groups == 0 || in.scales.size() != in.scale_groups * in.out_features) {
        error = "awq adapter: scales must hold [groups, out] values";
        return false;
    }
    if (in.has_qzeros &&
        (in.qzeros.shape.size() != 2 || in.qzeros.shape[0] != in.scale_groups ||
         in.qzeros.shape[1] != packed_out ||
         in.qzeros.words.size() != in.scale_groups * packed_out)) {
        error = "awq adapter: qzeros shape must be [groups, out/pack]";
        return false;
    }

    const uint32_t mask = (1u << in.bits) - 1u;
    const float fixed_zero = static_cast<float>(1u << (in.bits - 1));
    out.assign(static_cast<size_t>(in.out_features * in.in_features), 0.0f);
    // Decode the [groups, out] zero matrix once (independent of input row).
    std::vector<float> zeros;
    if (in.has_qzeros) {
        zeros.assign(static_cast<size_t>(in.scale_groups * in.out_features), fixed_zero);
        for (uint64_t g = 0; g < in.scale_groups; ++g) {
            for (uint64_t o = 0; o < in.out_features; ++o) {
                const uint32_t elem = static_cast<uint32_t>(o % pack);
                const uint32_t shift = slot_of_element(elem, pack) *
                                         static_cast<uint32_t>(in.bits);
                const uint32_t word_col = static_cast<uint32_t>(o / pack);
                zeros[static_cast<size_t>(g * in.out_features + o)] = static_cast<float>(
                    (in.qzeros.words[static_cast<size_t>(g * packed_out + word_col)] >> shift) &
                    mask);
            }
        }
    }

    // Output channel o lives in word column o/pack at bit slot
    // slot_of_element(o%pack, pack) (see helper above).

    for (uint64_t i = 0; i < in.in_features; ++i) {
        uint64_t group = 0;
        if (in.group_size > 0) {
            group = i / static_cast<uint64_t>(in.group_size);
        } else if (in.scale_groups == in.in_features) {
            group = i; // per-input-column groups (group_size -1)
        } else if (in.scale_groups != 1) {
            error = "awq adapter: group_size -1 requires one scale group or one per input";
            out.clear();
            return false;
        }
        if (group >= in.scale_groups) {
            error = "awq adapter: input feature maps past the last scale group";
            out.clear();
            return false;
        }
        const float* scale_row = in.scales.data() + group * in.out_features;
        const float* zero_row =
            zeros.empty() ? nullptr : zeros.data() + group * in.out_features;
        for (uint64_t o = 0; o < in.out_features; ++o) {
            const uint32_t elem = static_cast<uint32_t>(o % pack);
            const uint32_t shift = slot_of_element(elem, pack) * static_cast<uint32_t>(in.bits);
            const uint32_t word_col = static_cast<uint32_t>(o / pack);
            const uint32_t code =
                (in.qweight.words[static_cast<size_t>(i * packed_out + word_col)] >> shift) &
                mask;
            const float zero = zero_row != nullptr ? zero_row[static_cast<size_t>(o)] : fixed_zero;
            out[static_cast<size_t>(o * in.in_features + i)] =
                (static_cast<float>(code) - zero) * scale_row[static_cast<size_t>(o)];
        }
    }
    return true;
}

bool dequant_awq_gemv(const AwqGemvInput& in, std::vector<float>& out, std::string& error) {
    out.clear();
    if (in.bits != 2 && in.bits != 3 && in.bits != 4) {
        error = "awq gemv adapter: bits must be 2, 3 or 4";
        return false;
    }
    const uint32_t pack = 32u / static_cast<uint32_t>(in.bits);
    if (32u % static_cast<uint32_t>(in.bits) != 0u || in.in_features == 0 ||
        in.out_features == 0 || in.in_features % pack != 0) {
        error = "awq gemv adapter: in_features must be a non-zero multiple of the pack factor";
        return false;
    }
    const uint64_t in_words = in.in_features / pack;
    if (in.qweight.shape.size() != 2 || in.qweight.shape[0] != in.out_features ||
        in.qweight.shape[1] != in_words ||
        in.qweight.words.size() != in.out_features * in_words) {
        error = "awq gemv adapter: qweight shape must be [out, in/pack]";
        return false;
    }
    const uint64_t group_eff = in.group_size > 0
                                   ? static_cast<uint64_t>(in.group_size)
                                   : in.in_features;
    if (group_eff == 0 || in.in_features % group_eff != 0) {
        error = "awq gemv adapter: in_features must be a multiple of group_size";
        return false;
    }
    const uint64_t groups = in.in_features / group_eff;
    if (in.scales_width < groups || in.scales.size() != in.out_features * in.scales_width) {
        error = "awq gemv adapter: scales must hold [out, >= groups] values";
        return false;
    }
    uint64_t zeros_words = 0;
    if (in.has_qzeros) {
        if (in.qzeros.shape.size() != 2 || in.qzeros.shape[0] != in.out_features) {
            error = "awq gemv adapter: qzeros shape must be [out, zeros_words]";
            return false;
        }
        zeros_words = in.qzeros.shape[1];
        if (zeros_words < (groups + pack - 1) / pack ||
            in.qzeros.words.size() != in.out_features * zeros_words) {
            error = "awq gemv adapter: qzeros width must cover every group";
            return false;
        }
    }

    const uint32_t mask = (1u << in.bits) - 1u;
    const float fixed_zero = static_cast<float>(1u << (in.bits - 1));
    out.assign(static_cast<size_t>(in.out_features * in.in_features), 0.0f);
    for (uint64_t o = 0; o < in.out_features; ++o) {
        const uint32_t* qrow = in.qweight.words.data() + o * in_words;
        const float* srow = in.scales.data() + o * in.scales_width;
        const uint32_t* zrow =
            in.has_qzeros ? in.qzeros.words.data() + o * zeros_words : nullptr;
        for (uint64_t i = 0; i < in.in_features; ++i) {
            const uint64_t g = i / group_eff;
            const uint32_t code = (qrow[i / pack] >> ((i % pack) * static_cast<uint32_t>(in.bits))) & mask;
            float zero = fixed_zero;
            if (zrow != nullptr) {
                zero = static_cast<float>(
                    (zrow[g / pack] >> ((g % pack) * static_cast<uint32_t>(in.bits))) & mask);
            }
            out[static_cast<size_t>(o * in.in_features + i)] =
                (static_cast<float>(code) - zero) * srow[static_cast<size_t>(g)];
        }
    }
    return true;
}

bool dequant_awq_gemv_fast(const AwqGemvFastInput& in, std::vector<float>& out,
                           std::string& error) {
    out.clear();
    if (in.bits != 4) {
        error = "awq gemv_fast adapter: packing spec is 4-bit only";
        return false;
    }
    const uint64_t I = in.in_features;
    const uint64_t O = in.out_features;
    if (I == 0 || O == 0 || I % 64 != 0 || O % 4 != 0) {
        error = "awq gemv_fast adapter: in must be a multiple of 64, out a multiple of 4";
        return false;
    }
    if (in.qweight.size() != (O / 4) * I) {
        error = "awq gemv_fast adapter: qweight must hold [out/4, in] int16 words";
        return false;
    }
    const uint64_t group_eff = in.group_size > 0 ? static_cast<uint64_t>(in.group_size) : I;
    if (group_eff == 0 || I % group_eff != 0) {
        error = "awq gemv_fast adapter: in_features must be a multiple of group_size";
        return false;
    }
    const uint64_t groups = I / group_eff;
    if (in.scales_rows < groups || in.scales.size() != in.scales_rows * O) {
        error = "awq gemv_fast adapter: scales must hold [padded_groups, out] values";
        return false;
    }
    if (in.has_qzeros && in.qzeros.size() != in.scales_rows * O) {
        error = "awq gemv_fast adapter: qzeros must match the scales shape";
        return false;
    }

    out.assign(static_cast<size_t>(O * I), 0.0f);
    for (uint64_t o = 0; o < O; ++o) {
        const uint16_t* wrow = in.qweight.data() + (o / 4) * I;
        for (uint64_t i = 0; i < I; ++i) {
            // Forward-permute the original K position through pack_intweight
            // steps 1-2 (within-32 permutations A then B), then step 3's
            // row interleave gives the packed word index (kb*64 + kin).
            const uint64_t p = i % 32;
            const uint64_t a = p / 8;
            const uint64_t b = (p % 8) / 2;
            const uint64_t cbit = p % 2;
            const uint64_t pA = b * 8 + a * 2 + cbit;
            const uint64_t grp = pA / 8;
            const uint64_t q = pA % 8;
            const uint64_t pB = grp * 8 + (q % 2) * 4 + (q / 2);
            const uint64_t i1 = (i / 32) * 32 + pB;
            // Step 3: flat f = row_in_group*64 + kin; word = f/4, slot = f%4.
            const uint64_t f = (o % 4) * 64 + (i1 % 64);
            const uint16_t word = wrow[(i1 / 64) * 64 + f / 4];
            const uint32_t code = (word >> static_cast<uint32_t>((f % 4) * 4)) & 0xFu;
            const uint64_t g = i / group_eff;
            const float scale = in.scales[static_cast<size_t>(g * O + o)];
            const float zval = in.has_qzeros ? in.qzeros[static_cast<size_t>(g * O + o)] : 0.0f;
            out[static_cast<size_t>(o * I + i)] = static_cast<float>(code) * scale + zval;
        }
    }
    return true;
}
} // namespace quant_format_adapters
