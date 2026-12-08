// test_hf_quant_adapters.cpp — synthetic-checkpoint proofs for the
// input-side HF checkpoint format adapters (third_party/quant-format-adapters).
// Every fixture is hand-packed in this file (no Python, no downloads):
// unit sections pack logical code matrices with test-side builders and
// assert exact F32 dequant values (all scales/codebooks are dyadic or
// exactly-representable, so == is the correct comparator); end-to-end
// sections build whole safetensors HF directories, run the converter and
// assert the adapted wire tensors equal the source checkpoint's values
// (llama q/k permutation applied where the arch requires it). Loud-failure
// sections assert named errors for the proven-blocker formats.
#include "adapters/hf_model_converter.h"
#include "adapters/model_wire.h"
#include "quant_format_adapters/hf_quant_adapters.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message.c_str());
        ++failures;
    }
}

bool vec_eq(const std::vector<float>& a, const std::vector<float>& b) { return a == b; }

std::vector<float> seq(float start, size_t count) {
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) out[i] = start + static_cast<float>(i);
    return out;
}

// ---- test-side packers (independent re-derivation of the wirings) ----------

// GPTQ qweight: logical[in][out] codes -> words [ceil(in*bits/32), out],
// LSB-first bitstream down each output column.
quant_format_adapters::Int32Words pack_gptq_qweight(const std::vector<uint32_t>& logical,
                                                     uint64_t in_f, uint64_t out_f, int bits) {
    quant_format_adapters::Int32Words w;
    const uint64_t word_rows = (in_f * static_cast<uint64_t>(bits) + 31) / 32;
    w.shape = {word_rows, out_f};
    w.words.assign(static_cast<size_t>(word_rows * out_f), 0);
    for (uint64_t i = 0; i < in_f; ++i) {
        for (uint64_t o = 0; o < out_f; ++o) {
            const uint64_t bitpos = i * static_cast<uint64_t>(bits);
            const uint64_t wrow = bitpos / 32;
            const uint32_t shift = static_cast<uint32_t>(bitpos % 32);
            const uint64_t idx = static_cast<size_t>(wrow * out_f + o);
            const uint32_t code = logical[static_cast<size_t>(i * out_f + o)];
            w.words[idx] |= code << shift;
            if (shift + static_cast<uint32_t>(bits) > 32) {
                w.words[idx + out_f] |= code >> (32 - shift);
            }
        }
    }
    return w;
}

// GPTQ qzeros: logical[groups][out] stored zero codes -> [groups, ceil(out*bits/32)].
quant_format_adapters::Int32Words pack_gptq_qzeros(const std::vector<uint32_t>& stored,
                                                   uint64_t groups, uint64_t out_f, int bits) {
    quant_format_adapters::Int32Words w;
    const uint64_t word_cols = (out_f * static_cast<uint64_t>(bits) + 31) / 32;
    w.shape = {groups, word_cols};
    w.words.assign(static_cast<size_t>(groups * word_cols), 0);
    for (uint64_t g = 0; g < groups; ++g) {
        for (uint64_t o = 0; o < out_f; ++o) {
            const uint64_t bitpos = o * static_cast<uint64_t>(bits);
            const uint64_t wcol = bitpos / 32;
            const uint32_t shift = static_cast<uint32_t>(bitpos % 32);
            const uint64_t idx = static_cast<size_t>(g * word_cols + wcol);
            const uint32_t code = stored[static_cast<size_t>(g * out_f + o)];
            w.words[idx] |= code << shift;
            if (shift + static_cast<uint32_t>(bits) > 32) {
                w.words[idx + 1] |= code >> (32 - shift);
            }
        }
    }
    return w;
}

// AWQ bit slot for output element e of a pack: the reference unpack
// extracts flat position k at shift O[k]*bits, O=[0,4,1,5,2,6,3,7] at
// 4-bit, so element e is stored at slot O[e] (even e -> e/2, odd -> half+e/2).
uint32_t awq_slot(uint32_t elem, uint32_t pack) {
    const uint32_t half = (pack + 1) / 2;
    return (elem % 2 == 0) ? (elem / 2) : (half + elem / 2);
}

quant_format_adapters::Int32Words pack_awq(const std::vector<uint32_t>& logical, uint64_t rows,
                                           uint64_t out_f, int bits) {
    const uint32_t pack = 32u / static_cast<uint32_t>(bits);
    quant_format_adapters::Int32Words w;
    const uint64_t word_cols = out_f / pack;
    w.shape = {rows, word_cols};
    w.words.assign(static_cast<size_t>(rows * word_cols), 0);
    for (uint64_t r = 0; r < rows; ++r) {
        for (uint64_t o = 0; o < out_f; ++o) {
            const uint32_t elem = static_cast<uint32_t>(o % pack);
            const uint32_t shift = awq_slot(elem, pack) * static_cast<uint32_t>(bits);
            w.words[static_cast<size_t>(r * word_cols + o / pack)] |=
                logical[static_cast<size_t>(r * out_f + o)] << shift;
        }
    }
    return w;
}

// ---- GPTQ unit sections ------------------------------------------------------

void test_gptq_4bit_actorder() {
    namespace qa = quant_format_adapters;
    const uint64_t in_f = 8, out_f = 3;
    std::vector<uint32_t> logical(in_f * out_f);
    for (uint64_t i = 0; i < in_f; ++i)
        for (uint64_t o = 0; o < out_f; ++o)
            logical[static_cast<size_t>(i * out_f + o)] = static_cast<uint32_t>((i * 3 + o) % 8);
    // true zeros in [1,5]; stored = true-1 (checkpoint_format "gptq").
    std::vector<uint32_t> true_zero = {1, 2, 3, 4, 5, 1};
    std::vector<uint32_t> stored = {0, 1, 2, 3, 4, 0};
    std::vector<float> scales = {0.5f, 2.0f, 0.5f, 1.0f, 0.25f, 2.0f}; // [2 groups, 3]
    std::vector<int64_t> g_idx = {1, 0, 1, 0, 1, 1, 0, 0};
    qa::GptqInput in;
    in.bits = 4;
    in.group_size = 4;
    in.in_features = in_f;
    in.out_features = out_f;
    in.qweight = pack_gptq_qweight(logical, in_f, out_f, 4);
    in.qzeros = pack_gptq_qzeros(stored, 2, out_f, 4);
    in.has_qzeros = true;
    in.scales = scales;
    in.scale_groups = 2;
    in.g_idx = g_idx;
    in.has_g_idx = true;
    std::vector<float> out;
    std::string err;
    check(qa::dequant_gptq(in, out, err), "gptq4 act-order dequant ok: " + err);
    std::vector<float> expected(out_f * in_f);
    for (uint64_t i = 0; i < in_f; ++i) {
        const uint64_t g = static_cast<uint64_t>(g_idx[static_cast<size_t>(i)]);
        for (uint64_t o = 0; o < out_f; ++o) {
            expected[static_cast<size_t>(o * in_f + i)] =
                (static_cast<float>(logical[static_cast<size_t>(i * out_f + o)]) -
                 static_cast<float>(true_zero[static_cast<size_t>(g * out_f + o)])) *
                scales[static_cast<size_t>(g * out_f + o)];
        }
    }
    check(vec_eq(out, expected), "gptq4 act-order exact values");
    // Spot literal: i=0 -> g_idx=1, o=0: q=(0)%8=0, zero=4, scale=1.0 -> -4 at [0][0].
    check(!out.empty() && out[0] == -4.0f, "gptq4 literal spot value -4");
}

void test_gptq_2bit_perchannel() {
    namespace qa = quant_format_adapters;
    const uint64_t in_f = 16, out_f = 4;
    std::vector<uint32_t> logical(in_f * out_f);
    for (uint64_t i = 0; i < in_f; ++i)
        for (uint64_t o = 0; o < out_f; ++o)
            logical[static_cast<size_t>(i * out_f + o)] = static_cast<uint32_t>((i + 2 * o) % 4);
    std::vector<uint32_t> true_zero = {1, 2, 3, 1};
    std::vector<uint32_t> stored = {0, 1, 2, 0};
    qa::GptqInput in;
    in.bits = 2;
    in.group_size = -1;
    in.in_features = in_f;
    in.out_features = out_f;
    in.qweight = pack_gptq_qweight(logical, in_f, out_f, 2);
    in.qzeros = pack_gptq_qzeros(stored, 1, out_f, 2);
    in.has_qzeros = true;
    in.scales = {0.5f, 1.0f, 2.0f, 4.0f};
    in.scale_groups = 1;
    std::vector<float> out;
    std::string err;
    check(qa::dequant_gptq(in, out, err), "gptq2 per-channel ok: " + err);
    std::vector<float> expected(out_f * in_f);
    for (uint64_t i = 0; i < in_f; ++i)
        for (uint64_t o = 0; o < out_f; ++o)
            expected[static_cast<size_t>(o * in_f + i)] =
                (static_cast<float>(logical[static_cast<size_t>(i * out_f + o)]) -
                 static_cast<float>(true_zero[static_cast<size_t>(o)])) *
                in.scales[static_cast<size_t>(o)];
    check(vec_eq(out, expected), "gptq2 per-channel exact values");
}

void test_gptq_8bit_contiguous() {
    namespace qa = quant_format_adapters;
    const uint64_t in_f = 4, out_f = 2;
    std::vector<uint32_t> logical = {0, 255, 128, 64, 10, 20, 30, 40};
    qa::GptqInput in;
    in.bits = 8;
    in.group_size = 2;
    in.in_features = in_f;
    in.out_features = out_f;
    in.qweight = pack_gptq_qweight(logical, in_f, out_f, 8);
    in.qzeros = pack_gptq_qzeros({9, 99, 19, 199}, 2, out_f, 8); // stored; true = +1
    in.has_qzeros = true;
    in.scales = {0.5f, 2.0f, 1.0f, 0.25f};
    in.scale_groups = 2;
    std::vector<float> out;
    std::string err;
    check(qa::dequant_gptq(in, out, err), "gptq8 ok: " + err);
    // group(i)=i/2; out[o][i] = (q - (stored+1)) * scale
    const float expected0 = (0.0f - 10.0f) * 0.5f;    // i0 o0
    const float expected_last = (40.0f - 200.0f) * 0.25f; // i3 o1
    check(out.size() == 8 && out[0] == expected0, "gptq8 first exact");
    check(out.size() == 8 && out[7] == expected_last, "gptq8 last exact");
}

void test_gptq_3bit_bitstream() {
    namespace qa = quant_format_adapters;
    const uint64_t in_f = 10, out_f = 5;
    std::vector<uint32_t> logical(in_f * out_f);
    for (uint64_t i = 0; i < in_f; ++i)
        for (uint64_t o = 0; o < out_f; ++o)
            logical[static_cast<size_t>(i * out_f + o)] = static_cast<uint32_t>((i * 5 + o) % 8);
    std::vector<uint32_t> stored(2 * out_f);
    std::vector<float> scales(2 * out_f);
    for (uint64_t g = 0; g < 2; ++g)
        for (uint64_t o = 0; o < out_f; ++o) {
            stored[static_cast<size_t>(g * out_f + o)] = static_cast<uint32_t>((g + o) % 4);
            scales[static_cast<size_t>(g * out_f + o)] = (g + o) % 2 == 0 ? 0.5f : 2.0f;
        }
    qa::GptqInput in;
    in.bits = 3;
    in.group_size = 5;
    in.in_features = in_f;
    in.out_features = out_f;
    in.qweight = pack_gptq_qweight(logical, in_f, out_f, 3);
    in.qzeros = pack_gptq_qzeros(stored, 2, out_f, 3);
    in.has_qzeros = true;
    in.scales = scales;
    in.scale_groups = 2;
    std::vector<float> out;
    std::string err;
    check(qa::dequant_gptq(in, out, err), "gptq3 ok: " + err);
    std::vector<float> expected(out_f * in_f);
    for (uint64_t i = 0; i < in_f; ++i) {
        const uint64_t g = i / 5;
        for (uint64_t o = 0; o < out_f; ++o) {
            const float zero = static_cast<float>(stored[static_cast<size_t>(g * out_f + o)]) + 1.0f;
            expected[static_cast<size_t>(o * in_f + i)] =
                (static_cast<float>(logical[static_cast<size_t>(i * out_f + o)]) - zero) *
                scales[static_cast<size_t>(g * out_f + o)];
        }
    }
    check(vec_eq(out, expected), "gptq3 crossing-bitstream exact values");
}

void test_gptq_sym_and_v2_and_errors() {
    namespace qa = quant_format_adapters;
    const uint64_t in_f = 8, out_f = 2;
    std::vector<uint32_t> logical(in_f * out_f);
    for (uint64_t i = 0; i < in_f; ++i)
        for (uint64_t o = 0; o < out_f; ++o)
            logical[static_cast<size_t>(i * out_f + o)] = static_cast<uint32_t>((i * 2 + o) % 16);
    qa::GptqInput in;
    in.bits = 4;
    in.group_size = -1;
    in.sym = true; // no qzeros: fixed zero 8
    in.in_features = in_f;
    in.out_features = out_f;
    in.qweight = pack_gptq_qweight(logical, in_f, out_f, 4);
    in.scales = {0.5f, 2.0f};
    in.scale_groups = 1;
    std::vector<float> out;
    std::string err;
    check(qa::dequant_gptq(in, out, err), "gptq sym ok: " + err);
    check(out.size() == 16 && out[0] == (0.0f - 8.0f) * 0.5f, "gptq sym fixed zero exact");

    // v2: stored zero used verbatim (no +1).
    in.has_qzeros = true;
    in.sym = false;
    in.zeros_plus_one = false;
    in.qzeros = pack_gptq_qzeros({3, 5}, 1, out_f, 4);
    check(qa::dequant_gptq(in, out, err), "gptq v2 ok: " + err);
    check(out.size() == 16 && out[0] == (0.0f - 3.0f) * 0.5f, "gptq v2 no-offset exact");

    // Errors must fail loudly with named reasons.
    qa::GptqInput bad = in;
    bad.bits = 5;
    check(!qa::dequant_gptq(bad, out, err) && err.find("bits") != std::string::npos,
          "gptq invalid bits rejected by name");
    bad = in;
    bad.has_qzeros = false;
    bad.sym = false;
    check(!qa::dequant_gptq(bad, out, err) && err.find("qzeros") != std::string::npos,
          "gptq missing qzeros (asym) rejected by name");
    bad = in;
    bad.g_idx = {0, 0, 7};
    bad.has_g_idx = true;
    check(!qa::dequant_gptq(bad, out, err), "gptq short g_idx rejected");
}

// ---- AWQ unit sections -------------------------------------------------------

void test_awq_4bit_interleave() {
    namespace qa = quant_format_adapters;
    const uint64_t in_f = 4, out_f = 8;
    std::vector<uint32_t> logical(in_f * out_f);
    for (uint64_t i = 0; i < in_f; ++i)
        for (uint64_t o = 0; o < out_f; ++o)
            logical[static_cast<size_t>(i * out_f + o)] = static_cast<uint32_t>((i * 8 + o) % 16);
    std::vector<uint32_t> zeros = {0, 3, 1, 7, 2, 5, 0, 4};
    std::vector<float> scales(8);
    for (uint64_t o = 0; o < 8; ++o) scales[static_cast<size_t>(o)] = o % 3 == 0 ? 0.25f : (o % 3 == 1 ? 1.0f : 4.0f);
    qa::AwqInput in;
    in.bits = 4;
    in.group_size = 4;
    in.in_features = in_f;
    in.out_features = out_f;
    in.qweight = pack_awq(logical, in_f, out_f, 4);
    in.qzeros = pack_awq(zeros, 1, out_f, 4);
    in.has_qzeros = true;
    in.scales = scales;
    in.scale_groups = 1;
    std::vector<float> out;
    std::string err;
    check(qa::dequant_awq(in, out, err), "awq4 ok: " + err);
    std::vector<float> expected(out_f * in_f);
    for (uint64_t i = 0; i < in_f; ++i)
        for (uint64_t o = 0; o < out_f; ++o)
            expected[static_cast<size_t>(o * in_f + i)] =
                (static_cast<float>(logical[static_cast<size_t>(i * out_f + o)]) -
                 static_cast<float>(zeros[static_cast<size_t>(o)])) *
                scales[static_cast<size_t>(o)];
    check(vec_eq(out, expected), "awq4 interleaved exact values");
    // Literal proof the interleave was really exercised: row 0 logical values
    // are o (0..7); element e is stored at slot O[e] with
    // O=[0,4,1,5,2,6,3,7], so word0 = sum(e << (O[e]*4)).
    check(in.qweight.words[0] ==
              ((0u << 0) | (2u << 4) | (4u << 8) | (6u << 12) | (1u << 16) | (3u << 20) |
               (5u << 24) | (7u << 28)),
          "awq4 fixture word0 carries interleaved slots");
}

void test_awq_2bit_and_3bit() {
    namespace qa = quant_format_adapters;
    { // 2-bit, pack 16, in=4 out=16, one group
        const uint64_t in_f = 4, out_f = 16;
        std::vector<uint32_t> logical(in_f * out_f);
        for (uint64_t i = 0; i < in_f; ++i)
            for (uint64_t o = 0; o < out_f; ++o)
                logical[static_cast<size_t>(i * out_f + o)] = static_cast<uint32_t>((i + o) % 4);
        std::vector<uint32_t> zeros(out_f);
        std::vector<float> scales(out_f);
        for (uint64_t o = 0; o < out_f; ++o) {
            zeros[static_cast<size_t>(o)] = static_cast<uint32_t>(o % 4);
            scales[static_cast<size_t>(o)] = o % 2 == 0 ? 0.5f : 2.0f;
        }
        qa::AwqInput in;
        in.bits = 2;
        in.group_size = 4;
        in.in_features = in_f;
        in.out_features = out_f;
        in.qweight = pack_awq(logical, in_f, out_f, 2);
        in.qzeros = pack_awq(zeros, 1, out_f, 2);
        in.has_qzeros = true;
        in.scales = scales;
        in.scale_groups = 1;
        std::vector<float> out;
        std::string err;
        check(qa::dequant_awq(in, out, err), "awq2 ok: " + err);
        std::vector<float> expected(out_f * in_f);
        for (uint64_t i = 0; i < in_f; ++i)
            for (uint64_t o = 0; o < out_f; ++o)
                expected[static_cast<size_t>(o * in_f + i)] =
                    (static_cast<float>(logical[static_cast<size_t>(i * out_f + o)]) -
                     static_cast<float>(zeros[static_cast<size_t>(o)])) *
                    scales[static_cast<size_t>(o)];
        check(vec_eq(out, expected), "awq2 exact values");
    }
    { // 3-bit, pack 10, in=6 out=10, group 3 -> 2 groups
        const uint64_t in_f = 6, out_f = 10;
        std::vector<uint32_t> logical(in_f * out_f);
        for (uint64_t i = 0; i < in_f; ++i)
            for (uint64_t o = 0; o < out_f; ++o)
                logical[static_cast<size_t>(i * out_f + o)] = static_cast<uint32_t>((i * 10 + o) % 8);
        std::vector<uint32_t> zeros(2 * out_f);
        std::vector<float> scales(2 * out_f);
        for (uint64_t g = 0; g < 2; ++g)
            for (uint64_t o = 0; o < out_f; ++o) {
                zeros[static_cast<size_t>(g * out_f + o)] = static_cast<uint32_t>((g * 3 + o) % 8);
                scales[static_cast<size_t>(g * out_f + o)] = (g + o) % 2 == 0 ? 0.25f : 1.0f;
            }
        qa::AwqInput in;
        in.bits = 3;
        in.group_size = 3;
        in.in_features = in_f;
        in.out_features = out_f;
        in.qweight = pack_awq(logical, in_f, out_f, 3);
        in.qzeros = pack_awq(zeros, 2, out_f, 3);
        in.has_qzeros = true;
        in.scales = scales;
        in.scale_groups = 2;
        std::vector<float> out;
        std::string err;
        check(qa::dequant_awq(in, out, err), "awq3 ok: " + err);
        std::vector<float> expected(out_f * in_f);
        for (uint64_t i = 0; i < in_f; ++i) {
            const uint64_t g = i / 3;
            for (uint64_t o = 0; o < out_f; ++o)
                expected[static_cast<size_t>(o * in_f + i)] =
                    (static_cast<float>(logical[static_cast<size_t>(i * out_f + o)]) -
                     static_cast<float>(zeros[static_cast<size_t>(g * out_f + o)])) *
                    scales[static_cast<size_t>(g * out_f + o)];
        }
        check(vec_eq(out, expected), "awq3 exact values");
    }
    { // symmetric: fixed zero 8 at 4-bit
        qa::AwqInput in;
        in.bits = 4;
        in.group_size = 4;
        in.in_features = 4;
        in.out_features = 8;
        std::vector<uint32_t> logical(32, 8);
        in.qweight = pack_awq(logical, 4, 8, 4);
        in.scales.assign(8, 2.0f);
        in.scale_groups = 1;
        std::vector<float> out;
        std::string err;
        check(qa::dequant_awq(in, out, err), "awq sym ok: " + err);
        check(out.size() == 32 && out[0] == 0.0f, "awq sym zero point exact");
        qa::AwqInput bad = in;
        bad.bits = 8;
        check(!qa::dequant_awq(bad, out, err), "awq 8-bit rejected");
    }
}

// ---- bitsandbytes unit sections ----------------------------------------------

std::vector<uint8_t> pack_nibbles_high_first(const std::vector<uint32_t>& codes) {
    std::vector<uint8_t> packed((codes.size() + 1) / 2, 0);
    for (size_t i = 0; i < codes.size(); ++i) {
        if (i % 2 == 0) packed[i / 2] |= static_cast<uint8_t>(codes[i] << 4);
        else packed[i / 2] |= static_cast<uint8_t>(codes[i] & 0xF);
    }
    return packed;
}

void test_bnb_nf4_custom_map_and_builtin() {
    namespace qa = quant_format_adapters;
    { // custom checkpoint quant_map: code -> code-8 (exact ints), 2 blocks
        const uint64_t rows = 2, cols = 64;
        std::vector<uint32_t> codes(rows * cols);
        for (size_t i = 0; i < codes.size(); ++i) codes[i] = static_cast<uint32_t>((i * 7) % 16);
        qa::BnbInput in;
        in.nf4 = true;
        in.rows = rows;
        in.cols = cols;
        in.packed = pack_nibbles_high_first(codes);
        in.quant_map.resize(16);
        for (int c = 0; c < 16; ++c) in.quant_map[static_cast<size_t>(c)] = static_cast<float>(c - 8);
        in.absmax = {2.0f, 0.5f};
        std::vector<float> out;
        std::string err;
        check(qa::dequant_bnb_4bit(in, out, err), "bnb custom map ok: " + err);
        std::vector<float> expected(codes.size());
        for (size_t i = 0; i < codes.size(); ++i) {
            expected[i] = static_cast<float>(static_cast<int>(codes[i]) - 8) *
                          (i < 64 ? 2.0f : 0.5f);
        }
        check(vec_eq(out, expected), "bnb custom map exact blockwise values");
    }
    { // built-in NF4 table endpoints/midpoint
        qa::BnbInput in;
        in.nf4 = true;
        in.rows = 1;
        in.cols = 64;
        std::vector<uint32_t> codes(64, 7); // 0.0 level
        codes[0] = 15;                      // +1.0
        codes[1] = 0;                       // -1.0
        codes[2] = 8;                       // first positive level
        in.packed = pack_nibbles_high_first(codes);
        in.absmax = {3.0f};
        std::vector<float> out;
        std::string err;
        check(qa::dequant_bnb_4bit(in, out, err), "bnb builtin nf4 ok: " + err);
        check(out.size() == 64 && out[0] == 3.0f && out[1] == -3.0f && out[3] == 0.0f,
              "bnb builtin nf4 endpoints exact");
        check(out.size() == 64 && out[2] == 3.0f * 0.07958029955625534f, "bnb builtin nf4 level8 exact");
    }
    { // built-in FP4 e2m1 table
        qa::BnbInput in;
        in.nf4 = false;
        in.rows = 1;
        in.cols = 64;
        std::vector<uint32_t> codes(64, 0);
        codes[0] = 1;  // +0.5
        codes[1] = 9;  // -0.5
        codes[2] = 7;  // +6.0
        codes[3] = 15; // -6.0
        in.packed = pack_nibbles_high_first(codes);
        in.absmax = {2.0f};
        std::vector<float> out;
        std::string err;
        check(qa::dequant_bnb_4bit(in, out, err), "bnb builtin fp4 ok: " + err);
        check(out.size() == 64 && out[0] == 1.0f && out[1] == -1.0f && out[2] == 12.0f &&
                  out[3] == -12.0f,
              "bnb builtin fp4 e2m1 exact");
    }
}

void test_bnb_double_quant() {
    namespace qa = quant_format_adapters;
    qa::BnbInput in;
    in.nf4 = true;
    in.rows = 1;
    in.cols = 128; // 2 primary blocks of 64
    std::vector<uint32_t> codes(128);
    for (size_t i = 0; i < codes.size(); ++i) codes[i] = static_cast<uint32_t>(i % 16);
    in.packed = pack_nibbles_high_first(codes);
    in.quant_map.resize(16);
    for (int c = 0; c < 16; ++c) in.quant_map[static_cast<size_t>(c)] = static_cast<float>(c);
    in.double_quant = true;
    in.absmax_codes = {4, 8}; // decoded: 4*0.25*2+0.5=2.5 ; 8*0.25*2+0.5=4.5
    in.nested_quant_map.resize(256);
    for (int k = 0; k < 256; ++k) in.nested_quant_map[static_cast<size_t>(k)] = k * 0.25f;
    in.nested_absmax = {2.0f};
    in.nested_absmax_offset = {0.5f};
    in.nested_blocksize = 2;
    std::vector<float> out;
    std::string err;
    check(qa::dequant_bnb_4bit(in, out, err), "bnb double-quant ok: " + err);
    std::vector<float> expected(codes.size());
    for (size_t i = 0; i < codes.size(); ++i) {
        expected[i] = static_cast<float>(codes[i]) * (i < 64 ? 2.5f : 4.5f);
    }
    check(vec_eq(out, expected), "bnb double-quant nested absmax exact");
    qa::BnbInput bad = in;
    bad.nested_quant_map.clear();
    check(!qa::dequant_bnb_4bit(bad, out, err) && err.find("nested") != std::string::npos,
          "bnb double-quant without nested map rejected by name");
}

// ---- FP8 unit sections ---------------------------------------------------------

void test_fp8_decoders_and_scales() {
    namespace qa = quant_format_adapters;
    check(qa::fp8_e4m3fn_to_float(0x38) == 1.0f, "e4m3 0x38 == 1");
    check(qa::fp8_e4m3fn_to_float(0x7E) == 448.0f, "e4m3 0x7E == 448 (fn max)");
    check(qa::fp8_e4m3fn_to_float(0x01) == 0.001953125f, "e4m3 subnormal 2^-9");
    check(qa::fp8_e4m3fn_to_float(0xB8) == -1.0f, "e4m3 negative");
    check(std::isnan(qa::fp8_e4m3fn_to_float(0x7F)), "e4m3fn 0x7F is NaN");
    check(qa::fp8_e5m2_to_float(0x3C) == 1.0f, "e5m2 0x3C == 1");
    check(qa::fp8_e5m2_to_float(0x42) == 3.0f, "e5m2 0x42 == 3");
    check(std::isinf(qa::fp8_e5m2_to_float(0x7C)), "e5m2 0x7C is Inf");
    check(qa::fp8_e5m2_to_float(0x01) == 1.52587890625e-05f, "e5m2 subnormal 2^-16");

    std::vector<float> out;
    std::string err;
    // scalar
    check(qa::dequant_fp8({0x38, 0x40}, 1, 2, true, qa::Fp8ScaleMode::Scalar, {2.0f}, 0, 0, out, err),
          "fp8 scalar ok: " + err);
    check(vec_eq(out, {2.0f, 4.0f}), "fp8 scalar exact");
    // per-row
    check(qa::dequant_fp8({0x38, 0x38, 0x38, 0x38}, 2, 2, true, qa::Fp8ScaleMode::PerRow,
                          {2.0f, 0.5f}, 0, 0, out, err),
          "fp8 per-row ok: " + err);
    check(vec_eq(out, {2.0f, 2.0f, 0.5f, 0.5f}), "fp8 per-row exact");
    // 2D block grid 2x2 blocks on 4x4 ones
    check(qa::dequant_fp8(std::vector<uint8_t>(16, 0x38), 4, 4, true, qa::Fp8ScaleMode::Block2D,
                          {1.0f, 2.0f, 3.0f, 4.0f}, 2, 2, out, err),
          "fp8 block2d ok: " + err);
    check(out.size() == 16 && out[0] == 1.0f && out[3] == 2.0f && out[8] == 3.0f && out[15] == 4.0f,
          "fp8 block2d grid exact");
    // flat block
    check(qa::dequant_fp8({0x38, 0x38, 0x38, 0x38}, 2, 2, true, qa::Fp8ScaleMode::FlatBlock,
                          {2.0f, 3.0f}, 2, 0, out, err),
          "fp8 flatblock ok: " + err);
    check(vec_eq(out, {2.0f, 2.0f, 3.0f, 3.0f}), "fp8 flatblock exact");
    check(!qa::dequant_fp8({0x38}, 1, 1, true, qa::Fp8ScaleMode::PerRow, {1.0f, 2.0f}, 0, 0, out,
                           err),
          "fp8 wrong scale count rejected");
}

void test_exl3_detection() {
    namespace qa = quant_format_adapters;
    check(qa::is_exl3_trellis_tensor_name("model.layers.0.self_attn.q_proj.trellis"),
          "exl3 trellis name detected");
    check(!qa::is_exl3_trellis_tensor_name("model.layers.0.self_attn.q_proj.weight"),
          "plain weight not exl3");
    check(qa::exl3_adapter_blocker_reason().find("exl3") != std::string::npos,
          "exl3 blocker reason names the format");
}

// ---- end-to-end converter fixtures ---------------------------------------------

struct RawFixture {
    std::string name;
    std::vector<uint64_t> shape;
    std::string dtype;
    std::vector<uint8_t> bytes;
};

RawFixture raw_f32(const std::string& name, std::vector<uint64_t> shape,
                   const std::vector<float>& values) {
    RawFixture t;
    t.name = name;
    t.shape = std::move(shape);
    t.dtype = "F32";
    t.bytes.resize(values.size() * sizeof(float));
    if (!values.empty()) std::memcpy(t.bytes.data(), values.data(), t.bytes.size());
    return t;
}

RawFixture raw_i32(const std::string& name, std::vector<uint64_t> shape,
                   const std::vector<int32_t>& values) {
    RawFixture t;
    t.name = name;
    t.shape = std::move(shape);
    t.dtype = "I32";
    t.bytes.resize(values.size() * sizeof(int32_t));
    if (!values.empty()) std::memcpy(t.bytes.data(), values.data(), t.bytes.size());
    return t;
}

RawFixture raw_u8(const std::string& name, std::vector<uint64_t> shape,
                  const std::vector<uint8_t>& values) {
    RawFixture t;
    t.name = name;
    t.shape = std::move(shape);
    t.dtype = "U8";
    t.bytes = values;
    return t;
}

std::vector<int32_t> words_as_i32(const std::vector<uint32_t>& words) {
    std::vector<int32_t> out(words.size());
    if (!out.empty()) std::memcpy(out.data(), words.data(), words.size() * sizeof(uint32_t));
    return out;
}

RawFixture raw_bytes(const std::string& name, std::vector<uint64_t> shape, std::string dtype,
                     std::vector<uint8_t> values) {
    RawFixture t;
    t.name = std::move(name);
    t.shape = std::move(shape);
    t.dtype = std::move(dtype);
    t.bytes = std::move(values);
    return t;
}

void write_text(const std::filesystem::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
}

void write_raw_safetensors(const std::filesystem::path& path, const std::vector<RawFixture>& tensors) {
    std::ostringstream header;
    header << "{";
    uint64_t offset = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (i != 0) header << ",";
        header << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) header << (d == 0 ? "" : ",") << t.shape[d];
        header << "],\"data_offsets\":[" << offset << "," << (offset + t.bytes.size()) << "]}";
        offset += t.bytes.size();
    }
    header << "}";
    const std::string header_text = header.str();
    std::ofstream out(path, std::ios::binary);
    const uint64_t len = header_text.size();
    out.write(reinterpret_cast<const char*>(&len), sizeof(len));
    out << header_text;
    for (const auto& t : tensors) {
        if (!t.bytes.empty()) {
            out.write(reinterpret_cast<const char*>(t.bytes.data()),
                      static_cast<std::streamsize>(t.bytes.size()));
        }
    }
}

void write_tokenizer(const std::filesystem::path& dir) {
    write_text(dir / "tokenizer.json",
               "{\"model\":{\"vocab\":{\"<unk>\":0,\"a\":1,\"b\":2,\"ab\":3,\"<eos>\":4},"
               "\"merges\":[[\"a\",\"b\"]]}}");
    write_text(dir / "tokenizer_config.json", "{\"bos_token\":\"<unk>\",\"eos_token\":\"<eos>\"}");
}

std::filesystem::path make_case(const char* name, const std::string& config,
                                const std::vector<RawFixture>& tensors) {
    namespace fs = std::filesystem;
    const fs::path dir = name;
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    write_text(dir / "config.json", config);
    write_tokenizer(dir);
    write_raw_safetensors(dir / "model.safetensors", tensors);
    return dir;
}

std::vector<float> read_wire_f32(const quant::adapters::ModelWireTensor& tensor) {
    std::vector<float> out(tensor.bytes.size() / sizeof(float));
    if (!out.empty()) std::memcpy(out.data(), tensor.bytes.data(), tensor.bytes.size());
    return out;
}

bool convert_ok(const std::filesystem::path& dir, const std::string& out_path,
                quant::adapters::HfConversionReport& report,
                quant::adapters::ModelWireFile& file) {
    quant::adapters::HfConversionOptions options;
    quant::adapters::convert_hf_dir_to_model_wire(dir.string(), out_path, options, report);
    check(report.ok, "conversion succeeds for " + dir.string() + ": " +
                         (report.errors.empty() ? std::string{} : report.errors.front()));
    if (!report.ok) return false;
    quant::adapters::ModelWireIoResult io;
    quant::adapters::read_model_wire_file(out_path, file, io);
    check(io.ok, "wire readable for " + dir.string() + ": " + io.error);
    return io.ok;
}

// Plain llama-family F32 tensors minus the weights a case replaces.
void append_llama_plain(std::vector<RawFixture>& tensors, bool skip_q, bool skip_gate) {
    tensors.push_back(raw_f32("model.embed_tokens.weight", {5, 8}, seq(100, 40)));
    if (!skip_q) tensors.push_back(raw_f32("model.layers.0.self_attn.q_proj.weight", {8, 8}, seq(0, 64)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.k_proj.weight", {4, 8}, seq(200, 32)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.v_proj.weight", {4, 8}, seq(300, 32)));
    tensors.push_back(raw_f32("model.layers.0.self_attn.o_proj.weight", {8, 8}, seq(400, 64)));
    if (!skip_gate) tensors.push_back(raw_f32("model.layers.0.mlp.gate_proj.weight", {16, 8}, seq(500, 128)));
    tensors.push_back(raw_f32("model.layers.0.mlp.down_proj.weight", {8, 16}, seq(600, 128)));
    tensors.push_back(raw_f32("model.layers.0.mlp.up_proj.weight", {16, 8}, seq(700, 128)));
    tensors.push_back(raw_f32("model.layers.0.input_layernorm.weight", {8}, seq(800, 8)));
    tensors.push_back(raw_f32("model.layers.0.post_attention_layernorm.weight", {8}, seq(900, 8)));
    tensors.push_back(raw_f32("model.norm.weight", {8}, seq(1000, 8)));
    tensors.push_back(raw_f32("lm_head.weight", {5, 8}, seq(1100, 40)));
}

const char* kLlamaGptqConfig =
    "{\"architectures\":[\"LlamaForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
    "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
    "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
    "\"quantization_config\":{\"quant_method\":\"gptq\",\"bits\":4,\"group_size\":4,"
    "\"desc_act\":true,\"sym\":false,\"checkpoint_format\":\"gptq\"}}";

void add_gptq_linear(std::vector<RawFixture>& tensors, const std::string& prefix, uint64_t in_f,
                     uint64_t out_f, const std::vector<uint32_t>& logical_q,
                     const std::vector<uint32_t>& true_zero, const std::vector<float>& scales,
                     const std::vector<int64_t>& g_idx, uint64_t groups) {
    const auto qw = pack_gptq_qweight(logical_q, in_f, out_f, 4);
    tensors.push_back(raw_i32(prefix + ".qweight", qw.shape, words_as_i32(qw.words)));
    std::vector<uint32_t> stored(true_zero.size());
    for (size_t i = 0; i < true_zero.size(); ++i) stored[i] = true_zero[i] - 1;
    const auto qz = pack_gptq_qzeros(stored, groups, out_f, 4);
    tensors.push_back(raw_i32(prefix + ".qzeros", qz.shape, words_as_i32(qz.words)));
    tensors.push_back(raw_f32(prefix + ".scales", {groups, out_f}, scales));
    if (!g_idx.empty()) {
        std::vector<int32_t> g32(g_idx.begin(), g_idx.end());
        tensors.push_back(raw_i32(prefix + ".g_idx", {static_cast<uint64_t>(g_idx.size())}, g32));
    }
}

std::vector<float> expected_gptq(const std::vector<uint32_t>& logical_q,
                                 const std::vector<uint32_t>& true_zero,
                                 const std::vector<float>& scales, const std::vector<int64_t>& g_idx,
                                 uint64_t in_f, uint64_t out_f) {
    std::vector<float> expected(out_f * in_f);
    for (uint64_t i = 0; i < in_f; ++i) {
        const uint64_t g = g_idx.empty() ? i / 4 : static_cast<uint64_t>(g_idx[static_cast<size_t>(i)]);
        for (uint64_t o = 0; o < out_f; ++o) {
            expected[static_cast<size_t>(o * in_f + i)] =
                (static_cast<float>(logical_q[static_cast<size_t>(i * out_f + o)]) -
                 static_cast<float>(true_zero[static_cast<size_t>(g * out_f + o)])) *
                scales[static_cast<size_t>(g * out_f + o)];
        }
    }
    return expected;
}

void test_gptq_e2e_llama() {
    // q_proj: in=8 out=8, groups=2 (gs=4), act-order g_idx.
    std::vector<uint32_t> q_q(64), q_zero(16);
    for (uint64_t i = 0; i < 8; ++i)
        for (uint64_t o = 0; o < 8; ++o)
            q_q[static_cast<size_t>(i * 8 + o)] = static_cast<uint32_t>((i * 8 + o) % 16);
    for (uint64_t g = 0; g < 2; ++g)
        for (uint64_t o = 0; o < 8; ++o)
            q_zero[static_cast<size_t>(g * 8 + o)] = static_cast<uint32_t>(1 + (o + g) % 3);
    std::vector<float> q_scales(16);
    for (uint64_t g = 0; g < 2; ++g)
        for (uint64_t o = 0; o < 8; ++o)
            q_scales[static_cast<size_t>(g * 8 + o)] = (o % 2 == 0 ? 0.5f : 2.0f) * (g == 0 ? 1.0f : 0.25f);
    const std::vector<int64_t> q_gidx = {0, 1, 0, 1, 1, 0, 1, 0};
    // gate_proj: in=8 out=16, contiguous groups.
    std::vector<uint32_t> gate_q(128), gate_zero(32);
    for (uint64_t i = 0; i < 8; ++i)
        for (uint64_t o = 0; o < 16; ++o)
            gate_q[static_cast<size_t>(i * 16 + o)] = static_cast<uint32_t>((i * 16 + o) % 13);
    for (uint64_t g = 0; g < 2; ++g)
        for (uint64_t o = 0; o < 16; ++o)
            gate_zero[static_cast<size_t>(g * 16 + o)] = static_cast<uint32_t>(1 + (o * 2 + g) % 4);
    std::vector<float> gate_scales(32);
    for (uint64_t g = 0; g < 2; ++g)
        for (uint64_t o = 0; o < 16; ++o)
            gate_scales[static_cast<size_t>(g * 16 + o)] = (o % 3 == 0 ? 0.25f : 1.0f);

    std::vector<RawFixture> tensors;
    append_llama_plain(tensors, true, true);
    add_gptq_linear(tensors, "model.layers.0.self_attn.q_proj", 8, 8, q_q, q_zero, q_scales, q_gidx, 2);
    add_gptq_linear(tensors, "model.layers.0.mlp.gate_proj", 8, 16, gate_q, gate_zero, gate_scales,
                    {}, 2);
    const auto dir = make_case("fixture_gptq_e2e", kLlamaGptqConfig, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_ok(dir, "fixture_gptq_e2e.gguf", report, file)) return;
    check(report.quant_adapter == "gptq", "gptq e2e adapter recorded");
    const auto expected_q = expected_gptq(q_q, q_zero, q_scales, q_gidx, 8, 8);
    const auto expected_gate = expected_gptq(gate_q, gate_zero, gate_scales, {}, 8, 16);
    const auto* gate = file.find_tensor("blk.0.ffn_gate.weight");
    check(gate != nullptr && vec_eq(read_wire_f32(*gate), expected_gate),
          "gptq e2e ffn_gate exact dequant values");
    // llama q permutation rows [0,2,1,3,4,6,5,7] over the dequantized matrix.
    const float rows[] = {0, 2, 1, 3, 4, 6, 5, 7};
    std::vector<float> expected_qw(64);
    for (uint64_t r = 0; r < 8; ++r)
        std::memcpy(&expected_qw[static_cast<size_t>(r * 8)],
                    &expected_q[static_cast<size_t>(static_cast<uint64_t>(rows[r]) * 8)],
                    8 * sizeof(float));
    const auto* q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && vec_eq(read_wire_f32(*q), expected_qw),
          "gptq e2e attn_q exact (dequant + llama permutation)");
}

void test_awq_e2e_qwen2() {
    const char* config =
        "{\"architectures\":[\"Qwen2ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
        "\"vocab_size\":5,\"max_position_embeddings\":256,\"rope_theta\":1000000.0,"
        "\"tie_word_embeddings\":true,"
        "\"quantization_config\":{\"quant_method\":\"awq\",\"bits\":4,\"group_size\":4,"
        "\"zero_point\":true,\"version\":\"gemm\"}}";
    std::vector<uint32_t> q_logical(64), q_zero(16);
    for (uint64_t i = 0; i < 8; ++i)
        for (uint64_t o = 0; o < 8; ++o)
            q_logical[static_cast<size_t>(i * 8 + o)] = static_cast<uint32_t>((i * 8 + o) % 16);
    for (uint64_t g = 0; g < 2; ++g)
        for (uint64_t o = 0; o < 8; ++o)
            q_zero[static_cast<size_t>(g * 8 + o)] = static_cast<uint32_t>((o + 2 * g) % 6);
    std::vector<float> q_scales(16);
    for (uint64_t g = 0; g < 2; ++g)
        for (uint64_t o = 0; o < 8; ++o)
            q_scales[static_cast<size_t>(g * 8 + o)] = o % 2 == 0 ? 0.5f : 2.0f;
    std::vector<RawFixture> tensors = {
        raw_f32("model.embed_tokens.weight", {5, 8}, seq(100, 40)),
        raw_f32("model.layers.0.self_attn.k_proj.weight", {8, 8}, seq(200, 64)),
        raw_f32("model.layers.0.self_attn.k_proj.bias", {8}, seq(1100, 8)),
        raw_f32("model.layers.0.self_attn.q_proj.bias", {8}, seq(1000, 8)),
        raw_f32("model.layers.0.self_attn.v_proj.weight", {8, 8}, seq(300, 64)),
        raw_f32("model.layers.0.self_attn.v_proj.bias", {8}, seq(1200, 8)),
        raw_f32("model.layers.0.self_attn.o_proj.weight", {8, 8}, seq(400, 64)),
        raw_f32("model.layers.0.self_attn.o_proj.bias", {8}, seq(1300, 8)),
        raw_f32("model.layers.0.mlp.gate_proj.weight", {16, 8}, seq(500, 128)),
        raw_f32("model.layers.0.mlp.down_proj.weight", {8, 16}, seq(600, 128)),
        raw_f32("model.layers.0.mlp.up_proj.weight", {16, 8}, seq(700, 128)),
        raw_f32("model.layers.0.input_layernorm.weight", {8}, seq(800, 8)),
        raw_f32("model.layers.0.post_attention_layernorm.weight", {8}, seq(900, 8)),
        raw_f32("model.norm.weight", {8}, seq(1000, 8)),
    };
    const std::string qp = "model.layers.0.self_attn.q_proj";
    const auto qw = pack_awq(q_logical, 8, 8, 4);
    tensors.push_back(raw_i32(qp + ".qweight", qw.shape, words_as_i32(qw.words)));
    const auto qz = pack_awq(q_zero, 2, 8, 4);
    tensors.push_back(raw_i32(qp + ".qzeros", qz.shape, words_as_i32(qz.words)));
    tensors.push_back(raw_f32(qp + ".scales", {2, 8}, q_scales));

    const auto dir = make_case("fixture_awq_e2e", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_ok(dir, "fixture_awq_e2e.gguf", report, file)) return;
    check(report.quant_adapter == "awq", "awq e2e adapter recorded");
    std::vector<float> expected(64);
    for (uint64_t i = 0; i < 8; ++i) {
        const uint64_t g = i / 4;
        for (uint64_t o = 0; o < 8; ++o) {
            expected[static_cast<size_t>(o * 8 + i)] =
                (static_cast<float>(q_logical[static_cast<size_t>(i * 8 + o)]) -
                 static_cast<float>(q_zero[static_cast<size_t>(g * 8 + o)])) *
                q_scales[static_cast<size_t>(g * 8 + o)];
        }
    }
    const auto* q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && vec_eq(read_wire_f32(*q), expected), "awq e2e attn_q exact (no permutation)");
}

void test_bnb_e2e_llama() {
    const char* config =
        "{\"architectures\":[\"LlamaForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
        "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5,"
        "\"quantization_config\":{\"quant_method\":\"bitsandbytes\",\"load_in_4bit\":true,"
        "\"bnb_4bit_quant_type\":\"nf4\",\"bnb_4bit_use_double_quant\":false}}";
    // q_proj [8,8]: custom quant_map c-8, one 64-block absmax 2.0.
    std::vector<uint32_t> q_codes(64);
    for (size_t i = 0; i < q_codes.size(); ++i) q_codes[i] = static_cast<uint32_t>((i * 5) % 16);
    std::vector<float> q_map(16);
    for (int c = 0; c < 16; ++c) q_map[static_cast<size_t>(c)] = static_cast<float>(c - 8);
    // gate_proj [16,8]: built-in NF4, two blocks absmax {1.0, 0.25}.
    std::vector<uint32_t> gate_codes(128);
    const uint32_t cycle[] = {0, 7, 15, 8, 3, 12};
    for (size_t i = 0; i < gate_codes.size(); ++i) gate_codes[i] = cycle[i % 6];

    std::vector<RawFixture> tensors;
    append_llama_plain(tensors, true, true);
    const std::string qp = "model.layers.0.self_attn.q_proj";
    tensors.push_back(raw_u8(qp + ".weight", {8, 4}, pack_nibbles_high_first(q_codes)));
    tensors.push_back(raw_f32(qp + ".weight.absmax", {1}, {2.0f}));
    tensors.push_back(raw_f32(qp + ".weight.quant_map", {16}, q_map));
    const std::string gp = "model.layers.0.mlp.gate_proj";
    tensors.push_back(raw_u8(gp + ".weight", {16, 4}, pack_nibbles_high_first(gate_codes)));
    tensors.push_back(raw_f32(gp + ".weight.absmax", {2}, {1.0f, 0.25f}));

    const auto dir = make_case("fixture_bnb_e2e", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_ok(dir, "fixture_bnb_e2e.gguf", report, file)) return;
    check(report.quant_adapter == "bitsandbytes-nf4", "bnb e2e adapter recorded");
    std::vector<float> expected_gate(128);
    const std::vector<float>& nf4 = quant_format_adapters::bnb_nf4_codebook();
    for (size_t i = 0; i < gate_codes.size(); ++i) {
        expected_gate[i] = nf4[gate_codes[i]] * (i < 64 ? 1.0f : 0.25f);
    }
    const auto* gate = file.find_tensor("blk.0.ffn_gate.weight");
    check(gate != nullptr && vec_eq(read_wire_f32(*gate), expected_gate),
          "bnb e2e ffn_gate exact (built-in NF4 table)");
    // q: dequant then llama row permutation [0,2,1,3,4,6,5,7]
    std::vector<float> expected_q_raw(64);
    for (size_t i = 0; i < q_codes.size(); ++i) {
        expected_q_raw[i] = static_cast<float>(static_cast<int>(q_codes[i]) - 8) * 2.0f;
    }
    const float rows[] = {0, 2, 1, 3, 4, 6, 5, 7};
    std::vector<float> expected_q(64);
    for (uint64_t r = 0; r < 8; ++r) {
        std::memcpy(&expected_q[static_cast<size_t>(r * 8)],
                    &expected_q_raw[static_cast<size_t>(static_cast<uint64_t>(rows[r]) * 8)],
                    8 * sizeof(float));
    }
    const auto* q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && vec_eq(read_wire_f32(*q), expected_q),
          "bnb e2e attn_q exact (custom map + permutation)");
}

void test_fp8_e2e_qwen2() {
    const char* config =
        "{\"architectures\":[\"Qwen2ForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
        "\"vocab_size\":5,\"max_position_embeddings\":256,\"rope_theta\":1000000.0,"
        "\"tie_word_embeddings\":true,"
        "\"quantization_config\":{\"quant_method\":\"fp8\",\"activation_scheme\":\"dynamic\"}}";
    // q_proj F8_E4M3 [8,8] codes cycling {1.0, 2.0, -1.0, 0.0} with per-row scales.
    const uint8_t q_cycle[] = {0x38, 0x40, 0xB8, 0x00};
    std::vector<uint8_t> q_codes(64);
    for (size_t i = 0; i < q_codes.size(); ++i) q_codes[i] = q_cycle[i % 4];
    const float row_scales[] = {1.0f, 2.0f, 0.5f, 4.0f, 0.25f, 1.0f, 2.0f, 0.5f};
    // gate_proj direct F8_E5M2 [16,8] codes cycling {1,2,-1,3}.
    const uint8_t g_cycle[] = {0x3C, 0x40, 0xBC, 0x42};
    std::vector<uint8_t> gate_codes(128);
    for (size_t i = 0; i < gate_codes.size(); ++i) gate_codes[i] = g_cycle[i % 4];

    std::vector<RawFixture> tensors = {
        raw_f32("model.embed_tokens.weight", {5, 8}, seq(100, 40)),
        raw_f32("model.layers.0.self_attn.k_proj.weight", {8, 8}, seq(200, 64)),
        raw_f32("model.layers.0.self_attn.k_proj.bias", {8}, seq(1100, 8)),
        raw_f32("model.layers.0.self_attn.q_proj.bias", {8}, seq(1000, 8)),
        raw_f32("model.layers.0.self_attn.v_proj.weight", {8, 8}, seq(300, 64)),
        raw_f32("model.layers.0.self_attn.v_proj.bias", {8}, seq(1200, 8)),
        raw_f32("model.layers.0.self_attn.o_proj.weight", {8, 8}, seq(400, 64)),
        raw_f32("model.layers.0.self_attn.o_proj.bias", {8}, seq(1300, 8)),
        raw_f32("model.layers.0.mlp.down_proj.weight", {8, 16}, seq(600, 128)),
        raw_f32("model.layers.0.mlp.up_proj.weight", {16, 8}, seq(700, 128)),
        raw_f32("model.layers.0.input_layernorm.weight", {8}, seq(800, 8)),
        raw_f32("model.layers.0.post_attention_layernorm.weight", {8}, seq(900, 8)),
        raw_f32("model.norm.weight", {8}, seq(1000, 8)),
        raw_f32("model.layers.0.self_attn.q_proj.activation_scale", {1}, {7.0f}),
    };
    tensors.push_back(raw_bytes("model.layers.0.self_attn.q_proj.weight", {8, 8}, "F8_E4M3", q_codes));
    {
        std::vector<float> scales(row_scales, row_scales + 8);
        tensors.push_back(raw_f32("model.layers.0.self_attn.q_proj.weight_scale", {8, 1}, scales));
    }
    tensors.push_back(raw_bytes("model.layers.0.mlp.gate_proj.weight", {16, 8}, "F8_E5M2", gate_codes));

    const auto dir = make_case("fixture_fp8_e2e", config, tensors);
    quant::adapters::HfConversionReport report;
    quant::adapters::ModelWireFile file;
    if (!convert_ok(dir, "fixture_fp8_e2e.gguf", report, file)) return;
    check(report.quant_adapter == "fp8", "fp8 e2e adapter recorded");
    bool act_dropped = false;
    for (const std::string& s : report.skipped_tensors) {
        if (s.find("activation_scale") != std::string::npos) act_dropped = true;
    }
    check(act_dropped, "fp8 activation scale recorded skipped (not silently dropped)");
    const float vals[] = {1.0f, 2.0f, -1.0f, 0.0f};
    std::vector<float> expected_q(64);
    for (uint64_t r = 0; r < 8; ++r)
        for (uint64_t c = 0; c < 8; ++c)
            expected_q[static_cast<size_t>(r * 8 + c)] =
                vals[(r * 8 + c) % 4] * row_scales[r];
    const auto* q = file.find_tensor("blk.0.attn_q.weight");
    check(q != nullptr && vec_eq(read_wire_f32(*q), expected_q), "fp8 e2e attn_q exact (per-row scale)");
    const float gvals[] = {1.0f, 2.0f, -1.0f, 3.0f};
    std::vector<float> expected_gate(128);
    for (size_t i = 0; i < 128; ++i) expected_gate[i] = gvals[i % 4];
    const auto* gate = file.find_tensor("blk.0.ffn_gate.weight");
    check(gate != nullptr && vec_eq(read_wire_f32(*gate), expected_gate),
          "fp8 e2e ffn_gate exact (direct E5M2)");
}

void test_loud_failures() {
    auto expect_fail = [](const char* dir_name, const std::string& config,
                             const std::vector<RawFixture>& tensors, const char* needle,
                             const char* what) {
        const auto dir = make_case(dir_name, config, tensors);
        quant::adapters::HfConversionOptions options;
        quant::adapters::HfConversionReport report;
        quant::adapters::convert_hf_dir_to_model_wire(dir.string(), "fixture_should_fail.gguf",
                                                      options, report);
        check(!report.ok, std::string(what) + " fails conversion");
        bool named = false;
        for (const std::string& e : report.errors) {
            if (e.find(needle) != std::string::npos) named = true;
        }
        check(named, std::string(what) + " error names '" + needle + "': " +
                         (report.errors.empty() ? std::string{} : report.errors.front()));
        std::error_code ec;
        std::filesystem::remove("fixture_should_fail.gguf", ec);
    };

    std::vector<RawFixture> plain;
    append_llama_plain(plain, false, false);

    expect_fail("fixture_exl2_fail",
                "{\"architectures\":[\"LlamaForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                "\"vocab_size\":5,\"max_position_embeddings\":128,"
                "\"quantization_config\":{\"quant_method\":\"exl2\",\"bits_per_weight\":4}}",
                plain, "exl2", "exl2 config");

    expect_fail("fixture_qtip_fail",
                "{\"architectures\":[\"LlamaForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                "\"vocab_size\":5,\"max_position_embeddings\":128,"
                "\"quantization_config\":{\"quant_method\":\"qtip\",\"bits\":4}}",
                plain, "qtip", "qtip config");

    expect_fail("fixture_awq_gemv_fail",
                "{\"architectures\":[\"LlamaForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                "\"vocab_size\":5,\"max_position_embeddings\":128,"
                "\"quantization_config\":{\"quant_method\":\"awq\",\"bits\":4,\"group_size\":128,"
                "\"version\":\"gemv\"}}",
                plain, "gemv", "awq gemv config");

    expect_fail("fixture_bnb8_fail",
                "{\"architectures\":[\"LlamaForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                "\"vocab_size\":5,\"max_position_embeddings\":128,"
                "\"quantization_config\":{\"quant_method\":\"bitsandbytes\",\"load_in_8bit\":true}}",
                plain, "load_in_8bit", "bnb 8bit config");

    std::vector<RawFixture> with_trellis = plain;
    with_trellis.push_back(raw_f32("model.layers.0.self_attn.q_proj.trellis", {4}, {1, 2, 3, 4}));
    expect_fail("fixture_exl3_fail",
                "{\"architectures\":[\"LlamaForCausalLM\"],\"hidden_size\":8,\"intermediate_size\":16,"
                "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
                "\"vocab_size\":5,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-5}",
                with_trellis, "exl3", "exl3 trellis tensors");
}

} // namespace

int main() {
    test_gptq_4bit_actorder();
    test_gptq_2bit_perchannel();
    test_gptq_8bit_contiguous();
    test_gptq_3bit_bitstream();
    test_gptq_sym_and_v2_and_errors();
    test_awq_4bit_interleave();
    test_awq_2bit_and_3bit();
    test_bnb_nf4_custom_map_and_builtin();
    test_bnb_double_quant();
    test_fp8_decoders_and_scales();
    test_exl3_detection();
    test_gptq_e2e_llama();
    test_awq_e2e_qwen2();
    test_bnb_e2e_llama();
    test_fp8_e2e_qwen2();
    test_loud_failures();
    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all hf quant adapter checks passed\n");
    return 0;
}
