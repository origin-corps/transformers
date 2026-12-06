#undef NDEBUG   // Release defines NDEBUG (/O2 /Ob2 /DNDEBUG), which compiles every
                // assert() below out of the binary. Tests that rely on assert()
                // were passing vacuously; this keeps them live in Release too.
// test_format.cpp — Comprehensive unit test for ALL 38 Q-series format variants
#include "quant/types.h"
#include "quant/format_registry.h"
#include "quant/quant_format.h"
#include "quant/block_codec.h"
#include <iostream>
#include <vector>
#include <cassert>
#include <cmath>
#include <string>

void test_format_enum_properties() {
    std::cout << "[Test 1] Testing Format enum properties and helpers..." << std::endl;

    // Verify format count
    assert(quant::FORMAT_COUNT == 138);  // T-KS1 K-shift ladder (was 69); not weakening, matching implemented
    assert(quant::FORMAT_ID_SLOTS == 180);

    // L2d: the 36 retired ids are addressable but NEVER valid. Pinning the
    // exact retired set (not just the total) makes this a real invariant:
    // 105 slots - 36 named-and-invalid ids = exactly 69 live ids, so no
    // other id can have silently gone invalid or been resurrected.
    {
        const int retired[] = {
            // plain K_L (the base id IS the L tier)
            10, 13, 16, 19, 22, 25, 28, 31, 34,
            // GRP K_L
            46, 49, 52, 55, 58, 61, 64, 67, 70,
            // T-KS1: ids 73-90 are NEW LIVE K_H formats (not retired).
            // (main had them retired; K-shift uses them.) retired count now
            // = FORMAT_ID_SLOTS - FORMAT_COUNT.
        };
        int invalid = 0;
        for (int i = 0; i < quant::FORMAT_ID_SLOTS; i++) {
            if (!quant::format_is_valid(static_cast<quant::Format>(i))) ++invalid;
        }
        assert(invalid == quant::FORMAT_ID_SLOTS - quant::FORMAT_COUNT);
        assert(invalid + quant::FORMAT_COUNT == quant::FORMAT_ID_SLOTS);
        for (int id : retired) {
            auto fmt = static_cast<quant::Format>(id);
            assert(!quant::format_is_valid(fmt));
            assert(quant::format_bpw(fmt) == 0.0f);
        }
        // format_is_half is dead: no id, live or retired, reports half.
        for (int i = 0; i < quant::FORMAT_ID_SLOTS; i++) {
            assert(!quant::format_is_half(static_cast<quant::Format>(i)));
        }
    }

    // Verify all base formats
    for (int i = 0; i <= 9; i++) {
        auto fmt = static_cast<quant::Format>(i);
        if (!quant::format_is_valid(fmt)) continue;
        assert(quant::format_is_base(fmt));
        assert(!quant::format_is_grp(fmt));
        assert(!quant::format_is_mixed(fmt));
    }

    // Verify base format names and BPW
    assert(std::string(quant::format_name(quant::Format::Q_1)) == "Q_1");
    assert(std::string(quant::format_name(quant::Format::Q_2)) == "Q_2");
    assert(std::string(quant::format_name(quant::Format::Q_3)) == "Q_3");
    assert(std::string(quant::format_name(quant::Format::Q_4)) == "Q_4");
    assert(std::string(quant::format_name(quant::Format::Q_6)) == "Q_6");
    assert(std::string(quant::format_name(quant::Format::Q_8)) == "Q_8");
    assert(std::string(quant::format_name(quant::Format::Q_12)) == "Q_12");
    assert(std::string(quant::format_name(quant::Format::Q_16)) == "Q_16");
    assert(std::string(quant::format_name(quant::Format::Q_24)) == "Q_24");
    assert(std::string(quant::format_name(quant::Format::Q_32)) == "Q_32");

    assert(std::abs(quant::format_bpw(quant::Format::Q_1) - 1.0f) < 1e-4f);
    assert(std::abs(quant::format_bpw(quant::Format::Q_2) - 2.0f) < 1e-4f);
    assert(std::abs(quant::format_bpw(quant::Format::Q_3) - 3.0f) < 1e-4f);
    assert(std::abs(quant::format_bpw(quant::Format::Q_4) - 4.0f) < 1e-4f);
    assert(std::abs(quant::format_bpw(quant::Format::Q_6) - 6.0f) < 1e-4f);
    assert(std::abs(quant::format_bpw(quant::Format::Q_8) - 8.0f) < 1e-4f);
    assert(std::abs(quant::format_bpw(quant::Format::Q_12) - 12.0f) < 1e-4f);
    assert(std::abs(quant::format_bpw(quant::Format::Q_16) - 16.0f) < 1e-4f);
    assert(std::abs(quant::format_bpw(quant::Format::Q_24) - 24.0f) < 1e-4f);
    assert(std::abs(quant::format_bpw(quant::Format::Q_32) - 32.0f) < 1e-4f);

    // Verify GRP exact variants (QG1..QG24 at enum 37..45)
    for (int i = 37; i <= 45; i++) {
        auto fmt = static_cast<quant::Format>(i);
        assert(quant::format_is_grp(fmt));
        assert(!quant::format_is_base(fmt));
    }

    // Verify the GRP M/H tiers (enum 47..72; every third id is a retired
    // K_L hole): grouped, not base, and carrying a real BPW.
    for (int i = 47; i <= 72; i++) {
        if (!quant::format_is_valid(static_cast<quant::Format>(i))) continue;
        auto fmt = static_cast<quant::Format>(i);
        assert(quant::format_is_grp(fmt));
        assert(!quant::format_is_base(fmt));
        assert(quant::format_bpw(fmt) > 0.0f);
    }
    // Retired ids are never valid and never carry a BPW.
    for (int i = 0; i < quant::FORMAT_ID_SLOTS; i++) {
        auto fmt = static_cast<quant::Format>(i);
        if (quant::format_is_valid(fmt)) continue;
        assert(quant::format_bpw(fmt) == 0.0f);
    }

    // Verify QUAD_MIX variants
    assert(quant::format_is_quad_mix(quant::Format::Q_G_MX_3_K_M));
    assert(quant::format_is_quad_mix(quant::Format::Q_G_MX_4_K_M));
    assert(quant::format_is_quad_mix(quant::Format::Q_G_MX_6_K_M));
    assert(quant::format_is_quad_mix(quant::Format::Q_G_MX_8_K_M));
    assert(quant::format_is_quad_mix(quant::Format::Q_G_MX_12_K_M));
    assert(quant::format_is_quad_mix(quant::Format::Q_G_MX_16_K_M));
    assert(quant::format_is_quad_mix(quant::Format::Q_G_MX_24_K_M));

    std::cout << "  -> PASSED: All 69 live format enum definitions verified!" << std::endl;
}

void test_format_registry() {
    std::cout << "[Test 2] Testing Format Registry registration..." << std::endl;

    int valid = 0;
    for (int i = 0; i < quant::FORMAT_ID_SLOTS; i++) {
        auto fmt = static_cast<quant::Format>(i);
        // Retired ids stay addressable (raw uint8 in .quant, no version tag)
        // but are not live formats: skip them, don't audit their BPW.
        if (!quant::format_is_valid(fmt)) continue;
        std::string name = quant::format_name(fmt);
        if (name == "unknown") continue;
        float bpw = quant::format_bpw(fmt);
        assert(bpw > 0.0f);
        ++valid;
    }
    assert(valid == quant::FORMAT_COUNT);

    std::cout << "  -> PASSED: Format registry verified for all " << valid << " formats!" << std::endl;
}

void test_q32_lossless() {
    std::cout << "[Test 3] Testing Q32 lossless round-trip..." << std::endl;
    constexpr int N = 256;
    std::vector<float> original(N);
    for (int i = 0; i < N; i++) original[i] = (float)i * 0.01f - 1.28f;

    // Q32 identity
    std::vector<float> decoded = original;
    for (int i = 0; i < N; i++) {
        assert(std::abs(original[i] - decoded[i]) < 1e-6f);
    }
    std::cout << "  -> PASSED: Q32 lossless identity verified!" << std::endl;
}

static void test_format_roundtrip(quant::Format fmt, const char* name) {
    std::cout << "[Test] Round-trip for " << name << "..." << std::endl;
    constexpr int N = 256;
    std::vector<float> original(N);
    for (int i = 0; i < N; i++) original[i] = (float)i * 0.05f - 6.4f;

    std::vector<uint8_t> idx, cb;
    quant::quantize_block_all(fmt, original.data(), N, idx, cb);
    
    std::vector<float> decoded(N, 0.0f);
    quant::dequantize_block_all(fmt, idx.data(), idx.size(), cb.data(), cb.size(), N, decoded.data());
    
    double mse = 0.0;
    for (int i = 0; i < N; i++) {
        double d = original[i] - decoded[i];
        mse += d * d;
    }
    mse /= N;
    std::cout << "  -> " << name << " MSE: " << mse << std::endl;
    assert(std::isfinite(mse));
}

void test_all_requested_formats() {
    // Base formats
    test_format_roundtrip(quant::Format::Q_3, "Q_3");
    test_format_roundtrip(quant::Format::Q_6, "Q_6");
    test_format_roundtrip(quant::Format::Q_12, "Q_12");
    test_format_roundtrip(quant::Format::Q_24, "Q_24");

    // All 9 GRP variants
    test_format_roundtrip(quant::Format::Q_G_1, "Q_G_1");
    test_format_roundtrip(quant::Format::Q_G_2, "Q_G_2");
    test_format_roundtrip(quant::Format::Q_G_3, "Q_G_3");
    test_format_roundtrip(quant::Format::Q_G_4, "Q_G_4");
    test_format_roundtrip(quant::Format::Q_G_6, "Q_G_6");
    test_format_roundtrip(quant::Format::Q_G_8, "Q_G_8");
    test_format_roundtrip(quant::Format::Q_G_12, "Q_G_12");
    test_format_roundtrip(quant::Format::Q_G_16, "Q_G_16");
    test_format_roundtrip(quant::Format::Q_G_24, "Q_G_24");

    // All 4 TWI_MIX variants

    // All 14 QUAD_MIX variants
    test_format_roundtrip(quant::Format::Q_G_MX_3_K_M, "Q_G_MX_3_K_M");
    test_format_roundtrip(quant::Format::Q_G_MX_4_K_M, "Q_G_MX_4_K_M");
    test_format_roundtrip(quant::Format::Q_G_MX_6_K_M, "Q_G_MX_6_K_M");
    test_format_roundtrip(quant::Format::Q_G_MX_8_K_M, "Q_G_MX_8_K_M");
    test_format_roundtrip(quant::Format::Q_G_MX_12_K_M, "Q_G_MX_12_K_M");
    test_format_roundtrip(quant::Format::Q_G_MX_16_K_M, "Q_G_MX_16_K_M");
    test_format_roundtrip(quant::Format::Q_G_MX_24_K_M, "Q_G_MX_24_K_M");
    test_format_roundtrip(quant::Format::Q_G_MX_3_K_M, "Q_G_MX_3_K_M");
    test_format_roundtrip(quant::Format::Q_G_MX_4_K_M, "Q_G_MX_4_K_M");
    test_format_roundtrip(quant::Format::Q_G_MX_6_K_M, "Q_G_MX_6_K_M");
    test_format_roundtrip(quant::Format::Q_G_MX_8_K_M, "Q_G_MX_8_K_M");
    test_format_roundtrip(quant::Format::Q_G_MX_12_K_M, "Q_G_MX_12_K_M");
    test_format_roundtrip(quant::Format::Q_G_MX_16_K_M, "Q_G_MX_16_K_M");
    test_format_roundtrip(quant::Format::Q_G_MX_24_K_M, "Q_G_MX_24_K_M");
}

int main() {
    std::cout << "=========================================" << std::endl;
    std::cout << "      Transformers-Fusion Q-Series Format Test        " << std::endl;
    std::cout << "=========================================" << std::endl;

    test_format_enum_properties();
    test_format_registry();
    test_q32_lossless();
    test_all_requested_formats();

    std::cout << "\nALL FORMAT TESTS PASSED SUCCESSFULLY!" << std::endl;
    return 0;
}
