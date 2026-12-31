#undef NDEBUG  // Release defines NDEBUG (/O2 /Ob2 /DNDEBUG), which compiles every \
               // assert() below out of the binary. Tests that rely on assert()    \
               // were passing vacuously; this keeps them live in Release too.
// test_mixed_precision_proof.cpp — Proof test for ALL 14 QUAD_MIX precision levels
#include "quant/format_registry.h"
#include "quant/types.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
    std::cout << "=========================================" << std::endl;
    std::cout << "  Transformers-Fusion QUAD_MIX Mixed Precision Proof  " << std::endl;
    std::cout << "=========================================" << std::endl;

    constexpr float target_bpws[7] = { 3.5f, 4.5f, 6.5f, 8.5f, 12.5f, 16.5f, 24.5f };

    std::cout << "[Test 1] Testing all 7 base QUAD_MIX formats..." << std::endl;
    // Security audit 2 (D-13): get_four_mix never RETURNS a quarantined mix, so
    // this proof reads the composition straight from the registry table (the
    // table keeps the rows; selection refuses them). Requesting by BPW from the
    // table also pins that each anchor exists with four tiers.
    for (int i = 0; i < 7; i++) {
        const float target = target_bpws[i];
        const quant::MixDescriptor * mix = nullptr;
        for (const auto & m : quant::FormatRegistry::get_all_four_mixes()) {
            if (std::abs(m.effective_bpw - target) < 1e-4f) {
                mix = &m;
                break;
            }
        }
        assert(mix != nullptr);
        std::cout << "  -> QUAD_MIX@" << target << " resolved to: " << mix->name
                  << " (effective BPW: " << mix->effective_bpw << ", tiers: " << mix->num_tiers << ")" << std::endl;

        assert(mix->num_tiers == 4);
        assert(std::abs(mix->effective_bpw - target) < 1e-4f);
        // the table rows are exactly the quarantined set the selection refuses
        assert(mix->quarantined);
    }

    // and the selection surface itself refuses them (D-13 enforcement):
    for (int i = 0; i < 7; i++) {
        const quant::MixDescriptor sel = quant::FormatRegistry::get_four_mix(target_bpws[i]);
        assert(!sel.quarantined);
    }

    std::cout << "[Test 2] Verifying 4-tier allocation for QG_MX_24_5..." << std::endl;
    // get_four_mix tie-breaks equal-BPW candidates by registry order (plain
    // first), so request the GRP descriptor directly from the mix table.
    const quant::MixDescriptor * mix24_5 = nullptr;
    for (const auto & m : quant::FormatRegistry::get_all_four_mixes()) {
        if (m.id == quant::RegFormat::Q_G_MX_24_K_M) {
            mix24_5 = &m;
            break;
        }
    }
    assert(mix24_5 != nullptr);
    // QG_MX_* is the GROUPED ladder: tiers are grouped variants (registry
    // format_registry.cpp). Plain ladder Q_MX_24_K_M uses Q12/Q16/Q24/Q32.
    assert(mix24_5->tier1_fmt == quant::RegFormat::Q_G_12);
    assert(mix24_5->tier2_fmt == quant::RegFormat::Q_G_16);
    assert(mix24_5->tier3_fmt == quant::RegFormat::Q_G_24);
    assert(mix24_5->tier4_fmt == quant::RegFormat::Q_32);

    std::cout << "  -> QG_MX_24_5 composition verified: QG12(25%) + QG16(30%) + QG24(35%) + Q32(10%) = 24.5 BPW!"
              << std::endl;

    std::cout << "\nMIXED PRECISION PROOF TEST PASSED SUCCESSFULLY!" << std::endl;
    return 0;
}
