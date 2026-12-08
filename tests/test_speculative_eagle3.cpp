// test_speculative_eagle3.cpp - Proof that a minimal GGUF whose
// general.architecture is "eagle3" auto-detects FUSION_SPECULATIVE_TYPE_DRAFT_EAGLE3
// (engine TODO completion slice; docs/engine-todo-census.md).
#include "quant/test.h"

#include "fusion/common/fusion_speculative.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

static void push32(std::vector<uint8_t> & buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back(uint8_t((v >> (8 * i)) & 0xFF));
}
static void push64(std::vector<uint8_t> & buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back(uint8_t((v >> (8 * i)) & 0xFF));
}
static void push_str(std::vector<uint8_t> & buf, const std::string & s) {
    push64(buf, s.size());
    for (char c : s) buf.push_back(uint8_t(c));
}

// Minimal valid GGUF v3: no tensors, one kv pair (general.architecture=<arch>).
static std::string write_minimal_gguf(const std::string & path, const std::string & arch) {
    std::vector<uint8_t> buf;
    buf.push_back('G'); buf.push_back('G'); buf.push_back('U'); buf.push_back('F');
    push32(buf, 3);   // version
    push64(buf, 0);   // tensor count
    push64(buf, 1);   // kv count
    push_str(buf, "general.architecture");
    push32(buf, 8);   // value type: string
    push_str(buf, arch);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return path;
}

int main() {
    TEST_SUITE("Speculative Eagle3 Auto-Detect");

    const std::string tmp = "test_speculative_eagle3_tmp.gguf";

    // eagle3 architecture -> DRAFT_EAGLE3
    {
        write_minimal_gguf(tmp, "eagle3");
        const auto types = fusion_speculative_types_from_gguf(tmp);
        bool found = false;
        for (auto t : types) { if (t == FUSION_SPECULATIVE_TYPE_DRAFT_EAGLE3) { found = true; } }
        TEST_CHECK(found, "arch=eagle3 GGUF -> FUSION_SPECULATIVE_TYPE_DRAFT_EAGLE3");
    }

    // control: an unknown architecture stays undetected
    {
        write_minimal_gguf(tmp, "no-such-arch");
        const auto types = fusion_speculative_types_from_gguf(tmp);
        TEST_CHECK(types.empty(), "unknown architecture -> no speculative type");
    }

    // control: dflash architecture still detects DRAFT_DFLASH
    {
        write_minimal_gguf(tmp, "dflash");
        const auto types = fusion_speculative_types_from_gguf(tmp);
        bool found = false;
        for (auto t : types) { if (t == FUSION_SPECULATIVE_TYPE_DRAFT_DFLASH) { found = true; } }
        TEST_CHECK(found, "arch=dflash GGUF -> FUSION_SPECULATIVE_TYPE_DRAFT_DFLASH");
    }

    std::remove(tmp.c_str());
    return ::quant::test::TestRunner::instance().report();
}
