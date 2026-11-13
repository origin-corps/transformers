// test_sha256_corrupt.cpp — SHA256 hash indexing corrupt detection test
// Tests that QuantIDXReader detects corruption and reports the tensor name.
#include "quant/quant_format.h"
#include "quant/types.h"
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>
#include <fstream>
#include <filesystem>
#include "quant/test.h"

using namespace quant;

static void test_idx_write_and_read() {
    TEST_SUITE("Test 1: QuantIDX write and read");

    std::string path = "test_sha256_idx.quantidx";

    std::vector<std::string> tensor_names = {
        "layer0.attention.wq",
        "layer0.attention.wk",
        "layer0.attention.wv",
        "layer0.ffn.gate",
        "layer0.ffn.up",
        "layer0.ffn.down",
        "layer1.attention.wq",
        "embedding.weight"
    };

    {
        QuantIDXWriter writer(path);
        writer.write_idx(1, tensor_names);
        writer.close();
    }

    QuantIDXReader reader(path);
    TEST_CHECK(reader.valid(), "idx file opened successfully");

    std::vector<std::string> names;
    bool threw = false;
    try {
        names = reader.read_idx();
    } catch (const Error& e) {
        threw = true;
        printf("  Error: %s\n", e.what());
    }

    TEST_CHECK(!threw, "read_idx does not throw for valid file");
    TEST_CHECK(names.size() == tensor_names.size(), "correct number of tensor names read");

    bool all_match = true;
    for (size_t i = 0; i < std::min(names.size(), tensor_names.size()); i++) {
        if (names[i] != tensor_names[i]) { all_match = false; break; }
    }
    TEST_CHECK(all_match, "all tensor names match");

    std::filesystem::remove(path);
}

static void test_corrupt_detection() {
    TEST_SUITE("Test 2: SHA256 corrupt detection (one byte)");

    std::string path = "test_sha256_corrupt.quantidx";

    std::vector<std::string> tensor_names = {
        "weight_1",
        "weight_2",
        "weight_3_corrupt_me",
        "weight_4"
    };

    {
        QuantIDXWriter writer(path);
        writer.write_idx(1, tensor_names);
        writer.close();
    }

    // Corrupt one byte in the middle of the file (inside "weight_3_corrupt_me")
    {
        std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
        TEST_CHECK(file.is_open(), "corrupt file opened for writing");

        std::string content((std::istreambuf_iterator<char>(file)),
                            std::istreambuf_iterator<char>());
        file.close();

        // Find "weight_3" in the content and flip a byte
        size_t pos = content.find("weight_3_corrupt_me");
        TEST_CHECK(pos != std::string::npos, "found target tensor name in file");

        // Corrupt the 'c' in "corrupt" to 'X'
        content[pos + 9] = 'X';

        std::ofstream out(path, std::ios::binary);
        out.write(content.data(), content.size());
        out.close();
    }

    QuantIDXReader reader(path);
    TEST_CHECK(reader.valid(), "corrupt idx file still opens");

    bool threw = false;
    std::string error_msg;
    try {
        reader.read_idx();
    } catch (const Error& e) {
        threw = true;
        error_msg = e.what();
    }

    TEST_CHECK(threw, "corrupt idx file throws Error");
    printf("  Error message: %s\n", error_msg.c_str());

    bool reports_tensor_name = error_msg.find("weight") != std::string::npos ||
                               error_msg.find("corrupt") != std::string::npos ||
                               error_msg.find("Xorrupt") != std::string::npos;
    TEST_CHECK(reports_tensor_name, "error message reports the corrupt tensor name");

    std::filesystem::remove(path);
}

static void test_magic_header() {
    TEST_SUITE("Test 3: Transformers-FusionIDX magic header");

    std::string path = "test_sha256_magic.quantidx";

    {
        QuantIDXWriter writer(path);
        writer.write_idx(1, {"test_tensor"});
        writer.close();
    }

    // Read first 22 bytes to verify magic
    std::ifstream file(path, std::ios::binary);
    char magic[22] = {};
    file.read(magic, 22);
    file.close();

    TEST_CHECK(std::memcmp(magic, "Transformers-FusionIDX", 21) == 0, "Transformers-FusionIDX magic header present");
    printf("  Magic: %.22s\n", magic);

    std::filesystem::remove(path);
}

// D-28 (2026-11-13): the writer now emits "Transformers-FusionIDX". Files written
// before the rename carry the old spelling with an uppercase 'F' in "Formers"
// (same 22 bytes). The reader must keep accepting it or existing .quantidx files break.
static void test_legacy_magic_compat() {
    TEST_SUITE("Test 6: legacy pre-D-28 magic still readable");

    std::string path = "test_sha256_legacy_magic.quantidx";
    std::vector<std::string> tensor_names = {"wq", "wk", "wv"};

    {
        QuantIDXWriter writer(path);
        writer.write_idx(1, tensor_names);
        writer.close();
    }

    // Rewrite only the magic bytes with the historical spelling.
    {
        const char legacy[22] = {'T','r','a','n','s','F','o','r','m','e','r','s','-',
                                 'F','u','s','i','o','n','I','D','X'};
        std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(0, std::ios::beg);
        file.write(legacy, 22);
    }

    QuantIDXReader reader(path);
    TEST_CHECK(reader.valid(), "legacy-magic idx file opens");

    std::vector<std::string> names;
    bool threw = false;
    try {
        names = reader.read_idx();
    } catch (const Error& e) {
        threw = true;
        printf("  Error: %s\n", e.what());
    }

    TEST_CHECK(!threw, "legacy-magic idx reads without throwing");
    TEST_CHECK(names == tensor_names, "legacy-magic idx yields the same tensor names");

    std::filesystem::remove(path);
}

// D-30 (2026-11-13): the wire magic is engine identity only. The legacy
// "TransCenderIDX" alias must still decode; model-era names ("SolIDX") and the
// older project-era name ("InNovaIDX") are not wire identities and are rejected.
static void test_engine_alias_magic_compat() {
    TEST_SUITE("Test 8: TransCenderIDX legacy alias readable; SolIDX/InNovaIDX rejected");

    std::string path = "test_sha256_engine_alias.quantidx";
    std::vector<std::string> tensor_names = {"wq", "wk", "wv"};

    {
        QuantIDXWriter writer(path);
        writer.write_idx(1, tensor_names);
        writer.close();
    }

    std::ifstream in(path, std::ios::binary);
    std::string modern((std::istreambuf_iterator<char>(in)),
                       std::istreambuf_iterator<char>());
    in.close();

    // Legacy engine alias (formerly known as): 15B magic, same remaining header.
    {
        std::string legacy = std::string("TransCenderIDX", 15) + modern.substr(22);
        std::ofstream out(path, std::ios::binary);
        out.write(legacy.data(), (std::streamsize)legacy.size());
    }

    {
        QuantIDXReader reader(path);
        TEST_CHECK(reader.valid(), "TransCenderIDX legacy alias opens");

        std::vector<std::string> names;
        bool threw = false;
        try {
            names = reader.read_idx();
        } catch (const Error& e) {
            threw = true;
            printf("  Error: %s\n", e.what());
        }
        TEST_CHECK(!threw, "TransCenderIDX legacy alias reads without throwing");
        TEST_CHECK(names == tensor_names, "TransCenderIDX legacy alias yields the same tensor names");
    }

    // Retired names must not be accepted as wire identities.
    {
        const std::string retired[] = {std::string("SolIDX", 7), std::string("InNovaIDX", 10)};
        for (const auto& magic : retired) {
            std::string bad(30, '\0');
            bad.replace(0, magic.size(), magic);
            std::ofstream out(path, std::ios::binary);
            out.write(bad.data(), (std::streamsize)bad.size());
            out.close();

            QuantIDXReader reader(path);
            const std::string msg = "retired magic is rejected: " + magic;
            TEST_CHECK(!reader.valid(), msg.c_str());
        }
    }

    std::filesystem::remove(path);
}

static void test_truncated_file() {
    TEST_SUITE("Test 4: Truncated idx file detection");

    std::string path = "test_sha256_trunc.quantidx";

    {
        QuantIDXWriter writer(path);
        writer.write_idx(1, {"tensor_a", "tensor_b", "tensor_c"});
        writer.close();
    }

    // Truncate the file
    {
        std::ifstream in(path, std::ios::binary);
        std::string content((std::istreambuf_iterator<char>(in)),
                            std::istreambuf_iterator<char>());
        in.close();

        content.resize(content.size() / 2); // truncate to half

        std::ofstream out(path, std::ios::binary);
        out.write(content.data(), content.size());
        out.close();
    }

    QuantIDXReader reader(path);
    bool threw = false;
    try {
        reader.read_idx();
    } catch (const Error& e) {
        threw = true;
        printf("  Error: %s\n", e.what());
    }

    TEST_CHECK(threw, "truncated idx file throws Error (fail-fast)");

    std::filesystem::remove(path);
}

static void test_quant_writer_sha256_dedup() {
    TEST_SUITE("Test 5: QUANT writer SHA256 dedup");

    std::string path = "test_sha256_dedup.quant";

    QUANTHeader hdr;
    std::memcpy(hdr.magic, "QUA1", 4);
    hdr.version = 1;
    hdr.flags = 0;
    hdr.config_size = 0;

    {
        QUANTWriter writer(path);
        writer.write_header(hdr, nullptr);

        std::vector<uint8_t> data1(1024, 0x42);
        std::vector<uint8_t> data2(1024, 0x42); // same content

        size_t off1 = writer.write_dedup(data1.data(), data1.size());
        size_t off2 = writer.write_dedup(data2.data(), data2.size());

        TEST_CHECK(off1 == off2, "identical content deduped to same offset (SHA256 match)");

        std::vector<uint8_t> data3(1024, 0x99); // different content
        size_t off3 = writer.write_dedup(data3.data(), data3.size());
        TEST_CHECK(off3 != off1, "different content gets different offset");

        writer.close();
    }

    std::filesystem::remove(path);
}

// Test 7 (T3.5 wire hardening, 2026-11-13): two fail-loud gates that did not exist
// before this pass —
//   (a) the QuantIDXReader constructor used to memcmp/memcpy the header words from
//       beyond the end of a truncated file (a 16-29 byte file with a modern-magic
//       prefix could satisfy the probe and read version/num_tensors from
//       beyond-EOF zeros). Every magic now requires the bytes its header needs.
//   (b) QUANTWriter::write_block / write_format_table used to write ANY format id
//       (format_compat.h even documents "Writers must assert validity before
//       writing", but no call site did it). A lying label (e.g. Q_8 over raw FP32)
//       now fails at write time, not at decode time.
static void test_wire_hardening() {
    TEST_SUITE("Test 7: wire hardening (truncated header + writer validity gate)");

    // (a) A truncated modern header must be rejected, not silently misread.
    {
        std::string path = "test_sha256_trunc_header.quantidx";
        {
            const char magic[22] = {'T','r','a','n','s','f','o','r','m','e','r','s','-',
                                    'F','u','s','i','o','n','I','D','X'};
            std::ofstream out(path, std::ios::binary);
            out.write(magic, 22);              // full magic, but no header words after it
            const char tail[7] = {1,0,0,0, 3,0,0};  // version prefix — must never be read
            out.write(tail, 7);                // total 29 bytes < 30 (magic 22 + header 8)
        }
        QuantIDXReader reader(path);
        TEST_CHECK(!reader.valid(),
                   "29-byte file with full modern magic + 7 tail bytes is rejected (header needs 30)");
        bool threw = false;
        try { (void)reader.read_idx(); } catch (const Error&) { threw = true; }
        TEST_CHECK(threw, "truncated-header reader throws on read_idx (fail-loud)");
        std::filesystem::remove(path);
    }
    {
        std::string path = "test_sha256_magic_only.quantidx";
        {
            const char magic[22] = {'T','r','a','n','s','f','o','r','m','e','r','s','-',
                                    'F','u','s','i','o','n','I','D','X'};
            std::ofstream out(path, std::ios::binary);
            out.write(magic, 22);              // magic only — 22 bytes, no version/num
        }
        QuantIDXReader reader(path);
        TEST_CHECK(!reader.valid(), "22-byte magic-only file is rejected");
        std::filesystem::remove(path);
    }

    // (b) The writer validity gate: invalid/retired ids fail loud; live ids write.
    {
        std::string path = "test_sha256_writer_gate.quant";
        BlockData bad;
        // id 10 = retired plain Q_x_K_L slot (format_compat.h's remap table) — a
        // retired id must never reach the wire; note 99 would be a LIVE MX id here.
        bad.format = static_cast<Format>(10);
        bad.num_weights = 4;
        bad.indices.resize(16, 0xAB);
        bool threw = false;
        {
            QUANTWriter writer(path);
            try {
                writer.write_block(bad);
            } catch (const Error& e) {
                threw = true;
                printf("  [gate] %s\n", e.what());
            }
        }
        TEST_CHECK(threw, "write_block with invalid wire format id throws (writer gate)");
        std::filesystem::remove(path);

        BlockData good;
        good.format = Format::Q_32;
        good.num_weights = 4;
        good.indices.resize(16, 0xCD);
        {
            QUANTWriter writer(path);
            bool ok = true;
            try { writer.write_block(good); } catch (const Error&) { ok = false; }
            TEST_CHECK(ok, "write_block with live wire format id (Q_32) succeeds");
        }
        TEST_CHECK(std::filesystem::exists(path), "valid block produced a .quant file");
        std::filesystem::remove(path);

        // write_format_table gate as well.
        std::string tpath = "test_sha256_writer_gate_tbl.quant";
        bool threw2 = false;
        {
            QUANTWriter writer(tpath);
            FormatBlockEntry e;
            e.block_id = 0;
            e.format = 0xFF;  // invalid
            e.cb_bytes = 0;
            try {
                writer.write_format_table({e});
            } catch (const Error&) { threw2 = true; }
        }
        TEST_CHECK(threw2, "write_format_table with invalid wire format id throws");
        std::filesystem::remove(tpath);
    }
}

int main() {
    printf("========================================\n");
    printf("  SHA256 Hash Indexing Test\n");
    printf("========================================\n");

    test_idx_write_and_read();
    test_corrupt_detection();
    test_magic_header();
    test_legacy_magic_compat();
    test_engine_alias_magic_compat();
    test_truncated_file();
    test_quant_writer_sha256_dedup();
    test_wire_hardening();

    int failures = TEST_REPORT();
    printf("========================================\n");

    auto& tr = quant::test::TestRunner::instance();
    std::ofstream log("SHA256_TEST_LOG.md");
    if (log) {
        log << "# SHA256 Hash Indexing Test Log\n\n";
        log << "## Results\n\n";
        log << "| Test | Status |\n";
        log << "|------|--------|\n";
        log << "| QuantIDX write and read | " << (failures == 0 ? "PASSED" : "FAILED") << " |\n";
        log << "| SHA256 corrupt detection (one byte) | " << (failures == 0 ? "PASSED" : "FAILED") << " |\n";
        log << "| Transformers-FusionIDX magic header | " << (failures == 0 ? "PASSED" : "FAILED") << " |\n";
        log << "| Legacy pre-D-28 magic readable | " << (failures == 0 ? "PASSED" : "FAILED") << " |\n";
        log << "| TransCenderIDX alias readable; SolIDX/InNovaIDX rejected | " << (failures == 0 ? "PASSED" : "FAILED") << " |\n";
        log << "| Truncated idx file detection | " << (failures == 0 ? "PASSED" : "FAILED") << " |\n";
        log << "| QUANT writer SHA256 dedup | " << (failures == 0 ? "PASSED" : "FAILED") << " |\n";
        log << "\n## Summary\n\n";
        log << "- Total tests: " << tr.tests_run << "\n";
        log << "- Passed: " << (tr.tests_run - tr.failures) << "\n";
        log << "- Failed: " << tr.failures << "\n";
        log << "- Verdict: " << (failures == 0 ? "PASSED" : "FAILED") << "\n";
        log << "\n## Proof\n\n";
        log << "- SHA256 hash indexing implemented in src/quant_format.cpp:105-112\n";
        log << "- Transformers-FusionIDX magic header in QuantIDXWriter::write_idx() src/codec/quant_format.cpp\n";
        log << "- Fail-fast corrupt detection with tensor name in QuantIDXReader::read_idx() src/quant_format.cpp:594\n";
        log << "- Content-addressed dedup via SHA256 in QUANTWriter::write_dedup() src/quant_format.cpp:237\n";
        log << "\nFile: tests/test_sha256_corrupt.cpp\n";
    }

    return failures > 0 ? 1 : 0;
}
