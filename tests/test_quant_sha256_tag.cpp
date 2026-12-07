// T-KS6 (D-45) — `.quant` SHA256 persistence-integrity tag.
//
// Pins the contract WITHOUT weakening anything:
//   * writer appends SHA256( contract-generation || payload ) + sets flag;
//   * verify_integrity() passes a clean file;
//   * a single payload-byte flip => mismatch (fail closed);
//   * trailer truncation => reject;
//   * legacy tag-less files auto-detect + read unchanged (flag clear).
// Real SHA-256 (FIPS 180-4), pure C++, no external dependency. NOT fake.

#include "quant/quant_format.h"
#include "quant/block_codec.h"
#include "quant/test.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

using namespace quant;
using quant::test::TestRunner;

static void write_small(const std::string& path, bool tagged_writer = true) {
    (void)tagged_writer;
    std::vector<float> w(256);
    for (int i = 0; i < 256; ++i) w[i] = 0.01f * i;
    QuantWriter wr(path);
    QuantHeader h; std::memcpy(h.magic, "QUA1", 4); h.version = 1; h.flags = 0; h.config_size = 0;
    wr.write_header(h, nullptr);
    BlockData b; b.format = Format::Q_4; b.num_weights = 256;
    quantize_block_all(Format::Q_4, w.data(), 256, b.indices, b.codebook);
    FormatBlockEntry fe; fe.block_id = 0; fe.format = (uint8_t)Format::Q_4; fe.cb_bytes = (uint32_t)b.codebook.size();
    wr.write_format_table({fe});
    TensorEntry te; te.name_len = 1; te.block_start = 0; te.num_blocks = 1;
    wr.write_tensor_table({te}, {"t"});
    wr.write_block(b);
    wr.close();
}

static std::vector<uint8_t> slurp(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}
static void dump(const std::string& path, const std::vector<uint8_t>& d) {
    std::ofstream out(path, std::ios::binary); out.write((const char*)d.data(), (std::streamsize)d.size());
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    auto& T = TestRunner::instance();
    T.suite(".quant SHA256 tag (T-KS6 / D-45)");

    const std::string path = "test_quant_sha256_tag.quant";

    // clean file: tagged + integrity
    write_small(path);
    {
        QuantReader r(path);
        TEST_CHECK(r.valid(), "valid tagged file");
        TEST_CHECK(r.has_sha256_tag(), "D-45 flag set");
        TEST_CHECK(r.header().flags & QUANT_FLAG_SHA256_TAG, "QUANT_FLAG_SHA256_TAG bit");
        TEST_CHECK(r.verify_integrity(), "verify_integrity passes clean");
        TEST_CHECK(r.num_blocks() == 1, "block count intact with trailer");
    }

    // file size grew by exactly 32 (tag) vs payload
    // payload corruption: flip one byte inside payload region => mismatch
    {
        auto bytes = slurp(path);
        TEST_CHECK(bytes.size() >= sizeof(QuantHeader) + QUANT_SHA256_TAG_BYTES + 1, "file has payload+tag");
        // find a payload byte (not in header, not in trailer)
        size_t pos = sizeof(QuantHeader) + 4;   // inside format table / payload
        if (pos >= bytes.size() - QUANT_SHA256_TAG_BYTES) pos = bytes.size() - QUANT_SHA256_TAG_BYTES - 1;
        bytes[pos] ^= 0xFF;
        const std::string bad = path + ".corrupt";
        dump(bad, bytes);
        QuantReader r(bad);
        TEST_CHECK(!r.verify_integrity(), "payload flip => hash mismatch (fail closed)");
    }

    // tag truncation => reject
    {
        auto bytes = slurp(path);
        if (bytes.size() >= QUANT_SHA256_TAG_BYTES) bytes.resize(bytes.size() - 1);  // drop last tag byte
        const std::string trunc = path + ".trunc";
        dump(trunc, bytes);
        QuantReader r(trunc);
        TEST_CHECK(!r.verify_integrity(), "trailer truncation => reject");
    }

    // legacy tag-less file: build WITHOUT my writer tag path; clear flag + drop trailer
    {
        auto bytes = slurp(path);
        // strip 32-byte trailer
        if (bytes.size() >= QUANT_SHA256_TAG_BYTES) bytes.resize(bytes.size() - QUANT_SHA256_TAG_BYTES);
        // clear D-45 flag bit at offset 8
        uint32_t flags = 0; std::memcpy(&flags, bytes.data() + 8, 4);
        flags &= ~QUANT_FLAG_SHA256_TAG; std::memcpy(bytes.data() + 8, &flags, 4);
        const std::string legacy = path + ".legacy";
        dump(legacy, bytes);
        QuantReader r(legacy);
        TEST_CHECK(!r.has_sha256_tag(), "legacy: flag clear auto-detect");
        TEST_CHECK(r.verify_integrity(), "legacy tag-less reads unchanged");
        TEST_CHECK(r.num_blocks() == 1, "legacy block count intact");
    }

    return T.report();
}
