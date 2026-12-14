// QuantMagic container v1 (spec QUANTMAGIC-SPEC-2026-12-10.md).
//
// Pins the contract WITHOUT weakening anything:
//   * QuantMagic (QMGC) write -> read round-trip, payload byte-identical;
//   * legacy QUA1 files still read through the same reader;
//   * bad magic / truncated prefix / total_len mismatch / future major
//     version all fail closed (valid()==false);
//   * cell table round-trips per-format codec generation + counts;
//   * D-45 SHA256 tag verifies on QuantMagic files and fails on a flip.
//
// Real SHA-256 (FIPS 180-4), pure C++, no external dependency. NOT fake.

#include "quant/quant_format.h"
#include "quant/block_codec.h"
#include "quant/test.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

using namespace quant;
using quant::test::TestRunner;

static void write_small(const std::string& path, bool quantmagic, bool cell_table) {
    std::vector<float> w(256);
    for (int i = 0; i < 256; ++i) w[i] = 0.01f * i;
    QuantWriter wr(path);
    if (quantmagic) wr.set_quantmagic(true);
    QuantHeader h; std::memcpy(h.magic, "QUA1", 4); h.version = 1; h.flags = 0; h.config_size = 0;
    wr.write_header(h, nullptr);
    if (cell_table) {
        QuantCellRecord c{};
        c.format_id = (uint8_t)Format::Q_4;
        c.codec_gen = 0;
        c.reserved = 0;
        c.block_count = 1;
        BlockData probe; probe.format = Format::Q_4; probe.num_weights = 256;
        quantize_block_all(Format::Q_4, w.data(), 256, probe.indices, probe.codebook);
        c.payload_bytes = (uint32_t)(probe.codebook.size() + probe.indices.size());
        c.reserved2 = 0;
        wr.write_cell_table({c});
    }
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

static bool tensor_matches(const Tensor& t, const std::vector<float>& expect) {
    if (t.data() == nullptr) return false;
    const size_t n = expect.size();
    if (t.numel() < (int64_t)n) return false;
    const float* p = static_cast<const float*>(t.data());
    // Q_4 dequantizes with the block scale; error is bounded by scale/levels.
    // 1.0f tolerance: generous for a 4-bit ramp test, still catches garbage.
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(p[i] - expect[i]);
        if (!std::isfinite(p[i]) || d > 1.0f) return false;
    }
    return true;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    auto& T = TestRunner::instance();
    T.suite("QuantMagic container (spec 2026-12-10)");

    std::vector<float> w(256);
    for (int i = 0; i < 256; ++i) w[i] = 0.01f * i;

    const std::string qm = "test_quantmagic.quant";
    const std::string qm_cells = "test_quantmagic_cells.quant";
    const std::string legacy = "test_quantmagic_legacy.quant";

    // --- QuantMagic round-trip -------------------------------------------
    write_small(qm, true, false);
    {
        QuantReader r(qm);
        TEST_CHECK(r.valid(), "QuantMagic file valid");
        TEST_CHECK(r.is_quantmagic(), "sniffed as QuantMagic");
        TEST_CHECK(r.quantmagic_version() == QUANTMAGIC_VERSION, "version == v1 packed");
        TEST_CHECK(r.header().flags & QUANT_FLAG_QUANTMAGIC, "QuantHeader QUANTMAGIC bit set");
        // Collision regression (2026-12-13): QuantMagic header bit must NOT
        // alias QUANT_FLAG_WIRE_SECTION (quant_wire reader keys off bit1).
        TEST_CHECK((r.header().flags & QUANT_FLAG_WIRE_SECTION) == 0,
                   "QuantMagic file does not set WIRE_SECTION bit");
        TEST_CHECK(QUANT_FLAG_QUANTMAGIC != QUANT_FLAG_WIRE_SECTION,
                   "flag bits are distinct constants");
        TEST_CHECK(r.has_sha256_tag(), "D-45 tag present on QuantMagic file");
        TEST_CHECK(r.verify_integrity(), "verify_integrity passes clean QuantMagic");
        TEST_CHECK(r.num_blocks() == 1, "block count intact");
        TEST_CHECK(r.cell_table().empty(), "no cell table when not written");
        TEST_CHECK(r.codec_gen(Format::Q_4) == 0, "legacy gen 0 without cell table");
        Tensor t = r.read_tensor("t");
        TEST_CHECK(tensor_matches(t, w), "tensor round-trip (QuantMagic)");
    }

    // --- Legacy QUA1 still reads -------------------------------------------
    write_small(legacy, false, false);
    {
        QuantReader r(legacy);
        TEST_CHECK(r.valid(), "legacy QUA1 file still valid");
        TEST_CHECK(!r.is_quantmagic(), "legacy sniffed as non-QuantMagic");
        TEST_CHECK(r.verify_integrity(), "legacy integrity ok");
        Tensor t = r.read_tensor("t");
        TEST_CHECK(tensor_matches(t, w), "tensor round-trip (legacy)");
    }

    // --- Payload byte-identical after the prefix ---------------------------
    {
        auto a = slurp(legacy);
        auto b = slurp(qm);
        TEST_CHECK(b.size() == a.size() + QUANTMAGIC_PREFIX_BYTES,
                   "QuantMagic file = legacy + 24-byte prefix");
        bool same = b.size() >= QUANTMAGIC_PREFIX_BYTES + a.size();
        if (same) {
            // QuantHeader.quantmagic flag byte differs (expected); compare
            // from config onward: prefix+16 header, flags at +8 within header.
            const size_t off = QUANTMAGIC_PREFIX_BYTES;
            for (size_t i = 0; i < a.size(); ++i) {
                if (i >= 8 && i < 12) continue; // flags word carries QUANTMAGIC bit
                if (a[i] != b[off + i]) { same = false; break; }
            }
        }
        TEST_CHECK(same, "payload bytes identical modulo QUANTMAGIC flag bit");
    }

    // --- Cell table round-trip ---------------------------------------------
    write_small(qm_cells, true, true);
    {
        QuantReader r(qm_cells);
        TEST_CHECK(r.valid(), "QuantMagic+cell table valid");
        TEST_CHECK(r.cell_table().size() == 1, "one cell record");
        if (!r.cell_table().empty()) {
            const auto& c = r.cell_table()[0];
            TEST_CHECK(c.format_id == (uint8_t)Format::Q_4, "cell format_id == Q_4");
            TEST_CHECK(c.codec_gen == 0, "cell codec_gen == 0 (legacy)");
            TEST_CHECK(c.block_count == 1, "cell block_count == 1");
            TEST_CHECK(c.payload_bytes > 0, "cell payload_bytes recorded");
        }
        TEST_CHECK(r.codec_gen(Format::Q_4) == 0, "codec_gen(Q_4) from cell table");
        TEST_CHECK(r.verify_integrity(), "cell-table file SHA256 verifies (table hashed)");
        Tensor t = r.read_tensor("t");
        TEST_CHECK(tensor_matches(t, w), "tensor round-trip (cell table)");
    }

    // --- Fail-closed cases ---------------------------------------------------
    // bad magic
    {
        auto bytes = slurp(qm);
        bytes[0] = 'X';
        const std::string bad = qm + ".badmagic";
        dump(bad, bytes);
        QuantReader r(bad);
        TEST_CHECK(!r.valid(), "bad magic => invalid (fail closed)");
    }
    // truncated prefix (header_len beyond EOF)
    {
        auto bytes = slurp(qm);
        uint32_t hlen = 0x7FFFFFFFu;
        std::memcpy(bytes.data() + 8, &hlen, 4);
        const std::string bad = qm + ".trunchlen";
        dump(bad, bytes);
        QuantReader r(bad);
        TEST_CHECK(!r.valid(), "oversize header_len => invalid");
    }
    // total_len mismatch
    {
        auto bytes = slurp(qm);
        uint64_t wrong = 12345;
        std::memcpy(bytes.data() + 16, &wrong, 8);
        const std::string bad = qm + ".badtotlen";
        dump(bad, bytes);
        QuantReader r(bad);
        TEST_CHECK(!r.valid(), "total_len mismatch => invalid");
    }
    // future major version
    {
        auto bytes = slurp(qm);
        uint32_t ver = (2u << 22);
        std::memcpy(bytes.data() + 4, &ver, 4);
        const std::string bad = qm + ".futurever";
        dump(bad, bytes);
        QuantReader r(bad);
        TEST_CHECK(!r.valid(), "version major > supported => invalid (fail closed)");
    }
    // cell-table flag but truncated table
    {
        auto bytes = slurp(qm_cells);
        // corrupt the cell count to a huge value -> table runs past EOF
        uint32_t huge = 0x3FFFFFFFu;
        std::memcpy(bytes.data() + QUANTMAGIC_PREFIX_BYTES + sizeof(QuantHeader), &huge, 4);
        const std::string bad = qm_cells + ".badcells";
        dump(bad, bytes);
        QuantReader r(bad);
        TEST_CHECK(!r.valid(), "truncated cell table => invalid");
    }
    // payload flip on QuantMagic file => SHA256 mismatch
    {
        auto bytes = slurp(qm);
        const size_t pos = QUANTMAGIC_PREFIX_BYTES + sizeof(QuantHeader) + 4;
        bytes[pos] ^= 0xFF;
        const std::string bad = qm + ".flip";
        dump(bad, bytes);
        QuantReader r(bad);
        TEST_CHECK(r.valid(), "payload flip still structurally valid");
        TEST_CHECK(!r.verify_integrity(), "payload flip => SHA256 mismatch (fail closed)");
    }

    return T.report();
}
