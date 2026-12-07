// test_wire_edge_cases.cpp — C++20 equivalents of the upstream wire
// (gguf-py) reader/writer python tests' edge cases, complementing
// test_model_wire.cpp (basic v2/v3 round-trip): every array element type
// (incl. empty arrays and bool arrays), boundary alignments 1..256,
// zero-tensor / zero-metadata files, 0-dimension and 4-dimension tensors,
// embedded-NUL and unicode string values, non-finite floats, writer
// rejection of duplicate/empty keys and mismatched array elements, and
// raw-crafted corrupt files the reader must reject (bad magic/version,
// bad type codes, over-long strings/arrays, non-u32 alignment metadata,
// truncated tensor payloads).
#include "adapters/model_wire.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

int failures = 0;
void check(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

using quant::adapters::ModelWireFile;
using quant::adapters::ModelWireIoResult;
using quant::adapters::ModelWireTensor;
using quant::adapters::ModelWireValue;
using quant::adapters::ModelWireValueType;

bool float_eq(double a, double b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    return a == b;
}

bool value_equal(const ModelWireValue & a, const ModelWireValue & b) {
    if (a.type != b.type || a.element_type != b.element_type) return false;
    if (a.type == ModelWireValueType::Array) {
        if (a.array_value.size() != b.array_value.size()) return false;
        for (size_t i = 0; i < a.array_value.size(); ++i) {
            if (!value_equal(a.array_value[i], b.array_value[i])) return false;
        }
        return true;
    }
    if (a.type == ModelWireValueType::Float32 || a.type == ModelWireValueType::Float64) {
        return float_eq(a.float_value, b.float_value);
    }
    if (a.type == ModelWireValueType::String) return a.string_value == b.string_value;
    if (a.type == ModelWireValueType::Bool) return a.bool_value == b.bool_value;
    if (a.unsigned_value != b.unsigned_value || a.signed_value != b.signed_value) return false;
    return true;
}

bool files_equal(const ModelWireFile & expected, const ModelWireFile & got, const char * label) {
    bool ok = got.version == expected.version && got.alignment == expected.alignment &&
              got.metadata.size() == expected.metadata.size() && got.tensors.size() == expected.tensors.size();
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s header mismatch (ver %u/%u align %u/%u kv %zu/%zu tensors %zu/%zu)\n",
                     label, got.version, expected.version, got.alignment, expected.alignment,
                     got.metadata.size(), expected.metadata.size(), got.tensors.size(), expected.tensors.size());
        return false;
    }
    for (size_t i = 0; i < expected.metadata.size(); ++i) {
        if (expected.metadata[i].first != got.metadata[i].first ||
            !value_equal(expected.metadata[i].second, got.metadata[i].second)) {
            std::fprintf(stderr, "FAIL: %s metadata mismatch: %s\n", label, expected.metadata[i].first.c_str());
            return false;
        }
    }
    for (size_t i = 0; i < expected.tensors.size(); ++i) {
        const auto & e = expected.tensors[i];
        const auto & g = got.tensors[i];
        if (e.name != g.name || e.dimensions != g.dimensions || e.data_type != g.data_type || e.bytes != g.bytes) {
            std::fprintf(stderr, "FAIL: %s tensor mismatch: %s\n", label, e.name.c_str());
            return false;
        }
    }
    return true;
}

void roundtrip(const ModelWireFile & file, const char * path, const char * label) {
    ModelWireIoResult io;
    quant::adapters::write_model_wire_file(path, file, io);
    check(io.ok, (std::string(label) + " write: " + io.error).c_str());
    if (!io.ok) return;
    ModelWireFile got;
    quant::adapters::read_model_wire_file(path, got, io);
    check(io.ok, (std::string(label) + " read: " + io.error).c_str());
    if (!io.ok) return;
    check(files_equal(file, got, label), label);
}

ModelWireTensor tensor(const char * name, std::vector<uint64_t> dims, uint32_t type, size_t nbytes, uint8_t seed) {
    ModelWireTensor t;
    t.name = name;
    t.dimensions = std::move(dims);
    t.data_type = type;
    t.bytes.resize(nbytes);
    for (size_t i = 0; i < nbytes; ++i) t.bytes[i] = static_cast<uint8_t>(seed + i);
    return t;
}

// ---- raw-crafting helpers (build corrupt/edge files byte by byte) -------

void put_u32(std::vector<uint8_t> & out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}
void put_u64(std::vector<uint8_t> & out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}
void put_str(std::vector<uint8_t> & out, const std::string & s) {
    put_u64(out, s.size());
    out.insert(out.end(), s.begin(), s.end());
}
std::vector<uint8_t> raw_header(uint32_t version, uint64_t n_tensors, uint64_t n_kv) {
    std::vector<uint8_t> out = {'G', 'G', 'U', 'F'};
    put_u32(out, version);
    put_u64(out, n_tensors);
    put_u64(out, n_kv);
    return out;
}
bool write_raw(const char * path, const std::vector<uint8_t> & bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(f);
}
void check_read_rejects(const char * path, const char * label) {
    ModelWireFile got;
    ModelWireIoResult io;
    quant::adapters::read_model_wire_file(path, got, io);
    check(!io.ok, label);
}

} // namespace

int main() {
    // -- every array element type, empty arrays, boundary scalars --------
    {
        ModelWireFile f;
        f.version = 3;
        f.alignment = 32;
        f.metadata.emplace_back("general.alignment", ModelWireValue::make_uint32(32));
        f.metadata.emplace_back("a.u8", ModelWireValue::make_uint8_array({0, 255}));
        f.metadata.emplace_back("a.i8", ModelWireValue::make_int8_array({-128, 127}));
        f.metadata.emplace_back("a.u16", ModelWireValue::make_uint16_array({0, 65535}));
        f.metadata.emplace_back("a.i16", ModelWireValue::make_int16_array({-32768, 32767}));
        f.metadata.emplace_back("a.u32", ModelWireValue::make_uint32_array({0u, 4294967295u}));
        f.metadata.emplace_back("a.i32", ModelWireValue::make_int32_array({-2147483647 - 1, 2147483647}));
        const double inf = std::numeric_limits<double>::infinity();
        f.metadata.emplace_back("a.u64", ModelWireValue::make_uint64_array({0ull, 18446744073709551615ull}));
        f.metadata.emplace_back("a.i64", ModelWireValue::make_int64_array({-9223372036854775807ll - 1, 9223372036854775807ll, 0}));
        f.metadata.emplace_back("a.f32", ModelWireValue::make_float32_array({0.0f, -0.0f, 1.5f}));
        f.metadata.emplace_back("a.f64", ModelWireValue::make_float64_array({-2.5, inf}));
        f.metadata.emplace_back("a.bool", ModelWireValue::make_bool_array({true, false, true}));
        f.metadata.emplace_back("a.empty_u32", ModelWireValue::make_uint32_array({}));
        f.metadata.emplace_back("a.empty_str", ModelWireValue::make_string_array({}));
        f.metadata.emplace_back("a.empty_bool", ModelWireValue::make_bool_array({}));
        f.metadata.emplace_back("s.false", ModelWireValue::make_bool(false));
        f.metadata.emplace_back("s.f32_inf", ModelWireValue::make_float32(-static_cast<float>(inf)));
        f.metadata.emplace_back("s.f64_nan", ModelWireValue::make_float64(std::numeric_limits<double>::quiet_NaN()));
        f.metadata.emplace_back("s.unicode", ModelWireValue::make_string("h\xC3\xA9llo \xE2\x82\xAC \xF0\x9F\x98\x80"));
        f.metadata.emplace_back("s.nul", ModelWireValue::make_string(std::string("a\0b", 3)));
        f.metadata.emplace_back("s.long", ModelWireValue::make_string(std::string(10000, 'x')));
        f.metadata.emplace_back("s.empty", ModelWireValue::make_string(""));
        f.tensors.push_back(tensor("t.f32", {5}, 0, 20, 1));
        roundtrip(f, "alt_wire_arrays.gguf", "arrays");
    }

    // -- boundary alignments ---------------------------------------------
    for (uint32_t alignment : {1u, 16u, 32u, 256u}) {
        ModelWireFile f;
        f.version = 3;
        f.alignment = alignment;
        f.metadata.emplace_back("general.alignment", ModelWireValue::make_uint32(alignment));
        f.metadata.emplace_back("k", ModelWireValue::make_string("v"));
        f.tensors.push_back(tensor("a", {1}, 0, 4, 7));     // tiny, forces padding
        f.tensors.push_back(tensor("b", {3}, 0, 12, 40));   // unaligned size
        f.tensors.push_back(tensor("c", {32}, 8, 34, 90));  // Q8_0-sized block tensor
        const std::string path = "alt_wire_align" + std::to_string(alignment) + ".gguf";
        roundtrip(f, path.c_str(), "alignment");
    }

    // -- zero-tensor / zero-metadata shapes ------------------------------
    {
        ModelWireFile f;
        f.version = 2;
        f.alignment = 32;
        f.metadata.emplace_back("general.alignment", ModelWireValue::make_uint32(32));
        roundtrip(f, "alt_wire_notensors.gguf", "no-tensors");

        ModelWireFile empty;
        empty.version = 3;
        empty.alignment = 32; // no alignment metadata: reader defaults to 32
        roundtrip(empty, "alt_wire_empty.gguf", "empty");
    }

    // -- tensor shapes: 0-dim scalar, 4-dim, unknown-type last tensor ----
    {
        ModelWireFile f;
        f.version = 3;
        f.alignment = 32;
        f.metadata.emplace_back("general.alignment", ModelWireValue::make_uint32(32));
        f.tensors.push_back(tensor("scalar", {}, 0, 4, 3));
        f.tensors.push_back(tensor("quad", {2, 3, 4, 5}, 0, 480, 5));
        // Unknown data-type code: payload is sliced to EOF for the last
        // tensor (documented reader fallback in model_wire.cpp).
        f.tensors.push_back(tensor("raw_unknown", {7}, 99, 13, 200));
        roundtrip(f, "alt_wire_shapes.gguf", "shapes");
    }

    // -- writer rejections -------------------------------------------------
    {
        ModelWireIoResult io;
        ModelWireFile dup_kv;
        dup_kv.metadata.emplace_back("k", ModelWireValue::make_uint32(1));
        dup_kv.metadata.emplace_back("k", ModelWireValue::make_uint32(2));
        quant::adapters::write_model_wire_file("alt_wire_dupkv.gguf", dup_kv, io);
        check(!io.ok, "writer rejects duplicate metadata key");

        ModelWireFile empty_kv;
        empty_kv.metadata.emplace_back("", ModelWireValue::make_uint32(1));
        quant::adapters::write_model_wire_file("alt_wire_emptykv.gguf", empty_kv, io);
        check(!io.ok, "writer rejects empty metadata key");

        ModelWireFile zero_dim;
        zero_dim.tensors.push_back(tensor("z", {4, 0}, 0, 0, 0));
        quant::adapters::write_model_wire_file("alt_wire_zerodim.gguf", zero_dim, io);
        check(!io.ok, "writer rejects zero tensor dimension");

        ModelWireFile five_dim;
        five_dim.tensors.push_back(tensor("z", {1, 1, 1, 1, 1}, 0, 4, 0));
        quant::adapters::write_model_wire_file("alt_wire_5dim.gguf", five_dim, io);
        check(!io.ok, "writer rejects 5-dimension tensor");

        ModelWireFile mismatch;
        ModelWireValue arr = ModelWireValue::make_uint32_array({1, 2});
        arr.array_value.push_back(ModelWireValue::make_string("bogus")); // element type mismatch
        mismatch.metadata.emplace_back("a", arr);
        quant::adapters::write_model_wire_file("alt_wire_mismatch.gguf", mismatch, io);
        check(!io.ok, "writer rejects array element type mismatch");

        ModelWireFile align_zero;
        align_zero.alignment = 0;
        quant::adapters::write_model_wire_file("alt_wire_align0.gguf", align_zero, io);
        check(!io.ok, "writer rejects zero alignment");
    }

    // -- raw-crafted reader rejections -------------------------------------
    {
        {   // bad magic (file padded past the 24-byte minimum)
            std::vector<uint8_t> raw = {'X', 'X', 'X', 'X'};
            put_u32(raw, 3);
            put_u64(raw, 0);
            put_u64(raw, 0);
            raw.resize(32, 0);
            check(write_raw("alt_wire_raw_badmagic.gguf", raw), "raw badmagic written");
            check_read_rejects("alt_wire_raw_badmagic.gguf", "reader rejects bad magic");
        }
        for (uint32_t version : {1u, 4u, 9u}) {
            const auto raw = raw_header(version, 0, 0);
            check(write_raw("alt_wire_raw_version.gguf", raw), "raw version written");
            check_read_rejects("alt_wire_raw_version.gguf", "reader rejects unsupported version");
        }
        {   // invalid metadata value type code 99
            auto raw = raw_header(3, 0, 1);
            put_str(raw, "k");
            put_u32(raw, 99);
            check(write_raw("alt_wire_raw_badtype.gguf", raw), "raw badtype written");
            check_read_rejects("alt_wire_raw_badtype.gguf", "reader rejects bad metadata type code");
        }
        {   // invalid array element type code 99
            auto raw = raw_header(3, 0, 1);
            put_str(raw, "k");
            put_u32(raw, 9);  // Array
            put_u32(raw, 99); // element code
            put_u64(raw, 0);
            check(write_raw("alt_wire_raw_badarr.gguf", raw), "raw badarr written");
            check_read_rejects("alt_wire_raw_badarr.gguf", "reader rejects bad array element code");
        }
        {   // array element code = Array (nested arrays are invalid)
            auto raw = raw_header(3, 0, 1);
            put_str(raw, "k");
            put_u32(raw, 9);
            put_u32(raw, 9);
            put_u64(raw, 0);
            check(write_raw("alt_wire_raw_nested.gguf", raw), "raw nested written");
            check_read_rejects("alt_wire_raw_nested.gguf", "reader rejects nested array element code");
        }
        {   // array count far beyond remaining bytes
            auto raw = raw_header(3, 0, 1);
            put_str(raw, "k");
            put_u32(raw, 9);
            put_u32(raw, 4); // u32 elements
            put_u64(raw, 1000000);
            check(write_raw("alt_wire_raw_bigarr.gguf", raw), "raw bigarr written");
            check_read_rejects("alt_wire_raw_bigarr.gguf", "reader rejects oversized array count");
        }
        {   // string length far beyond remaining bytes (no huge alloc)
            auto raw = raw_header(3, 0, 1);
            put_u64(raw, 1ull << 40); // key length
            check(write_raw("alt_wire_raw_bigstr.gguf", raw), "raw bigstr written");
            check_read_rejects("alt_wire_raw_bigstr.gguf", "reader rejects oversized string length");
        }
        {   // general.alignment present but not uint32
            auto raw = raw_header(3, 0, 1);
            put_str(raw, "general.alignment");
            put_u32(raw, 8); // String
            put_str(raw, "thirty-two");
            check(write_raw("alt_wire_raw_badalign.gguf", raw), "raw badalign written");
            check_read_rejects("alt_wire_raw_badalign.gguf", "reader rejects non-u32 general.alignment");
        }
        {   // truncated tensor payload: valid file minus its last byte
            ModelWireFile f;
            f.version = 3;
            f.alignment = 32;
            f.metadata.emplace_back("general.alignment", ModelWireValue::make_uint32(32));
            f.tensors.push_back(tensor("only", {5}, 0, 20, 9));
            ModelWireIoResult io;
            quant::adapters::write_model_wire_file("alt_wire_trunc_src.gguf", f, io);
            check(io.ok, "truncation fixture written");
            std::ifstream in("alt_wire_trunc_src.gguf", std::ios::binary | std::ios::ate);
            const auto size = static_cast<size_t>(in.tellg());
            in.seekg(0);
            std::vector<uint8_t> bytes(size);
            const bool read_ok = static_cast<bool>(in.read(reinterpret_cast<char *>(bytes.data()),
                                                           static_cast<std::streamsize>(size)));
            check(read_ok && size > 1, "truncation fixture read back");
            bytes.pop_back();
            check(write_raw("alt_wire_trunc.gguf", bytes), "truncated file written");
            check_read_rejects("alt_wire_trunc.gguf", "reader rejects truncated tensor payload");
        }
    }

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("test_wire_edge_cases: all checks passed\n");
    return 0;
}
