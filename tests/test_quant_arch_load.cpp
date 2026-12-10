// SPDX-License-Identifier: Apache-2.0
// Fusion change notice: new Fusion-authored test. Verifies the native
// .quant (QUA1) arch load path: .quant file -> arch model (llama dense
// + llama MoE) -> executor decode logits bitwise-equal to the
// GGUF-wire manifest path, plus named loud failures for corrupt /
// unsupported containers. No GGUF bridge code is used on the .quant
// side; the GGUF side is the existing mock-wire manifest path.
#include "quant/arch_executor.h"
#include "quant/arch_graph.h"
#include "quant/arch_registry.h"
#include "quant/mock_gguf.h"
#include "quant/quant_arch_load.h"
#include "quant/quant_format.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

static int failures = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                 \
        }                                                               \
    } while (0)

namespace {

std::string tmp_path(const char* name) {
    return (std::filesystem::temp_directory_path() / name).string();
}

bool kv_equal(const quant::FusionKvValue& a, const quant::FusionKvValue& b) {
    if (a.kind != b.kind) return false;
    switch (a.kind) {
        case quant::FusionKvValue::Kind::kU32:
        case quant::FusionKvValue::Kind::kU64: return a.u64 == b.u64;
        case quant::FusionKvValue::Kind::kI32:
        case quant::FusionKvValue::Kind::kI64: return a.i64 == b.i64;
        case quant::FusionKvValue::Kind::kF32:
        case quant::FusionKvValue::Kind::kF64: return a.f64 == b.f64;
        case quant::FusionKvValue::Kind::kBool: return a.boolean == b.boolean;
        case quant::FusionKvValue::Kind::kStr: return a.str == b.str;
        case quant::FusionKvValue::Kind::kArrU32: return a.arr_u32 == b.arr_u32;
        case quant::FusionKvValue::Kind::kArrF32: return a.arr_f32 == b.arr_f32;
        case quant::FusionKvValue::Kind::kArrStr: return a.arr_str == b.arr_str;
    }
    return false;
}

bool manifest_equal(const quant::FusionFileManifest& a, const quant::FusionFileManifest& b) {
    if (a.kv.size() != b.kv.size() || a.tensors.size() != b.tensors.size() ||
        a.tensor_types.size() != b.tensor_types.size()) {
        return false;
    }
    for (const auto& [k, v] : a.kv) {
        auto it = b.kv.find(k);
        if (it == b.kv.end() || !kv_equal(v, it->second)) return false;
    }
    for (const auto& [k, v] : a.tensors) {
        auto it = b.tensors.find(k);
        if (it == b.tensors.end() || it->second != v) return false;
    }
    for (const auto& [k, v] : a.tensor_types) {
        auto it = b.tensor_types.find(k);
        if (it == b.tensor_types.end() || it->second != v) return false;
    }
    return true;
}

// Deterministic per-name input buffers (splitmix64 over name + index).
std::unordered_map<std::string, quant::FusionExecutorInput> make_inputs(
    const quant::FusionArchGraphContext& graph,
    std::unordered_map<std::string, std::vector<float>>& owned) {
    std::unordered_map<std::string, quant::FusionExecutorInput> inputs;
    for (const auto& node : graph.nodes()) {
        if ((node.op != quant::FusionOp::kInput && node.op != quant::FusionOp::kWeight) ||
            node.output.name.empty() || inputs.count(node.output.name) != 0) {
            continue;
        }
        const int64_t n = node.output.n_elements();
        std::vector<float>& buf = owned[node.output.name];
        buf.assign(static_cast<size_t>(n), 0.0f);
        uint64_t h = 1469598103934665603ull;
        for (char c : node.output.name) { h ^= uint64_t(static_cast<unsigned char>(c)); h *= 1099511628211ull; }
        for (int64_t i = 0; i < n; ++i) {
            uint64_t z = h + 0x9e3779b97f4a7c15ull * uint64_t(i + 1);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            z ^= z >> 31;
            buf[static_cast<size_t>(i)] = static_cast<float>(double(z % 1000) / 1000.0 * 0.5 - 0.25);
        }
        inputs[node.output.name] = quant::FusionExecutorInput{buf.data(), n};
    }
    return inputs;
}

bool run_decode(const char* label, quant::FusionArchModelBase& model,
                std::vector<float>& logits) {
    auto graph = model.build_arch_graph(quant::FusionUbatch{}, {});
    if (!graph) { std::printf("FAIL %s: null graph\n", label); ++failures; return false; }
    std::unordered_map<std::string, std::vector<float>> owned;
    auto inputs = make_inputs(*graph, owned);
    quant::FusionExecutor exec;
    std::string error;
    const bool ok = exec.run(*graph, inputs, logits, &error);
    if (!ok) { std::printf("FAIL %s: executor: %s\n", label, error.c_str()); ++failures; }
    return ok;
}

void check_decode_equal(const char* label, const quant::MockArchSpec& spec) {
    std::printf("case %s ...\n", label);
    const std::vector<uint8_t> gguf_bytes = quant::build_mock_dense_bytes(spec);
    const quant::FusionFileManifest gguf_manifest = quant::parse_mock_gguf(gguf_bytes);

    const std::string path = tmp_path((std::string("quant_arch_") + label + ".quant").c_str());
    std::string error;
    CHECK(quant::write_quant_arch_file(gguf_manifest, path, &error));
    if (failures != 0) return;

    quant::FusionFileManifest quant_manifest;
    CHECK(quant::load_quant_arch_manifest(path, quant_manifest, &error));
    CHECK(manifest_equal(gguf_manifest, quant_manifest));

    auto gguf_res = quant::make_arch_model_from_bytes(gguf_bytes);
    CHECK(gguf_res.model != nullptr);
    auto quant_res = quant::make_arch_model_from_quant(path);
    CHECK(quant_res.model != nullptr);
    if (!quant_res.model) std::printf("quant load error: %s\n", quant_res.error.c_str());
    if (!gguf_res.model || !quant_res.model) return;

    std::vector<float> logits_gguf, logits_quant;
    if (run_decode(label, *gguf_res.model, logits_gguf) &&
        run_decode(label, *quant_res.model, logits_quant)) {
        CHECK(logits_gguf.size() == logits_quant.size() && !logits_gguf.empty());
        bool finite = true;
        for (float v : logits_quant) finite = finite && std::isfinite(v);
        CHECK(finite);
        const bool bitwise = logits_gguf.size() == logits_quant.size() &&
                             std::memcmp(logits_gguf.data(), logits_quant.data(),
                                         logits_gguf.size() * sizeof(float)) == 0;
        if (!bitwise) std::printf("FAIL %s: logits differ between .quant and GGUF-wire paths\n", label);
        CHECK(bitwise);
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

// ---- QW01 payload helpers (encoder + deterministic buffers) ----

// Same splitmix generation as make_inputs (kept in sync deliberately:
// payload decode tests compare against make_inputs-generated values).
std::vector<float> gen_f32_tensor(const std::string& name, int64_t n) {
    std::vector<float> buf(static_cast<size_t>(n), 0.0f);
    uint64_t h = 1469598103934665603ull;
    for (char c : name) { h ^= uint64_t(static_cast<unsigned char>(c)); h *= 1099511628211ull; }
    for (int64_t i = 0; i < n; ++i) {
        uint64_t z = h + 0x9e3779b97f4a7c15ull * uint64_t(i + 1);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= z >> 31;
        buf[static_cast<size_t>(i)] = static_cast<float>(double(z % 1000) / 1000.0 * 0.5 - 0.25);
    }
    return buf;
}

struct WireTensorIn {
    std::string name;
    std::vector<uint64_t> wire_dims;
    uint32_t code = 0;
    std::vector<uint8_t> bytes;
};

// Write a converter-style .quant: bare QUA1 container (empty native
// tables, WIRE_SECTION flag) + QW01 section + QWFE footer. Manifest
// may be null (empty metadata) for payload-only fixtures.
bool write_wire_quant_file(const std::string& path,
                           const quant::FusionFileManifest* manifest,
                           const std::vector<WireTensorIn>& tensors) {
    std::vector<uint8_t> section;
    auto put32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) section.push_back(uint8_t(v >> (8 * i))); };
    auto put64 = [&](uint64_t v) { for (int i = 0; i < 8; ++i) section.push_back(uint8_t(v >> (8 * i))); };
    auto putstr = [&](const std::string& s) { put64(s.size()); section.insert(section.end(), s.begin(), s.end()); };
    auto putf32 = [&](float v) { uint32_t b; std::memcpy(&b, &v, 4); put32(b); };
    section.insert(section.end(), {'Q', 'W', '0', '1'});
    put32(1); put32(3); put32(32);
    put64(manifest ? manifest->kv.size() : 0);
    put64(tensors.size());
    if (manifest) {
        for (const auto& [key, v] : manifest->kv) {
            putstr(key);
            switch (v.kind) {
                case quant::FusionKvValue::Kind::kU32: put32(4); put32(uint32_t(v.u64)); break;
                case quant::FusionKvValue::Kind::kI32: put32(5); put32(uint32_t(v.i64)); break;
                case quant::FusionKvValue::Kind::kU64: put32(10); put64(v.u64); break;
                case quant::FusionKvValue::Kind::kI64: put32(11); put64(uint64_t(v.i64)); break;
                case quant::FusionKvValue::Kind::kF32: put32(6); putf32(float(v.f64)); break;
                case quant::FusionKvValue::Kind::kF64: { put32(12); uint64_t b; std::memcpy(&b, &v.f64, 8); put64(b); break; }
                case quant::FusionKvValue::Kind::kBool: put32(7); section.push_back(v.boolean ? 1 : 0); break;
                case quant::FusionKvValue::Kind::kStr: put32(8); putstr(v.str); break;
                case quant::FusionKvValue::Kind::kArrU32:
                    put32(9); put32(4); put64(v.arr_u32.size());
                    for (uint32_t e : v.arr_u32) put32(e);
                    break;
                case quant::FusionKvValue::Kind::kArrF32:
                    put32(9); put32(6); put64(v.arr_f32.size());
                    for (float e : v.arr_f32) putf32(e);
                    break;
                case quant::FusionKvValue::Kind::kArrStr:
                    put32(9); put32(8); put64(v.arr_str.size());
                    for (const auto& e : v.arr_str) putstr(e);
                    break;
            }
        }
    }
    for (const auto& t : tensors) {
        putstr(t.name);
        put32(static_cast<uint32_t>(t.wire_dims.size()));
        for (uint64_t d : t.wire_dims) put64(d);
        put32(t.code);
        put64(t.bytes.size());
        section.insert(section.end(), t.bytes.begin(), t.bytes.end());
    }

    {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        quant::QuantHeader hdr{};
        std::memcpy(hdr.magic, "QUA1", 4);
        hdr.version = 1;
        hdr.flags = quant::QUANT_FLAG_WIRE_SECTION;
        hdr.config_size = 0;
        f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        const uint32_t zero = 0;
        f.write(reinterpret_cast<const char*>(&zero), 4);
        f.write(reinterpret_cast<const char*>(&zero), 4);
        if (!f) return false;
    }
    const uint64_t section_offset = std::filesystem::file_size(path);
    {
        std::ofstream f(path, std::ios::binary | std::ios::app);
        f.write(reinterpret_cast<const char*>(section.data()), std::streamsize(section.size()));
        const char fm[4] = {'Q', 'W', 'F', 'E'};
        f.write(fm, 4);
        const uint64_t vals[2] = {section_offset, uint64_t(section.size())};
        f.write(reinterpret_cast<const char*>(vals), 16);
        return bool(f);
    }
}

bool run_decode_with(const char* label, quant::FusionArchModelBase& model,
                     const std::unordered_map<std::string, quant::FusionExecutorInput>& extra,
                     std::vector<float>& logits) {
    auto graph = model.build_arch_graph(quant::FusionUbatch{}, {});
    if (!graph) { std::printf("FAIL %s: null graph\n", label); ++failures; return false; }
    std::unordered_map<std::string, std::vector<float>> owned;
    auto inputs = make_inputs(*graph, owned);
    for (const auto& [k, v] : extra) inputs[k] = v;
    quant::FusionExecutor exec;
    std::string error;
    const bool ok = exec.run(*graph, inputs, logits, &error);
    if (!ok) { std::printf("FAIL %s: executor: %s\n", label, error.c_str()); ++failures; }
    return ok;
}

void put_u16le(std::vector<uint8_t>& b, uint16_t v) { b.push_back(uint8_t(v)); b.push_back(uint8_t(v >> 8)); }

void check_payload_type(const char* label, uint32_t code,
                        const std::vector<uint8_t>& payload,
                        const std::vector<float>& expected_f32,
                        const std::vector<int32_t>& expected_i32) {
    const std::string path = tmp_path((std::string("quant_payload_") + label + ".quant").c_str());
    WireTensorIn t;
    t.name = "t";
    t.wire_dims = {static_cast<uint64_t>(expected_i32.empty() ? expected_f32.size() : expected_i32.size())};
    t.code = code;
    t.bytes = payload;
    CHECK(write_wire_quant_file(path, nullptr, {t}));
    quant::QuantArchPayloads payloads;
    std::string error;
    const bool ok = quant::load_quant_arch_file(path, payloads, &error);
    CHECK(ok);
    if (!ok) { std::printf("payload %s error: %s\n", label, error.c_str()); return; }
    if (!expected_i32.empty()) {
        auto it = payloads.i32_tensors.find("t");
        CHECK(it != payloads.i32_tensors.end() && it->second == expected_i32);
        CHECK(payloads.manifest.tensor_types.at("t") == quant::ArchElemType::I32);
    } else {
        auto it = payloads.f32_tensors.find("t");
        CHECK(it != payloads.f32_tensors.end());
        if (it != payloads.f32_tensors.end()) {
            bool exact = it->second.size() == expected_f32.size();
            for (size_t i = 0; exact && i < expected_f32.size(); ++i) exact = it->second[i] == expected_f32[i];
            if (!exact) std::printf("payload %s values differ\n", label);
            CHECK(exact);
        }
        CHECK(payloads.manifest.tensor_types.at("t") == quant::ArchElemType::F32);
    }
    std::error_code ec; std::filesystem::remove(path, ec);
}
bool patch_bytes(const std::string& path, size_t off, const void* data, size_t n) {
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    if (!f) return false;
    f.seekp(static_cast<std::streamoff>(off));
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
    return bool(f);
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    // llama dense
    {
        quant::MockArchSpec spec;
        spec.wire = "llama";
        check_decode_equal("llama_dense", spec);
    }
    // llama MoE (+ shared expert)
    {
        quant::MockArchSpec spec;
        spec.wire = "llama";
        spec.n_expert = 4;
        spec.n_expert_used = 2;
        spec.n_ff_shexp = 16;
        check_decode_equal("llama_moe", spec);
    }

    // ---- loud failures (named) ----
    {
        const std::string path = tmp_path("quant_arch_badmagic.quant");
        { std::ofstream f(path, std::ios::binary); f << "GGUF not a quant file........"; }
        quant::FusionFileManifest m;
        std::string error;
        CHECK(!quant::load_quant_arch_manifest(path, m, &error));
        CHECK(error.find("magic") != std::string::npos);
        std::error_code ec; std::filesystem::remove(path, ec);
    }
    {
        // valid file with patched version -> unsupported version
        quant::MockArchSpec spec; spec.wire = "llama";
        const auto manifest = quant::parse_mock_gguf(quant::build_mock_dense_bytes(spec));
        const std::string path = tmp_path("quant_arch_badver.quant");
        std::string error;
        CHECK(quant::write_quant_arch_file(manifest, path, &error));
        const uint32_t bad = 999;
        CHECK(patch_bytes(path, 4, &bad, 4));
        quant::FusionFileManifest m;
        CHECK(!quant::load_quant_arch_manifest(path, m, &error));
        CHECK(error.find("unsupported .quant version") != std::string::npos);
        std::error_code ec; std::filesystem::remove(path, ec);
    }
    {
        // valid file with corrupted config magic -> unsupported config section
        quant::MockArchSpec spec; spec.wire = "llama";
        const auto manifest = quant::parse_mock_gguf(quant::build_mock_dense_bytes(spec));
        const std::string path = tmp_path("quant_arch_badcfg.quant");
        std::string error;
        CHECK(quant::write_quant_arch_file(manifest, path, &error));
        CHECK(patch_bytes(path, sizeof(quant::QuantHeader), "XXXX", 4));
        quant::FusionFileManifest m;
        CHECK(!quant::load_quant_arch_manifest(path, m, &error));
        CHECK(error.find("config section") != std::string::npos);
        std::error_code ec; std::filesystem::remove(path, ec);
    }
    {
        // bridge-style file (config_size=0) -> missing config section, named
        const std::string path = tmp_path("quant_arch_nocfg.quant");
        {
            quant::QuantWriter writer(path);
            quant::QuantHeader hdr{};
            std::memcpy(hdr.magic, "QUA1", 4);
            hdr.version = 1; hdr.flags = 0; hdr.config_size = 0;
            writer.write_header(hdr, nullptr);
            writer.write_format_table({});
            writer.write_tensor_table({}, {});
            writer.close();
        }
        quant::FusionFileManifest m;
        std::string error;
        CHECK(!quant::load_quant_arch_manifest(path, m, &error));
        CHECK(error.find("config section") != std::string::npos);
        std::error_code ec; std::filesystem::remove(path, ec);
    }
    {
        // truncated valid file -> loud named failure
        quant::MockArchSpec spec; spec.wire = "llama";
        const auto manifest = quant::parse_mock_gguf(quant::build_mock_dense_bytes(spec));
        const std::string path = tmp_path("quant_arch_trunc.quant");
        std::string error;
        CHECK(quant::write_quant_arch_file(manifest, path, &error));
        std::filesystem::resize_file(path, 24);
        quant::FusionFileManifest m;
        CHECK(!quant::load_quant_arch_manifest(path, m, &error));
        CHECK(!error.empty());
        std::error_code ec; std::filesystem::remove(path, ec);
    }

    
    // ---- converter-style .quant: QW01 wire section interop ----
    // Hand-encode a QW01 section from the GGUF-wire manifest (same
    // layout adapters/quant_wire.cpp writes), append section+footer
    // to a bare QUA1 container, then load via the native path and
    // decode-equal against the GGUF-wire model bitwise.
    {
        quant::MockArchSpec spec;
        spec.wire = "llama";
        const std::vector<uint8_t> gguf_bytes = quant::build_mock_dense_bytes(spec);
        const auto manifest = quant::parse_mock_gguf(gguf_bytes);

        std::vector<uint8_t> section;
        auto put32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) section.push_back(uint8_t(v >> (8 * i))); };
        auto put64 = [&](uint64_t v) { for (int i = 0; i < 8; ++i) section.push_back(uint8_t(v >> (8 * i))); };
        auto putstr = [&](const std::string& s) { put64(s.size()); section.insert(section.end(), s.begin(), s.end()); };
        auto putf32 = [&](float v) { uint32_t b; std::memcpy(&b, &v, 4); put32(b); };
        section.insert(section.end(), {'Q', 'W', '0', '1'});
        put32(1);       // section_version
        put32(3);       // wire_version
        put32(32);      // alignment
        put64(manifest.kv.size());
        put64(manifest.tensors.size());
        for (const auto& [key, v] : manifest.kv) {
            putstr(key);
            switch (v.kind) {
                case quant::FusionKvValue::Kind::kU32: put32(4); put32(uint32_t(v.u64)); break;
                case quant::FusionKvValue::Kind::kI32: put32(5); put32(uint32_t(v.i64)); break;
                case quant::FusionKvValue::Kind::kU64: put32(10); put64(v.u64); break;
                case quant::FusionKvValue::Kind::kI64: put32(11); put64(uint64_t(v.i64)); break;
                case quant::FusionKvValue::Kind::kF32: put32(6); putf32(float(v.f64)); break;
                case quant::FusionKvValue::Kind::kF64: { put32(12); uint64_t b; std::memcpy(&b, &v.f64, 8); put64(b); break; }
                case quant::FusionKvValue::Kind::kBool: put32(7); section.push_back(v.boolean ? 1 : 0); break;
                case quant::FusionKvValue::Kind::kStr: put32(8); putstr(v.str); break;
                case quant::FusionKvValue::Kind::kArrU32:
                    put32(9); put32(4); put64(v.arr_u32.size());
                    for (uint32_t e : v.arr_u32) put32(e);
                    break;
                case quant::FusionKvValue::Kind::kArrF32:
                    put32(9); put32(6); put64(v.arr_f32.size());
                    for (float e : v.arr_f32) putf32(e);
                    break;
                case quant::FusionKvValue::Kind::kArrStr:
                    put32(9); put32(8); put64(v.arr_str.size());
                    for (const auto& e : v.arr_str) putstr(e);
                    break;
            }
        }
        for (const auto& [name, dims] : manifest.tensors) {
            putstr(name);
            uint32_t ndims = 1;
            for (uint32_t d = 0; d < 4; ++d) if (dims[d] != 1) ndims = d + 1;
            put32(ndims);
            for (int32_t d = int32_t(ndims) - 1; d >= 0; --d) put64(uint64_t(dims[size_t(d)]));
            put32(0);   // data_type F32
            put64(0);   // byte_len
        }

        const std::string path = tmp_path("quant_arch_wire.quant");
        {
            // Bare QUA1 container (header + empty tables), written
            // manually: QuantWriter::close would append a SHA256
            // trailer before the section, misplacing it outside the
            // payload. No SHA flag here; integrity path is covered by
            // QuantReader tests upstream.
            std::ofstream f(path, std::ios::binary);
            quant::QuantHeader hdr{};
            std::memcpy(hdr.magic, "QUA1", 4);
            hdr.version = 1;
            hdr.flags = quant::QUANT_FLAG_WIRE_SECTION;
            hdr.config_size = 0;
            f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            const uint32_t zero = 0;
            f.write(reinterpret_cast<const char*>(&zero), 4); // format blocks
            f.write(reinterpret_cast<const char*>(&zero), 4); // tensors
        }
        const uint64_t section_offset = std::filesystem::file_size(path);
        {
            std::ofstream f(path, std::ios::binary | std::ios::app);
            f.write(reinterpret_cast<const char*>(section.data()), std::streamsize(section.size()));
            const char fm[4] = {'Q', 'W', 'F', 'E'};
            f.write(fm, 4);
            const uint64_t vals[2] = {section_offset, uint64_t(section.size())};
            f.write(reinterpret_cast<const char*>(vals), 16);
        }

        quant::FusionFileManifest wire_manifest;
        std::string error;
        CHECK(quant::load_quant_arch_manifest(path, wire_manifest, &error));
        if (failures != 0) std::printf("wire load error: %s\n", error.c_str());
        CHECK(wire_manifest.tensors == manifest.tensors);
        CHECK(wire_manifest.kv.size() == manifest.kv.size());
        for (const auto& [k, v] : manifest.kv) {
            auto it = wire_manifest.kv.find(k);
            CHECK(it != wire_manifest.kv.end() && kv_equal(v, it->second));
        }

        auto gguf_res = quant::make_arch_model_from_bytes(gguf_bytes);
        auto wire_res = quant::make_arch_model_from_quant(path);
        CHECK(gguf_res.model != nullptr);
        CHECK(wire_res.model != nullptr);
        if (gguf_res.model && wire_res.model) {
            std::vector<float> lg, lw;
            if (run_decode("wire_section", *gguf_res.model, lg) &&
                run_decode("wire_section", *wire_res.model, lw)) {
                CHECK(lg.size() == lw.size() &&
                      std::memcmp(lg.data(), lw.data(), lg.size() * sizeof(float)) == 0);
            }
        }
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    // ---- QW01 payload numeric proof per supported wire type ----
    {
        std::vector<uint8_t> p; put_u16le(p, 0x3800); // d=0.5
        std::vector<float> exp;
        for (int i = 0; i < 32; ++i) { p.push_back(uint8_t(int8_t(i - 16))); exp.push_back(float(i - 16) * 0.5f); }
        check_payload_type("q8_0", 8, p, exp, {});
    }
    {
        std::vector<uint8_t> p; put_u16le(p, 0x4000); // d=2.0
        std::vector<float> exp(32);
        for (int j = 0; j < 16; ++j) {
            const int lo = j % 16, hi = (j + 3) % 16;
            p.push_back(uint8_t(lo | (hi << 4)));
            exp[size_t(j)] = float(lo - 8) * 2.0f;
            exp[size_t(j + 16)] = float(hi - 8) * 2.0f;
        }
        check_payload_type("q4_0", 2, p, exp, {});
    }
    {
        std::vector<uint8_t> p; put_u16le(p, 0x3400); put_u16le(p, 0x3c00); // d=0.25 m=1.0
        std::vector<float> exp(32);
        for (int j = 0; j < 16; ++j) {
            const int lo = j % 16, hi = (j + 5) % 16;
            p.push_back(uint8_t(lo | (hi << 4)));
            exp[size_t(j)] = lo * 0.25f + 1.0f;
            exp[size_t(j + 16)] = hi * 0.25f + 1.0f;
        }
        check_payload_type("q4_1", 3, p, exp, {});
    }
    {
        std::vector<uint8_t> p; put_u16le(p, 0x3800); // d=0.5, qh=0
        for (int i = 0; i < 4; ++i) p.push_back(0);
        std::vector<float> exp(32);
        for (int j = 0; j < 16; ++j) {
            const int lo = j % 16, hi = (j + 7) % 16;
            p.push_back(uint8_t(lo | (hi << 4)));
            exp[size_t(j)] = float(lo - 16) * 0.5f;
            exp[size_t(j + 16)] = float(hi - 16) * 0.5f;
        }
        check_payload_type("q5_0", 6, p, exp, {});
    }
    {
        std::vector<uint8_t> p; put_u16le(p, 0x3400); put_u16le(p, 0x3c00); // d=0.25 m=1.0
        for (int i = 0; i < 4; ++i) p.push_back(0); // qh=0
        std::vector<float> exp(32);
        for (int j = 0; j < 16; ++j) {
            const int lo = j % 16, hi = (j + 9) % 16;
            p.push_back(uint8_t(lo | (hi << 4)));
            exp[size_t(j)] = lo * 0.25f + 1.0f;
            exp[size_t(j + 16)] = hi * 0.25f + 1.0f;
        }
        check_payload_type("q5_1", 7, p, exp, {});
    }
    {
        std::vector<uint8_t> p; put_u16le(p, 0x3800); put_u16le(p, 0xbc00); // d=0.5 s=-1.0
        std::vector<float> exp;
        for (int i = 0; i < 32; ++i) { p.push_back(uint8_t(int8_t(i - 16))); exp.push_back(float(i - 16) * 0.5f - 1.0f); }
        check_payload_type("q8_1", 9, p, exp, {});
    }
    {
        std::vector<uint8_t> p;
        put_u16le(p, 0x3c00); put_u16le(p, 0xc000); put_u16le(p, 0x3800); put_u16le(p, 0x5640);
        check_payload_type("f16", 1, p, {1.0f, -2.0f, 0.5f, 100.0f}, {});
    }
    {
        std::vector<uint8_t> p;
        put_u16le(p, 0x3f80); put_u16le(p, 0xc000); put_u16le(p, 0x3f00);
        check_payload_type("bf16", 30, p, {1.0f, -2.0f, 0.5f}, {});
    }
    {
        std::vector<uint8_t> p;
        const int32_t vals[2] = {3, -7};
        p.insert(p.end(), reinterpret_cast<const uint8_t*>(vals), reinterpret_cast<const uint8_t*>(vals) + 8);
        check_payload_type("i32", 26, p, {}, {3, -7});
    }
    // Loud: IQ2_XXS (16) unsupported in both paths, named.
    {
        WireTensorIn t;
        t.name = "t"; t.wire_dims = {256}; t.code = 31; t.bytes.assign(66, 0);
        const std::string path = tmp_path("quant_payload_iq.quant");
        CHECK(write_wire_quant_file(path, nullptr, {t}));
        quant::QuantArchPayloads pl;
        std::string error;
        CHECK(!quant::load_quant_arch_file(path, pl, &error));
        CHECK(error.find("wire data_type 31") != std::string::npos);
        quant::FusionFileManifest m;
        CHECK(!quant::load_quant_arch_manifest(path, m, &error));
        CHECK(error.find("ArchElemType mapping") != std::string::npos);
        std::error_code ec; std::filesystem::remove(path, ec);
    }
    // Loud: QMN1 files carry no payloads.
    {
        quant::MockArchSpec spec; spec.wire = "llama";
        const auto manifest = quant::parse_mock_gguf(quant::build_mock_dense_bytes(spec));
        const std::string path = tmp_path("quant_payload_qmn1.quant");
        std::string error;
        CHECK(quant::write_quant_arch_file(manifest, path, &error));
        quant::QuantArchPayloads pl;
        CHECK(!quant::load_quant_arch_file(path, pl, &error));
        CHECK(error.find("carries no payload") != std::string::npos);
        std::error_code ec; std::filesystem::remove(path, ec);
    }
    // Payload decode-equal (llama dense + MoE): F32 payloads generated
    // with the same deterministic buffers the GGUF path is fed.
    for (int moe = 0; moe < 2; ++moe) {
        quant::MockArchSpec spec;
        spec.wire = "llama";
        if (moe) { spec.n_expert = 4; spec.n_expert_used = 2; spec.n_ff_shexp = 16; }
        const char* label = moe ? "payload_moe" : "payload_llama";
        std::printf("case %s ...\n", label);
        const std::vector<uint8_t> gguf_bytes = quant::build_mock_dense_bytes(spec);
        const auto manifest = quant::parse_mock_gguf(gguf_bytes);
        std::vector<WireTensorIn> tensors;
        for (const auto& [name, dims] : manifest.tensors) {
            int64_t n = 1;
            for (int d = 0; d < 4; ++d) n *= dims[d];
            WireTensorIn t;
            t.name = name;
            uint32_t ndims = 1;
            for (uint32_t d = 0; d < 4; ++d) if (dims[d] != 1) ndims = d + 1;
            for (int32_t d = int32_t(ndims) - 1; d >= 0; --d) t.wire_dims.push_back(uint64_t(dims[size_t(d)]));
            t.code = 0;
            const std::vector<float> buf = gen_f32_tensor(name, n);
            t.bytes.resize(buf.size() * sizeof(float));
            std::memcpy(t.bytes.data(), buf.data(), t.bytes.size());
            tensors.push_back(std::move(t));
        }
        const std::string path = tmp_path((std::string("quant_") + label + ".quant").c_str());
        CHECK(write_wire_quant_file(path, &manifest, tensors));
        quant::QuantArchPayloads payloads;
        std::string error;
        CHECK(quant::load_quant_arch_file(path, payloads, &error));
        if (failures != 0) std::printf("payload load error: %s\n", error.c_str());
        CHECK(payloads.f32_tensors.size() == manifest.tensors.size());
        CHECK(payloads.manifest.tensors == manifest.tensors);
        auto gguf_res = quant::make_arch_model_from_bytes(gguf_bytes);
        auto quant_res = quant::make_arch_model_from_quant(path);
        CHECK(gguf_res.model != nullptr);
        CHECK(quant_res.model != nullptr);
        if (gguf_res.model && quant_res.model) {
            std::vector<float> lg, lq;
            const auto pin = quant::quant_arch_payload_inputs(payloads);
            if (run_decode(label, *gguf_res.model, lg) &&
                run_decode_with(label, *quant_res.model, pin, lq)) {
                CHECK(lg.size() == lq.size() && !lg.empty());
                CHECK(std::memcmp(lg.data(), lq.data(), lg.size() * sizeof(float)) == 0);
            }
        }
        std::error_code ec; std::filesystem::remove(path, ec);
    }

    // ---- payload numeric proof: remaining wire families ----
    // Expected values hand-computed from wire_dequant.cpp kernel
    // formulas with power-of-two scales (exact binary arithmetic).
    {
        // Q8_K (15): d f32=0.25, qs int8 pattern.
        std::vector<uint8_t> p = {0x00, 0x00, 0x80, 0x3e};
        std::vector<float> exp;
        for (int i = 0; i < 256; ++i) {
            const int q = int((i * 37) % 255) - 127;
            p.push_back(uint8_t(int8_t(q)));
            exp.push_back(0.25f * float(q));
        }
        p.resize(292, 0); // block_q8_K carries a 32-byte trailing sum region
        check_payload_type("q8_k", 15, p, exp, {});
    }
    {
        // Q6_K (14): d=0.5 @208, sc int8 @192, ql @0, qh @128.
        std::vector<uint8_t> p(210, 0);
        put_u16le(p, 0); // placeholder overwritten below via index writes
        p.resize(210, 0);
        auto set16 = [&](size_t off, uint16_t v) { p[off] = uint8_t(v); p[off + 1] = uint8_t(v >> 8); };
        set16(208, 0x3800);
        for (int i = 0; i < 16; ++i) p[192 + i] = uint8_t(int8_t((i % 5) - 2));
        for (int i = 0; i < 128; ++i) p[size_t(i)] = uint8_t((i * 13) % 256);
        for (int i = 0; i < 64; ++i) p[128 + i] = uint8_t((i * 29) % 256);
        std::vector<float> exp(256);
        for (int half = 0; half < 2; ++half) {
            const int ql = half * 64, qh = 128 + half * 32, scb = 192 + half * 8;
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = int((p[size_t(ql + l)] & 15) | (((p[size_t(qh + l)] >> 0) & 3) << 4)) - 32;
                const int q2 = int((p[size_t(ql + l + 32)] & 15) | (((p[size_t(qh + l)] >> 2) & 3) << 4)) - 32;
                const int q3 = int((p[size_t(ql + l)] >> 4) | (((p[size_t(qh + l)] >> 4) & 3) << 4)) - 32;
                const int q4 = int((p[size_t(ql + l + 32)] >> 4) | (((p[size_t(qh + l)] >> 6) & 3) << 4)) - 32;
                const int base = half * 128 + l;
                exp[size_t(base)] = 0.5f * float(int8_t(p[size_t(scb + is)])) * float(q1);
                exp[size_t(base + 32)] = 0.5f * float(int8_t(p[size_t(scb + is + 2)])) * float(q2);
                exp[size_t(base + 64)] = 0.5f * float(int8_t(p[size_t(scb + is + 4)])) * float(q3);
                exp[size_t(base + 96)] = 0.5f * float(int8_t(p[size_t(scb + is + 6)])) * float(q4);
            }
        }
        check_payload_type("q6_k", 14, p, exp, {});
    }
    {
        // Q4_K (12) + Q5_K (13) share scale_min_k4 unpacking.
        auto smin = [](int j, const uint8_t* s, uint8_t& dd, uint8_t& mm) {
            if (j < 4) { dd = uint8_t(s[j] & 63); mm = uint8_t(s[j + 4] & 63); }
            else {
                dd = uint8_t((s[j + 4] & 15) | ((s[j - 4] >> 6) << 4));
                mm = uint8_t((s[j + 4] >> 4) | ((s[j] >> 6) << 4));
            }
        };
        const uint8_t scales[12] = {1, 1, 1, 1, 2, 2, 2, 2, 0x33, 0x33, 0x33, 0x33};
        {   // Q4_K: d=0.5 min=0.25, qs @16
            std::vector<uint8_t> p(144, 0);
            p[0] = 0x00; p[1] = 0x38; p[2] = 0x00; p[3] = 0x34;
            std::memcpy(p.data() + 4, scales, 12);
            for (int i = 0; i < 128; ++i) p[16 + i] = uint8_t((i * 17) % 256);
            std::vector<float> exp(256);
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc1, m1, sc2, m2;
                smin(is, scales, sc1, m1); smin(is + 1, scales, sc2, m2);
                const float d1 = 0.5f * sc1, mm1 = 0.25f * m1, d2 = 0.5f * sc2, mm2 = 0.25f * m2;
                const uint8_t* q = p.data() + 16 + (j / 64) * 32;
                for (int l = 0; l < 32; ++l) exp[size_t(j + l)] = d1 * float(q[l] & 15) - mm1;
                for (int l = 0; l < 32; ++l) exp[size_t(j + 32 + l)] = d2 * float(q[l] >> 4) - mm2;
                is += 2;
            }
            check_payload_type("q4_k", 12, p, exp, {});
        }
        {   // Q5_K: qh @16 (alternating 0xFF/0x55), ql @48
            std::vector<uint8_t> p(176, 0);
            p[0] = 0x00; p[1] = 0x38; p[2] = 0x00; p[3] = 0x34;
            std::memcpy(p.data() + 4, scales, 12);
            for (int i = 0; i < 32; ++i) p[16 + i] = uint8_t(i % 2 ? 0x55 : 0xFF);
            for (int i = 0; i < 128; ++i) p[48 + i] = uint8_t((i * 11) % 256);
            std::vector<float> exp(256);
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc1, m1, sc2, m2;
                smin(is, scales, sc1, m1); smin(is + 1, scales, sc2, m2);
                const float d1 = 0.5f * sc1, mm1 = 0.25f * m1, d2 = 0.5f * sc2, mm2 = 0.25f * m2;
                const uint8_t* ql = p.data() + 48 + (j / 64) * 32;
                const uint8_t* qh = p.data() + 16; // kernel reuses qh bytes, masks shift
                for (int l = 0; l < 32; ++l)
                    exp[size_t(j + l)] = d1 * float((ql[l] & 15) + ((qh[l] & u1) ? 16 : 0)) - mm1;
                for (int l = 0; l < 32; ++l)
                    exp[size_t(j + 32 + l)] = d2 * float((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - mm2;
                is += 2;
                u1 = uint8_t(u1 << 2); u2 = uint8_t(u2 << 2);
            }
            check_payload_type("q5_k", 13, p, exp, {});
        }
    }
    {
        // Q2_K (10): d=0.5@80 min=0.25@82, scales pattern, qs @16.
        std::vector<uint8_t> p(84, 0);
        p[80] = 0x00; p[81] = 0x38; p[82] = 0x00; p[83] = 0x34;
        for (int i = 0; i < 16; ++i) p[size_t(i)] = uint8_t(((i % 4) << 4) | ((i + 1) % 16));
        for (int i = 0; i < 64; ++i) p[16 + i] = uint8_t((i * 41) % 256);
        std::vector<float> exp(256);
        int idx = 0, is = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            const uint8_t* q = p.data() + 16 + (n / 128) * 32;
            for (int j = 0; j < 4; ++j) {
                float dl = 0.5f * float(p[size_t(is)] & 15);
                float ml = 0.25f * float(p[size_t(is)] >> 4);
                ++is;
                for (int l = 0; l < 16; ++l)
                    exp[size_t(idx++)] = dl * float(int8_t((q[l] >> shift) & 3)) - ml;
                dl = 0.5f * float(p[size_t(is)] & 15);
                ml = 0.25f * float(p[size_t(is)] >> 4);
                ++is;
                for (int l = 0; l < 16; ++l)
                    exp[size_t(idx++)] = dl * float(int8_t((q[l + 16] >> shift) & 3)) - ml;
                shift += 2;
            }
        }
        check_payload_type("q2_k", 10, p, exp, {});
    }
    {
        // Q3_K (11): d=0.5@108, hm pattern, aux words crafted so the
        // unpacked scale bytes are {1,1,1,1, 1,1,1,1, 0,0,0,0, 1,1,1,1}-derived.
        std::vector<uint8_t> p(110, 0);
        p[108] = 0x00; p[109] = 0x38;
        for (int i = 0; i < 32; ++i) p[size_t(i)] = 0xFF;
        p[0] = 0x00; p[5] = 0x55;
        for (int i = 0; i < 64; ++i) p[32 + i] = uint8_t((i * 29) % 256);
        const uint32_t auxw[4] = {0x01010101u, 0x01010101u, 0x02020202u, 0u};
        std::memcpy(p.data() + 96, auxw, 12);
        uint32_t aux[4] = {auxw[0], auxw[1], auxw[2], auxw[3]};
        const uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
        aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
        aux[0] = (aux[0] & km2) | (((tmp >> 0) & km1) << 4);
        aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
        const int8_t* scv = reinterpret_cast<const int8_t*>(aux);
        std::vector<float> exp(256);
        int idx = 0, is = 0;
        uint8_t m = 1;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            const uint8_t* q = p.data() + 32 + (n / 128) * 32;
            for (int j = 0; j < 4; ++j) {
                float dl = 0.5f * float(int(scv[is++]) - 32);
                for (int l = 0; l < 16; ++l)
                    exp[size_t(idx++)] = dl * float(int(int8_t((q[l] >> shift) & 3)) - ((p[size_t(l)] & m) ? 0 : 4));
                dl = 0.5f * float(int(scv[is++]) - 32);
                for (int l = 0; l < 16; ++l)
                    exp[size_t(idx++)] = dl * float(int(int8_t((q[l + 16] >> shift) & 3)) - ((p[size_t(l + 16)] & m) ? 0 : 4));
                shift += 2;
                m = uint8_t(m << 1);
            }
        }
        check_payload_type("q3_k", 11, p, exp, {});
    }
    {
        // Q1_0 (41): d=0.5, bits pattern.
        std::vector<uint8_t> p; put_u16le(p, 0x3800);
        std::vector<float> exp;
        for (int i = 0; i < 16; ++i) {
            const uint8_t byte = uint8_t((i * 0x9d) % 256);
            p.push_back(byte);
            for (int j = 0; j < 8; ++j) exp.push_back(((byte >> j) & 1) ? 0.5f : -0.5f);
        }
        check_payload_type("q1_0", 41, p, exp, {});
    }
    {
        // Q2_0 (42): d=0.5, 2-bit pattern.
        std::vector<uint8_t> p; put_u16le(p, 0x3800);
        std::vector<float> exp;
        for (int i = 0; i < 16; ++i) {
            const uint8_t byte = uint8_t((i * 0x6b) % 256);
            p.push_back(byte);
            for (int j = 0; j < 4; ++j) exp.push_back(float(int((byte >> (j * 2)) & 3) - 1) * 0.5f);
        }
        for (int i = 0; i < 64; ++i) { /* exp already 64 via bytes above */ }
        exp.resize(64);
        check_payload_type("q2_0", 42, p, exp, {});
    }
    {
        // F8_E4M3 (43) scalar.
        const std::vector<uint8_t> p = {0x38, 0x40, 0x30, 0xb8, 0x00, 0x7e};
        check_payload_type("f8", 43, p, {1.0f, 2.0f, 0.5f, -1.0f, 0.0f, 448.0f}, {});
    }
    {
        // I8/I16/I64/F64 scalar codes decode to F32.
        check_payload_type("i8", 24, {0, 1, 0x80, 0x7f}, {0.0f, 1.0f, -128.0f, 127.0f}, {});
        std::vector<uint8_t> p16;
        put_u16le(p16, 3); put_u16le(p16, uint16_t(-400));
        check_payload_type("i16", 25, p16, {3.0f, -400.0f}, {});
        std::vector<uint8_t> p64;
        const int64_t v64[2] = {5, -9};
        p64.insert(p64.end(), reinterpret_cast<const uint8_t*>(v64), reinterpret_cast<const uint8_t*>(v64) + 16);
        check_payload_type("i64", 27, p64, {5.0f, -9.0f}, {});
        std::vector<uint8_t> pf;
        const double vd[2] = {0.5, -2.25};
        pf.insert(pf.end(), reinterpret_cast<const uint8_t*>(vd), reinterpret_cast<const uint8_t*>(vd) + 16);
        check_payload_type("f64", 28, pf, {0.5f, -2.25f}, {});
    }
    {
        // Q5_0/Q5_1 high-bit (qh) exercise: qh=0xFFFFFFFF sets both
        // halves' high bits (xh0 from bits 0..15, xh1 from bits 16..31).
        std::vector<uint8_t> p; put_u16le(p, 0x3800);
        p.insert(p.end(), {0xFF, 0xFF, 0xFF, 0xFF});
        std::vector<float> exp(32);
        for (int j = 0; j < 16; ++j) {
            const int lo = j % 16, hi = (j * 5) % 16;
            p.push_back(uint8_t(lo | (hi << 4)));
            exp[size_t(j)] = float(lo) * 0.5f;            // (lo|16)-16
            exp[size_t(j + 16)] = float((hi | 16) - 16) * 0.5f;
        }
        check_payload_type("q5_0_qh", 6, p, exp, {});
        std::vector<uint8_t> p1; put_u16le(p1, 0x3400); put_u16le(p1, 0x3c00);
        p1.insert(p1.end(), {0xFF, 0xFF, 0xFF, 0xFF});
        std::vector<float> exp1(32);
        for (int j = 0; j < 16; ++j) {
            const int lo = j % 16, hi = (j * 5) % 16;
            p1.push_back(uint8_t(lo | (hi << 4)));
            exp1[size_t(j)] = float(lo | 16) * 0.25f + 1.0f;
            exp1[size_t(j + 16)] = float(hi | 16) * 0.25f + 1.0f;
        }
        check_payload_type("q5_1_qh", 7, p1, exp1, {});
    }
    {
        // IQ4_NL (20) + IQ4_XS (23): Iq4Nl table (wire_dequant_tables.inc).
        const int iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        {
            std::vector<uint8_t> p; put_u16le(p, 0x3800); // d=0.5
            std::vector<float> exp(32);
            for (int j = 0; j < 16; ++j) {
                const int lo = (j * 3) % 16, hi = (j * 5 + 1) % 16;
                p.push_back(uint8_t(lo | (hi << 4)));
                exp[size_t(j)] = 0.5f * float(iq4nl[lo]);
                exp[size_t(j + 16)] = 0.5f * float(iq4nl[hi]);
            }
            check_payload_type("iq4_nl", 20, p, exp, {});
        }
        {
            // scales_h=0, scales_l=0 -> ls=0 -> dl=-32 (d=1.0)
            std::vector<uint8_t> p; put_u16le(p, 0x3c00); put_u16le(p, 0);
            for (int i = 0; i < 4; ++i) p.push_back(0);
            std::vector<float> exp(256);
            for (int ib = 0; ib < 8; ++ib) {
                for (int j = 0; j < 16; ++j) {
                    const int lo = (j * 3 + ib) % 16, hi = (j * 5 + 1) % 16;
                    p.push_back(uint8_t(lo | (hi << 4)));
                    exp[size_t(ib * 32 + j)] = -32.0f * float(iq4nl[lo]);
                    exp[size_t(ib * 32 + j + 16)] = -32.0f * float(iq4nl[hi]);
                }
            }
            check_payload_type("iq4_xs", 23, p, exp, {});
        }
    }
    {
        // IQ grid rows 0..3 (transcribed from wire_dequant_tables.inc,
        // little-endian byte order within packed words).
        const uint8_t iq2rows[4][8] = {
            {8, 8, 8, 8, 8, 8, 8, 8},
            {43, 8, 8, 8, 8, 8, 8, 8},
            {25, 25, 8, 8, 8, 8, 8, 8},
            {8, 43, 8, 8, 8, 8, 8, 8},
        };
        const uint8_t iq3xxs[4][4] = {{4, 4, 4, 4}, {20, 4, 4, 4}, {36, 4, 4, 4}, {12, 12, 4, 4}};
        const uint8_t iq3s[4][4] = {{1, 1, 1, 1}, {3, 1, 1, 1}, {5, 1, 1, 1}, {11, 1, 1, 1}};
        const int8_t iq1s[4][8] = {
            {-1, -1, -1, -1, -1, -1, -1, -1},
            {1, -1, -1, -1, -1, -1, -1, -1},
            {0, 0, -1, -1, -1, -1, -1, -1},
            {-1, 1, -1, -1, -1, -1, -1, -1},
        };
        {   // IQ2_XXS (16): aux32[1]=0x10000000 -> db=0.75, signs idx 0
            std::vector<uint8_t> p; put_u16le(p, 0x4000);
            std::vector<float> exp(256);
            for (int ib = 0; ib < 8; ++ib) {
                p.insert(p.end(), {0, 1, 2, 3, 0, 0, 0, 0x10});
                for (int l = 0; l < 4; ++l)
                    for (int j = 0; j < 8; ++j)
                        exp[size_t(ib * 32 + l * 8 + j)] = 0.75f * float(iq2rows[l][j]);
            }
            check_payload_type("iq2_xxs", 16, p, exp, {});
        }
        {   // IQ2_XS (17): codes=l, scales nibbles 1/1 -> db=0.75
            std::vector<uint8_t> p; put_u16le(p, 0x4000);
            for (int ib = 0; ib < 8; ++ib)
                for (int l = 0; l < 4; ++l) { p.push_back(uint8_t(l)); p.push_back(0); }
            for (int ib = 0; ib < 8; ++ib) p.push_back(0x11);
            std::vector<float> exp(256);
            for (int ib = 0; ib < 8; ++ib)
                for (int l = 0; l < 4; ++l)
                    for (int j = 0; j < 8; ++j)
                        exp[size_t(ib * 32 + l * 8 + j)] = 0.75f * float(iq2rows[l][j]);
            check_payload_type("iq2_xs", 17, p, exp, {});
        }
        {   // IQ2_S (22): qs idx=l, qh=0, scales 0x11, signs 0 -> db=0.75
            std::vector<uint8_t> p; put_u16le(p, 0x4000);
            for (int ib = 0; ib < 8; ++ib) p.insert(p.end(), {0, 1, 2, 3});
            for (int i = 0; i < 32; ++i) p.push_back(0);      // signs @34
            for (int i = 0; i < 8; ++i) p.push_back(0);       // qh @66
            for (int i = 0; i < 8; ++i) p.push_back(0x11);    // scales @74
            std::vector<float> exp(256);
            for (int ib = 0; ib < 8; ++ib)
                for (int l = 0; l < 4; ++l)
                    for (int j = 0; j < 8; ++j)
                        exp[size_t(ib * 32 + l * 8 + j)] = 0.75f * float(iq2rows[l][j]);
            check_payload_type("iq2_s", 22, p, exp, {});
        }
        {   // IQ3_XXS (18): aux top nibble 1 -> db=1.5, signs idx 0
            std::vector<uint8_t> p; put_u16le(p, 0x4000);
            for (int ib = 0; ib < 8; ++ib)
                for (int l = 0; l < 4; ++l) { p.push_back(uint8_t(l)); p.push_back(uint8_t((l + 2) % 4)); }
            for (int ib = 0; ib < 8; ++ib) p.insert(p.end(), {0, 0, 0, 0x10});
            std::vector<float> exp(256);
            for (int ib = 0; ib < 8; ++ib)
                for (int l = 0; l < 4; ++l)
                    for (int j = 0; j < 4; ++j) {
                        exp[size_t(ib * 32 + l * 8 + j)] = 1.5f * float(iq3xxs[l][j]);
                        exp[size_t(ib * 32 + l * 8 + j + 4)] = 1.5f * float(iq3xxs[(l + 2) % 4][j]);
                    }
            check_payload_type("iq3_xxs", 18, p, exp, {});
        }
        {   // IQ3_S (21): scales 0x01 -> db1=3 db2=1, qh=0 signs=0
            std::vector<uint8_t> p; put_u16le(p, 0x3c00);
            for (int i = 0; i < 64; ++i) p.push_back(uint8_t((i / 2) % 4));
            for (int i = 0; i < 8; ++i) p.push_back(0);       // qh
            for (int i = 0; i < 32; ++i) p.push_back(0);      // signs
            for (int i = 0; i < 4; ++i) p.push_back(0x01);    // scales
            std::vector<float> exp(256);
            for (int pair = 0; pair < 4; ++pair) {
                for (int half = 0; half < 2; ++half) {
                    const float db = half ? 1.0f : 3.0f;
                    for (int l = 0; l < 4; ++l)
                        for (int j = 0; j < 4; ++j) {
                            exp[size_t(pair * 64 + half * 32 + l * 8 + j)] = db * float(iq3s[l][j]);
                            exp[size_t(pair * 64 + half * 32 + l * 8 + j + 4)] = db * float(iq3s[l][j]);
                        }
                }
            }
            check_payload_type("iq3_s", 21, p, exp, {});
        }
        {   // IQ1_S (19): qhb=0 -> dl=1 delta=+0.125; qs idx pattern
            std::vector<uint8_t> p; put_u16le(p, 0x3c00);
            for (int ib = 0; ib < 8; ++ib) {
                if (ib % 2 == 0) p.insert(p.end(), {0, 1, 2, 3});
                else p.insert(p.end(), {3, 2, 1, 0});
            }
            for (int i = 0; i < 16; ++i) p.push_back(0);
            std::vector<float> exp(256);
            for (int ib = 0; ib < 8; ++ib)
                for (int l = 0; l < 4; ++l) {
                    const int idx = (ib % 2 == 0) ? l : 3 - l;
                    for (int j = 0; j < 8; ++j)
                        exp[size_t(ib * 32 + l * 8 + j)] = float(iq1s[idx][j]) + 0.125f;
                }
            check_payload_type("iq1_s", 19, p, exp, {});
        }
        {   // IQ1_M (29): scb crafted for d=1.0, dl=1, delta=+0.125
            std::vector<uint8_t> p;
            for (int ib = 0; ib < 8; ++ib) {
                if (ib % 2 == 0) p.insert(p.end(), {0, 1, 2, 3});
                else p.insert(p.end(), {3, 2, 1, 0});
            }
            for (int i = 0; i < 16; ++i) p.push_back(0);
            put_u16le(p, 0x0000); put_u16le(p, 0x0000); put_u16le(p, 0xC000); put_u16le(p, 0x3000);
            std::vector<float> exp(256);
            for (int ib = 0; ib < 8; ++ib)
                for (int l = 0; l < 4; ++l) {
                    const int idx = (ib % 2 == 0) ? l : 3 - l;
                    for (int j = 0; j < 8; ++j)
                        exp[size_t(ib * 32 + l * 8 + j)] = float(iq1s[idx][j]) + 0.125f;
                }
            check_payload_type("iq1_m", 29, p, exp, {});
        }
    }
    {
        // TQ1_0 (34) / TQ2_0 (35): formula-transcribed expectations.
        const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
        {
            std::vector<uint8_t> p(54, 0);
            p[52] = 0x00; p[53] = 0x38; // d=0.5
            for (int i = 0; i < 48; ++i) p[size_t(i)] = uint8_t((i * 7 + 1) % 256);
            const uint8_t qhp[4] = {0x10, 0x55, 0xaa, 0xff};
            std::memcpy(p.data() + 48, qhp, 4);
            std::vector<float> exp;
            auto emit = [&](const uint8_t* qs, int len, int nn) {
                for (int n = 0; n < nn; ++n)
                    for (int m = 0; m < len; ++m) {
                        const uint8_t q = uint8_t(qs[m] * pow3[n]);
                        const int xi = int((uint32_t(q) * 3) >> 8);
                        exp.push_back(float(xi - 1) * 0.5f);
                    }
            };
            emit(p.data(), 32, 5);
            emit(p.data() + 32, 16, 5);
            emit(p.data() + 48, 4, 4);
            check_payload_type("tq1_0", 34, p, exp, {});
        }
        {
            std::vector<uint8_t> p(66, 0);
            p[64] = 0x00; p[65] = 0x34; // d=0.25
            for (int i = 0; i < 64; ++i) p[size_t(i)] = uint8_t((i * 13) % 256);
            std::vector<float> exp;
            for (int j = 0; j < 64; j += 32)
                for (int l = 0; l < 4; ++l)
                    for (int m = 0; m < 32; ++m)
                        exp.push_back(float(int(int8_t((p[size_t(j + m)] >> (l * 2)) & 3)) - 1) * 0.25f);
            check_payload_type("tq2_0", 35, p, exp, {});
        }
    }
    {
        // MXFP4 (39): scale byte 0x80 -> d=1.0 (e8m0 halved convention).
        const int8_t fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        std::vector<uint8_t> p; p.push_back(0x80);
        std::vector<float> exp(32);
        for (int j = 0; j < 16; ++j) {
            const int lo = (j * 3) % 16, hi = (j * 7 + 2) % 16;
            p.push_back(uint8_t(lo | (hi << 4)));
            exp[size_t(j)] = float(fp4[lo]);
            exp[size_t(j + 16)] = float(fp4[hi]);
        }
        check_payload_type("mxfp4", 39, p, exp, {});
        // NVFP4 (40): scale bytes 0x40 (ue4m3 halved -> 1.0).
        std::vector<uint8_t> p2 = {0x40, 0x40, 0x40, 0x40};
        std::vector<float> exp2(64);
        for (int s = 0; s < 4; ++s)
            for (int j = 0; j < 8; ++j) {
                const int lo = (j * 3 + s) % 16, hi = (j * 5 + s + 1) % 16;
                p2.push_back(uint8_t(lo | (hi << 4)));
                exp2[size_t(s * 16 + j)] = float(fp4[lo]);
                exp2[size_t(s * 16 + j + 8)] = float(fp4[hi]);
            }
        check_payload_type("nvfp4", 40, p2, exp2, {});
    }

    // ---- QMN1 payload path: writer overload + decode-equal ----
    {
        quant::MockArchSpec spec;
        spec.wire = "llama";
        const std::vector<uint8_t> gguf_bytes = quant::build_mock_dense_bytes(spec);
        const auto manifest = quant::parse_mock_gguf(gguf_bytes);
        std::unordered_map<std::string, std::vector<float>> payload_map;
        for (const auto& [name, dims] : manifest.tensors) {
            int64_t n = 1;
            for (int d = 0; d < 4; ++d) n *= dims[d];
            payload_map[name] = gen_f32_tensor(name, n);
        }
        const std::string path = tmp_path("quant_qmn1_payload.quant");
        std::string error;
        CHECK(quant::write_quant_arch_file(manifest, payload_map, path, &error));
        if (failures != 0) std::printf("qmn1 write error: %s\n", error.c_str());
        quant::QuantArchPayloads payloads;
        CHECK(quant::load_quant_arch_file(path, payloads, &error));
        if (failures != 0) std::printf("qmn1 payload error: %s\n", error.c_str());
        CHECK(payloads.f32_tensors.size() == manifest.tensors.size());
        for (const auto& [name, buf] : payload_map) {
            auto it = payloads.f32_tensors.find(name);
            CHECK(it != payloads.f32_tensors.end() && it->second == buf);
        }
        auto gguf_res = quant::make_arch_model_from_bytes(gguf_bytes);
        auto quant_res = quant::make_arch_model_from_quant(path);
        CHECK(gguf_res.model != nullptr);
        CHECK(quant_res.model != nullptr);
        if (gguf_res.model && quant_res.model) {
            std::vector<float> lg, lq;
            const auto pin = quant::quant_arch_payload_inputs(payloads);
            if (run_decode("qmn1_payload", *gguf_res.model, lg) &&
                run_decode_with("qmn1_payload", *quant_res.model, pin, lq)) {
                CHECK(lg.size() == lq.size() && !lg.empty());
                CHECK(std::memcmp(lg.data(), lq.data(), lg.size() * sizeof(float)) == 0);
            }
        }
        // Writer loud failures: unknown name / wrong size.
        {
            auto bad = payload_map;
            bad["nope"] = {1.0f};
            CHECK(!quant::write_quant_arch_file(manifest, bad, path, &error));
            CHECK(error.find("unknown tensor") != std::string::npos);
            bad = payload_map;
            bad.begin()->second = {1.0f};
            CHECK(!quant::write_quant_arch_file(manifest, bad, path, &error));
            CHECK(error.find("elements, expected") != std::string::npos);
        }
        std::error_code ec; std::filesystem::remove(path, ec);
    }

    // ---- factory gap: QW01 file with Q4_1 (unmapped) tensor ----
    // Manifest-only load stays loud by name; factory load succeeds
    // via the decoded payload manifest and decodes equal.
    {
        quant::MockArchSpec spec;
        spec.wire = "llama";
        const std::vector<uint8_t> gguf_bytes = quant::build_mock_dense_bytes(spec);
        const auto manifest = quant::parse_mock_gguf(gguf_bytes);
        // token_embd [32,50] as Q4_1: 50 blocks x 20B (d=0.25, m=0).
        std::vector<WireTensorIn> tensors;
        std::vector<float> tok_expected;
        int64_t tok_elems = 1;
        for (int d = 0; d < 4; ++d) tok_elems *= manifest.tensors.at("token_embd.weight")[static_cast<size_t>(d)];
        tok_expected.assign(static_cast<size_t>(tok_elems), 0.0f);
        for (const auto& [name, dims] : manifest.tensors) {
            WireTensorIn t;
            t.name = name;
            uint32_t ndims = 1;
            for (uint32_t d = 0; d < 4; ++d) if (dims[d] != 1) ndims = d + 1;
            for (int32_t d = int32_t(ndims) - 1; d >= 0; --d) t.wire_dims.push_back(uint64_t(dims[size_t(d)]));
            if (name == "token_embd.weight") {
                t.code = 3;
                for (int64_t b = 0; b < tok_elems / 32; ++b) {
                    put_u16le(t.bytes, 0x3400); // d=0.25
                    put_u16le(t.bytes, 0x0000); // m=0
                    for (int j = 0; j < 16; ++j) {
                        const int lo = int((b * 32 + j) % 16), hi = int((b * 32 + j + 16) % 16);
                        t.bytes.push_back(uint8_t(lo | (hi << 4)));
                        tok_expected[size_t(b * 32 + j)] = float(lo) * 0.25f;
                        tok_expected[size_t(b * 32 + j + 16)] = float(hi) * 0.25f;
                    }
                }
            } else {
                int64_t n = 1;
                for (int d = 0; d < 4; ++d) n *= dims[d];
                t.code = 0;
                const std::vector<float> buf = gen_f32_tensor(name, n);
                t.bytes.resize(buf.size() * sizeof(float));
                std::memcpy(t.bytes.data(), buf.data(), t.bytes.size());
            }
            tensors.push_back(std::move(t));
        }
        const std::string path = tmp_path("quant_factory_q41.quant");
        CHECK(write_wire_quant_file(path, &manifest, tensors));
        std::string error;
        quant::FusionFileManifest mm;
        CHECK(!quant::load_quant_arch_manifest(path, mm, &error));
        CHECK(error.find("ArchElemType mapping") != std::string::npos);
        auto quant_res = quant::make_arch_model_from_quant(path);
        CHECK(quant_res.model != nullptr);
        if (!quant_res.model) std::printf("factory error: %s\n", quant_res.error.c_str());
        auto gguf_res = quant::make_arch_model_from_bytes(gguf_bytes);
        CHECK(gguf_res.model != nullptr);
        if (gguf_res.model && quant_res.model) {
            quant::QuantArchPayloads payloads;
            CHECK(quant::load_quant_arch_file(path, payloads, &error));
            auto tit = payloads.f32_tensors.find("token_embd.weight");
            CHECK(tit != payloads.f32_tensors.end() && tit->second == tok_expected);
            std::unordered_map<std::string, quant::FusionExecutorInput> extra;
            extra["token_embd.weight"] = quant::FusionExecutorInput{tok_expected.data(), tok_elems};
            std::vector<float> lg, lq;
            const auto pin = quant::quant_arch_payload_inputs(payloads);
            if (run_decode_with("factory_q41", *gguf_res.model, extra, lg) &&
                run_decode_with("factory_q41", *quant_res.model, pin, lq)) {
                CHECK(lg.size() == lq.size() && !lg.empty());
                CHECK(std::memcmp(lg.data(), lq.data(), lg.size() * sizeof(float)) == 0);
            }
        }
        std::error_code ec; std::filesystem::remove(path, ec);
    }
    // Loud: SHA256-tagged file with corrupt trailer -> named mismatch.
    {
        quant::MockArchSpec spec; spec.wire = "llama";
        const auto manifest = quant::parse_mock_gguf(quant::build_mock_dense_bytes(spec));
        const std::string path = tmp_path("quant_sha.quant");
        std::string error;
        CHECK(quant::write_quant_arch_file(manifest, path, &error));
        {
            std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
            CHECK(bool(f));
            f.seekp(8);
            uint32_t flags = quant::QUANT_FLAG_SHA256_TAG;
            f.write(reinterpret_cast<const char*>(&flags), 4);
            f.seekp(0, std::ios::end);
            const char zeros[32] = {};
            f.write(zeros, 32);
        }
        quant::FusionFileManifest m;
        CHECK(!quant::load_quant_arch_manifest(path, m, &error));
        CHECK(error.find("SHA256") != std::string::npos);
        std::error_code ec; std::filesystem::remove(path, ec);
    }


    // ---- Universal adapter: classify + FQM1/MTMDQ1/HQNT1/bare ----
    {
        quant::MockArchSpec spec;
        spec.wire = "llama";
        const std::vector<uint8_t> gguf_bytes = quant::build_mock_dense_bytes(spec);
        auto manifest = quant::parse_mock_gguf(gguf_bytes);

        // FQM1 envelope file: config = FQM1 || u32 len || JSON; tensors
        // as Q_32 blocks via the QMN1 payload writer layout is manual
        // here (bare container with real blocks).
        auto f32_payload_map = [&]() {
            std::unordered_map<std::string, std::vector<float>> m;
            for (const auto& [name, dims] : manifest.tensors) {
                int64_t n = 1;
                for (int d = 0; d < 4; ++d) n *= dims[d];
                m[name] = gen_f32_tensor(name, n);
            }
            return m;
        };
        auto payload_map = f32_payload_map();

        auto kv_json = [&](const quant::FusionKvValue& v) -> std::string {
            switch (v.kind) {
                case quant::FusionKvValue::Kind::kU32: return std::to_string(v.u64);
                case quant::FusionKvValue::Kind::kI32: return std::to_string(v.i64);
                case quant::FusionKvValue::Kind::kU64: return std::to_string(v.u64);
                case quant::FusionKvValue::Kind::kI64: return std::to_string(v.i64);
                case quant::FusionKvValue::Kind::kF32: return std::to_string(v.f64);
                case quant::FusionKvValue::Kind::kF64: return std::to_string(v.f64);
                case quant::FusionKvValue::Kind::kBool: return v.boolean ? "true" : "false";
                case quant::FusionKvValue::Kind::kStr: return "\"" + v.str + "\"";
                case quant::FusionKvValue::Kind::kArrU32: {
                    std::string s = "[";
                    for (size_t i = 0; i < v.arr_u32.size(); ++i) { if (i) s += ","; s += std::to_string(v.arr_u32[i]); }
                    return s + "]";
                }
                case quant::FusionKvValue::Kind::kArrF32: {
                    std::string s = "[";
                    for (size_t i = 0; i < v.arr_f32.size(); ++i) { if (i) s += ","; s += std::to_string(v.arr_f32[i]); }
                    return s + "]";
                }
                case quant::FusionKvValue::Kind::kArrStr: {
                    std::string s = "[";
                    for (size_t i = 0; i < v.arr_str.size(); ++i) { if (i) s += ","; s += "\"" + v.arr_str[i] + "\""; }
                    return s + "]";
                }
            }
            return "null";
        };

        const std::string fqm_path = tmp_path("quant_fqm1.quant");
        {
            std::string json = "{\"format\":\"fusion-server-quant-v1\",\"metadata\":{";
            bool first = true;
            for (const auto& [k, v] : manifest.kv) {
                if (!first) json += ",";
                first = false;
                json += "\"" + k + "\":" + kv_json(v);
            }
            json += "},\"tensors\":{";
            first = true;
            for (const auto& [name, dims] : manifest.tensors) {
                if (!first) json += ",";
                first = false;
                uint32_t ndims = 1;
                for (uint32_t d = 0; d < 4; ++d) if (dims[d] != 1) ndims = d + 1;
                json += "\"" + name + "\":{\"dims\":[";
                for (int32_t d = int32_t(ndims) - 1; d >= 0; --d) {
                    if (d != int32_t(ndims) - 1) json += ",";
                    json += std::to_string(dims[size_t(d)]);
                }
                json += "]}";
            }
            json += "}}";
            std::vector<uint8_t> config;
            config.insert(config.end(), {'F', 'Q', 'M', '1'});
            const uint32_t len = uint32_t(json.size());
            for (int i = 0; i < 4; ++i) config.push_back(uint8_t(len >> (8 * i)));
            config.insert(config.end(), json.begin(), json.end());

            quant::QuantWriter writer(fqm_path);
            quant::QuantHeader hdr{};
            std::memcpy(hdr.magic, "QUA1", 4);
            hdr.version = 1; hdr.flags = 0;
            hdr.config_size = static_cast<uint32_t>(config.size());
            writer.write_header(hdr, config.data());
            std::vector<quant::FormatBlockEntry> ft;
            std::vector<quant::TensorEntry> tt;
            std::vector<std::string> names;
            for (const auto& [name, dims0] : manifest.tensors) {
                (void) dims0;
                const uint32_t id = uint32_t(ft.size());
                ft.push_back(quant::FormatBlockEntry{id, uint8_t(quant::Format::Q_32), 0});
                tt.push_back(quant::TensorEntry{uint16_t(name.size()), id, 1});
                names.push_back(name);
            }
            writer.write_format_table(ft);
            writer.write_tensor_table(tt, names);
            for (const auto& [name, dims0] : manifest.tensors) {
                (void) dims0;
                quant::BlockData block;
                block.format = quant::Format::Q_32;
                block.num_weights = uint32_t(payload_map[name].size());
                block.indices.resize(payload_map[name].size() * sizeof(float));
                std::memcpy(block.indices.data(), payload_map[name].data(), block.indices.size());
                writer.write_block(block);
            }
            writer.close();
        }
        CHECK(quant::classify_quant_file(fqm_path) == quant::QuantFileClass::kFqm1Envelope);
        quant::QuantUniversalLoad uload;
        std::string error;
        CHECK(quant::load_quant_universal(fqm_path, uload, &error));
        CHECK(uload.cls == quant::QuantFileClass::kFqm1Envelope);
        CHECK(uload.payloads.f32_tensors.size() == manifest.tensors.size());
        for (const auto& [name, buf] : payload_map) {
            auto it = uload.payloads.f32_tensors.find(name);
            CHECK(it != uload.payloads.f32_tensors.end() && it->second == buf);
        }
        auto gguf_res = quant::make_arch_model_from_bytes(gguf_bytes);
        auto uni_res = quant::make_arch_model_from_quant_universal(fqm_path, &uload);
        CHECK(gguf_res.model != nullptr);
        CHECK(uni_res.model != nullptr);
        if (gguf_res.model && uni_res.model) {
            std::vector<float> lg, lq;
            const auto pin = quant::quant_arch_payload_inputs(uload.payloads);
            if (run_decode("fqm1_universal", *gguf_res.model, lg) &&
                run_decode_with("fqm1_universal", *uni_res.model, pin, lq)) {
                CHECK(lg.size() == lq.size() && !lg.empty());
                CHECK(std::memcmp(lg.data(), lq.data(), lg.size() * sizeof(float)) == 0);
            }
        }
        { std::error_code ec; std::filesystem::remove(fqm_path, ec); }

        // Bare flat (config_size=0, no wire) -> classify + loud.
        const std::string bare_path = tmp_path("quant_bare.quant");
        {
            quant::QuantWriter writer(bare_path);
            quant::QuantHeader hdr{};
            std::memcpy(hdr.magic, "QUA1", 4);
            hdr.version = 1; hdr.flags = 0; hdr.config_size = 0;
            writer.write_header(hdr, nullptr);
            writer.write_format_table({});
            writer.write_tensor_table({}, {});
            writer.close();
        }
        CHECK(quant::classify_quant_file(bare_path) == quant::QuantFileClass::kBareFlat);
        quant::QuantUniversalLoad bl;
        CHECK(!quant::load_quant_universal(bare_path, bl, &error));
        CHECK(error.find("bare-flat") != std::string::npos);
        { std::error_code ec; std::filesystem::remove(bare_path, ec); }

        // MTMDQ1 / HQNT1 config magics -> classify + routed loud error.
        for (int mm = 0; mm < 2; ++mm) {
            const std::string mmpath = tmp_path(mm ? "quant_hqnt1.quant" : "quant_mtmdq1.quant");
            std::vector<uint8_t> cfg;
            if (mm) cfg = {'H', 'Q', 'N', 'T', '1'};
            else cfg = {'M', 'T', 'M', 'D', 'Q', '1', 0, 0};
            quant::QuantWriter writer(mmpath);
            quant::QuantHeader hdr{};
            std::memcpy(hdr.magic, "QUA1", 4);
            hdr.version = 1; hdr.flags = 0;
            hdr.config_size = static_cast<uint32_t>(cfg.size());
            writer.write_header(hdr, cfg.data());
            writer.write_format_table({});
            writer.write_tensor_table({}, {});
            writer.close();
            const auto expect = mm ? quant::QuantFileClass::kHqnt1 : quant::QuantFileClass::kMtmdq1;
            CHECK(quant::classify_quant_file(mmpath) == expect);
            quant::QuantUniversalLoad ml;
            CHECK(!quant::load_quant_universal(mmpath, ml, &error));
            CHECK(error.find("mtmd") != std::string::npos);
            std::error_code ec; std::filesystem::remove(mmpath, ec);
        }

        // Unknown magic -> kUnknown + loud.
        const std::string bad_path = tmp_path("quant_unknown.quant");
        { std::ofstream f(bad_path, std::ios::binary); f << "GGUF........"; }
        CHECK(quant::classify_quant_file(bad_path) == quant::QuantFileClass::kUnknown);
        { std::error_code ec; std::filesystem::remove(bad_path, ec); }
    }
if (failures == 0) {
        std::printf("test_quant_arch_load: ALL OK\n");
        return 0;
    }
    std::printf("test_quant_arch_load: %d failure(s)\n", failures);
    return 1;
}
