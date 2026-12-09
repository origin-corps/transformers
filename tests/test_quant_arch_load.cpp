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
if (failures == 0) {
        std::printf("test_quant_arch_load: ALL OK\n");
        return 0;
    }
    std::printf("test_quant_arch_load: %d failure(s)\n", failures);
    return 1;
}
