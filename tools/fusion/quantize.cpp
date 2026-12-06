// ============================================================================
// fusion-quantize - quantize a GGUF model through tensor-core.
//
// Ported from the reference quantize tool in the pinned upstream tree
// (tools/quantize/quantize.cpp @4f96610) onto the vendored tensor-core
// public API (quant_tensor_quantize_chunk + GGUF container). Preserved
// semantics: 1-D tensors and (with --leave-output-tensor) output.weight
// stay floating point; already-quantized inputs are refused unless
// --allow-requantize; types that require an importance matrix need
// --imatrix. Fusion difference: tensor selection is by shape/name only -
// per-arch tensor rules (attn_v/output special-casing by architecture)
// belong to the L1 QuantArch layer and are listed as a known gap in
// README-L7.md. Type names are tensor-core type names (Q8_0, Q4_K, ...),
// which are wire identifiers (exempt, listed in README-L7.md).
// ============================================================================
#include "fusion_common.h"
#include "fusion_gguf.h"

#include <map>

namespace {

struct Args {
    std::string in_path, out_path, type_name = "Q8_0", imatrix_path;
    bool dry_run = false, allow_requantize = false, leave_output = false;
    int threads = 0;
};

const char* kUsage =
    "Usage: fusion-quantize <in.gguf> <out.gguf> <type> [options]\n"
    "       fusion-quantize --dry-run <in.gguf> <type>\n"
    "  <type>                tensor-core type: F32 F16 BF16 Q8_0 Q4_0 Q4_1 Q5_0 Q5_1\n"
    "                        Q2_K Q3_K Q4_K Q5_K Q6_K Q8_K IQ2_XXS IQ2_XS IQ3_XXS\n"
    "                        IQ1_S IQ4_NL IQ3_S IQ1_M TQ1_0 TQ2_0 MXFP4 NVFP4 Q1_0\n"
    "  --imatrix <path>      Importance GGUF from fusion-imatrix (required for IQ types)\n"
    "  --allow-requantize    Dequantize + requantize already-quantized tensors\n"
    "  --leave-output-tensor Keep output.weight unquantized\n"
    "  --dry-run             Print the plan (types + sizes) without writing\n"
    "  --threads <n>         Accepted for CLI parity (quantize_chunk is serial here)\n"
    "  --version             Print version and exit";

bool parse_type(const std::string& s, quant_tensor_type& out) {
    static const std::map<std::string, quant_tensor_type> kTypes = {
        {"F32", QUANT_TENSOR_TYPE_F32},   {"F16", QUANT_TENSOR_TYPE_F16},
        {"BF16", QUANT_TENSOR_TYPE_BF16}, {"Q4_0", QUANT_TENSOR_TYPE_Q4_0},
        {"Q4_1", QUANT_TENSOR_TYPE_Q4_1}, {"Q5_0", QUANT_TENSOR_TYPE_Q5_0},
        {"Q5_1", QUANT_TENSOR_TYPE_Q5_1}, {"Q8_0", QUANT_TENSOR_TYPE_Q8_0},
        {"Q8_1", QUANT_TENSOR_TYPE_Q8_1}, {"Q2_K", QUANT_TENSOR_TYPE_Q2_K},
        {"Q3_K", QUANT_TENSOR_TYPE_Q3_K}, {"Q4_K", QUANT_TENSOR_TYPE_Q4_K},
        {"Q5_K", QUANT_TENSOR_TYPE_Q5_K}, {"Q6_K", QUANT_TENSOR_TYPE_Q6_K},
        {"Q8_K", QUANT_TENSOR_TYPE_Q8_K}, {"IQ2_XXS", QUANT_TENSOR_TYPE_IQ2_XXS},
        {"IQ2_XS", QUANT_TENSOR_TYPE_IQ2_XS}, {"IQ3_XXS", QUANT_TENSOR_TYPE_IQ3_XXS},
        {"IQ1_S", QUANT_TENSOR_TYPE_IQ1_S},   {"IQ4_NL", QUANT_TENSOR_TYPE_IQ4_NL},
        {"IQ3_S", QUANT_TENSOR_TYPE_IQ3_S},   {"IQ1_M", QUANT_TENSOR_TYPE_IQ1_M},
        {"TQ1_0", QUANT_TENSOR_TYPE_TQ1_0},   {"TQ2_0", QUANT_TENSOR_TYPE_TQ2_0},
        {"MXFP4", QUANT_TENSOR_TYPE_MXFP4},   {"NVFP4", QUANT_TENSOR_TYPE_NVFP4},
        {"Q1_0", QUANT_TENSOR_TYPE_Q1_0},
    };
    auto it = kTypes.find(s);
    if (it == kTypes.end()) return false;
    out = it->second;
    return true;
}

// Read raw payload bytes of tensor `tid` from `path` using ctx offsets.
std::vector<uint8_t> read_tensor_bytes(gguf_context* ctx, const std::string& path,
                                       int64_t tid) {
    const size_t bytes = gguf_get_tensor_size(ctx, tid);
    std::vector<uint8_t> raw(bytes);
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot reopen: " + path);
    const long off =
        (long)(gguf_get_data_offset(ctx) + gguf_get_tensor_offset(ctx, tid));
    const bool ok = std::fseek(f, off, SEEK_SET) == 0 &&
                    std::fread(raw.data(), 1, bytes, f) == bytes;
    std::fclose(f);
    if (!ok) throw std::runtime_error("short read on tensor payload");
    return raw;
}

}  // namespace

int main(int argc, char** argv) {
    using namespace quant::cli_parse;
    if (fusion_tools::handle_help_version(argc, argv, kUsage)) return 0;

    Args args;
    std::vector<std::string> positional;
    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (std::strcmp(a, "--dry-run") == 0)
            args.dry_run = true;
        else if (std::strcmp(a, "--allow-requantize") == 0)
            args.allow_requantize = true;
        else if (std::strcmp(a, "--leave-output-tensor") == 0)
            args.leave_output = true;
        else if (std::strcmp(a, "--imatrix") == 0)
            args.imatrix_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "--threads") == 0)
            args.threads = parse_int(a, next_value(argc, argv, i));
        else if (a[0] == '-')
            unknown_argument(a);
        else
            positional.push_back(a);
    }
    if (args.dry_run) {
        if (positional.size() != 2) {
            std::cerr << "Error: --dry-run needs <in.gguf> <type>\n";
            return 1;
        }
        args.in_path = positional[0];
        args.type_name = positional[1];
    } else {
        if (positional.size() != 3) {
            std::cerr << "Error: needs <in.gguf> <out.gguf> <type>\n" << kUsage << "\n";
            return 1;
        }
        args.in_path = positional[0];
        args.out_path = positional[1];
        args.type_name = positional[2];
    }

    quant_tensor_type target;
    if (!parse_type(args.type_name, target)) {
        std::cerr << "Error: unknown type '" << args.type_name << "'\n";
        return 1;
    }
    if (args.threads < 0) {
        std::cerr << "Error: --threads must be >= 0\n";
        return 1;
    }

    try {
        fusion_tools::GgufFile src = fusion_tools::open_gguf(args.in_path, false);

        // Optional importance matrices, keyed by GGUF tensor name.
        std::map<std::string, std::vector<float>> imatrix;
        if (!args.imatrix_path.empty()) {
            fusion_tools::GgufFile im =
                fusion_tools::open_gguf(args.imatrix_path, false);
            const int64_t n = gguf_get_n_tensors(im.gguf);
            for (int64_t i = 0; i < n; i++) {
                const char* name = gguf_get_tensor_name(im.gguf, i);
                std::vector<float> v;
                int64_t ne0 = 0, ne1 = 0;
                if (fusion_tools::gguf_tensor_as_f32(im.gguf, args.imatrix_path,
                                                     name, v, ne0, ne1))
                    imatrix[name] = std::move(v);
            }
        }
        const bool needs_imatrix = quant_tensor_quantize_requires_imatrix(target);

        struct Plan {
            int64_t tid;
            std::string name;
            quant_tensor_type dst_type;
            size_t dst_bytes;
            bool quantize;
        };
        std::vector<Plan> plans;
        const int64_t n_tensors = gguf_get_n_tensors(src.gguf);
        uint64_t total_in = 0, total_out = 0;
        for (int64_t tid = 0; tid < n_tensors; tid++) {
            const char* name_c = gguf_get_tensor_name(src.gguf, tid);
            const std::string name = name_c ? name_c : "";
            const int64_t* ne = gguf_get_tensor_ne(src.gguf, tid);
            const quant_tensor_type src_type = gguf_get_tensor_type(src.gguf, tid);
            size_t src_bytes = gguf_get_tensor_size(src.gguf, tid);
            total_in += src_bytes;

            const bool is_1d = ne[1] <= 1;
            const bool is_output = name == "output.weight";
            const bool already_quant = quant_tensor_is_quantized(src_type);
            const bool is_2d = ne[2] <= 1;  // rows handled by quantize_chunk
            bool quantize = !is_1d && is_2d && !(args.leave_output && is_output) &&
                            target != QUANT_TENSOR_TYPE_F32;
            if (quantize && already_quant && !args.allow_requantize) {
                std::cerr << "Error: tensor '" << name << "' is already quantized ("
                          << quant_tensor_type_name(src_type)
                          << "); pass --allow-requantize to redo it\n";
                return 1;
            }
            if (quantize && needs_imatrix && imatrix.count(name) == 0 &&
                imatrix.count(name + ".imatrix") == 0) {
                std::cerr << "Error: type " << args.type_name
                          << " requires an importance matrix for tensor '" << name
                          << "'; pass --imatrix <file>\n";
                return 1;
            }
            size_t dst_bytes = src_bytes;
            quant_tensor_type dst_type = src_type;
            if (quantize) {
                dst_type = target;
                dst_bytes = quant_tensor_row_size(target, ne[0]) * (size_t)ne[1];
            } else if (already_quant && target == QUANT_TENSOR_TYPE_F32) {
                // F32 target: dequantize everything to F32 (copy path below
                // converts through traits).
            }
            total_out += dst_bytes;
            plans.push_back({tid, name, dst_type, dst_bytes, quantize});
        }

        if (args.dry_run) {
            for (const auto& p : plans)
                std::printf("%-40s -> %-6s %8zu bytes\n", p.name.c_str(),
                            quant_tensor_type_name(p.dst_type), p.dst_bytes);
            std::printf("total: %llu -> %llu bytes (type %s)\n",
                        (unsigned long long)total_in, (unsigned long long)total_out,
                        args.type_name.c_str());
            return 0;
        }

        fusion_tools::GgufBuilder builder((size_t)total_out);
        builder.copy_kv_from(src.gguf);
        quant_tensor_quantize_init(target);
        for (const auto& p : plans) {
            const int64_t* ne = gguf_get_tensor_ne(src.gguf, p.tid);
            const quant_tensor_type src_type = gguf_get_tensor_type(src.gguf, p.tid);
            if (p.quantize) {
                // Dequantize source rows to F32 (identity for F32/F16/BF16
                // via traits), then quantize_chunk into the destination.
                std::vector<float> f32;
                int64_t fne0 = 0, fne1 = 0;
                if (!fusion_tools::gguf_tensor_as_f32(src.gguf, args.in_path,
                                                      p.name, f32, fne0, fne1))
                    throw std::runtime_error("cannot float-convert tensor " + p.name);
                const float* imp = nullptr;
                std::vector<float> imp_store;
                auto iit = imatrix.find(p.name + ".imatrix");
                if (iit == imatrix.end()) iit = imatrix.find(p.name);
                if (iit != imatrix.end() && (int64_t)iit->second.size() == ne[0]) {
                    imp_store = iit->second;
                    imp = imp_store.data();
                }
                std::vector<uint8_t> dst(p.dst_bytes, 0);
                quant_tensor_quantize_chunk(target, f32.data(), dst.data(), 0, ne[1],
                                            ne[0], imp);
                builder.add_raw(p.name, target, ne[0], ne[1], dst.data(), dst.size());
            } else if (target == QUANT_TENSOR_TYPE_F32 &&
                       quant_tensor_is_quantized(src_type) && ne[2] <= 1) {
                // Explicit F32 target: dequantize via traits (2-D only;
                // higher-rank quantized tensors copy through unchanged).
                std::vector<float> f32;
                int64_t fne0 = 0, fne1 = 0;
                if (!fusion_tools::gguf_tensor_as_f32(src.gguf, args.in_path,
                                                      p.name, f32, fne0, fne1))
                    throw std::runtime_error("cannot float-convert tensor " + p.name);
                builder.add_f32_2d(p.name, ne[0], ne[1], f32.data());
            } else {
                // Copy-through in stored type/shape (raw bytes, any rank).
                auto raw = read_tensor_bytes(src.gguf, args.in_path, p.tid);
                builder.add_raw_nd(p.name, src_type, ne, raw.data(), raw.size());
            }
        }
        quant_tensor_quantize_free();
        if (!builder.write(args.out_path)) {
            std::cerr << "Error: failed to write " << args.out_path << "\n";
            return 1;
        }
        std::printf("Wrote %s (%s): %llu -> %llu bytes, %zu tensors\n",
                    args.out_path.c_str(), args.type_name.c_str(),
                    (unsigned long long)total_in, (unsigned long long)total_out,
                    plans.size());
        return 0;
    } catch (const std::exception& e) {
        quant_tensor_quantize_free();
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
