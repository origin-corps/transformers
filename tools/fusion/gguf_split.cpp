// ============================================================================
// fusion-gguf-split - split/merge GGUF files by tensor payload size.
//
// Ported from the reference gguf-split tool in the pinned upstream tree
// (tools/gguf-split/gguf-split.cpp @4f96610). Same contract: split a GGUF
// into numbered parts under a size cap (metadata KV copied to every part,
// general.split.* keys record position), merge parts back, or extract a
// single tensor with --no-split. Implemented over the tensor-core GGUF
// public API (payloads moved by file offset, shapes preserved verbatim).
// ============================================================================
#include "fusion_common.h"
#include "fusion_gguf.h"

#include <filesystem>
#include <set>

namespace {

struct Args {
    std::string in_path, out_path;
    std::vector<std::string> merge_paths;
    std::string no_split_tensor;
    double max_mb = 0.0;  // 0 = no limit apart from single tensors
};

const char* kUsage =
    "Usage: fusion-gguf-split <in.gguf> [--max-size <mb>] [-o <dir-or-file>]\n"
    "       fusion-gguf-split --no-split <tensor-name> <in.gguf> -o <out.gguf>\n"
    "       fusion-gguf-split --merge <part1> <part2> [...] -o <out.gguf>\n"
    "  --max-size <mb>        Max MiB of tensor payload per part (default: unlimited)\n"
    "  --no-split <name>      Write only the named tensor\n"
    "  --merge <parts...>     Merge split parts into one file\n"
    "  -o, --out <path>       Output file (merge/no-split) or directory (split)\n"
    "  --version              Print version and exit\n"
    "Split parts are named <base>-NNNNN-of-NNNNN.gguf next to the input\n"
    "(or in --out directory when given).";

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

void add_tensor_from(fusion_tools::GgufBuilder& builder, gguf_context* ctx,
                     const std::string& path, int64_t tid) {
    const char* name_c = gguf_get_tensor_name(ctx, tid);
    const int64_t* ne = gguf_get_tensor_ne(ctx, tid);
    const quant_tensor_type type = gguf_get_tensor_type(ctx, tid);
    auto raw = read_tensor_bytes(ctx, path, tid);
    builder.add_raw_nd(name_c ? name_c : "", type, ne, raw.data(), raw.size());
}

int run_split(const Args& args) {
    fusion_tools::GgufFile src = fusion_tools::open_gguf(args.in_path, false);
    const int64_t n = gguf_get_n_tensors(src.gguf);
    const size_t cap = args.max_mb > 0 ? (size_t)(args.max_mb * 1024.0 * 1024.0) : SIZE_MAX;

    std::vector<std::vector<int64_t>> parts;
    std::vector<int64_t> cur;
    size_t cur_bytes = 0;
    for (int64_t i = 0; i < n; i++) {
        const size_t b = gguf_get_tensor_size(src.gguf, i);
        if (!cur.empty() && cur_bytes + b > cap) {
            parts.push_back(std::move(cur));
            cur.clear();
            cur_bytes = 0;
        }
        cur.push_back(i);
        cur_bytes += b;
    }
    if (!cur.empty()) parts.push_back(std::move(cur));

    const std::filesystem::path in_p(args.in_path);
    const std::string base = in_p.stem().string();
    std::filesystem::path out_dir = args.out_path;
    if (out_dir.empty()) out_dir = in_p.parent_path();
    if (out_dir.empty()) out_dir = ".";
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);

    char namebuf[512];
    for (size_t pi = 0; pi < parts.size(); pi++) {
        size_t bytes = 0;
        for (int64_t tid : parts[pi]) bytes += gguf_get_tensor_size(src.gguf, tid);
        fusion_tools::GgufBuilder builder(bytes);
        builder.copy_kv_from(src.gguf);
        // Wire keys (container spec, exempt): split position bookkeeping.
        builder.set_u32("general.split.count", (uint32_t)parts.size());
        builder.set_u32("general.split.index", (uint32_t)pi);
        for (int64_t tid : parts[pi])
            add_tensor_from(builder, src.gguf, args.in_path, tid);
        std::snprintf(namebuf, sizeof(namebuf), "%s-%05zu-of-%05zu.gguf",
                      base.c_str(), pi + 1, parts.size());
        const std::string out_file = (out_dir / namebuf).string();
        if (!builder.write(out_file)) {
            std::cerr << "Error: failed to write " << out_file << "\n";
            return 1;
        }
        std::printf("Wrote %s (%zu tensors, %zu bytes)\n", out_file.c_str(),
                    parts[pi].size(), bytes);
    }
    return 0;
}

int run_no_split(const Args& args) {
    if (args.out_path.empty()) {
        std::cerr << "Error: --no-split needs -o <out.gguf>\n";
        return 1;
    }
    fusion_tools::GgufFile src = fusion_tools::open_gguf(args.in_path, false);
    const int64_t tid = gguf_find_tensor(src.gguf, args.no_split_tensor.c_str());
    if (tid < 0) {
        std::cerr << "Error: tensor '" << args.no_split_tensor << "' not found\n";
        return 1;
    }
    fusion_tools::GgufBuilder builder(gguf_get_tensor_size(src.gguf, tid));
    builder.copy_kv_from(src.gguf);
    add_tensor_from(builder, src.gguf, args.in_path, tid);
    if (!builder.write(args.out_path)) {
        std::cerr << "Error: failed to write " << args.out_path << "\n";
        return 1;
    }
    std::printf("Wrote %s (tensor %s only)\n", args.out_path.c_str(),
                args.no_split_tensor.c_str());
    return 0;
}

int run_merge(const Args& args) {
    if (args.merge_paths.empty() || args.out_path.empty()) {
        std::cerr << "Error: --merge needs parts and -o <out.gguf>\n";
        return 1;
    }
    std::set<std::string> seen;
    fusion_tools::GgufFile first = fusion_tools::open_gguf(args.merge_paths[0], false);
    size_t total = 0;
    for (const auto& p : args.merge_paths) {
        fusion_tools::GgufFile f = fusion_tools::open_gguf(p, false);
        for (int64_t i = 0; i < gguf_get_n_tensors(f.gguf); i++)
            total += gguf_get_tensor_size(f.gguf, i);
    }
    fusion_tools::GgufBuilder builder(total);
    builder.copy_kv_from(first.gguf);
    for (const auto& p : args.merge_paths) {
        fusion_tools::GgufFile f = fusion_tools::open_gguf(p, false);
        for (int64_t i = 0; i < gguf_get_n_tensors(f.gguf); i++) {
            const char* nm = gguf_get_tensor_name(f.gguf, i);
            const std::string name = nm ? nm : "";
            if (!seen.insert(name).second) {
                std::cerr << "Error: duplicate tensor '" << name << "' across parts\n";
                return 1;
            }
            add_tensor_from(builder, f.gguf, p, i);
        }
    }
    if (!builder.write(args.out_path)) {
        std::cerr << "Error: failed to write " << args.out_path << "\n";
        return 1;
    }
    std::printf("Wrote %s (merged %zu parts)\n", args.out_path.c_str(),
                args.merge_paths.size());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    using namespace quant::cli_parse;
    if (fusion_tools::handle_help_version(argc, argv, kUsage)) return 0;

    Args args;
    bool merge = false;
    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (std::strcmp(a, "--max-size") == 0)
            args.max_mb = parse_double(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "-o") == 0 || std::strcmp(a, "--out") == 0)
            args.out_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "--no-split") == 0)
            args.no_split_tensor = next_value(argc, argv, i);
        else if (std::strcmp(a, "--merge") == 0)
            merge = true;
        else if (a[0] == '-')
            unknown_argument(a);
        else if (merge)
            args.merge_paths.push_back(a);
        else if (args.in_path.empty())
            args.in_path = a;
        else {
            std::cerr << "Error: unexpected argument '" << a << "'\n";
            return 1;
        }
    }
    if (args.max_mb < 0) {
        std::cerr << "Error: --max-size must be >= 0\n";
        return 1;
    }
    try {
        if (merge) return run_merge(args);
        if (args.in_path.empty()) {
            std::cerr << "Error: input GGUF is required\n" << kUsage << "\n";
            return 1;
        }
        if (!args.no_split_tensor.empty()) return run_no_split(args);
        return run_split(args);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
