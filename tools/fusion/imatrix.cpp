// ============================================================================
// fusion-imatrix - calibration importance statistics for Fusion models.
//
// Ported from the reference imatrix tool in the pinned upstream tree
// (tools/imatrix/imatrix.cpp @4f96610). Core idea preserved: run a
// calibration corpus through the model and accumulate per-input-channel
// sum-of-squares activations at every Linear input; those channels with
// large values deserve more quantization fidelity.
//
// Fusion differences (documented in README-L7.md):
//   * No tensor-compute hook exists in the base tree, so activations are
//     captured by the exact manual forward in fusion_common.h. Captured
//     inputs: attention q/k/v (norm1 output), FFN gate/up (norm2 output),
//     FFN down (post-activation hidden). The o_proj input (internal head
//     concatenation) is not captured - see fusion_common.h.
//   * Output is a GGUF file written through tensor-core: one F32 1-D tensor
//     per captured input named "<tensor>.imatrix" holding the MEAN square
//     activation per input channel, plus KV metadata. This is consumable
//     by fusion-quantize --imatrix (per-channel importance) and by any
//     other GGUF reader. The reference tool's chunked save/resume and
//     statistics-display modes need its file-format internals; --show on
//     our own file is provided instead (see below).
// ============================================================================
#include "fusion_common.h"
#include "fusion_gguf.h"

namespace {

struct Args {
    std::string model_path;
    std::string model_dir;
    std::string calib_path;
    std::string out_path;
    std::string show_path;  // --show: print stats from an existing file
    int ctx = 0;            // 0 = model max_seq_len
    int chunks = 0;         // 0 = all
};

const char* kUsage =
    "Usage: fusion-imatrix -m <model.quant> -f <calib.txt> -o <out.gguf>\n"
    "                       [--model-dir DIR] [-c N] [--chunks N]\n"
    "       fusion-imatrix --show <imatrix.gguf>\n"
    "  -m, --model <path>     Native .quant model\n"
    "  -f, --file <path>      Calibration text (tokenized with model tokenizer)\n"
    "  -o, --out <path>       Output GGUF (default: imatrix.gguf)\n"
    "  -c, --ctx <n>          Chunk size in tokens (default: model max_seq_len)\n"
    "  --chunks <n>           Use at most n chunks (default: all)\n"
    "  --show <path>          Print per-tensor channel stats from an imatrix file\n"
    "  --version              Print version and exit";

int run_show(const std::string& path) {
    fusion_tools::GgufFile f = fusion_tools::open_gguf(path, false);
    const int64_t n = gguf_get_n_tensors(f.gguf);
    std::printf("%-48s %8s %12s %12s\n", "tensor", "channels", "mean", "max");
    for (int64_t i = 0; i < n; i++) {
        const char* name = gguf_get_tensor_name(f.gguf, i);
        std::vector<float> v;
        int64_t ne0 = 0, ne1 = 0;
        if (!fusion_tools::gguf_tensor_as_f32(f.gguf, path, name, v, ne0, ne1)) {
            std::printf("%-48s (unreadable)\n", name);
            continue;
        }
        double mean = 0.0;
        float mx = 0.0f;
        for (float x : v) {
            mean += x;
            mx = std::max(mx, x);
        }
        if (!v.empty()) mean /= (double)v.size();
        std::printf("%-48s %8lld %12.6g %12.6g\n", name, (long long)ne0, mean, (double)mx);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    using namespace quant::cli_parse;
    if (fusion_tools::handle_help_version(argc, argv, kUsage)) return 0;

    Args args;
    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (std::strcmp(a, "-m") == 0 || std::strcmp(a, "--model") == 0)
            args.model_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "--model-dir") == 0)
            args.model_dir = next_value(argc, argv, i);
        else if (std::strcmp(a, "-f") == 0 || std::strcmp(a, "--file") == 0)
            args.calib_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "-o") == 0 || std::strcmp(a, "--out") == 0)
            args.out_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "-c") == 0 || std::strcmp(a, "--ctx") == 0)
            args.ctx = parse_int(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "--chunks") == 0)
            args.chunks = parse_int(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "--show") == 0)
            args.show_path = next_value(argc, argv, i);
        else
            unknown_argument(a);
    }

    try {
        if (!args.show_path.empty()) return run_show(args.show_path);

        if (args.model_path.empty() || args.calib_path.empty()) {
            std::cerr << "Error: -m/--model and -f/--file are required\n" << kUsage << "\n";
            return 1;
        }
        if (args.out_path.empty()) args.out_path = "imatrix.gguf";
        if (args.model_dir.empty())
            args.model_dir = fusion_tools::default_model_dir(args.model_path);

        quant::DenseModel model = fusion_tools::load_model(args.model_path);
        auto tokenizer = fusion_tools::load_tokenizer(args.model_dir);
        std::vector<int> tokens = tokenizer->encode(
            fusion_tools::read_text_file(args.calib_path));
        if (tokens.size() < 2) {
            std::cerr << "Error: calibration text produced < 2 tokens\n";
            return 1;
        }

        int64_t ctx = args.ctx > 0 ? args.ctx : model.config.max_seq_len;
        ctx = std::min(ctx, std::max<int64_t>(model.config.max_seq_len, 1));
        if (ctx < 1) ctx = 1;

        fusion_tools::ChannelStats stats;
        int64_t done = 0;
        int chunks_done = 0;
        for (int64_t start = 0; start < (int64_t)tokens.size(); start += ctx) {
            const int64_t len = std::min(ctx, (int64_t)tokens.size() - start);
            if (len < 1) break;
            std::vector<int> chunk(tokens.begin() + (size_t)start,
                                   tokens.begin() + (size_t)(start + len));
            (void)fusion_tools::forward_with_capture(model, chunk, &stats);
            done += len;
            chunks_done++;
            if (args.chunks > 0 && chunks_done >= args.chunks) break;
        }
        if (stats.sumsqs.empty()) {
            std::cerr << "Error: no activations captured (model has no layers?)\n";
            return 1;
        }

        size_t payload = 0;
        for (const auto& [name, acc] : stats.sumsqs) payload += acc.size() * 4;
        fusion_tools::GgufBuilder builder(payload);
        builder.set_str("general.type", "fusion-imatrix");
        builder.set_str("fusion.imatrix.format", "channel-mean-square-v1");
        builder.set_str("fusion.imatrix.model", args.model_path.c_str());
        builder.set_u32("fusion.imatrix.tokens", (uint32_t)done);
        builder.set_u32("fusion.imatrix.chunks", (uint32_t)chunks_done);
        for (const auto& [name, acc] : stats.sumsqs) {
            const double cnt = (double)std::max<int64_t>(stats.counts[name], 1);
            std::vector<float> mean(acc.size());
            for (size_t i = 0; i < acc.size(); i++)
                mean[i] = (float)(acc[i] / cnt);
            builder.add_f32_1d(name + ".imatrix", mean.data(), (int64_t)mean.size());
        }
        if (!builder.write(args.out_path)) {
            std::cerr << "Error: failed to write " << args.out_path << "\n";
            return 1;
        }
        std::printf("Wrote %s: %zu channel-stat tensors from %lld tokens (%d chunks)\n",
                    args.out_path.c_str(), stats.sumsqs.size(), (long long)done,
                    chunks_done);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
