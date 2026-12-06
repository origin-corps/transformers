// ============================================================================
// fusion-results - store/check reference logits for a Fusion model.
//
// Ported from the reference results tool in the pinned upstream tree
// (tools/results/results.cpp @4f96610), whose purpose is regression
// checking: capture logits for a prompt, then later verify a (possibly
// re-quantized) model reproduces them within an NMSE bound. Same NMSE
// definition (mse(a,b) / mse(a,0), a = stored reference). Fusion stores
// the same data in a tensor-core GGUF: tensors "tokens" (I32) and
// "logits_calc" (F32, ne = [vocab, n_tokens]); tensor/KV names are wire
// identifiers (exempt, listed in README-L7.md).
// ============================================================================
#include "fusion_common.h"
#include "fusion_gguf.h"

namespace {

struct Args {
    std::string model_path, model_dir, prompt, out_path, check_path;
    double threshold = 1e-6;
};

const char* kUsage =
    "Usage: fusion-results -m <model.quant> --out <results.gguf> [-p <prompt>]\n"
    "       fusion-results -m <model.quant> --check <results.gguf> [-p <prompt>]\n"
    "  -m, --model <path>     Native .quant model (required)\n"
    "  --model-dir <dir>      Tokenizer dir (default: model's directory)\n"
    "  -p, --prompt <text>    Prompt (default: \"Hello world\")\n"
    "  --out <path>           Store tokens+logits for the prompt\n"
    "  --check <path>         Recompute and compare NMSE against a stored file\n"
    "  --threshold <x>        Max allowed NMSE for --check (default: 1e-6)\n"
    "  --version              Print version and exit";

std::vector<uint8_t> read_raw_tensor(gguf_context* ctx, const std::string& path,
                                     const std::string& name) {
    const int64_t tid = gguf_find_tensor(ctx, name.c_str());
    if (tid < 0) throw std::runtime_error("tensor not found in results file: " + name);
    const size_t bytes = gguf_get_tensor_size(ctx, tid);
    std::vector<uint8_t> raw(bytes);
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot reopen: " + path);
    const long off =
        (long)(gguf_get_data_offset(ctx) + gguf_get_tensor_offset(ctx, tid));
    const bool ok = std::fseek(f, off, SEEK_SET) == 0 &&
                    std::fread(raw.data(), 1, bytes, f) == bytes;
    std::fclose(f);
    if (!ok) throw std::runtime_error("short read on results tensor");
    return raw;
}

std::vector<float> compute_logits(quant::DenseModel& model,
                                  const std::vector<int>& tokens) {
    const int64_t S = (int64_t)tokens.size();
    const int64_t vocab = model.config.vocab_size;
    quant::Tensor input({1, S});
    quant::Tensor positions({1, S});
    for (int64_t i = 0; i < S; i++) {
        input.data<float>()[i] = (float)tokens[(size_t)i];
        positions.data<float>()[i] = (float)i;
    }
    quant::Tensor logits = model.forward(input, positions);
    const float* d = logits.data<float>();
    return std::vector<float>(d, d + S * vocab);
}

}  // namespace

int main(int argc, char** argv) {
    using namespace quant::cli_parse;
    if (fusion_tools::handle_help_version(argc, argv, kUsage)) return 0;

    Args args;
    args.prompt = "Hello world";
    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (std::strcmp(a, "-m") == 0 || std::strcmp(a, "--model") == 0)
            args.model_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "--model-dir") == 0)
            args.model_dir = next_value(argc, argv, i);
        else if (std::strcmp(a, "-p") == 0 || std::strcmp(a, "--prompt") == 0)
            args.prompt = next_value(argc, argv, i);
        else if (std::strcmp(a, "--out") == 0)
            args.out_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "--check") == 0)
            args.check_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "--threshold") == 0)
            args.threshold = parse_double(a, next_value(argc, argv, i));
        else
            unknown_argument(a);
    }
    if (args.model_path.empty()) {
        std::cerr << "Error: -m/--model is required\n" << kUsage << "\n";
        return 1;
    }
    if (args.out_path.empty() == args.check_path.empty()) {
        std::cerr << "Error: exactly one of --out or --check is required\n";
        return 1;
    }

    try {
        quant::DenseModel model = fusion_tools::load_model(args.model_path);
        if (args.model_dir.empty())
            args.model_dir = fusion_tools::default_model_dir(args.model_path);
        auto tokenizer = fusion_tools::load_tokenizer(args.model_dir);
        const int64_t vocab = model.config.vocab_size;

        if (!args.out_path.empty()) {
            auto tokens = tokenizer->encode(args.prompt);
            if (tokens.empty()) {
                std::cerr << "Error: prompt tokenized to zero tokens\n";
                return 1;
            }
            auto logits = compute_logits(model, tokens);
            fusion_tools::GgufBuilder builder(logits.size() * 4 +
                                              tokens.size() * 4);
            builder.set_str("path_model", args.model_path.c_str());  // wire key
            builder.set_str("prompt", args.prompt.c_str());          // wire key
            builder.set_u32("fusion.results.version", 1);
            std::vector<int32_t> tok32(tokens.begin(), tokens.end());
            builder.add_raw_1d("tokens", QUANT_TENSOR_TYPE_I32, (int64_t)tok32.size(),
                               tok32.data(), tok32.size() * 4);
            builder.add_raw("logits_calc", QUANT_TENSOR_TYPE_F32, vocab,
                            (int64_t)tokens.size(), logits.data(),
                            logits.size() * 4);
            if (!builder.write(args.out_path)) {
                std::cerr << "Error: failed to write " << args.out_path << "\n";
                return 1;
            }
            std::printf("Wrote %s: %zu tokens, logits %zu x %lld\n",
                        args.out_path.c_str(), tokens.size(), tokens.size(),
                        (long long)vocab);
            return 0;
        }

        // --check
        fusion_tools::GgufFile f = fusion_tools::open_gguf(args.check_path, false);
        const int64_t key = gguf_find_key(f.gguf, "path_model");
        if (key < 0) {
            std::cerr << "Error: results file has no path_model key\n";
            return 1;
        }
        const std::string stored_model = gguf_get_val_str(f.gguf, key);
        if (stored_model != args.model_path) {
            std::cerr << "Error: results were computed for model '" << stored_model
                      << "', not '" << args.model_path << "'\n";
            return 1;
        }
        auto tok_raw = read_raw_tensor(f.gguf, args.check_path, "tokens");
        std::vector<int> tokens(tok_raw.size() / 4);
        std::memcpy(tokens.data(), tok_raw.data(), tok_raw.size());
        auto log_raw = read_raw_tensor(f.gguf, args.check_path, "logits_calc");
        std::vector<float> stored(log_raw.size() / 4);
        std::memcpy(stored.data(), log_raw.data(), log_raw.size());
        if (stored.size() != tokens.size() * (size_t)vocab) {
            std::cerr << "Error: stored logits size does not match tokens x vocab\n";
            return 1;
        }
        auto fresh = compute_logits(model, tokens);
        double mse_ab = 0.0, mse_a0 = 0.0;
        for (size_t i = 0; i < stored.size(); i++) {
            const double d = (double)stored[i] - (double)fresh[i];
            mse_ab += d * d;
            mse_a0 += (double)stored[i] * (double)stored[i];
        }
        const double nmse = mse_a0 > 0 ? mse_ab / mse_a0 : mse_ab;
        std::printf("NMSE: %.6g (threshold %.6g)\n", nmse, args.threshold);
        if (nmse > args.threshold) {
            std::cerr << "Error: NMSE exceeds threshold\n";
            return 1;
        }
        std::printf("Check passed: logits reproduced within threshold.\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
