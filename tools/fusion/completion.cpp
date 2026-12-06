// ============================================================================
// fusion-completion - line-oriented text completion over a Fusion model.
//
// Ported from the reference completion tool in the pinned upstream tree
// (tools/completion/completion.cpp @4f96610), reduced to the part the
// Fusion base tree can honestly support: read prompt lines from stdin (or
// one -p prompt), generate greedily with the KV-cache decode loop, print
// the continuation. The reference tool's interactive terminal UI, syntax
// highlighting and server-backed streaming need the L5 common/cli layer
// (not in base tree); see README-L7.md. Generation here is greedy argmax
// (deterministic), unlike the reference sampler defaults - documented in
// --help output rather than silently approximated.
// ============================================================================
#include "fusion_common.h"

namespace {

const char* kUsage =
    "Usage: fusion-completion -m <model.quant> [-p <prompt>] [-n <tokens>]\n"
    "                         [--model-dir DIR] [--temp-note]\n"
    "  -m, --model <path>    Native .quant model (required)\n"
    "  --model-dir <dir>     Tokenizer dir (default: model's directory)\n"
    "  -p, --prompt <text>   One-shot prompt (default: read lines from stdin)\n"
    "  -n, --predict <n>     Max new tokens per prompt (default: 128)\n"
    "  --temp-note           Print a note that decoding is greedy (default: on)\n"
    "  --version             Print version and exit\n"
    "Decoding is greedy argmax for reproducibility (no sampling).";

std::string complete_one(quant::DenseModel& model, quant::Tokenizer& tok,
                         const std::string& prompt, int max_new) {
    auto ids = tok.encode(prompt);
    if (ids.empty()) ids = {tok.bos_id() >= 0 ? tok.bos_id() : 0};
    auto out = fusion_tools::greedy_generate(model, ids, max_new, tok.eos_id());
    std::vector<int> gen(out.begin() + (std::ptrdiff_t)ids.size(), out.end());
    return tok.decode(gen);
}

}  // namespace

int main(int argc, char** argv) {
    using namespace quant::cli_parse;
    if (fusion_tools::handle_help_version(argc, argv, kUsage)) return 0;

    std::string model_path, model_dir, prompt;
    int predict = 128;
    bool have_prompt = false;
    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (std::strcmp(a, "-m") == 0 || std::strcmp(a, "--model") == 0)
            model_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "--model-dir") == 0)
            model_dir = next_value(argc, argv, i);
        else if (std::strcmp(a, "-p") == 0 || std::strcmp(a, "--prompt") == 0) {
            prompt = next_value(argc, argv, i);
            have_prompt = true;
        } else if (std::strcmp(a, "-n") == 0 || std::strcmp(a, "--predict") == 0)
            predict = parse_int(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "--temp-note") == 0) { /* accepted, note is always printed to stderr */ }
        else
            unknown_argument(a);
    }
    if (model_path.empty()) {
        std::cerr << "Error: -m/--model is required\n" << kUsage << "\n";
        return 1;
    }
    if (predict < 1) {
        std::cerr << "Error: -n/--predict must be >= 1\n";
        return 1;
    }

    try {
        quant::DenseModel model = fusion_tools::load_model(model_path);
        if (model_dir.empty()) model_dir = fusion_tools::default_model_dir(model_path);
        auto tokenizer = fusion_tools::load_tokenizer(model_dir);
        std::fprintf(stderr, "fusion-completion: greedy decoding, %d max new tokens\n",
                     predict);
        if (have_prompt) {
            std::printf("%s", complete_one(model, *tokenizer, prompt, predict).c_str());
            std::printf("\n");
            return 0;
        }
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            std::printf("%s\n", complete_one(model, *tokenizer, line, predict).c_str());
            std::fflush(stdout);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
