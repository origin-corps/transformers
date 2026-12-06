// ============================================================================
// fusion-tokenize - encode/decode text with a Fusion model tokenizer.
//
// Ported from the reference tokenize tool in the pinned upstream tree
// (tools/tokenize/tokenize.cpp @4f96610). Behavior preserved: input from
// -p/--prompt, -f/--file (bytes verbatim) or --stdin; --ids prints token
// ids, --show-count prints the token count, otherwise decoded pieces are
// printed separated by newlines. Fusion difference: the tokenizer comes
// from --model-dir (Qwen35 tokenizer.json or BPE tokenizer.bin) instead of
// a model file's embedded vocabulary (L1 runtime not in base tree).
// ============================================================================
#include "fusion_common.h"

namespace {

const char* kUsage =
    "Usage: fusion-tokenize [--model-dir DIR] [-p <text> | -f <file> | --stdin]\n"
    "                        [--ids] [--show-count]\n"
    "  --model-dir <dir>   Tokenizer dir: tokenizer.json (Qwen35) or tokenizer.bin (BPE)\n"
    "  -p, --prompt <text> Text to tokenize\n"
    "  -f, --file <path>   File to tokenize (bytes read verbatim)\n"
    "  --stdin             Read input from stdin\n"
    "  --ids               Print token ids instead of pieces\n"
    "  --show-count        Print only the token count\n"
    "  --version           Print version and exit";

}  // namespace

int main(int argc, char** argv) {
    using namespace quant::cli_parse;
    if (fusion_tools::handle_help_version(argc, argv, kUsage)) return 0;

    std::string model_dir = ".";
    std::string prompt;
    bool have_prompt = false, use_stdin = false, ids = false, show_count = false;
    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (std::strcmp(a, "--model-dir") == 0)
            model_dir = next_value(argc, argv, i);
        else if (std::strcmp(a, "-p") == 0 || std::strcmp(a, "--prompt") == 0) {
            prompt = next_value(argc, argv, i);
            have_prompt = true;
        } else if (std::strcmp(a, "-f") == 0 || std::strcmp(a, "--file") == 0) {
            prompt = fusion_tools::read_text_file(next_value(argc, argv, i));
            have_prompt = true;
        } else if (std::strcmp(a, "--stdin") == 0)
            use_stdin = true;
        else if (std::strcmp(a, "--ids") == 0)
            ids = true;
        else if (std::strcmp(a, "--show-count") == 0)
            show_count = true;
        else
            unknown_argument(a);
    }

    try {
        if (use_stdin) {
            std::ostringstream ss;
            ss << std::cin.rdbuf();
            prompt = ss.str();
            have_prompt = true;
        }
        if (!have_prompt) {
            std::cerr << "Error: must specify one of: --stdin, -f/--file or -p/--prompt\n";
            return 1;
        }
        auto tokenizer = fusion_tools::load_tokenizer(model_dir);
        std::vector<int> toks = tokenizer->encode(prompt);
        if (show_count) {
            std::printf("%zu\n", toks.size());
        } else if (ids) {
            for (size_t i = 0; i < toks.size(); i++)
                std::printf("%s%d", i ? " " : "", toks[i]);
            std::printf("\n");
        } else {
            for (int id : toks) {
                std::string piece = tokenizer->decode({id});
                std::printf("%s\n", piece.c_str());
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
