// ============================================================================
// fusion-cli - interactive chat REPL over a Fusion model.
//
// Ported from the reference cli tool in the pinned upstream tree
// (tools/cli @4f96610), whose client/server split and terminal UI need the
// L5 common/server layer (not in base tree). This Fusion version is a
// single-process REPL with the same user contract: type a line, get a
// generated reply; /exit quits, /reset clears history. When the tokenizer
// is the Qwen35 tokenizer its chat template is applied; otherwise prompts
// are sent verbatim. Decoding is greedy (see fusion-completion note).
// ============================================================================
#include "fusion_common.h"

#include "quant/qwen35_tokenizer.h"

namespace {

const char* kUsage =
    "Usage: fusion-cli -m <model.quant> [--model-dir DIR] [-n <tokens>]\n"
    "  -m, --model <path>    Native .quant model (required)\n"
    "  --model-dir <dir>     Tokenizer dir (default: model's directory)\n"
    "  -n, --predict <n>     Max new tokens per reply (default: 256)\n"
    "  --version             Print version and exit\n"
    "Commands: /exit or /quit to leave, /reset to clear conversation history.";

}  // namespace

int main(int argc, char** argv) {
    using namespace quant::cli_parse;
    if (fusion_tools::handle_help_version(argc, argv, kUsage)) return 0;

    std::string model_path, model_dir;
    int predict = 256;
    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (std::strcmp(a, "-m") == 0 || std::strcmp(a, "--model") == 0)
            model_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "--model-dir") == 0)
            model_dir = next_value(argc, argv, i);
        else if (std::strcmp(a, "-n") == 0 || std::strcmp(a, "--predict") == 0)
            predict = parse_int(a, next_value(argc, argv, i));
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
        auto* qwen = dynamic_cast<quant::Qwen35Tokenizer*>(tokenizer.get());

        std::vector<quant::Qwen35Message> history;
        std::fprintf(stderr,
                     "fusion-cli: model=%s vocab=%d template=%s (greedy decode)\n",
                     model_path.c_str(), tokenizer->vocab_size(),
                     qwen ? "qwen35-chat" : "plain");
        std::printf("Type a message (/exit to quit).\n");
        std::string line;
        while (std::cout << "> " << std::flush, std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line == "/exit" || line == "/quit") break;
            if (line == "/reset") {
                history.clear();
                std::printf("(history cleared)\n");
                continue;
            }
            std::vector<int> ids;
            if (qwen) {
                auto msgs = history;
                msgs.push_back({"user", line, ""});
                ids = qwen->apply_chat_template(msgs, true);
            } else {
                ids = tokenizer->encode(line);
            }
            if (ids.empty()) ids = {tokenizer->bos_id() >= 0 ? tokenizer->bos_id() : 0};
            auto out = fusion_tools::greedy_generate(model, ids, predict,
                                                    tokenizer->eos_id());
            std::vector<int> gen(out.begin() + (std::ptrdiff_t)ids.size(), out.end());
            std::string reply = tokenizer->decode(gen);
            std::printf("%s\n", reply.c_str());
            if (qwen) history.push_back({"assistant", reply, ""});
            else history.push_back({"user", line, ""});  // plain mode: template unused
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
