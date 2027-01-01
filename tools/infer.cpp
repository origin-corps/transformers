#include "inference.h"
#include "quant/generator.h"
#include "quant/model.h"
#include "quant/qwen35_tokenizer.h"
#include "quant/random.h"
#include "quant/safe_load.h"
#if defined(QUANT_TOOLS_GGUF_RUNTIME)
#    include "adapters/gguf_runtime.h"
#endif
#include "quant/detail/cli_parse.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>

int main(int argc, char ** argv) {
    quant::safe_load::harden_process_search_path();
    auto usage = [](std::ostream & out) {
        out << "Usage: quant_infer <model.quant> [prompt] [options]\n"
            << "  --prompt TEXT    Prompt, same as the positional one (default: \"Hello, \")\n"
            << "  --model-dir DIR  Tokenizer directory (default: model's directory)\n"
            << "  --seed N         Non-negative seed (0=QUANT_SEED or default 42)\n"
            << "  -h, --help       Show this help\n";
    };
    std::string model_path;
    std::string prompt = "Hello, ";
    bool has_model = false;
    bool has_prompt = false;
    std::string model_dir;
    uint64_t cli_seed = 0;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--model-dir") == 0) {
            model_dir = quant::cli_parse::next_value(argc, argv, i);
        } else if (std::strcmp(argv[i], "--prompt") == 0) {
            const char * text = quant::cli_parse::next_value(argc, argv, i);
            if (has_prompt) {
                std::cerr << "Error: prompt given more than once; use either the "
                             "positional prompt or --prompt.\n";
                return 2;
            }
            prompt = text;
            has_prompt = true;
        } else if (std::strcmp(argv[i], "--seed") == 0) {
            const char * sval = quant::cli_parse::next_value(argc, argv, i);
            char * end = nullptr;
            errno = 0;
            unsigned long long v = std::strtoull(sval, &end, 10);
            // strtoull skips whitespace and wraps "-1" to 2^64-1: digits only.
            if (errno != 0 || end == sval || *end != '\0' || std::strspn(sval, "0123456789") != std::strlen(sval)) {
                std::cerr << "Error: --seed needs a non-negative integer, got '" << sval << "'\n";
                return 2;
            }
            cli_seed = (uint64_t) v;
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            usage(std::cout);
            return 0;
        } else if (argv[i][0] == '-') {
            quant::cli_parse::unknown_argument(argv[i]);
        } else if (!has_model) {
            model_path = argv[i];
            has_model = true;
        } else if (!has_prompt) {
            prompt = argv[i];
            has_prompt = true;
        } else {
            quant::cli_parse::unknown_argument(argv[i]);
        }
    }
    if (!has_model) {
        if (argc > 1)
            std::cerr << "Error: a model path is required.\n";
        usage(std::cerr);
        return 1;
    }
    if (cli_seed != 0) {
        std::string s = std::to_string(cli_seed);
#ifdef _WIN32
        if (_putenv_s("QUANT_SEED", s.c_str()) != 0) {
            std::cerr << "Error: failed to set QUANT_SEED env\n";
            return 2;
        }
#else
        if (setenv("QUANT_SEED", s.c_str(), 1) != 0) {
            std::cerr << "Error: failed to set QUANT_SEED env\n";
            return 2;
        }
#endif
    }
    {
        uint64_t run_seed = quant::resolve_base_seed(cli_seed);
        const char * env_seed = std::getenv("QUANT_SEED");
        std::cerr << "[seed] base=" << run_seed << " (cli=" << cli_seed << " env=" << (env_seed ? env_seed : "-") << ")"
                  << std::endl;
    }
    if (model_dir.empty()) {
        // BUGFIX (bug census): bare filename → empty parent_path → "" dir →
        // tokenizer silently searched "". Default to "." like evaluate.cpp.
        model_dir = std::filesystem::path(model_path).parent_path().string();
        if (model_dir.empty())
            model_dir = ".";
    }

    quant::DenseModel model;
    try {
#if defined(QUANT_TOOLS_GGUF_RUNTIME)
        std::string load_err;
        if (!quant::adapters::load_model_any(model_path, model, &load_err))
            throw std::runtime_error(load_err);
#else
        {
            // Adapters-off build: refuse GGUF by suffix with the remedy
            // this binary can actually offer (DenseModel's own message
            // references the adapter loader, which is not linked here).
            std::string lower = model_path;
            std::transform(lower.begin(), lower.end(), lower.begin(),
                           [](unsigned char c) { return (char) std::tolower(c); });
            if (lower.size() >= 5 && lower.substr(lower.size() - 5) == ".gguf") {
                std::cerr << "Error loading model: input is GGUF; this build loads native "
                             "`.quant` only. Convert first, or rebuild with QUANT_BUILD_ADAPTERS=ON."
                          << std::endl;
                return 1;
            }
        }
        model.load(model_path);
#endif
    } catch (const std::exception & e) {
        std::cerr << "Error loading model: " << e.what() << std::endl;
        return 1;
    }

    quant::Qwen35Tokenizer tokenizer;
    try {
        bool tok_ok = tokenizer.load_from_dir(model_dir);
#if defined(QUANT_TOOLS_GGUF_RUNTIME)
        if (!tok_ok && quant::adapters::model_file_is_gguf(model_path))
            tok_ok = tokenizer.load_from_gguf(model_path);
#endif
        if (!tok_ok) {
            std::cerr << "Error: failed to load tokenizer: missing "
                      << (std::filesystem::path(model_dir) / "tokenizer.json").string()
                      << " (no embedded GGUF tokenizer either)" << std::endl;
            return 1;
        }
        std::cerr << "Tokenizer loaded (" << tokenizer.vocab_size() << " vocab)" << std::endl;
    } catch (const std::exception & e) {
        std::cerr << "Error loading tokenizer: " << e.what() << std::endl;
        return 1;
    }

    quant::Generator gen(&model, &tokenizer);

    quant::SamplerConfig cfg;
    cfg.temperature = 0.7f;
    cfg.top_k = 40;
    cfg.top_p = 0.9f;
    cfg.max_tokens = 512;

    quant::GenerationResult result;
    try {
        result = gen.generate_full(prompt, cfg);
    } catch (const std::exception & e) {
        std::cerr << "Error during generation: " << e.what() << std::endl;
        return 1;
    }
    std::cout << result.text << std::endl;
    std::cerr << "Generated " << result.tokens_per_sec << " tok/s"
              << " (" << result.duration_sec << "s)" << std::endl;

    return 0;
}
