// ============================================================================
// quant_ppl.cpp — teacher-forced perplexity.
// Qwen35Engine models (GGUF direct, wire `.quant`, or native `.quant`
// incl. Hadamard-folded) use the fast path below; any other arch the
// header peek identifies runs through the universal model-server
// runtime (tools/universal_engine.h). <model_dir> is only consulted
// by the Qwen35Tokenizer fast path.
// ============================================================================
// Usage:
//   quant_ppl <model_dir> <model_path> <text_file> [--max-tokens N] [--tokenizer-gguf <path>]
//
// Tokenizes <text_file> raw (no chat template), truncates to N tokens
// (default 256), then scores tokens 1..N-1 teacher-forced:
//   eng.prefill({t0}); for each next token: NLL from eng.logits(),
//   then eng.append_token(t_i). Prints running PPL to stderr every 32
//   tokens so partial progress is visible on slow CPU runs, and the final
//   mean-NLL perplexity at the end. This is a small-sample diagnostic
//   (first N tokens of the file), NOT the standard full wikitext-2 PPL -
//   cite the token count with any number taken from this tool.
// ============================================================================
#include "quant/qwen35_engine.h"
#include "quant/qwen35_tokenizer.h"
#include "quant/safe_load.h"
#include "universal_engine.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static double now_s() {
    using namespace std::chrono;
    return duration_cast<duration<double>>(steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char ** argv) {
    quant::safe_load::harden_process_search_path();
    if (argc < 4) {
        std::fprintf(
            stderr,
            "usage: quant_ppl <model_dir> <model_path> <text_file> [--max-tokens N] [--tokenizer-gguf <path>]\n");
        return 1;
    }
    std::string model_dir = argv[1];
    std::string model_path = argv[2];
    std::string text_path = argv[3];
    int max_tokens = 256;
    const char * tokenizer_gguf = nullptr;
    for (int i = 4; i < argc; i++) {
        if (std::strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            char * end = nullptr;
            long v = std::strtol(argv[++i], &end, 10);
            if (!end || *end != '\0' || v < 2 || v > 1000000) {
                std::fprintf(stderr, "Error: --max-tokens needs an integer in [2,1000000]\n");
                return 2;
            }
            max_tokens = (int) v;
        } else if (std::strcmp(argv[i], "--tokenizer-gguf") == 0 && i + 1 < argc) {
            tokenizer_gguf = argv[++i];
        }
    }

    std::string text;
    {
        std::ifstream in(text_path, std::ios::binary);
        if (!in) {
            std::fprintf(stderr, "failed to open text file %s\n", text_path.c_str());
            return 1;
        }
        // Bound encode work: at most the first 1 MiB of text is tokenized.
        std::vector<char> buf(1 << 20);
        in.read(buf.data(), (std::streamsize) buf.size());
        text.assign(buf.data(), static_cast<size_t>(in.gcount()));
    }

#ifdef QUANT_CHAT_HAS_UNIVERSAL
    // ---- universal routing: any non-qwen35 arch the shim can load ----
    {
        uint32_t peek_nctx = 0;
        std::string peek_arch;
        bool peek_tmpl = false;
        const bool peek_ok = fusion_model_tiny_peek_info(model_path.c_str(), &peek_nctx, &peek_arch, &peek_tmpl);
        const bool use_universal = (peek_ok && quant_chat_universal::model_is_ftiny(model_path)) ||
                                   (peek_ok && !peek_arch.empty() && peek_arch != "qwen35");
        if (use_universal) {
            quant_chat_universal::UniversalEngine eng;
            std::string load_error;
            const double t_load0 = now_s();
            if (!eng.load(model_path, tokenizer_gguf != nullptr ? tokenizer_gguf : "", load_error)) {
                std::fprintf(stderr, "failed to load universal engine from %s: %s\n", model_path.c_str(),
                             load_error.c_str());
                return 1;
            }
            std::fprintf(stderr, "universal engine loaded in %.1fs\n", now_s() - t_load0);

            std::vector<int> ids = eng.encode(text, false, false);
            if (ids.size() < 2) {
                std::fprintf(stderr, "tokenized text too short (%zu tokens)\n", ids.size());
                return 1;
            }
            if ((int) ids.size() > max_tokens) {
                ids.resize((size_t) max_tokens);
            }
            std::fprintf(stderr, "scoring %zu tokens (first token unscored)\n", ids.size());

            const double t0 = now_s();
            eng.reset();
            std::string step_error;
            if (!eng.step(ids[0], step_error)) {
                std::fprintf(stderr, "Error: %s\n", step_error.c_str());
                return 1;
            }
            double total_nll = 0.0;
            int scored = 0;
            const int want = (int) ids.size() - 1;
            for (int i = 1; i < (int) ids.size(); ++i) {
                const float * L = eng.logits();
                const int tid = ids[(size_t) i];
                if (tid < 0 || tid >= eng.vocab()) {
                    std::fprintf(stderr, "token id %d out of vocab range at %d\n", tid, i);
                    return 1;
                }
                float mx = -1e30f;
                for (int v = 0; v < eng.vocab(); v++) {
                    if (L[v] > mx)
                        mx = L[v];
                }
                double sumexp = 0.0;
                for (int v = 0; v < eng.vocab(); v++) {
                    sumexp += std::exp((double) L[v] - (double) mx);
                }
                const double logprob = (double) L[tid] - ((double) mx + std::log(sumexp));
                if (!std::isfinite(logprob)) {
                    std::fprintf(stderr, "non-finite logprob at token %d (logits mx=%.3f)\n", i, (double) mx);
                    return 1;
                }
                total_nll -= logprob;
                ++scored;
                if (i + 1 < (int) ids.size() && !eng.step(tid, step_error)) {
                    std::fprintf(stderr, "Error: %s\n", step_error.c_str());
                    return 1;
                }
                if (scored % 32 == 0 || scored == want) {
                    std::fprintf(stderr, "[ppl] %d/%d tokens scored, running PPL %.3f (%.1fs elapsed)\n", scored, want,
                                 std::exp(total_nll / (double) scored), now_s() - t0);
                }
            }
            const double mean_nll = total_nll / (double) scored;
            std::printf("PPL %.3f over %d scored tokens (mean NLL %.4f) from %s on %s\n", std::exp(mean_nll), scored,
                        mean_nll, text_path.c_str(), model_path.c_str());
            return 0;
        }
    }
#endif

    quant::Qwen35Tokenizer tok;
    if (tokenizer_gguf != nullptr && !tok.load_from_gguf(tokenizer_gguf)) {
        std::fprintf(stderr, "failed to load tokenizer from --tokenizer-gguf %s (explicit choice; no fallback)\n",
                     tokenizer_gguf);
        return 1;
    } else if (!tok.load_from_dir(model_dir) && tokenizer_gguf == nullptr) {
        std::vector<std::string> cands;
        if (model_path.size() >= 5 && model_path.compare(model_path.size() - 5, 5, ".gguf") == 0)
            cands.push_back(model_path);
        // No model-specific filename is baked in: embedded-tokenizer
        // fallback is the given model itself (see quant_chat.cpp).
        bool ok = false;
        for (auto & c : cands) {
            if (tok.load_from_gguf(c)) {
                std::fprintf(stderr, "tokenizer loaded from embedded GGUF (%s)\n", c.c_str());
                ok = true;
                break;
            }
        }
        if (!ok) {
            std::fprintf(stderr,
                         "failed to load tokenizer (missing %s/tokenizer.json and no embedded GGUF tokenizer found)\n",
                         model_dir.c_str());
            return 1;
        }
    }
    std::fprintf(stderr, "tokenizer loaded (%d vocab)\n", tok.vocab_size());

    quant::Qwen35Engine eng;
    const double t_load0 = now_s();
    if (!eng.load(model_path)) {
        std::fprintf(stderr, "failed to load engine from %s\n", model_path.c_str());
        return 1;
    }
    std::fprintf(stderr, "engine loaded in %.1fs\n", now_s() - t_load0);

    std::vector<int> ids = tok.encode(text);
    if (ids.size() < 2) {
        std::fprintf(stderr, "tokenized text too short (%zu tokens)\n", ids.size());
        return 1;
    }
    if ((int) ids.size() > max_tokens) {
        ids.resize((size_t) max_tokens);
    }
    std::fprintf(stderr, "scoring %zu tokens (first token unscored)\n", ids.size());

    const double t0 = now_s();
    eng.reset();
    eng.prefill(std::vector<int>{ ids[0] });
    double total_nll = 0.0;
    int scored = 0;
    const int want = (int) ids.size() - 1;
    for (int i = 1; i < (int) ids.size(); ++i) {
        const float * L = eng.logits();
        const int tid = ids[(size_t) i];
        if (tid < 0 || tid >= eng.vocab()) {
            std::fprintf(stderr, "token id %d out of vocab range at %d\n", tid, i);
            return 1;
        }
        float mx = -1e30f;
        for (int v = 0; v < eng.vocab(); v++) {
            if (L[v] > mx)
                mx = L[v];
        }
        double sumexp = 0.0;
        for (int v = 0; v < eng.vocab(); v++) {
            sumexp += std::exp((double) L[v] - (double) mx);
        }
        const double logprob = (double) L[tid] - ((double) mx + std::log(sumexp));
        if (!std::isfinite(logprob)) {
            std::fprintf(stderr, "non-finite logprob at token %d (logits mx=%.3f)\n", i, (double) mx);
            return 1;
        }
        total_nll -= logprob;
        ++scored;
        eng.append_token(tid);
        if (scored % 32 == 0 || scored == want) {
            std::fprintf(stderr, "[ppl] %d/%d tokens scored, running PPL %.3f (%.1fs elapsed)\n", scored, want,
                         std::exp(total_nll / (double) scored), now_s() - t0);
        }
    }
    const double mean_nll = total_nll / (double) scored;
    std::printf("PPL %.3f over %d scored tokens (mean NLL %.4f) from %s on %s\n", std::exp(mean_nll), scored, mean_nll,
                text_path.c_str(), model_path.c_str());
    return 0;
}
