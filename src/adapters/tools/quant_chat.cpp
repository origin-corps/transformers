// quant_chat.cpp — terminal chat for any Qwen35Engine-loadable model.
//
// The model is chosen afresh on every invocation from the command line;
// no model path, tokenizer path, or model-specific filename is baked in:
//
//   quant_chat --model <model.gguf|model.quant>
//              [--tokenizer-dir <dir>]
//              [--tokenizer-gguf <tokenizer.gguf>]
//              [--system <text>] [--no-system]
//              [--temp T] [--topk K] [--max-new N] [--raw]
//
// Legacy form (kept working): quant_chat <model_dir> <model_path> [opts]
// The tokenizer is resolved in this order:
//   1. --tokenizer-gguf <path>     (must load; explicit beats fallback)
//   2. --tokenizer-dir <dir>/tokenizer.json when present; or that same
//      argument as a .gguf file with embedded tokenizer.ggml.* metadata
//   3. tokenizer.json beside the model file
//   4. the model itself when it is a .gguf with embedded tokenizer.ggml.*
// Engine routing is decided per invocation by a header-only arch
// peek: qwen35-arch models (and containers the peek cannot identify,
// e.g. bare native .quant files) keep the Qwen35Engine fast path
// below; every other identified arch (deepseek41 GGUF/.quant,
// FTINY001 tiny containers, ...) runs through the universal
// model-server runtime in tools/universal_engine.h, tokenizing with
// the shim vocab (--tokenizer-gguf overrides it).
// A model that the engine cannot load (wrong architecture, corrupt,
// unsupported container) fails loudly by name; nothing falls back silently.
#include "quant/qwen35_engine.h"
#include "quant/qwen35_tokenizer.h"
#include "quant/safe_load.h"
#include "universal_engine.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

static double now_s() {
    using namespace std::chrono;
    return duration_cast<duration<double>>(steady_clock::now().time_since_epoch()).count();
}

static bool path_exists(const std::string & path) {
    std::error_code ec;
    return fs::exists(path, ec);
}

static bool has_suffix_ci(const std::string & path, const char * suffix) {
    const size_t n = std::strlen(suffix);
    if (path.size() < n)
        return false;
    const char * tail = path.data() + path.size() - n;
    for (size_t i = 0; i < n; i++) {
        char a = tail[i], b = suffix[i];
        if (a >= 'A' && a <= 'Z')
            a = (char) (a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z')
            b = (char) (b - 'A' + 'a');
        if (a != b)
            return false;
    }
    return true;
}

static std::string parent_dir_of(const std::string & path) {
    std::error_code ec;
    const fs::path parent = fs::path(path).parent_path();
    return parent.empty() ? std::string(".") : parent.string();
}

static bool parse_double_arg(const char * flag, const char * value, double lo, double hi, double & out) {
    char * end = nullptr;
    const double v = std::strtod(value, &end);
    if (!end || *end != '\0' || !(v >= lo) || !(v <= hi)) {
        std::fprintf(stderr, "Error: %s needs a number in [%g,%g]\n", flag, lo, hi);
        return false;
    }
    out = v;
    return true;
}

static bool parse_long_arg(const char * flag, const char * value, long lo, long hi, long & out) {
    char * end = nullptr;
    const long v = std::strtol(value, &end, 10);
    if (!end || *end != '\0' || v < lo || v > hi) {
        std::fprintf(stderr, "Error: %s needs an integer in [%ld,%ld]\n", flag, lo, hi);
        return false;
    }
    out = v;
    return true;
}

static void print_usage() {
    std::fprintf(stderr,
                 "usage: quant_chat --model <model.gguf|model.quant>\n"
                 "                  [--tokenizer-dir <dir>] [--tokenizer-gguf <path>]\n"
                 "                  [--system <text> | --no-system]\n"
                 "                  [--temp T] [--topk K] [--max-new N] [--raw]\n"
                 "       quant_chat <model_dir> <model_path> [options]   (legacy form)\n"
                 "\n"
                 "  --model <path>           Model file for this run (required unless legacy form)\n"
                 "  --tokenizer-dir <dir>    Directory holding tokenizer.json (or a GGUF tokenizer)\n"
                 "  --tokenizer-gguf <path>  GGUF file with embedded tokenizer.ggml.* metadata\n"
                 "  --system <text>          System prompt (default: model's chat template system)\n"
                 "  --no-system              Omit the system message in chat-template mode\n"
                 "  --temp T                 Sampling temperature in [0,10] (default 0.7; 0 = greedy path)\n"
                 "  --topk K                 Top-k in [1,100000] (default 50)\n"
                 "  --max-new N              Max generated tokens in [1,1000000] (default 512)\n"
                 "  --raw                    Encode prompts without the chat template\n"
                 "  --trace-out <path>       Write layer-0 trace floats (single-token prompts)\n"
                 "  --h-out <path>           Write final hidden state floats\n"
                 "\n"
                 "Tokenizer resolution (first success wins; explicit choices never fall back):\n"
                 "  --tokenizer-gguf > --tokenizer-dir/tokenizer.json > model parent dir/tokenizer.json >\n"
                 "  embedded GGUF tokenizer in --model\n"
                 "\n"
                 "Engine routing: qwen35-arch models use the Qwen35Engine fast path; every other\n"
                 "arch the header peek identifies (e.g. deepseek41 GGUF/.quant, FTINY001) runs\n"
                 "through the universal model-server runtime (vocab from the model file;\n"
                 "--tokenizer-gguf overrides it). Containers the peek cannot identify keep the\n"
                 "fast path, so bare native .quant files behave as before.\n");
}

#ifdef QUANT_CHAT_HAS_UNIVERSAL
struct UniversalChatOptions {
    std::string model_path;
    std::string tokenizer_dir;
    bool tokenizer_dir_explicit = false;
    std::string tokenizer_gguf;
    std::string system_prompt;
    bool have_system = false;
    bool no_system = false;
    float temp = 0.7f;
    int topk = 50;
    int max_new = 512;
    bool raw = false;
    const char * trace_out = nullptr;
    const char * h_out = nullptr;
    std::string arch_display;
};

// Universal-engine chat loop: any non-qwen35 arch the model-server
// runtime can load, single-position decode through UniversalEngine.
// --trace-out/--h-out are Qwen35Engine debug hooks (reported and
// ignored here); generation stops on the shim vocab's EOG tokens.
static int run_universal_chat(const UniversalChatOptions & o) {
    std::string tok_gguf = o.tokenizer_gguf;
    if (tok_gguf.empty() && o.tokenizer_dir_explicit && has_suffix_ci(o.tokenizer_dir, ".gguf") &&
        path_exists(o.tokenizer_dir)) {
        tok_gguf = o.tokenizer_dir;
    } else if (tok_gguf.empty() && o.tokenizer_dir_explicit) {
        std::fprintf(stderr,
                     "warning: --tokenizer-dir %s has no GGUF tokenizer for the universal path; "
                     "using the model's embedded vocab\n",
                     o.tokenizer_dir.c_str());
    }
    if (o.trace_out != nullptr || o.h_out != nullptr) {
        std::fprintf(stderr, "warning: --trace-out/--h-out are Qwen35Engine hooks; ignored on the universal path\n");
    }

    quant_chat_universal::UniversalEngine eng;
    std::string load_error;
    const double t0 = now_s();
    if (!eng.load(o.model_path, tok_gguf, load_error)) {
        std::fprintf(stderr, "failed to load universal engine from %s: %s\n", o.model_path.c_str(), load_error.c_str());
        return 1;
    }
    std::fprintf(stderr, "universal engine loaded (arch '%s', vocab %d, n_ctx_train %d) in %.1fs\n",
                 o.arch_display.c_str(), eng.vocab(), eng.n_ctx_train(), now_s() - t0);

    std::vector<std::pair<std::string, std::string>> history;
    if (!o.no_system) {
        history.push_back({ "system", o.have_system ? o.system_prompt : "You are a helpful assistant." });
    }

    std::printf("> ");
    std::fflush(stdout);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "exit" || line == "quit")
            break;
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.empty()) {
            std::printf("> ");
            std::fflush(stdout);
            continue;
        }

        std::vector<std::pair<std::string, std::string>> turn = history;
        turn.push_back({ "user", line });
        std::vector<int> ids;
        if (o.raw) {
            ids = eng.encode(line, false, true);
        } else {
            std::string prompt, render_error;
            if (!eng.apply_chat_template(turn, prompt, render_error)) {
                std::fprintf(stderr, "Error: %s\n", render_error.c_str());
                std::printf("> ");
                std::fflush(stdout);
                continue;
            }
            ids = eng.encode(prompt, false, true);
        }
        if (ids.empty()) {
            std::fprintf(stderr, "Error: prompt tokenized to zero tokens; nothing to generate from\n");
            std::printf("> ");
            std::fflush(stdout);
            continue;
        }

        const double t1 = now_s();
        eng.reset();
        std::string step_error;
        bool feed_ok = true;
        for (int id : ids) {
            if (!eng.step(id, step_error)) {
                feed_ok = false;
                break;
            }
        }
        if (!feed_ok) {
            std::fprintf(stderr, "Error: %s\n", step_error.c_str());
            return 1;
        }
        std::fprintf(stderr, "\n[prefill %zu tok in %.1fs]\n", ids.size(), now_s() - t1);

        {
            const float * L = eng.logits();
            float mx = -1e30f;
            int mxi = 0;
            double s = 0;
            int nan = 0;
            for (int i = 0; i < eng.vocab(); i++) {
                float v = L[i];
                if (v != v)
                    nan++;
                if (v > mx) {
                    mx = v;
                    mxi = i;
                }
                s += v * v;
            }
            std::fprintf(stderr, "[logits] argmax=%d mx=%.3f rms=%.3f nan=%d\n", mxi, mx,
                         (float) std::sqrt(s / eng.vocab()), nan);
            std::fprintf(stderr, "[argmax text] %s\n", eng.decode(std::vector<int>{ mxi }, true).c_str());
            std::vector<int> top5i;
            for (int t = 0; t < 5; t++) {
                int bi = -1;
                float bv = -1e30f;
                for (int i = 0; i < eng.vocab(); i++) {
                    bool dup = false;
                    for (int q = 0; q < (int) top5i.size(); q++)
                        if (top5i[q] == i)
                            dup = true;
                    if (!dup && L[i] > bv) {
                        bv = L[i];
                        bi = i;
                    }
                }
                if (bi >= 0)
                    top5i.push_back(bi);
            }
            for (int q = 0; q < (int) top5i.size(); q++)
                std::fprintf(stderr, "[top%d] %d %s\n", q + 1, top5i[q],
                             eng.decode(std::vector<int>{ top5i[q] }, true).c_str());
        }

        std::vector<int> gen;
        size_t shown = 0;
        while (static_cast<int>(gen.size()) < o.max_new) {
            const int id = eng.sample(o.temp, o.topk);
            if (id < 0) {
                std::fprintf(stderr, "Error: sampling failed (no logits)\n");
                return 1;
            }
            if (eng.is_eog(id))
                break;
            gen.push_back(id);
            const std::string dec = eng.decode(gen, true);
            if (dec.size() > shown) {
                std::fwrite(dec.data() + shown, 1, dec.size() - shown, stdout);
                std::fflush(stdout);
                shown = dec.size();
            }
            if (static_cast<int>(gen.size()) >= o.max_new)
                break;
            if (!eng.step(id, step_error)) {
                std::fprintf(stderr, "Error: %s\n", step_error.c_str());
                return 1;
            }
        }
        std::fprintf(stderr, "\n[%zu tokens in %.1fs]\n", gen.size(), now_s() - t1);

        history.push_back({ "user", line });
        history.push_back({ "assistant", eng.decode(gen, false) });
        std::printf("\n> ");
        std::fflush(stdout);
    }
    return 0;
}
#endif  // QUANT_CHAT_HAS_UNIVERSAL

int main(int argc, char ** argv) {
    quant::safe_load::harden_process_search_path();
    std::string model_path;
    std::string tokenizer_dir;
    bool tokenizer_dir_explicit = false;
    std::string tokenizer_gguf;
    std::string system_prompt;
    bool have_system = false;
    bool no_system = false;
    float temp = 0.7f;
    int topk = 50;
    int max_new = 512;
    bool raw = false;
    const char * trace_out = nullptr;
    const char * h_out = nullptr;

    std::vector<std::string> positionals;
    for (int i = 1; i < argc; i++) {
        const char * arg = argv[i];
        auto need_value = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Error: %s needs a value\n", flag);
                return nullptr;
            }
            return argv[++i];
        };
        if (std::strcmp(arg, "--model") == 0 || std::strcmp(arg, "-m") == 0) {
            const char * v = need_value(arg);
            if (!v)
                return 2;
            model_path = v;
        } else if (std::strcmp(arg, "--tokenizer-dir") == 0) {
            const char * v = need_value(arg);
            if (!v)
                return 2;
            tokenizer_dir = v;
            tokenizer_dir_explicit = true;
        } else if (std::strcmp(arg, "--tokenizer-gguf") == 0) {
            const char * v = need_value(arg);
            if (!v)
                return 2;
            tokenizer_gguf = v;
        } else if (std::strcmp(arg, "--system") == 0) {
            const char * v = need_value(arg);
            if (!v)
                return 2;
            system_prompt = v;
            have_system = true;
            no_system = false;
        } else if (std::strcmp(arg, "--no-system") == 0) {
            no_system = true;
            have_system = false;
        } else if (std::strcmp(arg, "--temp") == 0) {
            const char * v = need_value(arg);
            if (!v)
                return 2;
            double d = 0;
            if (!parse_double_arg(arg, v, 0.0, 10.0, d))
                return 2;
            temp = (float) d;
        } else if (std::strcmp(arg, "--topk") == 0) {
            const char * v = need_value(arg);
            if (!v)
                return 2;
            long n = 0;
            if (!parse_long_arg(arg, v, 1, 100000, n))
                return 2;
            topk = (int) n;
        } else if (std::strcmp(arg, "--max-new") == 0) {
            const char * v = need_value(arg);
            if (!v)
                return 2;
            long n = 0;
            if (!parse_long_arg(arg, v, 1, 1000000, n))
                return 2;
            max_new = (int) n;
        } else if (std::strcmp(arg, "--raw") == 0) {
            raw = true;
        } else if (std::strcmp(arg, "--trace-out") == 0) {
            trace_out = need_value(arg);
            if (!trace_out)
                return 2;
        } else if (std::strcmp(arg, "--h-out") == 0) {
            h_out = need_value(arg);
            if (!h_out)
                return 2;
        } else if (std::strcmp(arg, "-h") == 0 || std::strcmp(arg, "--help") == 0) {
            print_usage();
            return 0;
        } else if (arg[0] == '-') {
            std::fprintf(stderr, "Error: unknown option '%s'\n", arg);
            print_usage();
            return 2;
        } else {
            positionals.push_back(arg);
        }
    }

    // Legacy two-positional form: <model_dir> <model_path>. Any other
    // positional count is a usage error (never guess which is model).
    if (!positionals.empty()) {
        if (positionals.size() != 2) {
            std::fprintf(stderr, "Error: positional arguments must be the legacy pair <model_dir> <model_path>\n");
            print_usage();
            return 2;
        }
        if (!tokenizer_dir.empty() || !model_path.empty()) {
            std::fprintf(stderr, "Error: do not mix legacy positionals with --model/--tokenizer-dir\n");
            print_usage();
            return 2;
        }
        tokenizer_dir = positionals[0];
        tokenizer_dir_explicit = false;  // legacy form keeps its embedded-GGUF fallback
        model_path = positionals[1];
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Error: --model is required\n");
        print_usage();
        return 2;
    }
    if (!path_exists(model_path)) {
        std::fprintf(stderr, "Error: model file not found: %s\n", model_path.c_str());
        return 1;
    }
    if (!tokenizer_gguf.empty() && !path_exists(tokenizer_gguf)) {
        std::fprintf(stderr, "Error: tokenizer GGUF not found: %s\n", tokenizer_gguf.c_str());
        return 1;
    }

#ifdef QUANT_CHAT_HAS_UNIVERSAL
    // ---- engine routing: header-only arch peek decides the backend ----
    // qwen35 arch (and anything the peek cannot identify, e.g. bare
    // native .quant) keeps the Qwen35Engine fast path below, unchanged.
    {
        uint32_t peek_nctx = 0;
        std::string peek_arch;
        bool peek_tmpl = false;
        const bool peek_ok = fusion_model_tiny_peek_info(model_path.c_str(), &peek_nctx, &peek_arch, &peek_tmpl);
        const bool is_ftiny = peek_ok && quant_chat_universal::model_is_ftiny(model_path);
        const bool use_universal = is_ftiny || (peek_ok && !peek_arch.empty() && peek_arch != "qwen35");
        if (use_universal) {
            UniversalChatOptions opts;
            opts.model_path = model_path;
            opts.tokenizer_dir = tokenizer_dir;
            opts.tokenizer_dir_explicit = tokenizer_dir_explicit;
            opts.tokenizer_gguf = tokenizer_gguf;
            opts.system_prompt = system_prompt;
            opts.have_system = have_system;
            opts.no_system = no_system;
            opts.temp = temp;
            opts.topk = topk;
            opts.max_new = max_new;
            opts.raw = raw;
            opts.trace_out = trace_out;
            opts.h_out = h_out;
            opts.arch_display = is_ftiny ? "ftiny" : peek_arch;
            return run_universal_chat(opts);
        }
    }
#endif

    // ---- tokenizer resolution (explicit path first; see header comment) ----
    quant::Qwen35Tokenizer tok;
    bool tok_ok = false;
    std::string tok_source;
    if (!tokenizer_gguf.empty()) {
        tok_ok = tok.load_from_gguf(tokenizer_gguf);
        tok_source = "gguf: " + tokenizer_gguf;
        if (!tok_ok) {
            std::fprintf(stderr, "failed to load tokenizer from --tokenizer-gguf %s (explicit choice; no fallback)\n",
                         tokenizer_gguf.c_str());
            return 1;
        }
    }
    if (!tok_ok && !tokenizer_dir.empty()) {
        const std::string json_path = tokenizer_dir + "/tokenizer.json";
        if (path_exists(json_path) || path_exists(tokenizer_dir + "\\tokenizer.json")) {
            tok_ok = tok.load_from_dir(tokenizer_dir);
            tok_source = "dir: " + json_path;
            if (!tok_ok) {
                std::fprintf(stderr,
                             "failed to load tokenizer.json from --tokenizer-dir %s (explicit choice; no fallback)\n",
                             tokenizer_dir.c_str());
                return 1;
            }
        } else if (has_suffix_ci(tokenizer_dir, ".gguf")) {
            tok_ok = tok.load_from_gguf(tokenizer_dir);
            tok_source = "gguf: " + tokenizer_dir;
            if (!tok_ok) {
                std::fprintf(
                    stderr,
                    "failed to load embedded tokenizer from --tokenizer-dir %s (explicit choice; no fallback)\n",
                    tokenizer_dir.c_str());
                return 1;
            }
        }
        // In the legacy positional form, <model_dir> was where the chat
        // template/tokenizer lived; if it does not hold tokenizer.json,
        // a single GGUF in that directory is an unambiguous embedded
        // tokenizer source for a sidecar `.quant`.
        if (!tok_ok && !tokenizer_dir_explicit) {
            std::error_code ec;
            int gguf_candidates = 0;
            std::string only_gguf;
            for (const auto & entry : fs::directory_iterator(tokenizer_dir, ec)) {
                if (!entry.is_regular_file(ec))
                    continue;
                const std::string p = entry.path().string();
                if (has_suffix_ci(p, ".gguf")) {
                    ++gguf_candidates;
                    only_gguf = p;
                }
            }
            if (gguf_candidates == 1) {
                tok_ok = tok.load_from_gguf(only_gguf);
                tok_source = "gguf sibling: " + only_gguf;
            } else if (gguf_candidates > 1) {
                std::fprintf(stderr,
                             "warning: %d GGUF files in legacy model dir %s; pass --tokenizer-gguf to choose one\n",
                             gguf_candidates, tokenizer_dir.c_str());
            }
        }
        if (!tok_ok && tokenizer_dir_explicit) {
            std::fprintf(
                stderr,
                "failed to load tokenizer from --tokenizer-dir %s: no tokenizer.json and not a GGUF tokenizer file "
                "(explicit choice; no fallback)\n",
                tokenizer_dir.c_str());
            return 1;
        }
        // Legacy positional dir without an embedded tokenizer remains a
        // hint for the model-parent search below.
    }
    if (!tok_ok) {
        const std::string parent = parent_dir_of(model_path);
        const std::string json_path = parent + "/tokenizer.json";
        if (path_exists(json_path)) {
            tok_ok = tok.load_from_dir(parent);
            tok_source = "dir: " + json_path;
        }
    }
    if (!tok_ok && has_suffix_ci(model_path, ".gguf")) {
        tok_ok = tok.load_from_gguf(model_path);
        tok_source = "embedded gguf: " + model_path;
    }
    if (!tok_ok) {
        std::fprintf(stderr,
                     "failed to load tokenizer for %s: no --tokenizer-gguf, no tokenizer.json beside the model, "
                     "and no embedded GGUF tokenizer. Pass --tokenizer-dir or --tokenizer-gguf explicitly.\n",
                     model_path.c_str());
        return 1;
    }
    std::fprintf(stderr, "tokenizer loaded (%d vocab) from %s\n", tok.vocab_size(), tok_source.c_str());

    quant::Qwen35Engine eng;
    double t0 = now_s();
    if (!eng.load(model_path)) {
        std::fprintf(stderr, "failed to load engine from %s\n", model_path.c_str());
        return 1;
    }
    std::fprintf(stderr, "engine loaded in %.1fs\n", now_s() - t0);
    if (eng.vocab() != tok.vocab_size()) {
        std::fprintf(stderr,
                     "warning: engine vocab %d != tokenizer vocab %d; outputs would mismatch. "
                     "Point --tokenizer-dir/--tokenizer-gguf at this model's tokenizer.\n",
                     eng.vocab(), tok.vocab_size());
    }

    std::vector<quant::Qwen35Message> history;
    if (!no_system) {
        history.push_back({ "system", have_system ? system_prompt : "You are a helpful assistant.", "" });
    }

    std::vector<int> all_ids;
    size_t shown = 0;
    std::string line;
    std::printf("> ");
    std::fflush(stdout);

    while (std::getline(std::cin, line)) {
        if (line == "exit" || line == "quit")
            break;
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.empty()) {
            std::printf("> ");
            std::fflush(stdout);
            continue;
        }

        history.push_back({ "user", line, "" });
        std::vector<int> ids;
        if (raw) {
            ids = tok.encode(line);
        } else {
            ids = tok.apply_chat_template(history, true);
        }
        history.push_back({ "assistant", "", "" });  // will be filled below

        double t1 = now_s();
        eng.reset();
        eng.prefill(ids);
        std::fprintf(stderr, "\n[prefill %zu tok in %.1fs]\n", ids.size(), now_s() - t1);

        if (trace_out && ids.size() == 1) {
            FILE * f = std::fopen(trace_out, "wb");
            if (f) {
                // BUGFIX (bug census): fwrite/fclose unchecked yet printed
                // confirmation. Verify item count + close status.
                bool ok = std::fwrite(eng.trace(0), 4, 4096, f) == 4096;
                ok = (std::fclose(f) == 0) && ok;
                std::fprintf(stderr, ok ? "[trace0 written: %s]\n" : "[trace0 WRITE FAILED: %s]\n", trace_out);
            }
        }
        if (h_out) {
            FILE * f = std::fopen(h_out, "wb");
            if (f) {
                bool ok = std::fwrite(eng.last_h().data(), 4, 4096, f) == 4096;
                ok = (std::fclose(f) == 0) && ok;
                std::fprintf(stderr, ok ? "[h written: %s]\n" : "[h WRITE FAILED: %s]\n", h_out);
            }
        }

        {
            const float * L = eng.logits();
            float mx = -1e30f;
            int mxi = 0;
            double s = 0;
            int nan = 0;
            for (int i = 0; i < eng.vocab(); i++) {
                float v = L[i];
                if (v != v)
                    nan++;
                if (v > mx) {
                    mx = v;
                    mxi = i;
                }
                s += v * v;
            }
            std::fprintf(stderr, "[logits] argmax=%d mx=%.3f rms=%.3f nan=%d\n", mxi, mx,
                         (float) std::sqrt(s / eng.vocab()), nan);
            std::fprintf(stderr, "[argmax text] %s\n", tok.decode(std::vector<int>{ mxi }, true).c_str());
            std::vector<int> top5i;
            for (int t = 0; t < 5; t++) {
                int bi = -1;
                float bv = -1e30f;
                for (int i = 0; i < eng.vocab(); i++) {
                    bool dup = false;
                    for (int q = 0; q < (int) top5i.size(); q++)
                        if (top5i[q] == i)
                            dup = true;
                    if (!dup && L[i] > bv) {
                        bv = L[i];
                        bi = i;
                    }
                }
                if (bi >= 0)
                    top5i.push_back(bi);
            }
            for (int q = 0; q < (int) top5i.size(); q++)
                std::fprintf(stderr, "[top%d] %d %s\n", q + 1, top5i[q],
                             tok.decode(std::vector<int>{ top5i[q] }, true).c_str());
        }

        all_ids = ids;
        shown = 0;
        int generated = 0;
        bool stop = false;
        while (generated < max_new) {
            int id = eng.sample(temp, topk);
            if (id == tok.eos_id()) {
                stop = true;
                break;
            }
            all_ids.push_back(id);
            eng.append_token(id);
            generated++;

            std::string dec = tok.decode(all_ids, true);
            if (dec.size() > shown) {
                std::fwrite(dec.data() + shown, 1, dec.size() - shown, stdout);
                std::fflush(stdout);
                shown = dec.size();
            }
        }
        if (!stop) { /* max_new reached */
        }
        std::fprintf(stderr, "\n[%d tokens in %.1fs]\n", generated, now_s() - t1);

        std::string reply = tok.decode(all_ids, true);
        size_t tp = reply.find("</think>");
        if (tp != std::string::npos) {
            history.back().reasoning_content = reply.substr(0, tp);
            history.back().content = reply.substr(tp + 8);
        } else {
            history.back().content = reply;
        }
        std::printf("\n> ");
        std::fflush(stdout);
    }
    return 0;
}
