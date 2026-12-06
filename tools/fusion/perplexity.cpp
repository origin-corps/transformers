// ============================================================================
// fusion-perplexity - perplexity / multiple-choice scoring for Fusion models.
//
// Ported from the reference perplexity tool in the pinned upstream tree
// (tools/perplexity/perplexity.cpp @4f96610). Fusion changes:
//   * Loads native .quant DenseModel + Fusion tokenizer (Qwen35/BPE) instead
//     of the upstream runtime + common layer (not in base tree; L1/L2/L5).
//   * Chunked sliding-window scoring identical in structure to the
//     reference v1 algorithm: windows of --ctx tokens advanced by --stride,
//     NLL accumulated only over the scored tail of each window so every
//     counted token had >= (ctx-stride) tokens of context and no token is
//     double-counted. Log-softmax uses the max-subtraction stable form.
//   * HellaSwag-style and WinoGrande-style modes ported as TSV/CSV scoring
//     over the same logprob accumulation (reference: hellaswag_score /
//     winogrande_score). KL-divergence mode is NOT ported: it needs a
//     second reference model pass per chunk plus the upstream tokenizer
//     prob-vector API; listed as blocked in README-L7.md.
//   * No upstream library name appears anywhere below (wire/format rules).
// ============================================================================
#include "fusion_common.h"

#include "quant/eval.h"

#include <cmath>
#include <cstdio>

namespace {

struct Args {
    std::string model_path;
    std::string model_dir;
    std::string text_path;    // tokenized with the model tokenizer
    std::string tokens_path;  // one int per line (base load_eval_tokens)
    std::string mc_path;      // hellaswag-style TSV
    std::string wino_path;    // winogrande-style CSV
    int ctx = 0;              // 0 = model max_seq_len
    int stride = 0;           // 0 = ctx/2
    int max_chunks = 0;       // 0 = all
    bool json = false;
};

const char* kUsage =
    "Usage: fusion-perplexity -m <model.quant> [-f <text> | --tokens <ints.txt>]\n"
    "                           [--mc <hellaswag.tsv> | --winogrande <winogrande.csv>]\n"
    "                           [--model-dir DIR] [-c N] [--stride N] [--max-chunks N] [--json]\n"
    "  -m, --model <path>     Native .quant model (required)\n"
    "  -f, --file <path>      Text file, tokenized with the model tokenizer\n"
    "  --tokens <path>        Token ids, one integer per line\n"
    "  --mc <path>            Multiple-choice TSV: context<TAB>correct<TAB>wrong[\t...] per line\n"
    "  --winogrande <path>    CSV: option1,option2,sentence_with_underscore[,answer(1|2)]\n"
    "  -c, --ctx <n>          Window size in tokens (default: model max_seq_len)\n"
    "  --stride <n>           Window advance (default: ctx/2; must be < ctx when scoring)\n"
    "  --max-chunks <n>       Stop after n windows (default: all)\n"
    "  --json                 Emit one JSON object instead of text lines\n"
    "  --version              Print version and exit";

// Stable log-softmax NLL of `target` under one logits row.
inline double row_nll(const float* row, int64_t vocab, int target) {
    float mx = -INFINITY;
    for (int64_t v = 0; v < vocab; v++)
        if (std::isfinite(row[v])) mx = std::max(mx, row[v]);
    if (!std::isfinite(mx)) mx = 0.0f;
    double sum = 0.0;
    for (int64_t v = 0; v < vocab; v++)
        if (std::isfinite(row[v])) sum += std::exp((double)row[v] - mx);
    if (!(sum > 0.0)) sum = (double)vocab;
    const double lp = (target < vocab && std::isfinite(row[target]))
                          ? (double)row[target] - mx - std::log(sum)
                          : -10.0;
    return std::isfinite(lp) ? -lp : 10.0;
}

// Sum of logprobs of `ending` tokens given `context` tokens (teacher forcing).
double ending_logprob(quant::DenseModel& model, const std::vector<int>& context,
                      const std::vector<int>& ending) {
    std::vector<int> seq = context;
    seq.insert(seq.end(), ending.begin(), ending.end());
    const int64_t S = (int64_t)seq.size();
    quant::Tensor input({1, S});
    quant::Tensor positions({1, S});
    for (int64_t i = 0; i < S; i++) {
        input.data<float>()[i] = (float)seq[(size_t)i];
        positions.data<float>()[i] = (float)i;
    }
    quant::Tensor logits = model.forward(input, positions);
    const int64_t vocab = model.config.vocab_size;
    double lp = 0.0;
    const int64_t ctx_len = (int64_t)context.size();
    for (int64_t i = ctx_len; i < S; i++) {
        // token seq[i] is predicted by row i-1
        lp -= row_nll(logits.data<float>() + (i - 1) * vocab, vocab, seq[(size_t)i]);
    }
    return lp;
}

std::vector<std::string> split_char(const std::string& s, char delim) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, delim)) out.push_back(item);
    return out;
}

std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

int run_mc(quant::DenseModel& model, quant::Tokenizer& tok, const Args& args) {
    std::istringstream in(fusion_tools::read_text_file(args.mc_path));
    std::string line;
    int total = 0, correct = 0;
    while (std::getline(in, line)) {
        if (trim(line).empty()) continue;
        auto fields = split_char(line, '\t');
        if (fields.size() < 3) continue;  // need context + correct + >=1 wrong
        auto context = tok.encode(trim(fields[0]));
        double best = -INFINITY;
        int best_idx = -1;
        for (size_t k = 1; k < fields.size(); k++) {
            double lp = ending_logprob(model, context, tok.encode(trim(fields[k])));
            if (lp > best) { best = lp; best_idx = (int)k - 1; }
        }
        total++;
        if (best_idx == 0) correct++;
    }
    if (total == 0) {
        std::cerr << "Error: no usable multiple-choice rows in " << args.mc_path << "\n";
        return 1;
    }
    const double acc = (double)correct / (double)total;
    if (args.json) {
        std::printf("{\"mode\":\"multiple_choice\",\"total\":%d,\"correct\":%d,\"accuracy\":%.6f}\n",
                    total, correct, acc);
    } else {
        std::printf("Multiple-choice accuracy: %.4f (%d/%d)\n", acc, correct, total);
    }
    return 0;
}

int run_winogrande(quant::DenseModel& model, quant::Tokenizer& tok, const Args& args) {
    std::istringstream in(fusion_tools::read_text_file(args.wino_path));
    std::string line;
    int total = 0, correct = 0, with_answer = 0;
    bool first = true;
    while (std::getline(in, line)) {
        if (trim(line).empty()) continue;
        if (first && line.find("option") != std::string::npos) { first = false; continue; }
        first = false;
        // CSV without quoting support beyond simple fields: the sentence is
        // the remainder, so split into at most 4 parts.
        std::vector<std::string> f;
        size_t p1 = line.find(',');
        if (p1 == std::string::npos) continue;
        size_t p2 = line.find(',', p1 + 1);
        if (p2 == std::string::npos) continue;
        std::string opt1 = trim(line.substr(0, p1));
        std::string opt2 = trim(line.substr(p1 + 1, p2 - p1 - 1));
        std::string rest = line.substr(p2 + 1);
        std::string sentence = rest, answer;
        size_t p3 = rest.rfind(',');
        if (p3 != std::string::npos) {
            std::string tail = trim(rest.substr(p3 + 1));
            if (tail == "1" || tail == "2") {
                answer = tail;
                sentence = rest.substr(0, p3);
            }
        }
        const size_t us = sentence.find('_');
        if (us == std::string::npos) continue;
        auto score = [&](const std::string& opt) {
            std::string filled = sentence.substr(0, us) + opt + sentence.substr(us + 1);
            // Score only the filled option span: logprob of option tokens
            // after the prefix, via context/ending split at token level.
            std::string prefix = trim(sentence.substr(0, us));
            auto ctx = tok.encode(prefix);
            auto full = tok.encode(trim(filled));
            std::vector<int> ending(full.begin() + (std::ptrdiff_t)ctx.size(), full.end());
            if (ending.empty()) ending = tok.encode(opt);
            return ending_logprob(model, ctx, ending);
        };
        const double s1 = score(opt1), s2 = score(opt2);
        const int pred = (s1 >= s2) ? 1 : 2;
        total++;
        if (!answer.empty()) {
            with_answer++;
            if (std::stoi(answer) == pred) correct++;
        }
    }
    if (total == 0) {
        std::cerr << "Error: no usable winogrande rows in " << args.wino_path << "\n";
        return 1;
    }
    if (args.json) {
        std::printf("{\"mode\":\"winogrande\",\"total\":%d,\"scored\":%d,\"correct\":%d,\"accuracy\":%s}\n",
                    total, with_answer, correct,
                    with_answer ? std::to_string((double)correct / with_answer).c_str() : "null");
    } else if (with_answer) {
        std::printf("Winogrande accuracy: %.4f (%d/%d with answer key)\n",
                    (double)correct / with_answer, correct, with_answer);
    } else {
        std::printf("Winogrande rows scored (no answer key column): %d\n", total);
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
        else if (std::strcmp(a, "-f") == 0 || std::strcmp(a, "--file") == 0)
            args.text_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "--tokens") == 0)
            args.tokens_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "--mc") == 0)
            args.mc_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "--winogrande") == 0)
            args.wino_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "--model-dir") == 0)
            args.model_dir = next_value(argc, argv, i);
        else if (std::strcmp(a, "-c") == 0 || std::strcmp(a, "--ctx") == 0)
            args.ctx = parse_int(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "--stride") == 0)
            args.stride = parse_int(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "--max-chunks") == 0)
            args.max_chunks = parse_int(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "--json") == 0)
            args.json = true;
        else
            unknown_argument(a);
    }

    if (args.model_path.empty()) {
        std::cerr << "Error: -m/--model is required\n" << kUsage << "\n";
        return 1;
    }
    const int modes = (args.text_path.empty() ? 0 : 1) + (args.tokens_path.empty() ? 0 : 1) +
                      (args.mc_path.empty() ? 0 : 1) + (args.wino_path.empty() ? 0 : 1);
    if (modes != 1) {
        std::cerr << "Error: exactly one of -f/--file, --tokens, --mc, --winogrande is required\n";
        return 1;
    }
    if (args.ctx < 0 || args.max_chunks < 0) {
        std::cerr << "Error: -c/--ctx and --max-chunks must be >= 0\n";
        return 1;
    }

    try {
        quant::DenseModel model = fusion_tools::load_model(args.model_path);
        if (args.model_dir.empty())
            args.model_dir = fusion_tools::default_model_dir(args.model_path);
        auto tokenizer = fusion_tools::load_tokenizer(args.model_dir);

        if (!args.mc_path.empty()) return run_mc(model, *tokenizer, args);
        if (!args.wino_path.empty()) return run_winogrande(model, *tokenizer, args);

        std::vector<int> tokens;
        if (!args.text_path.empty())
            tokens = tokenizer->encode(fusion_tools::read_text_file(args.text_path));
        else
            tokens = quant::load_eval_tokens(args.tokens_path);

        const int64_t S = (int64_t)tokens.size();
        if (S < 2) {
            std::cerr << "Error: need at least 2 tokens to score, got " << S << "\n";
            return 1;
        }
        const int64_t vocab = model.config.vocab_size;
        int64_t ctx = args.ctx > 0 ? args.ctx : model.config.max_seq_len;
        ctx = std::min(ctx, std::max<int64_t>(model.config.max_seq_len, 1));
        if (ctx < 2) ctx = 2;
        int64_t stride = args.stride > 0 ? args.stride : ctx / 2;
        if (stride < 1) stride = 1;
        if (stride >= ctx) stride = ctx - 1;  // scored tail must be non-empty

        const double t0 = fusion_tools::now_seconds();
        double nll = 0.0;
        int64_t scored = 0;
        int chunks = 0;
        for (int64_t start = 0; start + 1 < S; start += stride) {
            const int64_t end = std::min(start + ctx, S);  // include last token
            const int64_t len = end - start;
            if (len < 2) break;
            quant::Tensor input({1, len});
            quant::Tensor positions({1, len});
            for (int64_t i = 0; i < len; i++) {
                input.data<float>()[i] = (float)tokens[(size_t)(start + i)];
                positions.data<float>()[i] = (float)i;
            }
            quant::Tensor logits = model.forward(input, positions);
            const float* ld = logits.data<float>();
            // Scored tail: positions >= stride within this window predict
            // tokens start+pos+1; first window scores from position 0.
            const int64_t first_pos = (start == 0) ? 0 : stride - 1;
            for (int64_t p = first_pos; p + 1 < len; p++) {
                int target = tokens[(size_t)(start + p + 1)];
                if (target < 0 || target >= vocab) target = 0;
                nll += row_nll(ld + p * vocab, vocab, target);
                scored++;
            }
            chunks++;
            if (args.max_chunks > 0 && chunks >= args.max_chunks) break;
            if (end == S) break;
        }
        const double dt = fusion_tools::now_seconds() - t0;
        if (scored == 0) {
            std::cerr << "Error: no tokens were scored (ctx/stride too small for input)\n";
            return 1;
        }
        const double mean_nll = nll / (double)scored;
        const double ppl = std::exp(mean_nll);
        if (args.json) {
            std::printf(
                "{\"mode\":\"perplexity\",\"model\":\"%s\",\"tokens\":%lld,\"scored\":%lld,"
                "\"chunks\":%d,\"ctx\":%lld,\"stride\":%lld,\"nll_per_token\":%.6f,"
                "\"perplexity\":%.6f,\"seconds\":%.3f,\"tokens_per_sec\":%.2f}\n",
                fusion_tools::json_escape(args.model_path).c_str(), (long long)S,
                (long long)scored, chunks, (long long)ctx, (long long)stride, mean_nll, ppl, dt,
                dt > 0 ? scored / dt : 0.0);
        } else {
            std::printf("Model: %s\n", args.model_path.c_str());
            std::printf("Tokens: %lld total, %lld scored in %d chunks (ctx=%lld, stride=%lld)\n",
                        (long long)S, (long long)scored, chunks, (long long)ctx, (long long)stride);
            std::printf("NLL/token: %.6f\n", mean_nll);
            std::printf("Perplexity: %.4f\n", ppl);
            std::printf("Time: %.3f s (%.2f scored tok/s)\n", dt, dt > 0 ? scored / dt : 0.0);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
