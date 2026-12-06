// ============================================================================
// fusion_common.h - shared helpers for the Fusion tool suite (L7 slice).
//
// Change notice (new Fusion-authored file, no upstream source copied):
//   The reference tools this suite ports all build on a common argument /
//   runtime layer that does not exist in the Fusion base tree (that layer is
//   owned by another slice). Everything here therefore uses only PUBLIC base
//   APIs: DenseModel (.quant native format), Qwen35Tokenizer / BPETokenizer,
//   quant::eval / metrics, quant::kernel, and the vendored tensor-core GGUF
//   container (third_party/tensor-core, target `quant-tensor`).
//   Semantics that differ from the reference tools because of that missing
//   layer are documented per-tool in README-L7.md, never papered over.
// ============================================================================
#pragma once

#include "quant/detail/cli_parse.h"
#include "quant/model.h"
#include "quant/version.h"
#include "quant/qwen35_tokenizer.h"
#include "quant/tokenizer.h"
#include "quant/types.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace fusion_tools {

// ---------------------------------------------------------------------------
// Small utilities
// ---------------------------------------------------------------------------

inline std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

inline bool file_exists(const std::string& path) {
    std::error_code ec;
    return std::filesystem::exists(path, ec);
}

inline uint64_t file_size_bytes(const std::string& path) {
    std::error_code ec;
    auto n = std::filesystem::file_size(path, ec);
    return ec ? 0 : (uint64_t)n;
}

inline double now_seconds() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

struct SampleStats {
    double mean = 0.0, stddev = 0.0, min = 0.0, max = 0.0;
    int n = 0;
};

inline SampleStats summarize(const std::vector<double>& v) {
    SampleStats s;
    s.n = (int)v.size();
    if (v.empty()) return s;
    s.min = s.max = v[0];
    double sum = 0.0;
    for (double x : v) {
        sum += x;
        s.min = std::min(s.min, x);
        s.max = std::max(s.max, x);
    }
    s.mean = sum / (double)v.size();
    if (v.size() > 1) {
        double sq = 0.0;
        for (double x : v) sq += (x - s.mean) * (x - s.mean);
        s.stddev = std::sqrt(sq / (double)(v.size() - 1));
    }
    return s;
}

// Split "a,b,c" into ints (bench sweeps use this; empty items are skipped,
// bad items are a hard CLI error via cli_parse).
inline std::vector<int> parse_int_list(const char* flag, const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        out.push_back(quant::cli_parse::parse_int(flag, item.c_str()));
    }
    return out;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if ((unsigned char)c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned char)c);
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

// Common --help/--version handling: returns true if the flag was consumed
// (caller should exit 0). Version is the project version from quant_config.
inline bool handle_help_version(int argc, char** argv, const char* usage) {
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            std::cout << usage << "\n";
            return true;
        }
        if (std::strcmp(argv[i], "--version") == 0 || std::strcmp(argv[i], "-V") == 0) {
            std::cout << argv[0] << " (Transformers-Fusion tools, version "
                      << TRANSFORMERS_FUSION_VERSION_STRING << ")\n";
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Model + tokenizer loading (public base APIs only)
// ---------------------------------------------------------------------------
//
// Tokenizer resolution order in --model-dir (default: model's directory):
//   1. tokenizer.json via Qwen35Tokenizer::load_from_dir (the format the
//      existing quant_infer / quant_evaluate tools use),
//   2. tokenizer.bin via BPETokenizer::load (Fusion's own BPE save format).
// If neither exists the tool fails loudly - silently training a fresh
// tokenizer would measure a different vocabulary than the model was built
// with, which is exactly the kind of fake measurement this suite avoids.

inline std::unique_ptr<quant::Tokenizer> load_tokenizer(const std::string& model_dir) {
    auto qwen = std::make_unique<quant::Qwen35Tokenizer>();
    if (qwen->load_from_dir(model_dir) && qwen->vocab_size() > 0) return qwen;

    const std::string bpe_path = (std::filesystem::path(model_dir) / "tokenizer.bin").string();
    if (file_exists(bpe_path)) {
        auto bpe = std::make_unique<quant::BPETokenizer>();
        bpe->load(bpe_path);
        if (bpe->vocab_size() > 0) return bpe;
        throw std::runtime_error("failed to load BPE tokenizer from " + bpe_path);
    }
    throw std::runtime_error(
        "no tokenizer found in '" + model_dir + "' (expected tokenizer.json "
        "or tokenizer.bin); refusing to invent a vocabulary");
}

inline std::string default_model_dir(const std::string& model_path) {
    auto parent = std::filesystem::path(model_path).parent_path();
    return parent.empty() ? std::string(".") : parent.string();
}

inline quant::DenseModel load_model(const std::string& model_path) {
    quant::DenseModel model;
    model.load(model_path);  // throws on missing/corrupt .quant (base contract)
    return model;
}

// Token ids for a text file: read verbatim (no trailing-newline stripping -
// a tokenizer tool must preserve input bytes exactly, matching the
// reference tokenize tool's documented behavior).
inline std::vector<int> tokenize_text(quant::Tokenizer& tok, const std::string& text) {
    return tok.encode(text);
}

// ---------------------------------------------------------------------------
// Greedy generation (mirrors Generator's KV-cache loop, argmax instead of
// sampling so bench/completion numbers are reproducible run-to-run).
// ---------------------------------------------------------------------------
inline std::vector<int> greedy_generate(quant::DenseModel& model,
                                        const std::vector<int>& prompt_ids,
                                        int max_new, int eos_id) {
    std::vector<int> out = prompt_ids;
    if (prompt_ids.empty() || max_new <= 0) return out;
    const int64_t seq_len = (int64_t)prompt_ids.size();

    quant::KVCache cache;
    cache.init((int)model.config.num_layers, model.config.max_seq_len,
               model.config.num_heads, model.config.head_dim);

    quant::Tensor input({1, seq_len});
    quant::Tensor positions({1, seq_len});
    for (int64_t i = 0; i < seq_len; i++) {
        input.data<float>()[i] = (float)prompt_ids[(size_t)i];
        positions.data<float>()[i] = (float)i;
    }
    quant::Tensor logits = model.forward(input, positions, &cache);
    const int64_t vocab = model.config.vocab_size;

    auto argmax = [&](const float* row) {
        int best = 0;
        for (int64_t v = 1; v < vocab; v++)
            if (row[v] > row[best]) best = (int)v;
        return best;
    };

    int next = argmax(logits.data<float>() + (seq_len - 1) * vocab);
    out.push_back(next);
    // Perf pass: allocate the single-token buffers once and refill them;
    // per-token Tensor allocation would pollute any timing that uses this.
    quant::Tensor one({1, 1});
    quant::Tensor pos({1, 1});
    for (int t = 1; t < max_new; t++) {
        if (next == eos_id) break;
        one.data<float>()[0] = (float)next;
        pos.data<float>()[0] = (float)(seq_len + t - 1);
        logits = model.forward(one, pos, &cache);
        next = argmax(logits.data<float>());
        out.push_back(next);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Manual forward with activation capture (for imatrix / cvector tools).
//
// DenseModel::forward does not expose intermediate activations, and the
// base tree has no tensor-hook facility (the reference imatrix tool hooks
// tensor compute callbacks). This replicates DenseModel::forward +
// TransformerBlock::forward using only PUBLIC members, which is exact:
//   embedding -> per block [norm -> attention -> +residual -> norm -> ffn
//   -> +residual] (or the parallel-residual form) -> final norm -> lm_head.
// Captured tensors are the exact inputs seen by the q/k/v projections
// (attention_norm output), gate/up projections (ffn_norm output) and the
// down projection (post-activation hidden, recomputed with the same
// activation formulas as FFN::forward). The o_proj input is internal to
// Attention (head concatenation) and is NOT captured; imatrix documents
// that exclusion instead of faking a value.
// ---------------------------------------------------------------------------

struct ChannelStats {
    std::map<std::string, std::vector<double>> sumsqs;  // name -> per-channel sum(x^2)
    std::map<std::string, int64_t> counts;              // name -> tokens accumulated
    void add(const std::string& name, const quant::Tensor& x) {
        const int64_t channels = x.dim(x.rank() - 1);
        auto& acc = sumsqs[name];  // default-constructs on first sight
        if ((int64_t)acc.size() != channels) acc.assign((size_t)channels, 0.0);
        const float* d = x.data<float>();
        const int64_t rows = x.numel() / channels;
        for (int64_t r = 0; r < rows; r++)
            for (int64_t c = 0; c < channels; c++) {
                double v = d[r * channels + c];
                acc[(size_t)c] += v * v;
            }
        counts[name] += rows;
    }
};

// Post-activation FFN hidden state (the exact input of down_proj),
// recomputed with the same activation formulas as FFN::forward.
inline quant::Tensor ffn_hidden_input(const quant::FFN& ffn, const quant::Tensor& x) {
    quant::Tensor gate = ffn.gate_proj.forward(x);
    quant::Tensor up = ffn.up_proj.forward(x);
    quant::Tensor hidden(gate.shape(), quant::DType::F32);
    const float* gd = gate.data<float>();
    const float* ud = up.data<float>();
    float* hd = hidden.data<float>();
    const int64_t n = gate.numel();
    const float inv_sqrt2_erf = 0.7071067811865475f;
    for (int64_t i = 0; i < n; i++) {
        float g = gd[i];
        float act = 0.0f;
        switch (ffn.activation) {
            case quant::Activation::SwiGLU:
            case quant::Activation::SiLU:
                act = g / (1.0f + std::exp(-g));
                break;
            case quant::Activation::GeGLU:
            case quant::Activation::GELU:
                act = 0.5f * g * (1.0f + std::erf(g * inv_sqrt2_erf));
                break;
            default:  // ReLU-family fallback in FFN::forward
                act = g > 0.0f ? g : 0.0f;
                break;
        }
        hd[i] = act * ud[i];
    }
    return hidden;
}

inline quant::Tensor add_tensors(const quant::Tensor& a, const quant::Tensor& b) {
    quant::Tensor out(a.shape(), quant::DType::F32);
    float* od = out.data<float>();
    const float* ad = a.data<float>();
    const float* bd = b.data<float>();
    for (int64_t i = 0; i < out.numel(); i++) od[i] = ad[i] + bd[i];
    return out;
}

// Runs one forward pass. If capture != nullptr, Linear-input activations are
// accumulated into it. Returns the final-norm output (lm_head input),
// shape [1, S, hidden], so callers can take last-token vectors.
inline quant::Tensor forward_with_capture(quant::DenseModel& model,
                                          const std::vector<int>& tokens,
                                          ChannelStats* capture) {
    const auto& cfg = model.config;
    const int64_t S = (int64_t)tokens.size();
    quant::Tensor input({1, S});
    quant::Tensor positions({1, S});
    for (int64_t i = 0; i < S; i++) {
        input.data<float>()[i] = (float)tokens[(size_t)i];
        positions.data<float>()[i] = (float)i;
    }

    quant::Tensor h = model.tok_embeddings->forward(input.reshape(quant::Shape{S}));
    h = h.reshape(quant::Shape{1, S, cfg.hidden_size});

    quant::KVCache cache;
    cache.init((int)cfg.num_layers, cfg.max_seq_len, cfg.num_heads, cfg.head_dim);
    quant::Tensor mask(quant::Shape{1, 1, S, S});
    float* md = mask.data<float>();
    for (int64_t s = 0; s < S; s++)
        for (int64_t t = 0; t < S; t++)
            md[s * S + t] = (t > s) ? -INFINITY : 0.0f;

    for (int64_t li = 0; li < cfg.num_layers; li++) {
        auto& blk = *model.layers[(size_t)li];
        const std::string prefix = "layers." + std::to_string(li) + ".";
        if (blk.use_parallel_residual) {
            // GPT-NeoX form: output = x + attn(norm1(x)) + ffn(norm2(x))
            quant::Tensor n_attn = blk.attention_norm.forward(h);
            quant::Tensor n_ffn = blk.ffn_norm.forward(h);
            quant::Tensor hidden;
            if (capture) {
                capture->add(prefix + "attention.qkv_in", n_attn);
                capture->add(prefix + "ffn.gateup_in", n_ffn);
                hidden = ffn_hidden_input(blk.ffn, n_ffn);
                capture->add(prefix + "ffn.down_in", hidden);
            }
            quant::Tensor a_out = blk.attention.forward(n_attn, positions, mask, cache, (int)li);
            // Perf pass: when capturing, the hidden state above already ran
            // gate/up; feed it straight into down_proj instead of paying a
            // second FFN forward with identical math.
            quant::Tensor f_out =
                capture ? blk.ffn.down_proj.forward(hidden) : blk.ffn.forward(n_ffn);
            h = add_tensors(add_tensors(a_out, f_out), h);
        } else {
            quant::Tensor attn_in = blk.attention_norm.forward(h);
            if (capture) capture->add(prefix + "attention.qkv_in", attn_in);
            quant::Tensor attn_out = blk.attention.forward(attn_in, positions, mask, cache, (int)li);
            quant::Tensor residual = add_tensors(attn_out, h);
            quant::Tensor ffn_in = blk.ffn_norm.forward(residual);
            quant::Tensor ffn_out;
            if (capture) {
                capture->add(prefix + "ffn.gateup_in", ffn_in);
                quant::Tensor hidden = ffn_hidden_input(blk.ffn, ffn_in);
                capture->add(prefix + "ffn.down_in", hidden);
                // Perf pass: reuse the captured hidden (see parallel path).
                ffn_out = blk.ffn.down_proj.forward(hidden);
            } else {
                ffn_out = blk.ffn.forward(ffn_in);
            }
            h = add_tensors(ffn_out, residual);
        }
    }
    return model.norm->forward(h);
}

}  // namespace fusion_tools
