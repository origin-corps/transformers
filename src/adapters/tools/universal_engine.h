#pragma once
// universal_engine.h — model-server-shim backend for quant_chat /
// quant_ppl (compiled only when the parent project built
// quant_model_server; adapters/CMakeLists.txt defines
// QUANT_CHAT_HAS_UNIVERSAL=1 for the two tools in that case).
//
// Wraps the shim runtime (fusion_model_load_tiny dispatcher: GGUF,
// FQM1/QW01 .quant, FTINY001) behind the small surface the tools
// need: load, reset, single-token step -> logits, sample, tokenize /
// detokenize over the shim vocab, chat-template rendering. Decode is
// single-position through the shim's recorded arch graph; executor
// or loader gaps fail loudly by name (nothing falls back silently).
#ifdef QUANT_CHAT_HAS_UNIVERSAL

#include "model_shim_chat.h"
#include "model_shim_common.h"
#include "model_shim_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace quant_chat_universal {

// True when the file starts with the FTINY001 tiny-container magic.
// The header-only peek reports an empty arch for FTINY, so routing
// needs the magic to tell it apart from an unidentifiable .quant
// (which keeps the legacy Qwen35Engine path).
inline bool model_is_ftiny(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    char magic[8] = {};
    in.read(magic, sizeof(magic));
    return in.gcount() == 8 && std::memcmp(magic, "FTINY001", 8) == 0;
}

class UniversalEngine {
public:
    UniversalEngine() = default;
    UniversalEngine(const UniversalEngine&) = delete;
    UniversalEngine& operator=(const UniversalEngine&) = delete;
    ~UniversalEngine() { destroy(); }

    // Load via the shim container dispatcher and create a single-seq
    // decode context. When tokenizer_gguf is non-empty its vocab
    // replaces the model's own for encode/decode (loaded through the
    // same shim and kept alive in tok_model_). On failure *error
    // names the cause; the shim also prints its own named reason.
    bool load(const std::string& path, const std::string& tokenizer_gguf, std::string& error) {
        destroy();
        std::string load_error;
        model_ = fusion_model_load_tiny(path.c_str(), &load_error);
        if (model_ == nullptr) {
            error = load_error;
            return false;
        }
        vocab_ = fusion_model_model_get_vocab(model_);
        if (vocab_ == nullptr) {
            error = "model '" + path + "' exposes no vocab";
            destroy();
            return false;
        }
        if (!tokenizer_gguf.empty()) {
            std::string tok_error;
            tok_model_ = fusion_model_load_tiny(tokenizer_gguf.c_str(), &tok_error);
            if (tok_model_ == nullptr) {
                error = "failed to load tokenizer GGUF '" + tokenizer_gguf + "': " + tok_error;
                destroy();
                return false;
            }
            const fusion_model_vocab* tok_vocab = fusion_model_model_get_vocab(tok_model_);
            if (tok_vocab != nullptr) {
                if (fusion_model_vocab_n_tokens(tok_vocab) != fusion_model_vocab_n_tokens(vocab_)) {
                    std::fprintf(stderr,
                                 "warning: tokenizer GGUF vocab %d != model vocab %d; "
                                 "tokenizing with the tokenizer GGUF\n",
                                 fusion_model_vocab_n_tokens(tok_vocab), fusion_model_vocab_n_tokens(vocab_));
                }
                vocab_ = tok_vocab;
            }
        }
        vocab_size_ = fusion_model_vocab_n_tokens(vocab_);
        n_ctx_train_ = fusion_model_model_n_ctx_train(model_);
        // The shim records a single-position graph; n_ctx sizes only
        // its bookkeeping, so cap the (possibly million-scale) train
        // context instead of trusting it as an allocation size.
        uint32_t n_ctx =
            n_ctx_train_ > 0 ? std::min<uint32_t>(static_cast<uint32_t>(n_ctx_train_), 16384u) : 4096u;
        if (n_ctx < 1024u) n_ctx = 1024u;
        ctx_ = fusion_model_create_context(model_, n_ctx, n_ctx, 1, 1);
        if (ctx_ == nullptr) {
            error = "failed to create a decode context for '" + path +
                    "' (the shim printed the named cause above)";
            destroy();
            return false;
        }
        logits_.assign(static_cast<size_t>(std::max(0, vocab_size_)), 0.0f);
        init_chat_templates();
        std::random_device rd;
        rng_.seed((static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()));
        return true;
    }

    int vocab() const { return vocab_size_; }
    int32_t n_ctx_train() const { return n_ctx_train_; }
    int32_t next_pos() const { return next_pos_; }

    // Restart the sequence: the shim resets KV/state when a batch
    // starts again at position 0 on the same sequence.
    void reset() { next_pos_ = 0; }

    // Feed one token at the next position; on success logits() holds
    // the next-token distribution for the following position.
    bool step(int token, std::string& error) {
        if (ctx_ == nullptr) {
            error = "universal engine has no decode context";
            return false;
        }
        fusion_model_token tok = token;
        fusion_model_pos pos = next_pos_;
        fusion_model_batch_ext batch;
        batch.n_tokens = 1;
        batch.token = &tok;
        batch.pos = &pos;
        // seq_id null -> sequence 0 (batch_seq_id); logits null -> output.
        if (fusion_model_process(ctx_, FUSION_MODEL_PROCESS_TYPE_DECODE, &batch) != 0) {
            error = "decode failed at position " + std::to_string(next_pos_) +
                    " (the shim printed the named cause above)";
            return false;
        }
        const float* staged = fusion_model_get_logits_ith(ctx_, 0);
        if (staged == nullptr) {
            error = "decode produced no logits at position " + std::to_string(next_pos_);
            return false;
        }
        logits_.assign(staged, staged + static_cast<size_t>(std::max(0, vocab_size_)));
        ++next_pos_;
        return true;
    }

    const float* logits() const { return logits_.data(); }

    bool is_eog(int id) const { return vocab_ != nullptr && fusion_model_vocab_is_eog(vocab_, id); }

    std::vector<int> encode(const std::string& text, bool add_special, bool parse_special) const {
        const auto toks = fusion_common_tokenize(vocab_, text, add_special, parse_special);
        return std::vector<int>(toks.begin(), toks.end());
    }

    std::string decode(const std::vector<int>& ids, bool special = true) const {
        std::vector<fusion_model_token> toks(ids.begin(), ids.end());
        return fusion_common_detokenize(vocab_, toks, special);
    }

    bool has_chat_template() const {
        const char* tmpl = model_ != nullptr ? fusion_model_model_chat_template(model_, "") : nullptr;
        return tmpl != nullptr && *tmpl != '\0';
    }

    // Render (role, content) messages through the model's own chat
    // template. The shim renders real jinja when it compiled one;
    // its plain-transcript fallback prints to stderr instead of
    // failing silently, and a hard render error returns false here.
    bool apply_chat_template(const std::vector<std::pair<std::string, std::string>>& messages,
                             std::string& prompt_out, std::string& error) {
        if (tmpls_ == nullptr) {
            error = "model carries no chat template; pass --raw to prompt it without one";
            return false;
        }
        fusion_common_chat_templates_inputs inputs;
        inputs.messages.reserve(messages.size());
        for (const auto& [role, content] : messages) {
            fusion_common_chat_msg msg;
            msg.role = role;
            msg.content = content;
            inputs.messages.push_back(std::move(msg));
        }
        inputs.add_generation_prompt = true;
        inputs.use_jinja = true;
        try {
            prompt_out = fusion_common_chat_templates_apply(tmpls_.get(), inputs).prompt.str();
        } catch (const std::exception& e) {
            error = std::string("chat template render failed: ") + e.what();
            return false;
        }
        return true;
    }

    // Sample from logits(): greedy at temp<=0, else temperature over
    // the top-k survivors. NaN logits sort as -inf. Returns -1 only
    // when there are no logits at all.
    int sample(float temperature, int top_k) {
        const int n = vocab_size_;
        if (n <= 0 || logits_.empty()) return -1;
        auto score = [&](int i) {
            const float v = logits_[static_cast<size_t>(i)];
            return std::isnan(v) ? -1e30f : v;
        };
        if (temperature <= 0.0f) {
            int best = 0;
            float bv = score(0);
            for (int i = 1; i < n; ++i) {
                if (score(i) > bv) {
                    bv = score(i);
                    best = i;
                }
            }
            return best;
        }
        const int k = std::max(1, std::min(top_k, n));
        std::vector<int> idx(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) idx[static_cast<size_t>(i)] = i;
        if (k < n) {
            std::nth_element(idx.begin(), idx.begin() + (k - 1), idx.end(),
                             [&](int a, int b) { return score(a) > score(b); });
            idx.resize(static_cast<size_t>(k));
        }
        float mx = score(idx[0]);
        for (int id : idx) mx = std::max(mx, score(id));
        std::vector<double> w(idx.size());
        double sum = 0.0;
        for (size_t i = 0; i < idx.size(); ++i) {
            w[i] = std::exp(static_cast<double>(score(idx[i]) - mx) / temperature);
            sum += w[i];
        }
        if (!(sum > 0.0) || !std::isfinite(sum)) return idx[0];
        double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng_) * sum;
        for (size_t i = 0; i < idx.size(); ++i) {
            r -= w[i];
            if (r <= 0.0) return idx[i];
        }
        return idx.back();
    }

private:
    void destroy() {
        tmpls_.reset();
        if (ctx_ != nullptr) {
            fusion_model_context_destroy(ctx_);
            ctx_ = nullptr;
        }
        if (model_ != nullptr) {
            fusion_model_destroy(model_);
            model_ = nullptr;
        }
        if (tok_model_ != nullptr) {
            fusion_model_destroy(tok_model_);
            tok_model_ = nullptr;
        }
        vocab_ = nullptr;
        vocab_size_ = 0;
        n_ctx_train_ = 0;
        next_pos_ = 0;
        logits_.clear();
    }

    void init_chat_templates() {
        tmpls_.reset();
        if (!has_chat_template()) return;
        const fusion_model_token bos = fusion_model_vocab_bos(vocab_);
        const fusion_model_token eos = fusion_model_vocab_eos(vocab_);
        const std::string bos_piece =
            bos != FUSION_MODEL_TOKEN_NULL ? fusion_common_token_to_piece(vocab_, bos, true) : "";
        const std::string eos_piece =
            eos != FUSION_MODEL_TOKEN_NULL ? fusion_common_token_to_piece(vocab_, eos, true) : "";
        try {
            tmpls_ = fusion_common_chat_templates_init(model_, "", bos_piece, eos_piece);
        } catch (const std::exception& e) {
            std::fprintf(stderr,
                         "warning: chat template init failed (%s); non-raw prompts will fail loudly (use --raw)\n",
                         e.what());
            tmpls_.reset();
        }
    }

    fusion_model* model_ = nullptr;
    fusion_model* tok_model_ = nullptr; // owns an overriding tokenizer vocab when set
    fusion_model_context* ctx_ = nullptr;
    const fusion_model_vocab* vocab_ = nullptr;
    fusion_common_chat_templates_ptr tmpls_;
    int vocab_size_ = 0;
    int32_t n_ctx_train_ = 0;
    int32_t next_pos_ = 0;
    std::vector<float> logits_;
    std::mt19937_64 rng_{0x9E3779B97F4A7C15ull};
};

} // namespace quant_chat_universal

#endif // QUANT_CHAT_HAS_UNIVERSAL
