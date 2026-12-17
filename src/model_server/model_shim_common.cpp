// FUSION-SERVER-COMMON: implementations for model_shim_common.h.
//
// Generation wiring (slice/server-generation): tokenize / detokenize /
// token_to_piece go through the fusion-common seam ops tables
// (src/common/fusion_core_seam_bindings.cpp over quant::Vocab), the
// batch helper now renders real token/pos/logits/seq arrays for decode,
// and fusion_common_init_from_params() loads real FTINY001 tiny models
// through the runtime in model_shim_runtime.cpp (loud failure by name
// for every other container). The bare-name filesystem/glob helpers are
// provided by fusion-common (src/common/fusion_common.cpp), linked by
// quant_model_server; the previous duplicate definitions lived here.

#include "model_shim_common.h"

#include "fusion/common/fusion_core_seam_bindings.h"
#include "model_shim_sampling.h"

#include <chrono>
#include <cmath>
#include <ctime>
#include <fstream>
#include <regex>

#if defined(_WIN32)
#    include <io.h>
#    include <windows.h>
#else
#    include <unistd.h>
#endif

void fusion_common_adapter_lora_deleter::operator()(fusion_model_adapter_lora * val) {
    delete val;
}

float fusion_common_lr_opt::get_lr(float e) const {
    if (decay_epochs <= 0) {
        return lr0;
    }
    float decay = std::max(0.0f, 1.0f - e / decay_epochs);
    return lr_min >= 0 ? lr_min + (lr0 - lr_min) * decay : lr0 * decay;
}

void fusion_common_lr_opt::init() {
    epoch = 0;
}

std::string fusion_common_params_sampling::print() const {
    return fusion_common_string_format(
        "sampling params: temp=%.3f top_k=%d top_p=%.3f min_p=%.3f penalty_repeat=%.3f penalty_last_n=%d seed=%u\n",
        (double) temp, top_k, (double) top_p, (double) min_p, (double) penalty_repeat, penalty_last_n, seed);
}

void fusion_common_init() {
    // SHIM: logger/verbosity defaults are already in place.
}

void fusion_common_params_print_info(const fusion_common_params & params, bool print_devices) {
    (void) print_devices;
    FUSION_LOG_INF("model loading: FTINY001 tiny runtime (path='%s')\n", params.model.path.c_str());
    FUSION_LOG_INF("hostnames=%zu port=%d n_parallel=%d n_ctx=%d\n", params.hostnames.size(), params.port,
                   params.n_parallel, params.n_ctx);
}

std::string fusion_common_params_get_system_info(const fusion_common_params & /*params*/) {
    return "";
}

std::string fusion_common_get_env(const std::string & name, const std::string & def) {
    const char * value = std::getenv(name.c_str());
    return value ? value : def;
}

void fusion_common_set_env(const std::string & name, const std::string & value) {
#if defined(_WIN32)
    if (value.empty()) {
        _putenv((name + "=").c_str());
    } else {
        _putenv((name + "=" + value).c_str());
    }
#else
    if (value.empty()) {
        unsetenv(name.c_str());
    } else {
        setenv(name.c_str(), value.c_str(), 1);
    }
#endif
}

// glob_match: provided by fusion-common (src/common/fusion_common.cpp).

// fs_validate_filename / fs_is_directory: provided by fusion-common.

// wstring_to_utf8: provided by fusion-common on every platform (the POSIX
// branch was completed in fusion_common.cpp); the previous portable fallback
// here became a duplicate symbol when both objects are linked together.

// fs_write_atomic: provided by fusion-common.

bool fusion_common_is_tty(FILE * file) {
#if defined(_WIN32)
    return file != nullptr && _isatty(_fileno(file)) != 0;
#else
    return file != nullptr && isatty(fileno(file)) != 0;
#endif
}

bool fusion_common_tty_can_use_colors() {
    return fusion_common_is_tty(stderr) || fusion_common_is_tty(stdout);
}

bool fusion_common_tty_enable_ansi() {
#if defined(_WIN32)
    // The terminal is assumed to accept ANSI escapes in this shim.
    return true;
#else
    return true;
#endif
}

// ---------------------------------------------------------------------------
// string utils
// ---------------------------------------------------------------------------

// OPT-L3-2: stack-buffer fast path — formatting (the log hot path) only
// heap-allocates when the result exceeds the on-stack buffer.
std::string fusion_common_string_format(const char * fmt, ...) {
    char buffer[4096];
    va_list ap;
    va_start(ap, fmt);
    int n = std::vsnprintf(buffer, sizeof(buffer), fmt, ap);
    va_end(ap);
    if (n < 0) {
        return "";
    }
    if ((size_t) n < sizeof(buffer)) {
        return std::string(buffer, (size_t) n);
    }
    std::vector<char> big((size_t) n + 1);
    va_start(ap, fmt);
    std::vsnprintf(big.data(), big.size(), fmt, ap);
    va_end(ap);
    return std::string(big.data(), (size_t) n);
}

std::string fusion_common_string_strip(const std::string & str) {
    const char * ws = " \t\r\n";
    size_t first = str.find_first_not_of(ws);
    if (first == std::string::npos) {
        return "";
    }
    size_t last = str.find_last_not_of(ws);
    return str.substr(first, last - first + 1);
}

std::string fusion_common_string_get_sortable_timestamp() {
    auto now = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm, &tt);
#else
    localtime_r(&tt, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d-%H-%M-%S", &tm);
    return buf;
}

std::string fusion_common_string_lcs(std::string_view a, std::string_view b) {
    if (a.empty() || b.empty()) {
        return "";
    }
    // longest common substring, DP over the shorter string's rows
    const std::string_view * lng = &a;
    const std::string_view * sht = &b;
    if (b.size() > a.size()) {
        lng = &b;
        sht = &a;
    }
    std::vector<int> prev(sht->size() + 1, 0), cur(sht->size() + 1, 0);
    size_t best_len = 0, best_end = 0;
    for (size_t i = 1; i <= lng->size(); i++) {
        cur[0] = 0;
        for (size_t j = 1; j <= sht->size(); j++) {
            if ((*lng)[i - 1] == (*sht)[j - 1]) {
                cur[j] = prev[j - 1] + 1;
                if ((size_t) cur[j] > best_len) {
                    best_len = (size_t) cur[j];
                    best_end = i;
                }
            } else {
                cur[j] = 0;
            }
        }
        std::swap(prev, cur);
    }
    if (best_len == 0 || best_end < best_len) {
        return "";
    }
    return std::string(lng->substr(best_end - best_len, best_len));
}

std::string fusion_common_string_join(const std::vector<std::string> & values, const std::string & separator) {
    std::string out;
    for (size_t i = 0; i < values.size(); i++) {
        if (i > 0) {
            out += separator;
        }
        out += values[i];
    }
    return out;
}

std::vector<std::string> fusion_common_string_split(const std::string & str, const std::string & delimiter) {
    std::vector<std::string> parts;
    if (delimiter.empty()) {
        parts.push_back(str);
        return parts;
    }
    size_t begin = 0;
    while (true) {
        size_t pos = str.find(delimiter, begin);
        if (pos == std::string::npos) {
            parts.push_back(str.substr(begin));
            break;
        }
        parts.push_back(str.substr(begin, pos - begin));
        begin = pos + delimiter.size();
    }
    return parts;
}

std::string fusion_common_string_repeat(const std::string & str, size_t n) {
    std::string out;
    out.reserve(str.size() * n);
    for (size_t i = 0; i < n; i++) {
        out += str;
    }
    return out;
}

void fusion_common_string_replace_all(std::string & s, const std::string & search, const std::string & replace) {
    if (search.empty()) {
        return;
    }
    size_t pos = 0;
    while ((pos = s.find(search, pos)) != std::string::npos) {
        s.replace(pos, search.size(), replace);
        pos += replace.size();
    }
}

std::string fusion_common_regex_escape(const std::string & s) {
    static const std::string special = R"(\.+*?()|[]{}^$)";
    std::string out;
    out.reserve(s.size() * 2);
    for (char c : s) {
        if (special.find(c) != std::string::npos) {
            out += '\\';
        }
        out += c;
    }
    return out;
}

// ---------------------------------------------------------------------------
// vocab utils (seam ops over quant::Vocab, src/common bindings)
// ---------------------------------------------------------------------------

namespace {

std::string seam_token_to_piece(const fusion_model_vocab * vocab, fusion_model_token token, bool special) {
    if (vocab == nullptr || token < 0 || token >= fusion_model_vocab_n_tokens(vocab)) {
        return "";
    }
    const fusion_vocab_ops * vops = fusion_core_seam_vocab_ops();
    if (vops == nullptr || vops->token_to_piece == nullptr) {
        return "";
    }
    const fusion_vocab * seam_vocab = fusion_model_vocab_seam(vocab);
    std::string piece(32, '\0');
    int64_t n = vops->token_to_piece(seam_vocab, token, piece.data(), (int32_t) piece.size(), 0, special);
    if (n < 0 || (size_t) n > piece.size()) {
        piece.resize(n < 0 ? (size_t) std::max<int64_t>(-n, 32) : (size_t) std::max<int64_t>(n, 32));
        n = vops->token_to_piece(seam_vocab, token, piece.data(), (int32_t) piece.size(), 0, special);
        if (n < 0) {
            return "";
        }
    }
    piece.resize((size_t) n);
    return piece;
}

const fusion_model_vocab * vocab_of_ctx(const fusion_model_context * ctx) {
    const fusion_model * model = ctx != nullptr ? fusion_model_get_model(ctx) : nullptr;
    return model != nullptr ? fusion_model_model_get_vocab(model) : nullptr;
}

}  // namespace

std::vector<fusion_model_token> fusion_common_tokenize(const fusion_model_context * ctx,
                                                       const std::string & text,
                                                       bool add_special,
                                                       bool parse_special) {
    return fusion_common_tokenize(vocab_of_ctx(ctx), text, add_special, parse_special);
}

std::vector<fusion_model_token> fusion_common_tokenize(const fusion_model_vocab * vocab,
                                                       const std::string & text,
                                                       bool add_special,
                                                       bool parse_special) {
    if (vocab == nullptr) {
        return {};
    }
    const fusion_vocab_ops * vops = fusion_core_seam_vocab_ops();
    if (vops == nullptr || vops->tokenize == nullptr) {
        return {};
    }
    const fusion_vocab * seam_vocab = fusion_model_vocab_seam(vocab);
    std::vector<fusion_model_token> tokens;
    tokens.resize(std::max<size_t>(text.size() + 16, 64));
    int32_t n = vops->tokenize(seam_vocab, text.data(), text.size(), tokens.data(), (int32_t) tokens.size(),
                               add_special, parse_special);
    if (n < 0) {
        tokens.resize((size_t) -n);
        n = vops->tokenize(seam_vocab, text.data(), text.size(), tokens.data(), (int32_t) tokens.size(), add_special,
                           parse_special);
        if (n < 0) {
            return {};
        }
    }
    tokens.resize((size_t) n);
    return tokens;
}

std::string fusion_common_token_to_piece(const fusion_model_context * ctx, fusion_model_token token, bool special) {
    return seam_token_to_piece(vocab_of_ctx(ctx), token, special);
}

std::string fusion_common_token_to_piece(const fusion_model_vocab * vocab, fusion_model_token token, bool special) {
    return seam_token_to_piece(vocab, token, special);
}

std::string fusion_common_detokenize(const fusion_model_context * ctx,
                                     const std::vector<fusion_model_token> & tokens,
                                     bool special) {
    return fusion_common_detokenize(vocab_of_ctx(ctx), tokens, special);
}

std::string fusion_common_detokenize(const fusion_model_vocab * vocab,
                                     const std::vector<fusion_model_token> & tokens,
                                     bool special) {
    std::string out;
    out.reserve(tokens.size() * 4);
    for (fusion_model_token token : tokens) {
        out += seam_token_to_piece(vocab, token, special);
    }
    return out;
}

void fusion_common_embd_normalize(const float * inp, float * out, int n, int embd_norm) {
    if (inp == nullptr || out == nullptr || n <= 0) {
        return;
    }
    if (embd_norm == 0) {
        float max_abs = 0.0f;
        for (int i = 0; i < n; i++) {
            max_abs = std::max(max_abs, std::abs(inp[i]));
        }
        if (max_abs == 0.0f) {
            max_abs = 1.0f;
        }
        for (int i = 0; i < n; i++) {
            out[i] = inp[i] / max_abs;
        }
        return;
    }
    if (embd_norm < 0) {
        for (int i = 0; i < n; i++) {
            out[i] = inp[i];
        }
        return;
    }
    const float p = (float) embd_norm;
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += std::pow(std::abs(inp[i]), p);
    }
    float denom = std::pow(sum, 1.0f / p);
    if (denom == 0.0f) {
        denom = 1.0f;
    }
    for (int i = 0; i < n; i++) {
        out[i] = inp[i] / denom;
    }
}

float fusion_common_embd_similarity_cos(const float * embd1, const float * embd2, int n) {
    float dot = 0.0f, n1 = 0.0f, n2 = 0.0f;
    for (int i = 0; i < n; i++) {
        dot += embd1[i] * embd2[i];
        n1 += embd1[i] * embd1[i];
        n2 += embd2[i] * embd2[i];
    }
    float denom = std::sqrt(n1 * n2);
    return denom == 0.0f ? 0.0f : dot / denom;
}

// ---------------------------------------------------------------------------
// decision / gguf info
// ---------------------------------------------------------------------------

fusion_common_decision_type fusion_common_get_decision_type(const fusion_model *) {
    // FTINY001 carries no decision head; general containers are not
    // loaded by this runtime yet, so the answer is always NONE here.
    return FUSION_COMMON_DECISION_TYPE_NONE;
}

fusion_common_gguf_info fusion_common_get_gguf_info(const std::string & fname) {
    fusion_common_gguf_info info;
    uint32_t n_ctx_train = 0;
    if (fusion_model_tiny_peek_info(fname.c_str(), &n_ctx_train, &info.architecture_wire, &info.has_chat_tmpl,
                                    &info.has_vision, &info.has_audio)) {
        info.n_ctx_train = n_ctx_train;
    } else {
        info.architecture_wire.clear();
        info.has_chat_tmpl = false;
        info.has_vision = false;
        info.has_audio = false;
    }
    return info;
}

// ---------------------------------------------------------------------------
// context memory helpers (over the tiny runtime sequence bookkeeping)
// ---------------------------------------------------------------------------

fusion_common_context_seq_rm_type fusion_common_context_can_seq_rm(fusion_model_context *) {
    // PROVEN BOUND (slice/runtime-blockers, item 6): the state
    // prerequisites for checkpointed speculative decoding now exist
    // and are proven bitwise on GGUF contexts (per-seq suffix rewind
    // via per-position snapshots; FSQ1 state_seq_get/set round trip —
    // tests/test_runtime_blockers.cpp). The remaining missing op is
    // the speculative engine itself: fusion-common declares
    // fusion_speculative_process/init/draft/accept/state DEFERRED-CORE
    // (include/fusion/common/fusion_speculative.h:7-11,
    // src/common/fusion_speculative.cpp:9-11) and the server shim's
    // fusion_common_speculative_process returns false
    // (model_shim_misc.cpp). Advertising PART/FULL here would make the
    // server create a speculative context (model_context.cpp resets
    // `spec` for any type != NO) whose every decode then throws
    // "failed to process speculative batch" — worse than the honest
    // NO, which warns "speculative decoding not supported by this
    // context" and runs non-speculatively. Revisit when the core
    // speculative engine lands; then GGUF contexts can return FULL.
    return FUSION_COMMON_CONTEXT_SEQ_RM_TYPE_NO;
}

void fusion_common_memory::init(fusion_model_context * ctx_tgt_, fusion_model_context * ctx_dft_) {
    ctx_tgt = ctx_tgt_;
    ctx_dft = ctx_dft_;
}

void fusion_common_memory::seq_rm(fusion_model_seq_id seq_id, fusion_model_pos p0, fusion_model_pos p1) const {
    if (ctx_tgt != nullptr) {
        fusion_model_memory_seq_rm(fusion_model_get_memory(ctx_tgt), seq_id, p0, p1);
    }
}

void fusion_common_memory::seq_add(fusion_model_seq_id seq_id,
                                   fusion_model_pos p0,
                                   fusion_model_pos p1,
                                   fusion_model_pos delta) const {
    if (ctx_tgt != nullptr) {
        fusion_model_memory_seq_add(fusion_model_get_memory(ctx_tgt), seq_id, p0, p1, delta);
    }
}

void fusion_common_memory::seq_cp(fusion_model_seq_id seq_id_src,
                                  fusion_model_seq_id seq_id_dst,
                                  fusion_model_pos p0,
                                  fusion_model_pos p1) const {
    if (ctx_tgt != nullptr) {
        fusion_model_memory_seq_cp(fusion_model_get_memory(ctx_tgt), seq_id_src, seq_id_dst, p0, p1);
    }
}

// ---------------------------------------------------------------------------
// batch helper
// ---------------------------------------------------------------------------

fusion_common_batch::fusion_common_batch(fusion_model_context * ctx_) : ctx(ctx_) {}

fusion_model_batch_ext * fusion_common_batch::get() {
    return get_sub_batch(0, size());
}

fusion_model_batch_ext * fusion_common_batch::get_sub_batch(int32_t off, int32_t n) {
    if (!batch) {
        batch.reset(new fusion_model_batch_ext());
    }
    // OPT-SRVGEN-2: render the sub-batch window into the owned ext arrays
    // once per decode; the runtime then reads plain C arrays from them.
    off = std::max(0, std::min(off, size()));
    const int32_t count = std::max(0, std::min(n, size() - off));
    batch->token_store.resize(static_cast<size_t>(count));
    batch->pos_store.resize(static_cast<size_t>(count));
    batch->logits_store.resize(static_cast<size_t>(count));
    batch->n_seq_id_store.resize(static_cast<size_t>(count));
    batch->attn_scope_store.assign(static_cast<size_t>(count), 0);
    batch->pool_span_store.assign(static_cast<size_t>(count), 0);
    batch->seq_id_flat_store.clear();
    batch->seq_id_ptr_store.clear();
    size_t total_seq_ids = 0;
    for (int32_t i = 0; i < count; ++i) {
        total_seq_ids += 1 + tokens[static_cast<size_t>(off + i)].seq_ids_extra.size();
    }
    batch->seq_id_flat_store.reserve(total_seq_ids);
    batch->seq_id_ptr_store.reserve(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        const token & t = tokens[static_cast<size_t>(off + i)];
        batch->token_store[static_cast<size_t>(i)] = t.id;
        batch->pos_store[static_cast<size_t>(i)] = t.pos[0];
        batch->logits_store[static_cast<size_t>(i)] = t.output ? 1 : 0;
        const int32_t n_seq = 1 + static_cast<int32_t>(t.seq_ids_extra.size());
        batch->n_seq_id_store[static_cast<size_t>(i)] = n_seq;
        batch->seq_id_ptr_store.push_back(batch->seq_id_flat_store.data() + batch->seq_id_flat_store.size());
        batch->seq_id_flat_store.push_back(t.seq_id);
        for (auto extra : t.seq_ids_extra) {
            batch->seq_id_flat_store.push_back(extra);
        }
    }
    // Pointers are taken only after all stores reach final size, so a
    // reallocation during the loop above cannot strand them.
    batch->n_tokens = count;
    batch->token = batch->token_store.data();
    batch->pos = batch->pos_store.data();
    batch->logits = batch->logits_store.data();
    batch->n_seq_id = batch->n_seq_id_store.data();
    batch->seq_id = batch->seq_id_ptr_store.data();
    batch->embd_store.clear();
    {
        // Embedding-input rendering: per-position embd rows (n_embd
        // each) for tokens carrying fusion_model_embd rows (add_embd /
        // set_embd / add_embd_row; embd_row selects a row inside
        // token.embd.data). Homogeneous embd batches (every position
        // supplies an embd row; id==FUSION_MODEL_TOKEN_NULL allowed)
        // render batch->embd; token batches leave it null (gathered
        // rendering happens in the runtime from tok_embd).
        bool all_embd = count > 0;
        for (int32_t i = 0; i < count; ++i) {
            const token & t = tokens[static_cast<size_t>(off + i)];
            if (t.embd.data == nullptr || t.embd.n_embd == 0) {
                all_embd = false;
                break;
            }
        }
        if (all_embd) {
            for (int32_t i = 0; i < count; ++i) {
                const token & t = tokens[static_cast<size_t>(off + i)];
                const size_t n_embd = t.embd.n_embd;
                const size_t row = t.embd_row >= 0 ? static_cast<size_t>(t.embd_row) : 0;
                if (t.embd.n_rows == 0 || row < t.embd.n_rows) {
                    const float * src = t.embd.data + row * n_embd;
                    batch->embd_store.insert(batch->embd_store.end(), src, src + n_embd);
                } else {
                    batch->embd_store.insert(batch->embd_store.end(), n_embd, 0.0f);
                }
            }
            batch->embd = batch->embd_store.data();
        } else {
            batch->embd = nullptr;
        }
    }
    for (int32_t i = 0; i < count; ++i) {
        const token & t = tokens[static_cast<size_t>(off + i)];
        batch->attn_scope_store[static_cast<size_t>(i)] = t.attn_scope;
        batch->pool_span_store[static_cast<size_t>(i)] = t.span;
    }
    return batch.get();
}

void fusion_common_batch::clear() {
    tokens.clear();
}

int32_t fusion_common_batch::add(fusion_model_token id, fusion_model_pos pos, fusion_model_seq_id seq_id, bool output) {
    token t;
    t.id = id;
    t.pos = {};
    t.pos[0] = pos;
    t.seq_id = seq_id;
    t.output = output;
    tokens.push_back(std::move(t));
    return (int32_t) tokens.size() - 1;
}

int32_t fusion_common_batch::add(fusion_model_token id,
                                 fusion_model_pos pos,
                                 const std::vector<fusion_model_seq_id> & seq_ids,
                                 bool output) {
    int32_t idx = add(id, pos, seq_ids.empty() ? -1 : seq_ids[0], output);
    if (seq_ids.size() > 1) {
        tokens[idx].seq_ids_extra.assign(seq_ids.begin() + 1, seq_ids.end());
    }
    return idx;
}

bool fusion_common_batch::add_seq(int32_t idx, fusion_model_seq_id seq_id) {
    if (idx < 0 || idx >= (int32_t) tokens.size() || seq_id < 0) {
        return false;
    }
    tokens[idx].seq_ids_extra.push_back(seq_id);
    return true;
}

bool fusion_common_batch::set_output(int32_t idx, bool value) {
    if (idx < 0 || idx >= (int32_t) tokens.size()) {
        return false;
    }
    tokens[idx].output = value;
    return true;
}

bool fusion_common_batch::set_embd(int32_t idx, fusion_model_embd embd) {
    if (idx < 0 || idx >= (int32_t) tokens.size() || tokens[idx].embd.data != nullptr) {
        return false;
    }
    tokens[idx].embd = embd;
    return true;
}

bool fusion_common_batch::set_embd_state(int32_t idx, fusion_model_embd state) {
    if (idx < 0 || idx >= (int32_t) tokens.size() || tokens[idx].state.data != nullptr) {
        return false;
    }
    tokens[idx].state = state;
    return true;
}

bool fusion_common_batch::set_embd_state_row(int32_t idx, int32_t row) {
    if (idx < 0 || idx >= (int32_t) tokens.size()) {
        return false;
    }
    tokens[idx].state_row = row;
    return true;
}

int32_t fusion_common_batch::add_embd(fusion_model_embd embd,
                                      const fusion_model_pos * pos,
                                      fusion_model_seq_id seq_id,
                                      bool output) {
    token t;
    t.id = FUSION_MODEL_TOKEN_NULL;
    t.embd = embd;
    if (pos != nullptr) {
        for (int32_t i = 0; i < n_pos && i < FUSION_TENSOR_MROPE_SECTIONS; i++) {
            t.pos[i] = pos[i];
        }
    }
    t.seq_id = seq_id;
    t.output = output;
    tokens.push_back(std::move(t));
    return (int32_t) tokens.size() - 1;
}

int32_t
fusion_common_batch::add_embd_row(int32_t row, const fusion_model_pos * pos, fusion_model_seq_id seq_id, bool output) {
    fusion_model_embd embd;
    embd.data = nullptr;
    int32_t idx = add_embd(embd, pos, seq_id, output);
    tokens[idx].embd_row = row;
    return idx;
}

fusion_common_batch
fusion_common_batch_get_one(fusion_model_context * ctx, const fusion_model_token * tokens_, int32_t n_tokens) {
    fusion_common_batch batch(ctx);
    for (int32_t i = 0; i < n_tokens; i++) {
        batch.add(tokens_[i], i, 0, i == n_tokens - 1);
    }
    return batch;
}

fusion_common_batch fusion_common_batch_get_one(fusion_model_context * ctx, const fusion_model_tokens & tokens_) {
    return fusion_common_batch_get_one(ctx, tokens_.data(), (int32_t) tokens_.size());
}

// ---------------------------------------------------------------------------
// init result (owns the loaded tiny model/context; lazily created samplers)
// ---------------------------------------------------------------------------

struct fusion_common_init_result::impl {
    fusion_common_params_sampling sampling;
    std::map<fusion_model_seq_id, fusion_common_sampler_ptr> samplers;
    std::vector<fusion_model_adapter_lora_ptr> lora;
    fusion_model * model_owned = nullptr;
    fusion_model_context * context_owned = nullptr;
    explicit impl(fusion_common_params & params) : sampling(params.sampling) {}
    ~impl() {
        fusion_model_context_destroy(context_owned);
        fusion_model_destroy(model_owned);
    }
};

fusion_common_init_result::fusion_common_init_result(fusion_common_params & params, bool) :
    pimpl(std::make_unique<impl>(params)) {}

fusion_common_init_result::~fusion_common_init_result() = default;

fusion_model * fusion_common_init_result::model() {
    return pimpl ? pimpl->model_owned : nullptr;
}

fusion_model_context * fusion_common_init_result::context() {
    return pimpl ? pimpl->context_owned : nullptr;
}

void fusion_common_init_result::adopt(fusion_model * model, fusion_model_context * ctx) {
    if (pimpl != nullptr) {
        pimpl->model_owned = model;
        pimpl->context_owned = ctx;
    }
}

fusion_common_sampler * fusion_common_init_result::sampler(fusion_model_seq_id seq_id) {
    auto it = pimpl->samplers.find(seq_id);
    if (it == pimpl->samplers.end()) {
        auto created = fusion_common_sampler_init(pimpl->model_owned, pimpl->sampling);
        fusion_common_sampler_ptr ptr(created);
        it = pimpl->samplers.emplace(seq_id, std::move(ptr)).first;
    }
    return it->second.get();
}

void fusion_common_init_result::reset_samplers() {
    for (auto & [id, ptr] : pimpl->samplers) {
        (void) id;
        fusion_common_sampler_reset(ptr.get());
    }
}

std::vector<fusion_model_adapter_lora_ptr> & fusion_common_init_result::lora() {
    return pimpl->lora;
}

fusion_common_init_result_ptr fusion_common_init_from_params(fusion_common_params & params, bool model_only) {
    auto result = std::make_unique<fusion_common_init_result>(params, model_only);
    if (params.model.path.empty()) {
        return result;  // router listing without a model selected: nulls are the contract
    }
    std::string error;
    fusion_model * model = fusion_model_load_tiny(params.model.path.c_str(), &error);
    if (model == nullptr) {
        FUSION_LOG_ERR("fusion_common_init_from_params: failed to load model '%s': %s\n", params.model.path.c_str(),
                       error.c_str());
        return result;
    }
    result->adopt(model, nullptr);
    if (!model_only) {
        const uint32_t n_ctx_train = static_cast<uint32_t>(std::max(1, fusion_model_model_n_ctx_train(model)));
        const uint32_t n_ctx_total = params.n_ctx > 0 ? static_cast<uint32_t>(params.n_ctx) : n_ctx_train;
        const uint32_t n_parallel = params.n_parallel > 0 ? static_cast<uint32_t>(params.n_parallel) : 1;
        const uint32_t n_ctx_seq = params.kv_unified ? n_ctx_total : std::max<uint32_t>(1, n_ctx_total / n_parallel);
        fusion_model_context * ctx = fusion_model_create_context(
            model, n_ctx_total, n_ctx_seq, params.n_batch > 0 ? static_cast<uint32_t>(params.n_batch) : 1,
            params.n_ubatch > 0 ? static_cast<uint32_t>(params.n_ubatch) : 1);
        result->adopt(model, ctx);
        if (ctx == nullptr) {
            FUSION_LOG_ERR("fusion_common_init_from_params: failed to create context for model '%s'\n",
                           params.model.path.c_str());
            return result;
        }
    }
    if (params.fusion_server_load_progress_callback != nullptr) {
        params.fusion_server_load_progress_callback(1.0f, params.load_progress_callback_user_data);
    }
    FUSION_LOG_INF("fusion_common_init_from_params: loaded model '%s' (n_vocab=%d n_embd=%d n_ctx_train=%u)\n",
                   params.model.path.c_str(), fusion_model_vocab_n_tokens(fusion_model_model_get_vocab(model)),
                   fusion_model_model_n_embd(model), fusion_model_model_n_ctx_train(model));
    return result;
}

void fusion_common_set_adapter_lora(fusion_model_context * ctx, std::vector<fusion_common_adapter_lora_info> & lora) {
    // LoRA adapters: per-context patched weight copies implementing
    // W' = W + scale * B@A (GGUF `<target>.lora_a`/`.lora_b`; minimal
    // F32 safetensors adapters); applies to GGUF recorded mul_mat
    // weight targets. Clears per-seq KV + recurrent state + snapshots
    // on any adapter change. Unsupported adapters fail loudly by name.
    if (lora.empty() && !fusion_model_context_has_lora_patched(ctx)) {
        // No adapters requested and none applied: silent no-op. (The
        // server re-asserts the slot's list before every batch; an
        // empty list must not spuriously fail/log on runtimes without
        // LoRA, nor clear state. Clearing previously applied GGUF
        // adapters goes through fusion_model_set_lora_adapters below.)
        return;
    }
    std::vector<fusion_model_adapter_lora> adapters;
    adapters.reserve(lora.size());
    for (const auto & info : lora) {
        fusion_model_adapter_lora a;
        a.path = info.path;
        a.scale = info.scale;
        adapters.push_back(std::move(a));
    }
    if (ctx == nullptr) {
        if (!adapters.empty())
            FUSION_LOG_WRN("fusion_common_set_adapter_lora: null context; %zu adapter(s) ignored\n", adapters.size());
        return;
    }
    std::string err;
    if (!fusion_model_set_lora_adapters(ctx, adapters, &err)) {
        FUSION_LOG_ERR("fusion_common_set_adapter_lora: %s\n", err.c_str());
    }
}

// ---------------------------------------------------------------------------
// prompt checkpoints
// ---------------------------------------------------------------------------

size_t fusion_common_prompt_checkpoint::size() const {
    return data_tgt.size() + data_dft.size() + data_spec.size();
}

bool fusion_common_prompt_checkpoint::empty() const {
    return data_tgt.empty() && data_dft.empty() && data_spec.empty();
}

void fusion_common_prompt_checkpoint::clear() {
    n_tokens = 0;
    id_task = -1;
    pos_min = 0;
    pos_max = 0;
    data_tgt.clear();
    data_dft.clear();
    data_spec.clear();
}

void fusion_common_prompt_checkpoint::update_pos(int64_t n_tokens_,
                                                 fusion_model_pos pos_min_,
                                                 fusion_model_pos pos_max_) {
    n_tokens = n_tokens_;
    pos_min = pos_min_;
    pos_max = pos_max_;
}

void fusion_common_prompt_checkpoint::update_tgt(fusion_model_context * ctx,
                                                 fusion_model_seq_id seq_id,
                                                 fusion_model_state_seq_flags flags) {
    if (ctx == nullptr) {
        data_tgt.clear();
        return;
    }
    data_tgt.resize(fusion_model_state_seq_get_size_ext(ctx, seq_id, flags));
    if (!data_tgt.empty()) {
        fusion_model_state_seq_get_data_ext(ctx, data_tgt.data(), data_tgt.size(), seq_id, flags);
    }
}

void fusion_common_prompt_checkpoint::update_dft(fusion_model_context * ctx,
                                                 fusion_model_seq_id seq_id,
                                                 fusion_model_state_seq_flags flags) {
    if (ctx == nullptr) {
        data_dft.clear();
        return;
    }
    data_dft.resize(fusion_model_state_seq_get_size_ext(ctx, seq_id, flags));
    if (!data_dft.empty()) {
        fusion_model_state_seq_get_data_ext(ctx, data_dft.data(), data_dft.size(), seq_id, flags);
    }
}

// Checkpoint loads (union of slice/runtime-blockers and server-tests;
// both test sites in test_runtime_blockers pin this contract): install
// the captured FSQ1 state blob through fusion_model_state_seq_set_data_ext.
// update_* above capture via state_seq_get_size/get_data, so a GGUF
// checkpoint round-trips bitwise. Empty-blob semantics are
// flag-dependent: with FUSION_MODEL_STATE_SEQ_FLAGS_NONE an empty blob
// is a no-op success (tiny/stateless runtime captured nothing), while
// PARTIAL_ONLY asks for partial state that an empty blob does not
// contain and fails. A null target context with a non-empty blob
// fails; a null draft context loads trivially (no draft state to
// restore), matching the server call sites. Non-empty blobs must be
// consumed fully by the restore; garbage fails cleanly.
bool fusion_common_prompt_checkpoint::load_tgt(fusion_model_context * ctx,
                                               fusion_model_seq_id seq_id,
                                               fusion_model_state_seq_flags flags) const {
    if (data_tgt.empty()) {
        return flags == FUSION_MODEL_STATE_SEQ_FLAGS_NONE;
    }
    if (ctx == nullptr) {
        return false;
    }
    return fusion_model_state_seq_set_data_ext(ctx, data_tgt.data(), data_tgt.size(), seq_id, flags) == data_tgt.size();
}

bool fusion_common_prompt_checkpoint::load_dft(fusion_model_context * ctx,
                                               fusion_model_seq_id seq_id,
                                               fusion_model_state_seq_flags flags) const {
    if (ctx == nullptr) {
        return true;
    }
    if (data_dft.empty()) {
        return flags == FUSION_MODEL_STATE_SEQ_FLAGS_NONE;
    }
    return fusion_model_state_seq_set_data_ext(ctx, data_dft.data(), data_dft.size(), seq_id, flags) == data_dft.size();
}

void fusion_common_prompt_checkpoint::clear_tgt() {
    data_tgt.clear();
}

void fusion_common_prompt_checkpoint::clear_dft() {
    data_dft.clear();
}
