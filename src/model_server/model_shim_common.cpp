// FUSION-SERVER-SHIM (L3 debt): implementations for model_shim_common.h.
// String utilities and embedding math are real; tokenize/detokenize/init are
// stubs (no model runtime in this slice).

#include "model_shim_common.h"
#include "model_shim_sampling.h"

#include <chrono>
#include <cmath>
#include <ctime>
#include <fstream>
#include <regex>

#if defined(_WIN32)
#    include <windows.h>
#    include <io.h>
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
        (double) temp, top_k, (double) top_p, (double) min_p, (double) penalty_repeat,
        penalty_last_n, seed);
}

void fusion_common_init() {
    // SHIM: logger/verbosity defaults are already in place.
}

void fusion_common_params_print_info(const fusion_common_params & params, bool print_devices) {
    (void) print_devices;
    FUSION_LOG_INF("%s", "fusion_common shim: model loading is not available in this build\n");
    FUSION_LOG_INF("hostnames=%zu port=%d n_parallel=%d n_ctx=%d\n",
                   params.hostnames.size(), params.port, params.n_parallel, params.n_ctx);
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

namespace {
bool glob_segment_match(const std::string & pattern, const std::string & str) {
    // single-segment match: '*' any run (within the segment), '?' one char
    size_t p = 0, s = 0, star_p = std::string::npos, star_s = 0;
    while (s < str.size()) {
        if (p < pattern.size() && (pattern[p] == '?' || pattern[p] == str[s])) {
            p++;
            s++;
        } else if (p < pattern.size() && pattern[p] == '*') {
            star_p = p++;
            star_s = s;
        } else if (star_p != std::string::npos) {
            p = star_p + 1;
            s = ++star_s;
        } else {
            return false;
        }
    }
    while (p < pattern.size() && pattern[p] == '*') {
        p++;
    }
    return p == pattern.size();
}

bool glob_parts_match(const std::vector<std::string> & pparts, size_t pi, const std::vector<std::string> & sparts, size_t si) {
    while (pi < pparts.size()) {
        if (pparts[pi] == "**") {
            // '**' matches zero or more whole segments
            for (size_t skip = si; skip <= sparts.size(); skip++) {
                if (glob_parts_match(pparts, pi + 1, sparts, skip)) {
                    return true;
                }
            }
            return false;
        }
        if (si >= sparts.size() || !glob_segment_match(pparts[pi], sparts[si])) {
            return false;
        }
        pi++;
        si++;
    }
    return si == sparts.size();
}
} // namespace

bool glob_match(const std::string & pattern, const std::string & str) {
    auto pparts = fusion_common_string_split<std::string>(pattern, '/');
    auto sparts = fusion_common_string_split<std::string>(str, '/');
    return glob_parts_match(pparts, 0, sparts, 0);
}

bool fs_validate_filename(const std::string & filename, bool allow_subdirs) {
    if (filename.empty()) {
        return false;
    }
    // reject absolute paths and parent-directory traversal in all cases
    std::filesystem::path path(filename);
    if (path.is_absolute() || path.has_root_name() || path.has_root_directory()) {
        return false;
    }
    for (const auto & part : path) {
        if (part == "..") {
            return false;
        }
    }
    if (!allow_subdirs) {
        auto separators = filename.find_first_of("/\\");
        if (separators != std::string::npos) {
            return false;
        }
        if (filename.find(':') != std::string::npos) {
            return false;
        }
    }
    return true;
}

bool fs_is_directory(const std::string & path) {
    std::error_code ec;
    return std::filesystem::is_directory(path, ec);
}

std::string wstring_to_utf8(const std::wstring & str) {
#if defined(_WIN32)
    if (str.empty()) {
        return "";
    }
    int size = WideCharToMultiByte(CP_UTF8, 0, str.c_str(), (int) str.size(), nullptr, 0, nullptr, nullptr);
    if (size <= 0) {
        return "";
    }
    std::string out((size_t) size, '\0');
    WideCharToMultiByte(CP_UTF8, 0, str.c_str(), (int) str.size(), out.data(), size, nullptr, nullptr);
    return out;
#else
    std::string out;
    for (wchar_t wc : str) {
        if (wc < 0x80) {
            out += (char) wc;
        } else if (wc < 0x800) {
            out += (char) (0xC0 | (wc >> 6));
            out += (char) (0x80 | (wc & 0x3F));
        } else {
            out += (char) (0xE0 | (wc >> 12));
            out += (char) (0x80 | ((wc >> 6) & 0x3F));
            out += (char) (0x80 | (wc & 0x3F));
        }
    }
    return out;
#endif
}

void fs_write_atomic(const std::filesystem::path & path, const std::string & data) {
    std::filesystem::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("fs_write_atomic: cannot open temporary file: " + tmp.string());
        }
        out << data;
        if (!out) {
            throw std::runtime_error("fs_write_atomic: failed to write temporary file: " + tmp.string());
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        throw std::runtime_error("fs_write_atomic: cannot rename temporary file to: " + path.string());
    }
}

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
// vocab utils (stubs)
// ---------------------------------------------------------------------------

std::vector<fusion_model_token> fusion_common_tokenize(const fusion_model_context *, const std::string &, bool, bool) {
    return {};
}

std::vector<fusion_model_token> fusion_common_tokenize(const fusion_model_vocab *, const std::string &, bool, bool) {
    return {};
}

std::string fusion_common_token_to_piece(const fusion_model_context *, fusion_model_token, bool) {
    return "";
}

std::string fusion_common_token_to_piece(const fusion_model_vocab *, fusion_model_token, bool) {
    return "";
}

std::string fusion_common_detokenize(const fusion_model_context *, const std::vector<fusion_model_token> &, bool) {
    return "";
}

std::string fusion_common_detokenize(const fusion_model_vocab *, const std::vector<fusion_model_token> &, bool) {
    return "";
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
// decision / gguf info (stubs)
// ---------------------------------------------------------------------------

fusion_common_decision_type fusion_common_get_decision_type(const fusion_model *) {
    return FUSION_COMMON_DECISION_TYPE_NONE;
}

fusion_common_gguf_info fusion_common_get_gguf_info(const std::string &) {
    return {};
}

// ---------------------------------------------------------------------------
// context memory helpers (stubs over the runtime stubs)
// ---------------------------------------------------------------------------

fusion_common_context_seq_rm_type fusion_common_context_can_seq_rm(fusion_model_context *) {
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

void fusion_common_memory::seq_add(fusion_model_seq_id seq_id, fusion_model_pos p0, fusion_model_pos p1, fusion_model_pos delta) const {
    if (ctx_tgt != nullptr) {
        fusion_model_memory_seq_add(fusion_model_get_memory(ctx_tgt), seq_id, p0, p1, delta);
    }
}

void fusion_common_memory::seq_cp(fusion_model_seq_id, fusion_model_seq_id, fusion_model_pos, fusion_model_pos) const {
    // SHIM: sequence copy is a no-op without a runtime.
}

// ---------------------------------------------------------------------------
// batch helper
// ---------------------------------------------------------------------------

fusion_common_batch::fusion_common_batch(fusion_model_context *) {}

fusion_model_batch_ext * fusion_common_batch::get() {
    return get_sub_batch(0, size());
}

fusion_model_batch_ext * fusion_common_batch::get_sub_batch(int32_t off, int32_t n) {
    if (!batch) {
        batch.reset(new fusion_model_batch_ext());
    }
    batch->n_tokens = std::max(0, std::min(n, size() - off));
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

int32_t fusion_common_batch::add(fusion_model_token id, fusion_model_pos pos, const std::vector<fusion_model_seq_id> & seq_ids, bool output) {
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

int32_t fusion_common_batch::add_embd(fusion_model_embd embd, const fusion_model_pos * pos, fusion_model_seq_id seq_id, bool output) {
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

int32_t fusion_common_batch::add_embd_row(int32_t row, const fusion_model_pos * pos, fusion_model_seq_id seq_id, bool output) {
    fusion_model_embd embd;
    embd.data = nullptr;
    int32_t idx = add_embd(embd, pos, seq_id, output);
    tokens[idx].embd_row = row;
    return idx;
}

fusion_common_batch fusion_common_batch_get_one(fusion_model_context * ctx, const fusion_model_token * tokens_, int32_t n_tokens) {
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
// init result (stub: null model/context, lazily created stub samplers)
// ---------------------------------------------------------------------------

struct fusion_common_init_result::impl {
    fusion_common_params_sampling sampling;
    std::map<fusion_model_seq_id, fusion_common_sampler_ptr> samplers;
    std::vector<fusion_model_adapter_lora_ptr> lora;
    explicit impl(fusion_common_params & params) : sampling(params.sampling) {}
};

fusion_common_init_result::fusion_common_init_result(fusion_common_params & params, bool)
    : pimpl(std::make_unique<impl>(params)) {}

fusion_common_init_result::~fusion_common_init_result() = default;

fusion_model * fusion_common_init_result::model() {
    return nullptr;
}

fusion_model_context * fusion_common_init_result::context() {
    return nullptr;
}

fusion_common_sampler * fusion_common_init_result::sampler(fusion_model_seq_id seq_id) {
    auto it = pimpl->samplers.find(seq_id);
    if (it == pimpl->samplers.end()) {
        auto created = fusion_common_sampler_init(nullptr, pimpl->sampling);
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
    FUSION_LOG_WRN("%s", "fusion_common shim: model loading is not implemented in this slice\n");
    return std::make_unique<fusion_common_init_result>(params, model_only);
}

void fusion_common_set_adapter_lora(fusion_model_context *, std::vector<fusion_common_adapter_lora_info> &) {}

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

void fusion_common_prompt_checkpoint::update_pos(int64_t n_tokens_, fusion_model_pos pos_min_, fusion_model_pos pos_max_) {
    n_tokens = n_tokens_;
    pos_min = pos_min_;
    pos_max = pos_max_;
}

void fusion_common_prompt_checkpoint::update_tgt(fusion_model_context * ctx, fusion_model_seq_id seq_id, fusion_model_state_seq_flags flags) {
    if (ctx == nullptr) {
        data_tgt.clear();
        return;
    }
    data_tgt.resize(fusion_model_state_seq_get_size_ext(ctx, seq_id, flags));
    if (!data_tgt.empty()) {
        fusion_model_state_seq_get_data_ext(ctx, data_tgt.data(), data_tgt.size(), seq_id, flags);
    }
}

void fusion_common_prompt_checkpoint::update_dft(fusion_model_context * ctx, fusion_model_seq_id seq_id, fusion_model_state_seq_flags flags) {
    if (ctx == nullptr) {
        data_dft.clear();
        return;
    }
    data_dft.resize(fusion_model_state_seq_get_size_ext(ctx, seq_id, flags));
    if (!data_dft.empty()) {
        fusion_model_state_seq_get_data_ext(ctx, data_dft.data(), data_dft.size(), seq_id, flags);
    }
}

bool fusion_common_prompt_checkpoint::load_tgt(fusion_model_context *, fusion_model_seq_id, fusion_model_state_seq_flags) const {
    return false;
}

bool fusion_common_prompt_checkpoint::load_dft(fusion_model_context *, fusion_model_seq_id, fusion_model_state_seq_flags) const {
    return false;
}

void fusion_common_prompt_checkpoint::clear_tgt() {
    data_tgt.clear();
}

void fusion_common_prompt_checkpoint::clear_dft() {
    data_dft.clear();
}
