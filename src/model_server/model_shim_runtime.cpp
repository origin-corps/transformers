// FUSION-SERVER-RUNTIME: real tiny-model runtime behind model_shim_runtime.h.
//
// Loading parses the FTINY001 test container, builds a quant::Vocab from
// its token table, and records one tiny graph per context:
//   x = tok_embd[token]; y = mul_mat(out_w, x);
//   z = rms_norm(y, eps); logits = scale(silu(z), scale)
// The graph is executed by quant::FusionExecutor (src/model/arch_executor.cpp)
// for every output token of a decode batch (OPT-SRVGEN-1/2: the graph and
// executor are recorded once per context and reused; non-output prompt
// positions never touch the executor). Executor logits are stored per
// batch position and pushed into the seam context with
// fusion_context_set_logits() so the seam sampler in
// src/common/fusion_core_seam_bindings.cpp serves them read-only.
//
// Failure policy: unsupported containers, embedding-input batches and
// executor op gaps fail loudly by name (stderr + negative return / null
// result with an error string). Nothing in this file fabricates logits.

#include "model_shim_runtime.h"

#include "context/fusion_context.h"
#include "fusion/common/fusion_core_seam_bindings.h"
#include "quant/vocab.h"

#ifdef FUSION_SERVER_HAS_EXECUTOR
#    include "quant/arch_executor.h"
#    include "quant/arch_graph.h"
#    include "quant/arch_model.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

int64_t fusion_tensor_time_us() {
    using namespace std::chrono;
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

int64_t fusion_tensor_time_ms() {
    return fusion_tensor_time_us() / 1000;
}

size_t fusion_tensor_backend_dev_count() {
    return 0;
}

fusion_tensor_backend_dev_t fusion_tensor_backend_dev_get(size_t) {
    return nullptr;
}

const char * fusion_tensor_backend_dev_name(fusion_tensor_backend_dev_t) {
    return "";
}

void fusion_model_batch_ext_deleter::operator()(fusion_model_batch_ext * val) {
    delete val;
}

void fusion_model_backend_init() {}
void fusion_model_backend_free() {}
void fusion_model_numa_init(fusion_tensor_numa_strategy) {}
size_t fusion_model_max_devices() {
    return 1;
}

// ---------------------------------------------------------------------------
// tiny model / context objects
// ---------------------------------------------------------------------------

struct fusion_model_vocab {
    quant::Vocab vocab;
};

struct fusion_model {
    std::string path;
    uint64_t file_size = 0;
    uint32_t n_ctx_train = 0;
    int32_t n_embd = 0;
    float norm_eps = 1e-5f;
    float logits_scale = 2.0f;
    fusion_model_vocab * vocab_obj = nullptr; // owned
    std::vector<float> tok_embd;              // [n_vocab][n_embd]
    std::vector<float> out_w;                 // [n_vocab][n_embd]

    ~fusion_model() { delete vocab_obj; }
    int32_t n_vocab() const { return vocab_obj ? static_cast<int32_t>(vocab_obj->vocab.n_tokens()) : 0; }
};

struct fusion_model_memory {
    fusion_model_context * ctx = nullptr;
};

#ifdef FUSION_SERVER_HAS_EXECUTOR
namespace {

// Arch tag is inert for graph recording (the recorded ops are generic);
// Clip (value 0) is used as the dummy tag so this stub does not claim a
// real architecture identity for the tiny test graph.
struct TinyArchStub : quant::FusionArchModelBase {
    TinyArchStub() : quant::FusionArchModelBase(quant::QuantArch::Clip) {}
    void load_arch_hparams(quant::FusionArchLoader &) override {}
    void load_arch_tensors(quant::FusionArchLoader &) override {}
    std::unique_ptr<quant::FusionArchGraphContext> build_arch_graph(
        quant::FusionUbatch, quant::FusionArchCparams) const override {
        return nullptr; // the tiny graph is recorded directly by the runtime
    }
};

} // namespace
#endif

struct fusion_model_context {
    fusion_model * model = nullptr;
    uint32_t n_ctx_total = 0;
    uint32_t n_ctx_seq = 0;
    uint32_t n_batch = 0;
    uint32_t n_ubatch = 0;

    fusion_context * seam = nullptr; // owned, created/destroyed with the context
    std::unique_ptr<fusion_model_memory> memory_obj;

    // Logits of the most recent decode, keyed by batch position. Positions
    // without the output flag have no entry (OPT-SRVGEN-2).
    std::map<int32_t, std::vector<float>> logits_by_pos;
    std::vector<int32_t> output_positions;
    std::vector<fusion_model_token> last_batch_tokens;
    std::map<int32_t, fusion_model_sampler *> seq_samplers;
    std::map<int32_t, fusion_model_token> sampled_by_pos;
    // Per-sequence position ranges observed in decoded batches; the tiny
    // runtime is stateless, these exist so seq rm/add/cp and pos queries
    // are real bookkeeping instead of constant answers.
    std::map<fusion_model_seq_id, std::pair<int32_t, int32_t>> seq_range; // seq -> {min,max}
    std::map<fusion_model_seq_id, fusion_model_token> seq_last_token;

    double t_eval_ms = 0.0;
    int32_t n_eval = 0;

#ifdef FUSION_SERVER_HAS_EXECUTOR
    // OPT-SRVGEN-1: recorded once, reused for every decode of this context.
    std::unique_ptr<TinyArchStub> stub_model;
    std::unique_ptr<quant::FusionArchGraphContext> graph;
    quant::FusionExecutor executor;
    bool executor_failed = false;
#endif

    ~fusion_model_context() {
        if (seam != nullptr) {
            fusion_context_destroy(seam);
        }
    }
};

namespace {

bool read_exact(std::ifstream & in, void * dst, size_t n) {
    return static_cast<bool>(in.read(static_cast<char *>(dst), static_cast<std::streamsize>(n)));
}

uint32_t load_u32_le(const unsigned char * p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

int64_t now_us() {
    return fusion_tensor_time_us();
}

} // namespace

fusion_model * fusion_model_load_tiny(const char * path, std::string * error) {
    auto fail = [&](const std::string & msg) -> fusion_model * {
        if (error != nullptr) {
            *error = msg;
        }
        std::fprintf(stderr, "fusion_model_load_tiny: %s\n", msg.c_str());
        return nullptr;
    };
    if (path == nullptr || path[0] == '\0') {
        return fail("empty model path (no FTINY001 container to load)");
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return fail(std::string("cannot open model file '") + path + "'");
    }
    in.seekg(0, std::ios::end);
    const std::streamoff file_size = in.tellg();
    in.seekg(0, std::ios::beg);
    if (file_size <= 0) {
        return fail(std::string("model file '") + path + "' is empty");
    }

    char magic[8] = {};
    if (!read_exact(in, magic, sizeof(magic)) || std::memcmp(magic, "FTINY001", 8) != 0) {
        return fail(std::string("unsupported model container in '") + path +
                    "': bad FTINY001 magic (only the FTINY001 tiny test container is wired; "
                    "the general container loader is missing)");
    }
    unsigned char header_bytes[32] = {};
    if (!read_exact(in, header_bytes, sizeof(header_bytes))) {
        return fail(std::string("truncated FTINY001 header in '") + path + "'");
    }
    uint32_t header[8] = {}; // n_vocab, n_embd, n_ctx_train, bos, eos, eot, eps_bits, scale_bits
    for (int i = 0; i < 8; ++i) {
        header[i] = load_u32_le(header_bytes + i * 4);
    }
    const uint32_t n_vocab = header[0];
    const uint32_t n_embd = header[1];
    const uint32_t n_ctx_train = header[2];
    const uint32_t bos_id = header[3];
    const uint32_t eos_id = header[4];
    const uint32_t eot_id = header[5];
    float norm_eps = 0.0f;
    float logits_scale = 0.0f;
    std::memcpy(&norm_eps, &header[6], sizeof(float));
    std::memcpy(&logits_scale, &header[7], sizeof(float));

    if (n_vocab == 0 || n_vocab > (1u << 20)) {
        return fail("FTINY001 header: n_vocab out of range (" + std::to_string(n_vocab) + ")");
    }
    if (n_embd == 0 || n_embd > 8192) {
        return fail("FTINY001 header: n_embd out of range (" + std::to_string(n_embd) + ")");
    }
    if (n_ctx_train == 0) {
        return fail("FTINY001 header: n_ctx_train is zero (server requires a positive training context)");
    }
    for (auto [name, id] : {std::pair<const char *, uint32_t>{"bos_id", bos_id},
                            std::pair<const char *, uint32_t>{"eos_id", eos_id},
                            std::pair<const char *, uint32_t>{"eot_id", eot_id}}) {
        if (id != 0xFFFFFFFFu && id >= n_vocab) {
            return fail(std::string("FTINY001 header: ") + name + " out of range (" + std::to_string(id) + ")");
        }
    }
    if (!(norm_eps > 0.0f) || !std::isfinite(norm_eps)) {
        return fail("FTINY001 header: norm_eps must be finite and positive");
    }
    if (!std::isfinite(logits_scale)) {
        return fail("FTINY001 header: logits_scale must be finite");
    }

    quant::VocabConfig cfg;
    cfg.type = quant::VocabType::Spm;
    cfg.pre_type = quant::PreType::Default;
    cfg.bos_id = bos_id == 0xFFFFFFFFu ? quant::kNoToken : static_cast<quant::TokenId>(bos_id);
    cfg.eos_id = eos_id == 0xFFFFFFFFu ? quant::kNoToken : static_cast<quant::TokenId>(eos_id);
    cfg.eot_id = eot_id == 0xFFFFFFFFu ? quant::kNoToken : static_cast<quant::TokenId>(eot_id);
    cfg.add_bos = cfg.bos_id != quant::kNoToken;
    cfg.add_space_prefix = false;
    cfg.tokens.reserve(n_vocab);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        uint32_t text_len = 0;
        if (!read_exact(in, &text_len, sizeof(text_len)) || text_len > (1u << 20)) {
            return fail("FTINY001 token table: bad/truncated length at token " + std::to_string(i));
        }
        quant::TokenData td;
        td.text.resize(text_len);
        if (text_len > 0 && !read_exact(in, td.text.data(), text_len)) {
            return fail("FTINY001 token table: truncated text at token " + std::to_string(i));
        }
        uint32_t attr_bits = 0;
        if (!read_exact(in, &attr_bits, sizeof(attr_bits))) {
            return fail("FTINY001 token table: truncated attrs at token " + std::to_string(i));
        }
        td.attr = static_cast<quant::TokenAttr>(static_cast<uint16_t>(attr_bits) & 0xFFFFu);
        // Longer pieces win SPM merges; byte tokens all share length 6.
        td.score = static_cast<float>(text_len);
        cfg.tokens.push_back(std::move(td));
    }

    auto * model = new fusion_model();
    model->path = path;
    model->file_size = static_cast<uint64_t>(file_size);
    model->n_ctx_train = n_ctx_train;
    model->n_embd = static_cast<int32_t>(n_embd);
    model->norm_eps = norm_eps;
    model->logits_scale = logits_scale;
    model->vocab_obj = new fusion_model_vocab();
    try {
        model->vocab_obj->vocab = quant::Vocab(cfg);
    } catch (const std::exception & e) {
        delete model;
        return fail(std::string("FTINY001 vocab build failed: ") + e.what());
    }

    const size_t n_matrix = static_cast<size_t>(n_vocab) * n_embd;
    model->tok_embd.resize(n_matrix);
    model->out_w.resize(n_matrix);
    if (!read_exact(in, model->tok_embd.data(), n_matrix * sizeof(float)) ||
        !read_exact(in, model->out_w.data(), n_matrix * sizeof(float))) {
        delete model;
        return fail("FTINY001 matrices truncated (tok_embd/out_w shorter than n_vocab*n_embd floats)");
    }
    for (float v : model->tok_embd) {
        if (!std::isfinite(v)) {
            delete model;
            return fail("FTINY001 tok_embd contains a non-finite value");
        }
    }
    for (float v : model->out_w) {
        if (!std::isfinite(v)) {
            delete model;
            return fail("FTINY001 out_w contains a non-finite value");
        }
    }
    return model;
}

bool fusion_model_tiny_peek_info(const char * path, uint32_t * n_ctx_train_out) {
    if (path == nullptr) {
        return false;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    char magic[8] = {};
    uint32_t header[3] = {};
    if (!read_exact(in, magic, sizeof(magic)) || std::memcmp(magic, "FTINY001", 8) != 0 ||
        !read_exact(in, header, sizeof(header))) {
        return false;
    }
    if (n_ctx_train_out != nullptr) {
        *n_ctx_train_out = header[2];
    }
    return true;
}

fusion_model_context * fusion_model_create_context(fusion_model * model, uint32_t n_ctx_total,
                                                   uint32_t n_ctx_seq, uint32_t n_batch, uint32_t n_ubatch) {
    if (model == nullptr) {
        std::fprintf(stderr, "fusion_model_create_context: null model\n");
        return nullptr;
    }
    auto * ctx = new fusion_model_context();
    ctx->model = model;
    ctx->n_ctx_total = n_ctx_total;
    ctx->n_ctx_seq = n_ctx_seq;
    ctx->n_batch = std::max<uint32_t>(n_batch, 1);
    ctx->n_ubatch = std::max<uint32_t>(n_ubatch, 1);
    ctx->seam = fusion_context_create();
    ctx->memory_obj = std::make_unique<fusion_model_memory>();
    ctx->memory_obj->ctx = ctx;

#ifdef FUSION_SERVER_HAS_EXECUTOR
    // OPT-SRVGEN-1: record the tiny graph once per context. The executor
    // and graph are reused for every decode; only the "x" named input
    // (the current token embedding row) changes between runs.
    ctx->stub_model = std::make_unique<TinyArchStub>();
    ctx->graph = std::make_unique<quant::FusionArchGraphContext>(*ctx->stub_model);
    auto x = ctx->graph->input_tensor("x", model->n_embd);
    auto w = ctx->graph->input_tensor("w", model->n_embd, model->n_vocab());
    auto y = ctx->graph->mul_mat(w, x);
    auto z = ctx->graph->rms_norm(y, model->norm_eps);
    ctx->graph->t_logits = ctx->graph->scale(ctx->graph->silu(z), model->logits_scale);
#else
    static bool warned_no_executor = false;
    if (!warned_no_executor) {
        warned_no_executor = true;
        std::fprintf(stderr,
                     "fusion_model_create_context: built without FusionExecutor "
                     "(QUANT_TENSOR_CORE=OFF); decode will fail loudly by name\n");
    }
#endif
    return ctx;
}

void fusion_model_destroy(fusion_model * model) {
    delete model;
}

void fusion_model_context_destroy(fusion_model_context * ctx) {
    delete ctx;
}

fusion_context * fusion_model_context_seam(fusion_model_context * ctx) {
    return ctx != nullptr ? ctx->seam : nullptr;
}

const fusion_vocab * fusion_model_vocab_seam(const fusion_model_vocab * vocab) {
    if (vocab == nullptr) {
        return nullptr;
    }
    return fusion_core_seam_wrap_vocab(&vocab->vocab);
}

void fusion_model_context_record_sampled(fusion_model_context * ctx, int32_t idx, fusion_model_token token) {
    if (ctx != nullptr) {
        ctx->sampled_by_pos[idx] = token;
    }
}

fusion_model_token fusion_model_context_sampled_at(const fusion_model_context * ctx, int32_t idx) {
    if (ctx == nullptr) {
        return FUSION_MODEL_TOKEN_NULL;
    }
    auto it = ctx->sampled_by_pos.find(idx);
    return it == ctx->sampled_by_pos.end() ? FUSION_MODEL_TOKEN_NULL : it->second;
}

namespace {

int32_t tiny_decode_batch(fusion_model_context * ctx, const fusion_model_batch_ext * batch) {
    // OPT-SRVGEN-2: only positions flagged for output run the executor.
    ctx->logits_by_pos.clear();
    ctx->output_positions.clear();
    ctx->last_batch_tokens.clear();
    ctx->sampled_by_pos.clear();
    if (ctx->model == nullptr || ctx->seam == nullptr) {
        std::fprintf(stderr, "fusion_model_process: DECODE on a context without a loaded tiny model\n");
        return -1;
    }
    fusion_model * model = ctx->model;
    const int32_t n_vocab = model->n_vocab();
    ctx->last_batch_tokens.reserve(static_cast<size_t>(std::max(0, batch->n_tokens)));
    for (int32_t i = 0; i < batch->n_tokens; ++i) {
        const fusion_model_token token = batch->token != nullptr ? batch->token[i] : FUSION_MODEL_TOKEN_NULL;
        ctx->last_batch_tokens.push_back(token);
        const fusion_model_pos pos = batch->pos != nullptr ? batch->pos[i] : i;
        fusion_model_seq_id seq_id = 0;
        if (batch->seq_id != nullptr && batch->seq_id[i] != nullptr && batch->n_seq_id != nullptr &&
            batch->n_seq_id[i] > 0) {
            seq_id = batch->seq_id[i][0];
        }
        auto [range_it, inserted] = ctx->seq_range.try_emplace(seq_id, std::pair<int32_t, int32_t>{pos, pos});
        if (!inserted) {
            range_it->second.first = std::min(range_it->second.first, pos);
            range_it->second.second = std::max(range_it->second.second, pos);
        }
        if (token != FUSION_MODEL_TOKEN_NULL) {
            ctx->seq_last_token[seq_id] = token;
        }
        const bool want_output = batch->logits == nullptr || batch->logits[i] != 0;
        if (!want_output) {
            continue;
        }
        if (token == FUSION_MODEL_TOKEN_NULL) {
            std::fprintf(stderr,
                         "fusion_model_process: embedding-input batch position %d requests logits; "
                         "missing op: embd input to the tiny executor graph (token batches only)\n",
                         i);
            return -1;
        }
        if (token < 0 || token >= n_vocab) {
            std::fprintf(stderr, "fusion_model_process: token id %d out of vocab range [0,%d) at position %d\n",
                         token, n_vocab, i);
            return -1;
        }
#ifndef FUSION_SERVER_HAS_EXECUTOR
        std::fprintf(stderr,
                     "fusion_model_process: FusionExecutor is not compiled into this build "
                     "(QUANT_TENSOR_CORE=OFF); missing op: quant::FusionExecutor::run\n");
        return -1;
#else
        if (ctx->executor_failed) {
            std::fprintf(stderr, "fusion_model_process: executor previously failed for this context (see first error)\n");
            return -1;
        }
        const float * embd_row = model->tok_embd.data() + static_cast<size_t>(token) * static_cast<size_t>(model->n_embd);
        std::unordered_map<std::string, quant::FusionExecutorInput> inputs;
        inputs["x"] = quant::FusionExecutorInput{embd_row, model->n_embd};
        inputs["w"] = quant::FusionExecutorInput{model->out_w.data(),
                                                  static_cast<int64_t>(model->out_w.size())};
        std::vector<float> logits;
        std::string error;
        const int64_t t0 = now_us();
        const bool ok = ctx->executor.run(*ctx->graph, inputs, logits, &error);
        ctx->t_eval_ms += static_cast<double>(now_us() - t0) / 1000.0;
        ctx->n_eval += 1;
        if (!ok) {
            ctx->executor_failed = true;
            std::fprintf(stderr, "fusion_model_process: tiny graph executor failed at position %d: %s\n", i, error.c_str());
            return -1;
        }
        if (static_cast<int32_t>(logits.size()) != n_vocab) {
            ctx->executor_failed = true;
            std::fprintf(stderr, "fusion_model_process: executor returned %zu logits, expected n_vocab=%d\n",
                         logits.size(), n_vocab);
            return -1;
        }
        // Seam contract: executor logits become the context candidate
        // array the seam sampler reads (ids 0..n_vocab-1).
        if (!fusion_context_set_logits(ctx->seam, logits.data(), n_vocab)) {
            std::fprintf(stderr, "fusion_model_process: fusion_context_set_logits rejected executor logits\n");
            return -1;
        }
        ctx->output_positions.push_back(i);
        ctx->logits_by_pos[i] = std::move(logits);
#endif
    }
    return 0;
}

} // namespace

int32_t fusion_model_decode(fusion_model_context * ctx, fusion_model_batch batch) {
    if (ctx == nullptr) {
        std::fprintf(stderr, "fusion_model_decode: null context\n");
        return -1;
    }
    fusion_model_batch_ext ext;
    ext.n_tokens = batch.n_tokens;
    ext.token = batch.token;
    ext.embd = batch.embd;
    ext.pos = batch.pos;
    ext.n_seq_id = batch.n_seq_id;
    ext.seq_id = batch.seq_id;
    ext.logits = batch.logits;
    return fusion_model_process(ctx, FUSION_MODEL_PROCESS_TYPE_DECODE, &ext);
}

int32_t fusion_model_process(fusion_model_context * ctx, fusion_model_process_type type, fusion_model_batch_ext * batch) {
    if (ctx == nullptr || batch == nullptr) {
        std::fprintf(stderr, "fusion_model_process: null context/batch\n");
        return -1;
    }
    if (type != FUSION_MODEL_PROCESS_TYPE_DECODE) {
        std::fprintf(stderr, "fusion_model_process: ENCODE batches are not supported by the tiny runtime "
                             "(missing op: encode graph); only DECODE token batches run\n");
        return -1;
    }
    if (batch->n_tokens <= 0) {
        std::fprintf(stderr, "fusion_model_process: empty decode batch\n");
        return -1;
    }
    if (batch->token == nullptr && batch->embd != nullptr) {
        std::fprintf(stderr, "fusion_model_process: embedding-input batch; missing op: embd input to the "
                             "tiny executor graph (token batches only)\n");
        return -1;
    }
    if (batch->token == nullptr) {
        std::fprintf(stderr, "fusion_model_process: decode batch carries neither tokens nor embeddings\n");
        return -1;
    }
    return tiny_decode_batch(ctx, batch);
}

void fusion_model_synchronize(fusion_model_context *) {
    // CPU executor runs are synchronous by construction.
}

uint32_t fusion_model_n_ctx(const fusion_model_context * ctx) { return ctx ? ctx->n_ctx_total : 0; }
uint32_t fusion_model_n_ctx_seq(const fusion_model_context * ctx) { return ctx ? ctx->n_ctx_seq : 0; }
uint32_t fusion_model_n_batch(const fusion_model_context * ctx) { return ctx ? ctx->n_batch : 0; }
uint32_t fusion_model_n_ubatch(const fusion_model_context * ctx) { return ctx ? ctx->n_ubatch : 0; }
uint32_t fusion_model_n_rs_seq(const fusion_model_context *) { return 0; }
const fusion_model * fusion_model_get_model(const fusion_model_context * ctx) { return ctx ? ctx->model : nullptr; }

float * fusion_model_get_logits_ith(fusion_model_context * ctx, int32_t i) {
    if (ctx == nullptr) {
        return nullptr;
    }
    auto it = ctx->logits_by_pos.find(i);
    if (it != ctx->logits_by_pos.end()) {
        return it->second.data();
    }
    // Fallback to the output ordinal: callers that index outputs rather
    // than batch positions (decision label reads) land here.
    if (i >= 0 && static_cast<size_t>(i) < ctx->output_positions.size()) {
        return ctx->logits_by_pos[ctx->output_positions[static_cast<size_t>(i)]].data();
    }
    return nullptr;
}

float * fusion_model_get_embeddings_ith(fusion_model_context * ctx, int32_t i) {
    if (ctx == nullptr || ctx->model == nullptr || i < 0 ||
        static_cast<size_t>(i) >= ctx->last_batch_tokens.size()) {
        return nullptr;
    }
    const fusion_model_token token = ctx->last_batch_tokens[static_cast<size_t>(i)];
    if (token < 0 || token >= ctx->model->n_vocab()) {
        return nullptr;
    }
    // The tiny graph's embedding output for a token position is its
    // tok_embd row (read-only; callers must not mutate it).
    return ctx->model->tok_embd.data() + static_cast<size_t>(token) * static_cast<size_t>(ctx->model->n_embd);
}

float * fusion_model_get_embeddings_seq(fusion_model_context * ctx, fusion_model_seq_id seq_id) {
    if (ctx == nullptr || ctx->model == nullptr) {
        return nullptr;
    }
    auto it = ctx->seq_last_token.find(seq_id);
    if (it == ctx->seq_last_token.end()) {
        return nullptr;
    }
    return ctx->model->tok_embd.data() + static_cast<size_t>(it->second) * static_cast<size_t>(ctx->model->n_embd);
}

float * fusion_model_get_embeddings_pool_span(fusion_model_context *, int32_t) {
    return nullptr; // pooling spans do not exist in the tiny graph
}

fusion_model_token * fusion_model_get_sampled_candidates_ith(fusion_model_context *, int32_t) {
    // No backend-sampled candidate list: callers fall back to scanning
    // the full logit row (see fusion_server_get_token_probabilities).
    return nullptr;
}

uint32_t fusion_model_get_sampled_logits_count_ith(fusion_model_context * ctx, int32_t i) {
    return fusion_model_get_logits_ith(ctx, i) != nullptr && ctx->model != nullptr
               ? static_cast<uint32_t>(ctx->model->n_vocab())
               : 0;
}

void fusion_model_set_embeddings(fusion_model_context *, bool) {
    // Embedding rows are always available from tok_embd in the tiny runtime.
}

bool fusion_model_set_sampler(fusion_model_context * ctx, fusion_model_seq_id seq_id, fusion_model_sampler * smpl) {
    if (ctx == nullptr) {
        return false;
    }
    ctx->seq_samplers[seq_id] = smpl;
    return true;
}

bool fusion_model_get_causal_attn(const fusion_model_context *) { return true; }
fusion_model_pooling_type fusion_model_get_pooling_type(const fusion_model_context *) { return FUSION_MODEL_POOLING_TYPE_NONE; }

int32_t fusion_model_detokenize(const fusion_model_vocab * vocab, const fusion_model_token * tokens, int32_t n_tokens,
                                char * text, int32_t text_len_max, bool remove_special, bool) {
    if (vocab == nullptr || tokens == nullptr || n_tokens < 0) {
        return -1;
    }
    std::string out;
    for (int32_t i = 0; i < n_tokens; ++i) {
        const fusion_model_token id = tokens[i];
        if (id < 0 || id >= static_cast<fusion_model_token>(vocab->vocab.n_tokens())) {
            continue;
        }
        if (remove_special && vocab->vocab.is_control(id)) {
            continue;
        }
        out += vocab->vocab.token_to_piece(id);
    }
    if (text == nullptr || text_len_max <= 0) {
        return static_cast<int32_t>(out.size());
    }
    const size_t copy = std::min<size_t>(out.size(), static_cast<size_t>(std::max(0, text_len_max - 1)));
    std::memcpy(text, out.data(), copy);
    text[copy] = '\0';
    return static_cast<int32_t>(copy);
}

fusion_model_perf_context_data fusion_model_perf_context(const fusion_model_context * ctx) {
    fusion_model_perf_context_data data;
    if (ctx != nullptr) {
        data.t_eval_ms = ctx->t_eval_ms;
        data.n_eval = ctx->n_eval;
    }
    return data;
}

fusion_model_memory_t fusion_model_get_memory(const fusion_model_context * ctx) {
    return ctx != nullptr && ctx->memory_obj != nullptr ? ctx->memory_obj.get() : nullptr;
}

fusion_model_memory_breakdown fusion_model_get_memory_breakdown(const fusion_model_context * ctx) {
    fusion_model_memory_breakdown breakdown;
    if (ctx == nullptr || ctx->model == nullptr) {
        return breakdown;
    }
    fusion_model_memory_breakdown_data data;
    data.model = (ctx->model->tok_embd.size() + ctx->model->out_w.size()) * sizeof(float);
    data.context = static_cast<size_t>(ctx->model->n_vocab()) * sizeof(fusion_model_token_data);
    breakdown[nullptr] = data;
    return breakdown;
}

bool fusion_model_batch_ext_set_attn_scope(fusion_model_batch_ext * batch, int32_t idx, int32_t scope) {
    if (batch == nullptr || idx < 0) {
        return false;
    }
    if (static_cast<size_t>(idx) >= batch->attn_scope_store.size()) {
        batch->attn_scope_store.resize(static_cast<size_t>(idx) + 1, 0);
    }
    batch->attn_scope_store[static_cast<size_t>(idx)] = scope;
    return true;
}

bool fusion_model_batch_ext_set_pool_span(fusion_model_batch_ext * batch, int32_t idx, int32_t span) {
    if (batch == nullptr || idx < 0) {
        return false;
    }
    if (static_cast<size_t>(idx) >= batch->pool_span_store.size()) {
        batch->pool_span_store.resize(static_cast<size_t>(idx) + 1, 0);
    }
    batch->pool_span_store[static_cast<size_t>(idx)] = span;
    return true;
}

bool fusion_model_batch_ext_set_pool_span_type(fusion_model_batch_ext * batch, int32_t span, fusion_model_pool_span_type type) {
    if (batch == nullptr || span < 0) {
        return false;
    }
    // Stored into the per-position span slots' parallel type view: span id
    // doubles as the index for this tiny runtime (no pooled outputs are
    // produced; the value is retained for callers that read it back).
    if (static_cast<size_t>(span) >= batch->pool_span_store.size()) {
        batch->pool_span_store.resize(static_cast<size_t>(span) + 1, 0);
    }
    batch->pool_span_store[static_cast<size_t>(span)] = static_cast<int32_t>(type);
    return true;
}

fusion_model_token fusion_model_vocab_bos(const fusion_model_vocab * vocab) {
    return vocab ? vocab->vocab.token_bos() : FUSION_MODEL_TOKEN_NULL;
}
fusion_model_token fusion_model_vocab_eos(const fusion_model_vocab * vocab) {
    return vocab ? vocab->vocab.token_eos() : FUSION_MODEL_TOKEN_NULL;
}
fusion_model_token fusion_model_vocab_sep(const fusion_model_vocab * vocab) {
    return vocab ? vocab->vocab.token_sep() : FUSION_MODEL_TOKEN_NULL;
}
fusion_model_token fusion_model_vocab_mask(const fusion_model_vocab * vocab) {
    return vocab ? vocab->vocab.token_mask() : FUSION_MODEL_TOKEN_NULL;
}
fusion_model_token fusion_model_vocab_fim_pre(const fusion_model_vocab * vocab) {
    return vocab ? vocab->vocab.token_fim_pre() : FUSION_MODEL_TOKEN_NULL;
}
fusion_model_token fusion_model_vocab_fim_suf(const fusion_model_vocab * vocab) {
    return vocab ? vocab->vocab.token_fim_suf() : FUSION_MODEL_TOKEN_NULL;
}
fusion_model_token fusion_model_vocab_fim_mid(const fusion_model_vocab * vocab) {
    return vocab ? vocab->vocab.token_fim_mid() : FUSION_MODEL_TOKEN_NULL;
}
fusion_model_token fusion_model_vocab_fim_pad(const fusion_model_vocab * vocab) {
    return vocab ? vocab->vocab.token_fim_pad() : FUSION_MODEL_TOKEN_NULL;
}
fusion_model_token fusion_model_vocab_fim_rep(const fusion_model_vocab * vocab) {
    return vocab ? vocab->vocab.token_fim_rep() : FUSION_MODEL_TOKEN_NULL;
}
fusion_model_token fusion_model_vocab_fim_sep(const fusion_model_vocab * vocab) {
    return vocab ? vocab->vocab.token_fim_sep() : FUSION_MODEL_TOKEN_NULL;
}

const char * fusion_model_vocab_get_text(const fusion_model_vocab * vocab, fusion_model_token token) {
    if (vocab == nullptr || token < 0 || token >= static_cast<fusion_model_token>(vocab->vocab.n_tokens())) {
        return "";
    }
    return vocab->vocab.token_text(token).c_str();
}

fusion_model_token_attr fusion_model_vocab_get_attr(const fusion_model_vocab * vocab, fusion_model_token token) {
    if (vocab == nullptr || token < 0 || token >= static_cast<fusion_model_token>(vocab->vocab.n_tokens())) {
        return FUSION_MODEL_TOKEN_ATTR_UNDEFINED;
    }
    return static_cast<fusion_model_token_attr>(static_cast<uint16_t>(vocab->vocab.token_attr(token)));
}

bool fusion_model_vocab_is_control(const fusion_model_vocab * vocab, fusion_model_token token) {
    return vocab != nullptr && token >= 0 &&
           token < static_cast<fusion_model_token>(vocab->vocab.n_tokens()) && vocab->vocab.is_control(token);
}

bool fusion_model_vocab_is_eog(const fusion_model_vocab * vocab, fusion_model_token token) {
    return vocab != nullptr && token >= 0 &&
           token < static_cast<fusion_model_token>(vocab->vocab.n_tokens()) && vocab->vocab.is_eog(token);
}

int32_t fusion_model_vocab_n_tokens(const fusion_model_vocab * vocab) {
    return vocab ? static_cast<int32_t>(vocab->vocab.n_tokens()) : 0;
}

enum fusion_model_vocab_type fusion_model_vocab_type(const fusion_model_vocab * vocab) {
    if (vocab == nullptr) {
        return FUSION_MODEL_VOCAB_TYPE_NONE;
    }
    switch (vocab->vocab.type()) {
        case quant::VocabType::Spm: return FUSION_MODEL_VOCAB_TYPE_SPM;
        case quant::VocabType::Bpe: return FUSION_MODEL_VOCAB_TYPE_BPE;
        case quant::VocabType::None: return FUSION_MODEL_VOCAB_TYPE_NONE;
    }
    return FUSION_MODEL_VOCAB_TYPE_NONE;
}

bool fusion_model_vocab_get_add_bos(const fusion_model_vocab * vocab) {
    return vocab != nullptr && vocab->vocab.get_add_bos();
}
bool fusion_model_vocab_get_add_eos(const fusion_model_vocab * vocab) {
    return vocab != nullptr && vocab->vocab.get_add_eos();
}
bool fusion_model_vocab_get_add_sep(const fusion_model_vocab * vocab) {
    return vocab != nullptr && vocab->vocab.get_add_sep();
}

const fusion_model_vocab * fusion_model_model_get_vocab(const fusion_model * model) {
    return model != nullptr ? model->vocab_obj : nullptr;
}
int32_t fusion_model_model_n_ctx_train(const fusion_model * model) {
    return model ? static_cast<int32_t>(model->n_ctx_train) : 0;
}
int32_t fusion_model_model_n_embd(const fusion_model * model) { return model ? model->n_embd : 0; }
int32_t fusion_model_model_n_embd_inp(const fusion_model * model) { return model ? model->n_embd : 0; }
int32_t fusion_model_model_n_embd_out(const fusion_model * model) { return model ? model->n_embd : 0; }
uint64_t fusion_model_model_n_params(const fusion_model * model) {
    return model ? static_cast<uint64_t>(model->tok_embd.size() + model->out_w.size()) : 0;
}
uint32_t fusion_model_model_n_cls_out(const fusion_model *) { return 0; }
int32_t fusion_model_model_n_swa(const fusion_model *) { return 0; }
uint64_t fusion_model_model_size(const fusion_model * model) { return model ? model->file_size : 0; }
fusion_model_ftype fusion_model_model_ftype(const fusion_model *) { return FUSION_MODEL_FTYPE_ALL_F32; }

const char * fusion_model_ftype_name(fusion_model_ftype ftype) {
    switch (ftype) {
        case FUSION_MODEL_FTYPE_ALL_F32:   return "allF32";
        case FUSION_MODEL_FTYPE_MOSTLY_F16: return "mostlyF16";
        case FUSION_MODEL_FTYPE_MOSTLY_Q4_0: return "mostlyQ4_0";
        case FUSION_MODEL_FTYPE_MOSTLY_Q4_1: return "mostlyQ4_1";
        case FUSION_MODEL_FTYPE_MOSTLY_Q5_0: return "mostlyQ5_0";
        case FUSION_MODEL_FTYPE_MOSTLY_Q5_1: return "mostlyQ5_1";
        case FUSION_MODEL_FTYPE_MOSTLY_Q8_0: return "mostlyQ8_0";
        default:                            return "unknown";
    }
}

bool fusion_model_model_is_hybrid(const fusion_model *) { return false; }
bool fusion_model_model_is_recurrent(const fusion_model *) { return false; }
int32_t fusion_model_model_meta_count(const fusion_model *) { return 0; }
int32_t fusion_model_model_meta_key_by_index(const fusion_model * model, int32_t, char * buf, size_t buf_size) {
    if (model == nullptr) {
        return -1;
    }
    if (buf != nullptr && buf_size > 0) {
        buf[0] = '\0';
    }
    return 0;
}
int32_t fusion_model_model_meta_val_str(const fusion_model * model, const char *, char * buf, size_t buf_size) {
    if (model == nullptr) {
        return -1;
    }
    if (buf != nullptr && buf_size > 0) {
        buf[0] = '\0';
    }
    return 0;
}
int32_t fusion_model_model_meta_val_str_by_index(const fusion_model * model, int32_t, char * buf, size_t buf_size) {
    if (model == nullptr) {
        return -1;
    }
    if (buf != nullptr && buf_size > 0) {
        buf[0] = '\0';
    }
    return 0;
}
// The tiny container carries no chat templates or decision labels; nullptr
// is the documented "absent" answer every caller checks for.
const char * fusion_model_model_chat_template(const fusion_model *, const char *) { return nullptr; }
const char * fusion_model_model_decision_label(const fusion_model *, uint32_t) { return nullptr; }

bool fusion_model_memory_seq_rm(fusion_model_memory_t mem, fusion_model_seq_id seq_id, fusion_model_pos p0, fusion_model_pos p1) {
    if (mem == nullptr || mem->ctx == nullptr) {
        return false;
    }
    auto & ranges = mem->ctx->seq_range;
    auto it = ranges.find(seq_id);
    if (it == ranges.end()) {
        return false;
    }
    if (p0 < 0 && p1 < 0) {
        ranges.erase(it);
        mem->ctx->seq_last_token.erase(seq_id);
        return true;
    }
    // Partial removal: positions are a contiguous range in this runtime;
    // removing an interior range splits it, modeled as keeping the parts
    // outside [p0,p1] (empty outside parts drop out).
    const int32_t lo = it->second.first;
    const int32_t hi = it->second.second;
    const int32_t rm_lo = p0 < 0 ? lo : std::max(p0, lo);
    const int32_t rm_hi = p1 < 0 ? hi : std::min(p1, hi);
    if (rm_lo > hi || rm_hi < lo || rm_lo > rm_hi) {
        return true; // nothing overlapped
    }
    if (rm_lo <= lo && rm_hi >= hi) {
        ranges.erase(it);
        mem->ctx->seq_last_token.erase(seq_id);
        return true;
    }
    if (rm_lo <= lo) {
        it->second.first = rm_hi + 1;
    } else if (rm_hi >= hi) {
        it->second.second = rm_lo - 1;
    }
    // Interior removal keeps the low part; the tiny stateless runtime has
    // no per-position state to preserve for the high part.
    return true;
}

void fusion_model_memory_seq_add(fusion_model_memory_t mem, fusion_model_seq_id seq_id, fusion_model_pos, fusion_model_pos, fusion_model_pos delta) {
    if (mem == nullptr || mem->ctx == nullptr || delta == 0) {
        return;
    }
    auto it = mem->ctx->seq_range.find(seq_id);
    if (it != mem->ctx->seq_range.end()) {
        it->second.first += delta;
        it->second.second += delta;
    }
}

bool fusion_model_memory_seq_cp(fusion_model_memory_t mem, fusion_model_seq_id seq_id_src, fusion_model_seq_id seq_id_dst,
                                fusion_model_pos p0, fusion_model_pos p1) {
    if (mem == nullptr || mem->ctx == nullptr) {
        return false;
    }
    auto it = mem->ctx->seq_range.find(seq_id_src);
    if (it == mem->ctx->seq_range.end()) {
        return false;
    }
    const int32_t lo = p0 < 0 ? it->second.first : std::max(p0, it->second.first);
    const int32_t hi = p1 < 0 ? it->second.second : std::min(p1, it->second.second);
    if (lo > hi) {
        return false;
    }
    mem->ctx->seq_range[seq_id_dst] = {lo, hi};
    auto tok = mem->ctx->seq_last_token.find(seq_id_src);
    if (tok != mem->ctx->seq_last_token.end()) {
        mem->ctx->seq_last_token[seq_id_dst] = tok->second;
    }
    return true;
}

fusion_model_pos fusion_model_memory_seq_pos_min(fusion_model_memory_t mem, fusion_model_seq_id seq_id) {
    if (mem == nullptr || mem->ctx == nullptr) {
        return -1;
    }
    auto it = mem->ctx->seq_range.find(seq_id);
    return it == mem->ctx->seq_range.end() ? -1 : it->second.first;
}

fusion_model_pos fusion_model_memory_seq_pos_max(fusion_model_memory_t mem, fusion_model_seq_id seq_id) {
    if (mem == nullptr || mem->ctx == nullptr) {
        return -1;
    }
    auto it = mem->ctx->seq_range.find(seq_id);
    return it == mem->ctx->seq_range.end() ? -1 : it->second.second;
}

bool fusion_model_memory_can_shift(fusion_model_memory_t) { return false; }

// The tiny runtime is stateless (each decode depends only on the current
// batch token), so there is no per-sequence state to serialize. Size and
// data are both zero, which prompt-cache saves/loads treat as an empty
// (valid) state; slot save/load to file therefore round-trips zero bytes
// and is documented as unsupported for real state in the generation doc.
size_t fusion_model_state_seq_get_data_ext(fusion_model_context *, uint8_t *, size_t, fusion_model_seq_id, fusion_model_state_seq_flags) { return 0; }
size_t fusion_model_state_seq_get_size_ext(fusion_model_context *, fusion_model_seq_id, fusion_model_state_seq_flags) { return 0; }
size_t fusion_model_state_seq_set_data_ext(fusion_model_context *, const uint8_t *, size_t, fusion_model_seq_id, fusion_model_state_seq_flags) { return 0; }
size_t fusion_model_state_seq_load_file(fusion_model_context * ctx, const char * filepath, fusion_model_seq_id, fusion_model_token *, size_t, size_t * n_token_count_out) {
    if (n_token_count_out != nullptr) {
        *n_token_count_out = 0;
    }
    if (ctx != nullptr) {
        std::fprintf(stderr,
                     "fusion_model_state_seq_load_file: slot state files are unsupported by the tiny "
                     "runtime (no serializable per-sequence state): '%s'\n",
                     filepath != nullptr ? filepath : "(null)");
    }
    return 0;
}
size_t fusion_model_state_seq_save_file(fusion_model_context * ctx, const char * filepath, fusion_model_seq_id, const fusion_model_token *, size_t) {
    if (ctx != nullptr) {
        std::fprintf(stderr,
                     "fusion_model_state_seq_save_file: slot state files are unsupported by the tiny "
                     "runtime (no serializable per-sequence state): '%s'\n",
                     filepath != nullptr ? filepath : "(null)");
    }
    return 0;
}

const fusion_model_token * fusion_model_adapter_get_alora_invocation_tokens(const fusion_model_adapter_lora *) { return nullptr; }
uint64_t fusion_model_adapter_get_alora_n_invocation_tokens(const fusion_model_adapter_lora *) { return 0; }
