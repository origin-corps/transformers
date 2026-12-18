// FUSION-SERVER-RUNTIME: real model runtime behind model_shim_runtime.h.
//
// Loading (fusion_model_load_tiny is the legacy entry name; it now
// dispatches on container magic and also serves fusion_model_load_gguf):
//   - FTINY001 tiny test container: parses the token table, builds a
//     quant::Vocab, records one tiny graph per context:
//       x = tok_embd[token]; y = mul_mat(out_w, x);
//       z = rms_norm(y, eps); logits = scale(silu(z), scale)
//   - GGUF text container (slice/server-loader): parsed with the landed
//     wire reader (src/adapters/src/model_wire.cpp), resolved through
//     the arch catalog/registry (quant/arch_registry.h), vocab built
//     from GGUF tokenizer metadata (quant::Vocab::from_metadata), and
//     the graph recorded by the landed arch builder for the resolved
//     arch with a single-position ubatch (n_tokens=1). Tensor payloads
//     are dequantized to F32 (or kept I32) at load because the
//     executor's named inputs are F32/I32 only; every live GGUF wire
//     type decodes through the shared quant/wire_dequant.h decoder,
//     and removed/unknown wire codes fail loudly by tensor name and
//     wire type code.
//   - Native .quant container (magic "QUA1", .quant-first slice): same
//     GGUF-named tensors read via quant::QuantReader plus the FQM1
//     metadata envelope (arch/tokenizer KV + wire dims) in the config
//     blob -> identical ModelWireFile arch path. Converter .quant
//     files without the envelope (config_size=0) fail loudly by name.
// The graph is executed by quant::FusionExecutor (src/model/arch_executor.cpp)
// for every output token of a decode batch (OPT-SRVGEN-1/2 +
// OPT-SRVLOAD-1/2/3: the graph, executor and weight input map are
// recorded/built once per context and reused; non-output prompt
// positions never touch the executor). Executor logits are stored per
// batch position and pushed into the seam context with
// fusion_context_set_logits() so the seam sampler in
// src/common/fusion_core_seam_bindings.cpp serves them read-only.
//
// Single-position honesty bound (GGUF): the recorded graph itself is
// single-position (n_tokens=1, no KV-cache input in the IR), so decode
// runs it once per position and threads sequence history through the
// executor's explicit state channels (slice/kv-state): the KV cache
// (past K/V rows prepended at every kAttn node, absolute rope
// positions) and named state tensors snapshotted from mutated inputs
// (state_store/cpy write-backs) and fed back on the next position.
// Every prompt position runs, output-flagged or not, because prompt
// positions advance KV/state. Multi-sequence batches, partial state
// rewinds beyond a KV prefix truncation, and named weight inputs the
// loader cannot supply still fail loudly by name.
//
// Failure policy: unsupported containers, archs, tokenizer types,
// tensor wire types, embedding-input batches and executor op gaps
// fail loudly by name (stderr + negative return / null result with an
// error string). Nothing in this file fabricates logits.

#include "model_shim_runtime.h"

#include "adapters/model_wire.h"
#include "adapters/quant_wire.h"
#include "context/fusion_context.h"
#include "fusion/common/fusion_core_seam_bindings.h"
#include "fusion/common/fusion_json.h"
#include "quant/arch_model.h"
#include "quant/arch_registry.h"
#include "quant/format_compat.h"
#include "quant/gguf_min.h"
#include "quant/quant_format.h"
#include "quant/transformer.h"
#include "quant/vocab.h"
#include "quant/wire_dequant.h"

#ifdef FUSION_SERVER_HAS_EXECUTOR
#    include "quant/arch_executor.h"
#    include "quant/arch_graph.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <set>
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

enum class fusion_model_container_kind {
    kTiny,   // FTINY001 test container
    kGguf,   // general GGUF text container
    kQuant,  // native .quant (QUA1) container
};

// Arch-graph containers (recorded builder graph + executor decode).
bool model_is_arch_container(fusion_model_container_kind kind) {
    return kind == fusion_model_container_kind::kGguf || kind == fusion_model_container_kind::kQuant;
}

// Alias matching the server-tests .quant serving naming.
bool uses_arch_graph(fusion_model_container_kind kind) {
    return model_is_arch_container(kind);
}

struct fusion_model {
    fusion_model_container_kind kind = fusion_model_container_kind::kTiny;
    std::string path;
    uint64_t file_size = 0;
    uint32_t n_ctx_train = 0;
    int32_t n_embd = 0;
    float norm_eps = 1e-5f;
    float logits_scale = 2.0f;
    fusion_model_vocab * vocab_obj = nullptr;  // owned
    std::vector<float> tok_embd;               // tiny only: [n_vocab][n_embd]
    std::vector<float> out_w;                  // tiny only: [n_vocab][n_embd]

    // GGUF only (OPT-SRVLOAD-1: decoded once at load into flat F32/I32
    // buffers keyed by wire tensor name; decode hands out pointers
    // into these vectors and never copies weight data again).
    std::unique_ptr<quant::FusionArchModelBase> arch_model;
    std::string arch_wire;
    std::unordered_map<std::string, std::vector<float>> weights_f32;
    std::unordered_map<std::string, std::vector<int32_t>> weights_i32;
    std::string tok_embd_name;  // wire name of the arch tok_embd tensor
    // Ordered stringified metadata for the meta_* surface (GGUF only).
    std::vector<std::pair<std::string, std::string>> meta_entries;
    std::unordered_map<std::string, std::string> meta_by_key;
    // tokenizer.chat_template ("" key) and .<name> variants (GGUF only).
    std::unordered_map<std::string, std::string> chat_templates;

    ~fusion_model() { delete vocab_obj; }
    int32_t n_vocab() const { return vocab_obj ? static_cast<int32_t>(vocab_obj->vocab.n_tokens()) : 0; }
    uint64_t n_params_gguf() const {
        uint64_t n = 0;
        for (const auto & [name, data] : weights_f32) {
            (void) name;
            n += data.size();
        }
        for (const auto & [name, data] : weights_i32) {
            (void) name;
            n += data.size();
        }
        return n;
    }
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
    std::unique_ptr<quant::FusionArchGraphContext> build_arch_graph(quant::FusionUbatch,
                                                                    quant::FusionArchCparams) const override {
        return nullptr;  // the tiny graph is recorded directly by the runtime
    }
};

}  // namespace
#endif

// One per-sequence snapshot at a folded position. len == number of
// positions folded into kv/state; snapshot[0] is the pristine per-seq
// start (empty KV + zero state); snapshots[k] = state after k folded
// positions. Suffix rewind restores the snapshot at the keep-length;
// per-position snapshots are kept for every folded position so any
// suffix can be rewound exactly.
#ifdef FUSION_SERVER_HAS_EXECUTOR
struct FusionSeqSnapshot {
    int64_t len = 0;
    quant::FusionKvCache kv;
    quant::FusionStateMap state;
};

// Per-sequence threaded state (multi-seq: one independent KV cache,
// named recurrent state map and position count per fusion_model_seq_id,
// folded on a single-position graph run per position per sequence).
struct FusionSeqState {
    quant::FusionKvCache kv;                   // per kAttn node, in recorded order
    quant::FusionStateMap state;               // named recurrent/SSM/conv state
    int64_t len = 0;                           // positions already folded
    std::vector<FusionSeqSnapshot> snapshots;  // snapshots[k] = state after k folded positions
};
#endif

struct fusion_model_context {
    fusion_model * model = nullptr;
    uint32_t n_ctx_total = 0;
    uint32_t n_ctx_seq = 0;
    uint32_t n_batch = 0;
    uint32_t n_ubatch = 0;

    fusion_context * seam = nullptr;  // owned, created/destroyed with the context
    std::unique_ptr<fusion_model_memory> memory_obj;

    // Logits of the most recent decode, keyed by batch position. Positions
    // without the output flag have no entry (OPT-SRVGEN-2).
    std::map<int32_t, std::vector<float>> logits_by_pos;
    std::vector<int32_t> output_positions;
    std::vector<fusion_model_token> last_batch_tokens;
    std::map<int32_t, fusion_model_sampler *> seq_samplers;
    std::map<int32_t, fusion_model_token> sampled_by_pos;
    // Per-sequence position intervals observed in decoded batches; the
    // tiny runtime is stateless, these exist so seq rm/add/cp and pos
    // queries are real bookkeeping instead of constant answers.
    // KV completion (integrator-flagged runtime touch): coalesced
    // inclusive [lo,hi] interval sets per sequence. The previous single
    // {min,max} pair silently dropped the high part on interior seq_rm,
    // corrupting pos_max for slot scheduling after speculative rewinds
    // and duplex discards.
    std::map<fusion_model_seq_id, std::vector<std::pair<int32_t, int32_t>>> seq_ranges;
    std::map<fusion_model_seq_id, fusion_model_token> seq_last_token;

    double t_eval_ms = 0.0;
    int32_t n_eval = 0;

#ifdef FUSION_SERVER_HAS_EXECUTOR
    // OPT-SRVGEN-1: recorded once, reused for every decode of this context.
    std::unique_ptr<TinyArchStub> stub_model;
    std::unique_ptr<quant::FusionArchGraphContext> graph;
    quant::FusionExecutor executor;
    bool executor_failed = false;
    // OPT-SRVLOAD-2: GGUF weight inputs resolved once at context
    // creation (wire name -> buffer owned by the model, which outlives
    // the context). Per decode only inp_tokens/inp_pos change.
    std::unordered_map<std::string, quant::FusionExecutorInput> gguf_weight_inputs;
    // LoRA per-context patched weight copies (name -> W' = W + scale *
    // B@A merged F32); overrides gguf_weight_inputs when non-empty.
    std::unordered_map<std::string, std::vector<float>> lora_patched;
    float gguf_inp_token_f = 0.0f;
    float gguf_inp_pos_f = 0.0f;
    int32_t gguf_inp_token_i = 0;
    int32_t gguf_inp_pos_i = 0;
    bool gguf_inp_token_is_i32 = false;
    bool gguf_inp_pos_is_i32 = false;
    // DeepSeek4 records inp_tokens_dsv4 (current token id, read by the
    // hash-layer ffn_gate_tid2eid gather) alongside inp_embd; it is a
    // per-position input like inp_tokens, not threaded sequence state.
    bool gguf_inp_tokens_dsv4_is_i32 = false;
    // GGUF only: number of kAttn nodes in the recorded graph (one KV
    // layer per node, per sequence); zero-state template for recurrent
    // named inputs recorded by the builder (gguf_state_init).
    int64_t gguf_kv_nodes = 0;
    quant::FusionStateMap gguf_state_init;
    // GGUF only: per-sequence KV + recurrent state + rewind snapshots,
    // keyed by fusion_model_seq_id. Sequences are independent; the
    // single-position graph is run once per position per sequence.
    std::map<fusion_model_seq_id, FusionSeqState> gguf_seqs;
#endif

    ~fusion_model_context() {
        if (seam != nullptr) {
            fusion_context_destroy(seam);
        }
    }
};

namespace {

// --- seq interval bookkeeping (KV completion slice) ------------------------
using seq_intervals_t = std::map<fusion_model_seq_id, std::vector<std::pair<int32_t, int32_t>>>;

// Insert one position, coalescing with neighbours. Intervals stay sorted,
// disjoint and non-adjacent (adjacent ones merge: positions are discrete).
void seq_intervals_add(seq_intervals_t & ranges, fusion_model_seq_id seq_id, int32_t pos) {
    auto & ivs = ranges[seq_id];
    size_t i = 0;
    while (i < ivs.size() && ivs[i].second + 1 < pos)
        ++i;
    if (i == ivs.size()) {
        ivs.emplace_back(pos, pos);
        return;
    }
    if (ivs[i].first > pos + 1) {
        ivs.insert(ivs.begin() + (std::ptrdiff_t) i, { pos, pos });
        return;
    }
    ivs[i].first = std::min(ivs[i].first, pos);
    ivs[i].second = std::max(ivs[i].second, pos);
    while (i + 1 < ivs.size() && ivs[i + 1].first <= ivs[i].second + 1) {
        ivs[i].second = std::max(ivs[i].second, ivs[i + 1].second);
        ivs.erase(ivs.begin() + (std::ptrdiff_t)(i + 1));
    }
}

// Remove inclusive [lo,hi] from one sequence's intervals (splitting as
// needed). Returns false when the sequence is unknown.
bool seq_intervals_remove(seq_intervals_t & ranges, fusion_model_seq_id seq_id, int32_t lo, int32_t hi) {
    auto it = ranges.find(seq_id);
    if (it == ranges.end())
        return false;
    if (hi < lo)
        return true;
    std::vector<std::pair<int32_t, int32_t>> kept;
    for (auto & [a, b] : it->second) {
        if (b < lo || a > hi) {
            kept.emplace_back(a, b);
            continue;
        }
        if (a < lo)
            kept.emplace_back(a, lo - 1);
        if (b > hi)
            kept.emplace_back(hi + 1, b);
    }
    it->second = std::move(kept);
    return true;
}

void seq_intervals_coalesce_sort(std::vector<std::pair<int32_t, int32_t>> & ivs) {
    std::sort(ivs.begin(), ivs.end());
    std::vector<std::pair<int32_t, int32_t>> out;
    for (auto & pr : ivs) {
        if (pr.first > pr.second)
            continue;
        if (!out.empty() && pr.first <= out.back().second + 1) {
            out.back().second = std::max(out.back().second, pr.second);
        } else {
            out.push_back(pr);
        }
    }
    ivs = std::move(out);
}

}  // namespace

namespace {

bool read_exact(std::ifstream & in, void * dst, size_t n) {
    return static_cast<bool>(in.read(static_cast<char *>(dst), static_cast<std::streamsize>(n)));
}

uint32_t load_u32_le(const unsigned char * p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

int64_t now_us() {
    return fusion_tensor_time_us();
}

}  // namespace

static fusion_model * load_tiny_container(const char * path, std::string * error) {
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
        // Defensive: the dispatcher only routes FTINY001-magic files here.
        return fail(std::string("unsupported model container in '") + path +
                    "': bad FTINY001 magic (expected FTINY001 tiny test container or GGUF)");
    }
    unsigned char header_bytes[32] = {};
    if (!read_exact(in, header_bytes, sizeof(header_bytes))) {
        return fail(std::string("truncated FTINY001 header in '") + path + "'");
    }
    uint32_t header[8] = {};  // n_vocab, n_embd, n_ctx_train, bos, eos, eot, eps_bits, scale_bits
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
    for (auto [name, id] :
         { std::pair<const char *, uint32_t>{ "bos_id", bos_id }, std::pair<const char *, uint32_t>{ "eos_id", eos_id },
           std::pair<const char *, uint32_t>{ "eot_id", eot_id } }) {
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

namespace {

using quant::adapters::ModelWireFile;
using quant::adapters::ModelWireTensor;
using quant::adapters::ModelWireValue;
using quant::adapters::ModelWireValueType;

// --- GGUF tensor payload decoding (shared wire dequantizer) ---
// One implementation (quant/wire_dequant.h, quant_wire_dequant) serves
// this loader and the multimodal text glue: every live GGUF wire type
// code the pinned tensor-core type table defines decodes to F32 here
// (code 26 stays I32), with arithmetic faithful to the pinned
// dequantize kernels. Removed codes (block size 0 in the pinned table)
// fail loudly by wire type code in dequantize_wire_tensor.

uint64_t wire_element_count(const ModelWireTensor & tensor, bool & ok) {
    ok = true;
    uint64_t n = 1;
    for (uint64_t dim : tensor.dimensions) {
        if (dim != 0 && n > std::numeric_limits<uint64_t>::max() / dim) {
            ok = false;
            return 0;
        }
        n *= dim;
    }
    return tensor.dimensions.empty() ? 1 : n;
}

// Decode one wire tensor to F32 (is_i32=false) or I32 (is_i32=true).
// Returns false with a named error on unsupported wire type codes,
// block-divisibility violations and payload size mismatches.
bool decode_wire_tensor(const ModelWireTensor & tensor,
                        std::vector<float> & f32_out,
                        std::vector<int32_t> & i32_out,
                        bool & is_i32,
                        std::string & error) {
    bool ok = true;
    const uint64_t elems = wire_element_count(tensor, ok);
    if (!ok) {
        error = "element count overflow from dims";
        return false;
    }
    return quant::dequantize_wire_tensor(tensor.data_type, elems, tensor.bytes.data(), tensor.bytes.size(), f32_out,
                                         i32_out, is_i32, error);
}

// Fusion-order dims {ne0..ne3} from wire-order dims (innermost first on
// the wire, so the wire list reversed is Fusion ne0..ne3).
std::array<int64_t, 4> fusion_dims_from_wire(const ModelWireTensor & tensor) {
    std::array<int64_t, 4> ne{ 1, 1, 1, 1 };
    const size_t nd = tensor.dimensions.size();
    for (size_t i = 0; i < nd && i < 4; ++i) {
        ne[i] = static_cast<int64_t>(tensor.dimensions[nd - 1 - i]);
    }
    return ne;
}

// ModelWireFile -> MetadataCapture (vocab view). Integer array kinds
// the vocab actually reads (token_type, suppress_tokens) are kept as
// i32 arrays; kinds with no capture field are skipped here and remain
// visible only through the raw wire metadata stringification.
bool build_metadata_capture(const ModelWireFile & wire, quant::MetadataCapture & capture, std::string & error) {
    using T = ModelWireValueType;
    for (const auto & [key, value] : wire.metadata) {
        switch (value.type) {
            case T::UInt8:
            case T::UInt16:
            case T::UInt32:
                capture.set_u32(key, static_cast<uint32_t>(value.unsigned_value));
                break;
            case T::Int8:
            case T::Int16:
            case T::Int32:
            case T::Int64:
                capture.set_i64(key, value.signed_value);
                break;
            case T::UInt64:
                capture.set(key, quant::MetadataEntry::make_u64(value.unsigned_value));
                break;
            case T::Float32:
                capture.set_f32(key, static_cast<float>(value.float_value));
                break;
            case T::Float64:
                capture.set(key, quant::MetadataEntry::make_f64(value.float_value));
                break;
            case T::Bool:
                capture.set_bool(key, value.bool_value);
                break;
            case T::String:
                capture.set_string(key, value.string_value);
                break;
            case T::Array:
                {
                    const T elem = value.element_type;
                    if (elem == T::String) {
                        std::vector<std::string> arr;
                        arr.reserve(value.array_value.size());
                        for (const auto & e : value.array_value) {
                            auto s = e.as_string();
                            if (!s) {
                                error = "metadata array '" + key + "' has a non-string element";
                                return false;
                            }
                            arr.push_back(std::move(*s));
                        }
                        capture.set_string_array(key, std::move(arr));
                    } else if (elem == T::Float32) {
                        std::vector<float> arr;
                        arr.reserve(value.array_value.size());
                        for (const auto & e : value.array_value) {
                            arr.push_back(static_cast<float>(e.float_value));
                        }
                        capture.set(key, quant::MetadataEntry::make_f32_array(std::move(arr)));
                    } else if (elem == T::Float64) {
                        std::vector<double> arr;
                        arr.reserve(value.array_value.size());
                        for (const auto & e : value.array_value) {
                            arr.push_back(e.float_value);
                        }
                        capture.set(key, quant::MetadataEntry::make_f64_array(std::move(arr)));
                    } else if (elem == T::Int32 || elem == T::Int16 || elem == T::Int8) {
                        std::vector<int32_t> arr;
                        arr.reserve(value.array_value.size());
                        for (const auto & e : value.array_value) {
                            arr.push_back(static_cast<int32_t>(e.signed_value));
                        }
                        capture.set(key, quant::MetadataEntry::make_i32_array(std::move(arr)));
                    } else if (elem == T::UInt32 || elem == T::UInt16 || elem == T::UInt64) {
                        std::vector<int32_t> arr;
                        arr.reserve(value.array_value.size());
                        for (const auto & e : value.array_value) {
                            if (e.unsigned_value > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
                                error = "metadata array '" + key + "' has an element exceeding int32 range";
                                return false;
                            }
                            arr.push_back(static_cast<int32_t>(e.unsigned_value));
                        }
                        capture.set(key, quant::MetadataEntry::make_i32_array(std::move(arr)));
                    } else if (elem == T::UInt8) {
                        std::vector<uint8_t> arr;
                        arr.reserve(value.array_value.size());
                        for (const auto & e : value.array_value) {
                            arr.push_back(static_cast<uint8_t>(e.unsigned_value));
                        }
                        capture.set(key, quant::MetadataEntry::make_u8_array(std::move(arr)));
                    }
                    // Other element kinds (bool arrays) have no capture
                    // field and are not read by the vocab loader.
                    break;
                }
        }
    }
    return true;
}

// ModelWireFile -> FusionFileManifest KV view (arch-loader view).
// Array kinds the manifest cannot represent and no arch loader reads
// are skipped here; the capture above retains vocab-relevant arrays.
bool build_manifest_kv(const ModelWireFile & wire, quant::FusionFileManifest & manifest, std::string & error) {
    using T = ModelWireValueType;
    using KV = quant::FusionKvValue;
    for (const auto & [key, value] : wire.metadata) {
        switch (value.type) {
            case T::UInt8:
            case T::UInt16:
            case T::UInt32:
                manifest.kv[key] = KV::make_u32(static_cast<uint32_t>(value.unsigned_value));
                break;
            case T::Int8:
            case T::Int16:
            case T::Int32:
                manifest.kv[key] = KV::make_i32(static_cast<int32_t>(value.signed_value));
                break;
            case T::UInt64:
                manifest.kv[key] = KV::make_u64(value.unsigned_value);
                break;
            case T::Int64:
                manifest.kv[key] = KV::make_i64(value.signed_value);
                break;
            case T::Float32:
                manifest.kv[key] = KV::make_f32(static_cast<float>(value.float_value));
                break;
            case T::Float64:
                manifest.kv[key] = KV::make_f64(value.float_value);
                break;
            case T::Bool:
                manifest.kv[key] = KV::make_bool(value.bool_value);
                break;
            case T::String:
                manifest.kv[key] = KV::make_str(value.string_value);
                break;
            case T::Array:
                {
                    const T elem = value.element_type;
                    if (elem == T::String) {
                        KV v;
                        v.kind = KV::Kind::kArrStr;
                        for (const auto & e : value.array_value) {
                            auto s = e.as_string();
                            if (!s) {
                                error = "metadata array '" + key + "' has a non-string element";
                                return false;
                            }
                            v.arr_str.push_back(std::move(*s));
                        }
                        manifest.kv[key] = std::move(v);
                    } else if (elem == T::UInt32) {
                        KV v;
                        v.kind = KV::Kind::kArrU32;
                        for (const auto & e : value.array_value) {
                            v.arr_u32.push_back(static_cast<uint32_t>(e.unsigned_value));
                        }
                        manifest.kv[key] = std::move(v);
                    } else if (elem == T::Int32) {
                        // Signed arrays (e.g. prism.hadamard.sign_values are
                        // legitimately -1/+1) belong in kArrI32; forcing them
                        // into kArrU32 rejected every Bonsai GGUF at load.
                        KV v;
                        v.kind = KV::Kind::kArrI32;
                        for (const auto & e : value.array_value) {
                            v.arr_i32.push_back(static_cast<int32_t>(e.signed_value));
                        }
                        manifest.kv[key] = std::move(v);
                    } else if (elem == T::Float32) {
                        KV v;
                        v.kind = KV::Kind::kArrF32;
                        for (const auto & e : value.array_value) {
                            v.arr_f32.push_back(static_cast<float>(e.float_value));
                        }
                        manifest.kv[key] = std::move(v);
                    }
                    // Other element kinds: not representable in the
                    // manifest and not read by arch loaders; skipped.
                    break;
                }
        }
    }
    return true;
}

std::string meta_value_string(const ModelWireValue & value) {
    using T = ModelWireValueType;
    char buf[64] = {};
    switch (value.type) {
        case T::UInt8:
        case T::UInt16:
        case T::UInt32:
        case T::UInt64:
            return std::to_string(value.unsigned_value);
        case T::Int8:
        case T::Int16:
        case T::Int32:
        case T::Int64:
            return std::to_string(value.signed_value);
        case T::Float32:
        case T::Float64:
            std::snprintf(buf, sizeof(buf), "%g", value.float_value);
            return buf;
        case T::Bool:
            return value.bool_value ? "true" : "false";
        case T::String:
            return value.string_value;
        case T::Array:
            return "";
    }
    return "";
}

fusion_model * load_from_model_wire(ModelWireFile & wire,
                                    uint64_t file_size,
                                    const char * path,
                                    std::string * error,
                                    const char * label,
                                    fusion_model_container_kind kind) {
    auto fail = [&](const std::string & msg) -> fusion_model * {
        if (error != nullptr) {
            *error = msg;
        }
        std::fprintf(stderr, "fusion_model_load: %s\n", msg.c_str());
        return nullptr;
    };
    quant::MetadataCapture capture;
    quant::FusionFileManifest manifest;
    std::string conv_error;
    if (!build_metadata_capture(wire, capture, conv_error)) {
        return fail(std::string(std::string(label) + " metadata in '") + path + "': " + conv_error);
    }
    if (!build_manifest_kv(wire, manifest, conv_error)) {
        return fail(std::string(std::string(label) + " metadata in '") + path + "': " + conv_error);
    }

    // Decode every tensor payload once (OPT-SRVLOAD-1). The manifest
    // records decoded types (F32/I32) so arch weight nodes match the
    // buffers the executor will be handed.
    std::unordered_map<std::string, std::vector<float>> weights_f32;
    std::unordered_map<std::string, std::vector<int32_t>> weights_i32;
    {
        std::set<std::string> seen;
        for (const auto & tensor : wire.tensors) {
            if (tensor.name.empty()) {
                return fail(std::string(std::string(label) + " tensor table in '") + path +
                            "': tensor with empty name");
            }
            if (!seen.insert(tensor.name).second) {
                return fail(std::string(std::string(label) + " tensor table in '") + path + "': duplicate tensor '" +
                            tensor.name + "'");
            }
            std::vector<float> f32_data;
            std::vector<int32_t> i32_data;
            bool is_i32 = false;
            std::string decode_error;
            if (!decode_wire_tensor(tensor, f32_data, i32_data, is_i32, decode_error)) {
                return fail(std::string(std::string(label) + " tensor '") + tensor.name + "' in '" + path +
                            "': " + decode_error);
            }
            for (float v : f32_data) {
                if (!std::isfinite(v)) {
                    return fail(std::string(std::string(label) + " tensor '") + tensor.name + "' in '" + path +
                                "': decoded F32 payload contains a non-finite value");
                }
            }
            manifest.tensors[tensor.name] = fusion_dims_from_wire(tensor);
            manifest.tensor_types[tensor.name] = is_i32 ? quant::ArchElemType::I32 : quant::ArchElemType::F32;
            if (is_i32) {
                weights_i32.emplace(tensor.name, std::move(i32_data));
            } else {
                weights_f32.emplace(tensor.name, std::move(f32_data));
            }
        }
    }

    // Resolve the arch through the catalog/registry; unsupported
    // archs fail loudly with the registry status/wave/test-tag.
    const ModelWireValue * arch_value = wire.find_metadata("general.architecture");
    auto arch_string = arch_value != nullptr ? arch_value->as_string() : std::optional<std::string>{};
    if (!arch_string) {
        return fail(std::string(std::string(label) + " metadata in '") + path +
                    "': missing general.architecture string (cannot resolve arch through the catalog)");
    }
    const std::string arch_wire = *arch_string;
    auto arch = quant::arch_from_wire_name(arch_wire);
    if (!arch) {
        return fail(std::string(std::string(label) + " arch '") + arch_wire + "' in '" + path +
                    "': unknown architecture wire name (not in the arch catalog)");
    }
    try {
        quant::ArchFactoryResult factory = quant::make_arch_model(*arch, manifest);
        if (!factory.model) {
            return fail(std::string(std::string(label) + " arch '") + arch_wire + "' in '" + path +
                        "': " + factory.error);
        }
        const quant::FusionArchHyperparams & hp = factory.model->hparams();
        const uint32_t n_ctx_train = hp.n_ctx_train;
        const uint32_t n_embd = hp.n_embd;
        const uint32_t hp_n_vocab = hp.n_vocab;
        const float norm_eps = hp.f_norm_rms_eps;
        if (n_ctx_train == 0) {
            return fail(std::string(std::string(label) + " arch '") + arch_wire + "' in '" + path +
                        "': missing metadata '" + arch_wire +
                        ".context_length' (n_ctx_train is zero; missing op: context_length metadata)");
        }
        if (hp_n_vocab == 0) {
            return fail(std::string(std::string(label) + " arch '") + arch_wire + "' in '" + path +
                        "': no vocab size (neither '" + arch_wire + ".vocab_size' nor a tokenizer.ggml.tokens list)");
        }

        // Vocab from GGUF tokenizer metadata; unsupported tokenizer
        // models/pre-tokenizer families throw by name in from_metadata.
        const std::string tokenizer_model = capture.get_string(quant::gguf_keys::kTokenizerModel);
        if (tokenizer_model.empty() || tokenizer_model == "none" || tokenizer_model == "no_vocab") {
            return fail(std::string(std::string(label) + " tokenizer model '") +
                        (tokenizer_model.empty() ? std::string("(missing)") : tokenizer_model) + "' in '" + path +
                        "': unsupported tokenizer type for server generation "
                        "(tokenizer.ggml.model names no usable text vocabulary)");
        }
        quant::Vocab vocab;
        try {
            vocab = quant::Vocab::from_metadata(capture);
        } catch (const std::exception & e) {
            return fail(std::string(std::string(label) + " tokenizer in '") + path + "': " + e.what());
        }
        if (vocab.type() == quant::VocabType::None) {
            return fail(std::string(std::string(label) + " tokenizer model '") + tokenizer_model + "' in '" + path +
                        "': unsupported tokenizer type for server generation (vocab resolves to type none)");
        }
        if (vocab.n_tokens() != hp_n_vocab) {
            return fail(std::string(std::string(label) + " vocab size mismatch for arch '") + arch_wire + "' in '" +
                        path + "': tokenizer.ggml.tokens has " + std::to_string(vocab.n_tokens()) +
                        " tokens but arch vocab_size is " + std::to_string(hp_n_vocab));
        }

        auto * model = new fusion_model();
        model->kind = kind;
        model->path = path;
        model->file_size = file_size;
        model->n_ctx_train = n_ctx_train;
        model->n_embd = static_cast<int32_t>(n_embd);
        model->norm_eps = norm_eps;
        model->arch_wire = arch_wire;
        model->arch_model = std::move(factory.model);
        model->weights_f32 = std::move(weights_f32);
        model->weights_i32 = std::move(weights_i32);
        model->vocab_obj = new fusion_model_vocab();
        model->vocab_obj->vocab = std::move(vocab);
        if (model->arch_model->tok_embd().present) {
            model->tok_embd_name = model->arch_model->tok_embd().name;
        }
        for (const auto & [key, value] : wire.metadata) {
            std::string text = meta_value_string(value);
            model->meta_entries.emplace_back(key, text);
            model->meta_by_key.emplace(key, text);
            if (key == "tokenizer.chat_template") {
                auto s = value.as_string();
                if (s) {
                    model->chat_templates.emplace("", std::move(*s));
                }
            } else if (key.rfind("tokenizer.chat_template.", 0) == 0) {
                auto s = value.as_string();
                if (s) {
                    model->chat_templates.emplace(key.substr(std::string("tokenizer.chat_template.").size()),
                                                  std::move(*s));
                }
            }
        }
        return model;
    } catch (const std::exception & e) {
        return fail(std::string(std::string(label) + " arch '") + arch_wire + "' in '" + path + "': " + e.what());
    }
}

fusion_model * load_gguf_container(const char * path, std::string * error) {
    auto fail = [&](const std::string & msg) -> fusion_model * {
        if (error != nullptr) {
            *error = msg;
        }
        std::fprintf(stderr, "fusion_model_load_gguf: %s\n", msg.c_str());
        return nullptr;
    };
    if (path == nullptr || path[0] == '\0') {
        return fail("empty model path (no GGUF container to load)");
    }
    {
        std::ifstream probe(path, std::ios::binary);
        if (!probe) {
            return fail(std::string("cannot open model file '") + path + "'");
        }
        probe.seekg(0, std::ios::end);
        if (probe.tellg() <= 0) {
            return fail(std::string("model file '") + path + "' is empty");
        }
    }
    ModelWireFile wire;
    quant::adapters::ModelWireIoResult io;
    quant::adapters::read_model_wire_file(path, wire, io);
    if (!io.ok) {
        return fail(std::string("unsupported GGUF container in '") + path + "': " + io.error);
    }
    uint64_t file_size = 0;
    {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (in) {
            file_size = static_cast<uint64_t>(in.tellg());
        }
    }
    return load_from_model_wire(wire, file_size, path, error, "GGUF", fusion_model_container_kind::kGguf);
}

// ---------------------------------------------------------------------------
// Native .quant (QUA1) loading (final wave, .quant-first slice)
//
// .quant files written by the converter tools (quant_import,
// gguf_to_quant_streaming) are FLAT: config_size=0, no shapes, no arch or
// tokenizer metadata (see their writer comments). Such files cannot boot
// a server context honestly - there is no vocabulary to tokenize with.
//
// The server therefore accepts .quant containers carrying EITHER
// (a) the FQM1 metadata envelope in the config blob:
//   config = "FQM1" (4B) || u32le json_len || JSON {
//     "format": "fusion-server-quant-v1",
//     "metadata": { GGUF-KV-compatible map: general.architecture,
//                   "<arch>.context_length", ...,
//                   tokenizer.ggml.tokens/scores/token_type, ... },
//     "tensors": { "<name>": {"dims": [wire-order dims...]} } }
// or (b) a converter-written QW01 wire section (hf-quants format,
// QUANT_FLAG_WIRE_SECTION): read_model_wire_file sniffs QUA1 magic
// and delegates to the wire reader, yielding a full ModelWireFile
// (metadata + tensor bytes + type codes) served via the exact GGUF
// arch path. Bare flat .quant files carrying NEITHER section fail
// loudly naming both missing sections.
// Tensors are read through quant::QuantReader (dequantized F32) and must
// be GGUF-named (token_embd.weight, blk.N.*, output.weight, ...); dims
// come from the envelope and are numel-validated against the payload.
// The resulting ModelWireFile flows through the exact GGUF arch path.
// ---------------------------------------------------------------------------
namespace {

bool quant_envelope_parse(const std::vector<uint8_t> & config, fusion_json & out, std::string & error) {
    if (config.size() < 8 || std::memcmp(config.data(), "FQM1", 4) != 0) {
        error =
            "missing op: .quant container metadata section: missing FQM1 metadata envelope in .quant config blob "
            "(converter-written .quant files store config_size=0 with no arch/tokenizer metadata and cannot boot a "
            "server context)";
        return false;
    }
    uint32_t json_len = 0;
    std::memcpy(&json_len, config.data() + 4, sizeof(json_len));
    if (json_len == 0 || size_t(json_len) > config.size() - 8) {
        error = "FQM1 envelope JSON length out of range";
        return false;
    }
    try {
        out = fusion_json::parse(std::string(reinterpret_cast<const char *>(config.data() + 8), size_t(json_len)));
    } catch (const std::exception & e) {
        error = std::string("FQM1 envelope JSON parse failed: ") + e.what();
        return false;
    }
    if (!out.is_object()) {
        error = "FQM1 envelope is not a JSON object";
        return false;
    }
    return true;
}

}  // namespace

fusion_model * load_quant_container(const char * path, std::string * error) {
    auto fail = [&](const std::string & msg) -> fusion_model * {
        if (error != nullptr) {
            *error = msg;
        }
        std::fprintf(stderr, "fusion_model_load_quant: %s\n", msg.c_str());
        return nullptr;
    };
    if (path == nullptr || path[0] == '\0') {
        return fail("empty model path (no .quant container to load)");
    }
    quant::QuantReader reader(path);
    if (!reader.valid()) {
        return fail(std::string("unsupported .quant container in '") + path +
                    "': QuantReader invalid (bad QUA1 magic/header)");
    }
    const std::vector<uint8_t> config = reader.read_config();
    const bool has_fqm1 = config.size() >= 4 && std::memcmp(config.data(), "FQM1", 4) == 0;
    if (!has_fqm1) {
        // Converter-written .quant files (hf-quants) carry the wire
        // section (QW01) instead of an FQM1 envelope: read the whole
        // ModelWireFile through the QUA1-sniffing wire reader and
        // serve it via the exact GGUF arch path.
        if (quant::adapters::quant_file_has_wire_section(path)) {
            ModelWireFile wire;
            quant::adapters::ModelWireIoResult io;
            quant::adapters::read_model_wire_file(path, wire, io);
            if (!io.ok) {
                return fail(std::string(".quant (QW01) wire section in '") + path + "': " + io.error);
            }
            uint64_t file_size = 0;
            {
                std::ifstream in(path, std::ios::binary | std::ios::ate);
                if (in) {
                    file_size = static_cast<uint64_t>(in.tellg());
                }
            }
            return load_from_model_wire(wire, file_size, path, error, ".quant (QW01 wire)",
                                        fusion_model_container_kind::kQuant);
        }
        return fail(std::string(".quant container in '") + path +
                    "': missing op: .quant container metadata section: no FQM1 metadata envelope in config "
                    "blob and no QW01 wire section (bare flat .quant files carry no arch/tokenizer metadata "
                    "or tensor dims and cannot boot a server context)");
    }
    fusion_json envelope;
    {
        std::string env_error;
        if (!quant_envelope_parse(config, envelope, env_error)) {
            return fail(std::string(".quant container in '") + path + "': " + env_error);
        }
    }
    if (!envelope.contains("format") || envelope.at("format").get<std::string>() != "fusion-server-quant-v1") {
        return fail(std::string(".quant container in '") + path +
                    "': unsupported envelope format tag (expected fusion-server-quant-v1)");
    }
    if (!envelope.contains("metadata") || !envelope.at("metadata").is_object()) {
        return fail(std::string(".quant container in '") + path + "': missing metadata object in envelope");
    }
    if (!envelope.contains("tensors") || !envelope.at("tensors").is_object()) {
        return fail(std::string(".quant container in '") + path + "': missing tensors object in envelope");
    }

    ModelWireFile wire;
    wire.version = 3;
    wire.alignment = 32;

    const fusion_json & meta = envelope.at("metadata");
    for (const auto & [key, value] : meta.items()) {
        ModelWireValue mv;
        if (value.is_string()) {
            mv = ModelWireValue::make_string(value.get<std::string>());
        } else if (value.is_boolean()) {
            mv = ModelWireValue::make_bool(value.get<bool>());
        } else if (value.is_number_float()) {
            mv = ModelWireValue::make_float32(static_cast<float>(value.get<double>()));
        } else if (value.is_number_integer()) {
            const int64_t v = value.get<int64_t>();
            mv = v < 0 ? ModelWireValue::make_int32(static_cast<int32_t>(v)) :
                         ModelWireValue::make_uint32(static_cast<uint32_t>(v));
        } else if (value.is_array()) {
            if (!value.empty() && value.at(0).is_string()) {
                std::vector<std::string> vals;
                for (size_t i = 0; i < value.size(); i++)
                    vals.push_back(value.at(i).get<std::string>());
                mv = ModelWireValue::make_string_array(std::move(vals));
            } else if (key.size() >= 7 && key.compare(key.size() - 7, 7, ".scores") == 0) {
                std::vector<float> vals;
                for (size_t i = 0; i < value.size(); i++)
                    vals.push_back(static_cast<float>(value.at(i).get<double>()));
                mv = ModelWireValue::make_float32_array(std::move(vals));
            } else {
                bool any_neg = false;
                for (size_t i = 0; i < value.size(); i++) {
                    if (value.at(i).is_number_integer() && value.at(i).get<int64_t>() < 0)
                        any_neg = true;
                }
                if (any_neg) {
                    std::vector<int32_t> vals;
                    for (size_t i = 0; i < value.size(); i++)
                        vals.push_back(static_cast<int32_t>(value.at(i).get<int64_t>()));
                    mv = ModelWireValue::make_int32_array(std::move(vals));
                } else {
                    std::vector<uint32_t> vals;
                    for (size_t i = 0; i < value.size(); i++)
                        vals.push_back(static_cast<uint32_t>(value.at(i).get<uint64_t>()));
                    mv = ModelWireValue::make_uint32_array(std::move(vals));
                }
            }
        } else {
            return fail(std::string(".quant envelope metadata '") + key + "' in '" + path +
                        "': unsupported JSON value kind (expected string/number/bool/array)");
        }
        wire.metadata.emplace_back(key, std::move(mv));
    }

    const fusion_json & tensors_meta = envelope.at("tensors");
    const std::vector<std::string> names = reader.tensor_names();
    for (const auto & kv : tensors_meta.items()) {
        bool found = false;
        for (const std::string & n : names) {
            if (n == kv.key()) {
                found = true;
                break;
            }
        }
        if (!found) {
            return fail(std::string(".quant envelope tensor '") + kv.key() + "' in '" + path +
                        "': not present in QuantReader tensor table");
        }
    }
    for (const std::string & name : names) {
        if (!tensors_meta.contains(name)) {
            return fail(std::string(".quant tensor '") + name + "' in '" + path + "': missing envelope dims entry");
        }
        const fusion_json & entry = tensors_meta.at(name);
        if (!entry.contains("dims") || !entry.at("dims").is_array() || entry.at("dims").empty()) {
            return fail(std::string(".quant tensor '") + name + "' in '" + path + "': envelope dims missing or empty");
        }
        ModelWireTensor tensor;
        tensor.name = name;
        tensor.data_type = 0;  // F32 (QuantReader dequantizes blocks to F32)
        uint64_t numel = 1;
        for (size_t i = 0; i < entry.at("dims").size(); i++) {
            const uint64_t d = entry.at("dims").at(i).get<uint64_t>();
            if (d == 0) {
                return fail(std::string(".quant tensor '") + name + "' in '" + path + "': zero dim in envelope");
            }
            tensor.dimensions.push_back(d);
            numel *= d;
        }
        quant::Tensor t = reader.read_tensor(name);
        if (t.numel() <= 0 || t.data<float>() == nullptr) {
            return fail(std::string(".quant tensor '") + name + "' in '" + path +
                        "': QuantReader returned an empty/undecodable tensor");
        }
        if (static_cast<uint64_t>(t.numel()) != numel) {
            return fail(std::string(".quant tensor '") + name + "' in '" + path + "': envelope dims numel " +
                        std::to_string(numel) + " != payload numel " + std::to_string(t.numel()));
        }
        tensor.bytes.resize(static_cast<size_t>(t.numel()) * sizeof(float));
        std::memcpy(tensor.bytes.data(), t.data<float>(), tensor.bytes.size());
        wire.tensors.push_back(std::move(tensor));
    }

    uint64_t file_size = 0;
    {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (in) {
            file_size = static_cast<uint64_t>(in.tellg());
        }
    }
    return load_from_model_wire(wire, file_size, path, error, ".quant (QUA1)", fusion_model_container_kind::kQuant);
}

bool quant_peek_info(const char * path,
                     uint32_t * n_ctx_train_out,
                     std::string * arch_wire_out = nullptr,
                     bool * has_chat_tmpl_out = nullptr,
                     bool * has_vision_out = nullptr,
                     bool * has_audio_out = nullptr) {
    quant::QuantReader reader(path);
    if (!reader.valid()) {
        return false;
    }
    auto clear_outs = [&]() {
        if (arch_wire_out != nullptr)
            *arch_wire_out = "";
        if (has_chat_tmpl_out != nullptr)
            *has_chat_tmpl_out = false;
        if (has_vision_out != nullptr)
            *has_vision_out = false;
        if (has_audio_out != nullptr)
            *has_audio_out = false;
    };
    auto meta_bool = [](const fusion_json & meta, const char * key) -> bool {
        return meta.contains(key) && meta.at(key).is_boolean() && meta.at(key).get<bool>();
    };
    fusion_json envelope;
    std::string env_error;
    if (!quant_envelope_parse(reader.read_config(), envelope, env_error)) {
        // No FQM1 envelope: converter-written files carry
        // arch/context/chat-template in the QW01 wire section;
        // read it through the hf-quants peek helper (metadata only,
        // no tensor materialization).
        if (quant::adapters::quant_file_has_wire_section(path)) {
            std::string arch_s;
            uint32_t ctx = 0;
            bool has_chat = false;
            if (!quant::adapters::quant_wire_peek_info(path, arch_s, ctx, has_chat)) {
                clear_outs();
                return false;
            }
            if (n_ctx_train_out != nullptr)
                *n_ctx_train_out = ctx;
            if (arch_wire_out != nullptr)
                *arch_wire_out = arch_s;
            if (has_chat_tmpl_out != nullptr)
                *has_chat_tmpl_out = has_chat;
            // vision/audio caps live in the same wire metadata
            // (clip.has_*_encoder bool keys); the peek helper does
            // not surface them, so read the wire metadata directly
            // when the caller asked.
            if (has_vision_out != nullptr || has_audio_out != nullptr) {
                ModelWireFile wire;
                quant::adapters::ModelWireIoResult io;
                quant::adapters::read_model_wire_file(path, wire, io);
                auto wire_bool = [&](const char * key) -> bool {
                    const ModelWireValue * v = wire.find_metadata(key);
                    if (v == nullptr)
                        return false;
                    if (v->type == ModelWireValueType::Bool)
                        return v->bool_value;
                    if (auto u = v->as_unsigned())
                        return *u != 0;
                    if (auto s = v->as_signed())
                        return *s != 0;
                    return false;
                };
                if (io.ok) {
                    if (has_vision_out != nullptr)
                        *has_vision_out = wire_bool("clip.has_vision_encoder");
                    if (has_audio_out != nullptr)
                        *has_audio_out = wire_bool("clip.has_audio_encoder");
                }
            }
            return true;
        }
        // Bare flat .quant: fall back to the DenseModel
        // TransformerConfig config blob (max_seq_len) when present.
        clear_outs();
        if (n_ctx_train_out != nullptr && reader.header().config_size >= sizeof(quant::TransformerConfig)) {
            auto cfg = reader.read_config();
            if (cfg.size() >= sizeof(quant::TransformerConfig)) {
                quant::TransformerConfig tc;
                std::memcpy(&tc, cfg.data(), sizeof(tc));
                if (tc.max_seq_len > 0) {
                    *n_ctx_train_out = static_cast<uint32_t>(tc.max_seq_len);
                    return true;
                }
            }
        }
        return false;
    }
    if (!envelope.contains("metadata") || !envelope.at("metadata").is_object()) {
        clear_outs();
        return false;
    }
    const fusion_json & meta = envelope.at("metadata");
    if (!meta.contains("general.architecture") || !meta.at("general.architecture").is_string()) {
        clear_outs();
        return false;
    }
    const std::string arch = meta.at("general.architecture").get<std::string>();
    const std::string key = arch + ".context_length";
    if (!meta.contains(key) || !meta.at(key).is_number()) {
        clear_outs();
        return false;
    }
    if (n_ctx_train_out != nullptr) {
        *n_ctx_train_out = static_cast<uint32_t>(meta.at(key).get<uint64_t>());
    }
    if (arch_wire_out != nullptr)
        *arch_wire_out = arch;
    if (has_chat_tmpl_out != nullptr)
        *has_chat_tmpl_out = meta.contains("tokenizer.chat_template");
    if (has_vision_out != nullptr)
        *has_vision_out = meta_bool(meta, "clip.has_vision_encoder");
    if (has_audio_out != nullptr)
        *has_audio_out = meta_bool(meta, "clip.has_audio_encoder");
    return true;
}

// Header-only GGUF peek for router/props listings: scans the KV
// section (discarding values) for general.architecture and the
// matching "<arch>.context_length"; tensor payloads are not read.
bool gguf_peek_info(const char * path,
                    uint32_t * n_ctx_train_out,
                    std::string * arch_wire_out = nullptr,
                    bool * has_chat_tmpl_out = nullptr,
                    bool * has_vision_out = nullptr,
                    bool * has_audio_out = nullptr) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    in.seekg(0, std::ios::end);
    const std::streamoff file_size = in.tellg();
    in.seekg(0, std::ios::beg);
    if (file_size < 24) {
        return false;
    }
    auto read_exact_bytes = [&](void * dst, size_t n) {
        return static_cast<bool>(in.read(static_cast<char *>(dst), static_cast<std::streamsize>(n)));
    };
    auto read_u32le = [&](uint32_t & out) {
        unsigned char b[4] = {};
        if (!read_exact_bytes(b, 4))
            return false;
        out = load_u32_le(b);
        return true;
    };
    auto read_u64le = [&](uint64_t & out) {
        unsigned char b[8] = {};
        if (!read_exact_bytes(b, 8))
            return false;
        out = 0;
        for (int i = 0; i < 8; ++i) {
            out |= static_cast<uint64_t>(b[i]) << (8 * i);
        }
        return true;
    };
    auto discard_bytes = [&](uint64_t n) {
        char scratch[8192];
        while (n > 0) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(n, sizeof(scratch)));
            if (!read_exact_bytes(scratch, chunk))
                return false;
            n -= chunk;
        }
        return true;
    };
    auto read_string_raw = [&](std::string & out, uint64_t max_len, bool keep) {
        uint64_t len = 0;
        if (!read_u64le(len))
            return false;
        if (len > max_len) {
            return discard_bytes(len) && false;  // overlong header string: peek fails closed below via keep path
        }
        out.clear();
        if (keep) {
            out.resize(static_cast<size_t>(len));
            if (len > 0 && !read_exact_bytes(out.data(), static_cast<size_t>(len)))
                return false;
        } else {
            if (!discard_bytes(len))
                return false;
        }
        return true;
    };

    char magic[4] = {};
    if (!read_exact_bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        return false;
    }
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!read_u32le(version) || !read_u64le(n_tensors) || !read_u64le(n_kv)) {
        return false;
    }
    if (version != 2 && version != 3) {
        return false;
    }
    if (n_kv > static_cast<uint64_t>(file_size) / 8 + 1) {
        return false;
    }
    std::string arch_wire;
    std::unordered_map<std::string, uint64_t> context_by_key;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint64_t key_len = 0;
        if (!read_u64le(key_len) || key_len > 4096) {
            return false;
        }
        key.resize(static_cast<size_t>(key_len));
        if (key_len > 0 && !read_exact_bytes(key.data(), static_cast<size_t>(key_len))) {
            return false;
        }
        uint32_t type = 0;
        if (!read_u32le(type)) {
            return false;
        }
        const bool want_arch = key == "general.architecture";
        if (key == "tokenizer.chat_template" && has_chat_tmpl_out != nullptr) {
            *has_chat_tmpl_out = true;
        }
        const bool want_ctx = key.size() >= 15 && key.compare(key.size() - 15, 15, ".context_length") == 0;
        const bool want_vision = key == "clip.has_vision_encoder";
        const bool want_audio = key == "clip.has_audio_encoder";
        switch (type) {
            case 7:  // bool (1 byte)
                {
                    unsigned char b = 0;
                    if (!read_exact_bytes(&b, 1))
                        return false;
                    if (want_vision && has_vision_out != nullptr)
                        *has_vision_out = b != 0;
                    if (want_audio && has_audio_out != nullptr)
                        *has_audio_out = b != 0;
                    if (want_ctx)
                        context_by_key[key] = b;
                }
                break;
            case 0:
            case 1:  // u8/i8
                if (want_ctx) {
                    unsigned char b = 0;
                    if (!read_exact_bytes(&b, 1))
                        return false;
                    context_by_key[key] = b;
                } else if (!discard_bytes(1)) {
                    return false;
                }
                break;
            case 2:
            case 3:  // u16/i16
                if (want_ctx) {
                    unsigned char b[2] = {};
                    if (!read_exact_bytes(b, 2))
                        return false;
                    context_by_key[key] = static_cast<uint64_t>(b[0]) | (static_cast<uint64_t>(b[1]) << 8);
                } else if (!discard_bytes(2)) {
                    return false;
                }
                break;
            case 4:
            case 5:
            case 6:
                {  // u32/i32/f32
                    uint32_t v = 0;
                    if (!read_u32le(v))
                        return false;
                    if (want_ctx) {
                        context_by_key[key] = v;
                    }
                    break;
                }
            case 8:  // string
                if (want_arch) {
                    if (!read_string_raw(arch_wire, 256, true)) {
                        // Overlong arch string: keep scanning is pointless.
                        return false;
                    }
                } else if (!read_string_raw(key, 1ull << 40, false)) {
                    return false;
                }
                break;
            case 9:
                {  // array
                    uint32_t elem = 0;
                    uint64_t count = 0;
                    if (!read_u32le(elem) || !read_u64le(count)) {
                        return false;
                    }
                    if (count > static_cast<uint64_t>(file_size) / 8 + 1) {
                        return false;
                    }
                    if (elem == 8) {
                        for (uint64_t j = 0; j < count; ++j) {
                            if (!read_string_raw(key, 1ull << 40, false)) {
                                return false;
                            }
                        }
                    } else {
                        uint64_t elem_size = 0;
                        switch (elem) {
                            case 0:
                            case 1:
                            case 7:
                                elem_size = 1;
                                break;
                            case 2:
                            case 3:
                                elem_size = 2;
                                break;
                            case 4:
                            case 5:
                            case 6:
                                elem_size = 4;
                                break;
                            case 10:
                            case 11:
                            case 12:
                                elem_size = 8;
                                break;
                            default:
                                return false;
                        }
                        if (count != 0 && elem_size > std::numeric_limits<uint64_t>::max() / count) {
                            return false;
                        }
                        if (!discard_bytes(count * elem_size)) {
                            return false;
                        }
                    }
                    break;
                }
            case 10:
            case 11:
            case 12:
                {  // u64/i64/f64
                    uint64_t v = 0;
                    if (!read_u64le(v))
                        return false;
                    if (want_ctx) {
                        context_by_key[key] = v;
                    }
                    break;
                }
            default:
                return false;
        }
    }
    if (n_ctx_train_out != nullptr) {
        uint64_t ctx = 0;
        auto it = context_by_key.find(arch_wire + ".context_length");
        if (it != context_by_key.end()) {
            ctx = it->second;
        } else if (!context_by_key.empty()) {
            ctx = context_by_key.begin()->second;
        }
        *n_ctx_train_out = static_cast<uint32_t>(ctx);
    }
    if (arch_wire_out != nullptr) {
        *arch_wire_out = arch_wire;
    }
    return true;
}

}  // namespace

// .quant peek (E-122): FQM1 envelope metadata when present, else
// QW01 wire-section metadata (arch/context/chat-template), else the
// bare-flat DenseModel TransformerConfig fallback (max_seq_len only).
bool fusion_model_tiny_peek_info(const char * path,
                                 uint32_t * n_ctx_train_out,
                                 std::string * arch_wire_out,
                                 bool * has_chat_tmpl_out,
                                 bool * has_vision_out,
                                 bool * has_audio_out) {
    // Header-only peek for both containers (legacy name kept): FTINY001
    // reads its fixed header; GGUF scans only the KV section.
    if (path == nullptr) {
        return false;
    }
    {
        std::ifstream probe(path, std::ios::binary);
        if (!probe) {
            return false;
        }
        char magic[8] = {};
        if (!read_exact(probe, magic, sizeof(magic))) {
            return false;
        }
        if (std::memcmp(magic, "GGUF", 4) == 0) {
            return gguf_peek_info(path, n_ctx_train_out, arch_wire_out, has_chat_tmpl_out, has_vision_out,
                                  has_audio_out);
        }
        if (std::memcmp(magic, "QUA1", 4) == 0) {
            return quant_peek_info(path, n_ctx_train_out, arch_wire_out, has_chat_tmpl_out, has_vision_out,
                                   has_audio_out);
        }
        if (std::memcmp(magic, "FTINY001", 8) != 0) {
            return false;
        }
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
    if (arch_wire_out != nullptr)
        *arch_wire_out = "";
    if (has_chat_tmpl_out != nullptr)
        *has_chat_tmpl_out = false;
    if (has_vision_out != nullptr)
        *has_vision_out = false;
    if (has_audio_out != nullptr)
        *has_audio_out = false;
    return true;
}

fusion_model * fusion_model_load_tiny(const char * path, std::string * error) {
    // Legacy entry name, now a container dispatcher: routes by magic
    // to the FTINY001 tiny loader or the general GGUF text loader.
    auto fail = [&](const std::string & msg) -> fusion_model * {
        if (error != nullptr) {
            *error = msg;
        }
        std::fprintf(stderr, "fusion_model_load_tiny: %s\n", msg.c_str());
        return nullptr;
    };
    if (path == nullptr || path[0] == '\0') {
        return fail("empty model path (no FTINY001/GGUF/.quant container to load)");
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return fail(std::string("cannot open model file '") + path + "'");
    }
    char magic[8] = {};
    const bool read_ok = static_cast<bool>(in.read(magic, sizeof(magic)));
    const std::streamsize got = in.gcount();
    if (got >= 8 && std::memcmp(magic, "FTINY001", 8) == 0) {
        return load_tiny_container(path, error);
    }
    if (got >= 4 && std::memcmp(magic, "GGUF", 4) == 0) {
        return load_gguf_container(path, error);
    }
    if (got >= 4 && std::memcmp(magic, "QUA1", 4) == 0) {
        return load_quant_container(path, error);
    }
    (void) read_ok;
    return fail(std::string("unsupported model container in '") + path +
                "': bad magic (expected FTINY001 tiny test container, GGUF, or .quant QUA1)");
}

fusion_model * fusion_model_load_gguf(const char * path, std::string * error) {
    return load_gguf_container(path, error);
}

fusion_model * fusion_model_load_quant(const char * path, std::string * error) {
    return load_quant_container(path, error);
}

fusion_model_context * fusion_model_create_context(
    fusion_model * model, uint32_t n_ctx_total, uint32_t n_ctx_seq, uint32_t n_batch, uint32_t n_ubatch) {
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
    if (model_is_arch_container(model->kind)) {
        // OPT-SRVLOAD-2: record the arch graph once per context with a
        // single-position ubatch, resolve every named weight input
        // against the decoded buffers, and fail loudly at startup for
        // graph inputs the server cannot supply.
        try {
            quant::FusionUbatch ubatch;
            ubatch.n_tokens = 1;
            ubatch.n_seq_tokens = 1;
            ubatch.n_seqs = 1;
            // Embedding-input graph recording (slice/runtime-blockers
            // embd batches): supply inp_embd rows per position; the
            // server renders gathered tok_embd rows for token batches.
            quant::FusionArchCparams cparams{};
            cparams.inp_embd = true;
            ctx->graph = model->arch_model->build_arch_graph(ubatch, cparams);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "fusion_model_create_context: GGUF arch '%s' graph build failed (arch '%s'): %s\n",
                         model->path.c_str(), model->arch_wire.c_str(), e.what());
            delete ctx;
            return nullptr;
        }
        if (ctx->graph == nullptr || !ctx->graph->t_logits.present || ctx->graph->t_logits.id < 0) {
            std::fprintf(stderr,
                         "fusion_model_create_context: GGUF arch '%s' graph for '%s' produced no logits "
                         "(missing op: text-generation logits for arch '%s')\n",
                         model->arch_wire.c_str(), model->path.c_str(), model->arch_wire.c_str());
            delete ctx;
            return nullptr;
        }
        // KV threading applies to cache attention (kAttn) only: a
        // no-cache attn node in a single-position graph would silently
        // attend to just the current token, so fail loudly by name.
        int64_t n_attn_cache_nodes = 0;
        for (const auto & node : ctx->graph->nodes()) {
            if (node.op == quant::FusionOp::kAttn) {
                ++n_attn_cache_nodes;
            } else if (node.op == quant::FusionOp::kAttnNoCache) {
                std::fprintf(stderr,
                             "fusion_model_create_context: GGUF arch '%s' graph for '%s' contains a "
                             "no-cache attn node a single-position decode cannot serve "
                             "(missing op: no-cache attn in single-position decode)\n",
                             model->arch_wire.c_str(), model->path.c_str());
                delete ctx;
                return nullptr;
            }
        }
        ctx->gguf_kv_nodes = n_attn_cache_nodes;
        for (const auto & node : ctx->graph->nodes()) {
            if (node.op != quant::FusionOp::kInput && node.op != quant::FusionOp::kWeight) {
                continue;
            }
            const std::string & name = node.output.name;
            const int64_t n_elements = node.output.n_elements();
            if (name == "inp_tokens" || name == "inp_pos" || name == "inp_tokens_dsv4") {
                if (n_elements != 1) {
                    std::fprintf(stderr,
                                 "fusion_model_create_context: GGUF single-position graph input '%s' has "
                                 "%lld elements, expected 1 (missing op: multi-token graph ubatch)\n",
                                 name.c_str(), static_cast<long long>(n_elements));
                    delete ctx;
                    return nullptr;
                }
                const bool is_i32 = node.output.type == quant::ArchElemType::I32;
                if (name == "inp_tokens") {
                    ctx->gguf_inp_token_is_i32 = is_i32;
                } else if (name == "inp_tokens_dsv4") {
                    ctx->gguf_inp_tokens_dsv4_is_i32 = is_i32;
                } else {
                    ctx->gguf_inp_pos_is_i32 = is_i32;
                }
                continue;
            }
            if (node.op == quant::FusionOp::kInput) {
                if (name == "inp_embd") {
                    // Embedding-input mode (FusionArchCparams.inp_embd):
                    // caller supplies one n_embd row per position; token
                    // batches render gathered tok_embd rows. ne0 is the
                    // embedding width, ne1 == n_tokens (1 here).
                    const int64_t n_embd_expect = model->n_embd;
                    if (node.output.ne_dim(0) != n_embd_expect || node.output.ne_dim(1) != 1) {
                        std::fprintf(stderr,
                                     "fusion_model_create_context: GGUF arch '%s' inp_embd shape "
                                     "{%lld,%lld} != {%lld,1} (missing op: embd shape)\n",
                                     model->arch_wire.c_str(), static_cast<long long>(node.output.ne_dim(0)),
                                     static_cast<long long>(node.output.ne_dim(1)),
                                     static_cast<long long>(n_embd_expect));
                        delete ctx;
                        return nullptr;
                    }
                    continue;
                }
                // Any other runtime input (e.g. rs_ids, recurrent state
                // inputs recorded via input_tensor) is sequence state:
                // zero-initialized once here and threaded between runs
                // through the executor state map. Recorder-supplied
                // per-token values other than inp_tokens/inp_pos do not
                // exist in the landed builders.
                if (node.output.type != quant::ArchElemType::F32 && node.output.type != quant::ArchElemType::I32) {
                    std::fprintf(stderr,
                                 "fusion_model_create_context: GGUF graph state input '%s' has "
                                 "unsupported type %d (executor state is F32/I32)\n",
                                 name.c_str(), static_cast<int>(node.output.type));
                    delete ctx;
                    return nullptr;
                }
                auto [state_it, state_inserted] = ctx->gguf_state_init.try_emplace(name);
                if (state_inserted) {
                    state_it->second.type = node.output.type;
                    if (node.output.type == quant::ArchElemType::I32) {
                        state_it->second.i32.assign(static_cast<size_t>(n_elements), 0);
                    } else {
                        state_it->second.f32.assign(static_cast<size_t>(n_elements), 0.0f);
                    }
                } else if (state_it->second.type != node.output.type || state_it->second.n_elements() != n_elements) {
                    std::fprintf(stderr,
                                 "fusion_model_create_context: GGUF graph state input '%s' "
                                 "recorded with inconsistent type/size across nodes\n",
                                 name.c_str());
                    delete ctx;
                    return nullptr;
                }
                continue;
            }
            auto f32_it = model->weights_f32.find(name);
            auto i32_it = model->weights_i32.find(name);
            if (f32_it != model->weights_f32.end()) {
                if (node.output.type != quant::ArchElemType::F32 ||
                    static_cast<int64_t>(f32_it->second.size()) != n_elements) {
                    std::fprintf(stderr,
                                 "fusion_model_create_context: GGUF graph weight '%s' type/size mismatch "
                                 "against decoded F32 buffer (type=%d elements=%lld)\n",
                                 name.c_str(), static_cast<int>(node.output.type),
                                 static_cast<long long>(f32_it->second.size()));
                    delete ctx;
                    return nullptr;
                }
                ctx->gguf_weight_inputs[name] =
                    quant::FusionExecutorInput{ f32_it->second.data(), static_cast<int64_t>(f32_it->second.size()) };
            } else if (i32_it != model->weights_i32.end()) {
                if (node.output.type != quant::ArchElemType::I32 ||
                    static_cast<int64_t>(i32_it->second.size()) != n_elements) {
                    std::fprintf(stderr,
                                 "fusion_model_create_context: GGUF graph weight '%s' type/size mismatch "
                                 "against decoded I32 buffer (type=%d elements=%lld)\n",
                                 name.c_str(), static_cast<int>(node.output.type),
                                 static_cast<long long>(i32_it->second.size()));
                    delete ctx;
                    return nullptr;
                }
                quant::FusionExecutorInput input;
                input.n_elements = static_cast<int64_t>(i32_it->second.size());
                input.idata = i32_it->second.data();
                ctx->gguf_weight_inputs[name] = input;
            } else {
                std::fprintf(stderr,
                             "fusion_model_create_context: GGUF arch '%s' graph requires named input '%s' "
                             "which the server loader cannot supply (missing op: named graph input '%s'; "
                             "only weights, inp_tokens, inp_tokens_dsv4, inp_embd and inp_pos are wired for single-position decode)\n",
                             model->arch_wire.c_str(), name.c_str(), name.c_str());
                delete ctx;
                return nullptr;
            }
        }
    } else {
        // OPT-SRVGEN-1: record the tiny graph once per context.
        ctx->stub_model = std::make_unique<TinyArchStub>();
        ctx->graph = std::make_unique<quant::FusionArchGraphContext>(*ctx->stub_model);
        auto x = ctx->graph->input_tensor("x", model->n_embd);
        auto w = ctx->graph->input_tensor("w", model->n_embd, model->n_vocab());
        auto y = ctx->graph->mul_mat(w, x);
        auto z = ctx->graph->rms_norm(y, model->norm_eps);
        ctx->graph->t_logits = ctx->graph->scale(ctx->graph->silu(z), model->logits_scale);
    }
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

fusion_model_seq_id batch_seq_id(const fusion_model_batch_ext * batch, int32_t i) {
    if (batch->seq_id != nullptr && batch->seq_id[i] != nullptr && batch->n_seq_id != nullptr &&
        batch->n_seq_id[i] > 0) {
        return batch->seq_id[i][0];
    }
    return 0;
}

#ifdef FUSION_SERVER_HAS_EXECUTOR

FusionSeqState make_seq_state(const fusion_model_context * ctx) {
    FusionSeqState ss;
    ss.kv.assign(static_cast<size_t>(ctx->gguf_kv_nodes), quant::FusionKvLayerState{});
    ss.state = ctx->gguf_state_init;
    ss.len = 0;
    FusionSeqSnapshot snap0;
    snap0.len = 0;
    snap0.kv = ss.kv;
    snap0.state = ss.state;
    ss.snapshots.push_back(std::move(snap0));
    return ss;
}

bool graph_has_input(const quant::FusionArchGraphContext & graph, const std::string & name) {
    for (const auto & node : graph.nodes()) {
        if (node.op == quant::FusionOp::kInput && node.output.name == name)
            return true;
    }
    return false;
}

// Gather the embedding row for `token` from the loaded F32 tok_embd
// weight tensor (token-batch rendering for inp_embd graphs; embd
// batches supply caller rows instead).
bool tok_embd_row_for(const fusion_model * model,
                      fusion_model_token token,
                      std::vector<float> & out,
                      std::string & err) {
    const int32_t n_embd = model->n_embd;
    if (token < 0 || token >= model->n_vocab()) {
        err = "token id " + std::to_string(token) + " out of vocab range";
        return false;
    }
    if (n_embd <= 0) {
        err = "n_embd <= 0";
        return false;
    }
    if (model->tok_embd_name.empty()) {
        err = "tok_embd weight tensor name unknown";
        return false;
    }
    auto it = model->weights_f32.find(model->tok_embd_name);
    if (it == model->weights_f32.end()) {
        err = "tok_embd weight tensor '" + model->tok_embd_name + "' not in loaded F32 weights";
        return false;
    }
    const size_t row = static_cast<size_t>(n_embd);
    const size_t offset = static_cast<size_t>(token) * row;
    if (it->second.size() < offset + row) {
        err = "tok_embd weight tensor '" + model->tok_embd_name + "' too small for token " + std::to_string(token);
        return false;
    }
    out.assign(it->second.begin() + (std::ptrdiff_t) offset, it->second.begin() + (std::ptrdiff_t)(offset + row));
    return true;
}

// One single-position executor run folding `pos` into per-seq `ss`.
// `embd_row` (n_embd floats) is this position's embedding input; used
// when the recorded graph has inp_embd, otherwise `token` (>=0) drives
// inp_tokens. Returns false on executor failure (already reported).
bool run_one_gguf(fusion_model_context * ctx,
                  FusionSeqState & ss,
                  fusion_model_pos pos,
                  const float * embd_row,
                  fusion_model_token token,
                  int32_t orig_i,
                  bool has_inp_embd,
                  bool has_inp_tokens,
                  bool has_inp_tokens_dsv4,
                  std::vector<float> & logits) {
    const int32_t n_embd = ctx->model->n_embd;
    auto inputs = ctx->gguf_weight_inputs;
    // LoRA per-context patched weight copies override base weights.
    for (auto & [name, patched] : ctx->lora_patched) {
        auto it = inputs.find(name);
        if (it == inputs.end())
            continue;
        it->second.data = patched.data();
        it->second.n_elements = (int64_t) patched.size();
        it->second.idata = nullptr;
    }

    // inp_pos scratch (synchronous read inside executor.run).
    ctx->gguf_inp_pos_f = static_cast<float>(pos);
    ctx->gguf_inp_pos_i = pos;
    quant::FusionExecutorInput pos_input;
    pos_input.n_elements = 1;
    pos_input.data = &ctx->gguf_inp_pos_f;
    pos_input.idata = &ctx->gguf_inp_pos_i;
    if (!ctx->gguf_inp_pos_is_i32)
        pos_input.idata = nullptr;
    inputs["inp_pos"] = pos_input;

    if (has_inp_embd) {
        quant::FusionExecutorInput embd_input;
        embd_input.n_elements = n_embd;
        embd_input.data = embd_row;
        embd_input.idata = nullptr;
        inputs["inp_embd"] = embd_input;
    } else if (has_inp_tokens) {
        ctx->gguf_inp_token_f = static_cast<float>(token);
        ctx->gguf_inp_token_i = token;
        quant::FusionExecutorInput token_input;
        token_input.n_elements = 1;
        token_input.data = &ctx->gguf_inp_token_f;
        token_input.idata = &ctx->gguf_inp_token_i;
        if (!ctx->gguf_inp_token_is_i32)
            token_input.idata = nullptr;
        inputs["inp_tokens"] = token_input;
    }
    if (has_inp_tokens_dsv4) {
        // DeepSeek4 hash layers gather expert ids from the CURRENT
        // token id via this named input; feed it per position (it is
        // not sequence state, so it must not keep its zero init).
        ctx->gguf_inp_token_f = static_cast<float>(token);
        ctx->gguf_inp_token_i = token;
        quant::FusionExecutorInput dsv4_input;
        dsv4_input.n_elements = 1;
        dsv4_input.data = &ctx->gguf_inp_token_f;
        dsv4_input.idata = &ctx->gguf_inp_token_i;
        if (!ctx->gguf_inp_tokens_dsv4_is_i32)
            dsv4_input.idata = nullptr;
        inputs["inp_tokens_dsv4"] = dsv4_input;
    }

    std::string error;
    const int64_t t0 = now_us();
    quant::FusionExecutorRunOptions opts;
    // Backend selection is explicit (never silent fallback):
    // FUSION_EXECUTOR_BACKEND=cuda|cpu|vulkan|tpu, unset/empty = cpu. The
    // executor fails loudly when a non-CPU backend is not compiled in
    // or no device is present, so requesting cuda on a CPU-only build
    // errors by name instead of silently running on CPU.
    if (const char * fusion_be = std::getenv("FUSION_EXECUTOR_BACKEND")) {
        const std::string fusion_be_str(fusion_be);
        if (fusion_be_str == "cuda") {
            opts.backend = quant::FusionExecutorBackend::Cuda;
        } else if (fusion_be_str == "vulkan") {
            opts.backend = quant::FusionExecutorBackend::Vulkan;
        } else if (fusion_be_str == "tpu") {
            opts.backend = quant::FusionExecutorBackend::Tpu;
        } else if (!fusion_be_str.empty() && fusion_be_str != "cpu") {
            std::fprintf(stderr,
                         "fusion_model_process: unknown FUSION_EXECUTOR_BACKEND '%s' (expected cpu|cuda|vulkan|tpu)\n",
                         fusion_be);
            return false;
        }
    }
    opts.state_in = &ss.state;
    opts.state_out = &ss.state;
    opts.kv_in = &ss.kv;
    opts.kv_out = &ss.kv;
    const bool ok = ctx->executor.run(*ctx->graph, inputs, logits, &error, nullptr, opts);
    ctx->t_eval_ms += static_cast<double>(now_us() - t0) / 1000.0;
    ctx->n_eval += 1;
    if (!ok) {
        ctx->executor_failed = true;
        std::fprintf(stderr,
                     "fusion_model_process: GGUF single-position executor failed at "
                     "position %d: %s\n",
                     orig_i, error.c_str());
        return false;
    }
    if (static_cast<int32_t>(logits.size()) != ctx->model->n_vocab()) {
        ctx->executor_failed = true;
        std::fprintf(stderr, "fusion_model_process: executor returned %zu logits, expected n_vocab=%d\n", logits.size(),
                     ctx->model->n_vocab());
        return false;
    }
    return true;
}

int32_t decode_batch_gguf(fusion_model_context * ctx, const fusion_model_batch_ext * batch) {
    fusion_model * model = ctx->model;
    const int32_t n_embd = model->n_embd;
    const int32_t n_vocab = model->n_vocab();
    if (ctx->executor_failed) {
        std::fprintf(stderr, "fusion_model_process: executor previously failed for this context (see first error)\n");
        return -1;
    }
    const bool have_tokens = batch->token != nullptr;
    const bool have_embd = batch->embd != nullptr;
    if (!have_tokens && !have_embd) {
        std::fprintf(stderr, "fusion_model_process: decode batch carries neither tokens nor embeddings\n");
        return -1;
    }
    if (have_embd && !have_tokens && n_embd <= 0) {
        std::fprintf(stderr, "fusion_model_process: embd batch but n_embd <= 0\n");
        return -1;
    }
    const bool has_inp_embd = graph_has_input(*ctx->graph, "inp_embd");
    const bool has_inp_tokens = graph_has_input(*ctx->graph, "inp_tokens");
    const bool has_inp_tokens_dsv4 = graph_has_input(*ctx->graph, "inp_tokens_dsv4");
    if (have_tokens && have_embd == false && !has_inp_embd && !has_inp_tokens && !has_inp_tokens_dsv4) {
        std::fprintf(stderr, "fusion_model_process: graph has neither inp_embd nor inp_tokens\n");
        return -1;
    }

    const int32_t n_tokens = batch->n_tokens;

    // Group original batch indices per sequence, preserving per-sequence
    // order; independent sequences then run sequentially (multi-seq:
    // sequential per-seq loop on the single-position graph, bitwise
    // identical to per-seq separate runs).
    std::vector<std::vector<int32_t>> groups;
    std::map<fusion_model_seq_id, size_t> seq_to_group;
    std::vector<fusion_model_seq_id> group_seqs;
    group_seqs.reserve(static_cast<size_t>(n_tokens));
    for (int32_t i = 0; i < n_tokens; ++i) {
        const fusion_model_seq_id seq_id = batch_seq_id(batch, i);
        auto [it, inserted] = seq_to_group.emplace(seq_id, groups.size());
        if (inserted) {
            groups.emplace_back();
            group_seqs.push_back(seq_id);
        }
        groups[it->second].push_back(i);
    }

    // Per-position bookkeeping + embd checks happen per group below.

    for (size_t g = 0; g < groups.size(); ++g) {
        const fusion_model_seq_id seq_id = group_seqs[g];
        const auto & idxs = groups[g];
        FusionSeqState & ss = ctx->gguf_seqs[seq_id];  // created empty if absent
        if (ss.snapshots.empty())
            ss = make_seq_state(ctx);

        // Fresh sequence on a reused context/sequence id: a batch whose
        // first position for this seq is 0 resets prior KV/state.
        const fusion_model_pos first_pos = batch->pos != nullptr ? batch->pos[idxs[0]] : idxs[0];
        if (first_pos == 0 && ss.len > 0) {
            ss = make_seq_state(ctx);
        }

        for (int32_t i : idxs) {
            const fusion_model_pos pos = batch->pos != nullptr ? batch->pos[i] : i;
            const fusion_model_token token = have_tokens ? batch->token[i] : FUSION_MODEL_TOKEN_NULL;
            const bool want_output = batch->logits == nullptr || batch->logits[i] != 0;

            seq_intervals_add(ctx->seq_ranges, seq_id, pos);
            if (token != FUSION_MODEL_TOKEN_NULL) {
                ctx->seq_last_token[seq_id] = token;
            }

            const bool token_present = have_tokens && token != FUSION_MODEL_TOKEN_NULL;
            if (token_present) {
                if (token < 0 || token >= n_vocab) {
                    std::fprintf(stderr, "fusion_model_process: token id %d out of vocab range [0,%d) at position %d\n",
                                 token, n_vocab, i);
                    return -1;
                }
            } else if (!have_embd) {
                std::fprintf(stderr, "fusion_model_process: position %d has neither token id nor embd row\n", i);
                return -1;
            }
            if (pos < 0) {
                std::fprintf(stderr, "fusion_model_process: negative position %d at batch position %d (GGUF rope)\n",
                             pos, i);
                return -1;
            }
            if (static_cast<int64_t>(pos) != ss.len) {
                std::fprintf(stderr,
                             "fusion_model_process: GGUF decode position %d at batch position %d (seq %d) does not "
                             "continue the threaded KV/state (expected %lld); missing op: KV/state rewind "
                             "or gap (start at the next sequence position or rewind with seq_rm)\n",
                             pos, i, (int) seq_id, static_cast<long long>(ss.len));
                return -1;
            }

            // Build this position's embedding row.
            std::vector<float> embd_buf;
            const float * embd_row = nullptr;
            if (have_embd) {
                // Caller-supplied raw embd rows: batch->embd is
                // n_tokens x n_embd; explicit embd wins for this
                // position (both gathered-token rows rendered by
                // fusion_common_batch::get_sub_batch and raw embd rows
                // are supported on inp_embd graphs). When a position
                // has no embd row we fall back to token gathering.
                embd_row = batch->embd + static_cast<size_t>(i) * static_cast<size_t>(n_embd);
            } else if (token_present && has_inp_embd) {
                // Gathered token rows rendered in place.
                std::string gerr;
                if (!tok_embd_row_for(model, token, embd_buf, gerr)) {
                    std::fprintf(stderr, "fusion_model_process: embd gather failed at position %d: %s\n", i,
                                 gerr.c_str());
                    return -1;
                }
                embd_row = embd_buf.data();
            }

            std::vector<float> logits;
            if (!run_one_gguf(ctx, ss, pos, embd_row, token, i, has_inp_embd, has_inp_tokens, has_inp_tokens_dsv4,
                              logits))
                return -1;

            ss.len += 1;
            FusionSeqSnapshot snap;
            snap.len = ss.len;
            snap.kv = ss.kv;
            snap.state = ss.state;
            // snapshots[k] == state after k folded positions; append in
            // order (contiguous append; rewind truncates the tail).
            ss.snapshots.push_back(std::move(snap));

            if (!want_output)
                continue;  // folded; logits not stored

            if (!fusion_context_set_logits(ctx->seam, logits.data(), n_vocab)) {
                std::fprintf(stderr, "fusion_model_process: fusion_context_set_logits rejected executor logits\n");
                return -1;
            }
            ctx->output_positions.push_back(i);
            ctx->logits_by_pos[i] = std::move(logits);
        }
    }
    return 0;
}

#endif

int32_t decode_batch_tiny(fusion_model_context * ctx, const fusion_model_batch_ext * batch) {
#ifdef FUSION_SERVER_HAS_EXECUTOR
    fusion_model * model = ctx->model;
    const int32_t n_vocab = model->n_vocab();
    const int32_t n_tokens = batch->n_tokens;
    for (int32_t i = 0; i < n_tokens; ++i) {
        const fusion_model_token token = batch->token != nullptr ? batch->token[i] : FUSION_MODEL_TOKEN_NULL;
        const fusion_model_pos pos = batch->pos != nullptr ? batch->pos[i] : i;
        const fusion_model_seq_id seq_id = batch_seq_id(batch, i);
        seq_intervals_add(ctx->seq_ranges, seq_id, pos);
        if (token != FUSION_MODEL_TOKEN_NULL)
            ctx->seq_last_token[seq_id] = token;

        const bool want_output = batch->logits == nullptr || batch->logits[i] != 0;
        if (!want_output)
            continue;
        if (token == FUSION_MODEL_TOKEN_NULL) {
            std::fprintf(stderr,
                         "fusion_model_process: embedding-input batch position %d requests logits; "
                         "missing op: embd input to the tiny executor graph (token batches only)\n",
                         i);
            return -1;
        }
        if (token < 0 || token >= n_vocab) {
            std::fprintf(stderr, "fusion_model_process: token id %d out of vocab range [0,%d) at position %d\n", token,
                         n_vocab, i);
            return -1;
        }
        if (ctx->executor_failed) {
            std::fprintf(stderr,
                         "fusion_model_process: executor previously failed for this context (see first error)\n");
            return -1;
        }
        std::unordered_map<std::string, quant::FusionExecutorInput> inputs;
        const float * embd_row =
            model->tok_embd.data() + static_cast<size_t>(token) * static_cast<size_t>(model->n_embd);
        inputs["x"] = quant::FusionExecutorInput{ embd_row, model->n_embd };
        inputs["w"] = quant::FusionExecutorInput{ model->out_w.data(), static_cast<int64_t>(model->out_w.size()) };
        std::vector<float> logits;
        std::string error;
        const int64_t t0 = now_us();
        const bool ok = ctx->executor.run(*ctx->graph, inputs, logits, &error);
        ctx->t_eval_ms += static_cast<double>(now_us() - t0) / 1000.0;
        ctx->n_eval += 1;
        if (!ok) {
            ctx->executor_failed = true;
            std::fprintf(stderr, "fusion_model_process: tiny executor graph executor failed at position %d: %s\n", i,
                         error.c_str());
            return -1;
        }
        if (static_cast<int32_t>(logits.size()) != n_vocab) {
            ctx->executor_failed = true;
            std::fprintf(stderr, "fusion_model_process: executor returned %zu logits, expected n_vocab=%d\n",
                         logits.size(), n_vocab);
            return -1;
        }
        if (!fusion_context_set_logits(ctx->seam, logits.data(), n_vocab)) {
            std::fprintf(stderr, "fusion_model_process: fusion_context_set_logits rejected executor logits\n");
            return -1;
        }
        ctx->output_positions.push_back(i);
        ctx->logits_by_pos[i] = std::move(logits);
    }
    // Embd batches on the tiny runtime are rejected by fusion_model_process
    // before dispatch; tokens==nullptr here means nothing to render.
    (void) batch;
    return 0;
#else
    (void) ctx;
    (void) batch;
    return -1;
#endif
}

int32_t decode_batch(fusion_model_context * ctx, const fusion_model_batch_ext * batch) {
    ctx->logits_by_pos.clear();
    ctx->output_positions.clear();
    ctx->last_batch_tokens.clear();
    ctx->sampled_by_pos.clear();
    if (ctx->model == nullptr || ctx->seam == nullptr) {
        std::fprintf(stderr, "fusion_model_process: DECODE on a context without a loaded model\n");
        return -1;
    }
    fusion_model * model = ctx->model;
    const bool is_gguf = model_is_arch_container(model->kind);
    ctx->last_batch_tokens.reserve(static_cast<size_t>(std::max(0, batch->n_tokens)));
    for (int32_t i = 0; i < batch->n_tokens; ++i) {
        ctx->last_batch_tokens.push_back(batch->token != nullptr ? batch->token[i] : FUSION_MODEL_TOKEN_NULL);
    }
    if (is_gguf) {
#ifdef FUSION_SERVER_HAS_EXECUTOR
        return decode_batch_gguf(ctx, batch);
#else
        std::fprintf(stderr,
                     "fusion_model_process: FusionExecutor is not compiled into this build "
                     "(QUANT_TENSOR_CORE=OFF); missing op: quant::FusionExecutor::run\n");
        return -1;
#endif
    }
    return decode_batch_tiny(ctx, batch);
}

}  // namespace

// ---------------------------------------------------------------------------
// LoRA adapters (slice/runtime-blockers)
// ---------------------------------------------------------------------------
#ifdef FUSION_SERVER_HAS_EXECUTOR
namespace {

bool lora_ends_with(const std::string & s, const std::string & suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

struct LoraMatrix {
    std::vector<float> data;  // row-major
    size_t rows = 0;          // A: rank x in ; B: out x rank
    size_t cols = 0;
};

using LoraTargetMatrices = std::map<std::string, LoraMatrix>;

bool read_lora_safetensors(const std::string & path,
                           LoraTargetMatrices & into_a,
                           LoraTargetMatrices & into_b,
                           std::string & error) {
    const std::string kA = ".lora_a", kB = ".lora_b";
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "cannot open safetensors adapter '" + path + "'";
        return false;
    }
    uint64_t header_len = 0;
    unsigned char lenbuf[8];
    if (!in.read(reinterpret_cast<char *>(lenbuf), 8)) {
        error = "truncated safetensors header length";
        return false;
    }
    for (int i = 0; i < 8; i++)
        header_len |= (uint64_t) lenbuf[i] << (8 * i);
    if (header_len == 0 || header_len > (1u << 28)) {
        error = "implausible safetensors header length";
        return false;
    }
    std::string header_text((size_t) header_len, '\0');
    if (!in.read(header_text.data(), (std::streamsize) header_len)) {
        error = "truncated safetensors header";
        return false;
    }
    const uint64_t payload_base = 8 + header_len;

    fusion_json header;
    try {
        header = fusion_json::parse(header_text);
    } catch (const std::exception & e) {
        error = std::string("safetensors JSON header: ") + e.what();
        return false;
    }
    if (!header.is_object()) {
        error = "safetensors header is not an object";
        return false;
    }

    in.seekg(0, std::ios::end);
    const std::streamoff file_size = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw((size_t) (file_size > 0 ? file_size : 0));
    if (!raw.empty() && !in.read(reinterpret_cast<char *>(raw.data()), (std::streamsize) raw.size())) {
        error = "failed reading safetensors payload";
        return false;
    }

    for (const auto & [key, info] : header.items()) {
        bool is_a = false, is_b = false;
        std::string target;
        if (lora_ends_with(key, kA)) {
            is_a = true;
            target = key.substr(0, key.size() - kA.size());
        } else if (lora_ends_with(key, kB)) {
            is_b = true;
            target = key.substr(0, key.size() - kB.size());
        } else
            continue;
        if (target.empty()) {
            error = "safetensors key '" + key + "' has empty target";
            return false;
        }
        if (!info.contains("dtype") || info.at("dtype").get<std::string>() != "F32") {
            error = "safetensors tensor '" + key + "' is not F32";
            return false;
        }
        if (!info.contains("shape") || !info.contains("data_offsets")) {
            error = "safetensors tensor '" + key + "' missing shape/data_offsets";
            return false;
        }
        std::vector<int> shape;
        try {
            shape = info.at("shape").get<std::vector<int>>();
        } catch (...) {
            error = "bad shape for '" + key + "'";
            return false;
        }
        if (shape.empty()) {
            error = "safetensors tensor '" + key + "' has empty shape";
            return false;
        }
        if (shape.size() > 2) {
            error = "safetensors tensor '" + key + "' is not a 2-D matrix";
            return false;
        }
        size_t n_elements = 1;
        for (int d : shape) {
            if (d < 0) {
                error = "negative dim";
                return false;
            }
            n_elements *= (size_t) d;
        }
        uint64_t begin_off = 0, end_off = 0;
        const auto & offs = info.at("data_offsets");
        if (offs.size() != 2) {
            error = "bad data_offsets for '" + key + "'";
            return false;
        }
        try {
            begin_off = offs.at(0).get<unsigned long long>();
            end_off = offs.at(1).get<unsigned long long>();
        } catch (...) {
            error = "bad data_offsets values for '" + key + "'";
            return false;
        }
        if (end_off < begin_off || (end_off - begin_off) != n_elements * sizeof(float)) {
            error = "safetensors tensor '" + key + "' byte length != elements*4";
            return false;
        }
        if (payload_base + end_off > raw.size()) {
            error = "safetensors tensor '" + key + "' payload out of range";
            return false;
        }
        LoraMatrix m;
        m.data.resize(n_elements);
        std::memcpy(m.data.data(), raw.data() + payload_base + begin_off, n_elements * sizeof(float));
        m.rows = (size_t) shape[0];
        m.cols = shape.size() >= 2 ? (size_t) shape[1] : 1;
        if (is_a)
            into_a[target] = std::move(m);
        else
            (void) is_b, into_b[target] = std::move(m);
    }
    return true;
}

bool read_lora_gguf(const std::string & path,
                    LoraTargetMatrices & into_a,
                    LoraTargetMatrices & into_b,
                    std::string & error) {
    const std::string kA = ".lora_a", kB = ".lora_b";
    ModelWireFile wire;
    quant::adapters::ModelWireIoResult io;
    quant::adapters::read_model_wire_file(path, wire, io);
    if (!io.ok) {
        error = "unsupported adapter container in '" + path + "': " + io.error;
        return false;
    }
    for (const auto & tensor : wire.tensors) {
        bool is_a = false, is_b = false;
        std::string target;
        if (lora_ends_with(tensor.name, kA)) {
            is_a = true;
            target = tensor.name.substr(0, tensor.name.size() - kA.size());
        } else if (lora_ends_with(tensor.name, kB)) {
            is_b = true;
            target = tensor.name.substr(0, tensor.name.size() - kB.size());
        } else
            continue;
        if (target.empty()) {
            error = "GGUF adapter key '" + tensor.name + "' has empty target";
            return false;
        }
        std::vector<float> f32;
        std::vector<int32_t> i32;
        bool is_i32 = false;
        std::string derr;
        if (!decode_wire_tensor(tensor, f32, i32, is_i32, derr)) {
            error = "GGUF adapter tensor '" + tensor.name + "': " + derr;
            return false;
        }
        if (is_i32) {
            error = "GGUF adapter tensor '" + tensor.name + "' is not F32";
            return false;
        }
        for (float v : f32) {
            if (!std::isfinite(v)) {
                error = "GGUF adapter tensor '" + tensor.name + "' has non-finite value";
                return false;
            }
        }
        LoraMatrix m;
        m.data = std::move(f32);
        const auto & dims = tensor.dimensions;
        if (dims.size() >= 2) {
            m.cols = (size_t) dims[0];
            m.rows = (size_t) dims[1];
        } else {
            m.rows = m.data.size();
            m.cols = 1;
        }
        if (m.rows * m.cols != m.data.size()) {
            error = "GGUF adapter tensor '" + tensor.name + "' shape/element mismatch";
            return false;
        }
        if (is_a)
            into_a[target] = std::move(m);
        else
            into_b[target] = std::move(m);
    }
    return true;
}

bool read_lora_adapter_file(const std::string & path,
                            LoraTargetMatrices & into_a,
                            LoraTargetMatrices & into_b,
                            std::string & error) {
    if (path.empty()) {
        error = "empty adapter path";
        return false;
    }
    {
        std::ifstream probe(path, std::ios::binary);
        if (!probe) {
            error = "cannot open adapter file '" + path + "'";
            return false;
        }
    }
    if (lora_ends_with(path, ".safetensors"))
        return read_lora_safetensors(path, into_a, into_b, error);
    return read_lora_gguf(path, into_a, into_b, error);
}

bool find_weight_matrix(const fusion_model_context * ctx,
                        const std::string & name,
                        size_t & in_dim,
                        size_t & out_dim,
                        std::vector<float> * base_out,
                        std::string & error) {
    for (const auto & node : ctx->graph->nodes()) {
        if (node.op != quant::FusionOp::kWeight || node.output.name != name)
            continue;
        if (node.output.type != quant::ArchElemType::F32) {
            error = "weight '" + name + "' is not F32";
            return false;
        }
        in_dim = (size_t) node.output.ne_dim(0);
        out_dim = (size_t) node.output.ne_dim(1);
        const size_t n = in_dim * out_dim;
        if (n == 0) {
            error = "weight '" + name + "' has zero size";
            return false;
        }
        if (base_out != nullptr) {
            auto * model = const_cast<fusion_model *>(ctx->model);
            auto it = model->weights_f32.find(name);
            if (it == model->weights_f32.end() || it->second.size() < n) {
                error = "weight '" + name + "' base F32 buffer missing/short";
                return false;
            }
            base_out->assign(it->second.begin(), it->second.begin() + (std::ptrdiff_t) n);
        }
        return true;
    }
    error = "unknown target '" + name + "': no recorded F32 weight tensor named '" + name + "'";
    return false;
}

}  // namespace

bool fusion_model_set_lora_adapters(fusion_model_context * ctx,
                                    const std::vector<fusion_model_adapter_lora> & adapters,
                                    std::string * error) {
    auto fail = [&](const std::string & msg) -> bool {
        if (error != nullptr)
            *error = msg;
        std::fprintf(stderr, "fusion_model_set_lora_adapters: %s\n", msg.c_str());
        return false;
    };
    if (ctx == nullptr)
        return fail("null context");
    if (ctx->model == nullptr || !model_is_arch_container(ctx->model->kind))
        return fail("LoRA adapters require an arch-container (GGUF/.quant) model context");
    if (ctx->graph == nullptr)
        return fail("context has no recorded graph");

    std::unordered_map<std::string, std::vector<float>> patched;

    for (const auto & adapter : adapters) {
        LoraTargetMatrices a_mats, b_mats;
        std::string err;
        if (!read_lora_adapter_file(adapter.path, a_mats, b_mats, err))
            return fail(err);
        const float scale = adapter.scale;

        for (const auto & [target, a] : a_mats) {
            auto bit = b_mats.find(target);
            if (bit == b_mats.end())
                return fail("adapter target '" + target + "': .lora_a present but .lora_b missing");
            const LoraMatrix & b = bit->second;
            size_t in_dim = 0, out_dim = 0;
            std::vector<float> base;
            std::string werr;
            if (!find_weight_matrix(ctx, target, in_dim, out_dim, &base, werr))
                return fail(werr);
            if (a.cols != in_dim)
                return fail("adapter target '" + target + "': A cols " + std::to_string(a.cols) + " != in " +
                            std::to_string(in_dim));
            if (b.rows != out_dim)
                return fail("adapter target '" + target + "': B rows " + std::to_string(b.rows) + " != out " +
                            std::to_string(out_dim));
            if (a.rows != b.cols)
                return fail("adapter target '" + target + "': rank mismatch A.rows=" + std::to_string(a.rows) +
                            " B.cols=" + std::to_string(b.cols));
            const size_t rank = a.rows;
            if (a.data.size() != rank * in_dim)
                return fail("adapter target '" + target + "': A element count mismatch");
            if (b.data.size() != out_dim * rank)
                return fail("adapter target '" + target + "': B element count mismatch");

            std::vector<float> merged;
            auto pit = patched.find(target);
            merged = (pit != patched.end()) ? pit->second : base;
            // W' = W + scale * B@A ; W row-major out x in ; A rank x in ; B out x rank
            for (size_t r = 0; r < out_dim; r++) {
                for (size_t c = 0; c < in_dim; c++) {
                    float acc = 0.0f;
                    for (size_t k = 0; k < rank; k++)
                        acc += b.data[r * rank + k] * a.data[k * in_dim + c];
                    merged[r * in_dim + c] += scale * acc;
                }
            }
            patched[target] = std::move(merged);
        }
        for (const auto & [target, b] : b_mats) {
            (void) b;
            if (a_mats.find(target) == a_mats.end())
                return fail("adapter target '" + target + "': .lora_b present but .lora_a missing");
        }
    }

    // The server re-asserts the slot's adapter list before every batch
    // (including the common empty list); an unchanged set must not
    // invalidate per-seq KV/recurrent state.
    if (patched == ctx->lora_patched)
        return true;

    ctx->lora_patched = std::move(patched);
    ctx->gguf_seqs.clear();
    ctx->seq_ranges.clear();
    ctx->seq_last_token.clear();
    ctx->logits_by_pos.clear();
    ctx->output_positions.clear();
    return true;
}

bool fusion_model_context_has_lora_patched(const fusion_model_context * ctx) {
    return ctx != nullptr && !ctx->lora_patched.empty();
}
#else
bool fusion_model_set_lora_adapters(fusion_model_context *,
                                    const std::vector<fusion_model_adapter_lora> &,
                                    std::string * error) {
    if (error != nullptr)
        *error = "LoRA adapters require FUSION_SERVER_HAS_EXECUTOR";
    return false;
}

bool fusion_model_context_has_lora_patched(const fusion_model_context *) {
    return false;
}
#endif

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

int32_t
fusion_model_process(fusion_model_context * ctx, fusion_model_process_type type, fusion_model_batch_ext * batch) {
    if (ctx == nullptr || batch == nullptr) {
        std::fprintf(stderr, "fusion_model_process: null context/batch\n");
        return -1;
    }
    if (type != FUSION_MODEL_PROCESS_TYPE_DECODE) {
        std::fprintf(stderr,
                     "fusion_model_process: ENCODE batches are not supported by this runtime "
                     "(missing op: encode graph); only DECODE token batches run\n");
        return -1;
    }
    if (batch->n_tokens <= 0) {
        std::fprintf(stderr, "fusion_model_process: empty decode batch\n");
        return -1;
    }
    if (batch->token == nullptr && batch->embd != nullptr) {
        // Embedding-input batch: raw per-position embedding rows.
        // Supported on GGUF embedding-input graphs (inp_embd); the tiny
        // runtime has no embd input.
        if (ctx->model == nullptr || !model_is_arch_container(ctx->model->kind)) {
            std::fprintf(stderr,
                         "fusion_model_process: embedding-input batch; only arch-container (GGUF/.quant) inp_embd "
                         "graphs accept embd rows\n");
            return -1;
        }
    } else if (batch->token == nullptr) {
        std::fprintf(stderr, "fusion_model_process: decode batch carries neither tokens nor embeddings\n");
        return -1;
    }
    return decode_batch(ctx, batch);
}

void fusion_model_synchronize(fusion_model_context *) {
    // CPU executor runs are synchronous by construction.
}

uint32_t fusion_model_n_ctx(const fusion_model_context * ctx) {
    return ctx ? ctx->n_ctx_total : 0;
}
uint32_t fusion_model_n_ctx_seq(const fusion_model_context * ctx) {
    return ctx ? ctx->n_ctx_seq : 0;
}
uint32_t fusion_model_n_batch(const fusion_model_context * ctx) {
    return ctx ? ctx->n_batch : 0;
}
uint32_t fusion_model_n_ubatch(const fusion_model_context * ctx) {
    return ctx ? ctx->n_ubatch : 0;
}
uint32_t fusion_model_n_rs_seq(const fusion_model_context *) {
    return 0;
}
const fusion_model * fusion_model_get_model(const fusion_model_context * ctx) {
    return ctx ? ctx->model : nullptr;
}
const char * fusion_model_model_path(const fusion_model * model) {
    return model ? model->path.c_str() : "";
}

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

static float * model_tok_embd_row(fusion_model * model, fusion_model_token token) {
    // Read-only embedding row for a token (callers must not mutate it).
    if (model == nullptr || token < 0 || token >= model->n_vocab() || model->n_embd <= 0) {
        return nullptr;
    }
    const size_t row = static_cast<size_t>(model->n_embd);
    const size_t offset = static_cast<size_t>(token) * row;
    if (model_is_arch_container(model->kind)) {
        if (model->arch_model == nullptr || !model->arch_model->tok_embd().present) {
            return nullptr;
        }
        auto it = model->weights_f32.find(model->tok_embd_name);
        if (it == model->weights_f32.end() || offset + row > it->second.size()) {
            return nullptr;
        }
        return it->second.data() + offset;
    }
    if (offset + row > model->tok_embd.size()) {
        return nullptr;
    }
    return model->tok_embd.data() + offset;
}

static int32_t copy_meta_text(const std::string & text, char * buf, size_t buf_size) {
    if (buf == nullptr || buf_size == 0) {
        return 0;
    }
    const size_t copy = std::min(text.size(), buf_size - 1);
    std::memcpy(buf, text.data(), copy);
    buf[copy] = '\0';
    return static_cast<int32_t>(copy);
}

float * fusion_model_get_embeddings_ith(fusion_model_context * ctx, int32_t i) {
    if (ctx == nullptr || ctx->model == nullptr || i < 0 || static_cast<size_t>(i) >= ctx->last_batch_tokens.size()) {
        return nullptr;
    }
    const fusion_model_token token = ctx->last_batch_tokens[static_cast<size_t>(i)];
    return model_tok_embd_row(ctx->model, token);
}

float * fusion_model_get_embeddings_seq(fusion_model_context * ctx, fusion_model_seq_id seq_id) {
    if (ctx == nullptr || ctx->model == nullptr) {
        return nullptr;
    }
    auto it = ctx->seq_last_token.find(seq_id);
    if (it == ctx->seq_last_token.end()) {
        return nullptr;
    }
    return model_tok_embd_row(ctx->model, it->second);
}

float * fusion_model_get_embeddings_pool_span(fusion_model_context *, int32_t) {
    return nullptr;  // pooling spans do not exist in the tiny graph
}

fusion_model_token * fusion_model_get_sampled_candidates_ith(fusion_model_context *, int32_t) {
    // No backend-sampled candidate list: callers fall back to scanning
    // the full logit row (see fusion_server_get_token_probabilities).
    return nullptr;
}

uint32_t fusion_model_get_sampled_logits_count_ith(fusion_model_context * ctx, int32_t i) {
    return fusion_model_get_logits_ith(ctx, i) != nullptr && ctx->model != nullptr ?
               static_cast<uint32_t>(ctx->model->n_vocab()) :
               0;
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

bool fusion_model_get_causal_attn(const fusion_model_context *) {
    return true;
}
fusion_model_pooling_type fusion_model_get_pooling_type(const fusion_model_context *) {
    return FUSION_MODEL_POOLING_TYPE_NONE;
}

int32_t fusion_model_detokenize(const fusion_model_vocab * vocab,
                                const fusion_model_token * tokens,
                                int32_t n_tokens,
                                char * text,
                                int32_t text_len_max,
                                bool remove_special,
                                bool) {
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
    // a required size that does not fit int32_t can only come from a malformed
    // vocab with oversized token pieces; report overflow instead of wrapping
    if (out.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return std::numeric_limits<int32_t>::min();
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
    if (uses_arch_graph(ctx->model->kind)) {
        size_t bytes = 0;
        for (const auto & [name, values] : ctx->model->weights_f32) {
            (void) name;
            bytes += values.size() * sizeof(float);
        }
        for (const auto & [name, values] : ctx->model->weights_i32) {
            (void) name;
            bytes += values.size() * sizeof(int32_t);
        }
        data.model = bytes;
    } else {
        data.model = (ctx->model->tok_embd.size() + ctx->model->out_w.size()) * sizeof(float);
    }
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

bool fusion_model_batch_ext_set_pool_span_type(fusion_model_batch_ext * batch,
                                               int32_t span,
                                               fusion_model_pool_span_type type) {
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
    return vocab != nullptr && token >= 0 && token < static_cast<fusion_model_token>(vocab->vocab.n_tokens()) &&
           vocab->vocab.is_control(token);
}

bool fusion_model_vocab_is_eog(const fusion_model_vocab * vocab, fusion_model_token token) {
    return vocab != nullptr && token >= 0 && token < static_cast<fusion_model_token>(vocab->vocab.n_tokens()) &&
           vocab->vocab.is_eog(token);
}

int32_t fusion_model_vocab_n_tokens(const fusion_model_vocab * vocab) {
    return vocab ? static_cast<int32_t>(vocab->vocab.n_tokens()) : 0;
}

enum fusion_model_vocab_type fusion_model_vocab_type(const fusion_model_vocab * vocab) {
    if (vocab == nullptr) {
        return FUSION_MODEL_VOCAB_TYPE_NONE;
    }
    // Exhaustive over quant::VocabType, using the same session routing
    // as Vocab::tokenize (src/tokenizer/vocab.cpp): Wpm (bert session),
    // Ugm (t5 session), Rwkv (rwkv session), Plamo2/Plamo3 (plamo
    // session). Every landed session maps explicitly; a future
    // VocabType value re-triggers -Wswitch instead of silently
    // reporting NONE.
    switch (vocab->vocab.type()) {
        case quant::VocabType::Spm:
            return FUSION_MODEL_VOCAB_TYPE_SPM;
        case quant::VocabType::Bpe:
            return FUSION_MODEL_VOCAB_TYPE_BPE;
        case quant::VocabType::Wpm:
            return FUSION_MODEL_VOCAB_TYPE_WPM;
        case quant::VocabType::Ugm:
            return FUSION_MODEL_VOCAB_TYPE_UGM;
        case quant::VocabType::Rwkv:
            return FUSION_MODEL_VOCAB_TYPE_RWKV;
        case quant::VocabType::Plamo2:
            return FUSION_MODEL_VOCAB_TYPE_PLAMO2;
        case quant::VocabType::Plamo3:
            return FUSION_MODEL_VOCAB_TYPE_PLAMO3;
        case quant::VocabType::None:
            return FUSION_MODEL_VOCAB_TYPE_NONE;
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
int32_t fusion_model_model_n_embd(const fusion_model * model) {
    return model ? model->n_embd : 0;
}
int32_t fusion_model_model_n_embd_inp(const fusion_model * model) {
    return model ? model->n_embd : 0;
}
int32_t fusion_model_model_n_embd_out(const fusion_model * model) {
    if (model == nullptr) {
        return 0;
    }
    if (model_is_arch_container(model->kind) && model->arch_model != nullptr) {
        return static_cast<int32_t>(model->arch_model->hparams().n_embd_out());
    }
    return model->n_embd;
}
uint64_t fusion_model_model_n_params(const fusion_model * model) {
    if (model == nullptr) {
        return 0;
    }
    if (model_is_arch_container(model->kind)) {
        return model->n_params_gguf();
    }
    return static_cast<uint64_t>(model->tok_embd.size() + model->out_w.size());
}
uint32_t fusion_model_model_n_cls_out(const fusion_model *) {
    return 0;
}
int32_t fusion_model_model_n_swa(const fusion_model *) {
    return 0;
}
uint64_t fusion_model_model_size(const fusion_model * model) {
    return model ? model->file_size : 0;
}
fusion_model_ftype fusion_model_model_ftype(const fusion_model *) {
    return FUSION_MODEL_FTYPE_ALL_F32;
}

const char * fusion_model_ftype_name(fusion_model_ftype ftype) {
    switch (ftype) {
        case FUSION_MODEL_FTYPE_ALL_F32:
            return "allF32";
        case FUSION_MODEL_FTYPE_MOSTLY_F16:
            return "mostlyF16";
        case FUSION_MODEL_FTYPE_MOSTLY_Q4_0:
            return "mostlyQ4_0";
        case FUSION_MODEL_FTYPE_MOSTLY_Q4_1:
            return "mostlyQ4_1";
        case FUSION_MODEL_FTYPE_MOSTLY_Q5_0:
            return "mostlyQ5_0";
        case FUSION_MODEL_FTYPE_MOSTLY_Q5_1:
            return "mostlyQ5_1";
        case FUSION_MODEL_FTYPE_MOSTLY_Q8_0:
            return "mostlyQ8_0";
        default:
            return "unknown";
    }
}

bool fusion_model_model_is_hybrid(const fusion_model *) {
    return false;
}
bool fusion_model_model_is_recurrent(const fusion_model *) {
    return false;
}
// GGUF metadata surface: ordered stringified entries captured at load.
// The tiny container carries no metadata, so count stays 0 there.
int32_t fusion_model_model_meta_count(const fusion_model * model) {
    return model != nullptr ? static_cast<int32_t>(model->meta_entries.size()) : 0;
}
int32_t fusion_model_model_meta_key_by_index(const fusion_model * model, int32_t i, char * buf, size_t buf_size) {
    if (model == nullptr || i < 0 || static_cast<size_t>(i) >= model->meta_entries.size()) {
        return -1;
    }
    return copy_meta_text(model->meta_entries[static_cast<size_t>(i)].first, buf, buf_size);
}
int32_t fusion_model_model_meta_val_str(const fusion_model * model, const char * key, char * buf, size_t buf_size) {
    if (model == nullptr || key == nullptr) {
        return -1;
    }
    auto it = model->meta_by_key.find(key);
    if (it == model->meta_by_key.end()) {
        if (buf != nullptr && buf_size > 0) {
            buf[0] = '\0';
        }
        return 0;
    }
    return copy_meta_text(it->second, buf, buf_size);
}
int32_t fusion_model_model_meta_val_str_by_index(const fusion_model * model, int32_t i, char * buf, size_t buf_size) {
    if (model == nullptr || i < 0 || static_cast<size_t>(i) >= model->meta_entries.size()) {
        return -1;
    }
    return copy_meta_text(model->meta_entries[static_cast<size_t>(i)].second, buf, buf_size);
}
// Chat templates come from GGUF tokenizer.chat_template metadata
// (default "" entry, or a named ".<name>" variant). The tiny
// container carries none; nullptr is the documented "absent" answer.
const char * fusion_model_model_chat_template(const fusion_model * model, const char * name) {
    if (model == nullptr) {
        return nullptr;
    }
    if (name != nullptr && name[0] != '\0') {
        auto named = model->chat_templates.find(name);
        if (named != model->chat_templates.end()) {
            return named->second.c_str();
        }
        if (std::string(name) != "chatml") {
            return nullptr;
        }
    }
    auto it = model->chat_templates.find("");
    return it != model->chat_templates.end() ? it->second.c_str() : nullptr;
}
const char * fusion_model_model_decision_label(const fusion_model *, uint32_t) {
    return nullptr;
}

#ifdef FUSION_SERVER_HAS_EXECUTOR
namespace {

// GGUF per-seq removal/rewind. Supported exactly:
//   - remove-nothing no-ops (return true, state untouched)
//   - full removal [..,..] of every folded position (reset per-seq to
//     the pristine snapshot[0])
//   - suffix rewind [p0, end): restore per-seq KV + recurrent state +
//     length from snapshot[p0]; snapshots past p0 are dropped
// Head removal (removing an already-folded prefix while keeping later
// positions) and interior removal are NOT supported: on recurrent
// archs earlier state can never be re-derived, and snapshot restore
// only rewinds to a kept prefix. They return false rather than
// silently clearing anything.
bool gguf_seq_rm(fusion_model_context * ctx, fusion_model_seq_id seq_id, fusion_model_pos p0, fusion_model_pos p1) {
    auto sit = ctx->gguf_seqs.find(seq_id);
    const int64_t cur_len = sit != ctx->gguf_seqs.end() ? sit->second.len : 0;

    const int32_t lo = p0 < 0 ? 0 : p0;  // inclusive lower (position space)
    int32_t hi;                          // inclusive upper
    if (p1 < 0) {
        hi = cur_len > 0 ? static_cast<int32_t>(cur_len) - 1 : -1;  // through last
    } else {
        hi = p1 - 1;  // shim p1 is exclusive
    }
    const bool clamped_hi_ok = hi >= lo;
    const bool hi_in_range = hi >= 0 && hi <= cur_len - 1;
    const bool lo_in_range = lo >= 0 && lo <= cur_len - 1;
    const bool removes_nothing = !clamped_hi_ok || !hi_in_range || !lo_in_range || cur_len == 0;

    if (removes_nothing) {
        if (cur_len == 0) {
            // Nothing folded; drop any stray interval/per-seq tracking
            // for an open-ended full reset.
            if (p0 < 0 && p1 < 0) {
                ctx->seq_ranges.erase(seq_id);
                ctx->seq_last_token.erase(seq_id);
                ctx->gguf_seqs.erase(seq_id);
            }
            // partial removals on an empty seq remove nothing.
        }
        return true;
    }

    const bool suffix = hi >= cur_len - 1;  // remove through the last folded position
    const bool full = suffix && lo == 0;    // remove everything

    if (!suffix) {
        // head removal (lo==0, hi<len-1) or interior (0<lo, hi<len-1):
        // cannot re-derive recurrent/KV state; refuse, change nothing.
        return false;
    }

    if (full) {
        ctx->seq_ranges.erase(seq_id);
        ctx->seq_last_token.erase(seq_id);
        ctx->gguf_seqs.erase(seq_id);
        return true;
    }

    // Suffix rewind: restore snapshot[lo]; drop snapshots past lo.
    FusionSeqState & ss = sit->second;
    const int64_t keep = lo;  // number of positions kept (restore point)
    // snapshots[k] == state after k folded positions; snapshots[0..len]
    // always present for every seq.
    FusionSeqSnapshot snap = ss.snapshots[(size_t) keep];  // copy; then truncate
    ss.snapshots.resize((size_t) keep + 1);
    ss.kv = snap.kv;
    ss.state = snap.state;
    ss.len = snap.len;

    auto & ranges = ctx->seq_ranges[seq_id];
    ranges.clear();
    if (keep > 0)
        ranges.emplace_back(0, (int32_t) keep - 1);
    // seq_last_token for the truncated prefix cannot be recovered
    // cheaply; drop it (affects sampling bookkeeping only, not KV).
    ctx->seq_last_token.erase(seq_id);
    return true;
}

}  // namespace
#endif

bool fusion_model_memory_seq_rm(fusion_model_memory_t mem,
                                fusion_model_seq_id seq_id,
                                fusion_model_pos p0,
                                fusion_model_pos p1) {
    if (mem == nullptr || mem->ctx == nullptr) {
        return false;
    }
#ifdef FUSION_SERVER_HAS_EXECUTOR
    if (mem->ctx->model != nullptr && model_is_arch_container(mem->ctx->model->kind)) {
        return gguf_seq_rm(mem->ctx, seq_id, p0, p1);
    }
#endif
    // Non-GGUF containers: coalesced interval sets (interior removals
    // split correctly; the previous single {min,max} pair dropped the
    // high part silently).
    const int32_t lo = p0 < 0 ? std::numeric_limits<int32_t>::min() : p0;
    const int32_t hi =
        p1 < 0 ? std::numeric_limits<int32_t>::max() : (p1 == std::numeric_limits<int32_t>::min() ? p1 : p1 - 1);
    if (!seq_intervals_remove(mem->ctx->seq_ranges, seq_id, lo, hi)) {
        return false;
    }
    // Open-ended full removal already handled above; partial removals
    // were applied to the interval set by seq_intervals_remove.
    return true;
}

void fusion_model_memory_seq_add(fusion_model_memory_t mem,
                                 fusion_model_seq_id seq_id,
                                 fusion_model_pos p0,
                                 fusion_model_pos p1,
                                 fusion_model_pos delta) {
    if (mem == nullptr || mem->ctx == nullptr || delta == 0) {
        return;
    }
    auto it = mem->ctx->seq_ranges.find(seq_id);
    if (it == mem->ctx->seq_ranges.end()) {
        return;
    }
    // Shift only the [p0,p1) part (open-ended negatives), splitting
    // intervals at the bounds, then re-coalesce.
    const int32_t lo = p0 < 0 ? std::numeric_limits<int32_t>::min() : p0;
    const int32_t hi = p1 < 0 ? std::numeric_limits<int32_t>::max() : p1 - 1;
    std::vector<std::pair<int32_t, int32_t>> out;
    for (auto & [a, b] : it->second) {
        const int32_t sa = std::max(a, lo);
        const int32_t sb = std::min(b, hi);
        if (sa > sb) {
            out.emplace_back(a, b);
            continue;
        }
        if (a < sa)
            out.emplace_back(a, sa - 1);
        out.emplace_back(sa + delta, sb + delta);
        if (b > sb)
            out.emplace_back(sb + 1, b);
    }
    seq_intervals_coalesce_sort(out);
    it->second = std::move(out);
}

bool fusion_model_memory_seq_cp(fusion_model_memory_t mem,
                                fusion_model_seq_id seq_id_src,
                                fusion_model_seq_id seq_id_dst,
                                fusion_model_pos p0,
                                fusion_model_pos p1) {
    if (mem == nullptr || mem->ctx == nullptr) {
        return false;
    }
    auto it = mem->ctx->seq_ranges.find(seq_id_src);
    if (it == mem->ctx->seq_ranges.end()) {
        return false;
    }
    const int32_t lo = p0 < 0 ? std::numeric_limits<int32_t>::min() : p0;
    const int32_t hi = p1 < 0 ? std::numeric_limits<int32_t>::max() : p1 - 1;
    std::vector<std::pair<int32_t, int32_t>> clipped;
    for (auto & [a, b] : it->second) {
        const int32_t ca = std::max(a, lo);
        const int32_t cb = std::min(b, hi);
        if (ca <= cb)
            clipped.emplace_back(ca, cb);
    }
    if (clipped.empty()) {
        return false;
    }
    mem->ctx->seq_ranges[seq_id_dst] = std::move(clipped);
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
    auto it = mem->ctx->seq_ranges.find(seq_id);
    if (it == mem->ctx->seq_ranges.end() || it->second.empty()) {
        return -1;
    }
    return it->second.front().first;
}

fusion_model_pos fusion_model_memory_seq_pos_max(fusion_model_memory_t mem, fusion_model_seq_id seq_id) {
    if (mem == nullptr || mem->ctx == nullptr) {
        return -1;
    }
    auto it = mem->ctx->seq_ranges.find(seq_id);
    if (it == mem->ctx->seq_ranges.end() || it->second.empty()) {
        return -1;
    }
    return it->second.back().second;
}

bool fusion_model_memory_can_shift(fusion_model_memory_t) {
    return false;
}

#ifdef FUSION_SERVER_HAS_EXECUTOR
namespace {

// --- per-seq state serialization (recurrent + KV + snapshots) ----------
// Little-endian self-describing blob. Round trip preserves every byte:
// per-position snapshots, KV cache, recurrent named state, lengths.
constexpr uint32_t FUSION_SEQ_BLOB_MAGIC = 0x31515346u;  // 'FSQ1'
constexpr uint32_t FUSION_STATE_F32 = 0;
constexpr uint32_t FUSION_STATE_I32 = 1;

struct BlobWriter {
    std::vector<uint8_t> out;
    void u32(uint32_t v) {
        for (int i = 0; i < 4; i++)
            out.push_back((uint8_t) ((v >> (8 * i)) & 0xff));
    }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; i++)
            out.push_back((uint8_t) ((v >> (8 * i)) & 0xff));
    }
    void i64(int64_t v) {
        uint64_t u;
        std::memcpy(&u, &v, 8);
        u64(u);
    }
    void bytes(const void * p, size_t n) {
        const uint8_t * b = static_cast<const uint8_t *>(p);
        out.insert(out.end(), b, b + n);
    }
    void f32s(const std::vector<float> & v) { bytes(v.data(), v.size() * sizeof(float)); }
    void i32s(const std::vector<int32_t> & v) { bytes(v.data(), v.size() * sizeof(int32_t)); }
};

struct BlobReader {
    const uint8_t * p;
    size_t n;
    size_t off = 0;
    bool ok = true;
    bool u32(uint32_t & v) {
        if (off + 4 > n) {
            ok = false;
            return false;
        }
        v = 0;
        for (int i = 0; i < 4; i++)
            v |= (uint32_t) p[off + i] << (8 * i);
        off += 4;
        return true;
    }
    bool u64(uint64_t & v) {
        if (off + 8 > n) {
            ok = false;
            return false;
        }
        v = 0;
        for (int i = 0; i < 8; i++)
            v |= (uint64_t) p[off + i] << (8 * i);
        off += 8;
        return true;
    }
    bool i64(int64_t & v) {
        uint64_t u = 0;
        if (!u64(u))
            return false;
        std::memcpy(&v, &u, 8);
        return true;
    }
    bool bytes(void * dst, size_t len) {
        if (off + len > n) {
            ok = false;
            return false;
        }
        std::memcpy(dst, p + off, len);
        off += len;
        return true;
    }
    bool f32s(std::vector<float> & v, uint64_t count) {
        if (count > (uint64_t) ((n - std::min(off, n)) / sizeof(float))) {
            ok = false;
            return false;
        }
        v.resize((size_t) count);
        bytes(v.data(), v.size() * sizeof(float));
        return ok;
    }
    bool i32s(std::vector<int32_t> & v, uint64_t count) {
        if (count > (uint64_t) ((n - std::min(off, n)) / sizeof(int32_t))) {
            ok = false;
            return false;
        }
        v.resize((size_t) count);
        bytes(v.data(), v.size() * sizeof(int32_t));
        return ok;
    }
};

void blob_write_kv(BlobWriter & w, const quant::FusionKvCache & kv) {
    w.u64((uint64_t) kv.size());
    for (const auto & layer : kv) {
        w.i64(layer.head_dim);
        w.i64(layer.n_head_kv);
        w.i64(layer.n_tokens);
        w.u64((uint64_t) layer.k.size());
        w.f32s(layer.k);
        w.u64((uint64_t) layer.v.size());
        w.f32s(layer.v);
    }
}
bool blob_read_kv(BlobReader & r, quant::FusionKvCache & kv) {
    uint64_t n_layers = 0;
    if (!r.u64(n_layers))
        return false;
    kv.clear();
    kv.reserve((size_t) n_layers);
    for (uint64_t li = 0; li < n_layers; li++) {
        quant::FusionKvLayerState layer;
        int64_t head_dim = 0, n_head_kv = 0, n_tokens = 0;
        if (!r.i64(head_dim) || !r.i64(n_head_kv) || !r.i64(n_tokens))
            return false;
        layer.head_dim = head_dim;
        layer.n_head_kv = n_head_kv;
        layer.n_tokens = n_tokens;
        uint64_t klen = 0, vlen = 0;
        if (!r.u64(klen))
            return false;
        if (!r.f32s(layer.k, klen))
            return false;
        if (!r.u64(vlen))
            return false;
        if (!r.f32s(layer.v, vlen))
            return false;
        // Blob format stores only head_dim (K); derive the decoupled
        // value head dim from the V payload size (0 = follows head_dim).
        if (n_tokens > 0 && n_head_kv > 0) {
            const uint64_t per_token = static_cast<uint64_t>(n_head_kv) * static_cast<uint64_t>(n_tokens);
            if (per_token == 0 || vlen % per_token != 0)
                return false;
            layer.head_dim_v = static_cast<int64_t>(vlen / per_token);
        }
        kv.push_back(std::move(layer));
    }
    return true;
}

void blob_write_state(BlobWriter & w, const quant::FusionStateMap & state) {
    w.u64((uint64_t) state.size());
    for (const auto & [name, tensor] : state) {
        w.u32((uint32_t) name.size());
        w.bytes(name.data(), name.size());
        const bool is_i32 = tensor.type == quant::ArchElemType::I32;
        w.u32(is_i32 ? FUSION_STATE_I32 : FUSION_STATE_F32);
        w.u64((uint64_t) tensor.n_elements());
        if (is_i32)
            w.i32s(tensor.i32);
        else
            w.f32s(tensor.f32);
    }
}
bool blob_read_state(BlobReader & r, quant::FusionStateMap & state) {
    uint64_t n_entries = 0;
    if (!r.u64(n_entries))
        return false;
    state.clear();
    for (uint64_t e = 0; e < n_entries; e++) {
        uint32_t name_len = 0;
        if (!r.u32(name_len))
            return false;
        if (r.off + name_len > r.n) {
            r.ok = false;
            return false;
        }
        std::string name((const char *) r.p + r.off, name_len);
        r.off += name_len;
        uint32_t type = 0;
        if (!r.u32(type))
            return false;
        uint64_t n_elements = 0;
        if (!r.u64(n_elements))
            return false;
        quant::FusionStateTensor tensor;
        if (type == FUSION_STATE_I32) {
            tensor.type = quant::ArchElemType::I32;
            if (!r.i32s(tensor.i32, n_elements))
                return false;
        } else {
            tensor.type = quant::ArchElemType::F32;
            if (!r.f32s(tensor.f32, n_elements))
                return false;
        }
        state.emplace(std::move(name), std::move(tensor));
    }
    return true;
}

std::vector<uint8_t> serialize_seq(const FusionSeqState & ss) {
    BlobWriter w;
    w.u32(FUSION_SEQ_BLOB_MAGIC);
    w.u32(1);  // version
    w.u64((uint64_t) ss.snapshots.size());
    for (const auto & snap : ss.snapshots) {
        w.i64(snap.len);
        blob_write_kv(w, snap.kv);
        blob_write_state(w, snap.state);
    }
    return w.out;
}

bool deserialize_seq(const uint8_t * src, size_t size, FusionSeqState & ss) {
    BlobReader r{ src, size, 0, true };
    uint32_t magic = 0, version = 0;
    uint64_t n_snap = 0;
    if (!r.u32(magic) || magic != FUSION_SEQ_BLOB_MAGIC)
        return false;
    if (!r.u32(version) || version != 1)
        return false;
    if (!r.u64(n_snap))
        return false;
    if (n_snap < 1 || n_snap > (1u << 24))
        return false;
    std::vector<FusionSeqSnapshot> snaps;
    snaps.reserve((size_t) n_snap);
    for (uint64_t i = 0; i < n_snap; i++) {
        FusionSeqSnapshot snap;
        if (!r.i64(snap.len))
            return false;
        if (!blob_read_kv(r, snap.kv))
            return false;
        if (!blob_read_state(r, snap.state))
            return false;
        snaps.push_back(std::move(snap));
    }
    if (snaps.empty())
        return false;
    if (snaps.front().len != 0)
        return false;
    // snapshots[k] == state after k folded positions; require contiguity.
    for (size_t i = 0; i < snaps.size(); i++) {
        if (snaps[i].len != (int64_t) i)
            return false;
    }
    const int64_t len = (int64_t) snaps.size() - 1;
    ss.snapshots = std::move(snaps);
    ss.len = len;
    ss.kv = ss.snapshots[(size_t) len].kv;
    ss.state = ss.snapshots[(size_t) len].state;
    return true;
}

bool ctx_is_gguf(const fusion_model_context * ctx) {
    return ctx != nullptr && ctx->model != nullptr && model_is_arch_container(ctx->model->kind);
}

}  // namespace

size_t fusion_model_state_seq_get_size_ext(fusion_model_context * ctx,
                                           fusion_model_seq_id seq_id,
                                           fusion_model_state_seq_flags) {
    if (!ctx_is_gguf(ctx))
        return 0;
    auto it = ctx->gguf_seqs.find(seq_id);
    if (it == ctx->gguf_seqs.end() || it->second.snapshots.empty())
        return 0;
    return serialize_seq(it->second).size();
}

size_t fusion_model_state_seq_get_data_ext(
    fusion_model_context * ctx, uint8_t * dst, size_t size, fusion_model_seq_id seq_id, fusion_model_state_seq_flags) {
    if (!ctx_is_gguf(ctx))
        return 0;
    auto it = ctx->gguf_seqs.find(seq_id);
    if (it == ctx->gguf_seqs.end() || it->second.snapshots.empty())
        return 0;
    if (dst == nullptr)
        return 0;
    std::vector<uint8_t> blob = serialize_seq(it->second);
    if (size < blob.size())
        return 0;
    std::memcpy(dst, blob.data(), blob.size());
    return blob.size();
}

size_t fusion_model_state_seq_set_data_ext(fusion_model_context * ctx,
                                           const uint8_t * src,
                                           size_t size,
                                           fusion_model_seq_id dest_seq_id,
                                           fusion_model_state_seq_flags) {
    if (!ctx_is_gguf(ctx) || src == nullptr || size == 0)
        return 0;
    FusionSeqState restored;
    if (!deserialize_seq(src, size, restored))
        return 0;
    const int64_t len = restored.len;
    if (len > 0) {
        ctx->gguf_seqs[dest_seq_id] = std::move(restored);
        ctx->seq_ranges.erase(dest_seq_id);
        ctx->seq_ranges[dest_seq_id].emplace_back(0, (int32_t) len - 1);
    } else {
        ctx->gguf_seqs[dest_seq_id] = std::move(restored);
        ctx->seq_ranges.erase(dest_seq_id);
    }
    return size;
}

// --- slot state files (slice/runtime-blockers(file)) ---
// File layout (all little-endian):
//   u32 magic 'FSQF' | u32 version=1 | u64 n_tokens | u64 state_size |
//   i32 tokens[n_tokens] | FSQ1 state blob[state_size]
// The server appends checkpoint/draft appendices after this payload and
// seeks to the returned offset on load, so both functions return the
// exact payload size (header+tokens+blob) as the end offset.
// Load is two-phase in the server (probe with tokens_out==nullptr, then
// with a sized buffer); installs are idempotent across both calls.
constexpr uint32_t FUSION_SEQ_FILE_MAGIC = 0x31514653u;  // 'FSQF'
constexpr uint32_t FUSION_SEQ_FILE_VERSION = 1;
constexpr size_t FUSION_SEQ_FILE_HEADER = 4 + 4 + 8 + 8;

size_t fusion_model_state_seq_save_file(fusion_model_context * ctx,
                                        const char * filepath,
                                        fusion_model_seq_id seq_id,
                                        const fusion_model_token * tokens,
                                        size_t n_token_count) {
    auto fail = [&](const std::string & msg) -> size_t {
        std::fprintf(stderr, "fusion_model_state_seq_save_file: %s\n", msg.c_str());
        return 0;
    };
    if (!ctx_is_gguf(ctx))
        return fail(
            "slot state files require an arch-container (GGUF/.quant) context with serializable per-sequence state");
    if (filepath == nullptr || filepath[0] == '\0')
        return fail("empty filepath");
    if (n_token_count > 0 && tokens == nullptr)
        return fail("null tokens with non-zero count");
    auto it = ctx->gguf_seqs.find(seq_id);
    if (it == ctx->gguf_seqs.end() || it->second.snapshots.empty()) {
        return fail("no per-sequence state for seq " + std::to_string(seq_id) + " (nothing decoded yet)");
    }
    const std::vector<uint8_t> blob = serialize_seq(it->second);
    BlobWriter w;
    w.u32(FUSION_SEQ_FILE_MAGIC);
    w.u32(FUSION_SEQ_FILE_VERSION);
    w.u64((uint64_t) n_token_count);
    w.u64((uint64_t) blob.size());
    if (n_token_count > 0) {
        w.bytes(tokens, n_token_count * sizeof(fusion_model_token));
    }
    w.bytes(blob.data(), blob.size());

    std::ofstream out(filepath, std::ios::binary | std::ios::trunc);
    if (!out)
        return fail(std::string("cannot open '") + filepath + "' for writing");
    out.write(reinterpret_cast<const char *>(w.out.data()), (std::streamsize) w.out.size());
    out.flush();
    if (!out)
        return fail(std::string("write failed for '") + filepath + "'");
    return w.out.size();
}

size_t fusion_model_state_seq_load_file(fusion_model_context * ctx,
                                        const char * filepath,
                                        fusion_model_seq_id dest_seq_id,
                                        fusion_model_token * tokens_out,
                                        size_t n_token_capacity,
                                        size_t * n_token_count_out) {
    auto fail = [&](const std::string & msg) -> size_t {
        if (n_token_count_out != nullptr)
            *n_token_count_out = 0;
        std::fprintf(stderr, "fusion_model_state_seq_load_file: %s\n", msg.c_str());
        return 0;
    };
    if (!ctx_is_gguf(ctx))
        return fail(
            "slot state files require an arch-container (GGUF/.quant) context with serializable per-sequence state");
    if (filepath == nullptr || filepath[0] == '\0')
        return fail("empty filepath");
    std::ifstream in(filepath, std::ios::binary | std::ios::ate);
    if (!in)
        return fail(std::string("cannot open '") + filepath + "'");
    const std::streamoff file_size = in.tellg();
    if (file_size < (std::streamoff) FUSION_SEQ_FILE_HEADER)
        return fail(std::string("truncated slot state file '") + filepath + "'");
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw((size_t) file_size);
    if (!in.read(reinterpret_cast<char *>(raw.data()), (std::streamsize) raw.size())) {
        return fail(std::string("failed reading '") + filepath + "'");
    }
    BlobReader hdr{ raw.data(), raw.size(), 0, true };
    uint32_t magic = 0, version = 0;
    uint64_t n_tokens = 0, state_size = 0;
    if (!hdr.u32(magic) || magic != FUSION_SEQ_FILE_MAGIC)
        return fail(std::string("bad magic in slot state file '") + filepath + "'");
    if (!hdr.u32(version) || version != FUSION_SEQ_FILE_VERSION)
        return fail(std::string("unsupported version in slot state file '") + filepath + "'");
    if (!hdr.u64(n_tokens) || !hdr.u64(state_size))
        return fail(std::string("truncated header in slot state file '") + filepath + "'");
    const uint64_t tokens_bytes = n_tokens * sizeof(fusion_model_token);
    if (tokens_bytes / sizeof(fusion_model_token) != n_tokens ||
        (uint64_t) hdr.off + tokens_bytes + state_size > raw.size()) {
        return fail(std::string("declared sizes exceed slot state file '") + filepath + "'");
    }
    // Validate the state blob before mutating dest_seq_id.
    FusionSeqState restored;
    if (!deserialize_seq(raw.data() + hdr.off + tokens_bytes, (size_t) state_size, restored)) {
        return fail(std::string("invalid embedded state blob in slot state file '") + filepath + "'");
    }
    // Install (idempotent across the server's probe+load call pair).
    if (fusion_model_state_seq_set_data_ext(ctx, raw.data() + hdr.off + tokens_bytes, (size_t) state_size, dest_seq_id,
                                            FUSION_MODEL_STATE_SEQ_FLAGS_NONE) == 0) {
        return fail(std::string("failed installing state from slot state file '") + filepath + "'");
    }
    if (tokens_out != nullptr && n_token_capacity > 0) {
        const size_t copy = std::min<size_t>((size_t) n_tokens, n_token_capacity);
        std::memcpy(tokens_out, raw.data() + hdr.off, copy * sizeof(fusion_model_token));
    }
    if (n_token_count_out != nullptr)
        *n_token_count_out = (size_t) n_tokens;
    return (size_t) (hdr.off + tokens_bytes + state_size);
}
#else
size_t fusion_model_state_seq_get_data_ext(
    fusion_model_context *, uint8_t *, size_t, fusion_model_seq_id, fusion_model_state_seq_flags) {
    return 0;
}
size_t fusion_model_state_seq_get_size_ext(fusion_model_context *, fusion_model_seq_id, fusion_model_state_seq_flags) {
    return 0;
}
size_t fusion_model_state_seq_set_data_ext(
    fusion_model_context *, const uint8_t *, size_t, fusion_model_seq_id, fusion_model_state_seq_flags) {
    return 0;
}
size_t fusion_model_state_seq_load_file(fusion_model_context * ctx,
                                        const char * filepath,
                                        fusion_model_seq_id,
                                        fusion_model_token *,
                                        size_t,
                                        size_t * n_token_count_out) {
    if (n_token_count_out != nullptr) {
        *n_token_count_out = 0;
    }
    if (ctx != nullptr) {
        std::fprintf(stderr,
                     "fusion_model_state_seq_load_file: slot state files are unsupported by this runtime "
                     "(no serializable per-sequence state): '%s'\n",
                     filepath != nullptr ? filepath : "(null)");
    }
    return 0;
}
size_t fusion_model_state_seq_save_file(
    fusion_model_context * ctx, const char * filepath, fusion_model_seq_id, const fusion_model_token *, size_t) {
    if (ctx != nullptr) {
        std::fprintf(stderr,
                     "fusion_model_state_seq_save_file: slot state files are unsupported by this runtime "
                     "(no serializable per-sequence state): '%s'\n",
                     filepath != nullptr ? filepath : "(null)");
    }
    return 0;
}
#endif

const fusion_model_token * fusion_model_adapter_get_alora_invocation_tokens(const fusion_model_adapter_lora *) {
    return nullptr;
}
uint64_t fusion_model_adapter_get_alora_n_invocation_tokens(const fusion_model_adapter_lora *) {
    return 0;
}
