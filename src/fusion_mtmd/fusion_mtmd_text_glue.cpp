// Fusion text-model glue for the multimodal library (see
// include/quant/fusion_mtmd_text.h, GAP-L4-TEXT-01).
//
// Real backend (this wave replaces the L4 clean-fail stub):
//   - load: tensor-core GGUF reader -> FusionFileManifest (arch factory) +
//     MetadataCapture (quant::Vocab) + dequantized F32/I32 payloads
//     (shared quant/wire_dequant.h decoder, every live wire type).
//   - process: per sequence, the full position history is replayed from
//     position 0 through the arch builder graph (recorded with
//     cparams.inp_embd, so token positions are gathered from the embedding
//     matrix here and embedding positions pass through verbatim) on
//     quant::FusionExecutor; the last logits row is fed to the
//     fusion_context seam. Replay replaces a KV cache (the landed graph IR
//     has none): correct attention/RoPE over the whole history at O(n^2)
//     total cost per sequence.
//   - memory: sequence histories live in the context memory object and back
//     seq_rm / seq_pos_max / state serialization.
//
// Honest limits (clean failure, never fabricated output):
//   - only the 20 factory-implemented architectures load; others return null.
//   - architecture tensors are dequantized to F32 at load (the executor's
//     named inputs are F32/I32); removed/unknown wire types fail to load.
//   - positions consume pos[0] only (single-section RoPE in the builders).
//   - init_from_user requires a complete manifest for the architecture
//     (plus a synthesized zero token_embd when absent, matching the
//     callback neutral-fill convention); partial synthetic contexts whose
//     required tensors cannot be completed fail cleanly.

#include "quant/fusion_mtmd_text.h"

#include "adapters/model_wire.h"
#include "adapters/quant_wire.h"
#include "context/fusion_context.h"
#include "quant/arch_executor.h"
#include "quant/arch_model.h"
#include "quant/arch_registry.h"
#include "quant/gguf_min.h"
#include "quant/vocab.h"
#include "quant/wire_dequant.h"
#include "quant_gguf.h"
#include "quant_tensor.h"
#include "quant_tensor_backend.h"
#include "quant_tensor_cpu.h"

#include <algorithm>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// Opaque handle bodies (global scope: they complete the extern-C
// declarations in fusion_mtmd_text.h).
struct fusion_mtmd_text_vocab {
    quant::Vocab vocab;
};

struct fusion_mtmd_text_memory_i {
    struct hist_entry {
        bool has_embd = false;
        fusion_mtmd_text_token token = FUSION_MTMD_TEXT_TOKEN_NULL;
        std::vector<float> embd; // n_embd_inp floats when has_embd
        fusion_mtmd_text_pos pos[4] = {0, 0, 0, 0};
    };
    // Per-sequence position histories (the replay source of truth).
    std::map<fusion_mtmd_text_seq_id, std::vector<hist_entry>> seqs;
};

using hist_entry = fusion_mtmd_text_memory_i::hist_entry;

struct fusion_mtmd_text_model {
    std::unique_ptr<quant::FusionArchModelBase> arch;
    std::unique_ptr<fusion_mtmd_text_vocab> vocab_obj;
    std::unordered_map<std::string, std::vector<float>> weights_f32;
    std::unordered_map<std::string, std::vector<int32_t>> weights_i32;
    // Executor named-input view (built once at load; pointers into the
    // weight vectors above, which are immutable after load).
    std::unordered_map<std::string, quant::FusionExecutorInput> weight_inputs;
    std::unordered_map<std::string, std::string> chat_templates; // "" = default
    std::string arch_wire;
    int32_t n_embd = 0;
    int32_t n_embd_inp = 0;
    int32_t n_vocab = 0;
    int32_t n_ctx_train = 0;
};

struct fusion_mtmd_text_context {
    fusion_mtmd_text_model * model = nullptr;
    fusion_mtmd_text_memory_i memory;
    uint32_t n_ctx = 0;
    uint32_t n_batch = 2048;
    uint32_t n_ubatch = 512;
    uint32_t n_seq_max = 1;
    int32_t n_threads = 4;
    int32_t n_threads_batch = 4;
    bool embeddings_enabled = false;
    bool causal_attn = true;
    quant::FusionExecutor executor;
    fusion_context * seam_ctx = nullptr;
    // Outputs of the last successful process() call.
    std::vector<float> out_embd;   // [n_out_pos][n_embd]
    std::vector<float> out_logits; // [n_out_pos][n_vocab]
    std::vector<int32_t> out_logits_idx; // flagged positions, in batch order
    int32_t n_out_pos = 0;
    // Recorded graphs cache keyed by (n_tokens, causal): building a graph is
    // pure recording, so same-shape replays reuse it.
    std::map<std::pair<int64_t, int32_t>, std::unique_ptr<quant::FusionArchGraphContext>> graphs;
    // Executor input map seeded once from the model's weight inputs; per
    // call only the inp_embd/inp_pos entries are repointed (avoids copying
    // the whole weight map on every decode step).
    std::unordered_map<std::string, quant::FusionExecutorInput> run_inputs;
    bool run_inputs_seeded = false;
    // Scratch input buffers reused across process() calls (no per-call alloc
    // beyond growth to the largest history seen).
    std::vector<float> scratch_embd;
    std::vector<float> scratch_pos;
    std::vector<float> scratch_logits;
    std::vector<float> scratch_embd_out;
};

namespace {

// Manifest element type after dequantize-on-load: every live wire type
// decodes to F32 except I32 (code 26), which stays I32. Removed/unknown
// codes keep a placeholder that is never materialized (the dequantizer
// rejects them by name and the load fails).
quant::ArchElemType arch_type_decoded_from_wire(uint32_t wire_code) {
    if (wire_code == 26) {
        return quant::ArchElemType::I32;
    }
    uint64_t epb = 0, bpb = 0;
    if (quant::wire_tensor_layout(wire_code, epb, bpb)) {
        return quant::ArchElemType::F32;
    }
    return quant::ArchElemType::Q8_0;
}


// Fill the arch-factory manifest and the vocab metadata capture from a
// tensor-core GGUF context. Values are converted per wire type; integer
// arrays keep full u32 values in the manifest and i32 values in the capture
// (the vocab keys use i32 arrays on disk).
bool fill_from_gguf(gguf_context * g, quant::FusionFileManifest & man, quant::MetadataCapture & cap) {
    const int64_t n_kv = gguf_get_n_kv(g);
    for (int64_t i = 0; i < n_kv; ++i) {
        const char * key = gguf_get_key(g, i);
        if (!key) continue;
        const std::string k(key);
        const enum gguf_type type = gguf_get_kv_type(g, i);
        // gguf_get_val_data asserts on STRING/ARRAY entries; only fetch the
        // raw pointer for scalar numeric/bool values.
        const void * dp = (type == GGUF_TYPE_STRING || type == GGUF_TYPE_ARRAY)
                              ? nullptr
                              : gguf_get_val_data(g, i);
        auto u8 = [&] { return dp ? *static_cast<const uint8_t *>(dp) : uint8_t{0}; };
        auto i8 = [&] { return dp ? *static_cast<const int8_t *>(dp) : int8_t{0}; };
        auto u16 = [&] { return dp ? *static_cast<const uint16_t *>(dp) : uint16_t{0}; };
        auto i16 = [&] { return dp ? *static_cast<const int16_t *>(dp) : int16_t{0}; };
        auto arr_i64 = [&](enum gguf_type elem) {
            std::vector<int64_t> out;
            const size_t n = gguf_get_arr_n(g, i);
            const void * ad = gguf_get_arr_data(g, i);
            out.reserve(n);
            for (size_t j = 0; j < n; ++j) {
                int64_t v = 0;
                switch (elem) {
                    case GGUF_TYPE_UINT8:  v = static_cast<const uint8_t *>(ad)[j]; break;
                    case GGUF_TYPE_INT8:   v = static_cast<const int8_t *>(ad)[j]; break;
                    case GGUF_TYPE_UINT16: v = static_cast<const uint16_t *>(ad)[j]; break;
                    case GGUF_TYPE_INT16:  v = static_cast<const int16_t *>(ad)[j]; break;
                    case GGUF_TYPE_UINT32: v = static_cast<const uint32_t *>(ad)[j]; break;
                    case GGUF_TYPE_INT32:  v = static_cast<const int32_t *>(ad)[j]; break;
                    case GGUF_TYPE_UINT64: v = static_cast<int64_t>(static_cast<const uint64_t *>(ad)[j]); break;
                    case GGUF_TYPE_INT64:  v = static_cast<const int64_t *>(ad)[j]; break;
                    default: break;
                }
                out.push_back(v);
            }
            return out;
        };
        switch (type) {
            case GGUF_TYPE_UINT8:  man.kv[k] = quant::FusionKvValue::make_u32(u8()); cap.set_u32(k, u8()); break;
            case GGUF_TYPE_INT8:   man.kv[k] = quant::FusionKvValue::make_i32(i8()); cap.set_i64(k, i8()); break;
            case GGUF_TYPE_UINT16: man.kv[k] = quant::FusionKvValue::make_u32(u16()); cap.set_u32(k, u16()); break;
            case GGUF_TYPE_INT16:  man.kv[k] = quant::FusionKvValue::make_i32(i16()); cap.set_i64(k, i16()); break;
            case GGUF_TYPE_UINT32: man.kv[k] = quant::FusionKvValue::make_u32(gguf_get_val_u32(g, i)); cap.set_u32(k, gguf_get_val_u32(g, i)); break;
            case GGUF_TYPE_INT32:  man.kv[k] = quant::FusionKvValue::make_i32(gguf_get_val_i32(g, i)); cap.set_i64(k, gguf_get_val_i32(g, i)); break;
            case GGUF_TYPE_UINT64: man.kv[k] = quant::FusionKvValue::make_u64(gguf_get_val_u64(g, i)); cap.set(k, quant::MetadataEntry::make_u64(gguf_get_val_u64(g, i))); break;
            case GGUF_TYPE_INT64:  man.kv[k] = quant::FusionKvValue::make_i64(gguf_get_val_i64(g, i)); cap.set_i64(k, gguf_get_val_i64(g, i)); break;
            case GGUF_TYPE_FLOAT32: {
                const float v = gguf_get_val_f32(g, i);
                man.kv[k] = quant::FusionKvValue::make_f32(v);
                cap.set_f32(k, v);
                break;
            }
            case GGUF_TYPE_FLOAT64: {
                const double v = gguf_get_val_f64(g, i);
                quant::FusionKvValue kv;
                kv.kind = quant::FusionKvValue::Kind::kF64;
                kv.f64 = v;
                man.kv[k] = kv;
                cap.set(k, quant::MetadataEntry::make_f64(v));
                break;
            }
            case GGUF_TYPE_BOOL: {
                const bool v = gguf_get_val_bool(g, i);
                man.kv[k] = quant::FusionKvValue::make_bool(v);
                cap.set_bool(k, v);
                break;
            }
            case GGUF_TYPE_STRING: {
                const char * v = gguf_get_val_str(g, i);
                man.kv[k] = quant::FusionKvValue::make_str(v ? v : "");
                cap.set_string(k, v ? v : "");
                break;
            }
            case GGUF_TYPE_ARRAY: {
                const enum gguf_type elem = gguf_get_arr_type(g, i);
                const size_t n = gguf_get_arr_n(g, i);
                // gguf_get_arr_data asserts on STRING arrays; fetch lazily below.
                const void * ad = elem == GGUF_TYPE_STRING ? nullptr : gguf_get_arr_data(g, i);
                if (elem == GGUF_TYPE_STRING) {
                    quant::FusionKvValue kv;
                    kv.kind = quant::FusionKvValue::Kind::kArrStr;
                    std::vector<std::string> strs;
                    strs.reserve(n);
                    for (size_t j = 0; j < n; ++j) {
                        const char * s = gguf_get_arr_str(g, i, (int64_t) j);
                        kv.arr_str.push_back(s ? s : "");
                        strs.push_back(s ? s : "");
                    }
                    man.kv[k] = kv;
                    cap.set_string_array(k, strs);
                } else if (elem == GGUF_TYPE_FLOAT32 || elem == GGUF_TYPE_FLOAT64) {
                    quant::FusionKvValue kv;
                    kv.kind = quant::FusionKvValue::Kind::kArrF32;
                    std::vector<float> vals;
                    vals.reserve(n);
                    for (size_t j = 0; j < n; ++j) {
                        const float v = elem == GGUF_TYPE_FLOAT32 ? static_cast<const float *>(ad)[j]
                                                                   : (float) static_cast<const double *>(ad)[j];
                        kv.arr_f32.push_back(v);
                        vals.push_back(v);
                    }
                    man.kv[k] = kv;
                    if (elem == GGUF_TYPE_FLOAT32) cap.set_f32_array(k, vals);
                    else cap.set(k, quant::MetadataEntry::make_f64_array(std::vector<double>(vals.begin(), vals.end())));
                } else {
                    // Integer arrays: u32 in the manifest, i32 in the capture.
                    const auto vals = arr_i64(elem);
                    quant::FusionKvValue kv;
                    kv.kind = quant::FusionKvValue::Kind::kArrU32;
                    std::vector<int32_t> ivals;
                    ivals.reserve(vals.size());
                    for (int64_t v : vals) {
                        kv.arr_u32.push_back(static_cast<uint32_t>(v));
                        ivals.push_back(static_cast<int32_t>(v));
                    }
                    man.kv[k] = kv;
                    cap.set_i32_array(k, ivals);
                }
                break;
            }
            default: break;
        }
    }
    const int64_t n_tensors = gguf_get_n_tensors(g);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(g, i);
        if (!name) continue;
        const int64_t * ne = gguf_get_tensor_ne(g, i);
        man.tensors[name] = {ne[0], ne[1], ne[2], ne[3]};
        man.tensor_types[name] = arch_type_decoded_from_wire((uint32_t) gguf_get_tensor_type(g, i));
    }
    return true;
}

std::unique_ptr<quant::FusionArchModelBase> load_arch(const quant::FusionFileManifest & man) {
    const quant::FusionKvValue * wire = man.find_kv("general.architecture");
    if (!wire || wire->kind != quant::FusionKvValue::Kind::kStr) {
        return nullptr;
    }
    auto arch = quant::arch_from_wire_name(wire->str);
    if (!arch.has_value()) {
        return nullptr;
    }
    auto result = quant::make_arch_model(*arch, man);
    return std::move(result.model);
}

std::unique_ptr<fusion_mtmd_text_vocab> build_vocab(const quant::MetadataCapture & cap) {
    try {
        auto out = std::make_unique<fusion_mtmd_text_vocab>();
        out->vocab = quant::Vocab::from_metadata(cap);
        return out;
    } catch (...) {
        return nullptr;
    }
}

// Assemble the model handle from a loaded arch model, vocab and
// dequantized weights. Fails (nullptr) when the arch needs a tensor
// whose decoded payload is missing -- loud, not fake. (Arch tensor
// types are the decoded F32/I32 types: fill_from_gguf records them so.)
std::unique_ptr<fusion_mtmd_text_model> finish_model(
        std::unique_ptr<quant::FusionArchModelBase> arch,
        std::unique_ptr<fusion_mtmd_text_vocab> vocab_obj,
        const quant::MetadataCapture & cap,
        std::unordered_map<std::string, std::vector<float>> weights_f32,
        std::unordered_map<std::string, std::vector<int32_t>> weights_i32) {
    if (!arch || !vocab_obj) {
        std::fprintf(stderr, "fusion_mtmd_text_model_load: finish_model arch=%p vocab=%p (load_arch/build_vocab failed)\n",
                     (void *) arch.get(), (void *) vocab_obj.get());
        return nullptr;
    }
    auto check_tensor = [&](const quant::FusionTensor & t) {
        if (!t.present) {
            return true;
        }
        if (t.type == quant::ArchElemType::F32) {
            return weights_f32.find(t.name) != weights_f32.end();
        }
        if (t.type == quant::ArchElemType::I32) {
            return weights_i32.find(t.name) != weights_i32.end();
        }
        return false;
    };
    if (!arch->tok_embd().present || arch->tok_embd().type != quant::ArchElemType::F32) {
        return nullptr; // token rows must be gatherable as F32 in this backend
    }
    if (!check_tensor(arch->tok_embd()) || !check_tensor(arch->output()) ||
        !check_tensor(arch->output_norm()) || !check_tensor(arch->output_b()) ||
        !check_tensor(arch->cls_out()) || !check_tensor(arch->dense_2_out()) ||
        !check_tensor(arch->dense_2_out_b())) {
        std::fprintf(stderr, "fusion_mtmd_text_model_load: finish_model missing required output tensor (tok_embd=%d output=%d norm=%d)\n",
                     (int) arch->tok_embd().present, (int) arch->output().present, (int) arch->output_norm().present);
        return nullptr;
    }
    for (const auto & layer : arch->layers()) {
        for (const auto & [role, t] : layer.tensors) {
            (void) role;
            if (!check_tensor(t)) {
                std::fprintf(stderr, "fusion_mtmd_text_model_load: finish_model missing layer tensor '%s' type=%d present=%d\n",
                             t.name.c_str(), (int) t.type, (int) t.present);
                return nullptr;
            }
        }
    }

    auto model = std::make_unique<fusion_mtmd_text_model>();
    model->arch = std::move(arch);
    model->vocab_obj = std::move(vocab_obj);
    model->weights_f32 = std::move(weights_f32);
    model->weights_i32 = std::move(weights_i32);
    for (const auto & [name, v] : model->weights_f32) {
        model->weight_inputs[name] = quant::FusionExecutorInput{v.data(), (int64_t) v.size(), nullptr};
    }
    for (const auto & [name, v] : model->weights_i32) {
        model->weight_inputs[name] = quant::FusionExecutorInput{nullptr, (int64_t) v.size(), v.data()};
    }
    const auto & hp = model->arch->hparams();
    model->arch_wire = hp.arch_wire;
    model->n_embd_inp = (int32_t) model->arch->tok_embd().ne_dim(0);
    model->n_embd = hp.n_embd ? (int32_t) hp.n_embd : model->n_embd_inp;
    model->n_vocab = hp.n_vocab ? (int32_t) hp.n_vocab
                                : (int32_t) model->vocab_obj->vocab.n_tokens();
    model->n_ctx_train = (int32_t) hp.n_ctx_train;
    for (const auto & key : cap.keys()) {
        const std::string prefix = "tokenizer.chat_template";
        if (key == prefix) {
            const std::string v = cap.get_string(key);
            if (!v.empty()) {
                model->chat_templates[""] = v;
                model->chat_templates["default"] = v;
            }
        } else if (key.rfind(prefix + ".", 0) == 0) {
            const std::string v = cap.get_string(key);
            if (!v.empty()) {
                model->chat_templates[key.substr(prefix.size() + 1)] = v;
            }
        }
    }
    return model;
}

fusion_mtmd_text_model * load_from_quant_wire_file(const char * path) {
    // Converter-written .quant (QUA1 + QW01 wire section): the wire
    // section carries the full ModelWireFile (metadata + tensor
    // bytes + type codes), so the same manifest/capture/decode tail
    // as the GGUF path applies. FQM1-envelope text models are NOT
    // accepted here (server shim loader covers them for text-only
    // serving); bare flat .quant loud-fails by name below.
    quant::adapters::ModelWireFile wire;
    quant::adapters::ModelWireIoResult io;
    quant::adapters::read_model_wire_file(path, wire, io);
    if (!io.ok) {
        std::fprintf(stderr, "fusion_mtmd_text_model_load_from_file: '%s': QW01 wire read failed: %s\n", path, io.error.c_str());
        return nullptr;
    }
    quant::FusionFileManifest man;
    quant::MetadataCapture cap;
    using T = quant::adapters::ModelWireValueType;
    using KV = quant::FusionKvValue;
    for (const auto & [key, value] : wire.metadata) {
        switch (value.type) {
            case T::UInt8: case T::UInt16: case T::UInt32:
                man.kv[key] = KV::make_u32(static_cast<uint32_t>(value.unsigned_value));
                cap.set_u32(key, static_cast<uint32_t>(value.unsigned_value));
                break;
            case T::Int8: case T::Int16: case T::Int32:
                man.kv[key] = KV::make_i32(static_cast<int32_t>(value.signed_value));
                cap.set_i64(key, value.signed_value);
                break;
            case T::UInt64:
                man.kv[key] = KV::make_u64(value.unsigned_value);
                cap.set(key, quant::MetadataEntry::make_u64(value.unsigned_value));
                break;
            case T::Int64:
                man.kv[key] = KV::make_i64(value.signed_value);
                cap.set_i64(key, value.signed_value);
                break;
            case T::Float32:
                man.kv[key] = KV::make_f32(static_cast<float>(value.float_value));
                cap.set_f32(key, static_cast<float>(value.float_value));
                break;
            case T::Float64:
                man.kv[key] = KV::make_f64(value.float_value);
                cap.set(key, quant::MetadataEntry::make_f64(value.float_value));
                break;
            case T::Bool:
                man.kv[key] = KV::make_bool(value.bool_value);
                cap.set_bool(key, value.bool_value);
                break;
            case T::String:
                man.kv[key] = KV::make_str(value.string_value);
                cap.set_string(key, value.string_value);
                break;
            case T::Array: {
                const T elem = value.element_type;
                if (elem == T::String) {
                    KV v;
                    v.kind = KV::Kind::kArrStr;
                    std::vector<std::string> strs;
                    for (const auto & e : value.array_value) {
                        auto s = e.as_string();
                        if (!s) return nullptr;
                        v.arr_str.push_back(*s);
                        strs.push_back(std::move(*s));
                    }
                    man.kv[key] = std::move(v);
                    cap.set_string_array(key, std::move(strs));
                } else if (elem == T::Float32 || elem == T::Float64) {
                    KV v;
                    v.kind = KV::Kind::kArrF32;
                    std::vector<float> vals;
                    for (const auto & e : value.array_value) {
                        v.arr_f32.push_back(static_cast<float>(e.float_value));
                        vals.push_back(static_cast<float>(e.float_value));
                    }
                    man.kv[key] = std::move(v);
                    cap.set_f32_array(key, std::move(vals));
                } else if (elem == T::Int32 || elem == T::Int16 || elem == T::Int8) {
                    std::vector<int32_t> vals;
                    KV v;
                    v.kind = KV::Kind::kArrU32;
                    for (const auto & e : value.array_value) {
                        vals.push_back(static_cast<int32_t>(e.signed_value));
                        if (e.signed_value < 0) return nullptr;
                        v.arr_u32.push_back(static_cast<uint32_t>(e.signed_value));
                    }
                    man.kv[key] = std::move(v);
                    cap.set(key, quant::MetadataEntry::make_i32_array(std::move(vals)));
                } else if (elem == T::UInt32 || elem == T::UInt16 || elem == T::UInt64) {
                    KV v;
                    v.kind = KV::Kind::kArrU32;
                    std::vector<int32_t> vals;
                    for (const auto & e : value.array_value) {
                        v.arr_u32.push_back(static_cast<uint32_t>(e.unsigned_value));
                        if (e.unsigned_value > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return nullptr;
                        vals.push_back(static_cast<int32_t>(e.unsigned_value));
                    }
                    man.kv[key] = std::move(v);
                    cap.set(key, quant::MetadataEntry::make_i32_array(std::move(vals)));
                }
                break;
            }
        }
    }
    std::unordered_map<std::string, std::vector<float>> weights_f32;
    std::unordered_map<std::string, std::vector<int32_t>> weights_i32;
    for (const auto & tensor : wire.tensors) {
        auto elems_opt = tensor.element_count();
        if (!elems_opt) return nullptr;
        const uint64_t elems = *elems_opt;
        // Fusion-order dims (wire list reversed), padded to 4.
        std::array<int64_t, 4> ne{1, 1, 1, 1};
        const size_t nd = tensor.dimensions.size();
        if (nd > 4) return nullptr;
        for (size_t i = 0; i < nd; ++i) {
            ne[i] = static_cast<int64_t>(tensor.dimensions[nd - 1 - i]);
        }
        man.tensors[tensor.name] = ne;
        man.tensor_types[tensor.name] = arch_type_decoded_from_wire(tensor.data_type);
        std::vector<float> f32_data;
        std::vector<int32_t> i32_data;
        bool is_i32 = false;
        std::string decode_error;
        if (!quant::dequantize_wire_tensor(tensor.data_type, elems, tensor.bytes.data(), tensor.bytes.size(),
                                           f32_data, i32_data, is_i32, decode_error)) {
            std::fprintf(stderr, "fusion_mtmd_text_model_load_from_file: '%s' tensor '%s': %s\n",
                         path, tensor.name.c_str(), decode_error.c_str());
            return nullptr;
        }
        if (is_i32) {
            weights_i32.emplace(tensor.name, std::move(i32_data));
        } else {
            weights_f32.emplace(tensor.name, std::move(f32_data));
        }
    }
    auto arch = load_arch(man);
    auto vocab_obj = build_vocab(cap);
    auto model = finish_model(std::move(arch), std::move(vocab_obj), cap,
                              std::move(weights_f32), std::move(weights_i32));
    return model.release();
}

fusion_mtmd_text_model * load_from_gguf_file(const char * path) {
    // Native .quant text models: converter-written QW01 wire files
    // load via load_from_quant_wire_file; bare flat/FQM1 .quant fail
    // loudly by name (audio/mmproj .quant lives in
    // fusion_mtmd_hf_audio_seq2seq).
    {
        std::ifstream probe(path, std::ios::binary);
        char magic[4] = {0, 0, 0, 0};
        if (probe && (probe.read(magic, 4), probe.gcount() == 4) && std::memcmp(magic, "QUA1", 4) == 0) {
            if (quant::adapters::quant_file_has_wire_section(path)) {
                return load_from_quant_wire_file(path);
            }
            std::fprintf(stderr, "fusion_mtmd_text_model_load_from_file: '%s' is a native .quant file (QUA1) without a QW01 wire section; text-model .quant loading requires the converter wire section (missing op: .quant QW01 text load; FQM1-envelope text models are served by the server shim, not this glue)\n", path);
            return nullptr;
        }
    }
    quant_tensor_context * meta = nullptr;
    gguf_init_params gparams{true, &meta};
    gguf_context * g = gguf_init_from_file(path, gparams);
    if (!g) {
        if (meta) quant_tensor_free(meta);
        return nullptr;
    }
    struct gguf_guard {
        gguf_context * g;
        quant_tensor_context * meta;
        ~gguf_guard() { gguf_free(g); if (meta) quant_tensor_free(meta); }
    } guard{g, meta};

    quant::FusionFileManifest man;
    quant::MetadataCapture cap;
    fill_from_gguf(g, man, cap);

    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return nullptr;
    }
    const size_t data_off = gguf_get_data_offset(g);
    std::unordered_map<std::string, std::vector<float>> weights_f32;
    std::unordered_map<std::string, std::vector<int32_t>> weights_i32;
    const int64_t n_tensors = gguf_get_n_tensors(g);
    // OPTIMIZATION PASS 2 (glue load): one payload scratch buffer reused
    // across tensors; each tensor decodes straight into its weight vector.
    std::vector<uint8_t> payload;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const uint32_t wire_code = (uint32_t) gguf_get_tensor_type(g, i);
        const char * name = gguf_get_tensor_name(g, i);
        if (!name) {
            return nullptr;
        }
        const int64_t * ne = gguf_get_tensor_ne(g, i);
        int64_t elems = 1;
        for (int d = 0; d < 4; ++d) elems *= ne[d];
        if (elems <= 0) {
            return nullptr;
        }
        uint64_t expect_bytes = 0;
        if (!quant::wire_tensor_expected_bytes(wire_code, (uint64_t) elems, expect_bytes)) {
            return nullptr; // removed/unknown wire type or non-divisible block count; fail loudly
        }
        if (gguf_get_tensor_size(g, i) != expect_bytes) {
            return nullptr; // row padding on packed blocks is not expected; fail loudly
        }
        payload.resize((size_t) expect_bytes);
        f.seekg((std::streamoff) (data_off + gguf_get_tensor_offset(g, i)), std::ios::beg);
        if (!f) {
            return nullptr;
        }
        if (expect_bytes > 0 && !f.read(reinterpret_cast<char *>(payload.data()), (std::streamsize) expect_bytes)) {
            return nullptr;
        }
        std::vector<float> f32_data;
        std::vector<int32_t> i32_data;
        bool is_i32 = false;
        std::string decode_error;
        if (!quant::dequantize_wire_tensor(wire_code, (uint64_t) elems, payload.data(), expect_bytes,
                                           f32_data, i32_data, is_i32, decode_error)) {
            return nullptr;
        }
        if (is_i32) {
            weights_i32.emplace(name, std::move(i32_data));
        } else {
            weights_f32.emplace(name, std::move(f32_data));
        }
    }


    auto arch = load_arch(man);
    auto vocab_obj = build_vocab(cap);
    auto model = finish_model(std::move(arch), std::move(vocab_obj), cap,
                              std::move(weights_f32), std::move(weights_i32));
    return model.release();
}

uint32_t manifest_u32(const quant::FusionFileManifest & man, const std::string & key, uint32_t def) {
    const auto * v = man.find_kv(key);
    if (!v) return def;
    if (v->kind == quant::FusionKvValue::Kind::kU32 || v->kind == quant::FusionKvValue::Kind::kU64) {
        return (uint32_t) v->u64;
    }
    if (v->kind == quant::FusionKvValue::Kind::kI32 || v->kind == quant::FusionKvValue::Kind::kI64) {
        return (uint32_t) v->i64;
    }
    return def;
}

fusion_mtmd_text_model * load_from_user_gguf(gguf_context * metadata,
                                             fusion_mtmd_text_model_set_tensor_data_fn set_data,
                                             void * set_data_ud) {
    quant::FusionFileManifest man;
    quant::MetadataCapture cap;
    fill_from_gguf(metadata, man, cap);

    const auto * wire = man.find_kv("general.architecture");
    if (!wire || wire->kind != quant::FusionKvValue::Kind::kStr) {
        return nullptr;
    }
    const std::string arch_wire = wire->str;

    // The arch loaders require the token embedding tensor in the manifest.
    // Synthetic contexts that omit it (inputs arrive as embedding rows) get
    // a zero-filled placeholder of the loader-expected shape, matching the
    // neutral-fill convention of the user-tensor callback.
    if (man.tensors.find("token_embd.weight") == man.tensors.end()) {
        const uint32_t n_embd = manifest_u32(man, arch_wire + ".embedding_length", 0);
        if (n_embd == 0) {
            return nullptr;
        }
        uint32_t n_vocab = manifest_u32(man, arch_wire + ".vocab_size", 0);
        if (n_vocab == 0) {
            n_vocab = (uint32_t) cap.get_string_array("tokenizer.ggml.tokens").size();
        }
        if (n_vocab == 0) {
            n_vocab = 1;
        }
        man.tensors["token_embd.weight"] = {(int64_t) n_embd, (int64_t) n_vocab, 1, 1};
        man.tensor_types["token_embd.weight"] = quant::ArchElemType::F32;
    }

    auto arch = load_arch(man);
    if (!arch) {
        return nullptr;
    }
    auto vocab_obj = build_vocab(cap);
    if (!vocab_obj) {
        return nullptr;
    }

    // Materialize every manifest tensor through the callback. The
    // callback tensors carry the ORIGINAL wire types (the callback
    // fills packed wire bytes); dequantize-on-load below turns them
    // into the F32/I32 payloads the executor consumes. The manifest
    // presented to the arch factory already records decoded types
    // (fill_from_gguf), so graph weight nodes match the decoded
    // buffers. Validation runs before any callback (all-or-nothing).
    std::unordered_map<std::string, uint32_t> orig_wire_code;
    {
        const int64_t n_src = gguf_get_n_tensors(metadata);
        for (int64_t k = 0; k < n_src; ++k) {
            const char * src_name = gguf_get_tensor_name(metadata, k);
            if (src_name) {
                orig_wire_code[src_name] = (uint32_t) gguf_get_tensor_type(metadata, k);
            }
        }
    }
    auto wire_code_for = [&](const std::string & name) -> uint32_t {
        auto it = orig_wire_code.find(name);
        return it != orig_wire_code.end() ? it->second : 0; // synthesized placeholder is F32
    };
    for (const auto & [name, dims] : man.tensors) {
        uint64_t elems = 1;
        for (int d = 0; d < 4; ++d) {
            if (dims[d] <= 0) {
                return nullptr;
            }
            elems *= (uint64_t) dims[d];
        }
        uint64_t expect_bytes = 0;
        if (!quant::wire_tensor_expected_bytes(wire_code_for(name), elems, expect_bytes)) {
            return nullptr; // removed/unknown wire type or non-divisible block count
        }
    }

    quant_tensor_init_params iparams{0, nullptr, true};
    iparams.mem_size = (man.tensors.size() + 16) * quant_tensor_tensor_overhead();
    quant_tensor_context * ctx = quant_tensor_init(iparams);
    if (!ctx) {
        return nullptr;
    }
    quant_tensor_backend_t backend = quant_tensor_backend_cpu_init();
    if (!backend) {
        quant_tensor_free(ctx);
        return nullptr;
    }
    struct cleanup {
        quant_tensor_context * ctx;
        quant_tensor_backend_t backend;
        quant_tensor_backend_buffer_t buf = nullptr;
        ~cleanup() {
            if (buf) quant_tensor_backend_buffer_free(buf);
            quant_tensor_backend_free(backend);
            quant_tensor_free(ctx);
        }
    } clean{ctx, backend};

    std::vector<quant_tensor_tensor *> created;
    for (const auto & [name, dims] : man.tensors) {
        int nd = 4;
        while (nd > 1 && dims[nd - 1] == 1) --nd;
        int64_t ne[4] = {dims[0], dims[1], dims[2], dims[3]};
        auto * t = quant_tensor_new_tensor(ctx, (quant_tensor_type) wire_code_for(name), nd, ne);
        if (!t) {
            return nullptr;
        }
        quant_tensor_set_name(t, name.c_str());
        created.push_back(t);
    }
    auto * buft = quant_tensor_backend_get_default_buffer_type(backend);
    clean.buf = quant_tensor_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!clean.buf) {
        return nullptr;
    }

    std::unordered_map<std::string, std::vector<float>> weights_f32;
    std::unordered_map<std::string, std::vector<int32_t>> weights_i32;
    try {
        for (auto * t : created) {
            set_data(t, set_data_ud);
        }
    } catch (...) {
        return nullptr;
    }
    for (auto * t : created) {
        const std::string name = t->name;
        const size_t n = (size_t) quant_tensor_nelements(t);
        const uint32_t wire_code = wire_code_for(name);
        const size_t nbytes = (size_t) quant_tensor_nbytes(t);
        uint64_t expect_bytes = 0;
        if (!quant::wire_tensor_expected_bytes(wire_code, (uint64_t) n, expect_bytes) || expect_bytes != nbytes) {
            return nullptr;
        }
        std::vector<uint8_t> payload(nbytes);
        if (nbytes > 0) {
            quant_tensor_backend_tensor_get(t, payload.data(), 0, nbytes);
        }
        std::vector<float> f32_data;
        std::vector<int32_t> i32_data;
        bool is_i32 = false;
        std::string decode_error;
        if (!quant::dequantize_wire_tensor(wire_code, (uint64_t) n, payload.data(), nbytes,
                                           f32_data, i32_data, is_i32, decode_error)) {
            return nullptr;
        }
        if (is_i32) {
            weights_i32.emplace(name, std::move(i32_data));
        } else {
            weights_f32.emplace(name, std::move(f32_data));
        }
    }

    auto model = finish_model(std::move(arch), std::move(vocab_obj), cap,
                              std::move(weights_f32), std::move(weights_i32));
    return model.release();
}

const quant::FusionArchGraphContext * get_graph(fusion_mtmd_text_context * ctx,
                                                int64_t n_tokens, bool causal) {
    const auto key = std::make_pair(n_tokens, causal ? 1 : 0);
    auto it = ctx->graphs.find(key);
    if (it != ctx->graphs.end()) {
        return it->second.get();
    }
    quant::FusionUbatch ub;
    ub.n_tokens = n_tokens;
    ub.n_seq_tokens = n_tokens;
    ub.n_seqs = 1;
    quant::FusionArchCparams cp;
    cp.inp_embd = true;
    cp.causal_attn = causal ? 1 : 0;
    std::unique_ptr<quant::FusionArchGraphContext> graph;
    try {
        graph = ctx->model->arch->build_arch_graph(ub, cp);
    } catch (...) {
        return nullptr;
    }
    if (!graph) {
        return nullptr;
    }
    auto * raw = graph.get();
    ctx->graphs.emplace(key, std::move(graph));
    return raw;
}

} // namespace

extern "C" {

struct fusion_mtmd_text_model_params fusion_mtmd_text_model_default_params(void) {
    return {nullptr, 0};
}

struct fusion_mtmd_text_context_params fusion_mtmd_text_context_default_params(void) {
    fusion_mtmd_text_context_params p = {};
    p.n_ctx = 0;
    p.n_batch = 2048;
    p.n_ubatch = 512;
    p.n_seq_max = 1;
    p.n_threads = 4;
    p.n_threads_batch = 4;
    p.pooling_type = FUSION_MTMD_TEXT_POOLING_TYPE_NONE;
    p.attention_type = FUSION_MTMD_TEXT_ATTENTION_TYPE_CAUSAL;
    p.flash_attn_type = FUSION_MTMD_TEXT_FLASH_ATTN_TYPE_AUTO;
    p.rope_freq_base = 0.0f;
    p.rope_freq_scale = 0.0f;
    p.embeddings = false;
    p.no_perf = false;
    return p;
}

const char * fusion_mtmd_text_flash_attn_type_name(enum fusion_mtmd_text_flash_attn_type flash_attn_type) {
    switch (flash_attn_type) {
        case FUSION_MTMD_TEXT_FLASH_ATTN_TYPE_AUTO:     return "auto";
        case FUSION_MTMD_TEXT_FLASH_ATTN_TYPE_DISABLED: return "disabled";
        case FUSION_MTMD_TEXT_FLASH_ATTN_TYPE_ENABLED:  return "enabled";
    }
    return "auto";
}

void fusion_mtmd_text_model_free(struct fusion_mtmd_text_model * model) {
    delete model;
}

void fusion_mtmd_text_free(struct fusion_mtmd_text_context * ctx) {
    if (!ctx) {
        return;
    }
    if (ctx->seam_ctx) {
        fusion_context_destroy(ctx->seam_ctx);
    }
    delete ctx;
}

struct fusion_mtmd_text_context * fusion_mtmd_text_init_from_model(
        struct fusion_mtmd_text_model * model, struct fusion_mtmd_text_context_params params) {
    if (!model || !model->arch) {
        return nullptr;
    }
    auto * ctx = new fusion_mtmd_text_context();
    ctx->model = model;
    ctx->n_ctx = params.n_ctx ? params.n_ctx
                              : (model->n_ctx_train > 0 ? (uint32_t) model->n_ctx_train : 2048);
    ctx->n_batch = params.n_batch ? params.n_batch : 2048;
    ctx->n_ubatch = params.n_ubatch ? params.n_ubatch : 512;
    ctx->n_seq_max = params.n_seq_max ? params.n_seq_max : 1;
    ctx->n_threads = params.n_threads > 0 ? params.n_threads : 4;
    ctx->n_threads_batch = params.n_threads_batch > 0 ? params.n_threads_batch : 4;
    ctx->embeddings_enabled = params.embeddings;
    ctx->causal_attn = model->arch->hparams().causal_attn;
    ctx->seam_ctx = fusion_context_create();
    return ctx;
}

struct fusion_mtmd_text_model * fusion_mtmd_text_model_load_from_file(
        const char * path, struct fusion_mtmd_text_model_params params) {
    (void) params; // CPU/F32 backend in this glue; device fields are advisory here
    if (!path || !path[0]) {
        return nullptr;
    }
    try {
        return load_from_gguf_file(path);
    } catch (...) {
        return nullptr;
    }
}

struct fusion_mtmd_text_model * fusion_mtmd_text_model_init_from_user(
        struct gguf_context * metadata, fusion_mtmd_text_model_set_tensor_data_fn set_tensor_data,
        void * set_tensor_data_ud, struct fusion_mtmd_text_model_params params) {
    (void) params;
    if (!metadata || !set_tensor_data) {
        return nullptr;
    }
    try {
        return load_from_user_gguf(metadata, set_tensor_data, set_tensor_data_ud);
    } catch (...) {
        return nullptr;
    }
}

const struct fusion_mtmd_text_vocab * fusion_mtmd_text_model_get_vocab(const struct fusion_mtmd_text_model * model) {
    return (model && model->vocab_obj) ? model->vocab_obj.get() : nullptr;
}

const struct fusion_mtmd_text_model * fusion_mtmd_text_get_model(const struct fusion_mtmd_text_context * ctx) {
    return ctx ? ctx->model : nullptr;
}

fusion_mtmd_text_memory_t fusion_mtmd_text_get_memory(const struct fusion_mtmd_text_context * ctx) {
    return ctx ? const_cast<fusion_mtmd_text_memory_i *>(&ctx->memory) : nullptr;
}

int32_t fusion_mtmd_text_model_n_embd_inp(const struct fusion_mtmd_text_model * model) {
    return model ? model->n_embd_inp : 0;
}

int32_t fusion_mtmd_text_model_n_embd(const struct fusion_mtmd_text_model * model) {
    return model ? model->n_embd : 0;
}

int32_t fusion_mtmd_text_model_n_ctx_train(const struct fusion_mtmd_text_model * model) {
    return model ? model->n_ctx_train : 0;
}

uint32_t fusion_mtmd_text_model_n_tokens_delay(const struct fusion_mtmd_text_model * model) {
    (void) model;
    return 0;
}

bool fusion_mtmd_text_model_classifier_free_guidance(const struct fusion_mtmd_text_model * model) {
    (void) model;
    return false; // no landed arch loader records a CFG flag
}

enum fusion_mtmd_text_rope_type fusion_mtmd_text_model_rope_type(const struct fusion_mtmd_text_model * model) {
    if (!model || !model->arch) {
        return FUSION_MTMD_TEXT_ROPE_TYPE_NORM;
    }
    // Landed builders record single-section rope (normal or neox-style);
    // multi-section modes are not produced by any implemented arch loader.
    return model->arch->hparams().rope_mode == 2 ? FUSION_MTMD_TEXT_ROPE_TYPE_NEOX
                                                 : FUSION_MTMD_TEXT_ROPE_TYPE_NORM;
}

const char * fusion_mtmd_text_model_chat_template(const struct fusion_mtmd_text_model * model, const char * name) {
    if (!model) {
        return nullptr;
    }
    const std::string key = name ? name : "";
    auto it = model->chat_templates.find(key);
    if (it != model->chat_templates.end()) {
        return it->second.c_str();
    }
    if (key.empty()) {
        auto def = model->chat_templates.find("default");
        if (def != model->chat_templates.end()) {
            return def->second.c_str();
        }
    }
    return nullptr;
}

uint32_t fusion_mtmd_text_model_get_tok_embd(const struct fusion_mtmd_text_model * model, float * out) {
    if (!model) {
        return 0;
    }
    auto it = model->weights_f32.find("token_embd.weight");
    if (it == model->weights_f32.end()) {
        return 0;
    }
    const uint32_t total = (uint32_t) it->second.size();
    if (out && total > 0) {
        std::memcpy(out, it->second.data(), (size_t) total * sizeof(float));
    }
    return total;
}

uint32_t fusion_mtmd_text_model_get_tok_embd_rows(const struct fusion_mtmd_text_model * model,
                                                  const fusion_mtmd_text_token * tokens, uint32_t n_tokens, float * out) {
    if (!model || !tokens || !out || n_tokens == 0 || model->n_embd_inp <= 0) {
        return 0;
    }
    auto it = model->weights_f32.find("token_embd.weight");
    if (it == model->weights_f32.end()) {
        return 0;
    }
    const uint32_t width = (uint32_t) model->n_embd_inp;
    const uint32_t rows = (uint32_t) it->second.size() / width;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        if (tokens[i] < 0 || (uint32_t) tokens[i] >= rows) {
            return 0;
        }
    }
    for (uint32_t i = 0; i < n_tokens; ++i) {
        std::memcpy(out + (size_t) i * width,
                    it->second.data() + (size_t) tokens[i] * width,
                    (size_t) width * sizeof(float));
    }
    return width;
}

void fusion_mtmd_text_memory_clear(fusion_mtmd_text_memory_t mem, bool data) {
    (void) data; // histories are the only state; clearing is clearing
    if (!mem) {
        return;
    }
    mem->seqs.clear();
}

bool fusion_mtmd_text_memory_seq_rm(fusion_mtmd_text_memory_t mem, fusion_mtmd_text_seq_id seq_id,
                                    fusion_mtmd_text_pos p0, fusion_mtmd_text_pos p1) {
    if (!mem) {
        return false;
    }
    // The memory owns slots for sequences on demand: removing from an
    // untouched sequence is a successful no-op (prompt-reset callers rely
    // on this), and the slot exists afterwards.
    auto & hist = mem->seqs[seq_id];
    const fusion_mtmd_text_pos lo = p0 < 0 ? 0 : p0;
    hist.erase(std::remove_if(hist.begin(), hist.end(), [&](const hist_entry & e) {
                   return e.pos[0] >= lo && (p1 < 0 || e.pos[0] < p1);
               }), hist.end());
    return true;
}

fusion_mtmd_text_pos fusion_mtmd_text_memory_seq_pos_max(fusion_mtmd_text_memory_t mem, fusion_mtmd_text_seq_id seq_id) {
    if (!mem) {
        return -1;
    }
    auto it = mem->seqs.find(seq_id);
    if (it == mem->seqs.end() || it->second.empty()) {
        return -1;
    }
    fusion_mtmd_text_pos mx = it->second.front().pos[0];
    for (const auto & e : it->second) {
        mx = std::max(mx, e.pos[0]);
    }
    return mx;
}

int32_t fusion_mtmd_text_vocab_n_tokens(const struct fusion_mtmd_text_vocab * vocab) {
    return vocab ? (int32_t) vocab->vocab.n_tokens() : 0;
}

fusion_mtmd_text_token fusion_mtmd_text_vocab_bos(const struct fusion_mtmd_text_vocab * vocab) {
    return vocab ? vocab->vocab.token_bos() : FUSION_MTMD_TEXT_TOKEN_NULL;
}

fusion_mtmd_text_token fusion_mtmd_text_vocab_eos(const struct fusion_mtmd_text_vocab * vocab) {
    return vocab ? vocab->vocab.token_eos() : FUSION_MTMD_TEXT_TOKEN_NULL;
}

bool fusion_mtmd_text_vocab_get_add_bos(const struct fusion_mtmd_text_vocab * vocab) {
    return vocab ? vocab->vocab.get_add_bos() : false;
}

bool fusion_mtmd_text_vocab_get_add_eos(const struct fusion_mtmd_text_vocab * vocab) {
    return vocab ? vocab->vocab.get_add_eos() : false;
}

const char * fusion_mtmd_text_vocab_get_text(const struct fusion_mtmd_text_vocab * vocab, fusion_mtmd_text_token token) {
    if (!vocab || token < 0 || (uint32_t) token >= vocab->vocab.n_tokens()) {
        return "";
    }
    return vocab->vocab.token_text(token).c_str();
}

enum fusion_mtmd_text_token_attr fusion_mtmd_text_vocab_get_attr(
        const struct fusion_mtmd_text_vocab * vocab, fusion_mtmd_text_token token) {
    if (!vocab || token < 0 || (uint32_t) token >= vocab->vocab.n_tokens()) {
        return FUSION_MTMD_TEXT_TOKEN_ATTR_UNDEFINED;
    }
    // Bit values match by construction (see quant/vocab.h TokenAttr).
    return (enum fusion_mtmd_text_token_attr) (uint16_t) vocab->vocab.token_attr(token);
}

bool fusion_mtmd_text_vocab_is_eog(const struct fusion_mtmd_text_vocab * vocab, fusion_mtmd_text_token token) {
    if (!vocab || token < 0 || (uint32_t) token >= vocab->vocab.n_tokens()) {
        return false;
    }
    return vocab->vocab.is_eog(token);
}

bool fusion_mtmd_text_vocab_is_control(const struct fusion_mtmd_text_vocab * vocab, fusion_mtmd_text_token token) {
    if (!vocab || token < 0 || (uint32_t) token >= vocab->vocab.n_tokens()) {
        return false;
    }
    return vocab->vocab.is_control(token);
}

int32_t fusion_mtmd_text_tokenize(const struct fusion_mtmd_text_vocab * vocab,
                                  const char * text, int32_t text_len,
                                  fusion_mtmd_text_token * tokens, int32_t n_tokens_max,
                                  bool add_special, bool parse_special) {
    if (!vocab) {
        return std::numeric_limits<int32_t>::min();
    }
    if (!text && text_len > 0) {
        return std::numeric_limits<int32_t>::min();
    }
    std::vector<fusion_mtmd_text_token> ids;
    try {
        ids = vocab->vocab.tokenize(std::string(text ? text : "", text_len > 0 ? (size_t) text_len : 0),
                                    add_special, parse_special);
    } catch (...) {
        return std::numeric_limits<int32_t>::min();
    }
    if (!tokens || n_tokens_max < (int32_t) ids.size()) {
        return -(int32_t) ids.size();
    }
    std::copy(ids.begin(), ids.end(), tokens);
    return (int32_t) ids.size();
}

int32_t fusion_mtmd_text_token_to_piece(const struct fusion_mtmd_text_vocab * vocab, fusion_mtmd_text_token token,
                                        char * buf, int32_t length, int32_t lstrip, bool special) {
    if (!vocab || token < 0 || (uint32_t) token >= vocab->vocab.n_tokens()) {
        return -1;
    }
    std::string piece;
    try {
        if (!special && vocab->vocab.is_control(token)) {
            piece.clear();
        } else {
            piece = vocab->vocab.token_to_piece(token);
        }
    } catch (...) {
        return -1;
    }
    while (lstrip > 0 && !piece.empty() && piece[0] == ' ') {
        piece.erase(piece.begin());
        --lstrip;
    }
    if (length < (int32_t) piece.size() || !buf) {
        return -(int32_t) piece.size();
    }
    std::memcpy(buf, piece.data(), piece.size());
    return (int32_t) piece.size();
}

struct fusion_mtmd_text_batch_ext * fusion_mtmd_text_batch_ext_init(struct fusion_mtmd_text_context * ctx) {
    auto * batch = new fusion_mtmd_text_batch_ext();
    if (ctx) {
        const int32_t cap = fusion_mtmd_text_n_batch(ctx);
        if (cap > 0) {
            // OPTIMIZATION (glue): reserve once up front so chunk-by-chunk
            // batch building does not reallocate per entry.
            batch->entries.reserve((size_t) cap);
        }
    }
    return batch;
}

void fusion_mtmd_text_batch_ext_free(struct fusion_mtmd_text_batch_ext * batch) {
    delete batch;
}

void fusion_mtmd_text_batch_ext_clear(struct fusion_mtmd_text_batch_ext * batch) {
    if (!batch) {
        return;
    }
    batch->entries.clear();
    batch->embd_pool.clear();
    batch->n_embd_inp = 0;
}

int32_t fusion_mtmd_text_batch_ext_add_token(struct fusion_mtmd_text_batch_ext * batch,
                                             fusion_mtmd_text_seq_id seq_id, fusion_mtmd_text_token id) {
    if (!batch || id == FUSION_MTMD_TEXT_TOKEN_NULL) {
        return -2;
    }
    fusion_mtmd_text_batch_ext::entry e;
    e.token = id;
    e.seq_id = seq_id;
    batch->entries.push_back(e);
    return (int32_t) batch->entries.size() - 1;
}

int32_t fusion_mtmd_text_batch_ext_add_embd(struct fusion_mtmd_text_batch_ext * batch,
                                            fusion_mtmd_text_seq_id seq_id, struct fusion_mtmd_text_embd embd) {
    if (!batch || !embd.data || embd.n_rows == 0 || embd.n_embd == 0) {
        return -2;
    }
    fusion_mtmd_text_batch_ext::entry e;
    e.has_embd = true;
    e.embd_off = batch->embd_pool.size();
    e.n_rows = embd.n_rows;
    e.seq_id = seq_id;
    const size_t total = embd.n_rows * embd.n_embd;
    batch->embd_pool.insert(batch->embd_pool.end(), embd.data, embd.data + total);
    batch->n_embd_inp = embd.n_embd;
    batch->entries.push_back(e);
    return (int32_t) batch->entries.size() - 1;
}

bool fusion_mtmd_text_batch_ext_set_pos(struct fusion_mtmd_text_batch_ext * batch, int32_t idx,
                                        const fusion_mtmd_text_pos * pos) {
    if (!batch || !pos || idx < 0 || (size_t) idx >= batch->entries.size()) {
        return false;
    }
    for (int i = 0; i < 4; i++) {
        batch->entries[(size_t) idx].pos[i] = pos[i];
    }
    return true;
}

bool fusion_mtmd_text_batch_ext_set_output_embd(struct fusion_mtmd_text_batch_ext * batch, int32_t idx, bool value) {
    if (!batch || idx < 0 || (size_t) idx >= batch->entries.size()) {
        return false;
    }
    batch->entries[(size_t) idx].output_embd = value;
    return true;
}

bool fusion_mtmd_text_batch_ext_set_output_logits(struct fusion_mtmd_text_batch_ext * batch, int32_t idx, bool value) {
    if (!batch || idx < 0 || (size_t) idx >= batch->entries.size()) {
        return false;
    }
    batch->entries[(size_t) idx].output_logits = value;
    return true;
}

int32_t fusion_mtmd_text_process(struct fusion_mtmd_text_context * ctx,
                                 enum fusion_mtmd_text_process_type type,
                                 struct fusion_mtmd_text_batch_ext * batch) {
    (void) type; // ENCODE and DECODE run the same recorded graph (see header note)
    if (!ctx || !ctx->model || !ctx->model->arch || !batch || batch->entries.empty()) {
        return -1;
    }
    fusion_mtmd_text_model * model = ctx->model;
    const int32_t n_embd = model->n_embd_inp; // input embedding width
    const int32_t n_embd_out = model->n_embd; // hidden-state width (t_embd)
    const int32_t n_vocab = model->n_vocab;
    if (n_embd <= 0 || n_embd_out <= 0 || n_vocab <= 0) {
        return -1;
    }
    auto tok_it = model->weights_f32.find("token_embd.weight");
    if (tok_it == model->weights_f32.end()) {
        return -1;
    }
    const float * tok_embd = tok_it->second.data();
    const int32_t tok_rows = (int32_t) tok_it->second.size() / n_embd;

    // Expand the batch into positions (embedding entries may hold >1 row).
    struct new_pos {
        fusion_mtmd_text_seq_id seq_id = 0;
        hist_entry hist;
        bool out_logits = false;
    };
    std::vector<new_pos> fresh;
    for (const auto & e : batch->entries) {
        if (e.has_embd) {
            if (batch->n_embd_inp != (size_t) n_embd) {
                return -1; // embedding width must match the text model input width
            }
            const size_t rows = e.n_rows ? e.n_rows : 1;
            if (e.embd_off + rows * (size_t) n_embd > batch->embd_pool.size()) {
                return -1;
            }
            for (size_t r = 0; r < rows; ++r) {
                new_pos np;
                np.seq_id = e.seq_id;
                np.hist.has_embd = true;
                const float * src = batch->embd_pool.data() + e.embd_off + r * (size_t) n_embd;
                np.hist.embd.assign(src, src + n_embd);
                for (int i = 0; i < 4; ++i) np.hist.pos[i] = e.pos[i];
                np.out_logits = e.output_logits;
                fresh.push_back(std::move(np));
            }
        } else {
            if (e.token < 0 || e.token >= tok_rows) {
                return -1;
            }
            new_pos np;
            np.seq_id = e.seq_id;
            np.hist.has_embd = false;
            np.hist.token = e.token;
            for (int i = 0; i < 4; ++i) np.hist.pos[i] = e.pos[i];
            np.out_logits = e.output_logits;
            fresh.push_back(std::move(np));
        }
    }
    if (fresh.empty() || fresh.size() > ctx->n_batch) {
        return -1;
    }

    // Group fresh positions by sequence (first-appearance order), keeping
    // each position's global batch index for output scatter.
    std::vector<fusion_mtmd_text_seq_id> seq_order;
    std::map<fusion_mtmd_text_seq_id, std::vector<int32_t>> by_seq;
    for (int32_t gi = 0; gi < (int32_t) fresh.size(); ++gi) {
        auto & group = by_seq[fresh[(size_t) gi].seq_id];
        if (group.empty()) {
            seq_order.push_back(fresh[(size_t) gi].seq_id);
        }
        group.push_back(gi);
    }

    // Tentative histories: commit only when every sequence runs cleanly.
    std::map<fusion_mtmd_text_seq_id, std::vector<hist_entry>> new_hist;
    for (auto seq_id : seq_order) {
        // seq ids beyond n_seq_max are still served (CFG callers use seq
        // pairs); n_seq_max stays advisory for history bookkeeping here.
        std::vector<hist_entry> hist;
        auto it = ctx->memory.seqs.find(seq_id);
        if (it != ctx->memory.seqs.end()) {
            hist = it->second;
        }
        // KV completion validation: positions must be non-negative and
        // monotone within the batch, and the first fresh position must be
        // strictly past the stored history tail. Re-processing an already
        // stored position without seq_rm would silently duplicate history
        // (and corrupt RoPE absolutes); fail cleanly instead. Equal
        // positions INSIDE one batch stay legal (multi-row embedding
        // entries share one pos by construction).
        {
            bool have_prev = !hist.empty();
            fusion_mtmd_text_pos prev = have_prev ? hist.back().pos[0]
                                                  : std::numeric_limits<fusion_mtmd_text_pos>::min();
            bool first_fresh = true;
            for (int32_t gi : by_seq[seq_id]) {
                const fusion_mtmd_text_pos p = fresh[(size_t) gi].hist.pos[0];
                if (p < 0) {
                    return -1;
                }
                if (first_fresh && have_prev && p <= prev) {
                    return -1;
                }
                if (p < prev) {
                    return -1;
                }
                prev = p;
                have_prev = true;
                first_fresh = false;
            }
        }
        for (int32_t gi : by_seq[seq_id]) {
            hist.push_back(fresh[(size_t) gi].hist);
        }
        if (ctx->n_ctx > 0 && hist.size() > ctx->n_ctx) {
            return -1;
        }
        new_hist.emplace(seq_id, std::move(hist));
    }

    std::vector<float> out_embd(fresh.size() * (size_t) n_embd_out, 0.0f);
    std::vector<float> out_logits(fresh.size() * (size_t) n_vocab, 0.0f);
    std::vector<int32_t> logits_idx;

    for (auto seq_id : seq_order) {
        const auto & hist = new_hist[seq_id];
        const int64_t n_tokens = (int64_t) hist.size();
        // resize (not assign+zero): every element is written by the loop
        // below before the executor reads it.
        ctx->scratch_embd.resize((size_t) n_tokens * (size_t) n_embd);
        ctx->scratch_pos.resize((size_t) n_tokens);
        for (int64_t t = 0; t < n_tokens; ++t) {
            const auto & h = hist[(size_t) t];
            float * dst = ctx->scratch_embd.data() + (size_t) t * (size_t) n_embd;
            if (h.has_embd) {
                std::copy(h.embd.begin(), h.embd.end(), dst);
            } else {
                std::memcpy(dst, tok_embd + (size_t) h.token * (size_t) n_embd,
                            (size_t) n_embd * sizeof(float));
            }
            ctx->scratch_pos[(size_t) t] = (float) h.pos[0];
        }
        const auto * graph = get_graph(ctx, n_tokens, ctx->causal_attn);
        if (!graph) {
            return -1;
        }
        if (!ctx->run_inputs_seeded) {
            ctx->run_inputs = model->weight_inputs;
            ctx->run_inputs_seeded = true;
        }
        ctx->run_inputs["inp_embd"] = quant::FusionExecutorInput{ctx->scratch_embd.data(),
                                                                 (int64_t) ctx->scratch_embd.size(), nullptr};
        ctx->run_inputs["inp_pos"] = quant::FusionExecutorInput{ctx->scratch_pos.data(),
                                                                (int64_t) ctx->scratch_pos.size(), nullptr};
        std::string error;
        if (!ctx->executor.run(*graph, ctx->run_inputs, ctx->scratch_logits, &error, &ctx->scratch_embd_out)) {
            return -1;
        }
        if ((int64_t) ctx->scratch_logits.size() != n_tokens * n_vocab ||
            (int64_t) ctx->scratch_embd_out.size() != n_tokens * n_embd_out) {
            return -1;
        }
        const int64_t base = (int64_t) hist.size() - (int64_t) by_seq[seq_id].size();
        for (size_t li = 0; li < by_seq[seq_id].size(); ++li) {
            const int32_t gi = by_seq[seq_id][li];
            const int64_t t = base + (int64_t) li;
            std::memcpy(out_embd.data() + (size_t) gi * (size_t) n_embd_out,
                        ctx->scratch_embd_out.data() + (size_t) t * (size_t) n_embd_out,
                        (size_t) n_embd_out * sizeof(float));
            std::memcpy(out_logits.data() + (size_t) gi * (size_t) n_vocab,
                        ctx->scratch_logits.data() + (size_t) t * (size_t) n_vocab,
                        (size_t) n_vocab * sizeof(float));
            if (fresh[(size_t) gi].out_logits) {
                logits_idx.push_back(gi);
            }
        }
    }

    // Commit histories and outputs together.
    for (auto & [seq_id, hist] : new_hist) {
        ctx->memory.seqs[seq_id] = std::move(hist);
    }
    ctx->out_embd = std::move(out_embd);
    ctx->out_logits = std::move(out_logits);
    ctx->out_logits_idx = std::move(logits_idx);
    ctx->n_out_pos = (int32_t) fresh.size();

    // Feed the fusion_context seam with the last logits row (the seam holds
    // exactly one position; sampling loops read it via the seam ops).
    if (ctx->seam_ctx && !ctx->out_logits.empty()) {
        const int32_t last = ctx->out_logits_idx.empty() ? ctx->n_out_pos - 1 : ctx->out_logits_idx.back();
        fusion_context_set_logits(ctx->seam_ctx,
                                  ctx->out_logits.data() + (size_t) last * (size_t) n_vocab,
                                  n_vocab);
    }
    return 0;
}

float * fusion_mtmd_text_get_embeddings(struct fusion_mtmd_text_context * ctx) {
    if (!ctx || !ctx->model || !ctx->embeddings_enabled || ctx->n_out_pos <= 0 || ctx->model->n_embd <= 0) {
        return nullptr;
    }
    return ctx->out_embd.data() + (size_t) (ctx->n_out_pos - 1) * (size_t) ctx->model->n_embd;
}

float * fusion_mtmd_text_get_embeddings_ith(struct fusion_mtmd_text_context * ctx, int32_t ith) {
    if (!ctx || !ctx->model || !ctx->embeddings_enabled || ctx->n_out_pos <= 0 || ctx->model->n_embd <= 0) {
        return nullptr;
    }
    const int32_t idx = ith == -1 ? ctx->n_out_pos - 1 : ith;
    if (idx < 0 || idx >= ctx->n_out_pos) {
        return nullptr;
    }
    return ctx->out_embd.data() + (size_t) idx * (size_t) ctx->model->n_embd;
}

float * fusion_mtmd_text_get_logits_ith(struct fusion_mtmd_text_context * ctx, int32_t ith) {
    if (!ctx || !ctx->model || ctx->n_out_pos <= 0 || ctx->model->n_vocab <= 0) {
        return nullptr;
    }
    const int32_t n_vocab = ctx->model->n_vocab;
    int32_t idx = -1;
    if (!ctx->out_logits_idx.empty()) {
        const int32_t n_flagged = (int32_t) ctx->out_logits_idx.size();
        const int32_t fi = ith == -1 ? n_flagged - 1 : ith;
        if (fi < 0 || fi >= n_flagged) {
            return nullptr;
        }
        idx = ctx->out_logits_idx[(size_t) fi];
    } else {
        idx = ith == -1 ? ctx->n_out_pos - 1 : ith;
        if (idx < 0 || idx >= ctx->n_out_pos) {
            return nullptr;
        }
    }
    return ctx->out_logits.data() + (size_t) idx * (size_t) n_vocab;
}

int32_t fusion_mtmd_text_n_ctx_seq(const struct fusion_mtmd_text_context * ctx) {
    return ctx ? (int32_t) ctx->n_ctx : 0;
}

int32_t fusion_mtmd_text_n_batch(const struct fusion_mtmd_text_context * ctx) {
    return ctx ? (int32_t) ctx->n_batch : 2048;
}

int32_t fusion_mtmd_text_n_ubatch(const struct fusion_mtmd_text_context * ctx) {
    return ctx ? (int32_t) ctx->n_ubatch : 512;
}

int32_t fusion_mtmd_text_n_seq_max(const struct fusion_mtmd_text_context * ctx) {
    return ctx ? (int32_t) ctx->n_seq_max : 1;
}

int32_t fusion_mtmd_text_n_threads(struct fusion_mtmd_text_context * ctx) {
    return ctx ? ctx->n_threads : 4;
}

int32_t fusion_mtmd_text_n_threads_batch(struct fusion_mtmd_text_context * ctx) {
    return ctx ? ctx->n_threads_batch : 4;
}

void fusion_mtmd_text_set_causal_attn(struct fusion_mtmd_text_context * ctx, bool causal_attn) {
    if (ctx) {
        ctx->causal_attn = causal_attn;
    }
}

void fusion_mtmd_text_perf_context_print(const struct fusion_mtmd_text_context * ctx) {
    (void) ctx;
}

// Sequence-state wire format (helpers are static: C++ return types
// must not sit inside the extern-C block below).
// Host-endian; a scratch round-trip format for save/restore within one
// process, not a cross-machine file format:
//   "FTG1" | u32 count | per entry: u32 has_embd, i32 token, i32 pos[4],
//   and when has_embd: u32 n_embd followed by n_embd f32 values.
static void put_u32(std::vector<uint8_t> & out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back((uint8_t) ((v >> (8 * i)) & 0xff));
}
static void put_i32(std::vector<uint8_t> & out, int32_t v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    put_u32(out, u);
}
static void put_f32(std::vector<uint8_t> & out, float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    put_u32(out, u);
}

static std::vector<uint8_t> serialize_seq(const std::vector<hist_entry> & hist) {
    std::vector<uint8_t> out;
    out.reserve(12 + hist.size() * 24);
    out.push_back('F'); out.push_back('T'); out.push_back('G'); out.push_back('1');
    put_u32(out, (uint32_t) hist.size());
    for (const auto & e : hist) {
        put_u32(out, e.has_embd ? 1u : 0u);
        put_i32(out, e.token);
        for (int i = 0; i < 4; ++i) put_i32(out, e.pos[i]);
        if (e.has_embd) {
            put_u32(out, (uint32_t) e.embd.size());
            for (float v : e.embd) put_f32(out, v);
        }
    }
    return out;
}

static bool deserialize_seq(const uint8_t * src, size_t size, std::vector<hist_entry> & hist) {
    hist.clear();
    if (!src || size < 8 || std::memcmp(src, "FTG1", 4) != 0) {
        return false;
    }
    size_t off = 4;
    auto need = [&](size_t n) { return off + n <= size; };
    auto rd_u32 = [&]() {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= (uint32_t) src[off + (size_t) i] << (8 * i);
        off += 4;
        return v;
    };
    auto rd_i32 = [&]() {
        const uint32_t u = rd_u32();
        int32_t v = 0;
        std::memcpy(&v, &u, 4);
        return v;
    };
    auto rd_f32 = [&]() {
        const uint32_t u = rd_u32();
        float v = 0.0f;
        std::memcpy(&v, &u, 4);
        return v;
    };
    const uint32_t count = rd_u32();
    // Bound the reserve by the actual buffer size (each entry is >= 24
    // bytes on the wire) so a corrupt count cannot force a huge allocation.
    if (count > (size - off) / 24) {
        return false;
    }
    hist.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        if (!need(4 + 4 + 16)) return false;
        hist_entry e;
        e.has_embd = rd_u32() != 0;
        e.token = rd_i32();
        for (int k = 0; k < 4; ++k) e.pos[k] = rd_i32();
        if (e.has_embd) {
            if (!need(4)) return false;
            const uint32_t n = rd_u32();
            if (!need((size_t) n * 4)) return false;
            e.embd.reserve(n);
            for (uint32_t j = 0; j < n; ++j) e.embd.push_back(rd_f32());
        }
        hist.push_back(std::move(e));
    }
    return off == size;
}

size_t fusion_mtmd_text_state_seq_get_size(struct fusion_mtmd_text_context * ctx, fusion_mtmd_text_seq_id seq_id) {
    if (!ctx) {
        return 0;
    }
    auto it = ctx->memory.seqs.find(seq_id);
    if (it == ctx->memory.seqs.end()) {
        return 0;
    }
    return serialize_seq(it->second).size();
}

size_t fusion_mtmd_text_state_seq_get_data(struct fusion_mtmd_text_context * ctx, uint8_t * dst, size_t size,
                                           fusion_mtmd_text_seq_id seq_id) {
    if (!ctx || !dst) {
        return 0;
    }
    auto it = ctx->memory.seqs.find(seq_id);
    if (it == ctx->memory.seqs.end()) {
        return 0;
    }
    const auto bytes = serialize_seq(it->second);
    if (size < bytes.size()) {
        return 0;
    }
    std::memcpy(dst, bytes.data(), bytes.size());
    return bytes.size();
}

size_t fusion_mtmd_text_state_seq_set_data(struct fusion_mtmd_text_context * ctx, const uint8_t * src, size_t size,
                                           fusion_mtmd_text_seq_id dest_seq_id) {
    if (!ctx || !src || size == 0) {
        return 0;
    }
    std::vector<hist_entry> hist;
    if (!deserialize_seq(src, size, hist)) {
        return 0;
    }
    ctx->memory.seqs[dest_seq_id] = std::move(hist);
    return size;
}

} // extern "C"

const char * fusion_mtmd_text_arch_name(enum fusion_mtmd_text_arch arch) {
    switch (arch) {
        case FUSION_MTMD_TEXT_ARCH_QWEN3:     return "qwen3";
        case FUSION_MTMD_TEXT_ARCH_TINY_VOCA: return "tiny-voca";
        case FUSION_MTMD_TEXT_ARCH_GRANITE:   return "granite";
        case FUSION_MTMD_TEXT_ARCH_UNKNOWN:
        default:                              return "(unknown)";
    }
}

std::string fusion_mtmd_text_arch_kv_name(enum fusion_mtmd_text_arch arch, enum fusion_mtmd_text_kv key) {
    // Wire strings: exact GGUF keys. "%s" is the architecture name.
    const char * pattern = nullptr;
    switch (key) {
        case FUSION_MTMD_TEXT_KV_GENERAL_ARCHITECTURE:      return "general.architecture";
        case FUSION_MTMD_TEXT_KV_TOKENIZER_MODEL:           return "tokenizer.ggml.model";
        case FUSION_MTMD_TEXT_KV_VOCAB_SIZE:                pattern = "%s.vocab_size"; break;
        case FUSION_MTMD_TEXT_KV_CONTEXT_LENGTH:            pattern = "%s.context_length"; break;
        case FUSION_MTMD_TEXT_KV_EMBEDDING_LENGTH:          pattern = "%s.embedding_length"; break;
        case FUSION_MTMD_TEXT_KV_FEED_FORWARD_LENGTH:       pattern = "%s.feed_forward_length"; break;
        case FUSION_MTMD_TEXT_KV_BLOCK_COUNT:               pattern = "%s.block_count"; break;
        case FUSION_MTMD_TEXT_KV_ATTENTION_HEAD_COUNT:      pattern = "%s.attention.head_count"; break;
        case FUSION_MTMD_TEXT_KV_ATTENTION_HEAD_COUNT_KV:   pattern = "%s.attention.head_count_kv"; break;
        case FUSION_MTMD_TEXT_KV_ATTENTION_LAYERNORM_RMS_EPS: pattern = "%s.attention.layer_norm_rms_epsilon"; break;
        case FUSION_MTMD_TEXT_KV_ATTENTION_LAYERNORM_EPS:   pattern = "%s.attention.layer_norm_epsilon"; break;
        case FUSION_MTMD_TEXT_KV_ROPE_FREQ_BASE:            pattern = "%s.rope.freq_base"; break;
        case FUSION_MTMD_TEXT_KV_ATTENTION_CAUSAL:          pattern = "%s.attention.causal"; break;
        case FUSION_MTMD_TEXT_KV_ATTENTION_KEY_LENGTH:      pattern = "%s.attention.key_length"; break;
        case FUSION_MTMD_TEXT_KV_ATTENTION_VALUE_LENGTH:    pattern = "%s.attention.value_length"; break;
        case FUSION_MTMD_TEXT_KV_LOGIT_SCALE:               pattern = "%s.logit_scale"; break;
        case FUSION_MTMD_TEXT_KV_ROPE_SCALING_FINETUNED:    pattern = "%s.rope.scaling.finetuned"; break;
    }
    std::string out = pattern ? pattern : "%s";
    const std::string arch_name = fusion_mtmd_text_arch_name(arch);
    const size_t pos = out.find("%s");
    if (pos != std::string::npos) {
        out.replace(pos, 2, arch_name);
    }
    return out;
}
