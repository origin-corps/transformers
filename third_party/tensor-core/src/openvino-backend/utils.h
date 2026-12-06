#include "quant_tensor_decoder.h"
#include "quant_tensor_impl.h"
#include "openvino-backend-extra.h"
#include "quant_tensor_openvino.h"
#include "model-cache.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <openvino/runtime/core.hpp>
#include <openvino/runtime/infer_request.hpp>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// Cache key for a translated/compiled graph. Node count plus the two end node names identify a
// graph during inference, where the same few graphs repeat for the whole session. The list of
// external input names below tells those apart more precisely, but it walks every node and every
// src slot, so it is built only when QUANT_TENSOR_OPENVINO_FULL_GRAPH_KEY is set. Sampler row names are
// always included, along with weight allocation generations. Static or unqualified image graphs
// also include input shapes. Op tests run many small graphs that can share a node count and end
// names, and need the full key.
struct graph_key {
    int n_nodes;
    int n_leaves;
    std::string first_node_name;
    std::string last_node_name;
    // External source descriptors, sampler row names and image shapes.
    std::vector<std::string> input_srcs;
    // Process-local identities used only by the private cache key.
    std::vector<size_t> weight_buffer_ids;

    graph_key(const quant_tensor_cgraph * cgraph, bool include_inputs = false, bool dynamic_vision = false) :
        n_nodes(cgraph->n_nodes), n_leaves(cgraph->n_leafs) {
        if (n_nodes > 0) {
            first_node_name = cgraph->nodes[0]->name;
            last_node_name = cgraph->nodes[n_nodes - 1]->name;
        }

        std::unordered_set<quant_tensor_backend_buffer_t> weight_buffers;
        for (int i = 0; i < n_nodes; ++i) {
            const auto * node = cgraph->nodes[i];
            if (node->op == QUANT_TENSOR_OP_MUL_MAT && quant_tensor_prec_get_src(node, 1) == QUANT_TENSOR_PREC_F32) {
                // Node precision guards are part of the compiled graph, including in the dynamic disk cache.
                input_srcs.push_back("f32_matmul_" + std::to_string(i));
            }
            // A later model load may use the same graph names and shapes but new
            // weights. Allocation generations survive pointer reuse, whereas
            // the lightweight topology key alone would select stale Constants.
            for (const auto * src : node->src) {
                if (!src) {
                    continue;
                }
                const auto * root = src->view_src ? src->view_src : src;
                const auto buffer = root->buffer;
                if (buffer && buffer->usage == QUANT_TENSOR_BACKEND_BUFFER_USAGE_WEIGHTS &&
                    weight_buffers.insert(buffer).second) {
                    const auto id = quant_tensor_backend_openvino_buffer_get_ctx_id(buffer);
                    if (id != 0) {
                        weight_buffer_ids.push_back(id);
                    }
                }
            }
            if (Quant-tensorOvDecoder::is_sampling_view(node)) {
                input_srcs.push_back("sampling_row_" + std::string(node->name) + "#n" + std::to_string(i));
            }
            // The output set is part of the model (one Result per output). Enabling outputs on an existing graph,
            // e.g. llama_set_embeddings_layer_inp() for a DFlash/DSpark drafter, changes only the flags.
            if (node->flags & QUANT_TENSOR_TENSOR_FLAG_OUTPUT) {
                input_srcs.push_back("output_" + std::string(node->name) + "#n" + std::to_string(i));
            }
            // Qualified vision graphs reuse a fixed model configuration; only spatial sizes vary.
            // Static or unqualified image graphs keep their full input shape in the key.
            if (!dynamic_vision && (node->op == QUANT_TENSOR_OP_CONV_2D || node->op == QUANT_TENSOR_OP_CONV_2D_DW ||
                 node->op == QUANT_TENSOR_OP_IM2COL) && node->src[1] != nullptr) {
                const auto * input = node->src[1];
                const auto * root = input->view_src ? input->view_src : input;
                // Gemma4 normalizes image pixels with SCALE before patch extraction.
                while (root->op == QUANT_TENSOR_OP_SCALE && root->src[0]) {
                    root = root->src[0]->view_src ? root->src[0]->view_src : root->src[0];
                }
                if (root->flags & QUANT_TENSOR_TENSOR_FLAG_INPUT) {
                    std::string shape = "image_input_" + std::to_string(i) + ":" + root->name;
                    for (int dim = 0; dim < QUANT_TENSOR_MAX_DIMS; ++dim) {
                        shape += ":" + std::to_string(root->ne[dim]);
                    }
                    input_srcs.push_back(std::move(shape));
                }
            }
        }

        static const bool full_key = quant_tensor_openvino_getenv_int("QUANT_TENSOR_OPENVINO_FULL_GRAPH_KEY") != 0;
        if (!full_key && !include_inputs) {
            return;
        }

        std::unordered_set<const quant_tensor_tensor *> node_set;
        node_set.reserve(cgraph->n_nodes);
        for (int i = 0; i < cgraph->n_nodes; i++) {
            node_set.insert(cgraph->nodes[i]);
        }

        for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
            const quant_tensor_tensor * node = cgraph->nodes[node_idx];
            for (int src_idx = 0; src_idx < QUANT_TENSOR_MAX_SRC; src_idx++) {
                const quant_tensor_tensor * src = node->src[src_idx];
                if (src == nullptr || src->buffer == nullptr || node_set.count(src) || src->buffer->usage == QUANT_TENSOR_BACKEND_BUFFER_USAGE_WEIGHTS) {
                    continue;
                }
                input_srcs.push_back(Quant-tensorOvDecoder::get_tensor_name(cgraph, src) + ":" + std::to_string(src_idx) +
                                          ":" + Quant-tensorOvDecoder::compute_op_type(node));
            }
        }
    }

    bool operator==(const graph_key & other) const {
        return n_nodes == other.n_nodes && n_leaves == other.n_leaves &&
               first_node_name == other.first_node_name &&
               last_node_name == other.last_node_name && input_srcs == other.input_srcs &&
               weight_buffer_ids == other.weight_buffer_ids;
    }
};

struct graph_key_hash {
    size_t operator()(const graph_key & key) const {
        size_t hash = std::hash<int>{}(key.n_nodes);
        hash ^= std::hash<int>{}(key.n_leaves) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        if (key.n_nodes > 0) {
            hash ^= std::hash<std::string>{}(key.first_node_name) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
            hash ^= std::hash<std::string>{}(key.last_node_name) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        }
        for (const auto & s : key.input_srcs) {
            hash ^= std::hash<std::string>{}(s) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        }
        for (const auto id : key.weight_buffer_ids) {
            hash ^= std::hash<size_t>{}(id) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        }
        return hash;
    }
};

// One compiled model of a static graph: its phase, KV window, SWA window and output count.
struct ov_static_variant_key {
    bool prefill = false;
    int attention_size = -1;
    int attention_size_swa = -1;
    int output_len = 1;

    bool operator<(const ov_static_variant_key & other) const {
        return std::tie(prefill, output_len, attention_size_swa, attention_size) <
               std::tie(other.prefill, other.output_len, other.attention_size_swa, other.attention_size);
    }

    bool operator==(const ov_static_variant_key & other) const { return !(*this < other) && !(other < *this); }
};

struct ov_static_variant {
    ov::CompiledModel model;
    // Created on first use, so only the requests a run needs hold NPU memory.
    std::shared_ptr<ov::InferRequest> request;
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
};

struct decoder_runtime_ctx {
    decoder_runtime_ctx(std::shared_ptr<std::mutex> mutex) : mutex(std::move(mutex)) {}

    std::shared_ptr<std::mutex> mutex;
    std::shared_ptr<Quant-tensorOvDecoder> ptr;
    // key of ptr's model in ov_compiled_model_cache, to drop it when the graph is converted again
    std::string shared_key;
    std::vector<std::pair<std::string, ov::VariableState>> replay_writebacks;

    // Static path: the compiled models of this graph with their requests (ov_graph_compute_static).
    std::map<ov_static_variant_key, ov_static_variant> variants;
    // The prefill models only write the KV cache; logits come from one decode step (QUANT_TENSOR_OPENVINO_KV_ONLY_PREFILL).
    bool kv_only_prefill = false;
    bool decode_unfold = false;
    uint64_t cache_base_extra = 0;
    // With a model cache, every window of a phase is exported (or imported) on the first call of that phase.
    bool prefill_prepared = false;
    bool decode_prepared = false;
    // NPU weightless bank: the weights file and NPUW bank of every blob of this graph, and the file's layout once
    // it is known in this process (new blobs resolve their weights through it).
    std::string weights_path;
    std::string weights_bank;
    std::shared_ptr<quant_tensor_openvino_weights_layout> weights_layout;
};

struct ov_compiled_graph {
    ov::CompiledModel decode;
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
};

// Only compilation and cache publication use this mutex. Requests, decoders and
// sequence state belong to individual backend contexts and never enter this cache.
struct ov_compiled_model_cache {
    std::mutex mutex;
    std::unordered_map<std::string, ov_compiled_graph> graphs;
    size_t backend_count = 0;
};

// Private to one backend instance. Only compiled_cache is shared with other
// instances; clearing these local caches cannot invalidate their requests.
struct ov_runtime_context {
    // Serializes calls on this backend only, not inference in other contexts.
    std::mutex execution_mutex;
    std::shared_ptr<ov_compiled_model_cache> compiled_cache;
    mutable std::mutex ctx_mutex;
    std::string device;
    bool stateful;
    std::unordered_map<graph_key, std::shared_ptr<decoder_runtime_ctx>, graph_key_hash> decoder_cache;
    std::unordered_map<graph_key, std::shared_ptr<ov::InferRequest>, graph_key_hash> infer_request_cache;
    std::unordered_map<graph_key, std::vector<std::string>, graph_key_hash> ov_input_names_cache;
    std::unordered_map<graph_key, std::vector<std::string>, graph_key_hash> ov_output_names_cache;
    // LRU order of decoder_cache's keys, oldest (least recently used) at the front. A pipeline
    // that interleaves distinct graph shapes every call -- e.g. DFlash cycling target/draft/
    // injection graphs every round -- needs a slot per shape open at once; a single-entry cache
    // would evict and recompile all of them, every call, forever.
    std::list<graph_key> lru_keys;
    static constexpr size_t max_cached_graphs = 8;
    size_t stateful_kv_size;
    std::map<std::string, std::string> kv_state_input_name_map;
    // compute-only copies of graphs that carry unselected quant_tensor_build_forward_select() branches
    struct compute_graph {
        quant_tensor_cgraph graph;
        std::vector<quant_tensor_tensor *> nodes;
    };
    std::unordered_map<const quant_tensor_cgraph *, compute_graph> compute_graphs;

    ov_runtime_context() : device("CPU"), stateful(false), stateful_kv_size(0) {}

    // Mark `key` as the most recently used entry. Call on every cache hit and after inserting a
    // new entry, so eviction always picks the graph shape that has gone longest unused.
    void touch_locked(const graph_key & key) {
        lru_keys.remove(key);
        lru_keys.push_back(key);
    }

    // Drop the least recently used graph shape's compiled model and its associated per-key
    // caches. Leaves every other shape's compiled model intact.
    void evict_lru_locked() {
        if (lru_keys.empty()) {
            return;
        }
        graph_key victim = lru_keys.front();
        lru_keys.pop_front();
        decoder_cache.erase(victim);
        infer_request_cache.erase(victim);
        ov_input_names_cache.erase(victim);
        ov_output_names_cache.erase(victim);
    }

    // Make room for one more graph shape if the cache is at capacity, then mark `key` as most
    // recently used. Call right after inserting `key` into decoder_cache.
    void admit_locked(const graph_key & key) {
        while (decoder_cache.size() > max_cached_graphs) {
            evict_lru_locked();
        }
        touch_locked(key);
    }

    void clear_caches_locked() {
        decoder_cache.clear();
        infer_request_cache.clear();
        ov_input_names_cache.clear();
        ov_output_names_cache.clear();
        lru_keys.clear();
        kv_state_input_name_map.clear();
        stateful_kv_size = 0;
    }

    void clear_caches() {
        std::lock_guard<std::mutex> lock(ctx_mutex);
        clear_caches_locked();
    }
};

enum quant_tensor_status ov_graph_compute(struct quant_tensor_cgraph * cgraph, quant_tensor_backend_t backend);

void print_input_tensor_info(const std::string & name, const ov::Tensor & tensor);

void print_output_tensor_info(const std::string & name, const ov::Tensor & tensor, const void * output_dst);

template <typename T>
std::vector<T> pad_input(const T * data,
                         size_t rows,
                         size_t cols,
                         size_t padded_rows,
                         size_t padded_cols,
                         T pad_value) {
    std::vector<T> padded(padded_rows * padded_cols, pad_value);

    for (size_t i = 0; i < std::min(rows, padded_rows); ++i) {
        for (size_t j = 0; j < std::min(cols, padded_cols); ++j) {
            padded[i * padded_cols + j] = data[i * cols + j];
        }
    }

    return padded;
}

template <typename T>
std::vector<T> pad_input(const quant_tensor_tensor * tensor, size_t padded_rows, size_t padded_cols, T pad_value) {
    return pad_input<T>(reinterpret_cast<const T *>(tensor->data),
                        static_cast<size_t>(tensor->ne[1]),  // rows
                        static_cast<size_t>(tensor->ne[0]),  // cols
                        padded_rows, padded_cols, pad_value);
}

const quant_tensor_tensor * get_inp_pos_tensor(struct quant_tensor_cgraph * cgraph);

int64_t get_inp_pos_n_tokens(struct quant_tensor_cgraph * cgraph, const quant_tensor_tensor * inp_pos);

bool get_is_prefill(struct quant_tensor_cgraph * cgraph, const quant_tensor_tensor * inp_pos);

bool is_naive(struct quant_tensor_cgraph * cgraph);

/**
 * @brief Heuristically checks whether the given computation graph is a split-model fragment.
 * @param cgraph Pointer to the QUANT_TENSOR computation graph to analyze.
 * @return true if the graph is identified as split; otherwise false.
 */
bool is_model_splitted(struct quant_tensor_cgraph * cgraph);
