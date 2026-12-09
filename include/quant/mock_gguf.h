#pragma once

// mock_gguf.h - in-memory container-file writer/parser for arch tests.
//
// Change notice: new Fusion test-support code for the pinned upstream
// architecture wave (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843).
// Changed: minimal GGUF *wire* writer/reader (magic, version, metadata
// KV entries, tensor infos; tensor payloads are not materialized) so
// arch builders can be verified headlessly without model files.
// GGUF wire strings and type codes are unchanged.

#include <quant/arch_model.h>

#include <cstdint>
#include <string>
#include <vector>

namespace quant {

// In-memory GGUF-shaped bytes: header + KV + tensor infos + padding to
// the wire alignment. Tensor *data* is addressed by offset but not
// stored; arch loading only needs metadata + the tensor table.
class MockGgufWriter {
public:
    void add_u32(const std::string& key, uint32_t value);
    void add_i32(const std::string& key, int32_t value);
    void add_u64(const std::string& key, uint64_t value);
    void add_i64(const std::string& key, int64_t value);
    void add_f32(const std::string& key, float value);
    void add_f64(const std::string& key, double value);
    void add_bool(const std::string& key, bool value);
    void add_str(const std::string& key, const std::string& value);
    void add_u32_array(const std::string& key, const std::vector<uint32_t>& values);
    void add_i32_array(const std::string& key, const std::vector<int32_t>& values);
    void add_f32_array(const std::string& key, const std::vector<float>& values);
    // dims in Fusion order {ne0, ne1, ne2, ne3} (trailing 1s trimmed on wire)
    void add_tensor(const std::string& name, std::array<int64_t, 4> dims, ArchElemType type = ArchElemType::F32);

    std::vector<uint8_t> build() const;

private:
    struct KvEntry {
        std::string key;
        FusionKvValue value;
    };
    struct TensorEntry {
        std::string name;
        std::array<int64_t, 4> dims{1, 1, 1, 1};
        ArchElemType type = ArchElemType::F32;
    };
    std::vector<KvEntry> kv_;
    std::vector<TensorEntry> tensors_;
};

// Parse MockGgufWriter bytes (also accepts well-formed files produced the
// same way). Throws std::runtime_error on malformed input.
FusionFileManifest parse_mock_gguf(const std::vector<uint8_t>& bytes);

// ---- synthetic file specs for the W2 archs (header-only mock files) ----
// Small dims by default; tensor tables exactly match what each arch's
// load_arch_tensors requests, so spec/loader drift fails the test.
struct MockArchSpec {
    std::string wire; // GGUF general.architecture wire string
    uint32_t n_vocab = 50;
    uint32_t n_layer = 2;
    uint32_t n_embd = 32;
    uint32_t n_head = 4;
    uint32_t n_head_kv = 2;
    uint32_t n_ff = 64;
    uint32_t n_expert = 0;       // llama MoE branch when > 0
    uint32_t n_expert_used = 2;
    uint32_t n_ff_shexp = 0;
    bool include_output = false; // otherwise the tok_embd fallback is used
    bool seq_ffn = false;        // dense FFN has up/down only (no gate tensor)
    bool post_norms = false;     // attn/ffn post norms instead of pre norms
    uint32_t qk_norm_q_dim = 0;  // attn_q_norm width when > 0
    uint32_t qk_norm_k_dim = 0;  // attn_k_norm width when > 0
    bool shexp_gate_inp = false; // ffn_gate_inp_shexp tensor in the MoE branch
    bool attn_post_as_ffn_norm = false; // attn_post_norm tensor instead of ffn_norm
    // Layer-norm cluster extensions (all default off; W3 specs unchanged).
    bool norm_bias = false;       // *_norm bias tensors (attn/ffn/output/tok)
    bool wo_bias = false;         // attn_output bias tensor
    bool ff_bias = false;         // ffn_up / ffn_down bias tensors
    bool ff_gate_bias = false;    // ffn_gate bias tensor (additional)
    bool ffn_act_scales = false;  // sequential-FFN activation scales tensor
    bool attn_gate = false;       // per-head attention gate tensor (attn_gate.weight)
    bool layer_out_scale = false; // per-layer output scale tensor (layer_output_scale)
    bool fused_qkv = false;       // one attn_qkv tensor instead of q/k/v
    bool fused_qkv_bias = false;  // attn_qkv bias tensor (fused path only)
    bool second_attn_norm = false; // attn_norm_2 weight (+bias when norm_bias)
    bool tok_norm = false;        // token_embd_norm weight (+bias when norm_bias)
    bool output_bias = false;     // output bias tensor
    bool omit_ffn_norm = false;   // no ffn_norm tensor (parallel-residual archs)
    bool parallel_residual = false; // use_parallel_residual metadata bool
    // Wave-5 extensions (all default off; earlier specs unchanged).
    bool exp_probs_b = false;     // ffn_exp_probs_b router bias tensor (MoE branch)
    bool attn_sinks = false;      // attn_sinks weight tensor per layer
    bool expert_biases = false;   // gate/up/down expert bias tensors (MoE branch)
    bool pos_embd = false;        // learned position embedding tensor
    bool qk_norm_2d = false;      // q/k norm tensors are [head_dim, n_head(_kv)]
    uint32_t dense_lead = 0xFFFFFFFFu; // layers before this index are dense in a mixed file
    bool has_dense_lead = false;
    uint32_t moe_step = 0;        // interleave_moe_layer_step metadata when > 0
    int32_t gating_wire = -1;     // expert_gating_func metadata when >= 0
    bool expert_weights_norm = false; // expert_weights_norm metadata bool
    bool ffn_up_fused = false;    // dense branch: ffn_up packs gate+up halves
    uint32_t rot_dim = 0;         // rope dimension override when > 0 (partial rope)
    bool extra_post_norms = false; // add attn_post_norm + ffn_post_norm on top of pre norms
};

std::vector<uint8_t> build_mock_dense_bytes(const MockArchSpec& spec);
std::vector<uint8_t> build_mock_qwen_bytes(const MockArchSpec& spec);
std::vector<uint8_t> build_mock_qwen2_bytes(const MockArchSpec& spec);
std::vector<uint8_t> build_mock_qwen3_bytes(const MockArchSpec& spec);

} // namespace quant
