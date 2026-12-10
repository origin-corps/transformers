#pragma once
// ============================================================================
// qckpt_format.h — .qckpt training checkpoint container (decision D-63).
//
// FORMAT DECISION RECORD (wire spec designed here; see docs/qckpt-format.md):
//
// Purpose: persist a checkpoint's NATIVE low-bit representation (D-62
// Sunforge persistence: parameters stay in their quantized block form, no
// FP master-weight copies are materialized by the container) plus named
// auxiliary sections (optimizer state, trainer metadata). This is the
// training-resume counterpart of the .quant inference container: same
// block payloads (Format ids from the existing 138-format ladder, no new
// ids), plus sections a plain .quant cannot carry.
//
// Layout (all little-endian, no padding anywhere):
//   QckptHeader (24B packed):
//     char[4] magic "QCK1" | u32 version ((major<<22)|(minor<<12)|patch,
//       current major 1 minor 0) | u32 flags (bit0 = SHA256 trailer present)
//     | u32 num_tensors | u32 num_sections | u32 config_size
//   config blob (config_size bytes; caller bytes, e.g. TransformerConfig)
//   format table: u32 num_blocks + FormatBlockEntry[num_blocks]
//   tensor table: u32 num_tensors + {u16 name_len, name, u32 block_start,
//     u32 num_blocks} per tensor
//   blocks: {u32 num_weights, u32 cb_bytes, codebook, u32 idx_bytes, indices}
//     (byte-identical framing to QuantWriter blocks)
//   sections: u32 num_sections + {u16 name_len, name, u64 byte_len, bytes}
//   SHA256 trailer (32B, always written): SHA256("QCK1" || u32le(gen=1) ||
//     payload) where payload = every byte after header+config (format table
//     .. sections end). Domain-separated D-45-style tag; QCKPT_CONTRACT_
//     GENERATION bumps on any wire-contract change.
//
// Reader rules: major version must be 1 (loud otherwise); counts are
// cross-checked against the on-disk tables; every read is bounds-checked;
// SHA mismatch fails closed. Sections are opaque named blobs at container
// level; known section payloads are validated by their parsers (optimizer
// section magic/version) and `qckpt_require_sections` fails loud naming the
// first unsupported section.
//
// Known sections: "optimizer.adamw" (QOPT payload, see below),
// "trainer.meta" (opaque caller bytes), "native.store" (NativeQuantTrainer
// flat store: per-block formats + uint8 indices + block scales + trained
// Q4/Q8 codebooks + per-block Adam m/v + step), "native.state" (frozen
// flags + sensitivity + step counters). DenseModel/MoEModel save helpers do
// not interpret trainer.meta/native.* beyond round-tripping.
// ============================================================================
#include "quant/quant_format.h"
#include "quant/tensor.h"

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace quant {

#pragma pack(push, 1)
struct QckptHeader {
    char magic[4];      // "QCK1"
    uint32_t version;   // (major<<22)|(minor<<12)|patch; current 1.0.0
    uint32_t flags;     // bit0: SHA256 trailer present
    uint32_t num_tensors;
    uint32_t num_sections;
    uint32_t config_size;
};
#pragma pack(pop)

inline constexpr uint32_t QCKPT_VERSION = (1u << 22);
inline constexpr uint32_t QCKPT_FLAG_SHA256_TAG = 1u << 0;
inline constexpr uint32_t QCKPT_CONTRACT_GENERATION = 1u;
inline constexpr size_t QCKPT_SHA256_TAG_BYTES = 32;

struct QckptSection {
    std::string name;
    std::vector<uint8_t> bytes;
};

class QckptWriter {
public:
    explicit QckptWriter(const std::string& path);
    ~QckptWriter();
    QckptWriter(const QckptWriter&) = delete;
    QckptWriter& operator=(const QckptWriter&) = delete;

    void write_header(const QckptHeader& hdr, const uint8_t* config_data);
    void write_format_table(const std::vector<FormatBlockEntry>& entries);
    void write_block(const BlockData& block);
    void write_tensor_table(const std::vector<TensorEntry>& entries,
                            const std::vector<std::string>& names);
    void write_sections(const std::vector<QckptSection>& sections);
    void close();

private:
    std::ofstream file_;
    std::string path_;
    size_t payload_start_ = 0;
    uint32_t flags_ = 0;
    bool closed_ = false;
};

// Encodes named tensors as codec blocks (256-weight chunks via
// quantize_block_all) into the writer. Shared by DenseModel/MoEModel
// save_qckpt so both emit identical block framing.
bool qckpt_encode_tensors_into(QckptWriter& writer,
                               const std::vector<std::pair<std::string, Tensor>>& named,
                               Format fmt, std::string& error);

class QckptReader {
public:
    explicit QckptReader(const std::string& path);
    ~QckptReader();
    QckptReader(const QckptReader&) = delete;
    QckptReader& operator=(const QckptReader&) = delete;

    bool valid() const { return valid_; }
    const std::string& error() const { return error_; }
    const QckptHeader& header() const { return header_; }
    std::vector<uint8_t> read_config() const;
    std::vector<std::string> tensor_names() const;
    // Dequantized tensor (flat {total_weights}); empty Tensor on any
    // out-of-range/corrupt range (fail-closed, mirroring QuantReader).
    Tensor read_tensor(const std::string& name) const;
    // Raw encoded blocks for a tensor (bitwise block-level access).
    std::vector<BlockData> read_blocks(const std::string& name) const;
    size_t num_blocks() const { return num_format_blocks_; }
    // All sections by name (names are unique-enforced at write; a corrupt
    // file with duplicates keeps the first occurrence read).
    std::map<std::string, std::vector<uint8_t>> sections() const;
    bool has_sha256_tag() const { return (header_.flags & QCKPT_FLAG_SHA256_TAG) != 0; }
    bool verify_integrity() const;

private:
    std::vector<uint8_t> data_;
    QckptHeader header_{};
    size_t format_table_offset_ = 0;
    size_t tensor_table_offset_ = 0;
    size_t sections_offset_ = 0; // start of the u32 section count in payload
    size_t payload_end_ = 0;     // excludes SHA trailer when tagged
    uint32_t num_format_blocks_ = 0;
    uint32_t num_tensors_ = 0;
    uint32_t num_sections_ = 0;
    std::vector<FormatBlockEntry> cached_ft_;
    std::vector<size_t> block_offsets_;
    bool valid_ = false;
    std::string error_;
};

// Loud section allowlist check: fails naming the first unsupported section.
bool qckpt_require_sections(const std::map<std::string, std::vector<uint8_t>>& sections,
                            const std::vector<std::string>& allowed, std::string& error);

// ---- optimizer.adamw section payload ("QOPT") -------------------------------
// Layout: "QOPT" | u32 version=1 | u64 step | f32 lr | f32 weight_decay |
// u32 num_params | per param: string name (u64 len+bytes), u64 m_numel +
// m f32 bytes, u64 v_numel + v bytes, u64 u_numel + u bytes (numel 0 = absent).
struct QckptOptimizerEntry {
    std::string name;
    Tensor m, v, u;
};
struct QckptOptimizerState {
    uint64_t step = 0;
    float lr = 0.0f;
    float weight_decay = 0.0f;
    std::vector<QckptOptimizerEntry> entries;
};

bool qckpt_serialize_optimizer(const QckptOptimizerState& state,
                               std::vector<uint8_t>& out, std::string& error);
bool qckpt_parse_optimizer(const uint8_t* data, size_t size,
                           QckptOptimizerState& out, std::string& error);

// ---- native.store / native.state payloads (NativeQuantTrainer) --------------
// "native.store" (NQST v1): "NQST" | u32 ver=1 | u64 total_params |
// u64 block_size | u64 num_blocks | formats[num_blocks] u8 |
// indices[total_params] u8 | block_scales[num_blocks] f32 |
// scale_m[num_blocks] f32 | scale_v[num_blocks] f32 |
// q4_codebook[16] f32 | q8_codebook[256] f32.
// Indices are the TRAINED-time native codes (load copies them verbatim into
// the store; no re-quantization, no FP master copy — D-62 binding).
// "native.state" (NQSS v1): "NQSS" | u32 ver=1 | u64 step | u64 sens_step |
// f64 best_eval_loss | frozen[total_params] u8 | sensitivity[total_params] f32.
struct QckptNativeStore {
    uint64_t total_params = 0;
    uint64_t block_size = 0;
    uint64_t num_blocks = 0;
    std::vector<uint8_t> formats;      // [num_blocks] NativeFormat values
    std::vector<uint8_t> indices;      // [total_params]
    std::vector<float> block_scales;   // [num_blocks]
    std::vector<float> scale_m;        // [num_blocks]
    std::vector<float> scale_v;        // [num_blocks]
    std::vector<float> q4_codebook;    // [16]
    std::vector<float> q8_codebook;    // [256]
};
struct QckptNativeState {
    uint64_t step = 0;
    uint64_t sens_step = 0;
    double best_eval_loss = 0.0;
    std::vector<uint8_t> frozen;       // [total_params]
    std::vector<float> sensitivity;    // [total_params]
};

bool qckpt_serialize_native_store(const QckptNativeStore& s,
                                  std::vector<uint8_t>& out, std::string& error);
bool qckpt_parse_native_store(const uint8_t* data, size_t size,
                              QckptNativeStore& out, std::string& error);
bool qckpt_serialize_native_state(const QckptNativeState& s,
                                  std::vector<uint8_t>& out, std::string& error);
bool qckpt_parse_native_state(const uint8_t* data, size_t size,
                              QckptNativeState& out, std::string& error);

// AdamW bridge (implemented in src/trainer/qckpt_optimizer_bridge.cpp to
// keep quant_format free of trainer dependencies). `names` maps every
// optimizer-tracked param tensor to its checkpoint name; missing mappings
// fail loud naming the tensor address.
class Optimizer;
bool qckpt_optimizer_from_adamw(
    const Optimizer& opt,
    const std::unordered_map<const Tensor*, std::string>& names,
    QckptOptimizerState& out, std::string& error);
bool qckpt_restore_adamw(
    Optimizer& opt, const QckptOptimizerState& state,
    const std::unordered_map<std::string, Tensor*>& by_name, std::string& error);

} // namespace quant
