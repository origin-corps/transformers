#pragma once
#include "quant/types.h"
#include "quant/tensor.h"
#include "quant/codebook.h"
#include <string>
#include <vector>
#include <fstream>
#include <memory>
#include <unordered_map>

namespace quant {

class MappedFile;

#pragma pack(push, 1)
struct QuantHeader {
    char magic[4];      // "QUA1"
    uint32_t version;   // packed: major<<22 | minor<<12 | patch
    uint32_t flags;
    uint32_t config_size;
};

struct FormatBlockEntry {
    uint32_t block_id;
    uint8_t format;    // Format enum value (0..14, see quant/types.h Format)
    uint32_t cb_bytes; // codebook size in bytes
};

struct TensorEntry {
    uint16_t name_len;
    uint32_t block_start;
    uint32_t num_blocks;
};
#pragma pack(pop)

struct BlockData {
    Format format;
    std::vector<uint8_t> codebook;
    std::vector<uint8_t> indices;
    uint32_t num_weights;
};

// D-45 (.quant SHA256 tag): header `flags` bit indicating a 32-byte SHA256
// trailer at EOF. Trailer = SHA256( QUANT_CONTRACT_GENERATION (u32 LE) ||
// payload bytes ), where payload = every byte after the header + config
// (format table + tensor table + blocks + dedup blobs). Legacy tag-less files
// (bit clear) auto-detect and read unchanged.
constexpr uint32_t QUANT_FLAG_SHA256_TAG = 1u << 0;
// Additive wire section (adapters/quant_wire): a trailing ModelWireFile
// section (bitwise tensors + all metadata) appended after the native blocks,
// inside the SHA256 payload. Legacy readers ignore trailing bytes after the
// last block; new readers require this bit. See adapters/quant_wire.h.
constexpr uint32_t QUANT_FLAG_WIRE_SECTION = 1u << 1;
// Hadamard-folded native blocks: weights are stored in the pre-rotation
// (folded) basis; readers that understand prism.hadamard un-rotate in
// flight at load (the FHM1 config blob carries the metadata). Readers
// that ignore this bit would run folded weights as primal (wrong
// results), so engines must check this flag before serving such files.
constexpr uint32_t QUANT_FLAG_HADAMARD_FOLDED = 1u << 2;
// "format-contract generation" hashed into the D-45 tag; bump on any wire
// format-contract change (FORMAT_COUNT / id-layout / codec contract).
constexpr uint32_t QUANT_CONTRACT_GENERATION = 1u;
constexpr size_t QUANT_SHA256_TAG_BYTES = 32;

// ===========================================================================
// QuantMagic container v1 (spec: .plan/docs/operation-clean/
// QUANTMAGIC-SPEC-2026-12-10.md). Optional fixed-size prefix before
// QuantHeader, GGUF-style: "QMGC" magic + packed version + header_len +
// flags + total_len. The QuantHeader payload underneath is byte-identical
// to a legacy QUA1 file; readers sniff the first 4 bytes and accept both.
// Format ids are never renumbered — versioning lives here (container) and
// in the per-format cell-table codec generation.
// ===========================================================================
constexpr char QUANTMAGIC_MAGIC[4] = {'Q', 'M', 'G', 'C'};
constexpr uint32_t QUANTMAGIC_VERSION = (1u << 22); // major 1, minor 0, patch 0
constexpr uint32_t QUANTMAGIC_MAX_SUPPORTED_MAJOR = 1u;
constexpr size_t QUANTMAGIC_PREFIX_BYTES = 24; // magic4 ver4 hlen4 flags4 totlen8
// FLAG-BIT OWNERSHIP (collision fix, 2026-12-13): QuantHeader.flags bit1 is
// owned by QUANT_FLAG_WIRE_SECTION above and must never be reused. The
// QuantMagic *prefix* carries its own flags word, so the prefix bit stays
// at 1u<<1 in that separate word; the QuantHeader mirror bit is a distinct
// bit (1u<<3) and is what readers test via header().flags.
constexpr uint32_t QUANT_FLAG_QUANTMAGIC = 1u << 3;
// Prefix-word bit (separate flags word at file offset 12; never tested
// against QuantHeader.flags). Spec QUANTMAGIC-SPEC-2026-12-10 section 3.
constexpr uint32_t QUANTMAGIC_PREFIX_FLAG = 1u << 1;
constexpr uint32_t QUANT_FLAG_HAS_CELL_TABLE = 1u << 2;

#pragma pack(push, 1)
// One QuantMagic cell-table record (16 bytes): codec generation per format.
struct QuantCellRecord {
    uint8_t  format_id;
    uint8_t  codec_gen;     // 0 = legacy generation (all current codecs)
    uint16_t reserved;      // must be 0 in v1
    uint32_t block_count;
    uint32_t payload_bytes; // sum of codebook + indices bytes for this format
    uint32_t reserved2;     // must be 0 in v1
};
#pragma pack(pop)
static_assert(sizeof(QuantCellRecord) == 16, "QuantCellRecord is 16 bytes on disk in v1");

class QuantWriter {
public:
    explicit QuantWriter(const std::string& path);
    ~QuantWriter();

    void write_header(const QuantHeader& hdr, const uint8_t* config_data);
    void write_format_table(const std::vector<FormatBlockEntry>& entries);
    void write_block(const BlockData& block);
    void write_raw(const char* data, size_t size);
    // Content-addressed dedup write: returns offset, skips duplicate blobs
    size_t write_dedup(const uint8_t* data, size_t size);
    void write_tensor_table(const std::vector<TensorEntry>& entries,
                            const std::vector<std::string>& names);
    void close();

    // QuantMagic container opt-in (see QUANTMAGIC_* constants above): when
    // true, write_header emits the 24-byte "QMGC" prefix before QuantHeader.
    // Default false = byte-identical legacy QUA1 output. Call before
    // write_header.
    void set_quantmagic(bool on) { quantmagic_ = on; }
    // Optional QuantMagic cell table: call after write_header, before
    // write_format_table. Records per-format codec generation + payload
    // accounting. The D-45 hashed payload starts after the cell table.
    void write_cell_table(const std::vector<QuantCellRecord>& cells);

private:
    std::ofstream file_;
    struct BlobIndex { size_t offset; size_t size; };
    std::unordered_map<std::string, BlobIndex> blob_index_; // hex_sha256 -> {offset, size}
    // D-45: path for read-back, payload start (after header+config), written flags.
    std::string path_;
    size_t payload_start_ = 0;
    uint32_t flags_ = 0;
    // QuantMagic: opt-in flag, cell-table marker, QuantHeader offset (0 legacy).
    bool quantmagic_ = false;
    bool cell_table_written_ = false;
    size_t header_start_ = 0;
};

class QuantReader {
public:
    explicit QuantReader(const std::string& path);
    ~QuantReader();
    QuantReader(const QuantReader&) = delete;
    QuantReader& operator=(const QuantReader&) = delete;
    QuantReader(QuantReader&&) noexcept = default;
    QuantReader& operator=(QuantReader&&) noexcept = default;

    const QuantHeader& header() const;
    std::vector<uint8_t> read_config() const;
    std::vector<FormatBlockEntry> read_format_table() const;
    BlockData read_block(uint32_t block_id) const;
    size_t num_blocks() const;

    // Read a named tensor's blocks and reconstruct
    Tensor read_tensor(const std::string& name) const;
    std::vector<std::string> tensor_names() const;

    // Random-access block reader using the prebuilt offset index (O(1)).
    // P0 hardening (crafted-.quant OOB read): block_ptr() and read_block()
    // bounds-check, but block_offset()/format_entry() used raw operator[] —
    // a file-controlled block id (via tensor_blocks start/count or a direct
    // caller) read past the vectors (UB/crash). Now fail-closed:
    //   block_offset()  -> SIZE_MAX sentinel on OOB (callers must check;
    //                        block_ptr() already returns nullptr there).
    //   format_entry()  -> static invalid entry (format byte 0xFF) on OOB;
    //                        every consumer maps out-of-range wire formats to
    //                        Format::Q_32, and dequantize_block_all's default
    //                        arm is a no-op, so a corrupt id decodes zeros.
    // tensor_blocks() additionally validates start/count against the table
    // (start + count <= num_blocks, overflow-safe), so engine bid math
    // (start + r*bpr + blk) can never escape the index.
    const uint8_t* block_ptr(uint32_t block_id) const;
    size_t block_offset(uint32_t block_id) const {
        if (block_id >= (uint32_t)block_offsets_.size()) return (size_t)-1;
        return block_offsets_[block_id];
    }
    const FormatBlockEntry& format_entry(uint32_t block_id) const {
        if (block_id >= (uint32_t)cached_ft_.size()) return invalid_entry();
        return cached_ft_[block_id];
    }
    // Fail-closed sentinel for out-of-range format_entry(). Wire byte 0xFF
    // is outside the valid v3 set, so every consumer maps it to Format::Q_32
    // and dequantize_block_all's default arm decodes zeros (no-op).
    static const FormatBlockEntry& invalid_entry() {
        static const FormatBlockEntry kInvalid{0xFFFFFFFFu, 0xFF, 0};
        return kInvalid;
    }
    // Range gate for file-controlled (start, count) pairs: overflow-safe
    // start + count <= num_blocks. tensor_blocks()/read_tensor()/
    // tensor_formats() reject corrupt ranges instead of walking OOB.
    bool range_ok(uint32_t start, uint32_t count) const {
        if (count == 0) return start <= num_format_blocks_;
        if (start >= num_format_blocks_) return false;
        return count <= num_format_blocks_ - start;
    }
    // Byte sizes of a stored block payload. False when the id is out of
    // range or the stored cb/idx sizes would run past the mapping — callers
    // that advance past block_ptr()'s 8 guaranteed header bytes must gate
    // on this first (crafted cb/idx otherwise reach OOB).
    bool block_sizes(uint32_t block_id, uint32_t* cb_bytes, uint32_t* idx_bytes) const;
    bool tensor_blocks(const std::string& name, uint32_t& start, uint32_t& count) const;

    // Check if file was successfully opened AND fully validated.
    // P0 fix: old valid() returned true whenever data_ != nullptr, so a
    // corrupt-magic file that bailed mid-parse still looked valid. valid_
    // flips true only after the whole header walk succeeds.
    bool valid() const { return valid_; }

    // D-45 (.quant SHA256 tag): verify payload integrity. Legacy tag-less
    // files (QUANT_FLAG_SHA256_TAG clear) auto-detect and return true.
    // Returns false on hash mismatch / truncation (fail closed).
    bool verify_integrity() const;

    // True when a D-45 SHA256 trailer is present.
    bool has_sha256_tag() const { return (header_.flags & QUANT_FLAG_SHA256_TAG) != 0; }

    // QuantMagic container (spec QUANTMAGIC-SPEC-2026-12-10.md): true when the
    // file carries a "QMGC" prefix. Legacy QUA1 files report false.
    bool is_quantmagic() const { return is_quantmagic_; }
    uint32_t quantmagic_version() const { return quantmagic_version_; }
    const std::vector<QuantCellRecord>& cell_table() const { return cells_; }
    // Codec generation recorded for a format in the cell table (0 = legacy
    // generation; also returned for files without a cell table).
    uint8_t codec_gen(Format f) const {
        for (const auto& c : cells_) if (c.format_id == (uint8_t)f) return c.codec_gen;
        return 0;
    }

    // Get format info for a tensor
    std::vector<Format> tensor_formats(const std::string& name) const;

    // Bounded raw view of the mapped file (wire-section consumers in
    // adapters parse trailing bytes through this; never owned).
    const uint8_t* raw_data() const { return valid_ ? data_ : nullptr; }
    size_t raw_size() const { return valid_ ? file_size_ : 0; }

private:
    std::unique_ptr<MappedFile> mapped_file_;
    const uint8_t* data_;
    size_t file_size_;
    QuantHeader header_;
    size_t format_table_offset_;
    size_t tensor_table_offset_;
    size_t data_offset_;
    uint32_t num_format_blocks_;
    uint32_t num_tensors_;
    mutable std::vector<FormatBlockEntry> cached_ft_;
    std::vector<size_t> block_offsets_;   // per-block byte offset from file start
    bool valid_ = false; // P0: set true only after full header walk succeeds
    // QuantMagic: QuantHeader offset (0 legacy, header_len for QMGC), prefix
    // flags/version, and the parsed cell table (empty for legacy files).
    size_t header_start_ = 0;
    uint32_t prefix_flags_ = 0;
    uint32_t quantmagic_version_ = 0;
    bool is_quantmagic_ = false;
    std::vector<QuantCellRecord> cells_;
};

// ===========================================================================
// Quant Idx — SHA256 integrity-checked index file format
// Header: magic "Transformers-FusionIDX" | version | num_tensors
// Then for each tensor: name_len | name bytes | sha256(name) [32 bytes]
// On read, each tensor name is re-hashed and compared fail-fast; the first
// corrupt name is reported by name.
// ===========================================================================

struct SHA256Hash {
    uint8_t bytes[32];
};

// One-shot SHA-256 over a contiguous buffer (shared with the .qckpt
// container in qckpt_format.h; same pure-C++ implementation as the D-45 tag).
SHA256Hash sha256_of(const uint8_t* data, size_t len);

struct IdxTensorEntry {
    std::string name;
    SHA256Hash name_hash;   // sha256(name) stored in file
};

class QuantIDXWriter {
public:
    explicit QuantIDXWriter(const std::string& path);
    ~QuantIDXWriter();

    // Writes the full idx file: header magic "Transformers-FusionIDX", version,
    // num_tensors, then per-tensor name + computed sha256(name).
    void write_idx(uint32_t version, const std::vector<std::string>& tensor_names);

    void close();

private:
    std::ofstream file_;
};

class QuantIDXReader {
public:
    explicit QuantIDXReader(const std::string& path);
    ~QuantIDXReader();

    // Reads the idx file and recomputes sha256 for every stored tensor name.
    // On the first mismatch throws quant::Error naming the corrupt tensor.
    // Returns the verified list of tensor names on success.
    std::vector<std::string> read_idx();

    bool valid() const { return data_ != nullptr; }
    uint32_t version() const { return version_; }
    uint32_t num_tensors() const { return num_tensors_; }

private:
    MappedFile* mapped_file_;
    const uint8_t* data_;
    size_t file_size_;
    uint32_t version_;
    uint32_t num_tensors_;
    bool checked_;
    size_t magic_size_ = 22; // 22 = Transformers-FusionIDX (also accepts the pre-D-28
                             // capital-F spelling, same 22 bytes), 15 = legacy
                             // TransCenderIDX (formerly known as; engine alias only)
    std::vector<std::string> names_;
};

} // namespace quant
