// ============================================================================
// qckpt_format.cpp — .qckpt training checkpoint container (decision D-63).
// See include/quant/qckpt_format.h for the format decision record and
// docs/qckpt-format.md. Clean-room Fusion code following the QuantWriter /
// QuantReader patterns in quant_format.cpp.
// ============================================================================
#include "quant/qckpt_format.h"

#include "quant/block_codec.h"
#include "quant/format_compat.h"

#include <cstring>
#include <fstream>
#include <limits>
#include <set>

namespace quant {
namespace {

constexpr uint64_t kMaxSectionBytes = 8ull * 1024 * 1024 * 1024;

bool checked_add(size_t a, size_t b, size_t & out) {
    if (b > std::numeric_limits<size_t>::max() - a)
        return false;
    out = a + b;
    return true;
}

std::vector<uint8_t> sha_prefix() {
    std::vector<uint8_t> p{ 'Q', 'C', 'K', '1' };
    const uint32_t gen = QCKPT_CONTRACT_GENERATION;
    for (int i = 0; i < 4; ++i)
        p.push_back(static_cast<uint8_t>((gen >> (8 * i)) & 0xFF));
    return p;
}

SHA256Hash compute_tag(const uint8_t * payload, size_t len) {
    std::vector<uint8_t> buf = sha_prefix();
    if (len > 0)
        buf.insert(buf.end(), payload, payload + len);
    return sha256_of(buf.data(), buf.size());
}

void put_u32(std::vector<uint8_t> & out, uint32_t v) {
    for (int i = 0; i < 4; ++i)
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}
void put_u64(std::vector<uint8_t> & out, uint64_t v) {
    for (int i = 0; i < 8; ++i)
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}
void put_string(std::vector<uint8_t> & out, const std::string & s) {
    put_u64(out, static_cast<uint64_t>(s.size()));
    out.insert(out.end(), s.begin(), s.end());
}

struct Cursor {
    const uint8_t * data = nullptr;
    size_t size = 0;
    size_t pos = 0;
    [[nodiscard]] size_t remaining() const { return size - pos; }
    bool take_u16(uint16_t & v) {
        if (remaining() < 2)
            return false;
        v = static_cast<uint16_t>(data[pos] | (data[pos + 1] << 8));
        pos += 2;
        return true;
    }
    bool take_u32(uint32_t & v) {
        if (remaining() < 4)
            return false;
        v = 0;
        for (int i = 0; i < 4; ++i)
            v |= static_cast<uint32_t>(data[pos + i]) << (8 * i);
        pos += 4;
        return true;
    }
    bool take_u64(uint64_t & v) {
        if (remaining() < 8)
            return false;
        v = 0;
        for (int i = 0; i < 8; ++i)
            v |= static_cast<uint64_t>(data[pos + i]) << (8 * i);
        pos += 8;
        return true;
    }
    bool take_string(std::string & s) {
        uint64_t len = 0;
        if (!take_u64(len))
            return false;
        if (len > kMaxSectionBytes || len > remaining())
            return false;
        s.assign(reinterpret_cast<const char *>(data + pos), static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return true;
    }
    bool take_bytes(std::vector<uint8_t> & out, uint64_t len) {
        if (len > remaining())
            return false;
        out.assign(data + pos, data + pos + static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return true;
    }
};

}  // namespace

// ---- writer -----------------------------------------------------------------

QckptWriter::QckptWriter(const std::string & path) : file_(path, std::ios::binary), path_(path) {}

QckptWriter::~QckptWriter() {
    if (file_.is_open())
        close();
}

void QckptWriter::write_header(const QckptHeader & hdr, const uint8_t * config_data) {
    if (!file_.is_open())
        return;
    file_.write(hdr.magic, 4);
    file_.write(reinterpret_cast<const char *>(&hdr.version), sizeof(hdr.version));
    file_.write(reinterpret_cast<const char *>(&hdr.flags), sizeof(hdr.flags));
    file_.write(reinterpret_cast<const char *>(&hdr.num_tensors), sizeof(hdr.num_tensors));
    file_.write(reinterpret_cast<const char *>(&hdr.num_sections), sizeof(hdr.num_sections));
    file_.write(reinterpret_cast<const char *>(&hdr.config_size), sizeof(hdr.config_size));
    if (config_data != nullptr && hdr.config_size > 0)
        file_.write(reinterpret_cast<const char *>(config_data), hdr.config_size);
    flags_ = hdr.flags;
    file_.flush();
    payload_start_ = static_cast<size_t>(file_.tellp());
}

void QckptWriter::write_format_table(const std::vector<FormatBlockEntry> & entries) {
    if (!file_.is_open())
        return;
    const uint32_t num = static_cast<uint32_t>(entries.size());
    file_.write(reinterpret_cast<const char *>(&num), sizeof(num));
    for (const auto & e : entries) {
        if (!wire_format_valid(e.format)) {
            throw Error("QckptWriter::write_format_table: refusing invalid/retired wire format id " +
                        std::to_string(static_cast<int>(e.format)));
        }
        // D-13 quarantine enforcement (security audit 2): a quarantined MX id
        // must never reach a production write.
        if (format_is_quarantined(static_cast<Format>(e.format))) {
            throw Error("QckptWriter::write_format_table: refusing quarantined MX wire format id " +
                        std::to_string(static_cast<int>(e.format)) + " (D-13)");
        }
        file_.write(reinterpret_cast<const char *>(&e.block_id), sizeof(e.block_id));
        file_.write(reinterpret_cast<const char *>(&e.format), sizeof(e.format));
        file_.write(reinterpret_cast<const char *>(&e.cb_bytes), sizeof(e.cb_bytes));
    }
}

void QckptWriter::write_block(const BlockData & block) {
    if (!file_.is_open())
        return;
    if (!wire_format_valid(static_cast<uint8_t>(block.format))) {
        throw Error("QckptWriter::write_block: refusing invalid/retired wire format id " +
                    std::to_string(static_cast<int>(static_cast<uint8_t>(block.format))));
    }
    // D-13 quarantine enforcement (security audit 2): a quarantined MX id must
    // never reach a production write.
    if (format_is_quarantined(static_cast<Format>(block.format))) {
        throw Error("QckptWriter::write_block: refusing quarantined MX wire format id " +
                    std::to_string(static_cast<int>(static_cast<uint8_t>(block.format))) + " (D-13)");
    }
    const uint32_t nw = block.num_weights;
    file_.write(reinterpret_cast<const char *>(&nw), sizeof(nw));
    const uint32_t cb_bytes = static_cast<uint32_t>(block.codebook.size());
    file_.write(reinterpret_cast<const char *>(&cb_bytes), sizeof(cb_bytes));
    if (cb_bytes > 0)
        file_.write(reinterpret_cast<const char *>(block.codebook.data()), cb_bytes);
    const uint32_t idx_bytes = static_cast<uint32_t>(block.indices.size());
    file_.write(reinterpret_cast<const char *>(&idx_bytes), sizeof(idx_bytes));
    if (idx_bytes > 0)
        file_.write(reinterpret_cast<const char *>(block.indices.data()), idx_bytes);
}

void QckptWriter::write_tensor_table(const std::vector<TensorEntry> & entries, const std::vector<std::string> & names) {
    if (!file_.is_open())
        return;
    const uint32_t num = static_cast<uint32_t>(entries.size());
    file_.write(reinterpret_cast<const char *>(&num), sizeof(num));
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto & e = entries[i];
        const uint16_t name_len = static_cast<uint16_t>(i < names.size() ? names[i].size() : 0);
        file_.write(reinterpret_cast<const char *>(&name_len), sizeof(name_len));
        if (name_len > 0)
            file_.write(names[i].data(), name_len);
        file_.write(reinterpret_cast<const char *>(&e.block_start), sizeof(e.block_start));
        file_.write(reinterpret_cast<const char *>(&e.num_blocks), sizeof(e.num_blocks));
    }
}

void QckptWriter::write_sections(const std::vector<QckptSection> & sections) {
    if (!file_.is_open())
        return;
    std::set<std::string> seen;
    for (const auto & s : sections) {
        if (s.name.empty() || s.name.find('\0') != std::string::npos ||
            s.name.size() > std::numeric_limits<uint16_t>::max())
            throw Error("QckptWriter::write_sections: invalid section name '" + s.name + "'");
        if (!seen.insert(s.name).second)
            throw Error("QckptWriter::write_sections: duplicate section name '" + s.name + "'");
        if (s.bytes.size() > kMaxSectionBytes)
            throw Error("QckptWriter::write_sections: section '" + s.name + "' too large");
    }
    const uint32_t num = static_cast<uint32_t>(sections.size());
    file_.write(reinterpret_cast<const char *>(&num), sizeof(num));
    for (const auto & s : sections) {
        const uint16_t name_len = static_cast<uint16_t>(s.name.size());
        file_.write(reinterpret_cast<const char *>(&name_len), sizeof(name_len));
        file_.write(s.name.data(), name_len);
        const uint64_t len = static_cast<uint64_t>(s.bytes.size());
        file_.write(reinterpret_cast<const char *>(&len), sizeof(len));
        if (!s.bytes.empty())
            file_.write(reinterpret_cast<const char *>(s.bytes.data()), static_cast<std::streamsize>(s.bytes.size()));
    }
}

void QckptWriter::close() {
    if (closed_ || !file_.is_open())
        return;
    closed_ = true;
    file_.flush();
    const std::streampos end_pos = file_.tellp();
    file_.close();
    if (end_pos < 0)
        return;
    const size_t end = static_cast<size_t>(end_pos);
    const size_t payload_len = end >= payload_start_ ? (end - payload_start_) : 0;
    std::vector<uint8_t> payload(payload_len);
    if (payload_len > 0) {
        std::ifstream in(path_, std::ios::binary);
        if (!in)
            return;
        in.seekg(static_cast<std::streamoff>(payload_start_));
        in.read(reinterpret_cast<char *>(payload.data()), static_cast<std::streamsize>(payload_len));
        if (static_cast<size_t>(in.gcount()) != payload_len)
            return;
    }
    const SHA256Hash tag = compute_tag(payload.data(), payload.size());
    std::fstream io(path_, std::ios::in | std::ios::out | std::ios::binary);
    if (!io)
        return;
    io.seekp(static_cast<std::streamoff>(end));
    io.write(reinterpret_cast<const char *>(tag.bytes), static_cast<std::streamsize>(QCKPT_SHA256_TAG_BYTES));
    const uint32_t flags = flags_ | QCKPT_FLAG_SHA256_TAG;
    io.seekp(8);
    io.write(reinterpret_cast<const char *>(&flags), sizeof(flags));
    io.close();
}

bool qckpt_encode_tensors_into(QckptWriter & writer,
                               const std::vector<std::pair<std::string, Tensor>> & named,
                               Format fmt,
                               std::string & error) {
    if (!wire_format_valid(static_cast<uint8_t>(fmt))) {
        error = "qckpt encode: invalid/retired wire format id " +
                std::to_string(static_cast<int>(static_cast<uint8_t>(fmt)));
        return false;
    }
    std::vector<FormatBlockEntry> ft;
    std::vector<TensorEntry> te;
    std::vector<std::string> names;
    std::vector<BlockData> blocks;
    uint32_t block_id = 0;
    for (const auto & [name, t] : named) {
        if (name.empty() || name.size() > std::numeric_limits<uint16_t>::max()) {
            error = "qckpt encode: tensor name empty or exceeds u16 field: '" + name + "'";
            return false;
        }
        names.push_back(name);
        TensorEntry entry{};
        entry.block_start = block_id;
        entry.num_blocks = 0;
        const float * td = t.data<float>();
        const int64_t numel = t.numel();
        for (int64_t off = 0; off < numel;) {
            const int64_t chunk = std::min<int64_t>(256, numel - off);
            BlockData bd;
            bd.format = fmt;
            bd.num_weights = static_cast<uint32_t>(chunk);
            if (!quantize_block_all(fmt, td + off, static_cast<int>(chunk), bd.indices, bd.codebook)) {
                error = "qckpt encode: quantize_block_all failed for tensor '" + name + "'";
                return false;
            }
            FormatBlockEntry fbe{};
            fbe.block_id = block_id++;
            fbe.format = static_cast<uint8_t>(fmt);
            fbe.cb_bytes = static_cast<uint32_t>(bd.codebook.size());
            ft.push_back(fbe);
            blocks.push_back(std::move(bd));
            ++entry.num_blocks;
            off += chunk;
        }
        te.push_back(entry);
    }
    try {
        writer.write_format_table(ft);
        writer.write_tensor_table(te, names);
        for (const BlockData & bd : blocks)
            writer.write_block(bd);
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    }
    return true;
}

// ---- reader -----------------------------------------------------------------

QckptReader::~QckptReader() = default;

QckptReader::QckptReader(const std::string & path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        error_ = "cannot open .qckpt file: " + path;
        return;
    }
    const std::streamoff fsize = in.tellg();
    if (fsize < static_cast<std::streamoff>(sizeof(QckptHeader))) {
        error_ = "truncated .qckpt header";
        return;
    }
    in.seekg(0, std::ios::beg);
    data_.resize(static_cast<size_t>(fsize));
    if (!in.read(reinterpret_cast<char *>(data_.data()), static_cast<std::streamsize>(data_.size()))) {
        error_ = "cannot read .qckpt file: " + path;
        return;
    }
    std::memcpy(&header_, data_.data(), sizeof(header_));
    if (std::memcmp(header_.magic, "QCK1", 4) != 0) {
        error_ = "bad .qckpt magic (expected QCK1)";
        return;
    }
    const uint32_t major = header_.version >> 22;
    if (major != 1) {
        error_ = "unsupported .qckpt version " + std::to_string(header_.version) + " (major " + std::to_string(major) +
                 ", expected major 1)";
        return;
    }
    payload_end_ = data_.size();
    if ((header_.flags & QCKPT_FLAG_SHA256_TAG) != 0) {
        if (payload_end_ < QCKPT_SHA256_TAG_BYTES) {
            error_ = "truncated .qckpt SHA256 trailer";
            return;
        }
        payload_end_ -= QCKPT_SHA256_TAG_BYTES;
    }
    format_table_offset_ = sizeof(QckptHeader) + header_.config_size;
    if (format_table_offset_ > payload_end_) {
        error_ = ".qckpt config_size exceeds file size";
        return;
    }
    auto rd_u32 = [&](size_t off, uint32_t & v) {
        if (off + 4 > payload_end_)
            return false;
        v = 0;
        for (int i = 0; i < 4; ++i)
            v |= static_cast<uint32_t>(data_[off + i]) << (8 * i);
        return true;
    };
    if (!rd_u32(format_table_offset_, num_format_blocks_)) {
        error_ = "truncated .qckpt format table";
        return;
    }
    {
        const size_t avail = payload_end_ - (format_table_offset_ + 4);
        if (static_cast<size_t>(num_format_blocks_) > avail / sizeof(FormatBlockEntry)) {
            error_ = ".qckpt format table count exceeds file size";
            return;
        }
    }
    tensor_table_offset_ =
        format_table_offset_ + 4 + static_cast<size_t>(num_format_blocks_) * sizeof(FormatBlockEntry);
    if (!rd_u32(tensor_table_offset_, num_tensors_)) {
        error_ = "truncated .qckpt tensor table";
        return;
    }
    if (num_tensors_ != header_.num_tensors) {
        error_ = ".qckpt tensor count disagrees with header (" + std::to_string(num_tensors_) + " vs " +
                 std::to_string(header_.num_tensors) + ")";
        return;
    }
    size_t tt = tensor_table_offset_ + 4;
    for (uint32_t i = 0; i < num_tensors_; ++i) {
        if (tt + 2 > payload_end_) {
            error_ = "truncated .qckpt tensor table entry";
            return;
        }
        const uint16_t nl = static_cast<uint16_t>(data_[tt] | (data_[tt + 1] << 8));
        size_t need = 0;
        if (!checked_add(tt + 2, static_cast<size_t>(nl) + 8, need) || need > payload_end_) {
            error_ = "truncated .qckpt tensor name";
            return;
        }
        tt = need;
    }
    // Format table cache.
    cached_ft_.resize(num_format_blocks_);
    {
        size_t p = format_table_offset_ + 4;
        for (uint32_t i = 0; i < num_format_blocks_; ++i) {
            std::memcpy(&cached_ft_[i].block_id, data_.data() + p, 4);
            p += 4;
            cached_ft_[i].format = data_[p];
            p += 1;
            std::memcpy(&cached_ft_[i].cb_bytes, data_.data() + p, 4);
            p += 4;
        }
    }
    // Block walk (offsets + total block bytes end = sections start).
    block_offsets_.assign(num_format_blocks_, 0);
    {
        size_t off = tt;
        for (uint32_t i = 0; i < num_format_blocks_; ++i) {
            block_offsets_[i] = off;
            if (off + 8 > payload_end_) {
                error_ = "truncated .qckpt block header";
                return;
            }
            const uint32_t cb = [&] {
                uint32_t v = 0;
                for (int k = 0; k < 4; ++k)
                    v |= static_cast<uint32_t>(data_[off + 4 + k]) << (8 * k);
                return v;
            }();
            size_t after_cb = 0;
            if (!checked_add(off + 8, cb, after_cb) || after_cb + 4 > payload_end_) {
                error_ = "truncated .qckpt block codebook";
                return;
            }
            uint32_t idx = 0;
            for (int k = 0; k < 4; ++k)
                idx |= static_cast<uint32_t>(data_[after_cb + k]) << (8 * k);
            if (!checked_add(after_cb + 4, idx, off)) {
                error_ = ".qckpt block size overflow";
                return;
            }
            if (off > payload_end_) {
                error_ = "truncated .qckpt block payload";
                return;
            }
        }
        sections_offset_ = off;
    }
    uint32_t disk_sections = 0;
    if (!rd_u32(sections_offset_, disk_sections)) {
        error_ = "truncated .qckpt section table";
        return;
    }
    if (disk_sections != header_.num_sections) {
        error_ = ".qckpt section count disagrees with header (" + std::to_string(disk_sections) + " vs " +
                 std::to_string(header_.num_sections) + ")";
        return;
    }
    num_sections_ = disk_sections;
    // Fail-closed section walk: every section header+payload must fit.
    {
        Cursor c{ data_.data() + sections_offset_, payload_end_ - sections_offset_, 0 };
        uint32_t n = 0;
        if (!c.take_u32(n)) {
            error_ = "truncated .qckpt section table";
            return;
        }
        for (uint32_t i = 0; i < n; ++i) {
            uint16_t nl = 0;
            uint64_t len = 0;
            if (!c.take_u16(nl) || c.remaining() < static_cast<size_t>(nl) + 8) {
                error_ = "truncated .qckpt section entry";
                return;
            }
            c.pos += nl;
            if (!c.take_u64(len) || len > c.remaining()) {
                error_ = "truncated .qckpt section payload";
                return;
            }
            c.pos += static_cast<size_t>(len);
        }
        if (c.pos != c.size) {
            error_ = "trailing bytes after .qckpt sections";
            return;
        }
    }
    valid_ = true;
}

std::vector<uint8_t> QckptReader::read_config() const {
    if (!valid_ || header_.config_size == 0)
        return {};
    if (sizeof(QckptHeader) + header_.config_size > data_.size())
        return {};
    return std::vector<uint8_t>(data_.begin() + sizeof(QckptHeader),
                                data_.begin() + sizeof(QckptHeader) + header_.config_size);
}

std::vector<std::string> QckptReader::tensor_names() const {
    std::vector<std::string> names;
    if (!valid_)
        return names;
    size_t p = tensor_table_offset_ + 4;
    for (uint32_t i = 0; i < num_tensors_; ++i) {
        const uint16_t nl = static_cast<uint16_t>(data_[p] | (data_[p + 1] << 8));
        p += 2;
        names.emplace_back(reinterpret_cast<const char *>(data_.data() + p), nl);
        p += nl + 8;
    }
    return names;
}

std::vector<BlockData> QckptReader::read_blocks(const std::string & name) const {
    std::vector<BlockData> out;
    if (!valid_)
        return out;
    size_t p = tensor_table_offset_ + 4;
    uint32_t start = 0, count = 0;
    bool found = false;
    for (uint32_t i = 0; i < num_tensors_; ++i) {
        const uint16_t nl = static_cast<uint16_t>(data_[p] | (data_[p + 1] << 8));
        p += 2;
        const std::string tn(reinterpret_cast<const char *>(data_.data() + p), nl);
        p += nl;
        uint32_t bs = 0, nb = 0;
        for (int k = 0; k < 4; ++k)
            bs |= static_cast<uint32_t>(data_[p + k]) << (8 * k);
        p += 4;
        for (int k = 0; k < 4; ++k)
            nb |= static_cast<uint32_t>(data_[p + k]) << (8 * k);
        p += 4;
        if (tn == name) {
            start = bs;
            count = nb;
            found = true;
            break;
        }
    }
    if (!found)
        return out;
    if (count > 0 && (start >= num_format_blocks_ || count > num_format_blocks_ - start))
        return out;
    for (uint32_t b = 0; b < count; ++b) {
        const size_t off = block_offsets_[start + b];
        BlockData bd;
        size_t q = off;
        auto rd32 = [&]() {
            uint32_t v = 0;
            for (int k = 0; k < 4; ++k)
                v |= static_cast<uint32_t>(data_[q + k]) << (8 * k);
            q += 4;
            return v;
        };
        bd.num_weights = rd32();
        const uint32_t cb = rd32();
        bd.codebook.assign(data_.begin() + q, data_.begin() + q + cb);
        q += cb;
        const uint32_t idx = rd32();
        bd.indices.assign(data_.begin() + q, data_.begin() + q + idx);
        const uint8_t wire_fmt = cached_ft_[start + b].format;
        bd.format = wire_format_valid(wire_fmt) ? static_cast<Format>(wire_fmt) : legacy_format_id_remap(wire_fmt);
        out.push_back(std::move(bd));
    }
    return out;
}

Tensor QckptReader::read_tensor(const std::string & name) const {
    const std::vector<BlockData> blocks = read_blocks(name);
    if (blocks.empty())
        return Tensor();
    int64_t total = 0;
    for (const BlockData & bd : blocks)
        total += bd.num_weights;
    if (total == 0 || total > (int64_t(256) << 20))
        return Tensor();
    Tensor t(Shape{ total }, DType::F32);
    float * td = t.data<float>();
    for (const BlockData & bd : blocks) {
        dequantize_block_all(bd.format, bd.indices.data(), bd.indices.size(), bd.codebook.data(), bd.codebook.size(),
                             bd.num_weights, td);
        td += bd.num_weights;
    }
    return t;
}

std::map<std::string, std::vector<uint8_t>> QckptReader::sections() const {
    std::map<std::string, std::vector<uint8_t>> out;
    if (!valid_)
        return out;
    Cursor c{ data_.data() + sections_offset_, payload_end_ - sections_offset_, 0 };
    uint32_t count = 0;
    if (!c.take_u32(count))
        return out;
    for (uint32_t i = 0; i < count; ++i) {
        uint16_t nl = 0;
        uint64_t len = 0;
        if (!c.take_u16(nl))
            break;
        if (c.remaining() < static_cast<size_t>(nl) + 8)
            break;
        std::string name(reinterpret_cast<const char *>(c.data + c.pos), nl);
        c.pos += nl;
        if (!c.take_u64(len))
            break;
        std::vector<uint8_t> bytes;
        if (!c.take_bytes(bytes, len))
            break;
        if (!out.count(name))
            out[name] = std::move(bytes);
    }
    return out;
}

bool QckptReader::verify_integrity() const {
    if (!valid_)
        return false;
    if (!has_sha256_tag())
        return true;
    if (data_.size() < QCKPT_SHA256_TAG_BYTES)
        return false;
    const size_t payload_start = sizeof(QckptHeader) + header_.config_size;
    const size_t end = data_.size() - QCKPT_SHA256_TAG_BYTES;
    if (end < payload_start)
        return false;
    const SHA256Hash got = compute_tag(data_.data() + payload_start, end - payload_start);
    uint8_t diff = 0;
    for (size_t i = 0; i < QCKPT_SHA256_TAG_BYTES; ++i)
        diff |= static_cast<uint8_t>(got.bytes[i] ^ data_[end + i]);
    return diff == 0;
}

bool qckpt_require_sections(const std::map<std::string, std::vector<uint8_t>> & sections,
                            const std::vector<std::string> & allowed,
                            std::string & error) {
    for (const auto & entry : sections) {
        bool ok = false;
        for (const std::string & a : allowed)
            ok = ok || entry.first == a;
        if (!ok) {
            error = "unsupported .qckpt section '" + entry.first + "'";
            return false;
        }
    }
    return true;
}

bool qckpt_serialize_optimizer(const QckptOptimizerState & state, std::vector<uint8_t> & out, std::string & error) {
    out.clear();
    out.insert(out.end(), { 'Q', 'O', 'P', 'T' });
    put_u32(out, 1);
    put_u64(out, state.step);
    uint32_t lb = 0, wb = 0;
    std::memcpy(&lb, &state.lr, 4);
    std::memcpy(&wb, &state.weight_decay, 4);
    put_u32(out, lb);
    put_u32(out, wb);
    put_u32(out, static_cast<uint32_t>(state.entries.size()));
    auto put_tensor = [&](const Tensor & t, const std::string & what) {
        // Absent moments are default Tensor()s (numel()==1 scalar shape but
        // no buffer): encode strictly by buffer presence (0 = absent).
        const float * d = t.data<float>();
        const uint64_t n = d != nullptr ? static_cast<uint64_t>(t.numel()) : 0;
        put_u64(out, n);
        if (n > 0) {
            const uint8_t * b = reinterpret_cast<const uint8_t *>(d);
            out.insert(out.end(), b, b + static_cast<size_t>(n) * sizeof(float));
        }
        (void) what;
    };
    for (const auto & e : state.entries) {
        if (e.name.size() > kMaxSectionBytes) {
            error = "qckpt optimizer: param name too long";
            return false;
        }
        put_string(out, e.name);
        put_tensor(e.m, "m");
        put_tensor(e.v, "v");
        put_tensor(e.u, "u");
    }
    return true;
}

bool qckpt_parse_optimizer(const uint8_t * data, size_t size, QckptOptimizerState & out, std::string & error) {
    out = QckptOptimizerState{};
    Cursor c{ data, size, 0 };
    if (size < 28 || std::memcmp(data, "QOPT", 4) != 0) {
        error = "qckpt optimizer section: bad magic (expected QOPT)";
        return false;
    }
    c.pos = 4;
    uint32_t version = 0, count = 0;
    uint64_t step = 0;
    if (!c.take_u32(version) || !c.take_u64(step)) {
        error = "qckpt optimizer section: truncated header";
        return false;
    }
    if (version != 1) {
        error = "qckpt optimizer section: unsupported version " + std::to_string(version);
        return false;
    }
    uint32_t lr_bits = 0, wd_bits = 0;
    if (!c.take_u32(lr_bits) || !c.take_u32(wd_bits) || !c.take_u32(count)) {
        error = "qckpt optimizer section: truncated header";
        return false;
    }
    std::memcpy(&out.lr, &lr_bits, 4);
    std::memcpy(&out.weight_decay, &wd_bits, 4);
    out.step = step;
    auto take_f32_tensor = [&](Tensor & t, const std::string & what) {
        uint64_t n = 0;
        if (!c.take_u64(n)) {
            error = "qckpt optimizer section: truncated " + what + " count";
            return false;
        }
        if (n > c.remaining() / sizeof(float)) {
            error = "qckpt optimizer section: truncated " + what + " payload";
            return false;
        }
        if (n == 0) {
            t = Tensor(Shape{ 0 }, DType::F32);
            return true;
        }
        t = Tensor(Shape{ static_cast<int64_t>(n) }, DType::F32);
        std::memcpy(t.data<float>(), c.data + c.pos, static_cast<size_t>(n) * sizeof(float));
        c.pos += static_cast<size_t>(n) * sizeof(float);
        return true;
    };
    for (uint32_t i = 0; i < count; ++i) {
        QckptOptimizerEntry e;
        if (!c.take_string(e.name)) {
            error = "qckpt optimizer section: truncated param name";
            return false;
        }
        if (!take_f32_tensor(e.m, "m") || !take_f32_tensor(e.v, "v") || !take_f32_tensor(e.u, "u")) {
            return false;
        }
        out.entries.push_back(std::move(e));
    }
    if (c.pos != c.size) {
        error = "qckpt optimizer section: trailing bytes";
        return false;
    }
    return true;
}

// ---- native.store / native.state section codecs -----------------------------

namespace {

void put_f32s(std::vector<uint8_t> & out, const float * data, size_t n) {
    if (n == 0)
        return;
    const uint8_t * b = reinterpret_cast<const uint8_t *>(data);
    out.insert(out.end(), b, b + n * sizeof(float));
}

bool take_f32_array(Cursor & c, std::vector<float> & out, uint64_t n, const char * section, const char * what) {
    if (n > c.remaining() / sizeof(float)) {
        return false;
    }
    out.assign(n, 0.0f);
    if (n > 0)
        std::memcpy(out.data(), c.data + c.pos, static_cast<size_t>(n) * sizeof(float));
    c.pos += static_cast<size_t>(n) * sizeof(float);
    (void) section;
    (void) what;
    return true;
}

bool take_u8_array(Cursor & c, std::vector<uint8_t> & out, uint64_t n) {
    if (n > c.remaining())
        return false;
    out.assign(c.data + c.pos, c.data + c.pos + static_cast<size_t>(n));
    c.pos += static_cast<size_t>(n);
    return true;
}

}  // namespace

bool qckpt_serialize_native_store(const QckptNativeStore & s, std::vector<uint8_t> & out, std::string & error) {
    if (s.block_size == 0) {
        error = "qckpt native.store: block_size must be positive";
        return false;
    }
    const uint64_t want_blocks = (s.total_params + s.block_size - 1) / s.block_size;
    if (s.num_blocks != want_blocks || s.formats.size() != want_blocks || s.indices.size() != s.total_params ||
        s.block_scales.size() != want_blocks || s.scale_m.size() != want_blocks || s.scale_v.size() != want_blocks ||
        s.q4_codebook.size() != 16 || s.q8_codebook.size() != 256) {
        error = "qckpt native.store: inconsistent field sizes";
        return false;
    }
    out.clear();
    out.insert(out.end(), { 'N', 'Q', 'S', 'T' });
    put_u32(out, 1);
    put_u64(out, s.total_params);
    put_u64(out, s.block_size);
    put_u64(out, s.num_blocks);
    out.insert(out.end(), s.formats.begin(), s.formats.end());
    out.insert(out.end(), s.indices.begin(), s.indices.end());
    put_f32s(out, s.block_scales.data(), s.block_scales.size());
    put_f32s(out, s.scale_m.data(), s.scale_m.size());
    put_f32s(out, s.scale_v.data(), s.scale_v.size());
    put_f32s(out, s.q4_codebook.data(), s.q4_codebook.size());
    put_f32s(out, s.q8_codebook.data(), s.q8_codebook.size());
    return true;
}

bool qckpt_parse_native_store(const uint8_t * data, size_t size, QckptNativeStore & out, std::string & error) {
    out = QckptNativeStore{};
    Cursor c{ data, size, 0 };
    if (size < 36 || std::memcmp(data, "NQST", 4) != 0) {
        error = "qckpt native.store section: bad magic (expected NQST)";
        return false;
    }
    c.pos = 4;
    uint32_t version = 0;
    if (!c.take_u32(version) || !c.take_u64(out.total_params) || !c.take_u64(out.block_size) ||
        !c.take_u64(out.num_blocks)) {
        error = "qckpt native.store section: truncated header";
        return false;
    }
    if (version != 1) {
        error = "qckpt native.store section: unsupported version " + std::to_string(version);
        return false;
    }
    if (out.block_size == 0) {
        error = "qckpt native.store section: block_size must be positive";
        return false;
    }
    const uint64_t want_blocks = (out.total_params + out.block_size - 1) / out.block_size;
    if (out.num_blocks != want_blocks) {
        error = "qckpt native.store section: num_blocks disagrees with total_params/block_size";
        return false;
    }
    if (!take_u8_array(c, out.formats, out.num_blocks) || !take_u8_array(c, out.indices, out.total_params) ||
        !take_f32_array(c, out.block_scales, out.num_blocks, "native.store", "block_scales") ||
        !take_f32_array(c, out.scale_m, out.num_blocks, "native.store", "scale_m") ||
        !take_f32_array(c, out.scale_v, out.num_blocks, "native.store", "scale_v") ||
        !take_f32_array(c, out.q4_codebook, 16, "native.store", "q4_codebook") ||
        !take_f32_array(c, out.q8_codebook, 256, "native.store", "q8_codebook")) {
        error = "qckpt native.store section: truncated payload";
        return false;
    }
    if (c.pos != c.size) {
        error = "qckpt native.store section: trailing bytes";
        return false;
    }
    return true;
}

bool qckpt_serialize_native_state(const QckptNativeState & s, std::vector<uint8_t> & out, std::string & error) {
    if (s.frozen.size() != s.sensitivity.size()) {
        error = "qckpt native.state: frozen/sensitivity size mismatch";
        return false;
    }
    out.clear();
    out.insert(out.end(), { 'N', 'Q', 'S', 'S' });
    put_u32(out, 1);
    put_u64(out, s.step);
    put_u64(out, s.sens_step);
    {
        uint64_t bits = 0;
        std::memcpy(&bits, &s.best_eval_loss, 8);
        put_u64(out, bits);
    }
    put_u64(out, static_cast<uint64_t>(s.frozen.size()));
    out.insert(out.end(), s.frozen.begin(), s.frozen.end());
    put_f32s(out, s.sensitivity.data(), s.sensitivity.size());
    return true;
}

bool qckpt_parse_native_state(const uint8_t * data, size_t size, QckptNativeState & out, std::string & error) {
    out = QckptNativeState{};
    Cursor c{ data, size, 0 };
    if (size < 44 || std::memcmp(data, "NQSS", 4) != 0) {
        error = "qckpt native.state section: bad magic (expected NQSS)";
        return false;
    }
    c.pos = 4;
    uint32_t version = 0;
    uint64_t loss_bits = 0, n = 0;
    if (!c.take_u32(version) || !c.take_u64(out.step) || !c.take_u64(out.sens_step) || !c.take_u64(loss_bits) ||
        !c.take_u64(n)) {
        error = "qckpt native.state section: truncated header";
        return false;
    }
    if (version != 1) {
        error = "qckpt native.state section: unsupported version " + std::to_string(version);
        return false;
    }
    std::memcpy(&out.best_eval_loss, &loss_bits, 8);
    if (!take_u8_array(c, out.frozen, n) || !take_f32_array(c, out.sensitivity, n, "native.state", "sensitivity")) {
        error = "qckpt native.state section: truncated payload";
        return false;
    }
    if (c.pos != c.size) {
        error = "qckpt native.state section: trailing bytes";
        return false;
    }
    return true;
}

}  // namespace quant
