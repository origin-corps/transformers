#include "quant/quant_format.h"

#include "quant/block_codec.h"
#include "quant/format_compat.h"
#include "quant/types.h"

#include <cstdio>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#if defined(_WIN32)
#    include <windows.h>
#endif

namespace quant {

// ===========================================================================
// SHA-256 — pure C++, no external dependencies (FIPS 180-4)
// ===========================================================================

namespace {

struct SHA256Ctx {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t buffer[64];
    size_t buflen;
};

inline uint32_t rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32 - n));
}

const uint32_t SHA256_K[64] = { 0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
                                0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
                                0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
                                0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
                                0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
                                0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
                                0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
                                0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
                                0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
                                0xc67178f2 };

void sha256_init(SHA256Ctx & c) {
    static const uint32_t H0[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    for (int i = 0; i < 8; i++)
        c.state[i] = H0[i];
    c.bitlen = 0;
    c.buflen = 0;
}

void sha256_block(SHA256Ctx & c, const uint8_t * block) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t) block[i * 4] << 24) | ((uint32_t) block[i * 4 + 1] << 16) |
               ((uint32_t) block[i * 4 + 2] << 8) | ((uint32_t) block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = c.state[0], b = c.state[1], cc = c.state[2], d = c.state[3];
    uint32_t e = c.state[4], f = c.state[5], g = c.state[6], h = c.state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = S0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = cc;
        cc = b;
        b = a;
        a = t1 + t2;
    }
    c.state[0] += a;
    c.state[1] += b;
    c.state[2] += cc;
    c.state[3] += d;
    c.state[4] += e;
    c.state[5] += f;
    c.state[6] += g;
    c.state[7] += h;
}

void sha256_update(SHA256Ctx & c, const uint8_t * data, size_t len) {
    c.bitlen += (uint64_t) len * 8;
    while (len > 0) {
        size_t take = 64 - c.buflen;
        if (take > len)
            take = len;
        memcpy(c.buffer + c.buflen, data, take);
        c.buflen += take;
        data += take;
        len -= take;
        if (c.buflen == 64) {
            sha256_block(c, c.buffer);
            c.buflen = 0;
        }
    }
}

void sha256_final(SHA256Ctx & c, uint8_t out[32]) {
    c.buffer[c.buflen++] = 0x80;
    if (c.buflen > 56) {
        while (c.buflen < 64)
            c.buffer[c.buflen++] = 0;
        sha256_block(c, c.buffer);
        c.buflen = 0;
    }
    while (c.buflen < 56)
        c.buffer[c.buflen++] = 0;
    for (int i = 7; i >= 0; i--)
        c.buffer[c.buflen++] = (uint8_t) (c.bitlen >> (i * 8));
    sha256_block(c, c.buffer);
    for (int i = 0; i < 8; i++) {
        out[i * 4] = (uint8_t) (c.state[i] >> 24);
        out[i * 4 + 1] = (uint8_t) (c.state[i] >> 16);
        out[i * 4 + 2] = (uint8_t) (c.state[i] >> 8);
        out[i * 4 + 3] = (uint8_t) (c.state[i]);
    }
}

// Compute SHA-256 of a byte range into SHA256Hash.
SHA256Hash sha256(const uint8_t * data, size_t len) {
    SHA256Ctx c;
    sha256_init(c);
    sha256_update(c, data, len);
    SHA256Hash h;
    sha256_final(c, h.bytes);
    return h;
}

}  // namespace

SHA256Hash sha256_of(const uint8_t * data, size_t len) {
    if (data == nullptr && len > 0)
        return sha256(reinterpret_cast<const uint8_t *>(""), 0);
    return sha256(data, len);
}

#if defined(_WIN32)
class MappedFile {
public:
    MappedFile() : hFile(INVALID_HANDLE_VALUE), hMap(nullptr), data(nullptr), size_(0) {}

    ~MappedFile() { close(); }

    bool open(const char * path) {
        hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, NULL, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, NULL);
        if (hFile == INVALID_HANDLE_VALUE)
            return false;

        // Hardening: GetFileSizeEx can fail (network share, racing delete)
        // leaving li uninitialized — fail closed instead of mapping garbage.
        // Same 64 GiB cap + non-empty gate as the POSIX shim above.
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(hFile, &li)) {
            CloseHandle(hFile);
            hFile = INVALID_HANDLE_VALUE;
            return false;
        }
        if (li.QuadPart <= 0 || (uint64_t) li.QuadPart > ((uint64_t) 64 << 30)) {
            CloseHandle(hFile);
            hFile = INVALID_HANDLE_VALUE;
            return false;
        }
        size_ = (size_t) li.QuadPart;

        hMap = CreateFileMapping(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
        if (!hMap) {
            CloseHandle(hFile);
            hFile = INVALID_HANDLE_VALUE;
            return false;
        }

        data = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
        if (!data) {
            CloseHandle(hMap);
            hMap = NULL;
            CloseHandle(hFile);
            hFile = INVALID_HANDLE_VALUE;
            return false;
        }

        return true;
    }

    void close() {
        if (data) {
            UnmapViewOfFile(data);
            data = nullptr;
        }
        if (hMap) {
            CloseHandle(hMap);
            hMap = NULL;
        }
        if (hFile != INVALID_HANDLE_VALUE) {
            CloseHandle(hFile);
            hFile = INVALID_HANDLE_VALUE;
        }
    }

    const uint8_t * ptr() const { return (const uint8_t *) data; }
    size_t size() const { return size_; }
    bool is_open() const { return data != nullptr; }

private:
    HANDLE hFile;
    HANDLE hMap;
    void * data;
    size_t size_;
};
#else
class MappedFile {
public:
    MappedFile() : data_(nullptr), size_(0) {}
    ~MappedFile() { delete[] data_; }

    // P0 fix: untrusted-file trust boundary. Old code ignored fseek/ftell
    // errors (ftell -1L became a huge size_t), allocated new[] from that
    // size unchecked, and swallowed fread short-reads while returning true.
    // Cap: no single .quant file may exceed 64 GiB in the mmap shim.
    static constexpr size_t kMaxMapBytes = (size_t) 64 << 30;

    bool open(const char * path) {
        FILE * f = fopen(path, "rb");
        if (!f)
            return false;
        if (fseek(f, 0, SEEK_END) != 0) {
            fclose(f);
            return false;
        }
        long sz = ftell(f);
        if (sz < 0) {
            fclose(f);
            return false;
        }
        if ((size_t) sz > kMaxMapBytes) {
            fclose(f);
            return false;
        }
        if (fseek(f, 0, SEEK_SET) != 0) {
            fclose(f);
            return false;
        }
        size_ = (size_t) sz;
        if (size_ == 0) {
            fclose(f);
            return false;
        }
        uint8_t * buf = nullptr;
        try {
            buf = new uint8_t[size_];
        } catch (const std::bad_alloc &) {
            fclose(f);
            return false;
        }
        if (fread(buf, 1, size_, f) != size_) {
            delete[] buf;
            fclose(f);
            size_ = 0;
            return false;
        }
        data_ = buf;
        fclose(f);
        return true;
    }

    const uint8_t * ptr() const { return data_; }
    size_t size() const { return size_; }
    bool is_open() const { return data_ != nullptr; }

private:
    uint8_t * data_;
    size_t size_;
};
#endif

// ===========================================================================
// QuantWriter
// ===========================================================================

QuantWriter::QuantWriter(const std::string & path) : file_(path, std::ios::binary), path_(path) {}

QuantWriter::~QuantWriter() {
    if (file_.is_open())
        close();
}

void QuantWriter::write_header(const QuantHeader & hdr, const uint8_t * config_data) {
    if (!file_.is_open())
        return;
    QuantHeader h = hdr;
    if (quantmagic_) {
        // QuantMagic v1 prefix (QUANTMAGIC-SPEC-2026-12-10.md §3): magic,
        // packed version, header_len, flags, total_len placeholder (patched
        // in close() once the final size is known). The QuantHeader payload
        // below is byte-identical to a legacy QUA1 file.
        uint32_t ver = QUANTMAGIC_VERSION;
        uint32_t hlen = (uint32_t) QUANTMAGIC_PREFIX_BYTES;
        uint32_t pflags = QUANTMAGIC_PREFIX_FLAG;
        uint64_t total_len = 0;
        file_.write(QUANTMAGIC_MAGIC, 4);
        file_.write((const char *) &ver, sizeof(ver));
        file_.write((const char *) &hlen, sizeof(hlen));
        file_.write((const char *) &pflags, sizeof(pflags));
        file_.write((const char *) &total_len, sizeof(total_len));
        h.flags |= QUANT_FLAG_QUANTMAGIC;
        header_start_ = (size_t) file_.tellp();
    }
    file_.write(h.magic, 4);
    file_.write((const char *) &h.version, sizeof(h.version));
    file_.write((const char *) &h.flags, sizeof(h.flags));
    file_.write((const char *) &h.config_size, sizeof(h.config_size));
    if (config_data && h.config_size > 0) {
        file_.write((const char *) config_data, h.config_size);
    }
    // D-45: remember payload start + written flags for the SHA256 trailer.
    // Payload = bytes after QuantHeader+config (QuantMagic prefix excluded,
    // cell table included — see write_cell_table).
    flags_ = h.flags;
    file_.flush();
    payload_start_ = (size_t) file_.tellp();
}

void QuantWriter::write_format_table(const std::vector<FormatBlockEntry> & entries) {
    if (!file_.is_open())
        return;
    uint32_t num = (uint32_t) entries.size();
    file_.write((const char *) &num, sizeof(num));
    for (const auto & e : entries) {
        // T3.5 writer-validity gate (2026-11-13): an invalid or retired wire id must
        // never reach disk. This is the class of bug where a label lies about the
        // payload (e.g. a format table claiming Q_8 over raw FP32 bytes) — caught
        // here, at write time, instead of silently corrupting at decode time.
        if (!wire_format_valid(e.format)) {
            throw Error("QuantWriter::write_format_table: refusing to write block " + std::to_string(e.block_id) +
                        " with invalid/retired wire format id " + std::to_string((int) e.format));
        }
        // D-13 quarantine enforcement (security audit 2): a quarantined MX id is
        // valid on the wire for inspection tooling, but a production write must
        // never carry it — its tier allocator measures below every industrial
        // reference at the same BPW, so a file labelled with it would ship a
        // quality claim the quarantine forbids.
        if (format_is_quarantined(static_cast<Format>(e.format))) {
            throw Error("QuantWriter::write_format_table: refusing to write block " + std::to_string(e.block_id) +
                        " with quarantined MX wire format id " + std::to_string((int) e.format) + " (D-13)");
        }
        file_.write((const char *) &e.block_id, sizeof(e.block_id));
        file_.write((const char *) &e.format, sizeof(e.format));
        file_.write((const char *) &e.cb_bytes, sizeof(e.cb_bytes));
    }
}

void QuantWriter::write_block(const BlockData & block) {
    if (!file_.is_open())
        return;
    // T3.5 writer-validity gate (2026-11-13): the block's format must be a live wire
    // id before any of its payload bytes go out (format_compat.h's stated contract:
    // "Writers must assert validity before writing"). Retired ids (Q_x_K_L, halves)
    // are decode-side remaps only — writing them would create a file whose label
    // carries no live codec.
    if (!wire_format_valid(static_cast<uint8_t>(block.format))) {
        throw Error("QuantWriter::write_block: refusing to write block with invalid/retired wire format id " +
                    std::to_string((int) static_cast<uint8_t>(block.format)));
    }
    // D-13 quarantine enforcement (security audit 2): same gate as the format
    // table — a quarantined MX id must never reach a production write.
    if (format_is_quarantined(static_cast<Format>(block.format))) {
        throw Error("QuantWriter::write_block: refusing to write block with quarantined MX wire format id " +
                    std::to_string((int) static_cast<uint8_t>(block.format)) + " (D-13)");
    }
    uint32_t nw = block.num_weights;
    file_.write((const char *) &nw, sizeof(nw));
    uint32_t cb_bytes = (uint32_t) block.codebook.size();
    file_.write((const char *) &cb_bytes, sizeof(cb_bytes));
    if (cb_bytes > 0) {
        file_.write((const char *) block.codebook.data(), cb_bytes);
    }
    uint32_t idx_bytes = (uint32_t) block.indices.size();
    file_.write((const char *) &idx_bytes, sizeof(idx_bytes));
    if (idx_bytes > 0) {
        file_.write((const char *) block.indices.data(), idx_bytes);
    }
}

void QuantWriter::write_raw(const char * data, size_t size) {
    if (!file_.is_open() || !data || size == 0)
        return;
    file_.write(data, (std::streamsize) size);
}

size_t QuantWriter::write_dedup(const uint8_t * data, size_t size) {
    if (!file_.is_open() || !data || size == 0)
        return (size_t) -1;
    SHA256Hash h = sha256(data, size);
    static const char hexmap[] = "0123456789abcdef";
    char hex[65];
    for (int i = 0; i < 32; i++) {
        hex[i * 2] = hexmap[(h.bytes[i] >> 4) & 0xf];
        hex[i * 2 + 1] = hexmap[h.bytes[i] & 0xf];
    }
    hex[64] = '\0';
    std::string key(hex);
    auto it = blob_index_.find(key);
    if (it != blob_index_.end())
        return it->second.offset;
    size_t offset = (size_t) file_.tellp();
    file_.write((const char *) data, size);
    BlobIndex bi;
    bi.offset = offset;
    bi.size = size;
    blob_index_[key] = bi;
    return offset;
}

void QuantWriter::write_tensor_table(const std::vector<TensorEntry> & entries, const std::vector<std::string> & names) {
    if (!file_.is_open())
        return;
    uint32_t num = (uint32_t) entries.size();
    file_.write((const char *) &num, sizeof(num));
    for (size_t i = 0; i < entries.size(); i++) {
        const auto & e = entries[i];
        uint16_t name_len = (uint16_t) (i < names.size() ? names[i].size() : 0);
        file_.write((const char *) &name_len, sizeof(name_len));
        if (name_len > 0) {
            file_.write(names[i].data(), name_len);
        }
        file_.write((const char *) &e.block_start, sizeof(e.block_start));
        file_.write((const char *) &e.num_blocks, sizeof(e.num_blocks));
    }
}

void QuantWriter::close() {
    if (!file_.is_open())
        return;
    // D-45 (.quant SHA256 tag): append SHA256( contract-gen || payload ) at
    // EOF and set QUANT_FLAG_SHA256_TAG. Pure C++ SHA-256 (no external dep).
    file_.flush();
    const std::streampos end_pos = file_.tellp();
    file_.close();
    if (end_pos < 0)
        return;

    const size_t end = (size_t) end_pos;
    const size_t payload_start = payload_start_;
    const size_t payload_len = end >= payload_start ? (end - payload_start) : 0;

    std::vector<uint8_t> payload(payload_len);
    if (payload_len > 0) {
        std::ifstream in(path_, std::ios::binary);
        if (!in)
            return;  // cannot read back; leave legacy tag-less file
        in.seekg((std::streamoff) payload_start);
        in.read((char *) payload.data(), (std::streamsize) payload_len);
        if ((size_t) in.gcount() != payload_len)
            return;
    }

    SHA256Ctx c;
    sha256_init(c);
    uint8_t gen[4] = { (uint8_t) (QUANT_CONTRACT_GENERATION & 0xff),
                       (uint8_t) ((QUANT_CONTRACT_GENERATION >> 8) & 0xff),
                       (uint8_t) ((QUANT_CONTRACT_GENERATION >> 16) & 0xff),
                       (uint8_t) ((QUANT_CONTRACT_GENERATION >> 24) & 0xff) };
    sha256_update(c, gen, 4);
    if (payload_len > 0)
        sha256_update(c, payload.data(), payload_len);
    uint8_t tag[QUANT_SHA256_TAG_BYTES];
    sha256_final(c, tag);

    std::fstream io(path_, std::ios::in | std::ios::out | std::ios::binary);
    if (!io)
        return;
    io.seekp((std::streamoff) end);
    io.write((const char *) tag, (std::streamsize) QUANT_SHA256_TAG_BYTES);
    // set D-45 flag bit (offset header_start+8 = after magic[4] + version[4])
    uint32_t flags = flags_ | QUANT_FLAG_SHA256_TAG;
    io.seekp((std::streamoff)(header_start_ + 8));
    io.write((const char *) &flags, sizeof(flags));
    if (quantmagic_) {
        // QuantMagic: patch total_len (offset 16) + prefix flags (offset 12).
        uint64_t total_len = (uint64_t) (end + QUANT_SHA256_TAG_BYTES);
        io.seekp(16);
        io.write((const char *) &total_len, sizeof(total_len));
        uint32_t pflags = QUANTMAGIC_PREFIX_FLAG;
        if (cell_table_written_)
            pflags |= QUANT_FLAG_HAS_CELL_TABLE;
        io.seekp(12);
        io.write((const char *) &pflags, sizeof(pflags));
    }
    io.close();
}

void QuantWriter::write_cell_table(const std::vector<QuantCellRecord> & cells) {
    if (!file_.is_open())
        return;
    // QuantMagic cell table (spec §4): u32 count + 16-byte records. Written
    // after write_header (i.e. after QuantHeader+config), before the format
    // table. Part of the D-45 hashed payload (payload_start_ unchanged).
    uint32_t num = (uint32_t) cells.size();
    file_.write((const char *) &num, sizeof(num));
    for (const auto & c : cells) {
        file_.write((const char *) &c, sizeof(QuantCellRecord));
    }
    cell_table_written_ = true;
}

// ===========================================================================
// QuantReader
// ===========================================================================

QuantReader::QuantReader(const std::string & path) :
    mapped_file_(nullptr),
    data_(nullptr),
    file_size_(0),
    format_table_offset_(0),
    tensor_table_offset_(0),
    data_offset_(0),
    num_format_blocks_(0),
    num_tensors_(0),
    valid_(false) {
    // P0 fix: unique_ptr ownership (was raw new, leaked on every early
    // return) + valid_ gate (was valid() true on corrupt-magic bail) +
    // sizeof(QuantHeader) (was hardcoded 16).
    auto mf = std::make_unique<MappedFile>();
    if (!mf->open(path.c_str()))
        return;
    mapped_file_ = std::move(mf);
    data_ = mapped_file_->ptr();
    file_size_ = mapped_file_->size();

    if (file_size_ < sizeof(QuantHeader))
        return;

    // QuantMagic sniff (spec QUANTMAGIC-SPEC-2026-12-10.md §3): "QMGC"
    // prefix before QuantHeader. Fail closed on unknown major version,
    // truncated prefix, or total_len mismatch. Legacy "QUA1" path unchanged.
    header_start_ = 0;
    if (file_size_ >= QUANTMAGIC_PREFIX_BYTES && memcmp(data_, QUANTMAGIC_MAGIC, 4) == 0) {
        uint32_t ver, hlen, pflags;
        uint64_t total_len;
        memcpy(&ver, data_ + 4, sizeof(ver));
        memcpy(&hlen, data_ + 8, sizeof(hlen));
        memcpy(&pflags, data_ + 12, sizeof(pflags));
        memcpy(&total_len, data_ + 16, sizeof(total_len));
        const uint32_t major = ver >> 22;
        if (major > QUANTMAGIC_MAX_SUPPORTED_MAJOR)
            return;
        if (hlen < QUANTMAGIC_PREFIX_BYTES)
            return;
        if ((size_t) hlen + sizeof(QuantHeader) > file_size_)
            return;
        if (total_len != 0 && total_len != (uint64_t) file_size_)
            return;
        is_quantmagic_ = true;
        quantmagic_version_ = ver;
        prefix_flags_ = pflags;
        header_start_ = hlen;
    }
    memcpy(&header_, data_ + header_start_, sizeof(QuantHeader));

    if (memcmp(header_.magic, "QUA1", 4) != 0)
        return;

    // D-45: effective payload size excludes the 32-byte SHA256 trailer when tagged.
    size_t eff_size = file_size_;
    if ((header_.flags & QUANT_FLAG_SHA256_TAG) && eff_size >= QUANT_SHA256_TAG_BYTES)
        eff_size -= QUANT_SHA256_TAG_BYTES;

    format_table_offset_ = header_start_ + sizeof(QuantHeader) + header_.config_size;
    if (format_table_offset_ + sizeof(uint32_t) > eff_size)
        return;

    // QuantMagic cell table (spec §4): sits between config and format table.
    // Bounded by eff_size; a truncated/corrupt table fails closed.
    if (is_quantmagic_ && (prefix_flags_ & QUANT_FLAG_HAS_CELL_TABLE)) {
        uint32_t num_cells;
        memcpy(&num_cells, data_ + format_table_offset_, sizeof(num_cells));
        size_t cells_bytes = 4 + (size_t) num_cells * sizeof(QuantCellRecord);
        if (format_table_offset_ + cells_bytes > eff_size)
            return;
        cells_.resize(num_cells);
        const uint8_t * cp = data_ + format_table_offset_ + 4;
        for (uint32_t i = 0; i < num_cells; ++i) {
            memcpy(&cells_[i], cp + (size_t) i * sizeof(QuantCellRecord), sizeof(QuantCellRecord));
        }
        format_table_offset_ += cells_bytes;
        if (format_table_offset_ + sizeof(uint32_t) > eff_size)
            return;
    }

    const uint8_t * p = data_ + format_table_offset_;
    memcpy(&num_format_blocks_, p, sizeof(num_format_blocks_));
    p += sizeof(uint32_t);

    // P0 hardening: num_format_blocks_ is a file-controlled u32. Bound it by
    // what the file can actually hold before any walk/resize derived from it:
    // each on-disk entry is sizeof(FormatBlockEntry) bytes right after the
    // count field. A corrupt huge count otherwise drives an OOB memcpy walk
    // below (crash) and a 36 GB-scale resize (OOM). Fail-closed: invalid.
    {
        const uint8_t * file_end = data_ + eff_size;
        size_t ft_avail = (size_t) ((file_end > p) ? (file_end - p) : 0);
        size_t max_blocks = ft_avail / sizeof(FormatBlockEntry);
        if ((size_t) num_format_blocks_ > max_blocks)
            return;
    }

    size_t ft_bytes = sizeof(uint32_t) + (size_t) num_format_blocks_ * sizeof(FormatBlockEntry);
    tensor_table_offset_ = format_table_offset_ + ft_bytes;

    if (tensor_table_offset_ + sizeof(uint32_t) > eff_size)
        return;
    p = data_ + tensor_table_offset_;
    memcpy(&num_tensors_, p, sizeof(num_tensors_));
    p += sizeof(uint32_t);

    const uint8_t * tt_start = p;
    const uint8_t * tt_end = data_ + eff_size;
    for (uint32_t i = 0; i < num_tensors_; i++) {
        // Truncated tensor table: the file is corrupt, not "fewer
        // tensors". Fail closed (invalid) instead of walking blocks at
        // a mid-table offset.
        if (tt_start + sizeof(uint16_t) > tt_end)
            return;
        uint16_t name_len;
        memcpy(&name_len, tt_start, sizeof(name_len));
        tt_start += sizeof(name_len);
        if (tt_start + name_len + sizeof(uint32_t) + sizeof(uint32_t) > tt_end)
            return;
        tt_start += name_len;
        tt_start += sizeof(uint32_t) + sizeof(uint32_t);
    }
    data_offset_ = (size_t) (tt_start - data_);

    p = data_ + format_table_offset_;
    memcpy(&num_format_blocks_, p, sizeof(num_format_blocks_));
    p += sizeof(uint32_t);
    cached_ft_.resize(num_format_blocks_);
    for (uint32_t i = 0; i < num_format_blocks_; i++) {
        memcpy(&cached_ft_[i].block_id, p, sizeof(uint32_t));
        p += sizeof(uint32_t);
        memcpy(&cached_ft_[i].format, p, sizeof(uint8_t));
        p += sizeof(uint8_t);
        memcpy(&cached_ft_[i].cb_bytes, p, sizeof(uint32_t));
        p += sizeof(uint32_t);
    }

    block_offsets_.resize(num_format_blocks_);
    size_t off = data_offset_;
    const uint8_t * end = data_ + eff_size;
    for (uint32_t i = 0; i < num_format_blocks_; i++) {
        block_offsets_[i] = off;
        const uint8_t * q = data_ + off;
        // Truncated block payload: fail closed. Previously this broke
        // out and still set valid_=true, so tail-truncated files
        // loaded with zero/garbage weights and generated silently.
        if (q + sizeof(uint32_t) * 2 > end)
            return;
        uint32_t nw;
        memcpy(&nw, q, sizeof(nw));
        uint32_t cb;
        memcpy(&cb, q + sizeof(nw), sizeof(cb));
        if (q + sizeof(nw) + sizeof(cb) + cb + sizeof(uint32_t) > end)
            return;
        uint32_t idx;
        memcpy(&idx, q + sizeof(nw) + sizeof(cb) + cb, sizeof(idx));
        if (q + sizeof(nw) + sizeof(cb) + cb + sizeof(idx) + idx > end)
            return;
        off += sizeof(nw) + sizeof(cb) + cb + sizeof(idx) + idx;
    }
    valid_ = true;  // P0: whole header walk succeeded — file is valid
}

bool QuantReader::verify_integrity() const {
    if (!valid_ || !data_)
        return false;
    // Legacy tag-less files auto-detect: nothing to verify.
    if (!has_sha256_tag())
        return true;
    if (file_size_ < format_table_offset_ + QUANT_SHA256_TAG_BYTES)
        return false;
    const size_t payload_end = file_size_ - QUANT_SHA256_TAG_BYTES;
    // D-45 hashed payload starts after QuantHeader+config: the QuantMagic
    // prefix is excluded, the cell table (if any) is included.
    const size_t payload_start = header_start_ + sizeof(QuantHeader) + header_.config_size;
    if (payload_end < payload_start)
        return false;
    const size_t payload_len = payload_end - payload_start;
    const uint8_t * payload = data_ + payload_start;
    const uint8_t * tag = data_ + payload_end;

    SHA256Ctx c;
    sha256_init(c);
    uint8_t gen[4] = { (uint8_t) (QUANT_CONTRACT_GENERATION & 0xff),
                       (uint8_t) ((QUANT_CONTRACT_GENERATION >> 8) & 0xff),
                       (uint8_t) ((QUANT_CONTRACT_GENERATION >> 16) & 0xff),
                       (uint8_t) ((QUANT_CONTRACT_GENERATION >> 24) & 0xff) };
    sha256_update(c, gen, 4);
    if (payload_len > 0)
        sha256_update(c, payload, payload_len);
    uint8_t computed[QUANT_SHA256_TAG_BYTES];
    sha256_final(c, computed);
    // constant-time-ish compare (fail closed)
    uint8_t diff = 0;
    for (size_t i = 0; i < QUANT_SHA256_TAG_BYTES; ++i)
        diff |= (uint8_t) (computed[i] ^ tag[i]);
    return diff == 0;
}

QuantReader::~QuantReader() = default;  // P0: mapped_file_ is unique_ptr now

const QuantHeader & QuantReader::header() const {
    return header_;
}

std::vector<uint8_t> QuantReader::read_config() const {
    // Guard against a corrupt/truncated header: config must fit in the file.
    if (header_.config_size == 0 || !data_)
        return {};
    if (header_start_ + sizeof(QuantHeader) + header_.config_size > file_size_)
        return {};
    std::vector<uint8_t> cfg(header_.config_size);
    memcpy(cfg.data(), data_ + header_start_ + sizeof(QuantHeader), header_.config_size);
    return cfg;
}

std::vector<FormatBlockEntry> QuantReader::read_format_table() const {
    return cached_ft_;
}

size_t QuantReader::num_blocks() const {
    return num_format_blocks_;
}

BlockData QuantReader::read_block(uint32_t block_id) const {
    BlockData bd;
    bd.format = Format::Q_32;
    if (block_id >= (uint32_t) block_offsets_.size())
        return bd;

    // The first block of a valid file starts after the header (offset 0 means
    // an uninitialized/truncated entry). Check with pure size_t arithmetic
    // before forming the pointer, so a corrupt offset cannot cause an
    // out-of-bounds read.
    if (block_offsets_[block_id] < sizeof(QuantHeader))
        return bd;
    if ((size_t) block_offsets_[block_id] + sizeof(uint32_t) * 2 > file_size_)
        return bd;

    const uint8_t * p = data_ + block_offsets_[block_id];
    const uint8_t * file_end = data_ + file_size_;
    uint32_t nw;
    memcpy(&nw, p, sizeof(nw));
    p += sizeof(nw);
    bd.num_weights = nw;
    uint32_t cb_bytes;
    memcpy(&cb_bytes, p, sizeof(cb_bytes));
    p += sizeof(cb_bytes);
    if (cb_bytes > 0) {
        if (p + cb_bytes > file_end)
            return bd;
        bd.codebook.resize(cb_bytes);
        memcpy(bd.codebook.data(), p, cb_bytes);
        p += cb_bytes;
    }
    if (p + sizeof(uint32_t) > file_end)
        return bd;
    uint32_t idx_bytes;
    memcpy(&idx_bytes, p, sizeof(idx_bytes));
    p += sizeof(idx_bytes);
    if (idx_bytes > 0) {
        if (p + idx_bytes > file_end)
            return bd;
        bd.indices.resize(idx_bytes);
        memcpy(bd.indices.data(), p, idx_bytes);
    }

    if (block_id < (uint32_t) cached_ft_.size()) {
        const uint8_t wire_fmt = cached_ft_[block_id].format;
        // D-08 / D-23 (L4): single validity truth. The old predicate
        // `wire_fmt < FORMAT_COUNT && wire_fmt != 19` broke the moment
        // FORMAT_COUNT became the LIVE count (69): it silently decoded 17
        // valid formats (ids 69,71,72 and all 14 MX ids 91..104) as Q_32.
        // Retired ids are remapped to the format that decodes their bytes.
        bd.format = wire_format_valid(wire_fmt) ? (Format) wire_fmt : legacy_format_id_remap(wire_fmt);
    }

    return bd;
}

const uint8_t * QuantReader::block_ptr(uint32_t block_id) const {
    if (block_id >= (uint32_t) block_offsets_.size())
        return nullptr;
    if (block_offsets_[block_id] < sizeof(QuantHeader))
        return nullptr;
    if ((size_t) block_offsets_[block_id] + sizeof(uint32_t) * 2 > file_size_)
        return nullptr;
    return data_ + block_offsets_[block_id];
}

// P0 hardening: stored cb/idx sizes are file-controlled. block_ptr() only
// guarantees the first 8 bytes (nw + cb_bytes); consumers that read past
// them must gate on this first.
bool QuantReader::block_sizes(uint32_t block_id, uint32_t * cb_bytes, uint32_t * idx_bytes) const {
    if (block_id >= (uint32_t) block_offsets_.size() || !data_)
        return false;
    size_t off = block_offsets_[block_id];
    if (off < sizeof(QuantHeader))
        return false;
    if (off + sizeof(uint32_t) * 2 > file_size_)
        return false;
    const uint8_t * p = data_ + off;
    const uint8_t * end = data_ + file_size_;
    uint32_t cb;
    memcpy(&cb, p + sizeof(uint32_t), sizeof(cb));
    if (p + sizeof(uint32_t) * 2 + cb + sizeof(uint32_t) > end)
        return false;
    uint32_t idx;
    memcpy(&idx, p + sizeof(uint32_t) * 2 + cb, sizeof(idx));
    if (p + sizeof(uint32_t) * 2 + cb + sizeof(uint32_t) + idx > end)
        return false;
    if (cb_bytes)
        *cb_bytes = cb;
    if (idx_bytes)
        *idx_bytes = idx;
    return true;
}

bool QuantReader::tensor_blocks(const std::string & name, uint32_t & start, uint32_t & count) const {
    if (!data_)
        return false;
    const uint8_t * end = data_ + file_size_;
    const uint8_t * p = data_ + tensor_table_offset_;
    if (p + sizeof(uint32_t) > end)
        return false;
    uint32_t num_tensors;
    memcpy(&num_tensors, p, sizeof(num_tensors));
    p += sizeof(uint32_t);
    for (uint32_t i = 0; i < num_tensors; i++) {
        if (p + sizeof(uint16_t) > end)
            return false;
        uint16_t name_len;
        memcpy(&name_len, p, sizeof(name_len));
        p += sizeof(name_len);
        if (p + name_len + sizeof(uint32_t) * 2 > end)
            return false;
        std::string tensor_name((const char *) p, name_len);
        p += name_len;
        uint32_t block_start;
        memcpy(&block_start, p, sizeof(block_start));
        p += sizeof(block_start);
        uint32_t num_blocks;
        memcpy(&num_blocks, p, sizeof(num_blocks));
        p += sizeof(num_blocks);
        if (tensor_name == name) {
            // P0 hardening: start/count are file-controlled (u32 pair in the
            // tensor table). Reject corrupt ranges — including 64-bit-wrapped
            // start+count overflow — instead of walking OOB downstream.
            if (!range_ok(block_start, num_blocks))
                return false;
            start = block_start;
            count = num_blocks;
            return true;
        }
    }
    return false;
}

Tensor QuantReader::read_tensor(const std::string & name) const {
    if (!data_)
        return Tensor();
    const uint8_t * end = data_ + file_size_;
    const uint8_t * p = data_ + tensor_table_offset_;
    if (p + sizeof(uint32_t) > end)
        return Tensor();
    uint32_t num_tensors;
    memcpy(&num_tensors, p, sizeof(num_tensors));
    p += sizeof(uint32_t);

    for (uint32_t i = 0; i < num_tensors; i++) {
        if (p + sizeof(uint16_t) > end)
            return Tensor();
        uint16_t name_len;
        memcpy(&name_len, p, sizeof(name_len));
        p += sizeof(name_len);
        if (p + name_len + sizeof(uint32_t) * 2 > end)
            return Tensor();
        std::string tensor_name((const char *) p, name_len);
        p += name_len;
        uint32_t block_start;
        memcpy(&block_start, p, sizeof(block_start));
        p += sizeof(block_start);
        uint32_t num_blocks;
        memcpy(&num_blocks, p, sizeof(num_blocks));
        p += sizeof(num_blocks);

        if (tensor_name == name) {
            // P0 hardening: same range gate as tensor_blocks() — a corrupt
            // (start, count) pair must decode empty, never walk OOB.
            if (!range_ok(block_start, num_blocks))
                return Tensor();
            int64_t total_weights = 0;
            for (uint32_t b = 0; b < num_blocks; b++) {
                BlockData bd = read_block(block_start + b);
                total_weights += bd.num_weights;
            }
            if (total_weights == 0)
                return Tensor();

            // P0 hardening: total_weights is file-controlled (sum of stored
            // per-block nw fields). Cap the allocation at 1 GiB of fp32
            // (256M weights) so a corrupt file fails closed (empty) instead
            // of OOM-killing the process. bad_alloc is also caught.
            static constexpr int64_t kMaxTensorWeights = (int64_t) 256 << 20;
            if (total_weights > kMaxTensorWeights)
                return Tensor();
            // Fail-closed on genuine OOM too: Tensor ctor throws bad_alloc,
            // and callers (engine load paths) treat exceptions as fatal.
            // An empty tensor keeps the corrupt-file contract (decode empty).
            Tensor t;
            try {
                t = Tensor(Shape{ total_weights }, DType::F32);
            } catch (const std::bad_alloc &) {
                return Tensor();
            }
            float * td = (float *) t.data();
            for (uint32_t b = 0; b < num_blocks; b++) {
                uint32_t blk_id = block_start + b;
                BlockData bd = read_block(blk_id);
                dequantize_block_all(bd.format, bd.indices.data(), bd.indices.size(), bd.codebook.data(),
                                     bd.codebook.size(), bd.num_weights, td);
                td += bd.num_weights;
            }
            return t;
        }
    }
    return Tensor();
}

std::vector<std::string> QuantReader::tensor_names() const {
    if (!data_)
        return {};
    std::vector<std::string> names;
    const uint8_t * p = data_ + tensor_table_offset_;
    const uint8_t * end = data_ + file_size_;
    if ((size_t) tensor_table_offset_ + sizeof(uint32_t) > file_size_)
        return {};
    uint32_t num_tensors;
    memcpy(&num_tensors, p, sizeof(num_tensors));
    p += sizeof(uint32_t);
    for (uint32_t i = 0; i < num_tensors; i++) {
        if (p + sizeof(uint16_t) > end)
            break;
        uint16_t name_len;
        memcpy(&name_len, p, sizeof(name_len));
        p += sizeof(name_len);
        if (p + name_len + sizeof(uint32_t) + sizeof(uint32_t) > end)
            break;
        std::string tensor_name((const char *) p, name_len);
        p += name_len;
        names.push_back(tensor_name);
        p += sizeof(uint32_t) + sizeof(uint32_t);
    }
    return names;
}

std::vector<Format> QuantReader::tensor_formats(const std::string & name) const {
    if (!data_)
        return {};
    std::vector<Format> fmts;
    const uint8_t * p = data_ + tensor_table_offset_;
    const uint8_t * end = data_ + file_size_;
    if ((size_t) tensor_table_offset_ + sizeof(uint32_t) > file_size_)
        return {};
    uint32_t num_tensors;
    memcpy(&num_tensors, p, sizeof(num_tensors));
    p += sizeof(uint32_t);
    for (uint32_t i = 0; i < num_tensors; i++) {
        if (p + sizeof(uint16_t) > end)
            break;
        uint16_t name_len;
        memcpy(&name_len, p, sizeof(name_len));
        p += sizeof(name_len);
        if (p + name_len + sizeof(uint32_t) * 2 > end)
            break;
        std::string tensor_name((const char *) p, name_len);
        p += name_len;
        uint32_t block_start;
        memcpy(&block_start, p, sizeof(block_start));
        p += sizeof(block_start);
        uint32_t num_blocks;
        memcpy(&num_blocks, p, sizeof(num_blocks));
        p += sizeof(num_blocks);

        if (tensor_name == name) {
            // P0 hardening: range gate first — the loop's (block_start + b)
            // u32 addition could otherwise wrap past 2^32 and alias block 0.
            if (!range_ok(block_start, num_blocks))
                return fmts;
            for (uint32_t b = 0; b < num_blocks && (block_start + b) < (uint32_t) cached_ft_.size(); b++) {
                uint32_t bid = block_start + b;
                const uint8_t wire_fmt = cached_ft_[bid].format;
                // D-08 / D-23 (L4): same single truth as read_format_block.
                fmts.push_back(wire_format_valid(wire_fmt) ? (Format) wire_fmt : legacy_format_id_remap(wire_fmt));
            }
            return fmts;
        }
    }
    return fmts;
}

// ===========================================================================
// QuantIDXWriter
// ===========================================================================

QuantIDXWriter::QuantIDXWriter(const std::string & path) : file_(path, std::ios::binary) {}

QuantIDXWriter::~QuantIDXWriter() {
    if (file_.is_open())
        close();
}

void QuantIDXWriter::write_idx(uint32_t version, const std::vector<std::string> & tensor_names) {
    if (!file_.is_open())
        return;
    // Header: magic "Transformers-FusionIDX" | version | num_tensors
    // 22B incl NUL; legacy readers accept 15B TransCenderIDX (formerly known as).
    static const char MAGIC[22] = { 'T', 'r', 'a', 'n', 's', 'f', 'o', 'r', 'm', 'e', 'r',
                                    's', '-', 'F', 'u', 's', 'i', 'o', 'n', 'I', 'D', 'X' };
    file_.write(MAGIC, 22);
    file_.write((const char *) &version, sizeof(version));
    uint32_t num = (uint32_t) tensor_names.size();
    file_.write((const char *) &num, sizeof(num));

    // Per tensor: name_len | name | sha256(name)
    for (const auto & name : tensor_names) {
        uint16_t name_len = (uint16_t) name.size();
        file_.write((const char *) &name_len, sizeof(name_len));
        if (name_len > 0) {
            file_.write(name.data(), name_len);
            SHA256Hash h = sha256((const uint8_t *) name.data(), name.size());
            file_.write((const char *) h.bytes, 32);
        } else {
            SHA256Hash h = sha256(nullptr, 0);
            file_.write((const char *) h.bytes, 32);
        }
    }
}

void QuantIDXWriter::close() {
    if (file_.is_open())
        file_.close();
}

// ===========================================================================
// QuantIDXReader — recompute + fail-fast on corrupt
// ===========================================================================

QuantIDXReader::QuantIDXReader(const std::string & path) :
    mapped_file_(nullptr),
    data_(nullptr),
    file_size_(0),
    version_(0),
    num_tensors_(0),
    checked_(false) {
    MappedFile * mf = new MappedFile();
    if (!mf->open(path.c_str())) {
        delete mf;
        return;
    }
    mapped_file_ = mf;
    data_ = mapped_file_->ptr();
    file_size_ = mapped_file_->size();
    // Magic: "Transformers-FusionIDX" (22B, current) and "TransCenderIDX" (15B,
    // legacy engine alias, formerly known as). Reader accepts both; writer emits
    // current. Model names are not wire-format identities (D-30).
    // The 2026-11-13 naming normalisation (D-28) lowered the capital F, so files
    // written before it carry the old spelling with an uppercase 'F' in "Formers".
    // Both spellings are the same 22 bytes, and the reader accepts the older one,
    // so existing .idx files keep decoding. Only the writer spelling changed.
    // Minimum size uses the shortest accepted header: 23B = 15B TransCenderIDX
    // magic (14 chars + NUL) + version + num_tensors. Model names are not wire
    // identities, so the retired 7B SolIDX and 10B InNovaIDX headers are gone (D-30).
    // P0 hardening: every early return after ownership transfer nulls
    // mapped_file_ — otherwise ~QuantIDXReader double-frees the dangling ptr.
    if (file_size_ < 23) {
        data_ = nullptr;
        delete mf;
        mapped_file_ = nullptr;
        return;
    }
    // T3.5 truncated-header hardening (2026-11-13): gate every magic probe on the bytes
    // it actually needs (22B magic + 8B header = 30 for the modern format, 23 for
    // TransCenderIDX) BEFORE memcmp, so a truncated or page-end file
    // never over-reads past its mapping and never accepts header words from
    // beyond-EOF zeros. (Pre-fix: a 16-byte file could satisfy the memcmp probes.)
    if (file_size_ >= 30 && memcmp(data_, "Transformers-FusionIDX", 21) == 0) {
        magic_size_ = 22;
    }
    // Pre-D-28 spelling: same 22 bytes, only the 'F' in "Formers" was uppercase.
    // Compare the bytes explicitly so the source never carries the old spelling.
    else if (file_size_ >= 30 && memcmp(data_, "Trans", 5) == 0 && data_[5] == 'F' &&
             memcmp(data_ + 6, "ormers-FusionIDX", 15) == 0) {
        magic_size_ = 22;
    } else if (file_size_ >= 23 && memcmp(data_, "TransCenderIDX", 14) == 0) {
        magic_size_ = 15;
    } else {
        data_ = nullptr;
        delete mf;
        mapped_file_ = nullptr;
        return;
    }
    // Defense in depth: the header words must fit inside the file, not the mapping page.
    if (file_size_ < magic_size_ + sizeof(version_) + sizeof(num_tensors_)) {
        data_ = nullptr;
        delete mf;
        mapped_file_ = nullptr;
        return;
    }
    size_t off = magic_size_;
    memcpy(&version_, data_ + off, sizeof(version_));
    off += sizeof(version_);
    memcpy(&num_tensors_, data_ + off, sizeof(num_tensors_));
    off += sizeof(num_tensors_);
}

QuantIDXReader::~QuantIDXReader() {
    delete mapped_file_;
}

std::vector<std::string> QuantIDXReader::read_idx() {
    if (!data_)
        throw Error("QuantIDXReader: invalid idx file");
    if (checked_)
        return names_;
    size_t off = magic_size_ + sizeof(version_) + sizeof(num_tensors_);
    for (uint32_t i = 0; i < num_tensors_; i++) {
        // Fail fast if file is truncated/corrupt structurally
        if (off + sizeof(uint16_t) > file_size_)
            throw Error("QuantIDXReader: corrupt idx — truncated before tensor name length at index " +
                        std::to_string(i));
        uint16_t name_len;
        memcpy(&name_len, data_ + off, sizeof(name_len));
        off += sizeof(name_len);
        if (off + name_len + 32 > file_size_)
            throw Error("QuantIDXReader: corrupt idx — truncated tensor name/hash at index " + std::to_string(i));
        std::string name((const char *) (data_ + off), name_len);
        off += name_len;
        SHA256Hash stored;
        memcpy(stored.bytes, data_ + off, 32);
        off += 32;

        // Recompute SHA-256 of the stored name and compare fail-fast
        SHA256Hash recomputed = sha256((const uint8_t *) name.data(), name.size());
        if (memcmp(recomputed.bytes, stored.bytes, 32) != 0) {
            // Report exactly which tensor name is corrupt
            std::string disp = name.empty() ? std::string("<empty>") : name;
            throw Error("QuantIDXReader: corrupt idx — name hash mismatch for tensor \"" + disp + "\" at index " +
                        std::to_string(i));
        }
        names_.push_back(name);
    }
    checked_ = true;
    return names_;
}

}  // namespace quant
