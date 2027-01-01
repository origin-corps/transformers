#pragma once
// ============================================================================
// gguf_min.h â€” minimal self-contained GGUF v2/v3 reader (no external deps).
//
// Reads header, metadata KVs, tensor infos; keeps the whole file in `blob`.
// Dequantizes GGML F32 / F16 / Q2_0(type-42) blocks to FP32 on demand.
//
// Q2_0 (GGML type id 42, NOT "PQ2_0"): block 64 elems / 18 bytes =
//   fp16 scale `d` + 16 packed bytes (2 bits/elem LSB-first, codes 0..3);
//   dequant y = (code-1)*d ; code 0=-d,1=0,2=+d,3=+2*d.
// (Matches src/adapters gguf_bridge.cpp + src/inference/mtp_draft_model.cpp.)
//
// HONEST LIMITS: other GGML quant types are reported via `type` but NOT
// decoded here (caller must check `is_q2_0_or_plain` / use gguf_bridge).
// ============================================================================
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>
#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    ifndef NOGDI
#        define NOGDI
#    endif
#    include <windows.h>
#    ifdef ERROR
#        undef ERROR
#    endif
#endif
#if defined(__unix__) || defined(__APPLE__)
// POSIX headers must be included at global scope (before namespace
// quant::gguf opens) or ::open/::mmap etc. end up declared inside the
// namespace and ::-qualified calls fail to find them.
#    include <fcntl.h>
#    include <sys/mman.h>
#    include <sys/stat.h>
#    include <unistd.h>
#endif

namespace quant {
namespace gguf {

constexpr uint32_t kGgmlF32 = 0;
constexpr uint32_t kGgmlF16 = 1;
constexpr uint32_t kGgmlQ2_0 = 42;  // PrismML stock 2-bit; NOT "PQ2_0"

inline float fp16_to_f32(uint16_t h) {
    int sign = (h >> 15) & 1, exp = (h >> 10) & 0x1F, mant = h & 0x3FF;
    float v;
    if (exp == 0)
        v = (float) mant * 5.9604644775390625e-08f;
    else if (exp == 31)
        v = mant ? NAN : INFINITY;
    else {
        v = (float) (mant | 0x400) / 1024.0f;
        v = std::ldexp(v, exp - 15);
    }
    return sign ? -v : v;
}

// Q2_0 block-64 dequant (one block -> 64 floats).
inline void dequant_q2_0_block(const uint8_t * blk, float * out) {
    uint16_t dh;
    std::memcpy(&dh, blk, 2);
    float d = fp16_to_f32(dh);
    const uint8_t * qs = blk + 2;
    for (int j = 0; j < 64; j++) {
        int code = (qs[j / 4] >> ((j % 4) * 2)) & 0x3;
        out[j] = (float) (code - 1) * d;
    }
}

// blocks per element-count for supported types; 0 if unsupported.
inline uint32_t block_elems(uint32_t type) {
    switch (type) {
        case kGgmlF32:
        case kGgmlF16:
            return 1;
        case kGgmlQ2_0:
            return 64;
        default:
            return 0;
    }
}
inline uint32_t block_bytes(uint32_t type) {
    switch (type) {
        case kGgmlF32:
            return 4;
        case kGgmlF16:
            return 2;
        case kGgmlQ2_0:
            return 18;
        default:
            return 0;
    }
}

struct Tensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0;  // relative to data_start
    uint64_t numel = 1;
};

struct File {
    uint32_t version = 0;
    uint32_t alignment = 32;
    uint64_t data_start = 0;
    // Backing store. load_file_mmap keeps the file mapped (page-cached,
    // near-zero RSS growth on multi-GB files); blob then aliases the
    // mapping for the legacy whole-file accessors. load_file fills blob.
    std::vector<uint8_t> blob;
    const uint8_t * map_ptr = nullptr;
    uint64_t map_size = 0;
#if defined(_WIN32)
    void * map_handle = nullptr;
    void * file_handle = nullptr;
#elif defined(__unix__) || defined(__APPLE__)
    void * map_fd = nullptr;
    int map_len = 0;
#endif
    ~File();
    File();
    File(const File &) = delete;
    File & operator=(const File &) = delete;
    File(File && o) noexcept;
    File & operator=(File && o) noexcept;
    const uint8_t * data_ptr() const { return map_ptr ? map_ptr : blob.data(); }
    uint64_t data_size() const { return map_ptr ? map_size : (uint64_t) blob.size(); }
    std::vector<Tensor> tensors;  // order preserved
    std::unordered_map<std::string, size_t> by_name;
    std::unordered_map<std::string, std::string> kv_str;
    std::unordered_map<std::string, uint64_t> kv_u64;
    std::unordered_map<std::string, double> kv_f64;
    std::vector<std::string> tokens;  // tokenizer.ggml.tokens
    std::vector<int32_t> token_type;  // tokenizer.ggml.token_type
    std::vector<std::string> merges;  // tokenizer.ggml.merges
    // PrismML hadamard metadata (prism.hadamard.* string/I32 arrays).
    // Captured so streaming consumers can un-rotate stored pre-folded
    // weights; empty when absent (honest no-op, never synthesized).
    std::vector<std::string> prism_weight_names;          // prism.hadamard.weight_names
    std::vector<std::string> prism_inverse_weight_names;  // prism.hadamard.inverse_weight_names
    std::vector<int32_t> prism_sign_widths;               // prism.hadamard.sign_widths
    std::vector<int32_t> prism_sign_values;               // prism.hadamard.sign_values

    bool has(const std::string & n) const { return by_name.count(n) != 0; }
    const Tensor * find(const std::string & n) const {
        auto it = by_name.find(n);
        return it == by_name.end() ? nullptr : &tensors[it->second];
    }
    // pointer to first raw byte of tensor data (nullptr if out of range)
    const uint8_t * raw(const Tensor & t) const {
        uint64_t off = data_start + t.offset;
        if (off >= data_size())
            return nullptr;
        return data_ptr() + off;
    }
    // raw byte count for tensor
    uint64_t raw_bytes(const Tensor & t) const {
        uint32_t be = block_bytes(t.type), bp = block_elems(t.type);
        if (be == 0 || bp == 0)
            return 0;
        if (t.numel % bp != 0)
            return 0;
        return (t.numel / bp) * be;
    }
    uint64_t kv_u64_get(const std::string & k, uint64_t dflt) const {
        auto it = kv_u64.find(k);
        return it == kv_u64.end() ? dflt : it->second;
    }
    double kv_f64_get(const std::string & k, double dflt) const {
        auto it = kv_f64.find(k);
        return it == kv_f64.end() ? dflt : it->second;
    }
};

namespace detail {
struct Reader {
    const uint8_t * data = nullptr;
    size_t size = 0;
    const std::vector<uint8_t> * bptr = nullptr;
    size_t pos = 0;
    bool ok = true;
    Reader() = default;
    explicit Reader(const std::vector<uint8_t> & bb) : bptr(&bb) {
        data = bb.empty() ? nullptr : bb.data();
        size = bb.size();
    }
    // Security audit 7 / A7-15: overflow-safe form — `pos + n` can wrap for a
    // huge n parsed from the file, and on 32-bit targets (size_t)n truncates.
    bool need(size_t n) {
        if (pos > size || n > size - pos) {
            ok = false;
            return false;
        }
        return true;
    }
    uint8_t u8() {
        if (!need(1))
            return 0;
        return data[pos++];
    }
    uint16_t u16() {
        if (!need(2))
            return 0;
        uint16_t v;
        std::memcpy(&v, &data[pos], 2);
        pos += 2;
        return v;
    }
    uint32_t u32() {
        if (!need(4))
            return 0;
        uint32_t v;
        std::memcpy(&v, &data[pos], 4);
        pos += 4;
        return v;
    }
    uint64_t u64() {
        if (!need(8))
            return 0;
        uint64_t v;
        std::memcpy(&v, &data[pos], 8);
        pos += 8;
        return v;
    }
    float f32() {
        uint32_t v = u32();
        float f;
        std::memcpy(&f, &v, 4);
        return f;
    }
    int32_t i32() { return (int32_t) u32(); }
    std::string str() {
        uint64_t n = u64();
        // A7-15: a 64-bit length truncates to a small (size_t) on 32-bit
        // targets — a short buffer read while offsets advance by the full n.
        if (n > (uint64_t) (size - pos)) {
            ok = false;
            return {};
        }
        std::string s((const char *) &data[pos], (size_t) n);
        pos += (size_t) n;
        return s;
    }
};

// skip / capture one metadata value of GGUF type `t`.
inline bool read_value(Reader & r, uint32_t t, const std::string & key, File & out) {
    switch (t) {
        case 0:
            r.u8();
            return r.ok;  // uint8
        case 1:
            r.u8();
            return r.ok;  // int8
        case 2:
            r.u16();
            return r.ok;  // uint16
        case 3:
            r.u16();
            return r.ok;  // int16
        case 4:
            {
                uint32_t v = r.u32();
                if (t == 4)
                    out.kv_u64[key] = v;
                return r.ok;
            }  // uint32
        case 5:
            {
                int32_t v = r.i32();
                out.kv_u64[key] = (uint64_t) (int64_t) v;
                return r.ok;
            }  // int32
        case 6:
            {
                float v = r.f32();
                out.kv_f64[key] = v;
                return r.ok;
            }  // float32
        case 7:
            {
                uint8_t v = r.u8();
                out.kv_u64[key] = v;
                return r.ok;
            }  // bool (captured 0/1)
        case 8:
            {
                std::string s = r.str();
                out.kv_str[key] = s;
                return r.ok;
            }  // string
        case 10:
            {
                uint64_t v = r.u64();
                out.kv_u64[key] = v;
                return r.ok;
            }  // uint64
        case 11:
            {
                int64_t v = (int64_t) r.u64();
                out.kv_u64[key] = (uint64_t) v;
                return r.ok;
            }  // int64
        case 12:
            {
                uint64_t bits = r.u64();
                double d;
                std::memcpy(&d, &bits, 8);
                out.kv_f64[key] = d;
                return r.ok;
            }  // float64
        case 9:
            {  // array
                uint32_t et = r.u32();
                uint64_t n = r.u64();
                if (!r.ok)
                    return false;
                // capture known tokenizer + prism.hadamard arrays
                bool cap_str = (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges" ||
                                key == "prism.hadamard.weight_names" || key == "prism.hadamard.inverse_weight_names");
                bool cap_i32 = (key == "tokenizer.ggml.token_type" || key == "prism.hadamard.sign_widths" ||
                                key == "prism.hadamard.sign_values");
                for (uint64_t i = 0; i < n; i++) {
                    if (et == 8) {
                        std::string s = r.str();
                        if (!r.ok)
                            return false;
                        if (cap_str) {
                            if (key == "tokenizer.ggml.tokens")
                                out.tokens.push_back(s);
                            else if (key == "tokenizer.ggml.merges")
                                out.merges.push_back(s);
                            else if (key == "prism.hadamard.weight_names")
                                out.prism_weight_names.push_back(s);
                            else
                                out.prism_inverse_weight_names.push_back(s);
                        }
                    } else {
                        // recurse skipping scalar; capture int32 arrays
                        if (cap_i32 && et == 5) {
                            int32_t v = r.i32();
                            if (key == "tokenizer.ggml.token_type")
                                out.token_type.push_back(v);
                            else if (key == "prism.hadamard.sign_widths")
                                out.prism_sign_widths.push_back(v);
                            else
                                out.prism_sign_values.push_back(v);
                        } else if (cap_i32 && et == 4) {
                            uint32_t v = r.u32();
                            if (key == "prism.hadamard.sign_widths")
                                out.prism_sign_widths.push_back((int32_t) v);
                            else if (key == "prism.hadamard.sign_values")
                                out.prism_sign_values.push_back((int32_t) v);
                            else
                                out.token_type.push_back((int32_t) v);
                        } else {
                            // skip one scalar of type et
                            File dummy;
                            if (!read_value(r, et, std::string(), dummy))
                                return false;
                        }
                    }
                }
                return r.ok;
            }
        default:
            return false;
    }
}
}  // namespace detail

class FileMapHolder {
public:
    static bool map_ro(const std::string & path, const uint8_t *& ptr, uint64_t & size, File & out);
    static void unmap(File & out);
};

inline File::File() = default;
inline File::~File() {
    FileMapHolder::unmap(*this);
}
inline File::File(File && o) noexcept :
    version(o.version),
    alignment(o.alignment),
    data_start(o.data_start),
    blob(std::move(o.blob)),
    map_ptr(o.map_ptr),
    map_size(o.map_size)
#if defined(_WIN32)
    ,
    map_handle(o.map_handle),
    file_handle(o.file_handle)
#elif defined(__unix__) || defined(__APPLE__)
    ,
    map_fd(o.map_fd),
    map_len(o.map_len)
#endif
    ,
    tensors(std::move(o.tensors)),
    by_name(std::move(o.by_name)),
    kv_str(std::move(o.kv_str)),
    kv_u64(std::move(o.kv_u64)),
    kv_f64(std::move(o.kv_f64)),
    tokens(std::move(o.tokens)),
    token_type(std::move(o.token_type)),
    merges(std::move(o.merges)),
    prism_weight_names(std::move(o.prism_weight_names)),
    prism_inverse_weight_names(std::move(o.prism_inverse_weight_names)),
    prism_sign_widths(std::move(o.prism_sign_widths)),
    prism_sign_values(std::move(o.prism_sign_values)) {
    o.map_ptr = nullptr;
    o.map_size = 0;
#if defined(_WIN32)
    o.map_handle = nullptr;
    o.file_handle = nullptr;
#elif defined(__unix__) || defined(__APPLE__)
    o.map_fd = nullptr;
    o.map_len = 0;
#endif
}
inline File & File::operator=(File && o) noexcept {
    if (this != &o) {
        FileMapHolder::unmap(*this);
        version = o.version;
        alignment = o.alignment;
        data_start = o.data_start;
        blob = std::move(o.blob);
        map_ptr = o.map_ptr;
        map_size = o.map_size;
#if defined(_WIN32)
        map_handle = o.map_handle;
        file_handle = o.file_handle;
        o.map_handle = nullptr;
        o.file_handle = nullptr;
#elif defined(__unix__) || defined(__APPLE__)
        map_fd = o.map_fd;
        map_len = o.map_len;
        o.map_fd = nullptr;
        o.map_len = 0;
#endif
        o.map_ptr = nullptr;
        o.map_size = 0;
        tensors = std::move(o.tensors);
        by_name = std::move(o.by_name);
        kv_str = std::move(o.kv_str);
        kv_u64 = std::move(o.kv_u64);
        kv_f64 = std::move(o.kv_f64);
        tokens = std::move(o.tokens);
        token_type = std::move(o.token_type);
        merges = std::move(o.merges);
        prism_weight_names = std::move(o.prism_weight_names);
        prism_inverse_weight_names = std::move(o.prism_inverse_weight_names);
        prism_sign_widths = std::move(o.prism_sign_widths);
        prism_sign_values = std::move(o.prism_sign_values);
    }
    return *this;
}

#if defined(_WIN32)
// windows.h is included at top of file (outside namespaces); see top guards.

inline bool FileMapHolder::map_ro(const std::string & path, const uint8_t *& ptr, uint64_t & size, File & out) {
    HANDLE hf = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE)
        return false;
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(hf, &li) || li.QuadPart < 24) {
        CloseHandle(hf);
        return false;
    }
    HANDLE hm = CreateFileMapping(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hm) {
        CloseHandle(hf);
        return false;
    }
    void * v = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!v) {
        CloseHandle(hm);
        CloseHandle(hf);
        return false;
    }
    out.file_handle = hf;
    out.map_handle = hm;
    ptr = (const uint8_t *) v;
    size = (uint64_t) li.QuadPart;
    return true;
}
inline void FileMapHolder::unmap(File & out) {
    if (out.map_ptr) {
        if (out.map_handle)
            UnmapViewOfFile((const void *) out.map_ptr);
        out.map_ptr = nullptr;
    }
    if (out.map_handle) {
        CloseHandle(out.map_handle);
        out.map_handle = nullptr;
    }
    if (out.file_handle) {
        CloseHandle(out.file_handle);
        out.file_handle = nullptr;
    }
    out.map_size = 0;
}
#elif defined(__unix__) || defined(__APPLE__)
inline bool FileMapHolder::map_ro(const std::string & path, const uint8_t *& ptr, uint64_t & size, File & out) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0)
        return false;
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 24) {
        ::close(fd);
        return false;
    }
    void * m = ::mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) {
        ::close(fd);
        return false;
    }
    out.map_fd = (void *) (intptr_t) fd;
    out.map_len = (int) st.st_size;
    ptr = (const uint8_t *) m;
    size = (uint64_t) st.st_size;
    return true;
}
inline void FileMapHolder::unmap(File & out) {
    if (out.map_ptr && out.map_len > 0)
        ::munmap((void *) out.map_ptr, (size_t) out.map_len);
    out.map_ptr = nullptr;
    out.map_len = 0;
    if (out.map_fd) {
        ::close((int) (intptr_t) out.map_fd);
        out.map_fd = nullptr;
    }
    out.map_size = 0;
}
#else
inline bool FileMapHolder::map_ro(const std::string &, const uint8_t *&, uint64_t &, File &) {
    return false;
}
inline void FileMapHolder::unmap(File & out) {
    out.map_ptr = nullptr;
    out.map_size = 0;
}
#endif

inline bool load_file(const std::string & path, File & out) {
    // mmap when available (multi-GB GGUFs must not be copied into RSS);
    // whole-file blob fallback otherwise.
    const uint8_t * map_ptr = nullptr;
    uint64_t map_size = 0;
    const bool mapped = FileMapHolder::map_ro(path, map_ptr, map_size, out);
    detail::Reader r(mapped ? std::vector<uint8_t>() : std::vector<uint8_t>());
    if (mapped) {
        out.map_ptr = map_ptr;
        out.map_size = map_size;
        // Reader over the mapping without copying: point it at the view.
        r = detail::Reader();
        r.data = map_ptr;
        r.size = map_size;
        r.pos = 0;
        r.ok = true;
    } else {
        std::ifstream f(path, std::ios::binary);
        if (!f)
            return false;
        f.seekg(0, std::ios::end);
        std::streamoff sz = f.tellg();
        if (sz < 24)
            return false;
        f.seekg(0, std::ios::beg);
        out.blob.assign((size_t) sz, 0);
        f.read((char *) out.blob.data(), sz);
        if (!f)
            return false;
        r = detail::Reader(out.blob);
    }
    char magic[4];
    magic[0] = r.u8();
    magic[1] = r.u8();
    magic[2] = r.u8();
    magic[3] = r.u8();
    if (std::memcmp(magic, "GGUF", 4) != 0)
        return false;
    out.version = r.u32();
    if (out.version < 2 || out.version > 3)
        return false;
    uint64_t n_tensors = r.u64();
    uint64_t n_kv = r.u64();
    if (!r.ok)
        return false;

    out.alignment = 32;
    for (uint64_t i = 0; i < n_kv; i++) {
        std::string key = r.str();
        uint32_t vt = r.u32();
        if (!r.ok)
            return false;
        // general.alignment is uint32 key 4
        if (key == "general.alignment" && vt == 4) {
            uint32_t a = r.u32();
            out.alignment = a ? a : 32;
            continue;
        }
        if (!detail::read_value(r, vt, key, out))
            return false;
    }
    // re-read alignment if it was captured into kv_u64 (it isn't, handled above)

    // A8-06: n_tensors and per-tensor dims come straight from the file. A
    // 40-byte crafted header could request a multi-terabyte reserve (abort
    // via bad_alloc) or wrap numel to a small value so the downstream read
    // undershoots the claimed extent. Bound both.
    {
        // Each entry is at least: u64 name-len + u32 nd + u32 type + u64
        // offset (>= 24 bytes). Bytes remaining bound the honest maximum.
        const uint64_t remaining = r.size > r.pos ? (uint64_t) (r.size - r.pos) : 0;
        if (n_tensors > remaining / 24 + 1)
            return false;
    }
    out.tensors.reserve((size_t) n_tensors);
    for (uint64_t i = 0; i < n_tensors; i++) {
        Tensor t;
        t.name = r.str();
        uint32_t nd = r.u32();
        if (!r.ok)
            return false;
        if (nd > 8)
            return false;
        t.dims.resize(nd);
        t.numel = 1;
        for (uint32_t d = 0; d < nd; d++) {
            uint64_t v = r.u64();
            if (v == 0 || t.numel > UINT64_MAX / v)
                return false;  // overflow / empty dim — a short buffer would follow
            t.dims[d] = v;
            t.numel *= v;
        }
        t.type = r.u32();
        t.offset = r.u64();
        if (!r.ok)
            return false;
        out.by_name[t.name] = out.tensors.size();
        out.tensors.push_back(std::move(t));
    }
    uint64_t after = (uint64_t) r.pos;
    uint64_t al = out.alignment ? out.alignment : 32;
    out.data_start = (after + al - 1) / al * al;
    if (out.data_start > out.data_size())
        return false;
    return r.ok;
}

}  // namespace gguf

// ---- Vocab metadata capture surface (L2; wire-key strings are
// format strings and stay byte-identical) ---------------------------
enum class MetadataType : uint8_t {
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
    Bool,
    String,
    StringArray,
    U8Array,
    I8Array,
    I32Array,
    F32Array,
    F64Array,
};

struct MetadataEntry {
    MetadataType type = MetadataType::String;
    uint32_t u32 = 0;
    int32_t i32 = 0;
    uint64_t u64 = 0;
    int64_t i64 = 0;
    float f32 = 0.0f;
    double f64 = 0.0;
    bool boolean = false;
    std::string str;
    std::vector<std::string> str_array;
    std::vector<uint8_t> u8_array;
    std::vector<int8_t> i8_array;
    std::vector<int32_t> i32_array;
    std::vector<float> f32_array;
    std::vector<double> f64_array;

    static MetadataEntry make_u32(uint32_t v) {
        MetadataEntry e;
        e.type = MetadataType::U32;
        e.u32 = v;
        return e;
    }
    static MetadataEntry make_i32(int32_t v) {
        MetadataEntry e;
        e.type = MetadataType::I32;
        e.i32 = v;
        return e;
    }
    static MetadataEntry make_u64(uint64_t v) {
        MetadataEntry e;
        e.type = MetadataType::U64;
        e.u64 = v;
        return e;
    }
    static MetadataEntry make_i64(int64_t v) {
        MetadataEntry e;
        e.type = MetadataType::I64;
        e.i64 = v;
        return e;
    }
    static MetadataEntry make_f32(float v) {
        MetadataEntry e;
        e.type = MetadataType::F32;
        e.f32 = v;
        return e;
    }
    static MetadataEntry make_f64(double v) {
        MetadataEntry e;
        e.type = MetadataType::F64;
        e.f64 = v;
        return e;
    }
    static MetadataEntry make_bool(bool v) {
        MetadataEntry e;
        e.type = MetadataType::Bool;
        e.boolean = v;
        return e;
    }
    static MetadataEntry make_string(std::string v) {
        MetadataEntry e;
        e.type = MetadataType::String;
        e.str = std::move(v);
        return e;
    }
    static MetadataEntry make_string_array(std::vector<std::string> v) {
        MetadataEntry e;
        e.type = MetadataType::StringArray;
        e.str_array = std::move(v);
        return e;
    }
    static MetadataEntry make_u8_array(std::vector<uint8_t> v) {
        MetadataEntry e;
        e.type = MetadataType::U8Array;
        e.u8_array = std::move(v);
        return e;
    }
    static MetadataEntry make_i8_array(std::vector<int8_t> v) {
        MetadataEntry e;
        e.type = MetadataType::I8Array;
        e.i8_array = std::move(v);
        return e;
    }
    static MetadataEntry make_i32_array(std::vector<int32_t> v) {
        MetadataEntry e;
        e.type = MetadataType::I32Array;
        e.i32_array = std::move(v);
        return e;
    }
    static MetadataEntry make_f32_array(std::vector<float> v) {
        MetadataEntry e;
        e.type = MetadataType::F32Array;
        e.f32_array = std::move(v);
        return e;
    }
    static MetadataEntry make_f64_array(std::vector<double> v) {
        MetadataEntry e;
        e.type = MetadataType::F64Array;
        e.f64_array = std::move(v);
        return e;
    }
};

// Ordered-by-first-insertion capture of GGUF metadata key/value pairs.
// Typed getters are lenient about integer widths (an I32 entry can be
// read back as U32/I64/F32, mirroring how metadata writers vary), but
// missing keys return the caller default or an empty array.
class MetadataCapture {
public:
    bool has(const std::string & key) const { return entries_.find(key) != entries_.end(); }
    size_t size() const { return entries_.size(); }

    const MetadataEntry * find_entry(const std::string & key) const {
        auto it = entries_.find(key);
        return it == entries_.end() ? nullptr : &it->second;
    }

    void set(const std::string & key, MetadataEntry entry) {
        auto it = entries_.find(key);
        if (it == entries_.end()) {
            order_.push_back(key);
            entries_.emplace(key, std::move(entry));
        } else {
            it->second = std::move(entry);
        }
    }

    void set_string(const std::string & key, std::string v) { set(key, MetadataEntry::make_string(std::move(v))); }
    void set_bool(const std::string & key, bool v) { set(key, MetadataEntry::make_bool(v)); }
    void set_u32(const std::string & key, uint32_t v) { set(key, MetadataEntry::make_u32(v)); }
    void set_i32(const std::string & key, int32_t v) { set(key, MetadataEntry::make_i32(v)); }
    void set_i64(const std::string & key, int64_t v) { set(key, MetadataEntry::make_i64(v)); }
    void set_f32(const std::string & key, float v) { set(key, MetadataEntry::make_f32(v)); }
    void set_string_array(const std::string & key, std::vector<std::string> v) {
        set(key, MetadataEntry::make_string_array(std::move(v)));
    }
    void set_f32_array(const std::string & key, std::vector<float> v) {
        set(key, MetadataEntry::make_f32_array(std::move(v)));
    }
    void set_i32_array(const std::string & key, std::vector<int32_t> v) {
        set(key, MetadataEntry::make_i32_array(std::move(v)));
    }
    void set_u8_array(const std::string & key, std::vector<uint8_t> v) {
        set(key, MetadataEntry::make_u8_array(std::move(v)));
    }
    void set_i8_array(const std::string & key, std::vector<int8_t> v) {
        set(key, MetadataEntry::make_i8_array(std::move(v)));
    }

    std::string get_string(const std::string & key, const std::string & def = {}) const {
        const MetadataEntry * e = find_entry(key);
        return (e && e->type == MetadataType::String) ? e->str : def;
    }

    uint32_t get_u32(const std::string & key, uint32_t def = 0) const {
        const MetadataEntry * e = find_entry(key);
        if (!e)
            return def;
        switch (e->type) {
            case MetadataType::U32:
                return e->u32;
            case MetadataType::I32:
                return static_cast<uint32_t>(e->i32);
            case MetadataType::U64:
                return static_cast<uint32_t>(e->u64);
            case MetadataType::I64:
                return static_cast<uint32_t>(e->i64);
            default:
                return def;
        }
    }

    int64_t get_i64(const std::string & key, int64_t def = 0) const {
        const MetadataEntry * e = find_entry(key);
        if (!e)
            return def;
        switch (e->type) {
            case MetadataType::I64:
                return e->i64;
            case MetadataType::I32:
                return e->i32;
            case MetadataType::U64:
                return static_cast<int64_t>(e->u64);
            case MetadataType::U32:
                return e->u32;
            default:
                return def;
        }
    }

    float get_f32(const std::string & key, float def = 0.0f) const {
        const MetadataEntry * e = find_entry(key);
        if (!e)
            return def;
        switch (e->type) {
            case MetadataType::F32:
                return e->f32;
            case MetadataType::F64:
                return static_cast<float>(e->f64);
            case MetadataType::I32:
                return static_cast<float>(e->i32);
            case MetadataType::I64:
                return static_cast<float>(e->i64);
            case MetadataType::U32:
                return static_cast<float>(e->u32);
            default:
                return def;
        }
    }

    bool get_bool(const std::string & key, bool def = false) const {
        const MetadataEntry * e = find_entry(key);
        return (e && e->type == MetadataType::Bool) ? e->boolean : def;
    }

    std::vector<std::string> get_string_array(const std::string & key) const {
        const MetadataEntry * e = find_entry(key);
        return (e && e->type == MetadataType::StringArray) ? e->str_array : std::vector<std::string>{};
    }

    // Float scores may be stored as F32 or I32 arrays; both are accepted.
    std::vector<float> get_f32_array(const std::string & key) const {
        const MetadataEntry * e = find_entry(key);
        if (!e)
            return {};
        if (e->type == MetadataType::F32Array)
            return e->f32_array;
        if (e->type == MetadataType::F64Array) {
            std::vector<float> out;
            out.reserve(e->f64_array.size());
            for (double v : e->f64_array)
                out.push_back(static_cast<float>(v));
            return out;
        }
        if (e->type == MetadataType::I32Array) {
            std::vector<float> out;
            out.reserve(e->i32_array.size());
            for (int32_t v : e->i32_array)
                out.push_back(static_cast<float>(v));
            return out;
        }
        return {};
    }

    std::vector<int32_t> get_i32_array(const std::string & key) const {
        const MetadataEntry * e = find_entry(key);
        return (e && e->type == MetadataType::I32Array) ? e->i32_array : std::vector<int32_t>{};
    }

    std::vector<uint8_t> get_u8_array(const std::string & key) const {
        const MetadataEntry * e = find_entry(key);
        if (!e)
            return {};
        if (e->type == MetadataType::U8Array)
            return e->u8_array;
        if (e->type == MetadataType::I8Array) {
            std::vector<uint8_t> out;
            out.reserve(e->i8_array.size());
            for (int8_t v : e->i8_array)
                out.push_back(static_cast<uint8_t>(v));
            return out;
        }
        return {};
    }

    std::vector<int8_t> get_i8_array(const std::string & key) const {
        const MetadataEntry * e = find_entry(key);
        if (!e)
            return {};
        if (e->type == MetadataType::I8Array)
            return e->i8_array;
        if (e->type == MetadataType::U8Array) {
            std::vector<int8_t> out;
            out.reserve(e->u8_array.size());
            for (uint8_t v : e->u8_array)
                out.push_back(static_cast<int8_t>(v));
            return out;
        }
        return {};
    }

    const std::vector<std::string> & keys() const { return order_; }

private:
    std::unordered_map<std::string, MetadataEntry> entries_;
    std::vector<std::string> order_;
};

// Exact on-disk metadata key names consumed by the Vocab DTO.
// (FORMAT strings; see the exemption note at the top of this file.)
namespace gguf_keys {
inline constexpr const char * kVocabSize = "vocab_size";
inline constexpr const char * kTokenizerModel = "tokenizer.ggml.model";
inline constexpr const char * kTokenizerPre = "tokenizer.ggml.pre";
inline constexpr const char * kTokenizerTokens = "tokenizer.ggml.tokens";
inline constexpr const char * kTokenizerTokenType = "tokenizer.ggml.token_type";
inline constexpr const char * kTokenizerTokenTypeCount = "tokenizer.ggml.token_type_count";
inline constexpr const char * kTokenizerScores = "tokenizer.ggml.scores";
inline constexpr const char * kTokenizerMerges = "tokenizer.ggml.merges";
inline constexpr const char * kTokenizerBosId = "tokenizer.ggml.bos_token_id";
inline constexpr const char * kTokenizerEosId = "tokenizer.ggml.eos_token_id";
inline constexpr const char * kTokenizerEotId = "tokenizer.ggml.eot_token_id";
inline constexpr const char * kTokenizerEomId = "tokenizer.ggml.eom_token_id";
inline constexpr const char * kTokenizerUnkId = "tokenizer.ggml.unknown_token_id";
inline constexpr const char * kTokenizerSepId = "tokenizer.ggml.seperator_token_id";
inline constexpr const char * kTokenizerPadId = "tokenizer.ggml.padding_token_id";
inline constexpr const char * kTokenizerClsId = "tokenizer.ggml.cls_token_id";
inline constexpr const char * kTokenizerMaskId = "tokenizer.ggml.mask_token_id";
inline constexpr const char * kTokenizerAddBos = "tokenizer.ggml.add_bos_token";
inline constexpr const char * kTokenizerAddEos = "tokenizer.ggml.add_eos_token";
inline constexpr const char * kTokenizerAddSep = "tokenizer.ggml.add_sep_token";
inline constexpr const char * kTokenizerDnaAutoTags = "tokenizer.ggml.dna_auto_tags";
inline constexpr const char * kTokenizerAddSpacePrefix = "tokenizer.ggml.add_space_prefix";
inline constexpr const char * kTokenizerRemoveExtraWhitespaces = "tokenizer.ggml.remove_extra_whitespaces";
inline constexpr const char * kTokenizerCleanSpaces = "tokenizer.ggml.clean_spaces";
inline constexpr const char * kTokenizerPrecompiledCharsmap = "tokenizer.ggml.precompiled_charsmap";
inline constexpr const char * kTokenizerNormalizerNfc = "tokenizer.ggml.normalizer.nfc";
inline constexpr const char * kTokenizerNormalizerLowercase = "tokenizer.ggml.normalizer.lowercase";
inline constexpr const char * kTokenizerNormalizerStripAccents = "tokenizer.ggml.normalizer.strip_accents";
inline constexpr const char * kTokenizerMetaspacePrependScheme = "tokenizer.ggml.metaspace.prepend_scheme";
inline constexpr const char * kTokenizerFimPreId = "tokenizer.ggml.fim_pre_token_id";
inline constexpr const char * kTokenizerFimSufId = "tokenizer.ggml.fim_suf_token_id";
inline constexpr const char * kTokenizerFimMidId = "tokenizer.ggml.fim_mid_token_id";
inline constexpr const char * kTokenizerFimPadId = "tokenizer.ggml.fim_pad_token_id";
inline constexpr const char * kTokenizerFimRepId = "tokenizer.ggml.fim_rep_token_id";
inline constexpr const char * kTokenizerFimSepId = "tokenizer.ggml.fim_sep_token_id";
inline constexpr const char * kTokenizerSuppressTokens = "tokenizer.ggml.suppress_tokens";
inline constexpr const char * kTokenizerPrefixId = "tokenizer.ggml.prefix_token_id";
inline constexpr const char * kTokenizerSuffixId = "tokenizer.ggml.suffix_token_id";
inline constexpr const char * kTokenizerMiddleId = "tokenizer.ggml.middle_token_id";
}  // namespace gguf_keys

}  // namespace quant
