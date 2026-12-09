/*
 * Native .quant (QUA1) mmproj manifest, carried in the QuantHeader config blob.
 *
 * A .quant tensor table stores names + blocks only (flat, no shapes, no KV),
 * which is not enough for the GGUF-shaped loader (clip.* hparams + shaped
 * tensors). This manifest bridges that gap without touching the QUA1 wire
 * format: config blob = magic "MTMDQ1\0\0" + KV entries (gguf_type-tagged,
 * replayed into a synthesized gguf_context) + tensor entries (name, dims,
 * quant_tensor_type). Tensor payloads stay in the regular QUA1 block table
 * under the same GGUF tensor names; the loader dequantizes via QuantReader.
 *
 * All integers little-endian. Parsing is bounds-checked; malformed input
 * fails closed (false + err), never reads out of bounds.
 */
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace fusion_mtmd_quant_manifest {

struct KvEntry {
    std::string key;
    uint8_t     type = 0; // gguf_type (see quant_gguf.h enum gguf_type)
    std::vector<uint8_t> bytes; // scalar payload, or u64 count + elements for arrays
};

struct TensorEntry {
    std::string name;
    uint32_t    type = 0; // quant_tensor_type
    int64_t     ne[4] = {1, 1, 1, 1};
    int         ndims = 1;
};

struct Manifest {
    std::vector<KvEntry>    kvs;
    std::vector<TensorEntry> tensors;
};

inline void put_u16(std::vector<uint8_t> & o, uint16_t v) {
    o.push_back((uint8_t) (v & 0xff));
    o.push_back((uint8_t) ((v >> 8) & 0xff));
}
inline void put_u32(std::vector<uint8_t> & o, uint32_t v) {
    for (int i = 0; i < 4; i++) {
        o.push_back((uint8_t) ((v >> (8 * i)) & 0xff));
    }
}
inline void put_u64(std::vector<uint8_t> & o, uint64_t v) {
    for (int i = 0; i < 8; i++) {
        o.push_back((uint8_t) ((v >> (8 * i)) & 0xff));
    }
}
inline void put_str(std::vector<uint8_t> & o, const std::string & s) {
    put_u32(o, (uint32_t) s.size());
    o.insert(o.end(), s.begin(), s.end());
}

inline std::vector<uint8_t> serialize(const Manifest & m) {
    std::vector<uint8_t> o;
    const char magic[8] = {'M', 'T', 'M', 'D', 'Q', '1', '\0', '\0'};
    o.insert(o.end(), magic, magic + 8);
    put_u32(o, (uint32_t) m.kvs.size());
    for (const auto & kv : m.kvs) {
        put_u16(o, (uint16_t) kv.key.size());
        o.insert(o.end(), kv.key.begin(), kv.key.end());
        o.push_back(kv.type);
        put_u32(o, (uint32_t) kv.bytes.size());
        o.insert(o.end(), kv.bytes.begin(), kv.bytes.end());
    }
    put_u32(o, (uint32_t) m.tensors.size());
    for (const auto & t : m.tensors) {
        put_u16(o, (uint16_t) t.name.size());
        o.insert(o.end(), t.name.begin(), t.name.end());
        put_u32(o, t.type);
        o.push_back((uint8_t) t.ndims);
        for (int i = 0; i < 4; i++) {
            put_u64(o, (uint64_t) t.ne[i]);
        }
    }
    return o;
}

struct Reader {
    const uint8_t * p;
    const uint8_t * end;
    bool ok = true;
    uint16_t u16() {
        if (end - p < 2) { ok = false; return 0; }
        uint16_t v;
        std::memcpy(&v, p, 2);
        p += 2;
        return v;
    }
    uint32_t u32() {
        if (end - p < 4) { ok = false; return 0; }
        uint32_t v;
        std::memcpy(&v, p, 4);
        p += 4;
        return v;
    }
    uint64_t u64() {
        if (end - p < 8) { ok = false; return 0; }
        uint64_t v;
        std::memcpy(&v, p, 8);
        p += 8;
        return v;
    }
    uint8_t u8() {
        if (end - p < 1) { ok = false; return 0; }
        return *p++;
    }
    std::string str16() {
        const uint16_t n = u16();
        if (!ok || end - p < n) { ok = false; return {}; }
        std::string s((const char *) p, n);
        p += n;
        return s;
    }
    std::string str32() {
        const uint32_t n = u32();
        if (!ok || (uint64_t) (end - p) < n) { ok = false; return {}; }
        std::string s((const char *) p, n);
        p += n;
        return s;
    }
    std::vector<uint8_t> bytes32() {
        const uint32_t n = u32();
        if (!ok || (uint64_t) (end - p) < n) { ok = false; return {}; }
        std::vector<uint8_t> b(p, p + n);
        p += n;
        return b;
    }
};

inline bool parse(const std::vector<uint8_t> & blob, Manifest & out, std::string & err) {
    out = {};
    if (blob.size() < 8 || std::memcmp(blob.data(), "MTMDQ1\0\0", 8) != 0) {
        err = "missing MTMDQ1 manifest magic in .quant config blob";
        return false;
    }
    Reader r{blob.data() + 8, blob.data() + blob.size()};
    const uint32_t nkv = r.u32();
    for (uint32_t i = 0; r.ok && i < nkv; i++) {
        KvEntry kv;
        kv.key  = r.str16();
        kv.type = r.u8();
        kv.bytes = r.bytes32();
        if (kv.type >= 13) {
            err = "manifest KV '" + kv.key + "' has invalid gguf_type";
            return false;
        }
        out.kvs.push_back(std::move(kv));
    }
    const uint32_t nt = r.u32();
    for (uint32_t i = 0; r.ok && i < nt; i++) {
        TensorEntry t;
        t.name  = r.str16();
        t.type  = r.u32();
        t.ndims = r.u8();
        for (int d = 0; d < 4; d++) {
            t.ne[d] = (int64_t) r.u64();
        }
        if (t.ndims < 1 || t.ndims > 4) {
            err = "manifest tensor '" + t.name + "' has invalid ndims";
            return false;
        }
        out.tensors.push_back(std::move(t));
    }
    if (!r.ok) {
        err = "truncated MTMDQ1 manifest in .quant config blob";
        return false;
    }
    return true;
}

} // namespace fusion_mtmd_quant_manifest
