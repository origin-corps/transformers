// quant_to_gguf.cpp — .quant -> .gguf converter (FP32, GGUF v2).
//
// Reads a .quant file (QUA1) with QuantReader, reconstructs each named tensor
// as flat FP32 via dequantize_block_all, and writes a minimal GGUF v2 file
// (no KV metadata, F32 tensors, 1-D shapes, 32-byte alignment).
//
// HONEST LIMITS:
//   * `.quant` does NOT store original tensor shape; output is FLAT [numel].
//   * LOSSY: output is dequantized FP32, NOT a bit-exact recovery.
//   * Minimal GGUF writer (v2, F32); model-specific GGUF metadata is NOT
//     synthesized; downstream may need it added. GGUF dim order not recovered.
//
// Usage: quant_to_gguf <input.quant> <output.gguf>
#include "quant/quant_format.h"
#include "quant/safe_load.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

void put_u32(std::ofstream & o, uint32_t v) {
    o.write((const char *) &v, 4);
}
void put_u64(std::ofstream & o, uint64_t v) {
    o.write((const char *) &v, 8);
}

bool quant_to_gguf(const std::string & in, const std::string & out) {
    quant::QuantReader r(in);
    std::vector<std::string> names = r.tensor_names();
    struct Rec {
        std::string name;
        std::vector<float> data;
    };
    std::vector<Rec> recs;
    for (auto & nm : names) {
        quant::Tensor t = r.read_tensor(nm);
        size_t n = (size_t) (t.numel() > 0 ? t.numel() : 0);
        Rec rec;
        rec.name = nm;
        rec.data.assign(n, 0.0f);
        if (t.data() && n)
            std::memcpy(rec.data.data(), t.data(), n * 4);
        recs.push_back(std::move(rec));
    }
    std::ofstream o(out, std::ios::binary);
    o.write("GGUF", 4);
    put_u32(o, 2);
    put_u64(o, recs.size());
    put_u64(o, 0);  // v2, no KV
    size_t align = 32, info_size = 0;
    for (auto & r2 : recs)
        info_size += 8 + r2.name.size() + 4 + 8 + 4 + 8;
    size_t data_start = 4 + 4 + 8 + 8 + info_size;
    size_t pad = (align - (data_start % align)) % align;
    data_start += pad;
    size_t off = 0;
    for (auto & r2 : recs) {
        put_u64(o, r2.name.size());
        o.write(r2.name.data(), (std::streamsize) r2.name.size());
        put_u32(o, 1);
        put_u64(o, r2.data.size());
        put_u32(o, 0);
        put_u64(o, off);  // 1-D, F32=0
        size_t bytes = r2.data.size() * 4;
        off += bytes + (align - (bytes % align)) % align;
    }
    for (size_t k = 0; k < pad; ++k)
        o.put(0);
    for (size_t i = 0; i < recs.size(); ++i) {
        if (!recs[i].data.empty())
            o.write((const char *) recs[i].data.data(), (std::streamsize)(recs[i].data.size() * 4));
        size_t bytes = recs[i].data.size() * 4;
        for (size_t k = 0; k < (align - (bytes % align)) % align; ++k)
            o.put(0);
    }
    return (bool) o;
}

}  // namespace

int main(int argc, char ** argv) {
    quant::safe_load::harden_process_search_path();
    if (argc != 3) {
        std::fprintf(stderr, "usage: quant_to_gguf <input.quant> <output.gguf>\n");
        return 2;
    }
    if (!quant_to_gguf(argv[1], argv[2])) {
        std::fprintf(stderr, "conversion failed\n");
        return 1;
    }
    return 0;
}
