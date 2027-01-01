// quant_to_safetensors.cpp — .quant -> .safetensors converter (FP32).
//
// Reads a .quant file (QUA1) with QuantReader, reconstructs each named tensor
// as flat FP32 via dequantize_block_all, and writes a safetensors file
// (dtype F32).
//
// HONEST LIMITS:
//   * `.quant` does NOT store original tensor shape; output is FLAT [numel].
//   * LOSSY: `.quant` is quantized; output is dequantized FP32, NOT a bit-exact
//     recovery of original weights. Conversion cannot restore lost precision.
//   * Tensor name escaping is minimal; names with weird bytes may need care.
//   * Blocking/fail-closed `.quant` reading inherits QuantReader hardening.
//
// Usage: quant_to_safetensors <input.quant> <output.safetensors>
#include "quant/quant_format.h"
#include "quant/safe_load.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

bool quant_to_safetensors(const std::string & in, const std::string & out) {
    quant::QuantReader r(in);
    std::vector<std::string> names = r.tensor_names();
    std::string json = "{";
    std::vector<std::vector<float>> blobs;
    size_t off = 0;
    for (size_t i = 0; i < names.size(); ++i) {
        quant::Tensor t = r.read_tensor(names[i]);
        size_t n = (size_t) (t.numel() > 0 ? t.numel() : 0);
        std::vector<float> f(n, 0.0f);
        if (t.data() && n)
            std::memcpy(f.data(), t.data(), n * sizeof(float));
        size_t bytes = n * 4, a = off;
        off += bytes;
        std::string esc;
        for (char c : names[i]) {
            if (c == '"' || c == '\\')
                esc.push_back('\\');
            esc.push_back(c);
        }
        if (i)
            json += ",";
        json += "\"" + esc + "\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(n) + "],\"data_offsets\":[" +
                std::to_string(a) + "," + std::to_string(off) + "]}";
        blobs.push_back(std::move(f));
    }
    json += "}";
    std::ofstream o(out, std::ios::binary);
    uint64_t hlen = json.size();
    o.write((const char *) &hlen, 8);
    o.write(json.data(), (std::streamsize) json.size());
    for (auto & b : blobs)
        if (!b.empty())
            o.write((const char *) b.data(), (std::streamsize)(b.size() * 4));
    return (bool) o;
}

}  // namespace

int main(int argc, char ** argv) {
    quant::safe_load::harden_process_search_path();
    if (argc != 3) {
        std::fprintf(stderr, "usage: quant_to_safetensors <input.quant> <output.safetensors>\n");
        return 2;
    }
    if (!quant_to_safetensors(argv[1], argv[2])) {
        std::fprintf(stderr, "conversion failed\n");
        return 1;
    }
    return 0;
}
