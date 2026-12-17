// ============================================================================
// test_bonsai_175_quality.cpp — measured quality of the exact-1.75 BPW
// formats on REAL Ternary-Bonsai-2.5-27B weights (subset) + synthetic check.
//
// What this proves (and does not):
//   * Roundtrip reconstruction error (PSNR dB / NMSE% / quality% =
//     100 - NMSE%) of Q_1_K_H, Q_G_1_K_H, Q_MX_1_K_H, Q_G_MX_1_K_H on
//     dequantized Bonsai GGUF weights (Q2_0 tensors, first/mid/last layers,
//     capped elements per tensor). This is the number to quote for an HF
//     upload; synthetic-only numbers are in test_wire_budgets.cpp.
//   * The same four formats on a deterministic Gaussian corpus, as a
//     harness cross-check against the registered PSNR floors there.
//   * NOT a model-quality (PPL) claim: weight reconstruction NMSE is not
//     perplexity, and the Hadamard-fold basis is measured as stored
//     (un-rotation happens in the convert pipeline, not here).
//
// Honest skip: if no Bonsai GGUF is found, the real-weight section prints
// SKIP and only the synthetic cross-check runs. Set BONSAI_TEST_MODEL to
// point at the file explicitly. No training, no inference claim.
// ============================================================================

#include "quant/block_codec.h"
#include "quant/types.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

// The four exact-1.75 BPW formats, plus Q_G_MX_1_K_M (1.50 BPW) for context.
const char * kFormats[] = { "Q_1_K_H", "Q_G_1_K_H", "Q_MX_1_K_H", "Q_G_MX_1_K_H", "Q_G_MX_1_K_M" };
constexpr int64_t kMaxElemsPerTensor = 1 << 20;
constexpr size_t kMaxTensors = 48;

float half_to_float(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    float v;
    if (exp == 0) {
        v = std::ldexp(static_cast<float>(mant), -24); // subnormal / zero
    } else if (exp == 31) {
        v = mant != 0 ? std::nanf("") : std::numeric_limits<float>::infinity();
    } else {
        v = std::ldexp(1.0f + static_cast<float>(mant) / 1024.0f, static_cast<int>(exp) - 15);
    }
    return sign ? -v : v;
}

struct gguf_tensor_info {
    std::string name;
    uint32_t type = 0;
    uint64_t offset = 0;
    int64_t numel = 0;
};

bool read_u64(std::ifstream & in, uint64_t & v) {
    return static_cast<bool>(in.read(reinterpret_cast<char *>(&v), sizeof(v)));
}
bool read_u32(std::ifstream & in, uint32_t & v) {
    return static_cast<bool>(in.read(reinterpret_cast<char *>(&v), sizeof(v)));
}
bool read_str(std::ifstream & in, std::string & out) {
    uint64_t len = 0;
    if (!read_u64(in, len)) {
        return false;
    }
    out.assign(static_cast<size_t>(len), '\0');
    return len == 0 || static_cast<bool>(in.read(out.data(), static_cast<std::streamsize>(len)));
}

bool skip_value(std::ifstream & in, uint32_t type);

bool skip_array(std::ifstream & in, uint32_t elem_type, uint64_t count) {
    if (elem_type == 8) { // string
        std::string s;
        for (uint64_t i = 0; i < count; ++i) {
            if (!read_str(in, s)) {
                return false;
            }
        }
        return true;
    }
    size_t elem_size = 0;
    switch (elem_type) {
        case 0: case 1: case 7: elem_size = 1; break;
        case 2: case 3: elem_size = 2; break;
        case 4: case 5: case 6: elem_size = 4; break;
        case 10: case 11: case 12: elem_size = 8; break;
        default: return false;
    }
    in.seekg(static_cast<std::streamoff>(count * elem_size), std::ios::cur);
    return static_cast<bool>(in);
}

bool skip_value(std::ifstream & in, uint32_t type) {
    switch (type) {
        case 0: case 1: case 7: in.seekg(1, std::ios::cur); break;
        case 2: case 3: in.seekg(2, std::ios::cur); break;
        case 4: case 5: case 6: in.seekg(4, std::ios::cur); break;
        case 10: case 11: case 12: in.seekg(8, std::ios::cur); break;
        case 8: { std::string s; return read_str(in, s); }
        case 9: {
            uint32_t et = 0;
            uint64_t n = 0;
            return read_u32(in, et) && read_u64(in, n) && skip_array(in, et, n);
        }
        default: return false;
    }
    return static_cast<bool>(in);
}

// Minimal GGUF reader: tensor infos + alignment only. Returns false on any
// parse problem (caller reports FAIL, never guesses).
bool gguf_list_tensors(const std::string & path, std::vector<gguf_tensor_info> & tensors, uint64_t & data_start) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    uint32_t magic = 0, version = 0;
    if (!read_u32(in, magic) || !read_u32(in, version) || magic != 0x46554747u /*"GGUF"*/) {
        return false;
    }
    uint64_t n_tensors = 0, n_kv = 0;
    if (version >= 3) {
        if (!read_u64(in, n_tensors) || !read_u64(in, n_kv)) {
            return false;
        }
    } else {
        uint32_t t32 = 0, kv32 = 0;
        if (!read_u32(in, t32) || !read_u32(in, kv32)) {
            return false;
        }
        n_tensors = t32;
        n_kv = kv32;
    }
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t type = 0;
        if (!read_str(in, key) || !read_u32(in, type)) {
            return false;
        }
        if (key == "general.alignment" && type == 4) {
            uint32_t v = 0;
            if (!read_u32(in, v)) {
                return false;
            }
            alignment = v;
        } else if (!skip_value(in, type)) {
            return false;
        }
    }
    tensors.clear();
    for (uint64_t i = 0; i < n_tensors; ++i) {
        gguf_tensor_info t;
        uint32_t n_dims = 0;
        if (!read_str(in, t.name) || !read_u32(in, n_dims)) {
            return false;
        }
        t.numel = 1;
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim = 0;
            if (!read_u64(in, dim)) {
                return false;
            }
            t.numel *= static_cast<int64_t>(dim);
        }
        if (!read_u32(in, t.type) || !read_u64(in, t.offset)) {
            return false;
        }
        tensors.push_back(std::move(t));
    }
    const uint64_t pos = static_cast<uint64_t>(in.tellg());
    data_start = (pos + alignment - 1) / alignment * alignment;
    return true;
}

// Dequantize the first `max_elems` elements of a Q2_0 (type 42) tensor:
// block = 64 elems / 18 bytes (fp16 scale + 16 packed bytes), y=(code-1)*d.
bool gguf_read_q2_0_prefix(const std::string & path, uint64_t data_start, const gguf_tensor_info & t,
                           int64_t max_elems, std::vector<float> & out) {
    constexpr uint32_t kQ2_0 = 42;
    if (t.type != kQ2_0) {
        return false;
    }
    const int64_t n = std::min<int64_t>(t.numel, max_elems);
    const int64_t n_blocks = (n + 63) / 64;
    std::vector<uint8_t> raw(static_cast<size_t>(n_blocks) * 18);
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    in.seekg(static_cast<std::streamoff>(data_start + t.offset));
    if (!in.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(raw.size()))) {
        return false;
    }
    out.assign(static_cast<size_t>(n), 0.0f);
    for (int64_t i = 0; i < n; ++i) {
        const uint8_t * blk = raw.data() + (i / 64) * 18;
        uint16_t h = static_cast<uint16_t>(blk[0] | (blk[1] << 8));
        const float d = half_to_float(h);
        const int j = static_cast<int>(i % 64);
        const uint8_t byte = blk[2 + (j / 4)];
        const int code = (byte >> ((j % 4) * 2)) & 3;
        out[static_cast<size_t>(i)] = static_cast<float>(code - 1) * d;
    }
    return true;
}

struct accum {
    double sig = 0.0;
    double se = 0.0;
    long blocks_ok = 0;
    long blocks_fail = 0;
};

void measure_roundtrip(quant::Format fmt, const std::vector<float> & w, accum & acc) {
    constexpr int kBlock = 256;
    const size_t n_full = (w.size() / kBlock) * kBlock;
    std::vector<uint8_t> idx, cb;
    std::vector<float> out(kBlock);
    for (size_t base = 0; base < n_full; base += kBlock) {
        if (!quant::quantize_block_all(fmt, w.data() + base, kBlock, idx, cb)) {
            ++acc.blocks_fail;
            continue;
        }
        quant::dequantize_block_all(fmt, idx.data(), idx.size(), cb.data(), cb.size(), kBlock, out.data());
        ++acc.blocks_ok;
        for (int i = 0; i < kBlock; ++i) {
            const double r = w[base + static_cast<size_t>(i)];
            const double d = r - out[static_cast<size_t>(i)];
            acc.sig += r * r;
            acc.se += d * d;
        }
    }
}

void print_row(const char * fmt_name, const accum & acc) {
    if (acc.blocks_ok == 0 || acc.sig <= 0.0) {
        std::printf("  %-14s  FAILED (ok=%ld fail=%ld)\n", fmt_name, acc.blocks_ok, acc.blocks_fail);
        return;
    }
    const double psnr = 10.0 * std::log10(acc.sig / acc.se);
    const double nmse_pct = 100.0 * acc.se / acc.sig;
    std::printf("  %-14s  PSNR %7.2f dB   NMSE %6.3f%%   quality %6.2f%%   (blocks ok=%ld fail=%ld)\n",
                fmt_name, psnr, nmse_pct, 100.0 - nmse_pct, acc.blocks_ok, acc.blocks_fail);
}

bool find_format_by_name(const char * name, quant::Format & out) {
    for (int id = 0; id < quant::FORMAT_ID_SLOTS; ++id) {
        const quant::Format f = static_cast<quant::Format>(id);
        if (quant::format_is_valid(f) && std::strcmp(quant::format_name(f), name) == 0) {
            out = f;
            return true;
        }
    }
    return false;
}

std::string find_bonsai() {
    if (const char * env = std::getenv("BONSAI_TEST_MODEL")) {
        std::ifstream f(env, std::ios::binary);
        if (f) {
            return env;
        }
    }
    const char * cands[] = {
        "models/Bonsai-2.5-27B.gguf",
        "models/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf",
        "../models/Bonsai-2.5-27B.gguf",
        "../models/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf",
        "transformers/models/Bonsai-2.5-27B.gguf",
        "../../transformers/models/Bonsai-2.5-27B.gguf",
    };
    for (const char * c : cands) {
        std::ifstream f(c, std::ios::binary);
        if (f) {
            return c;
        }
    }
    return "";
}

bool wanted_tensor(const std::string & name) {
    return name.rfind("blk.0.", 0) == 0 || name.rfind("blk.1.", 0) == 0 || name.rfind("blk.32.", 0) == 0 ||
           name.rfind("blk.63.", 0) == 0 || name == "token_embd.weight";
}

} // namespace

int main() {
    int failures = 0;

    std::printf("=== exact-1.75 BPW formats: synthetic Gaussian cross-check (n=256 blocks) ===\n");
    {
        std::mt19937 rng(0x175175u);
        std::normal_distribution<float> gauss(0.0f, 1.0f);
        constexpr size_t kSynthElems = 256 * 2000;
        std::vector<float> w(kSynthElems);
        for (float & v : w) {
            v = gauss(rng);
        }
        for (const char * fname : kFormats) {
            quant::Format fmt;
            if (!find_format_by_name(fname, fmt)) {
                std::printf("  %-14s  UNKNOWN FORMAT NAME\n", fname);
                ++failures;
                continue;
            }
            accum acc;
            measure_roundtrip(fmt, w, acc);
            print_row(fname, acc);
            if (acc.blocks_ok == 0) {
                ++failures;
            }
        }
    }

    const std::string path = find_bonsai();
    if (path.empty()) {
        std::printf("SKIP real-Bonsai section: no Bonsai GGUF found (set BONSAI_TEST_MODEL)\n");
        std::printf("%s\n", failures == 0 ? "PASS (synthetic only)" : "FAIL");
        return failures == 0 ? 0 : 1;
    }
    std::printf("=== exact-1.75 BPW formats on REAL Bonsai weights: %s ===\n", path.c_str());

    std::vector<gguf_tensor_info> tensors;
    uint64_t data_start = 0;
    if (!gguf_list_tensors(path, tensors, data_start)) {
        std::printf("FAIL: could not parse GGUF tensor infos from %s\n", path.c_str());
        return 1;
    }
    std::vector<accum> accs(std::size(kFormats));
    size_t used_tensors = 0;
    int64_t total_elems = 0;
    for (const gguf_tensor_info & t : tensors) {
        if (used_tensors >= kMaxTensors || !wanted_tensor(t.name) || t.type != 42 /* Q2_0 */) {
            continue;
        }
        std::vector<float> w;
        if (!gguf_read_q2_0_prefix(path, data_start, t, kMaxElemsPerTensor, w)) {
            std::printf("FAIL: could not read tensor %s\n", t.name.c_str());
            ++failures;
            continue;
        }
        ++used_tensors;
        total_elems += static_cast<int64_t>(w.size());
        for (int f = 0; f < static_cast<int>(std::size(kFormats)); ++f) {
            quant::Format fmt;
            if (!find_format_by_name(kFormats[f], fmt)) {
                ++failures;
                continue;
            }
            measure_roundtrip(fmt, w, accs[static_cast<size_t>(f)]);
        }
    }
    std::printf("measured subset: %zu Q2_0 tensors (blk.0/1/32/63 + embed), %lld elements cap %lld/tensor\n",
                used_tensors, static_cast<long long>(total_elems), static_cast<long long>(kMaxElemsPerTensor));
    if (used_tensors == 0) {
        std::printf("FAIL: no matching Q2_0 tensors measured\n");
        return 1;
    }
    for (int f = 0; f < static_cast<int>(std::size(kFormats)); ++f) {
        print_row(kFormats[f], accs[static_cast<size_t>(f)]);
        if (accs[static_cast<size_t>(f)].blocks_ok == 0) {
            ++failures;
        }
    }
    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
