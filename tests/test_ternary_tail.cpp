// test_ternary_tail.cpp — L2c: the Q_1_K_M pure-ternary tail contract (D-02).
//
// Q_1_K_M is the only home of ternary in the codec: EXACT 1.50 BPW, no
// inflation, at every block size n — not just the n=256 bench block.
//
// Wire (see block_codec.cpp, "Q_1_K_M — pure ternary codec at EXACT 1.50 BPW"):
//
//   [ FP16 scale (16 bits) ][ base-3 trit stream ][ zero padding ]
//
//   target_bits = ceil(1.5 * n)          <- the NAME's BPW, always exactly
//   budget      = target_bits - 16
//   k           = floor(budget / log2 3)  trits actually stored
//   z           = n - k                   implicit-zero slot positions
//
// The slots come from the same deterministic evenly-spread scheme as Q_1:
// position i is a slot iff floor((i+1)z/n) != floor(i*z/n). At n=256 that is
// k=232 trits + 24 slots: 16 + 368 + 24 implicit bits = 384 = 1.5*256 exactly.
//
// What this test pins, and why each check is load-bearing:
//   1. n = 1..512 store exactly ceil(1.5n/8) bytes. The tier's whole reason
//      for existing is byte-exact 1.50 BPW; a single byte of slack would make
//      the encoded BPW a lie on tails, which is where tiers are actually
//      used (attention biases, layer norms).
//   2. Below n=12 there is no room for a 16-bit scale plus a trit, so the
//      encoder falls back to the Q_1 binary layout, zero-padded to the SAME
//      target size. The bytes are checked to be a prefix-identical copy of
//      Q_1's payload, and the decode to be the ±1 binary result — not a
//      half-initialised ternary stream.
//   3. From n=12 up, the decode is genuinely ternary: values are exactly
//      { -s, 0, +s }, zeros sit exactly on the slot formula's positions,
//      and a block whose weights are all +-A decodes bit-exactly to the
//      input on non-slots and 0 on slots. That last check is what proves
//      the base-3 big-integer packing is correct in both directions: a
//      2-bit-per-trit stream or an off-by-one trit order would corrupt
//      some sign in a 232-trit block, and cannot fit in the byte budget
//      anyway (232 trits * 2 bits = 464 > 368 available bits).
//   4. The FP16 scale is read from the wire, not assumed: amplitudes 1.0 and
//      0.5 decode to exactly those values.
//   5. Truncated payloads never crash and never emit non-finite values. The
//      codec's container can hand the decoder a short buffer; the documented
//      contract is "reads past the payload return 0".

#include "quant/types.h"
#include "quant/block_codec.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

[[noreturn]] void die(const std::string& msg) {
    std::fprintf(stderr, "TERNARY-TAIL FAIL: %s\n", msg.c_str());
    std::fflush(stderr);
    std::exit(1);
}

void require(bool cond, const std::string& msg) {
    if (!cond) die(msg);
}

std::string num(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

// Verbatim copy of the codec's deterministic slot scheme (block_codec.cpp
// is_slot). Duplicated on purpose: this test PINS the wire layout, so it must
// fail if the scheme ever changes, not silently follow it.
bool ref_is_slot(int i, int n, int z) {
    if (z <= 0 || n <= 0) return false;
    return ((int64_t)(i + 1) * z) / n != ((int64_t)i * z) / n;
}

// Same constants and formula as q1_ternary_trit_count / tri_log2_3.
// log2(3) rounded up at the 16th decimal, conservative by construction.
constexpr double kTriLog2_3 = 1.5849625007211562;

int ref_trit_count(int n, long long budget_bits) {
    if (n <= 0 || budget_bits <= 0) return 0;
    long long k = (long long)((double)budget_bits / kTriLog2_3);
    if (k > n) k = n;
    if (k < 0) k = 0;
    return (int)k;
}

struct Wire {
    std::vector<uint8_t> idx;
    std::vector<uint8_t> cb;
    std::vector<float> out;
};

Wire roundtrip(quant::Format f, const float* w, int n) {
    Wire r;
    require(quant::quantize_block_all(f, w, n, r.idx, r.cb), "quantize failed");
    r.out.assign((size_t)n, 0.0f);
    quant::dequantize_block_all(f, r.idx.data(), r.idx.size(), r.cb.data(),
                                r.cb.size(), (uint32_t)n, r.out.data());
    return r;
}

size_t ternary_bytes(int n) {
    const long long bits = (long long)std::ceil(1.5 * (double)n);
    return (size_t)((bits + 7) / 8);
}

void require_finite(const std::vector<float>& v, const std::string& tag) {
    for (size_t i = 0; i < v.size(); ++i) {
        if (!std::isfinite(v[i])) {
            die(tag + ": non-finite output at " + std::to_string(i) +
                " = " + num(v[i]));
        }
    }
}

} // namespace

int main() {
    std::printf("=========================================\n");
    std::printf("  TERNARY TAIL (L2c) - Q_1_K_M at 1.50 BPW\n");
    std::printf("=========================================\n");

    require(quant::format_bpw(quant::Format::Q_1_K_M) == 1.5f,
            "Q_1_K_M BPW claim is not exactly 1.5");

    // ---- 1. byte exactness for every tail size n = 1..512 -------------------
    {
        std::mt19937 rng(1234);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for (int n = 1; n <= 512; ++n) {
            std::vector<float> w((size_t)n);
            for (auto& v : w) v = u(rng);
            const Wire r = roundtrip(quant::Format::Q_1_K_M, w.data(), n);
            const size_t want = ternary_bytes(n);
            if (r.idx.size() != want) {
                die("n=" + std::to_string(n) + ": stored " +
                    std::to_string(r.idx.size()) + " bytes, claimed 1.5 BPW needs " +
                    std::to_string(want));
            }
            require(r.cb.empty(), "Q_1_K_M must not use a codebook (n=" +
                                  std::to_string(n) + ")");
            require_finite(r.out, "n=" + std::to_string(n));
        }
        std::printf("byte exact: n=1..512 store exactly ceil(1.5n/8) bytes\n");
    }

    // ---- 2. fallback below n=12 is the Q_1 binary payload, zero-padded ------
    {
        std::mt19937 rng(99);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for (int n = 1; n <= 11; ++n) {
            std::vector<float> w((size_t)n);
            for (auto& v : w) v = (u(rng) >= 0.0f) ? 1.0f : -1.0f;

            std::vector<uint8_t> q1_idx, q1_cb;
            require(quant::quantize_block_all(quant::Format::Q_1, w.data(), n,
                                              q1_idx, q1_cb),
                    "Q_1 quantize failed");
            const Wire r = roundtrip(quant::Format::Q_1_K_M, w.data(), n);

            require(r.idx.size() == ternary_bytes(n),
                    "n=" + std::to_string(n) + ": fallback must still hit the 1.5 BPW wire");
            require(q1_idx.size() <= r.idx.size(),
                    "n=" + std::to_string(n) + ": fallback shrank the payload");
            require(std::memcmp(r.idx.data(), q1_idx.data(), q1_idx.size()) == 0,
                    "n=" + std::to_string(n) +
                    ": ternary fallback is not a prefix-identical Q_1 payload");
            for (size_t i = q1_idx.size(); i < r.idx.size(); ++i) {
                require(r.idx[i] == 0,
                        "n=" + std::to_string(n) + ": fallback padding is not zero");
            }
            // n < 32 Q_1 is raw sign bits over all n weights: decode is +-1.
            for (int i = 0; i < n; ++i) {
                const float want = (w[(size_t)i] >= 0.0f) ? 1.0f : -1.0f;
                if (r.out[(size_t)i] != want) {
                    die("n=" + std::to_string(n) + ": fallback decode[" +
                        std::to_string(i) + "] = " + num(r.out[(size_t)i]) +
                        ", expected " + num(want));
                }
            }
        }
        std::printf("fallback: n=1..11 is prefix-identical to Q_1, padded, decodes to +-1\n");
    }

    // ---- 3. n=256 exact ternary layout: 48 B, k=232, z=24 -------------------
    {
        const int n = 256;
        const long long bits = (long long)std::ceil(1.5 * (double)n);
        const int k = ref_trit_count(n, bits - 16);
        const int z = n - k;
        require(bits == 384 && k == 232 && z == 24,
                "n=256 layout drifted: bits=" + std::to_string(bits) +
                " k=" + std::to_string(k) + " z=" + std::to_string(z));

        // Every trit is +1 or -1, so any packing/order error shows up as a
        // wrong sign; slots are the only zeros.
        std::vector<float> w((size_t)n);
        for (int i = 0; i < n; ++i) w[(size_t)i] = (i % 2 == 0) ? 1.0f : -1.0f;
        const Wire r = roundtrip(quant::Format::Q_1_K_M, w.data(), n);
        require(r.idx.size() == 48,
                "n=256 must store exactly 48 bytes, got " + std::to_string(r.idx.size()));
        int slots = 0, nonzeros = 0;
        for (int i = 0; i < n; ++i) {
            const bool slot = ref_is_slot(i, n, z);
            if (slot) ++slots;
            const float got = r.out[(size_t)i];
            if (slot) {
                require(got == 0.0f, "slot " + std::to_string(i) +
                                     " decoded to " + num(got) + ", expected 0");
            } else {
                require(got == w[(size_t)i],
                        "trit " + std::to_string(i) + " decoded to " + num(got) +
                        ", expected " + num(w[(size_t)i]));
                ++nonzeros;
            }
        }
        require(slots == 24 && nonzeros == 232,
                "slot count " + std::to_string(slots) + " / trit count " +
                std::to_string(nonzeros) + " != 24 / 232");

        // A single distinct magnitude means the whole block shares one scale.
        float mag = 0.0f;
        for (int i = 0; i < n; ++i) {
            if (ref_is_slot(i, n, z)) continue;
            if (mag == 0.0f) mag = std::fabs(r.out[(size_t)i]);
            require(std::fabs(r.out[(size_t)i]) == mag,
                    "decode is not a single-magnitude ternary slice at " + std::to_string(i));
        }
        require(mag == 1.0f, "all-ones block should decode at magnitude 1.0, got " +
                             num(mag));

        // The FP16 scale is transmitted, not fixed: amplitude 0.5 must survive.
        for (int i = 0; i < n; ++i) w[(size_t)i] = (i % 2 == 0) ? 0.5f : -0.5f;
        const Wire r2 = roundtrip(quant::Format::Q_1_K_M, w.data(), n);
        for (int i = 0; i < n; ++i) {
            const float want = ref_is_slot(i, n, z) ? 0.0f : w[(size_t)i];
            if (r2.out[(size_t)i] != want) {
                die("amplitude 0.5: element " + std::to_string(i) + " = " +
                    num(r2.out[(size_t)i]) + ", expected " + num(want));
            }
        }

        // Deterministic wire: same input, same bytes (the tier tests depend on it).
        const Wire r3 = roundtrip(quant::Format::Q_1_K_M, w.data(), n);
        require(r3.idx == r2.idx, "encoder is not deterministic at n=256");

        std::printf("n=256: 48 B, 16 b scale + 368 b base-3 trits + 24 slots; "
                    "signs exact at 1.0 and 0.5 amplitude\n");
    }

    // ---- 4. n=12 is the first genuinely ternary size ------------------------
    {
        const int n = 12;
        std::vector<float> w((size_t)n, 1.0f);
        std::vector<uint8_t> q1_idx, q1_cb;
        require(quant::quantize_block_all(quant::Format::Q_1, w.data(), n, q1_idx, q1_cb),
                "Q_1 quantize failed");
        const Wire r = roundtrip(quant::Format::Q_1_K_M, w.data(), n);
        const size_t q1_take = std::min(q1_idx.size(), r.idx.size());
        require(std::memcmp(r.idx.data(), q1_idx.data(), q1_take) != 0 ||
                    r.out[0] != 1.0f,
                "n=12 still behaves like the binary fallback; ternary never starts");

        // At n=12: ceil(18 bits) = 3 bytes, budget = 2 bits, k = 1, z = 11.
        const long long bits = 18;
        const int k = ref_trit_count(n, bits - 16);
        require(k == 1, "n=12 should carry exactly 1 trit, got " + std::to_string(k));
        require(r.idx.size() == 3, "n=12 must store 3 bytes");
        int slots = 0, nonzeros = 0;
        for (int i = 0; i < n; ++i) {
            const bool slot = ref_is_slot(i, n, n - k);
            if (slot) { ++slots; require(r.out[(size_t)i] == 0.0f, "n=12 slot not zero"); }
            else { ++nonzeros; require(r.out[(size_t)i] > 0.0f, "n=12 positive trit lost"); }
        }
        require(slots == 11 && nonzeros == 1, "n=12 slot/trit split is not 11/1");
        std::printf("n=12: first ternary layout (1 trit, 11 slots, 3 B)\n");
    }

    // ---- 5. ternary slot/density sweep over the whole small-tail range ------
    {
        for (int n = 12; n <= 128; ++n) {
            const long long bits = (long long)std::ceil(1.5 * (double)n);
            const int k = ref_trit_count(n, bits - 16);
            const int z = n - k;
            // All weights well above s/2 guarantees every non-slot decodes
            // nonzero, so the decoded zero count must be exactly z.
            std::vector<float> w((size_t)n);
            for (int i = 0; i < n; ++i) w[(size_t)i] = 1.0f + 0.125f * (float)(i % 4);
            const Wire r = roundtrip(quant::Format::Q_1_K_M, w.data(), n);
            int zeros = 0, bad = 0;
            for (int i = 0; i < n; ++i) {
                const bool slot = ref_is_slot(i, n, z);
                if (r.out[(size_t)i] == 0.0f) {
                    ++zeros;
                    if (!slot) ++bad;
                } else if (slot) {
                    ++bad;
                }
            }
            if (bad != 0 || zeros != z) {
                die("n=" + std::to_string(n) + ": expected " + std::to_string(z) +
                    " zeros on slot positions, got " + std::to_string(zeros) +
                    " zeros with " + std::to_string(bad) + " misplaced");
            }
        }
        std::printf("slot sweep: n=12..128 zero count == z at the exact slot positions\n");
    }

    // ---- 6. truncated payloads stay safe and finite -------------------------
    {
        std::mt19937 rng(4321);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for (int n : {12, 48, 100, 256}) {
            std::vector<float> w((size_t)n);
            for (auto& v : w) v = u(rng);
            const Wire full = roundtrip(quant::Format::Q_1_K_M, w.data(), n);
            const size_t have = full.idx.size();
            for (size_t cut = 0; cut < have; ++cut) {
                std::vector<float> out((size_t)n, 123.0f);
                quant::dequantize_block_all(quant::Format::Q_1_K_M, full.idx.data(), cut,
                                            nullptr, 0, (uint32_t)n, out.data());
                require_finite(out, "n=" + std::to_string(n) + " cut=" +
                                    std::to_string(cut));
            }
            // Zero bytes is the strongest truncation: all-zero output, not UB.
            std::vector<float> out((size_t)n, 123.0f);
            quant::dequantize_block_all(quant::Format::Q_1_K_M, full.idx.data(), 0,
                                        nullptr, 0, (uint32_t)n, out.data());
            for (int i = 0; i < n; ++i) {
                require(out[(size_t)i] == 0.0f,
                        "n=" + std::to_string(n) + ": 0-byte payload did not decode to 0");
            }
        }
        std::printf("truncation: every prefix of every payload decodes safely; "
                    "0 bytes -> all zeros\n");
    }

    std::printf("TERNARY TAIL TEST PASSED: exact 1.50 BPW wire at every n, "
                "genuine base-3 packing, safe fallback and truncation\n");
    return 0;
}
