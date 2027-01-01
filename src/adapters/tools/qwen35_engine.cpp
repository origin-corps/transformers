#include "quant/qwen35_engine.h"

#include "quant/block_codec.h"
#include "quant/format_compat.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <thread>

namespace quant {

static const int HID = 4096;  // legacy qwen35 hidden
static const int MAX_BATCH = 512;
static const int LEGACY_LAYERS = 32;
static const int LEGACY_VOCAB = 248320;

// ---- block decode ---------------------------------------------------------
// Every Quant/Quant format is decoded via the canonical block codec.
void Qwen35Engine::decode_block(const QuantReader & rd, uint32_t block_id, uint32_t nw, float * out) {
    for (uint32_t i = 0; i < 256; i++)
        out[i] = 0.0f;
    uint32_t cb = 0, idx_bytes = 0;
    if (!rd.block_sizes(block_id, &cb, &idx_bytes))
        return;
    const uint8_t * raw = rd.block_ptr(block_id);
    if (!raw)
        return;
    const uint8_t * idx = raw + 8 + cb + 4;
    const uint8_t wire_fmt = rd.format_entry(block_id).format;
    const Format fmt = wire_format_valid(wire_fmt) ? (Format) wire_fmt : legacy_format_id_remap(wire_fmt);
    dequantize_block_all(fmt, idx, idx_bytes, raw + 8, cb, nw, out);
}

// ---- small helpers --------------------------------------------------------
static float sigmoidf(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}
static float softplusf(float x) {
    if (x > 30.0f)
        return x;
    if (x < -30.0f)
        return 0.0f;
    return std::log1pf(std::exp(x));
}
static float siluf(float x) {
    return x * sigmoidf(x);
}

void Qwen35Engine::rmsnorm(float * out, const float * x, const float * w, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++)
        s += x[i] * x[i];
    float r = 1.0f / std::sqrt(s / n + 1e-6f);
    for (int i = 0; i < n; i++)
        out[i] = x[i] * r * (1.0f + w[i]);  // legacy: x*(1+w)
}

void Qwen35Engine::rmsnorm_mul(float * out, const float * x, const float * w, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++)
        s += x[i] * x[i];
    float r = 1.0f / std::sqrt(s / n + eps_);
    for (int i = 0; i < n; i++)
        out[i] = x[i] * r * w[i];  // qwen35 GGUF: x*w
}

// ---- block decode for either backend (`.quant` 256-block or GGUF Q2_0 64-block)
void Qwen35Engine::decode_one(const Th & t, uint64_t idx_in_tensor, int bw, float * out) const {
    for (int i = 0; i < bw; i++)
        out[i] = 0.0f;
    if (wire_ && t.gguf) {
        if (!wire_base_)
            return;
        const uint32_t bb = t.raw_block_bytes ? t.raw_block_bytes : 18;
        const uint8_t * raw = wire_base_ + t.raw_off64 + idx_in_tensor * bb;
        if (raw + bb > wire_base_ + wire_size_)
            return;
        if (bw == 64 && bb == 18) {
            gguf::dequant_q2_0_block(raw, out);
            return;
        }
        if (bb == 4) {
            for (int i = 0; i < bw; i++) {
                float v;
                std::memcpy(&v, raw + (size_t) i * 4, 4);
                out[i] = v;
            }
            return;
        }
        if (bb == 2) {
            for (int i = 0; i < bw; i++) {
                uint16_t h;
                std::memcpy(&h, raw + (size_t) i * 2, 2);
                out[i] = gguf::fp16_to_f32(h);
            }
            return;
        }
        return;
    }
    if (t.gguf) {
        if (!gguf_file_)
            return;
        const gguf::Tensor * gt = nullptr;
        // raw block pointer: 64-bit absolute offset (wrapping uint32_t here
        // silently corrupted every tensor past 4 GiB in multi-GB GGUFs).
        const uint8_t * base = gguf_file_->data_ptr() + t.raw_off64;
        const uint32_t bb = t.raw_block_bytes ? t.raw_block_bytes : 18;  // GGUF Q2_0 = 18
        const uint8_t * raw = base + idx_in_tensor * bb;
        if (raw + bb > gguf_file_->data_ptr() + gguf_file_->data_size())
            return;
        if (bw == 64 && bb == 18) {
            gguf::dequant_q2_0_block(raw, out);
            return;
        }
        // F32 / F16 fallback (non-quantized GGUF tensor stored per-element)
        if (bb == 4) {
            for (int i = 0; i < bw; i++) {
                float v;
                std::memcpy(&v, raw + (size_t) i * 4, 4);
                out[i] = v;
            }
            return;
        }
        if (bb == 2) {
            for (int i = 0; i < bw; i++) {
                uint16_t h;
                std::memcpy(&h, raw + (size_t) i * 2, 2);
                out[i] = gguf::fp16_to_f32(h);
            }
            return;
        }
        return;
    }
    if (!reader_)
        return;
    decode_block(*reader_, t.start + (uint32_t) idx_in_tensor, bw, out);
}

// ---- PrismML Hadamard streaming un-rotate ------------------------------------
// Stored weights v' = H_blocked(s . perm(v)) (fold) / H_blocked(s . v)
// (inverse, token_embd). H is the normalized Sylvester Walsh-Hadamard
// (symmetric orthogonal), so H applied by FWHT inverts the fold:
// fold: v = perm^{-1}(s . H v'); inverse: v = s . H v'. The bridge
// (src/adapters/src/gguf_bridge.cpp) implements the identical contract on
// whole tensors; here rows are un-rotated in flight after Q2_0/F32 decode.
static void fwht_blocks(float * data, int64_t n, uint32_t B) {
    if (B == 0 || (n % (int64_t) B) != 0)
        return;
    if ((B & (B - 1)) != 0)
        return;
    const float scale = 1.0f / std::sqrt((float) B);
    const int64_t nblocks = n / (int64_t) B;
    for (int64_t b = 0; b < nblocks; ++b) {
        float * blk = data + b * (int64_t) B;
        for (uint32_t h = 1; h < B; h <<= 1) {
            for (uint32_t i = 0; i < B; i += h * 2) {
                for (uint32_t j = i; j < i + h; ++j) {
                    float x = blk[j], y = blk[j + h];
                    blk[j] = x + y;
                    blk[j + h] = x - y;
                }
            }
        }
        for (uint32_t i = 0; i < B; ++i)
            blk[i] *= scale;
    }
}

void Qwen35Engine::setup_hadamard(const std::string & transform,
                                  const std::string & axis,
                                  const std::string & sign_mode,
                                  uint32_t block_size,
                                  bool gdn_grouped,
                                  int64_t ssm_rank,
                                  int64_t ssm_groups,
                                  const std::vector<std::string> & fold_names,
                                  const std::vector<std::string> & inv_names,
                                  const std::vector<int32_t> & sign_widths,
                                  const std::vector<int32_t> & sign_values) {
    hd_fold_.clear();
    hd_inv_.clear();
    hd_signs_.clear();
    hd_gdn_grouped_ = gdn_grouped;
    hd_ssm_rank_ = ssm_rank;
    hd_ssm_groups_ = ssm_groups;
    gguf_hadamard_ = false;
    gguf_hadamard_block_ = block_size;
    gguf_hadamard_unsupported_ = false;
    const bool present = !fold_names.empty() || !inv_names.empty() || !transform.empty();
    if (!present)
        return;
    const bool ok_transform = transform == "normalized-sylvester-walsh-hadamard";
    const bool ok_axis = axis.empty() || axis == "input-last-dimension";
    const bool ok_sign = sign_mode.empty() || sign_mode == "explicit" || sign_mode == "identity" || sign_mode == "none";
    const uint32_t B = block_size ? block_size : 1024;
    const bool ok_block = B != 0 && (B & (B - 1)) == 0;
    if (!ok_transform || !ok_axis || !ok_sign || !ok_block) {
        gguf_hadamard_unsupported_ = true;
        std::fprintf(stderr,
                     "qwen35_engine: prism.hadamard.* present but unsupported "
                     "(transform='%s' axis='%s' sign_mode='%s' block=%u); refusing to "
                     "run on pre-rotation-folded weights without un-rotation.\n",
                     transform.c_str(), axis.c_str(), sign_mode.c_str(), B);
        return;
    }
    gguf_hadamard_ = true;
    gguf_hadamard_block_ = B;
    for (auto & n : fold_names)
        hd_fold_[n] = true;
    for (auto & n : inv_names)
        hd_inv_[n] = true;
    size_t cursor = 0;
    for (int32_t w : sign_widths) {
        if (w <= 0)
            continue;
        std::vector<int32_t> v;
        v.reserve((size_t) w);
        for (int32_t i = 0; i < w; ++i) {
            v.push_back(cursor < sign_values.size() ? sign_values[cursor] : 1);
            cursor++;
        }
        hd_signs_[(uint32_t) w] = std::move(v);
    }
    std::fprintf(stderr,
                 "qwen35_engine: prism.hadamard streaming un-rotate active "
                 "(block=%u fold=%zu inv=%zu sign_widths=%zu gdn_v_grouped=%d); "
                 "stored weights un-rotated in flight (FWHT+signs).\n",
                 B, hd_fold_.size(), hd_inv_.size(), hd_signs_.size(), (int) gdn_grouped);
}

bool Qwen35Engine::parse_folded_config(const std::vector<uint8_t> & cfg) {
    // FHM1 blob written by gguf_to_quant_streaming in folded mode (see
    // gguf_bridge.cpp). Bounds-checked; any truncation refuses loudly.
    const uint8_t * p = cfg.data();
    const uint8_t * end = p + cfg.size();
    auto need = [&](size_t n) { return static_cast<size_t>(end - p) >= n; };
    auto get_u32 = [&](uint32_t & v) {
        if (!need(4))
            return false;
        std::memcpy(&v, p, 4);
        p += 4;
        return true;
    };
    auto get_i64 = [&](int64_t & v) {
        if (!need(8))
            return false;
        std::memcpy(&v, p, 8);
        p += 8;
        return true;
    };
    auto get_str = [&](std::string & s) {
        uint32_t len = 0;
        if (!get_u32(len) || !need(len))
            return false;
        s.assign(reinterpret_cast<const char *>(p), len);
        p += len;
        return true;
    };
    if (cfg.size() < 4 || std::memcmp(p, "FHM1", 4) != 0) {
        std::fprintf(stderr, "qwen35_engine: folded .quant config missing FHM1 magic; refusing\n");
        return false;
    }
    p += 4;
    uint32_t version = 0, block = 0;
    if (!get_u32(version) || version != 1 || !get_u32(block) || !need(4))
        return false;
    const bool grouped = p[0] != 0;
    p += 4;
    int64_t ssm_nv = 0, ssm_nk = 0;
    if (!get_i64(ssm_nv) || !get_i64(ssm_nk))
        return false;
    std::string transform, axis, sign_mode;
    if (!get_str(transform) || !get_str(axis) || !get_str(sign_mode))
        return false;
    uint32_t n_widths = 0, n_values = 0;
    if (!get_u32(n_widths))
        return false;
    std::vector<int32_t> widths;
    for (uint32_t i = 0; i < n_widths; ++i) {
        uint32_t w = 0;
        if (!get_u32(w))
            return false;
        widths.push_back(static_cast<int32_t>(w));
    }
    if (!get_u32(n_values))
        return false;
    std::vector<int32_t> values;
    for (uint32_t i = 0; i < n_values; ++i) {
        uint32_t bits = 0;
        if (!get_u32(bits))
            return false;
        values.push_back(static_cast<int32_t>(bits));
    }
    auto get_names = [&](std::vector<std::string> & out) {
        uint32_t n = 0;
        if (!get_u32(n))
            return false;
        for (uint32_t i = 0; i < n; ++i) {
            std::string s;
            if (!get_str(s))
                return false;
            out.push_back(std::move(s));
        }
        return true;
    };
    std::vector<std::string> fold_names, inv_names;
    if (!get_names(fold_names) || !get_names(inv_names))
        return false;
    setup_hadamard(transform, axis, sign_mode, block, grouped, ssm_nv, ssm_nk, fold_names, inv_names, widths, values);
    return gguf_hadamard_;
}

void Qwen35Engine::gm_gdn_perm_row(std::vector<float> & row, int64_t n_in, int64_t hd, int64_t nk, int64_t rep) const {
    if (hd <= 0 || nk <= 0 || rep <= 0 || hd * nk * rep != n_in)
        return;
    // Debug variants (default off): QUANT_PERM_MODE=off|inv overrides direction.
    static const int perm_mode = []() {
        const char * e = getenv("QUANT_PERM_MODE");
        if (!e)
            return 0;
        if (std::strcmp(e, "off") == 0)
            return -1;
        if (std::strcmp(e, "inv") == 0)
            return 1;
        return 0;
    }();
    if (perm_mode == -1)
        return;
    std::vector<float> out((size_t) n_in);
    if (perm_mode == 1) {
        // tiled [hd,nk,rep] -> grouped [hd,rep,nk] (inverse of default)
        for (int64_t a = 0; a < hd; ++a)
            for (int64_t b = 0; b < nk; ++b)
                for (int64_t c = 0; c < rep; ++c)
                    out[(size_t) (a * rep * nk + c * nk + b)] = row[(size_t) (a * nk * rep + b * rep + c)];
    } else {
        // grouped [hd,rep,nk] -> tiled [hd,nk,rep] (default)
        for (int64_t a = 0; a < hd; ++a)
            for (int64_t b = 0; b < nk; ++b)
                for (int64_t c = 0; c < rep; ++c)
                    out[(size_t) (a * nk * rep + b * rep + c)] = row[(size_t) (a * rep * nk + c * nk + b)];
    }
    row.swap(out);
}

void Qwen35Engine::unrotate_row(float * row, uint32_t row_len, const std::string & name) const {
    if (!gguf_hadamard_ || row_len == 0)
        return;
    const bool fold = hd_fold_.count(name) != 0;
    const bool inv = hd_inverse_tensor(name);
    if (!fold && !inv)
        return;
    const uint32_t B = gguf_hadamard_block_ ? gguf_hadamard_block_ : 1024;
    if (row_len % B != 0)
        return;  // contract requires B | in_dim; skip honestly
    // Debug variant (default off): QUANT_SIGNS_FIRST=1 applies signs before FWHT.
    static const bool signs_first = getenv("QUANT_SIGNS_FIRST") != nullptr;
    auto sit = hd_signs_.find(row_len);
    const bool have_signs = sit != hd_signs_.end() && sit->second.size() >= row_len;
    if (signs_first && have_signs)
        for (uint32_t i = 0; i < row_len; ++i)
            row[i] *= (float) sit->second[i];
    fwht_blocks(row, (int64_t) row_len, B);
    if (!signs_first && have_signs)
        for (uint32_t i = 0; i < row_len; ++i)
            row[i] *= (float) sit->second[i];
    if (fold && hd_gdn_grouped_ && name.find(".ssm_out.") != std::string::npos) {
        const int64_t n_v = hd_ssm_rank_, n_k = hd_ssm_groups_;
        if (n_v > 0 && n_k > 0) {
            const int64_t hd = (int64_t) row_len / n_v, rep = n_v / n_k;
            std::vector<float> rv(row, row + row_len);
            gm_gdn_perm_row(rv, (int64_t) row_len, hd, n_k, rep);
            std::memcpy(row, rv.data(), (size_t) row_len * sizeof(float));
        }
    }
}

// ---- gemm: Y[B][rows] = X[B][cols] @ W^T ---------------------------------
void Qwen35Engine::gemm(const Th & t, const float * X, float * Y, int B) {
    const int rows = (int) t.rows, cols = (int) t.cols;
    if (!X || !Y || B <= 0 || B > MAX_BATCH)
        return;
    if (!t.gguf && !reader_)
        return;
    if (rows <= 0 || cols <= 0)
        return;

    const int bw = t.blk_w ? (int) t.blk_w : 256;
    if (cols % bw != 0)
        return;
    const int bpr = cols / bw;

    if (!t.gguf) {
        if ((uint64_t) rows * (uint64_t) bpr > (uint64_t) t.count)
            return;
        uint64_t nblocks = reader_->num_blocks();
        if ((uint64_t) t.start + (uint64_t) rows * (uint64_t) bpr > nblocks)
            return;
    }

    int nt = (int) std::thread::hardware_concurrency();
    if (nt < 1)
        nt = 1;
    if (const char * env_nt = getenv("QUANT_THREADS")) {
        int v = atoi(env_nt);
        if (v > 0)
            nt = v;
    }
    if (nt > 32)
        nt = 32;

    std::vector<std::thread> threads;
    int chunk = (rows + nt - 1) / nt;
    std::vector<float> scratch(nt * (size_t) bw);
    std::vector<float> acc(nt * MAX_BATCH);

    static const bool no_unrotate_output = getenv("QUANT_NO_UNROTATE_OUTPUT") != nullptr;
    const bool do_unrotate = gguf_hadamard_ && (t.gguf || folded_native_) && (hd_fold_.count(t.name) != 0) &&
                             !(no_unrotate_output && t.name == "output.weight");
    std::vector<float> rowbuf(do_unrotate ? (size_t) cols : 0);

    for (int tid = 0; tid < nt; tid++) {
        int r0 = tid * chunk;
        int r1 = std::min(rows, r0 + chunk);
        if (r0 >= r1)
            continue;
        threads.emplace_back([&, tid, r0, r1]() {
            float * sc = &scratch[(size_t) tid * (size_t) bw];
            float * ac = &acc[(size_t) tid * MAX_BATCH];
            for (int r = r0; r < r1; r++) {
                if (do_unrotate) {
                    std::vector<float> row((size_t) cols);
                    for (int blk = 0; blk < bpr; blk++) {
                        uint64_t idx = (uint64_t) r * (uint64_t) bpr + (uint64_t) blk;
                        decode_one(t, idx, bw, row.data() + (size_t) blk * (size_t) bw);
                    }
                    unrotate_row(row.data(), (uint32_t) cols, t.name);
                    for (int b = 0; b < B; b++) {
                        const float * xb = X + (size_t) b * cols;
                        float a = 0.0f;
                        for (int j = 0; j < cols; j++)
                            a += row[(size_t) j] * xb[j];
                        Y[(size_t) b * rows + r] = a;
                    }
                    continue;
                }
                for (int b = 0; b < B; b++)
                    ac[b] = 0.0f;
                for (int blk = 0; blk < bpr; blk++) {
                    uint64_t idx = (uint64_t) r * (uint64_t) bpr + (uint64_t) blk;
                    decode_one(t, idx, bw, sc);
                    for (int b = 0; b < B; b++) {
                        const float * xb = X + (size_t) b * cols;
                        float a = 0.0f;
                        const float * s = sc;
                        const float * x = xb + (size_t) blk * (size_t) bw;
                        for (int j = 0; j < bw; j++)
                            a += s[j] * x[j];
                        ac[b] += a;
                    }
                }
                for (int b = 0; b < B; b++)
                    Y[(size_t) b * rows + r] = ac[b];
            }
        });
    }
    for (auto & t2 : threads)
        t2.join();
}

// ---- constructor / load ---------------------------------------------------
Qwen35Engine::Qwen35Engine() :
    reader_(nullptr),
    ok_(false),
    vocab_(0),
    hid_(HID),
    n_layer_(LEGACY_LAYERS),
    n_full_(8),
    pos_(0),
    max_kv_(4096),
    scratch_(nullptr),
    rng_(0x9E3779B97F4A7C15ull) {
    skip_full_ = getenv("QUANT_SKIP_FULL") != nullptr;
    skip_gla_ = getenv("QUANT_SKIP_GLA") != nullptr;
}

Qwen35Engine::~Qwen35Engine() {
    delete reader_;
    delete[] scratch_;
}

bool Qwen35Engine::has(const std::string & name) const {
    if (wire_)
        return wire_numel_.count(name) != 0;
    if (gguf_)
        return gguf_file_ && gguf_file_->has(name);
    uint32_t s, c;
    return reader_ && reader_->tensor_blocks(name, s, c) && c > 0;
}

uint64_t Qwen35Engine::numel_of(const std::string & name) const {
    if (wire_) {
        auto it = wire_numel_.find(name);
        return it == wire_numel_.end() ? 0 : it->second;
    }
    if (gguf_) {
        const gguf::Tensor * t = gguf_file_ ? gguf_file_->find(name) : nullptr;
        return t ? t->numel : 0;
    }
    uint32_t s, c;
    if (!reader_ || !reader_->tensor_blocks(name, s, c))
        return 0;
    return (uint64_t) c * 256u;  // .quant: 256 weights/block; tensor padded to block; caller validates
}

void Qwen35Engine::load_const(const std::string & name, std::vector<float> & out) {
    out.clear();
    if (wire_) {
        auto it = th_.find(name);
        if (it != th_.end() && it->second.gguf) {
            const uint64_t n = wire_numel_[name];
            out.assign((size_t) n, 0.0f);
            const uint32_t bb = it->second.raw_block_bytes ? it->second.raw_block_bytes : 4;
            const uint8_t * raw = wire_base_ + it->second.raw_off64;
            // Security audit 8 / A8-04+A8-05: every branch must bound the
            // file-derived byte count against the wire extent, overflow-safe
            // (n*4 could wrap for numel near 2^62 and pass the old compare).
            const uint64_t avail = wire_size_ > it->second.raw_off64 ? wire_size_ - it->second.raw_off64 : 0;
            if (bb == 4) {
                if (n <= avail / 4)
                    std::memcpy(out.data(), raw, (size_t) n * 4);
                return;
            }
            if (bb == 2) {
                if (n > avail / 2)
                    return;
                for (uint64_t i = 0; i < n; ++i) {
                    uint16_t h;
                    std::memcpy(&h, raw + i * 2, 2);
                    out[(size_t) i] = gguf::fp16_to_f32(h);
                }
                return;
            }
            if (bb == 18) {
                if ((n + 63) / 64 > avail / 18)
                    return;
                for (uint64_t b = 0; b * 64 < n; ++b)
                    gguf::dequant_q2_0_block(raw + b * 18, out.data() + b * 64);
                // Folded small constants (if any) un-rotate row-wise like gemm.
                const uint32_t cols = it->second.cols ? it->second.cols : (uint32_t) n;
                if (cols && n % cols == 0)
                    for (uint64_t r = 0; r < n / cols; ++r)
                        unrotate_row(out.data() + r * cols, cols, name);
                return;
            }
            return;
        }
        // Norms may also live natively; fall through to read_tensor below.
    }
    if (gguf_) {
        read_gguf_f32(name, out);
        return;
    }
    if (!reader_)
        return;
    Tensor t = reader_->read_tensor(name);
    if (t.data() && t.numel() > 0)
        out.assign((const float *) t.data(), (const float *) t.data() + t.numel());
    // Folded-basis native consts in the fold list (rare; matmul weights
    // go through gemm): un-rotate as a single row over the full length.
    if (folded_native_ && hd_fold_.count(name) && !out.empty())
        unrotate_row(out.data(), (uint32_t) out.size(), name);
}

// read a full GGUF tensor to FP32 (F32/F16/Q2_0 supported; others honest-zero + note)
bool Qwen35Engine::read_gguf_f32(const std::string & name, std::vector<float> & out) const {
    out.clear();
    if (!gguf_ || !gguf_file_)
        return false;
    const gguf::Tensor * t = gguf_file_->find(name);
    if (!t)
        return false;
    const uint64_t n = t->numel;
    out.assign((size_t) n, 0.0f);
    const uint8_t * raw = gguf_file_->raw(*t);
    if (!raw) {
        out.clear();
        return false;
    }
    uint64_t rb = gguf_file_->raw_bytes(*t);
    if (rb == 0 || raw + rb > gguf_file_->data_ptr() + gguf_file_->data_size()) {
        out.clear();
        return false;
    }
    if (t->type == gguf::kGgmlF32) {
        std::memcpy(out.data(), raw, (size_t) n * 4);
        return true;
    }
    if (t->type == gguf::kGgmlF16) {
        const uint16_t * h = (const uint16_t *) raw;
        for (uint64_t i = 0; i < n; i++)
            out[i] = gguf::fp16_to_f32(h[i]);
        return true;
    }
    if (t->type == gguf::kGgmlQ2_0) {
        uint64_t nb = n / 64;
        for (uint64_t b = 0; b < nb; b++)
            gguf::dequant_q2_0_block(raw + b * 18, out.data() + b * 64);
        // Row width is GGUF dims[0] (input dim); un-rotate folded rows.
        const uint32_t cols = t->dims.size() >= 1 ? (uint32_t) t->dims[0] : (uint32_t) n;
        if (cols && n % cols == 0)
            for (uint64_t r = 0; r < n / cols; ++r)
                unrotate_row(out.data() + r * cols, cols, name);
        return true;
    }
    // unsupported GGML type: honest zero + note (NOT silently decoded)
    std::fprintf(stderr, "qwen35_engine: GGUF tensor %s type=%u unsupported; ZEROED (not silently decoded)\n",
                 name.c_str(), t->type);
    return false;
}

bool Qwen35Engine::resolve_opt(const std::string & name, uint32_t rows, uint32_t cols) {
    uint32_t start, count;
    if (!reader_->tensor_blocks(name, start, count))
        return false;
    if (cols == 0 || cols % 256 != 0)
        return false;
    uint64_t need = (uint64_t) rows * (uint64_t) (cols / 256);
    if ((uint64_t) count < need)
        return false;
    Th t;
    t.name = name;
    t.start = start;
    t.count = count;
    t.rows = rows;
    t.cols = cols;
    t.blk_w = 256;
    const uint8_t wire_fmt = reader_->format_entry(start).format;
    t.fmt = wire_format_valid(wire_fmt) ? (Format) wire_fmt : legacy_format_id_remap(wire_fmt);
    th_[name] = t;
    return true;
}

bool Qwen35Engine::resolve(const std::string & name, uint32_t rows, uint32_t cols) {
    if (wire_) {
        auto it = th_.find(name);
        if (it == th_.end()) {
            std::fprintf(stderr, "qwen35_engine: missing wire tensor %s\n", name.c_str());
            return false;
        }
        Th & t = it->second;
        if (cols && t.cols != cols) {
            std::fprintf(stderr, "qwen35_engine: wire %s cols %u != want %u\n", name.c_str(), t.cols, cols);
            return false;
        }
        if (rows && t.rows != rows) {
            std::fprintf(stderr, "qwen35_engine: wire %s rows %u != want %u\n", name.c_str(), t.rows, rows);
            return false;
        }
        return true;
    }
    if (gguf_)
        return resolve_gguf(name, rows, cols);  // GGUF native backend
    uint32_t start, count;
    if (!reader_->tensor_blocks(name, start, count)) {
        std::fprintf(stderr, "qwen35_engine: missing tensor %s\n", name.c_str());
        return false;
    }
    if (cols == 0 || cols % 256 != 0) {
        std::fprintf(stderr, "qwen35_engine: bad shape %s (%u x %u)\n", name.c_str(), rows, cols);
        return false;
    }
    uint64_t need = (uint64_t) rows * (uint64_t) (cols / 256);
    if ((uint64_t) count < need) {
        std::fprintf(stderr, "qwen35_engine: short tensor %s (blocks %u < %llu)\n", name.c_str(), count,
                     (unsigned long long) need);
        return false;
    }
    Th t;
    t.name = name;
    t.start = start;
    t.count = count;
    t.rows = rows;
    t.cols = cols;
    t.blk_w = 256;
    const uint8_t wire_fmt = reader_->format_entry(start).format;
    t.fmt = wire_format_valid(wire_fmt) ? (Format) wire_fmt : legacy_format_id_remap(wire_fmt);
    th_[name] = t;
    return true;
}

bool Qwen35Engine::resolve_gguf(const std::string & name, uint32_t want_rows, uint32_t want_cols) {
    if (!gguf_ || !gguf_file_)
        return false;
    const gguf::Tensor * t = gguf_file_->find(name);
    if (!t) {
        std::fprintf(stderr, "qwen35_engine: missing GGUF tensor %s\n", name.c_str());
        return false;
    }
    // GGML dims are [in, out] (cols, rows) for 2-D; 1-D tensors are [n].
    uint32_t cols = (t->dims.size() >= 1) ? (uint32_t) t->dims[0] : 1u;
    uint32_t rows = (t->dims.size() >= 2) ? (uint32_t) t->dims[1] : 1u;
    if (want_cols && cols != want_cols) {
        std::fprintf(stderr, "qwen35_engine: %s cols %u != want %u\n", name.c_str(), cols, want_cols);
        return false;
    }
    if (want_rows && rows != want_rows) {
        std::fprintf(stderr, "qwen35_engine: %s rows %u != want %u\n", name.c_str(), rows, want_rows);
        return false;
    }
    // require numel == rows*cols; cols % block_width == 0
    uint64_t expect = (uint64_t) rows * (uint64_t) cols;
    if (t->numel != expect) {
        std::fprintf(stderr, "qwen35_engine: %s numel %llu != %llu\n", name.c_str(), (unsigned long long) t->numel,
                     (unsigned long long) expect);
        return false;
    }
    uint32_t bw = gguf::block_elems(t->type);
    if (bw == 0)
        bw = 1;
    if (cols % bw != 0 && rows * cols % bw != 0) {
        std::fprintf(stderr, "qwen35_engine: %s cols %u not divisible by block %u\n", name.c_str(), cols, bw);
        return false;
    }
    uint32_t bb = gguf::block_bytes(t->type);
    if (bb == 0)
        bb = 4;
    // GGUF Q2_0 requires cols % 64 == 0 for block-per-row streaming; also total % 64.
    if (t->type == gguf::kGgmlQ2_0 && (cols % 64 != 0)) {
        std::fprintf(stderr, "qwen35_engine: %s Q2_0 cols %u not divisible by 64\n", name.c_str(), cols);
        return false;
    }
    Th th;
    th.name = name;
    th.rows = rows;
    th.cols = cols;
    th.gguf = true;
    th.blk_w = bw;
    // raw byte offset of tensor data within blob (64-bit: files exceed 4 GiB)
    th.raw_off64 = gguf_file_->data_start + t->offset;
    th.raw_block_bytes = bb;
    // block streaming for Q2_0: blocks are contiguous 18-byte units across the whole tensor
    // our decode_one computes idx * raw_block_bytes; for Q2_0 idx counts 64-elem blocks.
    th_[name] = th;
    return true;
}

std::string Qwen35Engine::blk(int L, const char * suffix) const {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "blk.%d.%s", L, suffix);
    return std::string(buf);
}

int Qwen35Engine::full_layer_index(int L) const {
    return (L + 1) / full_attn_interval_ - 1;  // full-attn layers are (L+1)%interval==0; 0-based slot
}

bool Qwen35Engine::try_load_wire_section() {
    const uint8_t * base = reader_->raw_data();
    const uint64_t fsize = reader_->raw_size();
    if (!base || fsize < 20)
        return false;
    const uint8_t * footer = base + (fsize - 32 - 20);
    // SHA trailer (32B) may follow the footer; detect QWFE at end-20 or end-52.
    const uint8_t * foot = nullptr;
    if (fsize >= 20 && std::memcmp(base + fsize - 20, "QWFE", 4) == 0)
        foot = base + fsize - 20;
    else if (fsize >= 52 && std::memcmp(base + fsize - 52, "QWFE", 4) == 0)
        foot = base + fsize - 52;
    if (!foot)
        return false;
    auto lu64 = [](const uint8_t * p) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        return v;
    };
    auto lu32 = [](const uint8_t * p) {
        uint32_t v;
        std::memcpy(&v, p, 4);
        return v;
    };
    const uint64_t sec_off = lu64(foot + 4);
    const uint64_t sec_len = lu64(foot + 12);
    if (sec_off >= fsize || sec_len > fsize - sec_off || sec_len < 32)
        return false;
    const uint8_t * sec = base + sec_off;
    const uint8_t * sec_end = sec + sec_len;
    if (std::memcmp(sec, "QW01", 4) != 0)
        return false;
    const uint8_t * p = sec + 4;
    // A8-05: overflow-safe extent check — `p + n` wraps for a huge n parsed
    // from the file, passing the old comparison.
    auto need = [&](size_t n) { return p <= sec_end && n <= (size_t) (sec_end - p); };
    auto take_u32 = [&]() {
        uint32_t v = lu32(p);
        p += 4;
        return v;
    };
    auto take_u64 = [&]() {
        uint64_t v = lu64(p);
        p += 8;
        return v;
    };
    auto take_str = [&]() {
        uint64_t n = take_u64();
        if (!need((size_t) n))
            return std::string();
        std::string s((const char *) p, (size_t) n);
        p += (size_t) n;
        return s;
    };
    (void) take_u32();
    (void) take_u32();
    (void) take_u32();
    const uint64_t meta_n = take_u64();
    const uint64_t tens_n = take_u64();
    // Walk metadata (same wire codes as GGUF), capturing prism.hadamard.*
    // so wire `.quant` inputs un-rotate exactly like direct GGUF inputs.
    std::string w_transform, w_axis, w_sign_mode;
    uint32_t w_block = 0;
    bool w_gdn_grouped = false;
    int64_t w_ssm_rank = 0, w_ssm_groups = 0;
    std::vector<std::string> w_fold, w_inv;
    std::vector<int32_t> w_widths, w_signs;
    for (uint64_t i = 0; i < meta_n; ++i) {
        std::string key = take_str();
        if (!need(4))
            return false;
        const uint32_t vt = take_u32();
        const bool cap_h = key.rfind("prism.hadamard.", 0) == 0;
        const bool cap_ssm = key.size() >= 19 && key.compare(key.size() - 19, 19, ".ssm.time_step_rank") == 0;
        const bool cap_grp = key.size() >= 16 && key.compare(key.size() - 16, 16, ".ssm.group_count") == 0;
        switch (vt) {
            case 0:
            case 1:
            case 7:
                {
                    if (!need(1))
                        return false;
                    uint8_t b = *p;
                    p += 1;
                    if (cap_h && key == "prism.hadamard.gdn_v_grouped")
                        w_gdn_grouped = b != 0;
                    break;
                }
            case 2:
            case 3:
                if (!need(2))
                    return false;
                p += 2;
                break;
            case 4:
                {
                    if (!need(4))
                        return false;
                    uint32_t v = take_u32();
                    if (cap_h && key == "prism.hadamard.block_size")
                        w_block = v;
                    if (cap_ssm)
                        w_ssm_rank = (int64_t) v;
                    if (cap_grp)
                        w_ssm_groups = (int64_t) v;
                    break;
                }
            case 5:
                {
                    if (!need(4))
                        return false;
                    int32_t v = (int32_t) take_u32();
                    if (cap_ssm)
                        w_ssm_rank = v;
                    if (cap_grp)
                        w_ssm_groups = v;
                    break;
                }
            case 6:
                if (!need(4))
                    return false;
                p += 4;
                break;
            case 10:
            case 11:
            case 12:
                if (!need(8))
                    return false;
                p += 8;
                break;
            case 8:
                {
                    std::string s = take_str();
                    if (cap_h) {
                        if (key == "prism.hadamard.transform")
                            w_transform = s;
                        else if (key == "prism.hadamard.axis")
                            w_axis = s;
                        else if (key == "prism.hadamard.sign_mode")
                            w_sign_mode = s;
                    }
                    break;
                }
            case 9:
                {
                    if (!need(12))
                        return false;
                    const uint32_t et = take_u32();
                    const uint64_t n = take_u64();
                    for (uint64_t j = 0; j < n; ++j) {
                        switch (et) {
                            case 0:
                            case 1:
                            case 7:
                                if (!need(1))
                                    return false;
                                p += 1;
                                break;
                            case 2:
                            case 3:
                                if (!need(2))
                                    return false;
                                p += 2;
                                break;
                            case 4:
                                {
                                    if (!need(4))
                                        return false;
                                    uint32_t v = take_u32();
                                    if (cap_h && key == "prism.hadamard.sign_widths")
                                        w_widths.push_back((int32_t) v);
                                    else if (cap_h && key == "prism.hadamard.sign_values")
                                        w_signs.push_back((int32_t) v);
                                    break;
                                }
                            case 5:
                                {
                                    if (!need(4))
                                        return false;
                                    int32_t v = (int32_t) take_u32();
                                    if (cap_h && key == "prism.hadamard.sign_widths")
                                        w_widths.push_back(v);
                                    else if (cap_h && key == "prism.hadamard.sign_values")
                                        w_signs.push_back(v);
                                    break;
                                }
                            case 6:
                                if (!need(4))
                                    return false;
                                p += 4;
                                break;
                            case 10:
                            case 11:
                            case 12:
                                if (!need(8))
                                    return false;
                                p += 8;
                                break;
                            case 8:
                                {
                                    std::string s = take_str();
                                    if (cap_h && key == "prism.hadamard.weight_names")
                                        w_fold.push_back(s);
                                    else if (cap_h && key == "prism.hadamard.inverse_weight_names")
                                        w_inv.push_back(s);
                                    break;
                                }
                            default:
                                return false;
                        }
                    }
                    break;
                }
            default:
                return false;
        }
    }
    setup_hadamard(w_transform, w_axis, w_sign_mode, w_block, w_gdn_grouped, w_ssm_rank, w_ssm_groups, w_fold, w_inv,
                   w_widths, w_signs);
    th_.clear();
    wire_numel_.clear();
    for (uint64_t i = 0; i < tens_n; ++i) {
        std::string name = take_str();
        if (!need(4))
            return false;
        const uint32_t nd = take_u32();
        if (nd > 4)
            return false;
        std::vector<uint64_t> dims;
        uint64_t numel = 1;
        for (uint32_t d = 0; d < nd; ++d) {
            if (!need(8))
                return false;
            uint64_t v = take_u64();
            dims.push_back(v);
            numel *= v;
        }
        if (!need(16))
            return false;
        const uint32_t dtype = take_u32();
        const uint64_t nbytes = take_u64();
        if (!need((size_t) nbytes))
            return false;
        Th t;
        t.name = name;
        t.gguf = true;
        t.rows = dims.size() >= 2 ? (uint32_t) dims[1] : 1u;
        t.cols = dims.size() >= 1 ? (uint32_t) dims[0] : 1u;
        t.blk_w = (dtype == 42) ? 64 : 1;
        t.raw_off64 = (uint64_t) (p - base);
        t.raw_block_bytes = gguf::block_bytes(dtype);
        th_[name] = t;
        wire_numel_[name] = numel;
        p += (size_t) nbytes;
    }
    wire_ = true;
    wire_base_ = base;
    wire_size_ = fsize;
    std::fprintf(stderr, "qwen35_engine: wire .quant mode tensors=%llu\n", (unsigned long long) tens_n);
    return true;
}

// ---- legacy `model.language_model.*` layer load ----
bool Qwen35Engine::load_layer(int L) {
    char buf[256];
    const char * p = "model.language_model.layers.";
    std::snprintf(buf, sizeof(buf), "%s%d.input_layernorm.weight", p, L);
    if (!resolve(buf, 4096, 4096))
        return false;
    std::snprintf(buf, sizeof(buf), "%s%d.post_attention_layernorm.weight", p, L);
    if (!resolve(buf, 4096, 4096))
        return false;
    std::snprintf(buf, sizeof(buf), "%s%d.mlp.gate_proj.weight", p, L);
    if (!resolve(buf, 12288, 4096))
        return false;
    std::snprintf(buf, sizeof(buf), "%s%d.mlp.up_proj.weight", p, L);
    if (!resolve(buf, 12288, 4096))
        return false;
    std::snprintf(buf, sizeof(buf), "%s%d.mlp.down_proj.weight", p, L);
    if (!resolve(buf, 4096, 12288))
        return false;

    bool full = ((L + 1) % 4) == 0;
    if (full) {
        std::snprintf(buf, sizeof(buf), "%s%d.self_attn.q_proj.weight", p, L);
        if (!resolve(buf, 8192, 4096))
            return false;
        std::snprintf(buf, sizeof(buf), "%s%d.self_attn.k_proj.weight", p, L);
        if (!resolve(buf, 1024, 4096))
            return false;
        std::snprintf(buf, sizeof(buf), "%s%d.self_attn.v_proj.weight", p, L);
        if (!resolve(buf, 1024, 4096))
            return false;
        std::snprintf(buf, sizeof(buf), "%s%d.self_attn.o_proj.weight", p, L);
        if (!resolve(buf, 4096, 4096))
            return false;
        std::snprintf(buf, sizeof(buf), "%s%d.self_attn.q_norm.weight", p, L);
        if (!resolve(buf, 256, 256))
            return false;
        std::snprintf(buf, sizeof(buf), "%s%d.self_attn.k_norm.weight", p, L);
        if (!resolve(buf, 256, 256))
            return false;
    } else {
        std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.in_proj_qkv.weight", p, L);
        if (!resolve(buf, 8192, 4096))
            return false;
        std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.in_proj_z.weight", p, L);
        if (!resolve(buf, 4096, 4096))
            return false;
        std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.in_proj_a.weight", p, L);
        if (!resolve(buf, 32, 4096))
            return false;
        std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.in_proj_b.weight", p, L);
        if (!resolve(buf, 32, 4096))
            return false;
        std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.out_proj.weight", p, L);
        if (!resolve(buf, 4096, 4096))
            return false;
        std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.conv1d.weight", p, L);
        if (!resolve(buf, 8192, 4))
            return false;
        std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.A_log", p, L);
        if (!resolve(buf, 32, 1))
            return false;
        std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.dt_bias", p, L);
        if (!resolve(buf, 32, 1))
            return false;
        std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.norm.weight", p, L);
        if (!resolve(buf, 128, 1))
            return false;
    }
    return true;
}

bool Qwen35Engine::load(const std::string & quant_path) {
    auto fail = [&]() -> bool {
        delete reader_;
        reader_ = nullptr;
        delete[] scratch_;
        scratch_ = nullptr;
        ok_ = false;
        mode_blk_ = false;
        gguf_ = false;
        gguf_file_.reset();
        folded_native_ = false;
        return false;
    };
    delete reader_;
    reader_ = nullptr;
    delete[] scratch_;
    scratch_ = nullptr;
    ok_ = false;
    mode_blk_ = false;
    gguf_ = false;
    gguf_file_.reset();
    folded_native_ = false;

    // ---- auto-detect GGUF vs `.quant` by magic bytes ----
    bool is_gguf = false;
    {
        std::ifstream probe(quant_path, std::ios::binary);
        char magic[4] = { 0, 0, 0, 0 };
        probe.read(magic, 4);
        is_gguf = (probe.gcount() == 4) && (std::memcmp(magic, "GGUF", 4) == 0);
    }

    if (is_gguf) {
        // ---- native GGUF read (v2/v3, incl. Q2_0 type-42 + `blk.*` qwen35) ----
        gguf_ = true;
        gguf_file_ = std::unique_ptr<gguf::File>(new (std::nothrow) gguf::File());
        if (!gguf_file_ || !gguf::load_file(quant_path, *gguf_file_))
            return fail();
        // dynamic dims from GGUF metadata KVs (fallbacks only if key absent).
        const std::string arch =
            gguf_file_->kv_str.count("general.architecture") ? gguf_file_->kv_str.at("general.architecture") : "qwen35";
        const std::string ap = arch + ".";
        auto kvu = [&](const std::string & k, uint64_t d) {
            return gguf_file_->kv_u64_get(ap + k, gguf_file_->kv_u64_get(k, d));
        };
        auto kvf = [&](const std::string & k, double d) {
            return gguf_file_->kv_f64_get(ap + k, gguf_file_->kv_f64_get(k, d));
        };
        if (kvu("embedding_length", 0))
            hid_ = (int) kvu("embedding_length", hid_);
        if (kvu("feed_forward_length", 0))
            ffn_ = (int) kvu("feed_forward_length", ffn_);
        n_heads_ = (int) kvu("attention.head_count", n_heads_);
        n_kv_heads_ = (int) kvu("attention.head_count_kv", n_kv_heads_);
        head_dim_ = (int) kvu("attention.key_length", kvu("attention.value_length", head_dim_));
        rope_dim_ = (int) kvu("rope.dimension_count", rope_dim_);
        rope_theta_ = (float) kvf("rope.freq_base", rope_theta_);
        eps_ = (float) kvf("attention.layer_norm_rms_epsilon", eps_);
        full_attn_interval_ = (int) kvu("full_attention_interval", full_attn_interval_);
        // SSM / GDN dims (all optional; tensor-numel inference also applied in load_qwen35_blk)
        conv_kernel_ = (int) kvu("ssm.conv_kernel", conv_kernel_);
        head_k_ = (int) kvu("ssm.state_size", head_k_);
        head_v_ = (int) kvu("ssm.state_size", head_v_);
        n_k_heads_ = (int) kvu("ssm.group_count", n_k_heads_);
        n_v_heads_ = (int) kvu("ssm.time_step_rank", n_v_heads_);
        ssm_inner_ = (int) kvu("ssm.inner_size", ssm_inner_);
        // block_count includes MTP `nextn` block(s); main layers exclude them.
        uint64_t block_count = kvu("block_count", 0);
        uint64_t nextn = kvu("nextn_predict_layers", 0);
        if (block_count > nextn)
            n_layer_ = (int) (block_count - nextn);
        // PrismML Hadamard: register streaming un-rotation state. Matching
        // contract (normalized-sylvester-walsh-hadamard) is un-rotated in
        // flight; mismatch refuses loudly below rather than silently
        // running on pre-rotation-folded weights.
        {
            auto kvs = [&](const std::string & k) -> std::string {
                auto it = gguf_file_->kv_str.find(k);
                return it == gguf_file_->kv_str.end() ? std::string() : it->second;
            };
            const uint32_t hblock = (uint32_t) gguf_file_->kv_u64_get("prism.hadamard.block_size", 0);
            // gdn_v_grouped is a bool KV; gguf_min captures bools as 0/1 in
            // kv_u64, absent key defaults to false (non-grouped storage).
            const bool grouped = gguf_file_->kv_u64_get("prism.hadamard.gdn_v_grouped", 0) != 0;
            setup_hadamard(kvs("prism.hadamard.transform"), kvs("prism.hadamard.axis"), kvs("prism.hadamard.sign_mode"),
                           hblock, grouped, (int64_t) kvu("ssm.time_step_rank", 0), (int64_t) kvu("ssm.group_count", 0),
                           gguf_file_->prism_weight_names, gguf_file_->prism_inverse_weight_names,
                           gguf_file_->prism_sign_widths, gguf_file_->prism_sign_values);
            if (gguf_hadamard_unsupported_)
                return fail();
        }
        // Detect qwen35 `blk.*` layout.
        if (has("token_embd.weight") && has("blk.0.attn_norm.weight") && has("output.weight")) {
            if (load_qwen35_blk()) {
                ok_ = true;
                return true;
            }
            return fail();
        }
        return fail();  // GGUF but not a recognized qwen35 `blk.*` model
    }

    // ---- `.quant` (QuantReader) ----
    reader_ = new (std::nothrow) QuantReader(quant_path);
    if (!reader_ || !reader_->valid())
        return fail();

    // Wire-carrying `.quant`: Q2_0 payloads live only in the QW01
    // section (zero native blocks). Register them for GGUF-style
    // streamed decode over the mapping before the blk.* detection.
    if ((reader_->header().flags & 0x2u) != 0 && try_load_wire_section()) {
        // fall through to blk detection below (has() now sees wire tensors)
    }

    // Folded-basis native `.quant` (FHM1 config): register streaming
    // un-rotation exactly like GGUF/wire loads, then fall through.
    if ((reader_->header().flags & QUANT_FLAG_HADAMARD_FOLDED) != 0) {
        if (!parse_folded_config(reader_->read_config()))
            return fail();
        folded_native_ = true;
    }

    // Detect qwen35 GGUF `blk.*` layout.
    if (has("token_embd.weight") && has("blk.0.attn_norm.weight") && has("output.weight")) {
        if (load_qwen35_blk()) {
            ok_ = true;
            return true;
        }
        return fail();
    }

    // ---- legacy `model.language_model.*` ----
    hid_ = HID;
    n_layer_ = LEGACY_LAYERS;
    n_full_ = LEGACY_LAYERS / 4;
    n_kv_heads_ = 4;
    head_dim_ = 256;
    if (!resolve("model.language_model.embed_tokens.weight", LEGACY_VOCAB, HID))
        return fail();
    if (!resolve("model.language_model.norm.weight", HID, HID))
        return fail();
    if (!resolve("lm_head.weight", LEGACY_VOCAB, HID))
        return fail();

    for (int L = 0; L < LEGACY_LAYERS; L++)
        if (!load_layer(L))
            return fail();
    vocab_ = LEGACY_VOCAB;

    Tensor t;
    char buf[256];
    const char * p = "model.language_model.layers.";
    A_log_.assign(LEGACY_LAYERS, {});
    dt_bias_.assign(LEGACY_LAYERS, {});
    conv_w_.assign(LEGACY_LAYERS, {});
    gnorm_w_.assign(LEGACY_LAYERS, {});
    qnorm_w_.assign(LEGACY_LAYERS, {});
    knorm_w_.assign(LEGACY_LAYERS, {});
    ln1_w_.assign(LEGACY_LAYERS, {});
    ln2_w_.assign(LEGACY_LAYERS, {});
    for (int L = 0; L < LEGACY_LAYERS; L++) {
        bool full = ((L + 1) % 4) == 0;
        if (full) {
            std::snprintf(buf, sizeof(buf), "%s%d.self_attn.q_norm.weight", p, L);
            t = reader_->read_tensor(buf);
            qnorm_w_[L].assign((const float *) t.data(), (const float *) t.data() + t.numel());
            std::snprintf(buf, sizeof(buf), "%s%d.self_attn.k_norm.weight", p, L);
            t = reader_->read_tensor(buf);
            knorm_w_[L].assign((const float *) t.data(), (const float *) t.data() + t.numel());
        } else {
            std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.A_log", p, L);
            t = reader_->read_tensor(buf);
            A_log_[L].assign((const float *) t.data(), (const float *) t.data() + t.numel());
            std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.dt_bias", p, L);
            t = reader_->read_tensor(buf);
            dt_bias_[L].assign((const float *) t.data(), (const float *) t.data() + t.numel());
            std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.norm.weight", p, L);
            t = reader_->read_tensor(buf);
            gnorm_w_[L].assign((const float *) t.data(), (const float *) t.data() + t.numel());
            std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.conv1d.weight", p, L);
            t = reader_->read_tensor(buf);
            conv_w_[L].assign((const float *) t.data(), (const float *) t.data() + t.numel());
        }
        std::snprintf(buf, sizeof(buf), "%s%d.input_layernorm.weight", p, L);
        t = reader_->read_tensor(buf);
        ln1_w_[L].assign((const float *) t.data(), (const float *) t.data() + t.numel());
        std::snprintf(buf, sizeof(buf), "%s%d.post_attention_layernorm.weight", p, L);
        t = reader_->read_tensor(buf);
        ln2_w_[L].assign((const float *) t.data(), (const float *) t.data() + t.numel());
    }
    t = reader_->read_tensor("model.language_model.norm.weight");
    final_norm_w_.assign((const float *) t.data(), (const float *) t.data() + t.numel());

    conv_state_.assign(LEGACY_LAYERS * 8192 * 3, 0.0f);
    gla_state_.assign(LEGACY_LAYERS * 32 * 128 * 128, 0.0f);
    kv_k_.assign(LEGACY_LAYERS * 4 * max_kv_ * 256, 0.0f);  // sized generously; full-attn subset used
    kv_v_.assign(LEGACY_LAYERS * 4 * max_kv_ * 256, 0.0f);
    h_.assign(HID, 0.0f);
    logits_.assign(vocab_, 0.0f);
    qkv_.assign(MAX_BATCH * 64 + 12288 + 12288, 0.0f);
    xb_.assign(MAX_BATCH * HID, 0.0f);
    ob_.assign(MAX_BATCH * (8192 + 1024 + 1024 + 4096), 0.0f);
    ga_.assign(MAX_BATCH * 12288, 0.0f);
    up_.assign(MAX_BATCH * 12288, 0.0f);
    tmp_.assign(MAX_BATCH * HID, 0.0f);
    scratch_ = new (std::nothrow) float[256];
    if (!scratch_)
        return fail();
    ok_ = true;
    return true;
}

// ---- qwen35 `blk.*` mode load ----
bool Qwen35Engine::load_qwen35_blk() {
    mode_blk_ = true;

    // hidden from attn_norm numel; ffn from ffn_up numel/hid; vocab from output numel/hid.
    uint64_t hid_n = numel_of("blk.0.attn_norm.weight");
    if (hid_n == 0 || hid_n % 256 != 0)
        return false;
    hid_ = (int) hid_n;
    if (hid_ % 256 != 0)
        return false;

    uint64_t ffn_n = numel_of("blk.0.ffn_up.weight");
    if (ffn_n == 0 || ffn_n % (uint64_t) hid_ != 0)
        return false;
    ffn_ = (int) (ffn_n / (uint64_t) hid_);

    uint64_t emb_n = numel_of("token_embd.weight");
    if (emb_n == 0 || emb_n % (uint64_t) hid_ != 0)
        return false;
    vocab_ = (int) (emb_n / (uint64_t) hid_);

    // count main layers `blk.N.attn_norm.weight`, excluding MTP `nextn` block.
    // full-attn interval 4 (qwen35.full_attention_interval); MTP block has attn_q -> full-attn but is NOT executed.
    n_layer_ = 0;
    while (has(blk(n_layer_, "attn_norm.weight")))
        n_layer_++;
    // main layers exclude trailing MTP `nextn` block(s): a `nextn.*` block is not a main layer.
    int main_layers = n_layer_;
    while (main_layers > 0 && has(blk(main_layers - 1, "nextn.eh_proj.weight")))
        main_layers--;
    n_layer_ = main_layers;
    if (n_layer_ <= 0)
        return false;
    // Debug hook (default off): QUANT_MAX_LAYERS=N truncates blk execution to
    // the first N layers for cheap partial-forward probes on 27B-class models.
    // Load still registers all layers; only the forward loop bound changes.
    if (const char * ml = getenv("QUANT_MAX_LAYERS")) {
        int v = atoi(ml);
        if (v > 0 && v < n_layer_) {
            std::fprintf(stderr, "qwen35_engine: QUANT_MAX_LAYERS=%d truncates %d -> %d layers (debug)\n", v, n_layer_,
                         v);
            n_layer_ = v;
        }
    }

    // full-attn interval + dims. `.quant` stores no shape + no KV; GGUF KVs
    // were read in load(); here we PREFER measured tensor-numel inference and
    // keep GGUF-KV/`.quant` values as fallback (never reset to hardcoded).
    const int full_attn_interval_saved = full_attn_interval_ > 0 ? full_attn_interval_ : 4;
    const int n_heads_saved = n_heads_, n_kv_heads_saved = n_kv_heads_, head_dim_saved = head_dim_;
    const int rope_dim_saved = rope_dim_;
    const float rope_theta_saved = rope_theta_;
    const float eps_saved = eps_;
    // (hardcoded qwen35 baseline ONLY if nothing was set by KV/`.quant`)
    if (n_heads_ <= 0)
        n_heads_ = 24;
    if (n_kv_heads_ <= 0)
        n_kv_heads_ = 4;
    if (head_dim_ <= 0)
        head_dim_ = 256;
    if (rope_dim_ <= 0)
        rope_dim_ = 64;
    if (rope_theta_ <= 0.0f)
        rope_theta_ = 1e7f;
    if (eps_ <= 0.0f)
        eps_ = 1e-6f;
    full_attn_interval_ = full_attn_interval_saved;
    (void) n_heads_saved;
    (void) n_kv_heads_saved;
    (void) head_dim_saved;
    (void) rope_dim_saved;
    (void) rope_theta_saved;
    (void) eps_saved;

    // infer full-attn count + head dims from attn_q/attn_k numel on a full layer.
    n_full_ = 0;
    int fullL = -1;
    for (int L = 0; L < n_layer_; L++) {
        if (has(blk(L, "attn_q.weight"))) {
            n_full_++;
            if (fullL < 0)
                fullL = L;
        }
    }
    if (fullL >= 0) {
        uint64_t q_n = numel_of(blk(fullL, "attn_q.weight"));        // n_heads*hd*2 (q+gate)
        uint64_t k_n = numel_of(blk(fullL, "attn_k.weight"));        // n_kv*hd
        uint64_t qn_n = numel_of(blk(fullL, "attn_q_norm.weight"));  // hd
        if (qn_n > 0)
            head_dim_ = (int) qn_n;
        // numel = hid * out. k_n=hid*n_kv*hd; q_n=hid*n_heads*hd*2. (GGUF dims also verify in resolve.)
        if (k_n > 0 && head_dim_ > 0 && hid_ > 0)
            n_kv_heads_ = (int) (k_n / ((uint64_t) hid_ * (uint64_t) head_dim_));
        if (q_n > 0 && head_dim_ > 0 && hid_ > 0)
            n_heads_ = (int) (q_n / ((uint64_t) hid_ * (uint64_t) head_dim_ * 2u));
        // infer interval from count, but keep GGUF-KV/`.quant` value if it divides evenly
        if (n_full_ > 0 && n_layer_ % n_full_ == 0) {
            int inferred = n_layer_ / n_full_;
            if (inferred >= 1)
                full_attn_interval_ = inferred;
        }
        if (full_attn_interval_ < 1)
            full_attn_interval_ = 4;
    }

    // GDN dims from ssm tensor numel + known qwen35 semantics.
    // attn_qkv numel = hid * conv_dim; conv_dim = key_dim*2 + value_dim.
    int gdnL = -1;
    for (int L = 0; L < n_layer_; L++)
        if (has(blk(L, "attn_qkv.weight"))) {
            gdnL = L;
            break;
        }
    // preserve GGUF-KV values; only fill if unset; inference refines.
    if (n_k_heads_ <= 0)
        n_k_heads_ = 16;
    if (n_v_heads_ <= 0)
        n_v_heads_ = 48;
    if (head_k_ <= 0)
        head_k_ = 128;
    if (head_v_ <= 0)
        head_v_ = 128;
    if (conv_kernel_ <= 0)
        conv_kernel_ = 4;
    if (gdnL >= 0) {
        uint64_t qkv_n = numel_of(blk(gdnL, "attn_qkv.weight"));     // hid * conv_dim
        uint64_t z_n = numel_of(blk(gdnL, "attn_gate.weight"));      // hid * value_dim
        uint64_t a_n = numel_of(blk(gdnL, "ssm_alpha.weight"));      // hid * n_v_heads
        uint64_t conv_n = numel_of(blk(gdnL, "ssm_conv1d.weight"));  // conv_kernel * conv_dim
        uint64_t norm_n = numel_of(blk(gdnL, "ssm_norm.weight"));    // head_v
        uint64_t out_n = numel_of(blk(gdnL, "ssm_out.weight"));      // value_dim * hid
        if (a_n > 0 && hid_ > 0)
            n_v_heads_ = (int) (a_n / (uint64_t) hid_);
        if (z_n > 0 && hid_ > 0 && head_v_ > 0) {
            uint64_t value_dim = z_n / (uint64_t) hid_;
            if (n_v_heads_ > 0)
                head_v_ = (int) (value_dim / (uint64_t) n_v_heads_);
        }
        if (conv_n > 0) { /* conv_dim known below */
        }
        uint64_t conv_dim = 0;
        if (qkv_n > 0 && hid_ > 0)
            conv_dim = qkv_n / (uint64_t) hid_;
        // key_dim*2 + value_dim = conv_dim; value_dim = n_v_heads*head_v; key_dim = n_k_heads*head_k
        ssm_inner_ = n_v_heads_ * head_v_;
        uint64_t key_dim2 = conv_dim > (uint64_t) ssm_inner_ ? conv_dim - (uint64_t) ssm_inner_ : 0;  // 2*key_dim
        int key_dim = (int) (key_dim2 / 2);
        if (head_k_ > 0 && key_dim > 0)
            n_k_heads_ = key_dim / head_k_;
        conv_dim_ = (int) conv_dim;
        // conv_kernel from conv_n / conv_dim
        if (conv_dim > 0 && conv_n >= conv_dim)
            conv_kernel_ = (int) (conv_n / conv_dim);
        (void) out_n;
    } else {
        ssm_inner_ = n_v_heads_ * head_v_;
        conv_dim_ = n_k_heads_ * head_k_ * 2 + ssm_inner_;
    }

    // register tensors
    if (!resolve("token_embd.weight", vocab_, hid_))
        return false;
    if (!resolve("output.weight", vocab_, hid_))
        return false;
    // output_norm + per-layer small tensors read separately (read_tensor), but also register norm via read.

    const int nk = n_k_heads_, nv = n_v_heads_;
    const int key_dim = nk * head_k_;
    const int conv_dim = key_dim * 2 + nv * head_v_;
    conv_dim_ = conv_dim;
    ssm_inner_ = nv * head_v_;

    ln1_w_.assign(n_layer_, {});
    ln2_w_.assign(n_layer_, {});
    ssm_a_.assign(n_layer_, {});
    ssm_dt_.assign(n_layer_, {});
    ssm_conv_.assign(n_layer_, {});
    ssm_norm_.assign(n_layer_, {});
    blk_qnorm_.assign(n_layer_, {});
    blk_knorm_.assign(n_layer_, {});

    for (int L = 0; L < n_layer_; L++) {
        // norms are read_tensor; not resolve()'d (may be Q_32 but small). Validate presence via has().
        if (!has(blk(L, "attn_norm.weight"))) {
            std::fprintf(stderr, "qwen35_engine: missing %s\n", blk(L, "attn_norm.weight").c_str());
            return false;
        }
        if (!has(blk(L, "post_attention_norm.weight"))) {
            std::fprintf(stderr, "qwen35_engine: missing %s\n", blk(L, "post_attention_norm.weight").c_str());
            return false;
        }
        if (!resolve(blk(L, "ffn_gate.weight"), ffn_, hid_))
            return false;
        if (!resolve(blk(L, "ffn_up.weight"), ffn_, hid_))
            return false;
        if (!resolve(blk(L, "ffn_down.weight"), hid_, ffn_))
            return false;

        bool full = (((L + 1) % full_attn_interval_) == 0);
        if (full) {
            if (!resolve(blk(L, "attn_q.weight"), n_heads_ * head_dim_ * 2, hid_))
                return false;
            if (!resolve(blk(L, "attn_k.weight"), n_kv_heads_ * head_dim_, hid_))
                return false;
            if (!resolve(blk(L, "attn_v.weight"), n_kv_heads_ * head_dim_, hid_))
                return false;
            if (!resolve(blk(L, "attn_output.weight"), hid_, n_heads_ * head_dim_))
                return false;
            if (!has(blk(L, "attn_q_norm.weight")))
                return false;
            if (!has(blk(L, "attn_k_norm.weight")))
                return false;
        } else {
            if (!resolve(blk(L, "attn_qkv.weight"), conv_dim, hid_))
                return false;
            if (!resolve(blk(L, "attn_gate.weight"), ssm_inner_, hid_))
                return false;
            if (!resolve(blk(L, "ssm_alpha.weight"), nv, hid_))
                return false;
            if (!resolve(blk(L, "ssm_beta.weight"), nv, hid_))
                return false;
            if (!resolve(blk(L, "ssm_out.weight"), hid_, ssm_inner_))
                return false;
            if (!has(blk(L, "ssm_a")))
                return false;
            if (!has(blk(L, "ssm_dt.bias")))
                return false;
            if (!has(blk(L, "ssm_norm.weight")))
                return false;
            if (!has(blk(L, "ssm_conv1d.weight")))
                return false;
        }

        // load small constants
        load_const(blk(L, "attn_norm.weight"), ln1_w_[L]);
        load_const(blk(L, "post_attention_norm.weight"), ln2_w_[L]);
        if (full) {
            load_const(blk(L, "attn_q_norm.weight"), blk_qnorm_[L]);
            load_const(blk(L, "attn_k_norm.weight"), blk_knorm_[L]);
        } else {
            load_const(blk(L, "ssm_a"), ssm_a_[L]);
            load_const(blk(L, "ssm_dt.bias"), ssm_dt_[L]);
            load_const(blk(L, "ssm_norm.weight"), ssm_norm_[L]);
            load_const(blk(L, "ssm_conv1d.weight"), ssm_conv_[L]);
        }
    }
    load_const("output_norm.weight", final_norm_w_);

    // state buffers
    conv_state_.assign((size_t) n_layer_ * conv_dim_ * (conv_kernel_ - 1), 0.0f);
    gla_state_.assign((size_t) n_layer_ * nv * head_k_ * head_v_, 0.0f);
    kv_k_.assign((size_t) n_full_ * n_kv_heads_ * max_kv_ * head_dim_, 0.0f);
    kv_v_.assign((size_t) n_full_ * n_kv_heads_ * max_kv_ * head_dim_, 0.0f);

    h_.assign(hid_, 0.0f);
    logits_.assign(vocab_, 0.0f);
    tmp_.assign(MAX_BATCH * hid_, 0.0f);
    xb_.assign(MAX_BATCH * hid_, 0.0f);
    ob_.assign(MAX_BATCH * (std::max(ffn_, std::max(n_heads_ * head_dim_ * 2, conv_dim_)) + ssm_inner_ + 64), 0.0f);
    ga_.assign(MAX_BATCH * ffn_, 0.0f);
    up_.assign(MAX_BATCH * ffn_, 0.0f);
    {
        int qkv_need =
            std::max(conv_dim_ + ssm_inner_ + 2 * nv, 2 * n_heads_ * head_dim_ + 2 * n_kv_heads_ * head_dim_) + 64;
        qkv_.assign(MAX_BATCH * qkv_need, 0.0f);
    }
    trace_.assign((size_t) n_layer_ * hid_, 0.0f);
    last_h_.assign(hid_, 0.0f);
    scratch_ = new (std::nothrow) float[256];
    if (!scratch_)
        return false;

    std::fprintf(
        stderr,
        "qwen35_engine: blk.* qwen35 mode hid=%d layers=%d full=%d vocab=%d ffn=%d heads=%d kv=%d hd=%d rope=%d "
        "gdn inner=%d nk=%d nv=%d hk=%d hv=%d conv=%d/%d\n",
        hid_, n_layer_, n_full_, vocab_, ffn_, n_heads_, n_kv_heads_, head_dim_, rope_dim_, ssm_inner_, n_k_heads_,
        n_v_heads_, head_k_, head_v_, conv_kernel_, conv_dim_);
    return true;
}

void Qwen35Engine::reset() {
    std::fill(conv_state_.begin(), conv_state_.end(), 0.0f);
    std::fill(gla_state_.begin(), gla_state_.end(), 0.0f);
    std::fill(kv_k_.begin(), kv_k_.end(), 0.0f);
    std::fill(kv_v_.begin(), kv_v_.end(), 0.0f);
    pos_ = 0;
}

// ================= legacy GLA (unchanged math) =================
void Qwen35Engine::gla_step(int L, const float * x, float * y) {
    char buf[256];
    const char * p = "model.language_model.layers.";
    std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.in_proj_qkv.weight", p, L);
    gemm(*th(buf), x, qkv_.data(), 1);
    std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.in_proj_z.weight", p, L);
    gemm(*th(buf), x, qkv_.data() + 8192, 1);
    std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.in_proj_a.weight", p, L);
    gemm(*th(buf), x, tmp_.data(), 1);
    std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.in_proj_b.weight", p, L);
    gemm(*th(buf), x, tmp_.data() + 64, 1);

    const float * wa = tmp_.data();
    const float * wb = tmp_.data() + 64;
    const float * zz = qkv_.data() + 8192;
    const float * alog = A_log_[L].data();
    const float * dti = dt_bias_[L].data();
    const float * cw = conv_w_[L].data();
    float * cs = conv_state_.data() + (size_t) L * 8192 * 3;

    float * qkv = qkv_.data();
    for (int c = 0; c < 8192; c++) {
        const float * w = cw + (size_t) c * 4;
        float v = w[0] * cs[c * 3] + w[1] * cs[c * 3 + 1] + w[2] * cs[c * 3 + 2] + w[3] * qkv[c];
        cs[c * 3] = cs[c * 3 + 1];
        cs[c * 3 + 1] = cs[c * 3 + 2];
        cs[c * 3 + 2] = qkv[c];
        qkv[c] = siluf(v);
    }

    float qa[32][128], ka[32][128], va[32][128];
    for (int h = 0; h < 16; h++)
        for (int d = 0; d < 128; d++) {
            float qv = qkv[(size_t) h * 128 + d];
            float kv = qkv[2048 + (size_t) h * 128 + d];
            qa[h][d] = qa[h + 16][d] = qv;
            ka[h][d] = ka[h + 16][d] = kv;
        }
    for (int h = 0; h < 32; h++)
        for (int d = 0; d < 128; d++)
            va[h][d] = qkv[4096 + (size_t) h * 128 + d];

    float beta[32], g[32];
    for (int h = 0; h < 32; h++) {
        beta[h] = sigmoidf(wb[h]);
        g[h] = -std::exp(alog[h]) * softplusf(wa[h] + dti[h]);
    }

    const float inv = 1.0f / std::sqrt(128.0f);
    for (int h = 0; h < 32; h++) {
        float sq = 0.0f, sk = 0.0f;
        for (int d = 0; d < 128; d++) {
            sq += qa[h][d] * qa[h][d];
            sk += ka[h][d] * ka[h][d];
        }
        float rq = inv / std::sqrt(sq + 1e-6f);
        float rk = 1.0f / std::sqrt(sk + 1e-6f);
        for (int d = 0; d < 128; d++) {
            qa[h][d] *= rq;
            ka[h][d] *= rk;
        }
    }

    float * st = gla_state_.data() + (size_t) L * 32 * 128 * 128;
    for (int h = 0; h < 32; h++) {
        float e = std::exp(g[h]);
        float * st_h = st + (size_t) h * 128 * 128;
        for (int j = 0; j < 128; j++)
            for (int v = 0; v < 128; v++)
                st_h[(size_t) j * 128 + v] *= e;
        float kv_mem[128], delta[128], out[128];
        for (int v = 0; v < 128; v++) {
            float a = 0.0f;
            for (int j = 0; j < 128; j++)
                a += st_h[(size_t) j * 128 + v] * ka[h][j];
            kv_mem[v] = a;
        }
        for (int v = 0; v < 128; v++)
            delta[v] = (va[h][v] - kv_mem[v]) * beta[h];
        for (int j = 0; j < 128; j++)
            for (int v = 0; v < 128; v++)
                st_h[(size_t) j * 128 + v] += ka[h][j] * delta[v];
        for (int v = 0; v < 128; v++) {
            float a = 0.0f;
            for (int j = 0; j < 128; j++)
                a += st_h[(size_t) j * 128 + v] * qa[h][j];
            out[v] = a;
        }
        float ms = 0.0f;
        for (int v = 0; v < 128; v++)
            ms += out[v] * out[v];
        float r = 1.0f / std::sqrt(ms / 128.0f + 1e-6f);
        const float * gw = gnorm_w_[L].data();
        for (int v = 0; v < 128; v++)
            qkv[4096 + (size_t) h * 128 + v] = gw[v] * (out[v] * r) * siluf(zz[(size_t) h * 128 + v]);
    }
    std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.out_proj.weight", p, L);
    gemm(*th(buf), qkv + 4096, y, 1);
}

void Qwen35Engine::gla_prefill(
    int L, const float * qkv_vec, const float * z_vec, const float * a_vec, const float * b_vec, float * y) {
    const float * alog = A_log_[L].data();
    const float * dti = dt_bias_[L].data();
    const float * cw = conv_w_[L].data();
    float * cs = conv_state_.data() + (size_t) L * 8192 * 3;
    float qkv[8192];
    std::memcpy(qkv, qkv_vec, 8192 * 4);
    for (int c = 0; c < 8192; c++) {
        const float * w = cw + (size_t) c * 4;
        float v = w[0] * cs[c * 3] + w[1] * cs[c * 3 + 1] + w[2] * cs[c * 3 + 2] + w[3] * qkv[c];
        cs[c * 3] = cs[c * 3 + 1];
        cs[c * 3 + 1] = cs[c * 3 + 2];
        cs[c * 3 + 2] = qkv[c];
        qkv[c] = siluf(v);
    }
    float qa[32][128], ka[32][128], va[32][128];
    for (int h = 0; h < 16; h++)
        for (int d = 0; d < 128; d++) {
            float qv = qkv[(size_t) h * 128 + d];
            float kv = qkv[2048 + (size_t) h * 128 + d];
            qa[h][d] = qa[h + 16][d] = qv;
            ka[h][d] = ka[h + 16][d] = kv;
        }
    for (int h = 0; h < 32; h++)
        for (int d = 0; d < 128; d++)
            va[h][d] = qkv[4096 + (size_t) h * 128 + d];
    float beta[32], g[32];
    for (int h = 0; h < 32; h++) {
        beta[h] = sigmoidf(b_vec[h]);
        g[h] = -std::exp(alog[h]) * softplusf(a_vec[h] + dti[h]);
    }
    const float inv = 1.0f / std::sqrt(128.0f);
    for (int h = 0; h < 32; h++) {
        float sq = 0.0f, sk = 0.0f;
        for (int d = 0; d < 128; d++) {
            sq += qa[h][d] * qa[h][d];
            sk += ka[h][d] * ka[h][d];
        }
        float rq = inv / std::sqrt(sq + 1e-6f);
        float rk = 1.0f / std::sqrt(sk + 1e-6f);
        for (int d = 0; d < 128; d++) {
            qa[h][d] *= rq;
            ka[h][d] *= rk;
        }
    }
    float * st = gla_state_.data() + (size_t) L * 32 * 128 * 128;
    for (int h = 0; h < 32; h++) {
        float e = std::exp(g[h]);
        float * st_h = st + (size_t) h * 128 * 128;
        for (int j = 0; j < 128; j++)
            for (int v = 0; v < 128; v++)
                st_h[(size_t) j * 128 + v] *= e;
        float kv_mem[128], delta[128], out[128];
        for (int v = 0; v < 128; v++) {
            float a = 0.0f;
            for (int j = 0; j < 128; j++)
                a += st_h[(size_t) j * 128 + v] * ka[h][j];
            kv_mem[v] = a;
        }
        for (int v = 0; v < 128; v++)
            delta[v] = (va[h][v] - kv_mem[v]) * beta[h];
        for (int j = 0; j < 128; j++)
            for (int v = 0; v < 128; v++)
                st_h[(size_t) j * 128 + v] += ka[h][j] * delta[v];
        for (int v = 0; v < 128; v++) {
            float a = 0.0f;
            for (int j = 0; j < 128; j++)
                a += st_h[(size_t) j * 128 + v] * qa[h][j];
            out[v] = a;
        }
        float ms = 0.0f;
        for (int v = 0; v < 128; v++)
            ms += out[v] * out[v];
        float r = 1.0f / std::sqrt(ms / 128.0f + 1e-6f);
        const float * gw = gnorm_w_[L].data();
        for (int v = 0; v < 128; v++)
            y[(size_t) h * 128 + v] = gw[v] * (out[v] * r) * siluf(z_vec[(size_t) h * 128 + v]);
    }
}

void Qwen35Engine::attn_step(int L, const float * x, float * y, int pos) {
    char buf[256];
    const char * p = "model.language_model.layers.";
    std::snprintf(buf, sizeof(buf), "%s%d.self_attn.q_proj.weight", p, L);
    gemm(*th(buf), x, qkv_.data(), 1);
    std::snprintf(buf, sizeof(buf), "%s%d.self_attn.k_proj.weight", p, L);
    gemm(*th(buf), x, qkv_.data() + 8192, 1);
    std::snprintf(buf, sizeof(buf), "%s%d.self_attn.v_proj.weight", p, L);
    gemm(*th(buf), x, qkv_.data() + 8192 + 1024, 1);
    const float * qg = qkv_.data();
    const float * kg = qkv_.data() + 8192;
    const float * vg = qkv_.data() + 8192 + 1024;
    const float * qw = qnorm_w_[L].data();
    const float * kw = knorm_w_[L].data();
    float qq[16][256], kk[4][256], vv[4][256], gate[16][256];
    for (int h = 0; h < 16; h++) {
        float ms = 0.0f;
        for (int d = 0; d < 256; d++)
            ms += qg[(size_t) h * 256 + d] * qg[(size_t) h * 256 + d];
        float r = 1.0f / std::sqrt(ms / 256.0f + 1e-6f);
        for (int d = 0; d < 256; d++) {
            qq[h][d] = qg[(size_t) h * 256 + d] * r * (1.0f + qw[d]);
            gate[h][d] = qg[4096 + (size_t) h * 256 + d];
        }
    }
    for (int h = 0; h < 4; h++) {
        float ms = 0.0f;
        for (int d = 0; d < 256; d++)
            ms += kg[(size_t) h * 256 + d] * kg[(size_t) h * 256 + d];
        float r = 1.0f / std::sqrt(ms / 256.0f + 1e-6f);
        for (int d = 0; d < 256; d++) {
            kk[h][d] = kg[(size_t) h * 256 + d] * r * (1.0f + kw[d]);
            vv[h][d] = vg[(size_t) h * 256 + d];
        }
    }
    float cosv[64], sinv[64];
    {
        const float theta = 1e7f;
        for (int i = 0; i < 32; i++) {
            float fr = (float) pos / std::pow(theta, 2.0f * i / 64.0f);
            cosv[i] = std::cos(fr);
            sinv[i] = std::sin(fr);
            cosv[i + 32] = cosv[i];
            sinv[i + 32] = sinv[i];
        }
    }
    for (int h = 0; h < 16; h++)
        for (int i = 0; i < 32; i++) {
            float a = qq[h][i], b = qq[h][i + 32];
            qq[h][i] = a * cosv[i] - b * sinv[i];
            qq[h][i + 32] = a * sinv[i] + b * cosv[i];
        }
    for (int h = 0; h < 4; h++)
        for (int i = 0; i < 32; i++) {
            float a = kk[h][i], b = kk[h][i + 32];
            kk[h][i] = a * cosv[i] - b * sinv[i];
            kk[h][i + 32] = a * sinv[i] + b * cosv[i];
        }
    int li = (L - 3) / 4;
    float * kc = kv_k_.data() + ((size_t) li * 4) * max_kv_ * 256;
    float * vc = kv_v_.data() + ((size_t) li * 4) * max_kv_ * 256;
    for (int h = 0; h < 4; h++) {
        std::memcpy(kc + ((size_t) h * max_kv_ + pos) * 256, kk[h], 256 * 4);
        std::memcpy(vc + ((size_t) h * max_kv_ + pos) * 256, vv[h], 256 * 4);
    }
    const float scale = 1.0f / std::sqrt(256.0f);
    float attn[4096], out[16][256];
    for (int h = 0; h < 16; h++) {
        int kvh = h / 4;
        const float * kbase = kc + (size_t) kvh * max_kv_ * 256;
        const float * vbase = vc + (size_t) kvh * max_kv_ * 256;
        float mx = -1e30f;
        for (int t = 0; t <= pos; t++) {
            const float * kt = kbase + (size_t) t * 256;
            float s = 0.0f;
            for (int d = 0; d < 256; d++)
                s += qq[h][d] * kt[d];
            attn[t] = s * scale;
            if (attn[t] > mx)
                mx = attn[t];
        }
        float sum = 0.0f;
        for (int t = 0; t <= pos; t++) {
            attn[t] = std::exp(attn[t] - mx);
            sum += attn[t];
        }
        float inv = 1.0f / sum;
        for (int d = 0; d < 256; d++) {
            float a = 0.0f;
            for (int t = 0; t <= pos; t++)
                a += attn[t] * inv * vbase[(size_t) t * 256 + d];
            out[h][d] = a;
        }
    }
    for (int h = 0; h < 16; h++)
        for (int d = 0; d < 256; d++)
            qkv_[(size_t) h * 256 + d] = out[h][d] * sigmoidf(gate[h][d]);
    std::snprintf(buf, sizeof(buf), "%s%d.self_attn.o_proj.weight", p, L);
    gemm(*th(buf), qkv_.data(), y, 1);
}

void Qwen35Engine::attn_prefill(int L, const float * qvec, const float * kvec, const float * vvec, int pos, float * y) {
    const float * qw = qnorm_w_[L].data();
    const float * kw = knorm_w_[L].data();
    float qq[16][256], kk[4][256], vv[4][256], gate[16][256];
    for (int h = 0; h < 16; h++) {
        float ms = 0.0f;
        for (int d = 0; d < 256; d++)
            ms += qvec[(size_t) h * 256 + d] * qvec[(size_t) h * 256 + d];
        float r = 1.0f / std::sqrt(ms / 256.0f + 1e-6f);
        for (int d = 0; d < 256; d++) {
            qq[h][d] = qvec[(size_t) h * 256 + d] * r * (1.0f + qw[d]);
            gate[h][d] = qvec[4096 + (size_t) h * 256 + d];
        }
    }
    for (int h = 0; h < 4; h++) {
        float ms = 0.0f;
        for (int d = 0; d < 256; d++)
            ms += kvec[(size_t) h * 256 + d] * kvec[(size_t) h * 256 + d];
        float r = 1.0f / std::sqrt(ms / 256.0f + 1e-6f);
        for (int d = 0; d < 256; d++) {
            kk[h][d] = kvec[(size_t) h * 256 + d] * r * (1.0f + kw[d]);
            vv[h][d] = vvec[(size_t) h * 256 + d];
        }
    }
    float cosv[64], sinv[64];
    {
        const float theta = 1e7f;
        for (int i = 0; i < 32; i++) {
            float fr = (float) pos / std::pow(theta, 2.0f * i / 64.0f);
            cosv[i] = std::cos(fr);
            sinv[i] = std::sin(fr);
            cosv[i + 32] = cosv[i];
            sinv[i + 32] = sinv[i];
        }
    }
    for (int h = 0; h < 16; h++)
        for (int i = 0; i < 32; i++) {
            float a = qq[h][i], b = qq[h][i + 32];
            qq[h][i] = a * cosv[i] - b * sinv[i];
            qq[h][i + 32] = a * sinv[i] + b * cosv[i];
        }
    for (int h = 0; h < 4; h++)
        for (int i = 0; i < 32; i++) {
            float a = kk[h][i], b = kk[h][i + 32];
            kk[h][i] = a * cosv[i] - b * sinv[i];
            kk[h][i + 32] = a * sinv[i] + b * cosv[i];
        }
    int li = (L - 3) / 4;
    float * kc = kv_k_.data() + ((size_t) li * 4) * max_kv_ * 256;
    float * vc = kv_v_.data() + ((size_t) li * 4) * max_kv_ * 256;
    for (int h = 0; h < 4; h++) {
        std::memcpy(kc + ((size_t) h * max_kv_ + pos) * 256, kk[h], 256 * 4);
        std::memcpy(vc + ((size_t) h * max_kv_ + pos) * 256, vv[h], 256 * 4);
    }
    const float scale = 1.0f / std::sqrt(256.0f);
    float attn[4096];
    for (int h = 0; h < 16; h++) {
        int kvh = h / 4;
        const float * kbase = kc + (size_t) kvh * max_kv_ * 256;
        const float * vbase = vc + (size_t) kvh * max_kv_ * 256;
        float mx = -1e30f;
        for (int t = 0; t <= pos; t++) {
            const float * kt = kbase + (size_t) t * 256;
            float s = 0.0f;
            for (int d = 0; d < 256; d++)
                s += qq[h][d] * kt[d];
            attn[t] = s * scale;
            if (attn[t] > mx)
                mx = attn[t];
        }
        float sum = 0.0f;
        for (int t = 0; t <= pos; t++) {
            attn[t] = std::exp(attn[t] - mx);
            sum += attn[t];
        }
        float inv = 1.0f / sum;
        for (int d = 0; d < 256; d++) {
            float a = 0.0f;
            for (int t = 0; t <= pos; t++)
                a += attn[t] * inv * vbase[(size_t) t * 256 + d];
            y[(size_t) h * 256 + d] = a * sigmoidf(gate[h][d]);
        }
    }
}

void Qwen35Engine::mlp_step(int L, const float * x, float * y) {
    char buf[256];
    const char * p = "model.language_model.layers.";
    std::snprintf(buf, sizeof(buf), "%s%d.mlp.gate_proj.weight", p, L);
    gemm(*th(buf), x, qkv_.data(), 1);
    std::snprintf(buf, sizeof(buf), "%s%d.mlp.up_proj.weight", p, L);
    gemm(*th(buf), x, qkv_.data() + 12288, 1);
    for (int i = 0; i < 12288; i++)
        qkv_[i] = siluf(qkv_[i]) * qkv_[12288 + i];
    std::snprintf(buf, sizeof(buf), "%s%d.mlp.down_proj.weight", p, L);
    gemm(*th(buf), qkv_.data(), y, 1);
}

void Qwen35Engine::run_logits(const float * h) {
    gemm(th_.at("lm_head.weight"), h, logits_.data(), 1);
}

void Qwen35Engine::prefill(const std::vector<int> & ids) {
    if (mode_blk_) {
        prefill_blk(ids);
        return;
    }
    const int HIDL = HID;
    const Th & emb = th_.at("model.language_model.embed_tokens.weight");
    size_t i = 0;
    const size_t n = ids.size();
    while (i < n) {
        int B = (int) std::min((size_t) MAX_BATCH, n - i);
        float * X = xb_.data();
        for (int b = 0; b < B; b++) {
            int tok = ids[i + (size_t) b];
            float * row = X + (size_t) b * HIDL;
            for (int blk = 0; blk < 16; blk++)
                decode_block(*reader_, emb.start + (uint32_t) tok * 16 + (uint32_t) blk, 256, row + (size_t) blk * 256);
        }
        for (int L = 0; L < LEGACY_LAYERS; L++) {
            char buf[256];
            const char * p = "model.language_model.layers.";
            bool full = ((L + 1) % 4) == 0;
            for (int b = 0; b < B; b++)
                rmsnorm(tmp_.data() + (size_t) b * HIDL, X + (size_t) b * HIDL, ln1_w_[L].data(), HIDL);
            if (full) {
                std::snprintf(buf, sizeof(buf), "%s%d.self_attn.q_proj.weight", p, L);
                gemm(*th(buf), tmp_.data(), ob_.data(), B);
                std::snprintf(buf, sizeof(buf), "%s%d.self_attn.k_proj.weight", p, L);
                gemm(*th(buf), tmp_.data(), ob_.data() + (size_t) B * 8192, B);
                std::snprintf(buf, sizeof(buf), "%s%d.self_attn.v_proj.weight", p, L);
                gemm(*th(buf), tmp_.data(), ob_.data() + (size_t) B * (8192 + 1024), B);
                float * outb = ob_.data() + (size_t) B * (8192 + 1024 + 1024);
                for (int b = 0; b < B; b++)
                    attn_prefill(L, ob_.data() + (size_t) b * 8192, ob_.data() + (size_t) B * 8192 + (size_t) b * 1024,
                                 ob_.data() + (size_t) B * (8192 + 1024) + (size_t) b * 1024, (int) pos_ + b,
                                 outb + (size_t) b * HIDL);
                std::snprintf(buf, sizeof(buf), "%s%d.self_attn.o_proj.weight", p, L);
                gemm(*th(buf), outb, tmp_.data(), B);
            } else {
                std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.in_proj_qkv.weight", p, L);
                gemm(*th(buf), tmp_.data(), ob_.data(), B);
                std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.in_proj_z.weight", p, L);
                gemm(*th(buf), tmp_.data(), ob_.data() + (size_t) B * 8192, B);
                std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.in_proj_a.weight", p, L);
                gemm(*th(buf), tmp_.data(), qkv_.data(), B);
                std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.in_proj_b.weight", p, L);
                gemm(*th(buf), tmp_.data(), qkv_.data() + (size_t) B * 32, B);
                for (int b = 0; b < B; b++)
                    gla_prefill(L, ob_.data() + (size_t) b * 8192, ob_.data() + (size_t) B * 8192 + (size_t) b * 4096,
                                qkv_.data() + (size_t) b * 32, qkv_.data() + (size_t) B * 32 + (size_t) b * 32,
                                tmp_.data() + (size_t) b * HIDL);
                std::snprintf(buf, sizeof(buf), "%s%d.linear_attn.out_proj.weight", p, L);
                gemm(*th(buf), tmp_.data(), ob_.data(), B);
            }
            const float * src = full ? tmp_.data() : ob_.data();
            for (int b = 0; b < B; b++) {
                float * hb = X + (size_t) b * HIDL;
                const float * s = src + (size_t) b * HIDL;
                for (int d = 0; d < HIDL; d++)
                    hb[d] += s[d];
            }
            if (trace_.size() != (size_t) LEGACY_LAYERS * HIDL)
                trace_.assign((size_t) LEGACY_LAYERS * HIDL, 0.0f);
            std::memcpy(trace_.data() + (size_t) L * HIDL, X + (size_t) (B - 1) * HIDL, HIDL * 4);
            for (int b = 0; b < B; b++)
                rmsnorm(tmp_.data() + (size_t) b * HIDL, X + (size_t) b * HIDL, ln2_w_[L].data(), HIDL);
            std::snprintf(buf, sizeof(buf), "%s%d.mlp.gate_proj.weight", p, L);
            gemm(*th(buf), tmp_.data(), ga_.data(), B);
            std::snprintf(buf, sizeof(buf), "%s%d.mlp.up_proj.weight", p, L);
            gemm(*th(buf), tmp_.data(), up_.data(), B);
            for (int i = 0; i < B * 12288; i++)
                ga_[i] = siluf(ga_[i]) * up_[i];
            std::snprintf(buf, sizeof(buf), "%s%d.mlp.down_proj.weight", p, L);
            gemm(*th(buf), ga_.data(), ob_.data(), B);
            for (int b = 0; b < B; b++) {
                float * hb = X + (size_t) b * HIDL;
                const float * m = ob_.data() + (size_t) b * HIDL;
                for (int d = 0; d < HIDL; d++)
                    hb[d] += m[d];
            }
        }
        for (int b = 0; b < B; b++)
            rmsnorm(tmp_.data() + (size_t) b * HIDL, X + (size_t) b * HIDL, final_norm_w_.data(), HIDL);
        if (last_h_.size() != (size_t) HIDL)
            last_h_.assign(HIDL, 0.0f);
        std::memcpy(last_h_.data(), tmp_.data(), HIDL * 4);
        gemm(th_.at("lm_head.weight"), tmp_.data() + (size_t) (B - 1) * HIDL, logits_.data(), 1);
        pos_ += (size_t) B;
        i += (size_t) B;
    }
}

void Qwen35Engine::append_token(int id) {
    if (mode_blk_) {
        append_token_blk(id);
        return;
    }
    const int HIDL = HID;
    const Th & emb = th_.at("model.language_model.embed_tokens.weight");
    for (int blk = 0; blk < 16; blk++)
        decode_block(*reader_, emb.start + (uint32_t) id * 16 + (uint32_t) blk, 256, h_.data() + (size_t) blk * 256);
    for (int L = 0; L < LEGACY_LAYERS; L++) {
        rmsnorm(tmp_.data(), h_.data(), ln1_w_[L].data(), HIDL);
        if (((L + 1) % 4) == 0)
            attn_step(L, tmp_.data(), ob_.data(), (int) pos_);
        else
            gla_step(L, tmp_.data(), ob_.data());
        for (int d = 0; d < HIDL; d++)
            h_[d] += ob_[d];
        if (trace_.size() != (size_t) LEGACY_LAYERS * HIDL)
            trace_.assign((size_t) LEGACY_LAYERS * HIDL, 0.0f);
        std::memcpy(trace_.data() + (size_t) L * HIDL, h_.data(), HIDL * 4);
        rmsnorm(tmp_.data(), h_.data(), ln2_w_[L].data(), HIDL);
        mlp_step(L, tmp_.data(), ob_.data());
        for (int d = 0; d < HIDL; d++)
            h_[d] += ob_[d];
    }
    rmsnorm(tmp_.data(), h_.data(), final_norm_w_.data(), HIDL);
    run_logits(tmp_.data());
    if (last_h_.size() != (size_t) HIDL)
        last_h_.assign(HIDL, 0.0f);
    std::memcpy(last_h_.data(), tmp_.data(), HIDL * 4);
    pos_++;
}

// ================= qwen35 `blk.*` mode =================
void Qwen35Engine::blk_embed(int id, float * out) {
    const Th & emb = th_.at("token_embd.weight");
    const int bw = emb.blk_w ? (int) emb.blk_w : 256;  // 256 `.quant`; 64 GGUF Q2_0
    const int per_row = hid_ / bw;
    uint32_t tok = (id < 0) ? 0u : (uint32_t) id;
    if (tok >= (uint32_t) vocab_)
        tok = 0;
    if (!emb.gguf && (uint64_t) tok * per_row + per_row > emb.count)
        tok = 0;
    for (int blk = 0; blk < per_row; blk++)
        decode_one(emb, (uint64_t) tok * (uint64_t) per_row + (uint64_t) blk, bw, out + (size_t) blk * (size_t) bw);
    // Inverse-kind tensor: restore primal basis per row when fused metadata present.
    if ((emb.gguf || folded_native_) && gguf_hadamard_ && hd_inverse_tensor("token_embd.weight"))
        unrotate_row(out, (uint32_t) hid_, "token_embd.weight");
}

void Qwen35Engine::blk_mlp_step(int L, const float * x, float * y) {
    const int F = ffn_, H = hid_;
    // reuse scratch `ga_/up_`; single-token B=1
    gemm(*th(blk(L, "ffn_gate.weight")), x, ga_.data(), 1);
    gemm(*th(blk(L, "ffn_up.weight")), x, up_.data(), 1);
    for (int i = 0; i < F; i++)
        ga_[i] = siluf(ga_[i]) * up_[i];
    if (getenv("QUANT_TRACE_LAYERS") && L == 0) {
        double ms = 0.0;
        float mx = 0.0f;
        for (int i = 0; i < F; i++) {
            float v = ga_[i];
            ms += (double) v * v;
            float av = std::fabs(v);
            if (av > mx)
                mx = av;
        }
        std::fprintf(stderr, "[stage] mlp gate0=%.4f up0=%.4f mid0=%.4f midmax=%.4f midrms=%.4f x0=%.4f\n",
                     ga_.data()[0] / (up_.data()[0] != 0 ? 1.0f : 1.0f), up_.data()[0], ga_.data()[0], mx,
                     std::sqrt(ms / F), x[0]);
    }
    gemm(*th(blk(L, "ffn_down.weight")), ga_.data(), y, 1);
    (void) H;
}

// GDN single-token step for qwen35 `blk.*`. Matches reference qwen35 GDN:
// conv(k=4,kernel-major)+silu; split q/k/v; k repeated n_k->n_v (ik=iv%n_k);
// L2-norm q,k; beta=sigmoid; gate=softplus(alpha+ssm_dt)*ssm_a(=-exp(A_log));
// state S *= exp(gate); S += k (x) ((v - S k)*beta); out=(S q)*1/sqrt(hv);
// gated RMSNorm(out)*ssm_norm*silu(z); ssm_out. RMSNorm `x*w` eps=1e-6.
void Qwen35Engine::blk_gdn_step(int L, const float * x, float * y) {
    const int H = hid_;
    const int nk = n_k_heads_, nv = n_v_heads_, hk = head_k_, hv = head_v_;
    const int key_dim = nk * hk, value_dim = nv * hv, conv_dim = key_dim * 2 + value_dim;
    const int conv_k = conv_kernel_, conv_hist = conv_k - 1;

    // projections (scratch: qkv_ layout [conv_dim][...], z, a, b after)
    float * qkv = qkv_.data();
    float * z = qkv + conv_dim;
    float * a = z + value_dim;
    float * b = a + nv;
    gemm(*th(blk(L, "attn_qkv.weight")), x, qkv, 1);
    gemm(*th(blk(L, "attn_gate.weight")), x, z, 1);
    static const bool swap_ab = getenv("QUANT_SWAP_AB") != nullptr;
    if (!swap_ab) {
        gemm(*th(blk(L, "ssm_alpha.weight")), x, a, 1);
        gemm(*th(blk(L, "ssm_beta.weight")), x, b, 1);
    } else {
        gemm(*th(blk(L, "ssm_beta.weight")), x, a, 1);
        gemm(*th(blk(L, "ssm_alpha.weight")), x, b, 1);
    }

    // depthwise causal conv1d (kernel conv_k, kernel-major `cw[k*conv_dim + c]`, silu)
    const float * cw = ssm_conv_[L].data();
    float * cs = conv_state_.data() + (size_t) L * conv_dim * conv_hist;
    std::vector<float> conv_in((size_t) conv_hist + 1);  // history + current
    for (int c = 0; c < conv_dim; c++) {
        // gather history (conv_hist previous) + current
        float acc = 0.0f;
        // ggml_ssm_conv: out = sum_k conv_w[k + c*conv_k] * s[k + c*ncs];
        // conv_w GGUF [conv_k][conv_dim] k-major -> cw[k + c*conv_k].
        // conv input = [history(oldest..newest, conv_k-1) ..., current]; current last tap.
        static const bool conv_rev = getenv("QUANT_CONV_REV") != nullptr;
        for (int k = 0; k < conv_k; k++) {
            float w = cw[(size_t) k + (size_t) c * conv_k];
            float v;
            if (k < conv_hist)
                v = cs[(size_t) c * conv_hist + (conv_rev ? (conv_hist - 1 - k) : k)];
            else
                v = qkv[c];  // k=conv_k-1 -> current
            acc += w * v;
        }
        // shift history + append current
        if (conv_hist > 0) {
            for (int i = 0; i + 1 < conv_hist; i++)
                cs[(size_t) c * conv_hist + i] = cs[(size_t) c * conv_hist + i + 1];
            cs[(size_t) c * conv_hist + (conv_hist - 1)] = qkv[c];
        }
        qkv[c] = siluf(acc);
    }

    if (getenv("QUANT_TRACE_LAYERS") && L == 0) {
        double ms = 0.0;
        float mx = 0.0f;
        for (int c = 0; c < conv_dim; c++) {
            float v = qkv[c];
            ms += (double) v * v;
            float av = std::fabs(v);
            if (av > mx)
                mx = av;
        }
        std::fprintf(stderr, "[stage] conv acc_rms=%.4f acc_max=%.4f acc_mid=%.4f acc_last=%.4f\n",
                     std::sqrt(ms / conv_dim), mx, qkv[4000], qkv[conv_dim - 1]);
    }
    // split convolved q/k/v
    const float * q_all = qkv;                // key_dim
    const float * k_all = qkv + key_dim;      // key_dim
    const float * v_all = qkv + key_dim * 2;  // value_dim

    // per v-head scratch
    std::vector<float> qa((size_t) hk), ka((size_t) hk);
    const float * ssm_a = ssm_a_[L].data();
    const float * ssm_dt = ssm_dt_[L].data();
    const float * ssm_norm = ssm_norm_[L].data();
    const float inv_hv = 1.0f / std::sqrt((float) hv);

    // convolved qkv `qkv` buffer holds q,k,v contiguous after silu; output goes to scratch z region reuse `tmp_`.
    // We need per-head qa/ka; read from convolved qkv which we also keep for v.
    // Build a copy of convolved qkv since we write outputs into separate buffer.
    std::vector<float> convqkv(qkv, qkv + conv_dim);

    // output accumulator (value_dim) into `ga_` scratch
    float * outp = ga_.data();

    float * st_layer = gla_state_.data() + (size_t) L * nv * hk * hv;
    const float * qsrc = convqkv.data();
    const float * ksrc = convqkv.data() + key_dim;
    const float * vsrc = convqkv.data() + key_dim * 2;

    const int rep_factor = (nk > 0) ? (nv / nk) : 1;
    for (int h = 0; h < nv; h++) {
        // Block grouping matches upstream repeat tiling of k heads to v heads
        // (kh = h / rep). Interleaved `h % nk` paired wrong k heads to v heads.
        const int kh = (rep_factor > 0) ? (h / rep_factor) : (h % nk);
        // L2-normalized q/k
        float sq = 0.0f, sk = 0.0f;
        for (int d = 0; d < hk; d++) {
            float qv = qsrc[(size_t) kh * hk + d];
            float kv = ksrc[(size_t) kh * hk + d];
            qa[d] = qv;
            ka[d] = kv;
            sq += qv * qv;
            sk += kv * kv;
        }
        float rq = 1.0f / std::sqrt(sq + eps_), rk = 1.0f / std::sqrt(sk + eps_);
        for (int d = 0; d < hk; d++) {
            qa[d] *= rq;
            ka[d] *= rk;
        }

        float beta = sigmoidf(b[h]);
        float gate = softplusf(a[h] + ssm_dt[h]) * ssm_a[h];  // ssm_a already -exp(A_log)
        float e = std::exp(gate);

        float * st_h = st_layer + (size_t) h * hk * hv;  // S transposed: s[j*hv+i]=S[i][j]; row j len hv
        // state *= exp(gate)
        for (int j = 0; j < hk; j++)
            for (int v = 0; v < hv; v++)
                st_h[(size_t) j * hv + v] *= e;

        // kv_mem[j(=v)] = sum_i S[i][v] * k[i]; reference delta over v index.
        // Our s layout: s[v_index... ] match current engine convention: s[j*hv+v], kv_mem[v]=sum_j s[j*hv+v]*k[j].
        std::vector<float> kv_mem((size_t) hv), delta((size_t) hv), outv((size_t) hv);
        for (int v = 0; v < hv; v++) {
            float acc = 0.0f;
            for (int j = 0; j < hk; j++)
                acc += st_h[(size_t) j * hv + v] * ka[j];
            kv_mem[v] = acc;
        }
        // v source per v-head h: vsrc[h*hv + v]
        const float * vh = vsrc + (size_t) h * hv;
        for (int v = 0; v < hv; v++)
            delta[v] = (vh[v] - kv_mem[v]) * beta;
        for (int j = 0; j < hk; j++)
            for (int v = 0; v < hv; v++)
                st_h[(size_t) j * hv + v] += ka[j] * delta[v];
        for (int v = 0; v < hv; v++) {
            float acc = 0.0f;
            for (int j = 0; j < hk; j++)
                acc += st_h[(size_t) j * hv + v] * qa[j];
            outv[v] = acc * inv_hv;
        }

        // gated RMSNorm(out)*ssm_norm*silu(z)
        float ms = 0.0f;
        for (int v = 0; v < hv; v++)
            ms += outv[v] * outv[v];
        float r = 1.0f / std::sqrt(ms / hv + eps_);
        const float * zh = z + (size_t) h * hv;
        for (int v = 0; v < hv; v++)
            outp[(size_t) h * hv + v] = ssm_norm[v] * (outv[v] * r) * siluf(zh[v]);
    }

    if (getenv("QUANT_TRACE_LAYERS") && L == 0) {
        double ms = 0.0;
        float mx = 0.0f;
        for (int i = 0; i < value_dim; i++) {
            float v = outp[i];
            ms += (double) v * v;
            float av = std::fabs(v);
            if (av > mx)
                mx = av;
        }
        std::fprintf(stderr,
                     "[stage] gdn qkv0=%.4f z0=%.4f a0=%.4f b0=%.4f acc0=%.4f outp0=%.4f outp_rms=%.4f outp_max=%.4f\n",
                     qkv[0], z[0], a[0], b[0], convqkv[0], outp[0], std::sqrt(ms / value_dim), mx);
    }
    // ssm_out: [hid, value_dim] @ outp[value_dim]
    gemm(*th(blk(L, "ssm_out.weight")), outp, y, 1);
    if (getenv("QUANT_TRACE_LAYERS") && L == 0) {
        double ms = 0.0;
        float mx = 0.0f;
        for (int i = 0; i < H; i++) {
            float v = y[i];
            ms += (double) v * v;
            float av = std::fabs(v);
            if (av > mx)
                mx = av;
        }
        std::fprintf(stderr, "[stage] ssmout y0=%.4f yrms=%.4f ymax=%.4f\n", y[0], std::sqrt(ms / H), mx);
    }
    (void) q_all;
    (void) k_all;
    (void) conv_in;
}

// full-attention single-token for qwen35 `blk.*`. n_heads q, n_kv kv, hd, rope_dim,
// attn_q outputs q+gate merged (2*n_heads*hd), separate k/v, kq=1/sqrt(hd), gate sigmoid.
void Qwen35Engine::blk_attn_step(int L, const float * x, float * y, int pos) {
    const int H = hid_, nh = n_heads_, nkv = n_kv_heads_, hd = head_dim_, rd = rope_dim_;
    const int q_dim = nh * hd, kv_dim = nkv * hd;

    float * qfull = qkv_.data();       // 2*q_dim (q + gate)
    float * kcur = qfull + 2 * q_dim;  // kv_dim
    float * vcur = kcur + kv_dim;      // kv_dim
    gemm(*th(blk(L, "attn_q.weight")), x, qfull, 1);
    gemm(*th(blk(L, "attn_k.weight")), x, kcur, 1);
    gemm(*th(blk(L, "attn_v.weight")), x, vcur, 1);

    const float * qw = blk_qnorm_[L].data();
    const float * kw = blk_knorm_[L].data();

    std::vector<float> qq((size_t) nh * hd), kk((size_t) nkv * hd), vv((size_t) nkv * hd), gate((size_t) nh * hd);
    // q + gate split per head: reference Qcur half then gate half per head (n_embd_head*2 per head)
    for (int h = 0; h < nh; h++) {
        const float * qh = qfull + (size_t) h * hd * 2;
        const float * gh = qh + hd;
        // q-norm per head (hd) multiplicative
        float ms = 0.0f;
        for (int d = 0; d < hd; d++)
            ms += qh[d] * qh[d];
        float r = 1.0f / std::sqrt(ms / hd + eps_);
        for (int d = 0; d < hd; d++) {
            qq[(size_t) h * hd + d] = qh[d] * r * qw[d];
            gate[(size_t) h * hd + d] = gh[d];
        }
    }
    for (int h = 0; h < nkv; h++) {
        const float * kh = kcur + (size_t) h * hd;
        const float * vh = vcur + (size_t) h * hd;
        float ms = 0.0f;
        for (int d = 0; d < hd; d++)
            ms += kh[d] * kh[d];
        float r = 1.0f / std::sqrt(ms / hd + eps_);
        for (int d = 0; d < hd; d++) {
            kk[(size_t) h * hd + d] = kh[d] * r * kw[d];
            vv[(size_t) h * hd + d] = vh[d];
        }
    }

    // RoPE (NEOX half-split, n_rot=rope_dim_, theta=rope_theta_); text-only M-RoPE reduces to this.
    std::vector<float> cosv((size_t) rd / 2), sinv((size_t) rd / 2);
    int half = rd / 2;
    for (int i = 0; i < half; i++) {
        float fr = (float) pos / std::pow(rope_theta_, 2.0f * i / rd);
        cosv[i] = std::cos(fr);
        sinv[i] = std::sin(fr);
    }
    for (int h = 0; h < nh; h++) {
        float * q = &qq[(size_t) h * hd];
        for (int i = 0; i < half; i++) {
            float a = q[i], b = q[i + half];
            q[i] = a * cosv[i] - b * sinv[i];
            q[i + half] = a * sinv[i] + b * cosv[i];
        }
    }
    for (int h = 0; h < nkv; h++) {
        float * k = &kk[(size_t) h * hd];
        for (int i = 0; i < half; i++) {
            float a = k[i], b = k[i + half];
            k[i] = a * cosv[i] - b * sinv[i];
            k[i + half] = a * sinv[i] + b * cosv[i];
        }
    }

    // kv cache
    int li = full_layer_index(L);
    size_t kv_stride = (size_t) nkv * max_kv_ * hd;
    float * kc = kv_k_.data() + (size_t) li * kv_stride;
    float * vc = kv_v_.data() + (size_t) li * kv_stride;
    for (int h = 0; h < nkv; h++) {
        std::memcpy(kc + ((size_t) h * max_kv_ + pos) * hd, &kk[(size_t) h * hd], hd * 4);
        std::memcpy(vc + ((size_t) h * max_kv_ + pos) * hd, &vv[(size_t) h * hd], hd * 4);
    }

    const float scale = 1.0f / std::sqrt((float) hd);
    int kv_per_head = nh / nkv;  // n_head / n_kv_heads
    std::vector<float> attn((size_t) max_kv_);
    std::vector<float> out((size_t) nh * hd);
    for (int h = 0; h < nh; h++) {
        // Block grouping (reference flash-attn: ik2 = iq2 / rk2). The earlier
        // interleaved `h % nkv` pairing misaligned q heads with kv heads.
        const int kvh = h / kv_per_head;
        const float * q = &qq[(size_t) h * hd];
        const float * kbase = kc + (size_t) kvh * max_kv_ * hd;
        const float * vbase = vc + (size_t) kvh * max_kv_ * hd;
        float mx = -1e30f;
        for (int t = 0; t <= pos; t++) {
            const float * kt = kbase + (size_t) t * hd;
            float s = 0.0f;
            for (int d = 0; d < hd; d++)
                s += q[d] * kt[d];
            attn[t] = s * scale;
            if (attn[t] > mx)
                mx = attn[t];
        }
        float sum = 0.0f;
        for (int t = 0; t <= pos; t++) {
            attn[t] = std::exp(attn[t] - mx);
            sum += attn[t];
        }
        float inv = 1.0f / sum;
        for (int d = 0; d < hd; d++) {
            float acc = 0.0f;
            for (int t = 0; t <= pos; t++)
                acc += attn[t] * inv * vbase[(size_t) t * hd + d];
            out[(size_t) h * hd + d] = acc * sigmoidf(gate[(size_t) h * hd + d]);
        }
    }

    // attn_output: [hid, n_heads*hd] @ out. Input + output must not alias;
    // `y` (caller scratch) may equal `ob_`, and `qkv_` is free here.
    float * outb = qkv_.data();
    for (int i = 0; i < q_dim; i++)
        outb[i] = out[i];
    gemm(*th(blk(L, "attn_output.weight")), outb, y, 1);
    (void) kv_per_head;
    (void) H;
}

void Qwen35Engine::prefill_blk(const std::vector<int> & ids) {
    std::fprintf(stderr, "[dbg] prefill_blk n=%zu hid=%d n_layer=%d\n", ids.size(), hid_, n_layer_);
    // Simple faithful path: process token-by-token (single-token steps) reusing
    // append logic WITHOUT emitting final logits until the end. This keeps GDN
    // conv/state + kv-cache semantics identical to append_token_blk and matches
    // reference recurrent ordering; NOT batched. Chunked externally not needed.
    for (int id : ids) {
        std::fprintf(stderr, "[dbg] blk_embed id=%d\n", id);
        blk_embed(id, h_.data());
        std::fprintf(stderr, "[dbg] blk_embed done h0=%.4f\n", h_.empty() ? 0.f : h_[0]);
        if (getenv("QUANT_TRACE_LAYERS")) {
            double ms = 0;
            for (int d = 0; d < hid_; d++)
                ms += (double) h_[d] * h_[d];
            std::fprintf(stderr, "[stage] emb rms=%.4f h0=%.4f\n", std::sqrt(ms / hid_), h_[0]);
        }
        int Lstart = 0;
        for (int L = Lstart; L < n_layer_; L++) {
            rmsnorm_mul(tmp_.data(), h_.data(), ln1_w_[L].data(), hid_);
            bool full = (((L + 1) % full_attn_interval_) == 0);
            if (full) {
                if (!skip_full_)
                    blk_attn_step(L, tmp_.data(), ob_.data(), (int) pos_);
                else
                    std::fill(ob_.begin(), ob_.end(), 0.0f);
            } else {
                if (!skip_gla_)
                    blk_gdn_step(L, tmp_.data(), ob_.data());
                else
                    std::fill(ob_.begin(), ob_.end(), 0.0f);
            }
            for (int d = 0; d < hid_; d++)
                h_[d] += ob_[d];
            if (getenv("QUANT_TRACE_LAYERS") && L == 0) {
                double ms = 0;
                float mx = 0;
                for (int d = 0; d < hid_; d++) {
                    float v = h_[d];
                    ms += (double) v * v;
                    float av = std::fabs(v);
                    if (av > mx)
                        mx = av;
                }
                std::fprintf(stderr, "[stage] postAttn L0 rms=%.4f max=%.4f h0=%.4f\n", std::sqrt(ms / hid_), mx,
                             h_[0]);
            }
            if ((int) trace_.size() != n_layer_ * hid_)
                trace_.assign((size_t) n_layer_ * hid_, 0.0f);
            std::memcpy(trace_.data() + (size_t) L * hid_, h_.data(), hid_ * 4);
            rmsnorm_mul(tmp_.data(), h_.data(), ln2_w_[L].data(), hid_);
            blk_mlp_step(L, tmp_.data(), ob_.data());
            for (int d = 0; d < hid_; d++)
                h_[d] += ob_[d];
            if (getenv("QUANT_TRACE_LAYERS")) {
                double ms = 0.0;
                int nan = 0;
                float mx = 0.0f;
                for (int d = 0; d < hid_; d++) {
                    float v = h_[d];
                    ms += (double) v * v;
                    if (v != v)
                        nan++;
                    float a = std::fabs(v);
                    if (a > mx)
                        mx = a;
                }
                std::fprintf(stderr, "[trace] L=%d rms=%.4f max=%.4f nan=%d h0=%.4f\n", L, std::sqrt(ms / hid_), mx,
                             nan, h_[0]);
            }
        }
        pos_++;
    }
    // final norm + logits for last token
    auto cntnan = [&](const float * v, int n) {
        int c = 0;
        for (int i = 0; i < n; i++)
            if (v[i] != v[i] || v[i] == INFINITY || v[i] == -INFINITY)
                c++;
        return c;
    };
    std::fprintf(stderr, "[dbg] pre-norm h nan=%d h0=%.4f h1=%.4f | h range\n", cntnan(h_.data(), hid_), h_[0], h_[1]);
    rmsnorm_mul(tmp_.data(), h_.data(), final_norm_w_.data(), hid_);
    std::fprintf(stderr, "[dbg] post-norm tmp nan=%d tmp0=%.4f tmp1=%.4f fw0=%.4f fwsize=%zu\n",
                 cntnan(tmp_.data(), hid_), tmp_[0], tmp_[1], final_norm_w_.empty() ? 0.f : final_norm_w_[0],
                 final_norm_w_.size());
    gemm(th_.at("output.weight"), tmp_.data(), logits_.data(), 1);
    last_h_.assign(tmp_.data(), tmp_.data() + hid_);
}

void Qwen35Engine::append_token_blk(int id) {
    blk_embed(id, h_.data());
    for (int L = 0; L < n_layer_; L++) {
        rmsnorm_mul(tmp_.data(), h_.data(), ln1_w_[L].data(), hid_);
        bool full = (((L + 1) % full_attn_interval_) == 0);
        if (full) {
            if (!skip_full_)
                blk_attn_step(L, tmp_.data(), ob_.data(), (int) pos_);
            else
                std::fill(ob_.begin(), ob_.end(), 0.0f);
        } else {
            if (!skip_gla_)
                blk_gdn_step(L, tmp_.data(), ob_.data());
            else
                std::fill(ob_.begin(), ob_.end(), 0.0f);
        }
        for (int d = 0; d < hid_; d++)
            h_[d] += ob_[d];
        if ((int) trace_.size() != n_layer_ * hid_)
            trace_.assign((size_t) n_layer_ * hid_, 0.0f);
        std::memcpy(trace_.data() + (size_t) L * hid_, h_.data(), hid_ * 4);
        rmsnorm_mul(tmp_.data(), h_.data(), ln2_w_[L].data(), hid_);
        blk_mlp_step(L, tmp_.data(), ob_.data());
        for (int d = 0; d < hid_; d++)
            h_[d] += ob_[d];
    }
    rmsnorm_mul(tmp_.data(), h_.data(), final_norm_w_.data(), hid_);
    gemm(th_.at("output.weight"), tmp_.data(), logits_.data(), 1);
    last_h_.assign(tmp_.data(), tmp_.data() + hid_);
    pos_++;
}

int Qwen35Engine::sample(float temperature, int top_k) {
    if (top_k <= 0 || top_k > vocab_)
        top_k = vocab_;
    struct Cand {
        float v;
        int id;
    };
    int nt = (int) std::thread::hardware_concurrency();
    if (nt < 1)
        nt = 1;
    if (nt > 8)
        nt = 8;
    std::vector<Cand> finals;
    {
        int chunk = (vocab_ + nt - 1) / nt;
        std::vector<std::thread> threads;
        std::vector<std::vector<Cand>> heaps(nt);
        for (int tid = 0; tid < nt; tid++) {
            int i0 = tid * chunk;
            int i1 = std::min(vocab_, i0 + chunk);
            if (i0 >= i1)
                continue;
            threads.emplace_back([&, tid, i0, i1]() {
                auto & h2 = heaps[tid];
                h2.reserve(top_k + 1);
                auto cmp = [](const Cand & a, const Cand & b) { return a.v > b.v; };
                for (int i = i0; i < i1; i++) {
                    float v = temperature > 0.0f ? logits_[i] / temperature : logits_[i];
                    if ((int) h2.size() < top_k) {
                        h2.push_back({ v, i });
                        std::push_heap(h2.begin(), h2.end(), cmp);
                    } else if (v > h2.front().v) {
                        std::pop_heap(h2.begin(), h2.end(), cmp);
                        h2.back() = { v, i };
                        std::push_heap(h2.begin(), h2.end(), cmp);
                    }
                }
            });
        }
        for (auto & t : threads)
            t.join();
        for (auto & h2 : heaps)
            for (auto & c : h2)
                finals.push_back(c);
    }
    if (finals.empty())
        return 0;
    float mx = finals[0].v;
    for (auto & c : finals)
        if (c.v > mx)
            mx = c.v;
    double sum = 0.0;
    for (auto & c : finals) {
        c.v = std::exp(c.v - mx);
        sum += c.v;
    }
    rng_ ^= rng_ << 13;
    rng_ ^= rng_ >> 7;
    rng_ ^= rng_ << 17;
    double r = (double) (rng_ & 0x7FFFFFFFFFFFFFFFull) / 9.2233720368547758e18 * sum;
    double acc = 0.0;
    for (auto & c : finals) {
        acc += c.v;
        if (r < acc)
            return c.id;
    }
    return finals.back().id;
}

}  // namespace quant
