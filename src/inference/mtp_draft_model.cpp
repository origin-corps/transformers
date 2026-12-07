// ============================================================================
// mtp_draft_model.cpp — Multi-Token-Prediction (NextN) draft model
// ============================================================================
// See mtp_draft_model.h for the tensor contract. NOT Inferno. No training.
// ============================================================================
#include "quant/mtp_draft_model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

namespace quant {

namespace {

constexpr uint32_t kGgmlF32  = 0;
constexpr uint32_t kGgmlF16  = 1;
constexpr uint32_t kGgmlQ4_0 = 2;
constexpr uint32_t kGgmlQ2_0 = 42;   // PrismML stock 2-bit; NOT "PQ2_0"

// ---- RMSNorm ------------------------------------------------------------
void rmsnorm(std::vector<float>& out, const float* x, const float* w,
             int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
    float inv = (float)(1.0 / std::sqrt(ss / (double)n + (double)eps));
    out.resize((size_t)n);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

// ---- GGML dequant -------------------------------------------------------
float fp16_to_f32(uint16_t h) {
    int sign = (h >> 15) & 1, exp = (h >> 10) & 0x1F, mant = h & 0x3FF;
    float v;
    if (exp == 0)      v = (float)mant * 5.9604644775390625e-08f;
    else if (exp == 31) v = mant ? std::numeric_limits<float>::quiet_NaN()
                                 : std::numeric_limits<float>::infinity();
    else { v = (float)(mant | 0x400) / 1024.0f; v = std::ldexp(v, exp - 15); }
    return sign ? -v : v;
}

// Q4_0: block 32, 18 bytes = fp16 d + 16 nibbles; x = (nibble-8)*d.
void dequant_q4_0(const uint8_t* src, float* out, int64_t n) {
    int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 18;
        uint16_t dh; std::memcpy(&dh, blk, 2);
        float d = fp16_to_f32(dh);
        const uint8_t* qs = blk + 2;
        for (int j = 0; j < 16; ++j) {
            out[b * 32 + j]      = ((int)(qs[j] & 0x0F) - 8) * d;
            out[b * 32 + j + 16] = ((int)(qs[j] >> 4)   - 8) * d;
        }
    }
}

// Q2_0 (type 42): block 64, 18 bytes = fp16 d + 16 packed bytes; 2-bit LSB-first;
// x = (code-1)*d; codes {0,1,2,3} -> {-1,0,+1,+2}.
void dequant_q2_0(const uint8_t* src, float* out, int64_t n) {
    int64_t nb = n / 64;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 18;
        uint16_t dh; std::memcpy(&dh, blk, 2);
        float d = fp16_to_f32(dh);
        const uint8_t* qs = blk + 2;
        for (int j = 0; j < 64; ++j) {
            int code = (qs[j / 4] >> ((j % 4) * 2)) & 0x3;
            out[b * 64 + j] = (float)(code - 1) * d;
        }
    }
}

uint64_t tensor_nbytes(uint32_t type, const std::vector<uint64_t>& dims) {
    uint64_t n = 1;
    for (uint64_t d : dims) n *= d;
    switch (type) {
        case kGgmlF32:  return n * 4;
        case kGgmlF16:  return n * 2;
        case kGgmlQ4_0: return (n / 32) * 18;
        case kGgmlQ2_0: return (n / 64) * 18;
        default:        return 0;
    }
}

// ---- Minimal GGUF reader (extract named tensors only; no full-file RAM) --
struct GgufReader {
    std::ifstream in;
    uint64_t data_start = 0;
    uint32_t alignment = 32;
    struct Info { std::vector<uint64_t> dims; uint32_t type; uint64_t offset; };
    std::vector<std::pair<std::string, Info>> tensors;   // order preserved

    bool read_u32(uint32_t& v) { in.read((char*)&v, 4); return (bool)in; }
    bool read_u64(uint64_t& v) { in.read((char*)&v, 8); return (bool)in; }
    bool read_str(std::string& s) {
        uint64_t len = 0; if (!read_u64(len)) return false;
        if (len > (1u << 24)) return false;
        s.assign((size_t)len, '\0');
        if (len) in.read(&s[0], (std::streamsize)len);
        return (bool)in;
    }
    // skip one metadata value of `type`
    bool skip_value(uint32_t type) {
        uint64_t n = 0; uint32_t et = 0;
        switch (type) {
            case 0: case 1: case 7: { char b[1]; in.read(b, 1); return (bool)in; }
            case 2: case 3: { char b[2]; in.read(b, 2); return (bool)in; }
            case 4: case 5: case 6: { char b[4]; in.read(b, 4); return (bool)in; }
            case 10: case 11: case 12: { char b[8]; in.read(b, 8); return (bool)in; }
            case 8: { std::string s; return read_str(s); }
            case 9: { // array
                if (!read_u32(et)) return false;
                if (!read_u64(n)) return false;
                for (uint64_t i = 0; i < n; ++i) if (!skip_value(et)) return false;
                return true;
            }
            default: return false;
        }
    }

    bool open(const std::string& path, std::string* err) {
        in.open(path, std::ios::binary);
        if (!in) { if (err) *err = "cannot open " + path; return false; }
        char magic[4]; in.read(magic, 4);
        if (!in || std::memcmp(magic, "GGUF", 4) != 0) { if (err) *err = "not GGUF"; return false; }
        uint32_t version = 0; if (!read_u32(version)) return false;
        if (version < 2 || version > 3) { if (err) *err = "unsupported GGUF version"; return false; }
        uint64_t tensor_count = 0, kv_count = 0;
        if (!read_u64(tensor_count)) return false;
        if (!read_u64(kv_count)) return false;
        for (uint64_t i = 0; i < kv_count; ++i) {
            std::string key; uint32_t vt = 0;
            if (!read_str(key)) return false;
            if (!read_u32(vt)) return false;
            if (key == "general.alignment" && vt == 4) {
                uint32_t a = 0; if (!read_u32(a)) return false; alignment = a ? a : 32;
            } else if (!skip_value(vt)) { if (err) *err = "bad metadata"; return false; }
        }
        for (uint64_t i = 0; i < tensor_count; ++i) {
            std::string name; uint32_t nd = 0; Info info;
            if (!read_str(name)) return false;
            if (!read_u32(nd)) return false;
            info.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) if (!read_u64(info.dims[d])) return false;
            if (!read_u32(info.type)) return false;
            if (!read_u64(info.offset)) return false;
            tensors.emplace_back(std::move(name), std::move(info));
        }
        std::streamoff pos = in.tellg();
        uint64_t al = alignment ? alignment : 32;
        data_start = ((uint64_t)pos + al - 1) / al * al;
        return true;
    }

    const Info* find(const std::string& name) const {
        for (const auto& kv : tensors) if (kv.first == name) return &kv.second;
        return nullptr;
    }

    // Read + dequantize `name` to FP32. `want_elems`>=0 enforces element count.
    bool read_tensor(const std::string& name, std::vector<float>& out,
                     int64_t want_elems, std::string* err) {
        const Info* info = find(name);
        if (!info) { if (err) *err = "missing tensor " + name; return false; }
        uint64_t n = 1; for (uint64_t d : info->dims) n *= d;
        if (want_elems >= 0 && (int64_t)n != want_elems) {
            if (err) *err = name + ": element count mismatch"; return false;
        }
        uint64_t nbytes = tensor_nbytes(info->type, info->dims);
        if (nbytes == 0) { if (err) *err = name + ": unsupported GGML type"; return false; }
        std::vector<uint8_t> raw(nbytes);
        in.clear(); in.seekg((std::streamoff)(data_start + info->offset));
        in.read((char*)raw.data(), (std::streamsize)nbytes);
        if (!in) { if (err) *err = name + ": truncated data"; return false; }
        out.assign((size_t)n, 0.0f);
        switch (info->type) {
            case kGgmlF32: std::memcpy(out.data(), raw.data(), n * 4); break;
            case kGgmlF16: { const uint16_t* h = (const uint16_t*)raw.data();
                             for (uint64_t i = 0; i < n; ++i) out[i] = fp16_to_f32(h[i]); } break;
            case kGgmlQ4_0: dequant_q4_0(raw.data(), out.data(), (int64_t)n); break;
            case kGgmlQ2_0: dequant_q2_0(raw.data(), out.data(), (int64_t)n); break;
            default: if (err) *err = name + ": unsupported GGML type"; return false;
        }
        return true;
    }
};

// out[o] = sum_i w[o*in + i] * x[i]; w row-major [out x in]
void matvec(std::vector<float>& out, const float* w, const float* x, int in, int outn) {
    out.assign((size_t)outn, 0.0f);
    for (int o = 0; o < outn; ++o) {
        const float* row = w + (size_t)o * in;
        double acc = 0.0;
        for (int i = 0; i < in; ++i) acc += (double)row[i] * (double)x[i];
        out[o] = (float)acc;
    }
}

} // namespace

// ===========================================================================
// load_gguf_nextn
// ===========================================================================
bool load_gguf_nextn(const std::string& gguf_path, int layer, MtpNextN& out,
                     std::string* err, bool load_shared) {
    GgufReader r;
    if (!r.open(gguf_path, err)) return false;

    const std::string base = "blk." + std::to_string(layer) + ".";
    const std::string np   = base + "nextn.";

    // hidden size from eh_proj (ne0 = 2*hidden, ne1 = hidden) — read after.
    // token_embd.weight: ne0 = hidden, ne1 = vocab.
    const GgufReader::Info* embd = r.find("token_embd.weight");
    if (!embd || embd->dims.size() < 2) { if (err) *err = "missing token_embd.weight"; return false; }
    const int hidden = (int)embd->dims[0];
    const int vocab  = (int)embd->dims[1];
    if (hidden <= 0 || vocab <= 0) { if (err) *err = "bad hidden/vocab"; return false; }

    MtpNextN tmp;
    tmp.hidden = hidden;
    tmp.vocab  = vocab;
    tmp.norm_eps = 1e-6f;

    // required nextn.*
    if (!r.read_tensor(np + "eh_proj.weight", tmp.eh_proj, (int64_t)hidden * 2 * hidden, err))
        return false;
    if (!r.read_tensor(np + "enorm.weight", tmp.enorm, hidden, err)) return false;
    if (!r.read_tensor(np + "hnorm.weight", tmp.hnorm, hidden, err)) return false;

    // optional nextn.*
    if (r.find(np + "shared_head_norm.weight")) {
        if (!r.read_tensor(np + "shared_head_norm.weight", tmp.shared_head_norm, hidden, err)) return false;
    }
    // shared output_norm fallback
    if (r.find("output_norm.weight")) {
        if (!r.read_tensor("output_norm.weight", tmp.output_norm, hidden, err)) return false;
    }

    if (load_shared) {
        if (r.find(np + "embed_tokens.weight")) {
            if (!r.read_tensor(np + "embed_tokens.weight", tmp.nextn_embed_tokens, (int64_t)vocab * hidden, err)) return false;
        }
        if (r.find(np + "shared_head_head.weight")) {
            if (!r.read_tensor(np + "shared_head_head.weight", tmp.shared_head_head, (int64_t)vocab * hidden, err)) return false;
        }
        // shared LM head fallback: output.weight else tied token_embd
        if (r.find("output.weight")) {
            if (!r.read_tensor("output.weight", tmp.output_head, (int64_t)vocab * hidden, err)) return false;
        }
        // embedding
        if (!r.read_tensor("token_embd.weight", tmp.embed_tokens, (int64_t)vocab * hidden, err)) return false;
    }

    out = std::move(tmp);
    return true;
}

// ===========================================================================
// MtpDraftModel
// ===========================================================================
bool MtpDraftModel::ready() const {
    const int h = n_.hidden;
    if (h <= 0 || n_.vocab <= 0) return false;
    if ((int)n_.eh_proj.size() != h * 2 * h) return false;
    if ((int)n_.enorm.size() != h) return false;
    if ((int)n_.hnorm.size() != h) return false;
    if (!hidden_fn_) return false;
    // shared-head norm: nextn or output_norm fallback
    if (n_.shared_head_norm.empty() && (int)n_.output_norm.size() != h) return false;
    // embedding source
    bool have_embd = (int)n_.embed_tokens.size() == n_.vocab * h ||
                     (int)n_.nextn_embed_tokens.size() == n_.vocab * h;
    if (!have_embd) return false;
    return true;
}

std::vector<float> MtpDraftModel::embed(int token) const {
    const int h = n_.hidden;
    std::vector<float> e((size_t)h, 0.0f);
    if (token < 0 || token >= n_.vocab) return e;
    const std::vector<float>& src =
        ((int)n_.nextn_embed_tokens.size() == n_.vocab * h) ? n_.nextn_embed_tokens
                                                            : n_.embed_tokens;
    if ((int)src.size() == n_.vocab * h)
        std::copy_n(src.begin() + (size_t)token * h, h, e.begin());
    return e;
}

// core MTP single step — mirrors reference qwen35::graph_mtp
std::vector<float> MtpDraftModel::step(const std::vector<float>& h,
                                       const std::vector<float>& e_tok,
                                       std::vector<float>* h_out) const {
    const int hsz = n_.hidden;
    std::vector<float> empty;
    if ((int)h.size() != hsz || (int)e_tok.size() != hsz) return empty;
    if ((int)n_.eh_proj.size() != hsz * 2 * hsz) return empty;

    // RMSNorm(enorm) on embedding ; RMSNorm(hnorm) on hidden ; concat [e ; h]
    std::vector<float> e_norm, h_norm;
    rmsnorm(e_norm, e_tok.data(), n_.enorm.data(), hsz, n_.norm_eps);
    rmsnorm(h_norm, h.data(),    n_.hnorm.data(), hsz, n_.norm_eps);
    std::vector<float> concat((size_t)2 * hsz);
    std::copy(e_norm.begin(), e_norm.end(), concat.begin());
    std::copy(h_norm.begin(), h_norm.end(), concat.begin() + hsz);

    // eh_proj -> cur ; inpSA = cur
    std::vector<float> cur;
    matvec(cur, n_.eh_proj.data(), concat.data(), 2 * hsz, hsz);
    std::vector<float> inpSA = cur;

    // block-<N> transformer sub-layer (attn_norm + attn + residual +
    // attn_post_norm + ffn + residual; reference qwen35::graph_mtp) — injected
    // via LayerFn; no-op default. inpSA kept for callers implementing residual.
    if (layer_fn_) cur = layer_fn_(cur);
    if ((int)cur.size() != hsz) cur = inpSA;   // guard: malformed layer output

    // shared-head norm
    const std::vector<float>& head_norm =
        !n_.shared_head_norm.empty() ? n_.shared_head_norm : n_.output_norm;
    std::vector<float> normed;
    rmsnorm(normed, cur.data(), head_norm.data(), hsz, n_.norm_eps);
    if (h_out) *h_out = normed;

    // shared head
    if (head_fn_) return head_fn_(normed);
    const std::vector<float>* head = nullptr;
    if ((int)n_.shared_head_head.size() == n_.vocab * hsz) head = &n_.shared_head_head;
    else if ((int)n_.output_head.size() == n_.vocab * hsz) head = &n_.output_head;
    else if ((int)n_.embed_tokens.size() == n_.vocab * hsz) head = &n_.embed_tokens;  // tied
    std::vector<float> logits;
    if (head) matvec(logits, head->data(), normed.data(), hsz, n_.vocab);
    else logits.assign((size_t)n_.vocab, 0.0f);
    return logits;
}

int MtpDraftModel::argmax(const std::vector<float>& v) const {
    if (v.empty()) return 0;
    return (int)std::distance(v.begin(), std::max_element(v.begin(), v.end()));
}

std::vector<int> MtpDraftModel::propose(const std::vector<int>& context,
                                        std::size_t num_tokens) {
    std::vector<int> out;
    if (num_tokens == 0 || context.empty()) return out;
    if (!ready()) return out;

    std::vector<float> h = hidden_fn_(context);          // h_t (post-output_norm)
    if ((int)h.size() != n_.hidden) return out;

    int tok = context.back();                            // e_tok source for step 1
    for (std::size_t k = 0; k < num_tokens; ++k) {
        std::vector<float> h_next;
        std::vector<float> logits = step(h, embed(tok), &h_next);
        if (logits.empty()) break;
        tok = argmax(logits);
        out.push_back(tok);
        h = h_next;                                      // chained MTP hidden
    }
    return out;
}

// ===========================================================================
// ModelTargetAdapter
// ===========================================================================
int ModelTargetAdapter::vocab_size() const {
    return model_ ? (int)model_->vocab_size() : 0;
}

std::vector<float> ModelTargetAdapter::logits(const std::vector<int>& context) {
    if (!model_ || context.empty()) return {};
    const int S = (int)context.size();
    const int V = (int)model_->vocab_size();
    if (V <= 0) return {};

    Tensor ids(Shape{1, S}, DType::F32);
    Tensor pos(Shape{1, S}, DType::F32);
    float* id = ids.data<float>(); float* po = pos.data<float>();
    for (int i = 0; i < S; ++i) { id[i] = (float)context[i]; po[i] = (float)i; }

    Tensor out = model_->forward(ids, pos, nullptr);   // [1,S,V] fresh KV
    const float* base = out.data<float>();
    size_t n = out.numel();
    if (n < (size_t)V) return {};
    size_t off = n - (size_t)V;                         // last position row
    return std::vector<float>(base + off, base + off + V);
}

} // namespace quant
