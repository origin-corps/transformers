// ============================================================================
// fusion_gguf.h - minimal GGUF container helpers over the vendored
// tensor-core public API (third_party/tensor-core/include/quant_gguf.h).
//
// Change notice (new Fusion-authored glue, no upstream source copied):
//   The reference tools read/write GGUF through their runtime's gguf layer.
//   Fusion's base tree vendors the same container format inside tensor-core
//   (renamed quant_tensor_*), so these helpers wrap ONLY that public API:
//   gguf_init_empty / gguf_init_from_file, gguf_add_tensor, gguf_set_*,
//   gguf_write_to_file. "GGUF" magic and gguf_* identifiers below are wire
//   format names from the container spec (exempt from the zero-upstream-
//   name rule, listed in README-L7.md); everything else is Fusion naming.
// ============================================================================
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
#include "quant_gguf.h"
#include "quant_tensor.h"
}

namespace fusion_tools {

// gguf_add_tensor keys tensors by tensor->name, so every tensor created
// through this builder gets its name stamped before registration.
inline void stamp_tensor_name(quant_tensor_tensor* t, const std::string& name) {
    std::snprintf(t->name, sizeof(t->name), "%s", name.c_str());
}

// RAII builder for a GGUF file backed by a tensor-core context.
class GgufBuilder {
  public:
    // mem_bytes: upper bound on tensor payload bytes (payload + per-tensor
    // metadata/alignment slack is added internally).
    explicit GgufBuilder(size_t mem_bytes) {
        quant_tensor_init_params params{};
        params.mem_size = mem_bytes + (64u << 20);  // metadata/alignment slack
        params.mem_buffer = nullptr;                // tensor-core allocates
        params.no_alloc = false;
        tctx_ = quant_tensor_init(params);
        if (!tctx_) throw std::runtime_error("tensor-core context init failed");
        gctx_ = gguf_init_empty();
        if (!gctx_) throw std::runtime_error("GGUF context init failed");
    }
    ~GgufBuilder() {
        if (gctx_) gguf_free(gctx_);
        if (tctx_) quant_tensor_free(tctx_);
    }
    GgufBuilder(const GgufBuilder&) = delete;
    GgufBuilder& operator=(const GgufBuilder&) = delete;

    void set_str(const char* key, const char* val) { gguf_set_val_str(gctx_, key, val); }
    void set_u32(const char* key, uint32_t v) { gguf_set_val_u32(gctx_, key, v); }
    void set_i32(const char* key, int32_t v) { gguf_set_val_i32(gctx_, key, v); }
    void set_u64(const char* key, uint64_t v) { gguf_set_val_u64(gctx_, key, v); }
    void set_f32(const char* key, float v) { gguf_set_val_f32(gctx_, key, v); }
    void set_bool(const char* key, bool v) { gguf_set_val_bool(gctx_, key, v); }

    // Copy all KV pairs from another (already open) GGUF context.
    void copy_kv_from(gguf_context* src) { gguf_set_kv(gctx_, src); }

    // Add a 1-D F32 tensor (ne = n).
    void add_f32_1d(const std::string& name, const float* data, int64_t n) {
        quant_tensor_tensor* t =
            quant_tensor_new_tensor_1d(tctx_, QUANT_TENSOR_TYPE_F32, n);
        if (!t) throw std::runtime_error("tensor alloc failed: " + name);
        std::memcpy(t->data, data, (size_t)n * sizeof(float));
        stamp_tensor_name(t, name);
        gguf_add_tensor(gctx_, t);
    }

    // Add a 2-D tensor of arbitrary type from raw payload bytes.
    // data layout: ne0-contiguous rows of ne1 rows (GGUF convention).
    void add_raw(const std::string& name, quant_tensor_type type, int64_t ne0,
                 int64_t ne1, const void* data, size_t bytes) {
        quant_tensor_tensor* t =
            quant_tensor_new_tensor_2d(tctx_, type, ne0, ne1);
        if (!t) throw std::runtime_error("tensor alloc failed: " + name);
        std::memcpy(t->data, data, bytes);
        stamp_tensor_name(t, name);
        gguf_add_tensor(gctx_, t);
    }

    void add_f32_2d(const std::string& name, int64_t ne0, int64_t ne1,
                    const float* data) {
        add_raw(name, QUANT_TENSOR_TYPE_F32, ne0, ne1, data,
                (size_t)(ne0 * ne1) * sizeof(float));
    }

    // Add a tensor of any rank (1-4 dims) from raw payload bytes.
    void add_raw_nd(const std::string& name, quant_tensor_type type,
                    const int64_t* ne, const void* data, size_t bytes) {
        int ndims = 1;
        while (ndims < QUANT_TENSOR_MAX_DIMS && ne[ndims] > 1) ndims++;
        quant_tensor_tensor* t = quant_tensor_new_tensor(tctx_, type, ndims, ne);
        if (!t) throw std::runtime_error("tensor alloc failed: " + name);
        std::memcpy(t->data, data, bytes);
        stamp_tensor_name(t, name);
        gguf_add_tensor(gctx_, t);
    }

    // Add a 1-D tensor of arbitrary type from raw payload bytes.
    void add_raw_1d(const std::string& name, quant_tensor_type type, int64_t ne0,
                    const void* data, size_t bytes) {
        quant_tensor_tensor* t =
            quant_tensor_new_tensor_1d(tctx_, type, ne0);
        if (!t) throw std::runtime_error("tensor alloc failed: " + name);
        std::memcpy(t->data, data, bytes);
        stamp_tensor_name(t, name);
        gguf_add_tensor(gctx_, t);
    }

    bool write(const std::string& path) {
        return gguf_write_to_file(gctx_, path.c_str(), false);
    }

    gguf_context* gguf() { return gctx_; }
    quant_tensor_context* tensor_ctx() { return tctx_; }

  private:
    quant_tensor_context* tctx_ = nullptr;
    gguf_context* gctx_ = nullptr;
};

// Open a GGUF file read-only (metadata + tensor payloads in RAM when
// alloc=true). Throws on failure. Caller frees with gguf_free /
// quant_tensor_free via the RAII wrapper below.
struct GgufFile {
    gguf_context* gguf = nullptr;
    quant_tensor_context* tctx = nullptr;
    ~GgufFile() {
        if (gguf) gguf_free(gguf);
        if (tctx) quant_tensor_free(tctx);
    }
    GgufFile() = default;
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;
    GgufFile(GgufFile&& o) noexcept : gguf(o.gguf), tctx(o.tctx) {
        o.gguf = nullptr; o.tctx = nullptr;
    }
    GgufFile& operator=(GgufFile&& o) noexcept {
        if (this != &o) {
            if (gguf) gguf_free(gguf);
            if (tctx) quant_tensor_free(tctx);
            gguf = o.gguf; tctx = o.tctx;
            o.gguf = nullptr; o.tctx = nullptr;
        }
        return *this;
    }
};

inline GgufFile open_gguf(const std::string& path, bool alloc) {
    GgufFile f;
    gguf_init_params params{};
    params.no_alloc = !alloc;
    params.ctx = alloc ? &f.tctx : nullptr;
    f.gguf = gguf_init_from_file(path.c_str(), params);
    if (!f.gguf) throw std::runtime_error("failed to open GGUF file: " + path);
    return f;
}

// Read tensor `name` from a GGUF file as F32, dequantizing per row via the
// tensor-core type traits when the stored type is quantized. `ctx` must be
// a no-alloc context over `path` (open_gguf(path, /*alloc=*/false)); payload
// bytes are fetched by file offset (data_offset + tensor_offset), the same
// mechanism the reference results tool uses. Output layout: ne0-contiguous
// rows, ne1 rows. Returns false when absent or not float-convertible.
inline bool gguf_tensor_as_f32(gguf_context* ctx, const std::string& path,
                               const std::string& name, std::vector<float>& out,
                               int64_t& ne0, int64_t& ne1) {
    const int64_t tid = gguf_find_tensor(ctx, name.c_str());
    if (tid < 0) return false;
    const int64_t* ne = gguf_get_tensor_ne(ctx, tid);
    const quant_tensor_type type = gguf_get_tensor_type(ctx, tid);
    ne0 = ne[0];
    ne1 = ne[1];
    const quant_tensor_type_traits* traits = quant_tensor_get_type_traits(type);
    if (!traits || traits->blck_size <= 0) return false;
    // F32 traits carry no to_float (identity conversion by definition).
    if (type != QUANT_TENSOR_TYPE_F32 && !traits->to_float) return false;
    const size_t bytes = gguf_get_tensor_size(ctx, tid);
    std::vector<uint8_t> raw(bytes);
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    const long off = (long)(gguf_get_data_offset(ctx) + gguf_get_tensor_offset(ctx, tid));
    bool ok = std::fseek(f, off, SEEK_SET) == 0 &&
              std::fread(raw.data(), 1, bytes, f) == bytes;
    std::fclose(f);
    if (!ok) return false;
    const int64_t row_bytes = (int64_t)quant_tensor_row_size(type, ne0);
    out.assign((size_t)(ne0 * ne1), 0.0f);
    if (type == QUANT_TENSOR_TYPE_F32) {
        std::memcpy(out.data(), raw.data(), (size_t)(ne0 * ne1) * sizeof(float));
        return true;
    }
    for (int64_t r = 0; r < ne1; r++)
        traits->to_float(raw.data() + r * row_bytes, out.data() + r * ne0, ne0);
    return true;
}

}  // namespace fusion_tools
