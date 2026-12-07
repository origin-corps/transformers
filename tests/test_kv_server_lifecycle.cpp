// KV completion: server slot lifecycle through the model_shim runtime.
//
// Drives the real shim surface (FTINY001 tiny container -> load -> context
// -> fusion_model_decode -> fusion_model_memory_seq_*) across three
// sequential requests on ONE context/process, proving:
//   - seq_pos_min/max track decoded positions honestly per sequence
//   - interior seq_rm splits intervals (pos_max survives; the pre-fix
//     single {min,max} pair silently dropped the high part)
//   - full seq_rm (-1,-1) resets position tracking (no cross-request leak)
//   - identical request after reset reproduces identical logits (bitwise)
//   - seq_cp / seq_add behave under the interval representation
//   - two sequences on one context stay independent
//
// The tiny runtime is stateless by design (single-position graph, no KV
// inputs — see model_shim_runtime.cpp header): logits equality across
// requests proves slot bookkeeping does not leak, not KV reuse. Real
// cross-token KV state is the kv-state slice's executor dependency.
#undef NDEBUG
#include "model_shim_runtime.h"

#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

static int failures = 0;
static int checks = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        ++checks;                                                       \
        if (!(cond)) {                                                  \
            ++failures;                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                               \
    } while (0)

namespace {

struct XorShift {
    uint64_t s;
    float next(float scale) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        const double u = (double)(s % 2000001ull) / 1000000.0 - 1.0;
        return (float)(u * scale);
    }
};

bool write_u32(std::ofstream& f, uint32_t v) {
    return static_cast<bool>(f.write(reinterpret_cast<const char*>(&v), sizeof(v)));
}

bool write_tiny_container(const std::string& path) {
    const uint32_t n_vocab = 16;
    const uint32_t n_embd = 16;
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    if (!f.write("FTINY001", 8)) return false;
    const uint32_t header[8] = {n_vocab, n_embd, 512, 1, 2, 0xFFFFFFFFu, 0, 0};
    float eps = 1e-5f, scale = 1.0f;
    uint32_t eps_bits = 0, scale_bits = 0;
    std::memcpy(&eps_bits, &eps, 4);
    std::memcpy(&scale_bits, &scale, 4);
    const uint32_t hdr[8] = {header[0], header[1], header[2], header[3],
                             header[4], header[5], eps_bits, scale_bits};
    for (uint32_t v : hdr) {
        if (!write_u32(f, v)) return false;
    }
    // token texts: 0=<unk>(attr unknown=1), 1=<bos>(control=8), 2=<eos>(8),
    // 3..15 single chars (attr 0).
    const char* texts[16] = {"<unk>", "<bos>", "<eos>", "a", "b", "c", "d", "e",
                             "f",     "g",     "h",     "i", "j", "k", "l", "m"};
    const uint32_t attrs[16] = {1, 8, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t i = 0; i < n_vocab; i++) {
        const std::string text = texts[i];
        if (!write_u32(f, (uint32_t)text.size())) return false;
        if (!f.write(text.data(), (std::streamsize)text.size())) return false;
        if (!write_u32(f, attrs[i])) return false;
    }
    XorShift rng{0xC0FFEEULL};
    std::vector<float> embd((size_t)n_vocab * n_embd), outw((size_t)n_vocab * n_embd);
    for (auto& v : embd) v = rng.next(0.5f);
    for (auto& v : outw) v = rng.next(0.5f);
    if (!f.write(reinterpret_cast<const char*>(embd.data()),
                 (std::streamsize)(embd.size() * sizeof(float)))) return false;
    if (!f.write(reinterpret_cast<const char*>(outw.data()),
                 (std::streamsize)(outw.size() * sizeof(float)))) return false;
    return static_cast<bool>(f);
}

struct Batch {
    std::vector<fusion_model_token> tokens;
    std::vector<fusion_model_pos> pos;
    std::vector<int32_t> n_seq_id;
    std::vector<fusion_model_seq_id> seq_flat;
    std::vector<fusion_model_seq_id*> seq_ptrs;
    std::vector<int8_t> logits;
};

int32_t decode(fusion_model_context* ctx, fusion_model_seq_id seq,
               const std::vector<fusion_model_token>& toks,
               const std::vector<fusion_model_pos>& poss,
               const std::vector<int8_t>& flags) {
    Batch b;
    b.tokens = toks;
    b.pos = poss;
    b.n_seq_id.assign(toks.size(), 1);
    b.seq_flat.assign(toks.size(), seq);
    b.seq_ptrs.resize(toks.size());
    for (size_t i = 0; i < toks.size(); i++) b.seq_ptrs[i] = &b.seq_flat[i];
    b.logits = flags;
    fusion_model_batch batch;
    batch.n_tokens = (int32_t)toks.size();
    batch.token = b.tokens.data();
    batch.embd = nullptr;
    batch.pos = b.pos.data();
    batch.n_seq_id = b.n_seq_id.data();
    batch.seq_id = b.seq_ptrs.data();
    batch.logits = b.logits.data();
    return fusion_model_decode(ctx, batch);
}

bool all_finite(const float* p, size_t n) {
    if (!p) return false;
    for (size_t i = 0; i < n; i++) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

}  // namespace

int main() {
    const std::string path =
        (std::filesystem::temp_directory_path() / "fusion_kv_lifecycle_tiny.ftiny").string();
    CHECK(write_tiny_container(path));

    std::string error;
    fusion_model* model = fusion_model_load_tiny(path.c_str(), &error);
    CHECK(model != nullptr);
    if (!model) {
        std::printf("load failed: %s\n", error.c_str());
        return 1;
    }
    const int32_t n_vocab = fusion_model_model_n_embd_inp(model) > 0 ? 16 : 16;
    fusion_model_context* ctx = fusion_model_create_context(model, 512, 512, 512, 512);
    CHECK(ctx != nullptr);
    if (!ctx) return 1;
    auto* mem = fusion_model_get_memory(ctx);
    CHECK(mem != nullptr);
    CHECK(fusion_model_memory_seq_pos_max(mem, 0) == -1);  // untouched seq

    // ---- Request 1: tokens at pos 0..2, logits only on the last. ----
    CHECK(decode(ctx, 0, {3, 4, 5}, {0, 1, 2}, {0, 0, 1}) == 0);
    CHECK(fusion_model_memory_seq_pos_min(mem, 0) == 0);
    CHECK(fusion_model_memory_seq_pos_max(mem, 0) == 2);
    float* lg = fusion_model_get_logits_ith(ctx, 2);
    CHECK(all_finite(lg, (size_t)n_vocab));
    const std::vector<float> req1_logits(lg, lg + n_vocab);

    // Interior removal [1,2): positions {0} and {2} remain tracked.
    // (Regression: the old {min,max} pair kept only {0}, pos_max -> 0.)
    CHECK(fusion_model_memory_seq_rm(mem, 0, 1, 2));
    CHECK(fusion_model_memory_seq_pos_min(mem, 0) == 0);
    CHECK(fusion_model_memory_seq_pos_max(mem, 0) == 2);

    // ---- Full reset between requests (slot reuse). ----
    CHECK(fusion_model_memory_seq_rm(mem, 0, -1, -1));
    CHECK(fusion_model_memory_seq_pos_min(mem, 0) == -1);
    CHECK(fusion_model_memory_seq_pos_max(mem, 0) == -1);

    // ---- Request 2: different tokens; tracking restarts from its pos. ----
    CHECK(decode(ctx, 0, {6, 7}, {0, 1}, {0, 1}) == 0);
    CHECK(fusion_model_memory_seq_pos_min(mem, 0) == 0);
    CHECK(fusion_model_memory_seq_pos_max(mem, 0) == 1);
    float* lg2 = fusion_model_get_logits_ith(ctx, 1);
    CHECK(all_finite(lg2, (size_t)n_vocab));
    CHECK(std::memcmp(lg2, req1_logits.data(), (size_t)n_vocab * sizeof(float)) != 0);

    // Front partial removal [0,1) leaves pos {1}.
    CHECK(fusion_model_memory_seq_rm(mem, 0, 0, 1));
    CHECK(fusion_model_memory_seq_pos_min(mem, 0) == 1);
    CHECK(fusion_model_memory_seq_pos_max(mem, 0) == 1);

    // ---- Request 3: identical to request 1 after reset -> identical logits.
    CHECK(fusion_model_memory_seq_rm(mem, 0, -1, -1));
    CHECK(decode(ctx, 0, {3, 4, 5}, {0, 1, 2}, {0, 0, 1}) == 0);
    float* lg3 = fusion_model_get_logits_ith(ctx, 2);
    CHECK(all_finite(lg3, (size_t)n_vocab));
    CHECK(std::memcmp(lg3, req1_logits.data(), (size_t)n_vocab * sizeof(float)) == 0);
    std::printf("[kv-server] 3-request lifecycle: req3 logits bitwise == req1\n");

    // ---- seq_cp: snapshot seq0 range into seq5; seq0 then grows alone. ----
    CHECK(fusion_model_memory_seq_cp(mem, 0, 5, -1, -1));
    CHECK(fusion_model_memory_seq_pos_max(mem, 5) == 2);
    CHECK(decode(ctx, 0, {8}, {3}, {1}) == 0);
    CHECK(fusion_model_memory_seq_pos_max(mem, 0) == 3);
    CHECK(fusion_model_memory_seq_pos_max(mem, 5) == 2);  // copy unaffected

    // ---- seq_add: shift seq5's tracked positions by +10. ----
    fusion_model_memory_seq_add(mem, 5, -1, -1, 10);
    CHECK(fusion_model_memory_seq_pos_min(mem, 5) == 10);
    CHECK(fusion_model_memory_seq_pos_max(mem, 5) == 12);

    // ---- Multi-seq independence on the same context. ----
    CHECK(decode(ctx, 1, {9}, {0}, {1}) == 0);
    CHECK(fusion_model_memory_seq_pos_max(mem, 1) == 0);
    CHECK(fusion_model_memory_seq_pos_max(mem, 0) == 3);  // seq0 untouched
    CHECK(fusion_model_memory_seq_rm(mem, 1, -1, -1));
    CHECK(fusion_model_memory_seq_pos_max(mem, 1) == -1);
    CHECK(fusion_model_memory_seq_pos_max(mem, 0) == 3);

    // Unknown-seq removal fails cleanly (documented shim semantics).
    CHECK(!fusion_model_memory_seq_rm(mem, 77, -1, -1));

    fusion_model_context_destroy(ctx);
    fusion_model_destroy(model);
    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::printf("[kv-server] %d checks, %d failures\n", checks, failures);
    if (failures == 0) std::printf("KV_SERVER_LIFECYCLE_PASS\n");
    return failures == 0 ? 0 : 1;
}
