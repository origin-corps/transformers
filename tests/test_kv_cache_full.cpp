// KV completion verification suite (slice/kv-cache-full).
//
// Proves, on host-runnable deterministic paths:
//   - quant::KVCache float/quantized round-trips (exact / bounded-error)
//   - loud-fail bounds with strong guarantee (state unchanged on throw)
//   - append_at explicit positions, truncate+reappend, drop_oldest window
//   - multi-sequence isolation inside one KVCache (interleaved, no cross-talk)
//   - DenseModel step-wise KV decode == full-sequence forward (bitwise or
//     printed near-bitwise diff), MHA and GQA, RoPE absolute positions via
//     cache context length, and cache reuse across 3 requests on one cache
//   - PagedKVCache4M multi-token append layout (block-boundary spanning)
//   - Q4KVCache {1,H,S,D} layout (per-token values land at their token)
//   - CompressedKVCache per-layer positions and exact-length reads
// Never constructs grammar samplers; no grammar/seam tests involved.
#undef NDEBUG
#include "quant/kv_cache.h"
#include "quant/kv_cache_quant4.h"
#include "quant/model.h"
#include "quant/inference_opt.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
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

#define CHECK_THROWS(expr)                                              \
    do {                                                                \
        ++checks;                                                       \
        bool threw_ = false;                                            \
        try { expr; } catch (const std::exception &) { threw_ = true; } \
        if (!threw_) {                                                  \
            ++failures;                                                 \
            std::printf("FAIL %s:%d: expected throw: %s\n", __FILE__, __LINE__, #expr); \
        }                                                               \
    } while (0)

namespace {

// {1,H,S,D} tensor filled from a flat head-major value generator.
quant::Tensor make_kv(int64_t h, int64_t s, int64_t d, float base) {
    quant::Tensor t(quant::Shape{1, h, s, d});
    float* p = t.data<float>();
    for (int64_t hh = 0; hh < h; hh++)
        for (int64_t ss = 0; ss < s; ss++)
            for (int64_t i = 0; i < d; i++)
                p[(hh * s + ss) * d + i] = base + (float)(hh * 100 + ss * 10 + i);
    return t;
}

bool rows_equal(const float* a, const float* b, int64_t n) {
    return std::memcmp(a, b, (size_t)n * sizeof(float)) == 0;
}

void test_float_basics_and_bounds() {
    quant::KVCache c;
    c.init(2, 8, 2, 4);
    auto k1 = make_kv(2, 3, 4, 0.0f);
    auto v1 = make_kv(2, 3, 4, 1000.0f);
    c.append(0, k1, v1);
    c.append(1, k1, v1);
    CHECK(c.context_len() == 3);
    CHECK(c.context_len(1) == 3);
    auto got = c.get_all(0);
    CHECK(got.first.dim(2) == 3);
    CHECK(rows_equal(got.first.data<float>(), k1.data<float>(), k1.numel()));
    CHECK(rows_equal(got.second.data<float>(), v1.data<float>(), v1.numel()));
    auto sub = c.get_range(0, 1, 3);
    CHECK(sub.first.dim(2) == 2);
    // token 1 head 1 dim 2 = 100 + 2
    CHECK(std::fabs(sub.first.data<float>()[(1 * 2 + 0) * 4 + 2] - 112.0f) < 1e-6f);

    // Empty-range probe (historical P38 contract) must not throw/crash.
    quant::KVCache empty;
    auto e = empty.get_range(0, 0, 0);
    CHECK(e.first.dim(2) == 0);

    // Loud bounds: negative layer used to be UB (caches_[-1]).
    CHECK_THROWS(c.append(-1, k1, v1));
    CHECK_THROWS(c.append(2, k1, v1));
    CHECK_THROWS(c.get_all(-1));
    CHECK_THROWS(c.get_all(5));
    CHECK_THROWS(c.get_range(0, -1, 2));
    // Shape mismatch: wrong heads.
    auto bad_h = make_kv(3, 1, 4, 0.0f);
    auto one = make_kv(2, 1, 4, 0.0f);
    CHECK_THROWS(c.append(0, bad_h, one));
    // Overflow: 3 stored + 6 more > max_seq 8 -> throws, state unchanged.
    auto k6 = make_kv(2, 6, 4, 500.0f);
    CHECK_THROWS(c.append(0, k6, k6));
    CHECK(c.context_len(0) == 3);
    auto after = c.get_all(0);
    CHECK(rows_equal(after.first.data<float>(), k1.data<float>(), k1.numel()));
    // init validation.
    quant::KVCache t;
    CHECK_THROWS(t.init(1, 0, 2, 4));
    CHECK_THROWS(t.init(1, 8, 0, 4));
    CHECK_THROWS(c.resize(0));
    std::printf("[kv] float basics + bounds done\n");
}

void test_append_at_truncate_drop() {
    quant::KVCache c;
    c.init(1, 16, 1, 2);
    auto tok = [](float b) {
        quant::Tensor t(quant::Shape{1, 1, 1, 2});
        t.data<float>()[0] = b;
        t.data<float>()[1] = b + 0.5f;
        return t;
    };
    c.append_at(0, 2, tok(20.0f), tok(20.0f));   // hole at 0..1 (zeros)
    CHECK(c.context_len() == 3);
    c.append_at(0, 0, tok(0.0f), tok(0.0f));
    c.append_at(0, 1, tok(10.0f), tok(10.0f));
    auto got = c.get_all(0);
    CHECK(std::fabs(got.first.data<float>()[0] - 0.0f) < 1e-6f);
    CHECK(std::fabs(got.first.data<float>()[2] - 10.0f) < 1e-6f);
    CHECK(std::fabs(got.first.data<float>()[4] - 20.0f) < 1e-6f);
    CHECK_THROWS(c.append_at(0, -1, tok(1.0f), tok(1.0f)));
    CHECK_THROWS(c.append_at(0, 16, tok(1.0f), tok(1.0f)));

    // truncate + reappend lands exactly at the truncated position.
    c.truncate(2);
    CHECK(c.context_len() == 2);
    c.append(0, tok(99.0f), tok(99.0f));
    got = c.get_all(0);
    CHECK(std::fabs(got.first.data<float>()[4] - 99.0f) < 1e-6f);

    // drop_oldest sliding-window front eviction (boundary cases).
    quant::KVCache w;
    w.init(2, 16, 2, 3);
    for (int t = 0; t < 8; t++) {
        auto k = make_kv(2, 1, 3, (float)(t * 100));
        w.append(0, k, k);
        w.append(1, k, k);
    }
    w.drop_oldest(3);  // retain tokens 3..7
    CHECK(w.context_len() == 5);
    auto wg = w.get_all(1);
    CHECK(std::fabs(wg.first.data<float>()[0] - 300.0f) < 1e-6f);          // token3 head0 dim0
    CHECK(std::fabs(wg.first.data<float>()[1 * 5 * 3 + 4 * 3 + 2] - 802.0f) < 1e-6f); // token7 head1 dim2 = 700+100+2
    w.drop_oldest(0);
    CHECK(w.context_len() == 5);
    CHECK_THROWS(w.drop_oldest(-1));
    CHECK_THROWS(w.drop_oldest(6));
    CHECK(w.context_len() == 5);  // unchanged after throws
    w.drop_oldest(5);
    CHECK(w.context_len() == 0);
    std::printf("[kv] append_at/truncate/drop_oldest done\n");
}

void test_quantized_roundtrip() {
    quant::KVCache q(1, 16, 2, 16, true);
    quant::KVCache f(1, 16, 2, 16, false);
    CHECK(q.size_bytes() < f.size_bytes());
    auto k = make_kv(2, 4, 16, 0.0f);
    // Scale head1/token2 row large to prove per-(pos,head) row scales:
    // values already encode head/pos; bound is row_max/127 per element.
    q.append(0, k, k);
    f.append(0, k, k);
    CHECK(q.context_len() == 4);
    auto got = q.get_range(0, 0, 4);
    const float* src = k.data<float>();
    const float* dst = got.first.data<float>();
    double max_err = 0.0;
    for (int64_t hh = 0; hh < 2; hh++) {
        for (int64_t s = 0; s < 4; s++) {
            float row_max = 0.0f;
            for (int64_t i = 0; i < 16; i++)
                row_max = std::max(row_max, std::fabs(src[(hh * 4 + s) * 16 + i]));
            for (int64_t i = 0; i < 16; i++) {
                const double bound = row_max / 127.0 + 1e-4;
                max_err = std::max(max_err, (double)std::fabs(dst[(hh * 4 + s) * 16 + i] - src[(hh * 4 + s) * 16 + i]));
                CHECK(std::fabs(dst[(hh * 4 + s) * 16 + i] - src[(hh * 4 + s) * 16 + i]) <= bound);
            }
        }
    }
    std::printf("[kv] quantized roundtrip max_err=%g\n", max_err);
    // Quantized drop_oldest + truncate keep layout coherent.
    q.drop_oldest(1);
    CHECK(q.context_len() == 3);
    auto got2 = q.get_all(0);
    CHECK(std::fabs(got2.first.data<float>()[0] - src[(0 * 4 + 1) * 16 + 0]) <= 115.0f / 127.0f + 1e-3f);
    q.truncate(1);
    CHECK(q.context_len() == 1);
    std::printf("[kv] quantized drop/truncate done\n");
}

void test_multiseq_isolation() {
    quant::KVCache c;
    c.init(1, 16, 2, 4);
    // Default seq + two named seqs interleaved.
    auto a1 = make_kv(2, 1, 4, 100.0f);
    auto b1 = make_kv(2, 1, 4, 200.0f);
    auto d1 = make_kv(2, 1, 4, 300.0f);
    c.append(0, a1, a1);
    c.append_seq(7, 0, b1, b1);
    c.append_seq(9, 0, d1, d1);
    auto a2 = make_kv(2, 1, 4, 101.0f);
    auto b2 = make_kv(2, 1, 4, 201.0f);
    c.append_seq(7, 0, b2, b2);
    c.append(0, a2, a2);
    CHECK(c.context_len() == 2);
    CHECK(c.context_len_seq(7) == 2);
    CHECK(c.context_len_seq(9) == 1);
    CHECK(c.context_len_seq(12345) == 0);
    auto ga = c.get_all(0);
    auto gb = c.get_all_seq(7, 0);
    auto gd = c.get_all_seq(9, 0);
    CHECK(std::fabs(ga.first.data<float>()[0] - 100.0f) < 1e-6f);
    CHECK(std::fabs(gb.first.data<float>()[0] - 200.0f) < 1e-6f);
    CHECK(std::fabs(gd.first.data<float>()[0] - 300.0f) < 1e-6f);
    CHECK(std::fabs(gb.first.data<float>()[4] - 201.0f) < 1e-6f);  // seq7 token1 head0 dim0
    CHECK_THROWS(c.get_range_seq(4242, 0, 0, 1));
    auto ids = c.seq_ids();
    CHECK(ids.size() == 2 && ids[0] == 7 && ids[1] == 9);
    // free + realloc gives a fresh, zeroed sequence (no stale rows).
    CHECK(c.free_seq(7));
    CHECK(!c.free_seq(7));
    CHECK(!c.has_seq(7));
    CHECK(c.alloc_seq(7));
    CHECK(c.context_len_seq(7) == 0);
    c.append_seq(7, 0, b1, b1);
    auto gb2 = c.get_all_seq(7, 0);
    CHECK(gb2.first.dim(2) == 1);
    // clear_seq retains allocation but zeroes positions.
    CHECK(c.clear_seq(9));
    CHECK(c.context_len_seq(9) == 0);
    CHECK(c.has_seq(9));
    // Default seq untouched by all of the above.
    CHECK(c.context_len() == 2);
    std::printf("[kv] multi-seq isolation done\n");
}

quant::TransformerConfig tiny_cfg(int64_t n_head, int64_t n_head_kv, int64_t head_dim) {
    quant::TransformerConfig cfg;
    cfg.vocab_size = 32;
    cfg.hidden_size = 16;
    cfg.num_layers = 2;
    cfg.num_heads = n_head;
    cfg.num_kv_heads = n_head_kv;
    cfg.head_dim = head_dim;
    cfg.ffn_hidden_size = 32;
    cfg.max_seq_len = 16;
    return cfg;
}

// DenseModel's Embedding reads ids as F32 values (the convention every
// shipped caller uses, e.g. generator/test_inference_opt); an I32 tensor
// would bit-reinterpret to ~0 and collapse every token to id 0.
quant::Tensor ids_tensor(const std::vector<int32_t>& ids) {
    quant::Tensor t(quant::Shape{1, (int64_t)ids.size()}, quant::DType::F32);
    for (size_t i = 0; i < ids.size(); i++) t.data<float>()[i] = (float)ids[i];
    return t;
}
quant::Tensor pos_tensor(const std::vector<int32_t>& pos) {
    quant::Tensor t(quant::Shape{1, (int64_t)pos.size()}, quant::DType::F32);
    for (size_t i = 0; i < pos.size(); i++) t.data<float>()[i] = (float)pos[i];
    return t;
}

// Step-wise decode of `toks` through `cache`; returns last-step logits.
std::vector<float> stepwise(quant::DenseModel& model, quant::KVCache& cache,
                            const std::vector<int32_t>& toks) {
    std::vector<float> last;
    for (size_t t = 0; t < toks.size(); t++) {
        auto ids = ids_tensor({toks[t]});
        auto pos = pos_tensor({(int32_t)t});
        auto logits = model.forward(ids, pos, &cache);
        const float* p = logits.data<float>();
        last.assign(p, p + logits.numel());
    }
    return last;
}

void test_dense_equivalence() {
    const std::vector<int32_t> toks = {3, 1, 4, 1, 5, 9};
    const std::vector<int32_t> pos_all = {0, 1, 2, 3, 4, 5};
    for (auto [name, cfg] : {std::pair<const char*, quant::TransformerConfig>{
             "MHA", tiny_cfg(2, 2, 8)}, {"GQA", tiny_cfg(4, 2, 4)}}) {
        quant::DenseModel model(cfg);
        model.init_weights(12345);
        auto full = model.forward(ids_tensor(toks), pos_tensor(pos_all), nullptr);
        CHECK(full.dim(1) == 6 && full.dim(2) == 32);
        // Non-degeneracy guard: rows must actually depend on token/history,
        // otherwise stepwise==full below would be vacuous.
        {
            const float* fp0 = full.data<float>();
            CHECK(std::memcmp(fp0, fp0 + 32, 32 * sizeof(float)) != 0);
            double ss = 0.0;
            for (int64_t i = 0; i < full.numel(); i++) ss += (double)fp0[i] * fp0[i];
            std::printf("[kv] %s full logits sumsq=%g first=%g\n", name, ss, fp0[0]);
            CHECK(ss > 0.0);
        }
        const float* fp = full.data<float>();
        const int64_t row = 32;
        // Step-wise with a persistent cache must reproduce every row.
        quant::KVCache cache;
        const int64_t kvh = cfg.num_kv_heads > 0 ? cfg.num_kv_heads : cfg.num_heads;
        cache.init(2, 16, kvh, cfg.head_dim);
        double worst = 0.0;
        for (size_t t = 0; t < toks.size(); t++) {
            auto logits = model.forward(ids_tensor({toks[t]}), pos_tensor({(int32_t)t}), &cache);
            const float* lp = logits.data<float>();
            double md = 0.0;
            for (int64_t i = 0; i < row; i++)
                md = std::max(md, (double)std::fabs(lp[i] - fp[(int64_t)t * row + i]));
            worst = std::max(worst, md);
            std::printf("[kv] %s step %zu max|diff|=%g (cache_len=%d)\n", name, t, md, cache.context_len());
        }
        CHECK(cache.context_len() == 6);
        // CPU GEMM blocking may legitimately differ by ulps between the
        // batched and single-token shapes; the bound here is the honest
        // tolerance (printed above), exactness is reported not assumed.
        CHECK(worst <= 1e-5);
        std::printf("[kv] %s stepwise-vs-full worst=%g (exact=%s)\n", name, worst, worst == 0.0 ? "yes" : "no");

        // Cache reuse across 3 requests on THE SAME cache object:
        // req1 toks, clear, req2 reversed toks, clear, req3 toks == req1.
        quant::KVCache reuse;
        reuse.init(2, 16, kvh, cfg.head_dim);
        auto r1 = stepwise(model, reuse, toks);
        CHECK(reuse.context_len() == 6);
        reuse.clear();
        CHECK(reuse.context_len() == 0);
        std::vector<int32_t> rev(toks.rbegin(), toks.rend());
        auto r2 = stepwise(model, reuse, rev);
        CHECK(reuse.context_len() == 6);
        reuse.clear();
        auto r3 = stepwise(model, reuse, toks);
        CHECK(r3.size() == r1.size() && rows_equal(r3.data(), r1.data(), (int64_t)r1.size()));
        // r2 last row must differ from r1 (different history reached it):
        // proves history actually flows through the cache in req2.
        std::printf("[kv] %s r1[0]=%g r2[0]=%g r3[0]=%g\n", name,
                    r1.empty() ? 0.0f : r1[0], r2.empty() ? 0.0f : r2[0], r3.empty() ? 0.0f : r3[0]);
        bool differs = r2.size() == r1.size() &&
                       std::memcmp(r2.data(), r1.data(), r1.size() * sizeof(float)) != 0;
        CHECK(differs);
        std::printf("[kv] %s 3-request cache reuse done\n", name);
    }
}

void test_paged_layout() {
    // block_size=4: appends of 3 tokens at pos 0 and pos 3 span the
    // block boundary at token 4. Head-major in/out must round-trip exact.
    quant::PagedKVCache4M cache(1, 2, 8, 4, 64ULL * 1024 * 1024);
    auto k_a = make_kv(2, 3, 8, 0.0f);
    auto k_b = make_kv(2, 3, 8, 500.0f);
    cache.append(0, 0, k_a, k_a);
    cache.append(0, 3, k_b, k_b);
    CHECK(cache.context_len() == 6);
    auto got = cache.get_range(0, 0, 6);
    CHECK(got.first.dim(2) == 6);
    const float* gp = got.first.data<float>();
    const float* ap = k_a.data<float>();
    const float* bp = k_b.data<float>();
    bool exact = true;
    for (int64_t hh = 0; hh < 2 && exact; hh++) {
        for (int64_t s = 0; s < 6; s++) {
            const float* want = (s < 3 ? ap : bp) + (hh * 3 + (s % 3)) * 8;
            if (!rows_equal(gp + (hh * 6 + s) * 8, want, 8)) exact = false;
        }
    }
    CHECK(exact);
    // get_block agrees with get_range's head-major layout for block 0
    // (tokens 0..3): compare against a 4-token range, not the 6-token one.
    auto blk = cache.get_block(0, 0);
    CHECK(blk.first.dim(2) == 4);
    auto first4 = cache.get_range(0, 0, 4);
    bool blk_ok = rows_equal(blk.first.data<float>(), first4.first.data<float>(), 2 * 4 * 8);
    CHECK(blk_ok);
    std::printf("[kv] paged multi-token layout done\n");
}

void test_q4_layout_and_bounds() {
    quant::Q4KVCache q(1, 16, 2, 7, 32);  // per_token=14, odd offsets exercised
    // Token t is constant t*0.5 across heads/dims: after round-trip each
    // token must still read back near its own constant (no scramble).
    for (int64_t t = 0; t < 4; t++) {
        quant::Tensor k(quant::Shape{1, 2, 1, 7});
        float* p = k.data<float>();
        for (int64_t i = 0; i < 14; i++) p[i] = (float)t * 0.5f;
        q.append(0, k, k);
    }
    CHECK(q.context_len() == 4);
    auto got = q.get_range(0, 0, 4);
    const float* gp = got.first.data<float>();
    for (int64_t t = 0; t < 4; t++) {
        for (int64_t hh = 0; hh < 2; hh++) {
            const float v = gp[(hh * 4 + t) * 7];
            CHECK(std::fabs(v - (float)t * 0.5f) < 0.35f);
        }
    }
    CHECK_THROWS(q.append(-1, got.first, got.first));
    CHECK_THROWS(q.append(1, got.first, got.first));
    quant::Tensor big(quant::Shape{1, 2, 13, 7});  // 4 + 13 > max 16
    big.zero_();
    CHECK_THROWS(q.append(0, big, big));
    CHECK(q.context_len() == 4);  // unchanged
    CHECK_THROWS(q.get_all(3));
    std::printf("[kv] Q4 layout + bounds done\n");
}

void test_compressed_cache() {
    quant::CompressedKVCache c(8, 2, 4);
    auto tok = [](float v) {
        quant::Tensor t(quant::Shape{(int64_t)6});  // 6 elems: not mult of 4
        float* p = t.data<float>();
        for (int i = 0; i < 6; i++) p[i] = (i % 2 == 0) ? v : -v;
        return t;
    };
    c.append(0, tok(2.0f), tok(2.0f));   // layer0 pos0 = +2/-2...
    c.append(1, tok(5.0f), tok(5.0f));   // layer1 pos0 (shared counter bug site)
    c.append(0, tok(-3.0f), tok(-3.0f)); // layer0 pos1
    auto l1p0 = c.get_k(1, 0);
    CHECK(l1p0.numel() == 6);  // exact length, not padded to 8
    CHECK(std::fabs(l1p0.data<float>()[0] - 1.0f) < 1e-6f);   // ternary +1
    CHECK(std::fabs(l1p0.data<float>()[1] + 1.0f) < 1e-6f);   // ternary -1
    auto l0p1 = c.get_k(0, 1);
    CHECK(std::fabs(l0p1.data<float>()[0] + 1.0f) < 1e-6f);
    auto l0p2 = c.get_k(0, 2);
    CHECK(l0p2.data<float>() == nullptr);  // unappended probe -> empty
    CHECK_THROWS(c.append(2, tok(1.0f), tok(1.0f)));
    CHECK_THROWS(c.get_k(-1, 0));
    c.clear();
    CHECK(c.get_k(0, 0).data<float>() == nullptr);
    std::printf("[kv] compressed cache done\n");
}

}  // namespace

int main() {
    test_float_basics_and_bounds();
    test_append_at_truncate_drop();
    test_quantized_roundtrip();
    test_multiseq_isolation();
    test_dense_equivalence();
    test_paged_layout();
    test_q4_layout_and_bounds();
    test_compressed_cache();
    std::printf("[kv] %d checks, %d failures\n", checks, failures);
    if (failures == 0) std::printf("KV_CACHE_FULL_PASS\n");
    return failures == 0 ? 0 : 1;
}
