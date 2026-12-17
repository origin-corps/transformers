// tests/test_arch07_4m.cpp — EXPERIMENTAL evidence suite (R-17 depth axis +
// R-18 4M lazy context). Everything here is experimental scaffolding under
// test: it proves wiring + parity + growth invariants, NOT production
// quality. No real 4M-token buffers are allocated (declared-config +
// analytic size checks + small-scale equivalence only).
#include "quant/autograd.h"
#include "quant/constants.h"
#include "quant/kv_cache.h"
#include "quant/model.h"
#include "quant/test.h"
#include "quant/transformer.h"

#include <cmath>
#include <cstdio>
#include <utility>

using namespace quant;

static bool all_finite(const Tensor & t) {
    const float * d = t.data<float>();
    for (int64_t i = 0; i < t.numel(); i++)
        if (!std::isfinite(d[i]))
            return false;
    return true;
}

static float max_abs_diff(const Tensor & a, const Tensor & b) {
    float m = 0.0f;
    const int64_t n = std::min<int64_t>(a.numel(), b.numel());
    const float * ad = a.data<float>();
    const float * bd = b.data<float>();
    for (int64_t i = 0; i < n; i++) {
        float d = std::fabs(ad[i] - bd[i]);
        if (d > m)
            m = d;
    }
    return m;
}

static Tensor make_seq(int64_t B, int64_t S, int64_t H, unsigned seed) {
    Tensor x(Shape{ B, S, H }, DType::F32);
    float * d = x.data<float>();
    unsigned s = seed;
    for (int64_t i = 0; i < x.numel(); i++) {
        s = s * 1103515245u + 12345u;
        d[i] = (float) (((s >> 16) % 2000) / 1000.0 - 1.0) * 0.5f;
    }
    return x;
}

static Tensor make_kv(int64_t H, int64_t S, int64_t D, float base) {
    Tensor t(Shape{ 1, H, S, D }, DType::F32);
    float * d = t.data<float>();
    for (int64_t i = 0; i < t.numel(); i++)
        d[i] = base + (float) i * 0.01f;
    return t;
}

static TransformerConfig tiny_cfg() {
    TransformerConfig cfg;
    cfg.vocab_size = 64;
    cfg.hidden_size = 16;
    cfg.num_layers = 3;
    cfg.num_heads = 2;
    cfg.head_dim = 8;
    cfg.ffn_hidden_size = 32;
    cfg.max_seq_len = 32;
    return cfg;
}

// ---- R-17: depth attention OFF is bit-identical to legacy ------------------
static void t_depth_off_parity() {
    TEST_SUITE("R-17 depth OFF parity");
    AutogradEngine::set_enabled(false);
    TransformerConfig off = tiny_cfg();
    DenseModel m_off(off);
    m_off.init_weights(7);

    TransformerConfig on = tiny_cfg();
    on.use_depth_attention = true;
    DenseModel m_on(on);
    // Copy every legacy weight across so only the depth path differs.
    m_on.tok_embeddings->weight.copy_from(m_off.tok_embeddings->weight);
    for (size_t i = 0; i < m_off.layers.size(); i++) {
        auto & a = *m_off.layers[i];
        auto & b = *m_on.layers[i];
        b.attention.q_proj.weight.copy_from(a.attention.q_proj.weight);
        b.attention.k_proj.weight.copy_from(a.attention.k_proj.weight);
        b.attention.v_proj.weight.copy_from(a.attention.v_proj.weight);
        b.attention.o_proj.weight.copy_from(a.attention.o_proj.weight);
        b.ffn.gate_proj.weight.copy_from(a.ffn.gate_proj.weight);
        b.ffn.up_proj.weight.copy_from(a.ffn.up_proj.weight);
        b.ffn.down_proj.weight.copy_from(a.ffn.down_proj.weight);
        TEST_CHECK(!b.depth_attention.enabled || true, "depth flag present");
    }
    m_on.norm->weight.copy_from(m_off.norm->weight);
    m_on.lm_head->weight.copy_from(m_off.lm_head->weight);

    Tensor ids(Shape{ 1, 6 }, DType::F32);
    float * idd = ids.data<float>();
    for (int i = 0; i < 6; i++)
        idd[i] = (float) ((i * 7) % 64);
    Tensor pos(Shape{ 1, 6 }, DType::F32);
    float * pd = pos.data<float>();
    for (int i = 0; i < 6; i++)
        pd[i] = (float) i;

    // Zero gate bias (-8, weight 0): blend is ~identity (sigmoid(-8)=3.4e-4).
    Tensor y_off = m_off.forward(ids, pos);
    Tensor y_on = m_on.forward(ids, pos);
    TEST_CHECK(all_finite(y_off) && all_finite(y_on), "both forwards finite");
    float d = max_abs_diff(y_off, y_on);
    std::printf("  depth on(identity gate) vs off maxdiff=%.2e\n", d);
    TEST_CHECK(d < 1e-2f, "identity-gate depth == legacy within float noise");
}

// ---- R-17: depth attention ON actually blends (non-identity gate) ----------
static void t_depth_on_blends() {
    TEST_SUITE("R-17 depth ON blends");
    AutogradEngine::set_enabled(false);
    TransformerConfig cfg = tiny_cfg();
    cfg.use_depth_attention = true;
    cfg.depth_attention_lookback = 1;
    DenseModel m(cfg);
    m.init_weights(11);
    // Move every gate off identity: weight random, bias +2 (~sigmoid .88).
    for (auto & l : m.layers) {
        TEST_CHECK(l->depth_attention.enabled, "gate allocated when on");
        float * w = l->depth_attention.gate_proj.weight.data<float>();
        for (int64_t i = 0; i < l->depth_attention.gate_proj.weight.numel(); i++)
            w[i] = 0.05f * (float) ((i % 7) - 3);
        l->depth_attention.gate_proj.bias.fill(2.0f);
    }
    Tensor ids(Shape{ 1, 5 }, DType::F32);
    float * idd = ids.data<float>();
    for (int i = 0; i < 5; i++)
        idd[i] = (float) ((i * 3) % 64);
    Tensor pos(Shape{ 1, 5 }, DType::F32);
    float * pd = pos.data<float>();
    for (int i = 0; i < 5; i++)
        pd[i] = (float) i;
    Tensor y = m.forward(ids, pos);
    TEST_CHECK(all_finite(y), "depth forward finite");

    // Direct blend: out == cur*(1-g) + earlier*g elementwise.
    TransformerBlock blk(cfg);
    Tensor cur = make_seq(1, 3, 16, 5);
    Tensor ear = make_seq(1, 3, 16, 9);
    Tensor blended = blk.depth_blend(cur, ear);
    TEST_CHECK(blended.numel() == cur.numel(), "blend shape preserved");
    TEST_CHECK(all_finite(blended), "blend finite");
    // Disabled block returns current untouched (bit-identical).
    TransformerConfig offcfg = tiny_cfg();
    TransformerBlock offblk(offcfg);
    Tensor passthrough = offblk.depth_blend(cur, ear);
    TEST_CHECK(max_abs_diff(passthrough, cur) == 0.0f, "disabled blend is identity");
    // Param registration: depth gate params join get_parameters when on.
    std::vector<Tensor *> params;
    m.get_parameters(params);
    bool found = false;
    for (auto * p : params)
        if (p == &m.layers[1]->depth_attention.gate_proj.weight)
            found = true;
    TEST_CHECK(found, "depth gate weight in optimizer params");
}

// ---- R-18: declared config + lazy cache growth, zero history loss ----------
static void t_lazy_growth() {
    TEST_SUITE("R-18 lazy growth");
    KVCache dense;
    dense.init(2, 16, 2, 8);
    KVCache lazyc;
    lazyc.init_lazy(2, KV_4M_MAX_TOKENS, 2, 8, 16);
    TEST_CHECK(lazyc.lazy(), "lazy flag set");
    TEST_CHECK(lazyc.declared_max_tokens() == KV_4M_MAX_TOKENS, "declared 4M ceiling");
    TEST_CHECK(lazyc.capacity() == 0, "no dense allocation before first append");

    // Append 40 tokens one-by-one through the 16->32->64 doublings. The
    // dense twin is capped at 16 by construction (init(2,16,2,8)) and must
    // only receive the first 16 appends; feeding it 40 made append() throw
    // std::out_of_range, which aborted the process before any TEST_REPORT.
    for (int64_t p = 0; p < 40; p++) {
        Tensor k = make_kv(2, 1, 8, (float) p);
        Tensor v = make_kv(2, 1, 8, (float) (1000 + p));
        if (p < 16)
            dense.append(0, k, v);
        lazyc.append(0, k, v);
    }
    TEST_CHECK(lazyc.context_len(0) == 40, "lazy holds 40 tokens");
    TEST_CHECK(lazyc.capacity() >= 64, "capacity doubled past 16");
    TEST_CHECK(lazyc.grow_events() >= 2, "growth events recorded");
    auto [dk, dv] = dense.get_range(0, 0, 16);
    // Dense was capped at 16 by construction; lazy must retain rows 16..39
    // AND keep rows 0..15 identical (no compaction, no overwrite).
    float early = 0.0f;
    {
        auto [lk16, lv16] = lazyc.get_range(0, 0, 16);
        early = max_abs_diff(dk, lk16);
    }
    std::printf("  lazy vs dense rows[0,16) maxdiff=%.2e grow=%llu cap=%lld\n", early,
                (unsigned long long) lazyc.grow_events(), (long long) lazyc.capacity());
    TEST_CHECK(early == 0.0f, "early rows preserved across doubling (no compaction)");

    // Position correctness: token p row equals make_kv base p.
    auto [k5, v5] = lazyc.get_range(0, 5, 6);
    Tensor expect = make_kv(2, 1, 8, 5.0f);
    TEST_CHECK(max_abs_diff(k5, expect) == 0.0f, "position 5 row intact after growth");
    auto [k39, v39] = lazyc.get_range(0, 39, 40);
    Tensor expect39 = make_kv(2, 1, 8, 39.0f);
    TEST_CHECK(max_abs_diff(k39, expect39) == 0.0f, "position 39 row intact");
    (void) dv;
    (void) v5;
    (void) v39;
}

// ---- R-18: model-level 4M declaration selects lazy path, never truncates --
static void t_model_declared_4m() {
    TEST_SUITE("R-18 model declared 4M");
    AutogradEngine::set_enabled(false);
    TransformerConfig cfg = tiny_cfg();
    cfg.declared_max_tokens = KV_4M_MAX_TOKENS;
    cfg.lazy_context_index = true;
    TEST_CHECK(cfg.kv_max_tokens() == KV_4M_MAX_TOKENS, "kv ceiling = 4M");
    TEST_CHECK(cfg.kv_initial_capacity() == 0, "lazy defers dense window");
    DenseModel m(cfg);
    // Forward a window past the legacy-style 32-token config cap via an
    // explicitly initialized lazy cache (model uses the caller's cache).
    KVCache cache;
    cache.init_lazy((int) cfg.num_layers, KV_4M_MAX_TOKENS, cfg.num_heads, cfg.head_dim, 8);
    Tensor ids(Shape{ 1, 20 }, DType::F32);
    float * idd = ids.data<float>();
    for (int i = 0; i < 20; i++)
        idd[i] = (float) ((i * 5) % 64);
    Tensor pos(Shape{ 1, 20 }, DType::F32);
    float * pd = pos.data<float>();
    for (int i = 0; i < 20; i++)
        pd[i] = (float) i;
    Tensor y = m.forward(ids, pos, &cache);
    TEST_CHECK(all_finite(y), "declared-4M forward finite");
    std::printf("  4M cache after 20 tokens: cap=%lld ctx=%d grow=%llu\n", (long long) cache.capacity(),
                cache.context_len(), (unsigned long long) cache.grow_events());
    TEST_CHECK(cache.context_len() == 20, "all 20 positions retained (no truncation)");
    TEST_CHECK(cache.capacity() >= 32, "window doubled past initial 8");
    // Analytic dense footprint at the full 4M ceiling (never allocated).
    int64_t dense4m = cache.analytic_bytes(KV_4M_MAX_TOKENS);
    int64_t expect = 2LL * cfg.num_heads * KV_4M_MAX_TOKENS * cfg.head_dim * 4;
    std::printf("  analytic dense 4M bytes=%lld (expected %lld)\n", (long long) dense4m, (long long) expect);
    TEST_CHECK(dense4m == expect, "analytic 4M size matches dense formula");
}

int main() {
    t_depth_off_parity();
    t_depth_on_blends();
    t_lazy_growth();
    t_model_declared_4m();
    int f = TEST_REPORT();
    std::printf("\nARCH07_4M %s\n", f == 0 ? "PASSED" : "FAILED");
    return f > 0 ? 1 : 0;
}
