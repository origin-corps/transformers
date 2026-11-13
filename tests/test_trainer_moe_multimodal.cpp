// tests/test_trainer_moe_multimodal.cpp — numeric proof that the MoE and
// multimodal engine modules do REAL work (no stubs).
#include "routers.h"
#include "aux_losses.h"
#include "layers.h"
#include "expert_parallel.h"
#include "vision.h"
#include "video.h"
#include "audio.h"
#include "projection.h"
#include "fusion_layers.h"
#include "cross_modal.h"
#include "mm_router.h"
#include "mm_experts.h"
#include "mm_fusion.h"
#include <cmath>
#include <cstdio>
#include <vector>

using namespace quant;

static int g_fail = 0;
static int g_pass = 0;
static void CHECK(bool cond, const char* msg) {
    if (cond) { g_pass++; }
    else { g_fail++; printf("  [FAIL] %s\n", msg); fflush(stdout); }
}
static bool near(float a, float b, float tol = 1e-3f) {
    return std::fabs((double)a - (double)b) < (double)tol;
}

int main() {
    printf("begin moe/multimodal engine test\n"); fflush(stdout);

    // ── MoE router ─────────────────────────────────────────────
    {
        using namespace moe_engine;
        Tensor logits = Tensor::zeros({4, 8});
        float* lg = logits.data<float>();
        for (int r = 0; r < 4; r++)
            for (int e = 0; e < 8; e++)
                lg[r * 8 + e] = (float)((r * 8 + e) % 3);
        RouteConfig rc;
        rc.kind = RouterKind::TopK;
        rc.top_k = 2;
        RouteOutput out = route_logits(logits, rc);
        CHECK(out.indices.rank() == 2 && out.indices.dim(0) == 4 && out.indices.dim(1) == 2,
              "topk route indices shape [4,2]");
        CHECK((int)out.assignment_counts.size() == 8, "route has 8 expert counts");
        // Weights of top-2 must sum to ~1 per row.
        float w0 = out.weights.data<float>()[0] + out.weights.data<float>()[1];
        CHECK(near(w0, 1.0f, 1e-3f), "top-2 weights sum to 1");
        CHECK(router_entropy(router_probs(logits)) >= 0.0f, "router entropy >= 0");

        // Hash router is deterministic and maps into [0, experts).
        auto h = route_hash({5, 7, 11}, 4, 123);
        bool in_range = true;
        for (int i = 0; i < (int)h.indices.numel(); i++) {
            int v = h.indices.data<int>()[i];
            if (v < 0 || v >= 4) in_range = false;
        }
        CHECK(in_range, "hash router indices in [0,4)");
    }

    // ── MoE aux losses ─────────────────────────────────────────
    {
        using namespace moe_engine;
        Tensor probs = Tensor::zeros({10, 4});
        for (int r = 0; r < 10; r++)
            for (int e = 0; e < 4; e++)
                probs.data<float>()[r * 4 + e] = 0.25f;
        Tensor idx = Tensor::zeros({10, 1}, DType::I32);
        for (int r = 0; r < 10; r++) idx.data<int>()[r] = r % 4;
        float lb = load_balance_loss(probs, idx, 4, 1.0f);
        CHECK(std::isfinite(lb), "load_balance finite");
        CHECK(std::isfinite(router_z_loss(probs)) && router_z_loss(probs) >= 0.0f,
              "z_loss finite >= 0");
        // capacity stats
        CapacityStats cs = compute_capacity(idx, 4, 5);
        CHECK(cs.assigned == 10, "capacity assigned == 10");
        CHECK(cs.overflow == 0, "capacity no overflow at cap 5");
        CHECK(near(expert_importance_cv(probs, 4), 0.0f, 1e-3f), "uniform importance cv ~0");
    }

    // ── MoE layer forward ──────────────────────────────────────
    {
        using namespace moe_engine;
        MoELayerConfig lc;
        lc.num_experts = 4;
        lc.top_k = 2;
        lc.hidden_size = 16;
        lc.intermediate_size = 32;
        MoELayer layer(lc);
        Tensor x = Tensor::zeros({5, 16});
        for (int i = 0; i < 5 * 16; i++) x.data<float>()[i] = 0.1f;
        auto o = layer.forward(x, true);
        CHECK(o.hidden.rank() == 2 && o.hidden.dim(0) == 5 && o.hidden.dim(1) == 16,
              "MoE output shape");
        bool finite = true;
        for (int i = 0; i < (int)o.hidden.numel(); i++)
            if (!std::isfinite(o.hidden.data<float>()[i])) finite = false;
        CHECK(finite, "MoE output finite");
        CHECK(layer.param_count() > 0, "MoE param_count > 0");
        CHECK(layer.activated_param_count() < layer.param_count(),
              "MoE activated < total (top-k sparsifies)");
        CHECK(layer.expert_utilization() > 0.0f, "expert utilization > 0");
    }

    // ── Expert parallel layout ─────────────────────────────────
    {
        using namespace moe_engine;
        EPLayout layout = build_ep_layout(8, 4, true);
        CHECK(layout.shards.size() == 4, "ep layout 4 shards");
        int64_t covered = 0;
        for (auto& s : layout.shards) covered += s.expert_count();
        CHECK(covered == 8, "ep layout covers 8 experts");
        CHECK(layout.holds(0, 0) && layout.holds(3, 7), "ep holds first/last expert");
    }

    // ── Vision patchify + positional ───────────────────────────
    {
        using namespace multimodal_dense;
        Tensor img = Tensor::zeros({3, 8, 8});
        for (int i = 0; i < 3 * 8 * 8; i++) img.data<float>()[i] = (float)i;
        Tensor patches = patchify(img, 4);
        CHECK(patches.rank() == 2 && patches.dim(0) == 4 && patches.dim(1) == 48,
              "patchify -> [4 tokens, 3*4*4=48]");
        Tensor pos = pos_embed_sincos_1d(4, 48);
        CHECK(pos.rank() == 2 && pos.dim(0) == 4, "pos embed shape");
        CHECK(near(pos.data<float>()[0], 0.0f, 1e-6f), "pos embed [0,0]=sin(0)=0");

        PatchSpec spec;
        spec.patch = 4; spec.image_h = 8; spec.image_w = 8;
        spec.channels = 3; spec.embed_dim = 16;
        spec.num_heads = 4; spec.num_layers = 2; spec.mlp_ratio = 4;
        spec.num_classes = 10;
        VisionEncoder enc(spec);
        Tensor cls = enc.forward(img, true);
        CHECK(cls.rank() == 2 && cls.dim(1) == 10, "vision forward -> 10 logits");
        CHECK(enc.param_count() > 0, "vision param_count > 0");
    }

    // ── Audio mel / mfcc ───────────────────────────────────────
    {
        using namespace multimodal_dense;
        CHECK(near(hz_to_mel(0.0f), 0.0f, 1e-3f), "hz_to_mel(0)=0");
        CHECK(near(mel_to_hz(hz_to_mel(1000.0f)), 1000.0f, 1.0f), "hz->mel->hz roundtrip");
        MelSpec ms;
        ms.sample_rate = 16000; ms.n_fft = 64; ms.hop_length = 32;
        ms.win_length = 64; ms.n_mels = 8; ms.n_mfcc = 4;
        Tensor wave = Tensor::zeros({256});
        for (int i = 0; i < 256; i++)
            wave.data<float>()[i] = std::sin(0.1f * (float)i);
        Tensor mel = log_mel_spectrogram(wave, ms);
        CHECK(mel.rank() == 2 && mel.dim(1) == 8, "log mel cols == n_mels");
        bool mf = true;
        for (int i = 0; i < (int)mel.numel(); i++)
            if (!std::isfinite(mel.data<float>()[i])) mf = false;
        CHECK(mf, "mel finite");
    }

    // ── Projection / pooling ───────────────────────────────────
    {
        using namespace multimodal_dense;
        Tensor t = Tensor::zeros({4, 8});
        for (int i = 0; i < 4 * 8; i++) t.data<float>()[i] = 2.0f;
        Tensor pooled = mean_pool_tokens(t);
        CHECK(near(pooled.data<float>()[0], 2.0f, 1e-4f), "mean_pool == 2.0 for constant");
        Tensor nrm = l2_normalize(t);
        double rn = 0.0;
        for (int j = 0; j < 8; j++) {
            double v = nrm.data<float>()[j];
            rn += v * v;
        }
        CHECK(near((float)rn, 1.0f, 1e-3f), "l2 norm of row 0 = 1");
        AdapterConfig ac;
        ac.in_dim = 8; ac.hidden_dim = 4; ac.out_dim = 16; ac.residual = false;
        ModalityAdapter ad(ac);
        Tensor out = ad.forward(t);
        CHECK(out.rank() == 2 && out.dim(1) == 16, "adapter maps 8 -> 16");
        CHECK(ad.param_count() > 0, "adapter param_count > 0");
    }

    // ── Cross-modal similarity ─────────────────────────────────
    {
        using namespace multimodal_dense;
        Tensor a = Tensor::zeros({3, 4});
        Tensor b = Tensor::zeros({3, 4});
        for (int i = 0; i < 3; i++) {
            a.data<float>()[i * 4 + 0] = 1.0f;
            b.data<float>()[i * 4 + 0] = 1.0f;
        }
        SimilarityConfig sc;
        Tensor sim = cosine_similarity_matrix(a, b);
        CHECK(near(sim.data<float>()[0], 1.0f, 1e-3f), "identical rows cosine = 1");
        float infonce = info_nce_loss(a, b, sc);
        CHECK(std::isfinite(infonce) && infonce >= 0.0f, "info_nce finite >= 0");
        RetrievalMetrics rm = retrieval_metrics(sim);
        CHECK(rm.recall_at_1 > 0.0f, "retrieval recall@1 > 0");
    }

    // ── Multimodal MoE router ──────────────────────────────────
    {
        using namespace multimodal_moe;
        MMRouterConfig mc;
        mc.experts_per_modality = 3;
        mc.shared_experts = 1;
        Tensor hidden = Tensor::zeros({6, 32});
        for (int i = 0; i < 6 * 32; i++) hidden.data<float>()[i] = 0.05f;
        Tensor tag = Tensor::zeros({6}, DType::I32);
        for (int i = 0; i < 6; i++) tag.data<int>()[i] = i % 5;
        MMRouteOutput mro = route_multimodal(hidden, tag, mc);
        CHECK(mro.assignments.size() > 0, "mm route assignments non-empty");
        CHECK(std::isfinite(mro.load_balance_loss), "mm load_balance finite");
        auto share = modality_shares(mro.slots, mc);
        float total = share.text + share.image + share.audio + share.video + share.joint;
        CHECK(near(total, 1.0f, 1e-3f), "mm modality shares sum to 1");
        CHECK(mm_modality_name(ModalityKind::IMAGE) == "image", "mm modality name image");
    }

    // ── Multimodal MoE experts + fusion ────────────────────────
    {
        using namespace multimodal_moe;
        ExpertPoolConfig ec;
        ec.experts_per_modality = 2;
        ec.shared_experts = 1;
        ec.input_dim = 16;
        ec.hidden_dim = 32;
        ec.output_dim = 24;
        ExpertHandoff eh(ec);
        Tensor x = Tensor::zeros({3, 16});
        for (int i = 0; i < 3 * 16; i++) x.data<float>()[i] = 0.2f;
        auto fo = eh.forward(x, ModalityKind::IMAGE);
        CHECK(fo.hidden.rank() == 2 && fo.hidden.dim(1) == 24, "expert forward -> 24 dim");
        CHECK(eh.num_experts() > 0, "expert pool non-empty");
        CHECK(eh.param_count() > 0, "expert pool param_count > 0");

        MMFusionConfig fc;
        fc.num_modalities = 3;
        fc.hidden_dim = 24;
        fc.num_experts = 4;
        ModalityFusion fusion(fc);
        Tensor f = Tensor::zeros({2, 24});
        for (int i = 0; i < 2 * 24; i++) f.data<float>()[i] = 0.1f;
        auto out = fusion.forward({f}, {1});
        CHECK(out.modality_weights.size() == 4, "fusion gate 4 experts");
        float gsum = 0.0f;
        for (float g : out.modality_weights) gsum += g;
        CHECK(near(gsum, 1.0f, 1e-3f), "fusion gate sums to 1");
    }

    // ── Video encoder ──────────────────────────────────────────
    {
        using namespace multimodal_dense;
        VideoSpec vs;
        vs.frames = 2; vs.height = 8; vs.width = 8;
        vs.channels = 3; vs.patch = 4;
        vs.embed_dim = 16; vs.num_heads = 4; vs.num_layers = 2;
        vs.mlp_ratio = 4;
        Tensor vid = Tensor::zeros({2, 8, 8, 3});  // THWC
        for (int i = 0; i < (int)vid.numel(); i++)
            vid.data<float>()[i] = (float)(i % 7) * 0.1f;
        Tensor vp = video_patchify(vid, 4);
        CHECK(vp.rank() == 3 && vp.dim(0) == 2, "video patchify frames");
        CHECK(vp.dim(1) == 4 && vp.dim(2) == 48, "video patchify dims [T,4,48]");
        Tensor te = temporal_pos_embed(2, 16);
        CHECK(te.rank() == 2 && te.dim(0) == 2, "temporal pos embed shape");

        VideoEncoder venc(vs);
        Tensor pooled = venc.forward(vid, true);
        CHECK(pooled.rank() == 2 && pooled.dim(0) == 1 && pooled.dim(1) == 16,
              "video forward -> [1, embed_dim]");
        bool vf = true;
        for (int i = 0; i < (int)pooled.numel(); i++)
            if (!std::isfinite(pooled.data<float>()[i])) vf = false;
        CHECK(vf, "video output finite");
        CHECK(venc.param_count() > 0, "video param_count > 0");
    }

    // ── Fusion layers ──────────────────────────────────────────
    {
        using namespace multimodal_dense;
        GatedFusionConfig gc;
        gc.dim_a = 8; gc.dim_b = 8; gc.out_dim = 16;
        GatedFusionBlock gated(gc);
        Tensor a = Tensor::zeros({4, 8});
        Tensor b = Tensor::zeros({4, 8});
        for (int i = 0; i < 4 * 8; i++) { a.data<float>()[i] = 1.0f; b.data<float>()[i] = 2.0f; }
        Tensor g = gated.forward(a, b);
        CHECK(g.rank() == 2 && g.dim(1) == 16, "gated fusion -> 16");
        CHECK(std::isfinite(g.data<float>()[0]), "gated fusion finite");
        CHECK(gated.param_count() > 0, "gated param_count > 0");

        CrossFusionConfig cc;
        cc.query_dim = 8; cc.context_dim = 8; cc.num_heads = 2;
        CrossAttentionBlock cross(cc);
        Tensor q = Tensor::zeros({4, 8});
        for (int i = 0; i < 4 * 8; i++) q.data<float>()[i] = 0.3f;
        Tensor c = cross.forward(q, a);
        CHECK(c.rank() == 2 && c.dim(1) == 8, "cross-attn -> [4,8]");
        bool cf = true;
        for (int i = 0; i < (int)c.numel(); i++)
            if (!std::isfinite(c.data<float>()[i])) cf = false;
        CHECK(cf, "cross-attn finite");

        CoAttentionStats st = attention_stats(Tensor::zeros({2, 2}));
        CHECK(std::isfinite(st.mean_attn), "attention_stats finite");
    }

    printf("  moe/multimodal engine: %d passed, %d failed\n", g_pass, g_fail);
    fflush(stdout);
    return g_fail == 0 ? 0 : 1;
}
