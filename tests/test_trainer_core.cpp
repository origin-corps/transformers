// tests/test_trainer_core.cpp — numeric proof for the CORE engine modules
// (parallel/distributed, loss+backward, eval, continual/EWC, QAT, trainer,
// dataloader checkpoint, unified). Gradient checks use FINITE DIFFERENCES so
// they validate the math, not the implementation's shape.
#include "parallel.h"
#include "loss.h"
#include "eval.h"
#include "continual.h"
#include "trainer.h"
#include "qat.h"
#include "dataloader.h"
#include "unified.h"
#include "finetune.h"
#include "gradcheck.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <filesystem>

using namespace quant;
using namespace quant::dense_engine;

static int g_fail = 0;
static int g_pass = 0;
static void CHECK(bool cond, const char* msg) {
    if (cond) { g_pass++; }
    else { g_fail++; printf("  [FAIL] %s\n", msg); fflush(stdout); }
}
static bool near(float a, float b, float tol = 1e-3f) {
    return std::fabs((double)a - (double)b) < (double)tol;
}

// Finite-difference gradient error of a scalar loss w.r.t. `x`.
template <typename LossFn>
static double fd_max_err(const Tensor& x, LossFn fn, const Tensor& analytic) {
    const double eps = 1e-3;
    int64_t rows = x.dim(0), cols = x.dim(1);
    double worst = 0.0;
    for (int64_t i = 0; i < rows; i++) {
        for (int64_t j = 0; j < cols; j++) {
            Tensor lp = x.clone(), lm = x.clone();
            lp.data<float>()[i * cols + j] += (float)eps;
            lm.data<float>()[i * cols + j] -= (float)eps;
            double up = fn(lp);
            double dn = fn(lm);
            double num = (up - dn) / (2.0 * eps);
            double ana = analytic.data<float>()[i * cols + j];
            worst = std::max(worst, std::fabs(num - ana));
        }
    }
    return worst;
}

int main() {
    printf("begin trainer-core test\n"); fflush(stdout);

    // ── Parallel / distributed ─────────────────────────────────
    {
        RankSlice s0 = slice_for(100, 0, 4);
        RankSlice s3 = slice_for(100, 3, 4);
        CHECK(s0.start == 0 && s0.count == 25, "slice_for rank0 covers 0..25");
        CHECK(s3.start == 75 && s3.count == 25, "slice_for rank3 covers 75..100");
        CHECK(s0.rank == 0 && s0.world == 4, "slice_for rank/world");

        std::vector<std::vector<float>> bufs = {{1, 2, 3}, {1, 2, 3}};
        ring_allreduce_sum(bufs);
        bool summed = true;
        for (auto& b : bufs) {
            if (!near(b[0], 2.0f, 1e-4f)) summed = false;
            if (!near(b[1], 4.0f, 1e-4f)) summed = false;
            if (!near(b[2], 6.0f, 1e-4f)) summed = false;
        }
        CHECK(summed, "ring_allreduce_sum sums rank buffers elementwise");

        std::vector<std::vector<float>> b2 = {{7, 8}, {1, 1}, {1, 1}};
        broadcast_bufs(b2, 0);
        CHECK(near(b2[2][0], 7.0f, 1e-4f) && near(b2[2][1], 8.0f, 1e-4f),
              "broadcast_bufs copies src to all ranks");

        Tensor w = Tensor::zeros({4, 8});
        for (int64_t i = 0; i < 4 * 8; i++) w.data<float>()[i] = (float)(i + 1);
        TPSplit cs = tp_split_cols(w, 2);
        CHECK((int)cs.shards.size() == 2, "tp_split_cols -> 2 shards");
        Tensor cg = tp_gather_cols(cs.shards);
        CHECK(cg.numel() == w.numel(), "tp_gather_cols preserves element count");
        bool same = true;
        for (int64_t i = 0; i < w.numel(); i++)
            if (!near(cg.data<float>()[i], w.data<float>()[i], 1e-4f)) same = false;
        CHECK(same, "tp_gather_cols(tp_split_cols(w)) == w");

        TPSplit rs = tp_split_rows(w, 2);
        Tensor rg = tp_gather_rows(rs.shards);
        bool rsame = true;
        for (int64_t i = 0; i < w.numel(); i++)
            if (!near(rg.data<float>()[i], w.data<float>()[i], 1e-4f)) rsame = false;
        CHECK(rsame, "tp_gather_rows(tp_split_rows(w)) == w");

        std::vector<std::string> names = {"a", "b", "c"};
        std::vector<int64_t> bytes = {100, 200, 300};
        ShardPlan sp = plan_shards(names, bytes, 2);
        CHECK(sp.entries.size() == 3, "plan_shards entry per param");
        CHECK(sp.total_bytes == 600, "plan_shards total bytes");
        CHECK(sp.rank_bytes.size() == 2, "plan_shards per-rank bytes");
        CHECK(sp.imbalance() >= 0.0, "plan_shards imbalance non-negative");

        PipePlan pp = plan_pipeline(8, 3);
        CHECK(pp.stages == 3, "plan_pipeline 3 stages");
        CHECK((int)pp.layer_stage.size() == 8, "plan_pipeline assigns every layer");
    }

    // ── Losses + gradients (finite difference) ─────────────────
    {
        Tensor logits = Tensor::zeros({3, 4});
        for (int64_t i = 0; i < 3 * 4; i++) logits.data<float>()[i] = (float)(i % 5) * 0.3f;
        Tensor labels = Tensor::zeros({3}, DType::I32);
        labels.data<int>()[0] = 0; labels.data<int>()[1] = 2; labels.data<int>()[2] = 3;

        Tensor dlogits = Tensor::zeros(logits.shape());
        LossOut ce = ce_loss(logits, labels, dlogits);
        CHECK(ce.loss > 0.0f, "ce_loss positive");
        CHECK(ce.acc >= 0.0f && ce.acc <= 1.0f, "ce_loss acc in [0,1]");
        double e1 = fd_max_err(logits,
            [&](const Tensor& t) { Tensor d = Tensor::zeros(t.shape()); return ce_loss(t, labels, d).loss; },
            dlogits);
        CHECK(e1 < 1e-2, "ce_loss dlogits matches finite difference");

        Tensor dls = Tensor::zeros(logits.shape());
        LossOut ls = label_smooth_ce(logits, labels, dls, 0.1f);
        CHECK(ls.loss > 0.0f, "label_smooth_ce positive");
        double e2 = fd_max_err(logits,
            [&](const Tensor& t) { Tensor d = Tensor::zeros(t.shape()); return label_smooth_ce(t, labels, d, 0.1f).loss; },
            dls);
        CHECK(e2 < 1e-2, "label_smooth_ce gradient matches finite difference");

        Tensor dfoc = Tensor::zeros(logits.shape());
        LossOut fo = focal_loss(logits, labels, dfoc, 2.0f, 0.25f);
        CHECK(fo.loss > 0.0f, "focal_loss positive");
        double e3 = fd_max_err(logits,
            [&](const Tensor& t) { Tensor d = Tensor::zeros(t.shape()); return focal_loss(t, labels, d, 2.0f, 0.25f).loss; },
            dfoc);
        CHECK(e3 < 2e-2, "focal_loss gradient matches finite difference");
        if (e3 >= 2e-2) printf("    [info] focal fd max err = %.6g\n", e3);

        // R-Drop: identical passes => symmetric KL == 0.
        RDropOut rd = rdrop_loss(logits, logits, labels, 1.0f);
        CHECK(near(rd.kl, 0.0f, 1e-4f), "rdrop kl == 0 for identical passes");
        CHECK(rd.total >= rd.ce, "rdrop total >= ce");
        Tensor other = logits.clone();
        other.data<float>()[0] += 1.0f;
        RDropOut rd2 = rdrop_loss(logits, other, labels, 1.0f);
        CHECK(rd2.kl > 0.0f, "rdrop kl > 0 for differing passes");

        // MSE gradient.
        Tensor pred = Tensor::zeros({3, 4});
        Tensor target = Tensor::zeros({3, 4});
        for (int64_t i = 0; i < 3 * 4; i++) {
            pred.data<float>()[i] = 0.5f * (float)(i % 3);
            target.data<float>()[i] = 0.25f * (float)(i % 2);
        }
        Tensor dpred = Tensor::zeros(pred.shape());
        LossOut ms = mse_loss_fn(pred, target, dpred);
        CHECK(ms.loss > 0.0f, "mse_loss positive");
        double e4 = fd_max_err(pred,
            [&](const Tensor& t) { Tensor d = Tensor::zeros(t.shape()); return mse_loss_fn(t, target, d).loss; },
            dpred);
        CHECK(e4 < 1e-2, "mse_loss dpred matches finite difference");

        // InfoNCE over 2 rows: identical emb/pos -> small loss, finite grads.
        Tensor emb = Tensor::zeros({2, 3});
        Tensor pos = Tensor::zeros({2, 3});
        for (int64_t i = 0; i < 6; i++) { emb.data<float>()[i] = 1.0f; pos.data<float>()[i] = 1.0f; }
        Tensor demb = Tensor::zeros(emb.shape()), dpos = Tensor::zeros(pos.shape());
        float nce = infonce_loss(emb, pos, demb, dpos, 0.07f);
        CHECK(std::isfinite(nce) && nce >= 0.0f, "infonce_loss finite");
        CHECK(std::isfinite(demb.data<float>()[0]) && std::isfinite(dpos.data<float>()[0]),
              "infonce grads finite");

        Tensor zl = Tensor::zeros({2, 3});
        float z = seq_z_loss(zl);
        CHECK(std::isfinite(z), "seq_z_loss finite");
    }

    // ── Eval n-gram scorers ───────────────────────────────────
    {
        CHECK(near((float)NgramScore::precision({1, 2, 3}, {1, 2, 3}, 1), 1.0f, 1e-4f),
              "ngram precision 1 for identical");
        CHECK(near((float)NgramScore::precision({1, 2, 3}, {4, 5, 6}, 1), 0.0f, 1e-4f),
              "ngram precision 0 for disjoint");
        CHECK(NgramScore::lcs_len({1, 2, 3}, {1, 2, 3}) == 3, "lcs_len 3 for identical");
        CHECK(NgramScore::lcs_len({1, 2, 3}, {3, 2, 1}) == 1, "lcs_len 1 for reversed");
    }

    // ── Continual / EWC ────────────────────────────────────────
    {
        ECCState ecc;
        ecc.initialize(3);
        std::vector<float> grads = {1.0f, 2.0f, 3.0f};
        EWCProbe::accumulate_fisher(ecc, grads.data(), grads.size(), 1.0f);
        std::vector<float> w = {1.0f, 1.0f, 1.0f};
        EWCProbe::anchor(ecc, w.data(), w.size());
        std::vector<float> w2 = {2.0f, 1.0f, 1.0f};
        float pen = EWCProbe::penalty(ecc, w2.data(), w2.size(), 1.0f);
        CHECK(pen > 0.0f, "EWC penalty positive after weight change");
        std::vector<float> w3 = {1.0f, 1.0f, 1.0f};
        float pen0 = EWCProbe::penalty(ecc, w3.data(), w3.size(), 1.0f);
        CHECK(near(pen0, 0.0f, 1e-5f), "EWC penalty zero at anchor");
    }

    // ── Trainer LR schedule ───────────────────────────────────
    {
        LRSchedule sch;
        sch.kind = AdamW::Schedule::WARMUP_COSINE;
        sch.base_lr = 1.0f;
        sch.warmup_steps = 10;
        sch.total_steps = 100;
        sch.min_lr_ratio = 0.1f;
        float l0 = sch.lr_at(0);
        float l5 = sch.lr_at(5);
        float l100 = sch.lr_at(100);
        CHECK(near(l0, 0.0f, 1e-4f), "LRSchedule lr_at(0) ~ 0 during warmup");
        CHECK(l5 > l0 && l5 <= sch.base_lr + 1e-4f, "LRSchedule warms up");
        CHECK(l100 < l5, "LRSchedule decays after warmup");
    }

    // ── QAT engine ────────────────────────────────────────────
    {
        QATEngine qat(8, true, false, 0.1f);
        Tensor w = Tensor::zeros({4, 4});
        for (int64_t i = 0; i < 16; i++) w.data<float>()[i] = (float)(i - 8) * 0.1f;
        Tensor fq = qat.fake_quantize(w);
        CHECK(fq.numel() == w.numel(), "QAT fake_quantize shape");
        bool finite = true;
        for (int64_t i = 0; i < (int)fq.numel(); i++)
            if (!std::isfinite(fq.data<float>()[i])) finite = false;
        CHECK(finite, "QAT fake_quantize finite");
        float snr = qat.sqnr_db(w, fq);
        CHECK(std::isfinite(snr), "QAT sqnr finite");
        qat.set_bits(4);
        CHECK(qat.inner().target_format() != Format::Q_32, "QAT bits lowered format");
        qat.set_schedule(10, 20);
        CHECK(!qat.active_at(5) && qat.active_at(15), "QAT schedule window");
    }

    // ── Dense checkpoint roundtrip ────────────────────────────
    {
        std::string path = "test_core_ckpt.quant";
        Tensor p = Tensor::zeros({2, 3});
        for (int64_t i = 0; i < 6; i++) p.data<float>()[i] = (float)(i * 0.5);
        std::vector<Tensor*> params = {&p};
        DenseCheckpoint::save(path, params, 42);
        Tensor q = Tensor::zeros({2, 3});
        std::vector<Tensor*> qp = {&q};
        int64_t step = DenseCheckpoint::load(path, qp);
        CHECK(step == 42, "DenseCheckpoint roundtrip step");
        bool same = true;
        for (int64_t i = 0; i < 6; i++)
            if (!near(q.data<float>()[i], p.data<float>()[i], 1e-5f)) same = false;
        CHECK(same, "DenseCheckpoint roundtrip values");
        std::filesystem::remove(path);
    }

    // ── Unified trainer kinds ─────────────────────────────────
    {
        UnifiedTrainerKind k = UnifiedTrainerKind::Dense;
        CHECK(std::string(UnifiedEntry::kind_name(k)) == "dense", "unified kind dense");
        UnifiedTrainerKind out = UnifiedTrainerKind::MoE;
        bool ok = UnifiedEntry::parse_kind("moe", &out);
        CHECK(ok && out == UnifiedTrainerKind::MoE, "unified parse moe");
        CHECK(!UnifiedEntry::parse_kind("nonsense", &out), "unified parse rejects unknown");
    }

    // ── Finetune LoRA engine ──────────────────────────────────
    {
        LoRAConfig lc;
        lc.rank = 4; lc.alpha = 8.0f;
        LoRAEngine eng(lc);
        eng.attach("w1", 8, 16);
        Tensor x = Tensor::zeros({3, 8});
        Tensor y = eng.forward("w1", x);
        CHECK(y.rank() == 2 && y.dim(1) == 16, "finetune lora forward -> 16");
        CHECK(std::isfinite(y.data<float>()[0]), "finetune lora forward finite");
        CHECK(eng.trainable_params() > 0, "finetune lora trainable params > 0");
        Tensor base = Tensor::zeros({16, 8});
        eng.merge_into(base, "w1", 1.0f);
        CHECK(base.numel() == 16 * 8, "finetune merge_into shape");
        eng.zero("w1");
        Tensor y2 = eng.forward("w1", x);
        CHECK(std::isfinite(y2.data<float>()[0]), "finetune lora after zero finite");
    }

    // ── Gradient checker (engine feature) ─────────────────────
    {
        // InfoNCE gradient w.r.t. embeddings, via the engine's own gradcheck.
        Tensor emb = Tensor::zeros({3, 4});
        Tensor pos = Tensor::zeros({3, 4});
        for (int64_t i = 0; i < 12; i++) {
            emb.data<float>()[i] = 0.2f * (float)(i % 3 + 1);
            pos.data<float>()[i] = 0.1f * (float)(i % 2 + 1);
        }
        GradCheckResult gr = gradcheck(
            [&](const Tensor& e, Tensor& g) {
                Tensor dp = Tensor::zeros(pos.shape());
                return infonce_loss(e, pos, g, dp, 0.07f);
            },
            emb, 5e-2f, 1e-3f);
        CHECK(gr.passed, "gradcheck validates infonce_loss demb");
        if (!gr.passed)
            printf("    [info] infonce fd abs err = %.6g rel = %.6g\n",
                   gr.max_abs_err, gr.max_rel_err);

        // Meta-test: a deliberately WRONG gradient must be rejected, so the
        // checker cannot silently pass everything.
        Tensor sq = Tensor::zeros({2, 2});
        sq.data<float>()[0] = 1.0f;
        sq.data<float>()[1] = 2.0f;
        sq.data<float>()[2] = 3.0f;
        GradCheckResult bad = gradcheck(
            [](const Tensor& x, Tensor& g) {
                float loss = 0.0f;
                for (int64_t i = 0; i < x.numel(); i++)
                    loss += x.data<float>()[i] * x.data<float>()[i];
                g = Tensor::zeros(x.shape());
                for (int64_t i = 0; i < x.numel(); i++) g.data<float>()[i] = 1.0f;  // wrong: d/dx sum(x^2)=2x
                return loss;
            },
            sq, 1e-2f, 1e-3f);
        CHECK(!bad.passed, "gradcheck REJECTS a deliberately wrong gradient");

        // Multi-tensor loss: L = sum((a-b)^2).
        Tensor a = Tensor::zeros({2, 3});
        Tensor b = Tensor::zeros({2, 3});
        for (int64_t i = 0; i < 6; i++) {
            a.data<float>()[i] = (float)(i + 1);
            b.data<float>()[i] = (float)(i) * 0.5f;
        }
        std::vector<Tensor*> xs = {&a, &b};
        GradCheckResult mg = gradcheck_multi(
            [&](const std::vector<Tensor*>& x, const std::vector<Tensor*>& g) {
                float d = 0.0f;
                for (int64_t i = 0; i < 6; i++) {
                    float t = x[0]->data<float>()[i] - x[1]->data<float>()[i];
                    d += t * t;
                }
                for (int64_t i = 0; i < 6; i++) {
                    float t = x[0]->data<float>()[i] - x[1]->data<float>()[i];
                    g[0]->data<float>()[i] = 2.0f * t;
                    g[1]->data<float>()[i] = -2.0f * t;
                }
                return d;
            },
            xs, 1e-2f, 1e-3f);
        CHECK(mg.passed, "gradcheck_multi validates a two-tensor loss");
    }

    printf("  trainer core: %d passed, %d failed\n", g_pass, g_fail);
    fflush(stdout);
    return g_fail == 0 ? 0 : 1;
}
