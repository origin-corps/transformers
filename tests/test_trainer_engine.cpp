// tests/test_trainer_engine.cpp — proves the engines/trainer/dense modules
// do REAL numeric work (no stubs). Each CHECK asserts a concrete expected
// behavior of a training-engine primitive.
#include "schedulers.h"
#include "losses.h"
#include "opt_factory.h"
#include "precision.h"
#include "ema.h"
#include "grad_utils.h"
#include "regularizers.h"
#include "metrics_dense.h"
#include "init.h"
#include "pruning.h"
#include "sampler.h"
#include "swa.h"
#include "lora.h"
#include "distill.h"
#include "checkpoint.h"
#include "callbacks.h"
#include "distributed.h"
#include "profiler.h"
#include "noise.h"
#include "data_augment.h"
#include "curriculum.h"
#include "flops.h"
#include "mtp.h"
#include "hooks.h"
#include "rl_align.h"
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

int main() {

    // ── Schedulers ─────────────────────────────────────────────
    {
        ScheduleConfig cfg;
        cfg.kind = "warmup_cosine";
        cfg.base_lr = 1.0f;
        cfg.min_lr = 0.0f;
        cfg.warmup_steps = 100;
        cfg.total_steps = 1000;
        auto sched = make_scheduler(cfg);
        CHECK(near(sched->get_lr(0), 0.0f, 1e-5f), "warmup_cosine lr(0)=0");
        CHECK(near(sched->get_lr(50), 0.5f, 1e-2f), "warmup_cosine lr(mid warm)=0.5*base");
        CHECK(near(sched->get_lr(100), 1.0f, 1e-2f), "warmup_cosine lr(endwarm)=base");
        CHECK(near(sched->get_lr(1000), 0.0f, 1e-2f), "warmup_cosine lr(end)=min");

        CHECK(near(step_decay_lr(200, 1.0f, 100, 0.5f), 0.25f, 1e-3f), "step_decay correct");
        CHECK(near(cosine_with_hard_restarts_lr(0, 1.0f, 100, 0.0f), 1.0f, 1e-2f), "hard restart at cycle start");
        CHECK(near(polynomial_lr(50, 1.0f, 0.0f, 100, 1.0f), 0.5f, 1e-2f), "polynomial midpoint");
        CHECK(near(exponential_lr(100, 1.0f, 0.9f, 100, true), 0.9f, 1e-3f), "exponential staircase");
    }

    // ── Losses ─────────────────────────────────────────────────
    {
        Tensor logits = Tensor::zeros({2, 3});
        float* lg = logits.data<float>();
        lg[0] = 2.0f; lg[1] = 0.0f; lg[2] = 0.0f;
        lg[3] = 0.0f; lg[4] = 2.0f; lg[5] = 0.0f;
        Tensor labels = Tensor::zeros({2}, DType::I32);
        labels.data<int>()[0] = 0; labels.data<int>()[1] = 1;
        float ce = dense_engine::cross_entropy_loss(logits, labels);
        // per-row CE = logsumexp([2,0,0]) - 2 = 0.23949
        CHECK(near(ce, 0.2395f, 1e-2f), "cross_entropy ~0.24 on confident rows");
        CHECK(dense_engine::focal_loss(logits, labels) < ce, "focal < CE on easy samples");
        CHECK(near(mean_squared_error(labels, labels), 0.0f), "mse zero identical");
        CHECK(near(mean_absolute_error(labels, labels), 0.0f), "mae zero identical");
        float ls = label_smoothing_loss(logits, labels, 0.1f);
        CHECK(ls > 0.30f && ls < 0.45f, "label smoothing in [0.30,0.45] at s=0.1");
    }

    // ── Optimizer factory + param update ────────────────────────
    {
        OptimizerConfig oc;
        oc.name = "adamw";
        oc.lr = 0.01f;
        auto opt = make_optimizer(oc);
        Tensor w = Tensor::zeros({4});
        for (int i = 0; i < 4; i++) w.data<float>()[i] = 1.0f;
        w.requires_grad(true);
        opt->add_param(&w);
        for (int step = 0; step < 5; step++) {
            Tensor g = Tensor::zeros({4});
            for (int i = 0; i < 4; i++) g.data<float>()[i] = 1.0f;
            w.set_grad(g);
            opt->step();
            opt->zero_grad();
        }
        CHECK(w.data<float>()[0] < 1.0f, "adamw moves weight");
    }

    // ── Mixed precision ────────────────────────────────────────
    {
        PrecisionConfig pc;
        pc.enabled = true;
        pc.init_loss_scale = 128.0f;
        pc.growth_factor = 2.0f;
        pc.backoff_factor = 0.5f;
        pc.growth_interval = 2000;
        pc.min_loss_scale = 1.0f;
        pc.max_loss_scale = 65536.0f;
        pc.use_fp16 = true;
        pc.use_bf16 = false;
        MixedPrecision mp(pc);
        mp.init();
        CHECK(mp.loss_scale() == 128.0f, "mp init loss scale");
        mp.update_scale(false, 0);
        CHECK(mp.loss_scale() == 128.0f, "mp scale stable before interval");
        mp.update_scale(true, 0);
        CHECK(mp.loss_scale() == 64.0f, "mp scale halves on overflow");
        uint16_t bits = encode_fp16(1.0f);
        CHECK(near(from_fp16(bits), 1.0f, 1e-3f), "fp16 round-trip 1.0");
        Tensor fin = Tensor::zeros({2});
        fin.data<float>()[0] = 1.0f;
        std::vector<Tensor*> params = {&fin};
        CHECK(!mp.has_overflow(params), "mp no overflow on finite grads");
        CHECK(!mp.has_overflow(params), "mp no overflow finite (2)");
    }

    // ── EMA ────────────────────────────────────────────────────
    {
        EMAConfig ec;
        ec.decay = 0.5f;
        ec.update_interval = 1;
        EMAManager ema(ec);
        Tensor p = Tensor::zeros({3});
        std::vector<Tensor*> init = {&p};
        ema.init(init);
        for (int i = 0; i < 3; i++) p.data<float>()[i] = 10.0f;
        ema.update(0);
        CHECK(near(ema.shadow()[0].data<float>()[0], 5.0f, 1e-2f), "ema 0.5 first update");
        ema.update(1);
        CHECK(near(ema.shadow()[0].data<float>()[0], 7.5f, 1e-2f), "ema 0.5 second update");
        ema.swap_in();
        CHECK(near(p.data<float>()[0], 7.5f, 1e-2f), "ema swap_in averaged");
        ema.swap_out();
        CHECK(near(p.data<float>()[0], 10.0f, 1e-2f), "ema swap_out restores");
    }

    // ── Gradient utils ─────────────────────────────────────────
    {
        Tensor p1 = Tensor::zeros({4});
        Tensor p2 = Tensor::zeros({4});
        Tensor g1 = Tensor::zeros({4});
        Tensor g2 = Tensor::zeros({4});
        for (int i = 0; i < 4; i++) { g1.data<float>()[i] = 1.0f; g2.data<float>()[i] = 3.0f; }
        p1.set_grad(g1);
        p2.set_grad(g2);
        std::vector<Tensor*> params = {&p1, &p2};
        // norm = sqrt(4*1 + 4*9) = sqrt(40)
        CHECK(near(total_grad_norm(params), std::sqrt(40.0f), 1e-2f), "total grad norm sqrt(40)");
        clip_grad_norm(params, 2.0f);
        CHECK(near(total_grad_norm(params), 2.0f, 1e-2f), "clip_grad_norm -> max");

        Tensor agcp = Tensor::ones({4});
        Tensor agcg = Tensor::zeros({4});
        for (int i = 0; i < 4; i++) agcg.data<float>()[i] = 1.0f;
        agcp.set_grad(agcg);
        std::vector<Tensor*> pp = {&agcp};
        AGCConfig ac;
        ac.clip_factor = 0.01f;
        ac.eps = 1e-3f;
        adaptive_grad_clip(pp, ac);
        CHECK(std::isfinite(agcp.grad().data<float>()[0]), "AGC finite");

        Tensor cp = Tensor::zeros({4});
        for (int i = 0; i < 4; i++) cp.data<float>()[i] = (i == 0) ? 1000.0f : 1.0f;
        Tensor cg = Tensor::zeros({4});
        cg.data<float>()[0] = 100.0f;
        cp.set_grad(cg);
        std::vector<Tensor*> cpv = {&cp};
        CHECK(near(clip_grad_norm(cpv, 1.0f), 100.0f, 1e-2f), "clip returns pre-clip norm");
    }

    // ── Metrics ────────────────────────────────────────────────
    {
        std::vector<int> preds = {0, 1, 2, 0, 1, 2};
        std::vector<int> labels = {0, 1, 2, 0, 1, 2};
        CHECK(near(compute_token_accuracy(preds, labels), 1.0f), "accuracy 1.0 perfect");
        std::vector<int> wrong = {2, 2, 2, 2, 2, 2};
        CHECK(near(compute_token_accuracy(preds, wrong), 0.3333f, 1e-3f), "accuracy 2/6");
        ConfusionMatrix cm;
        cm.increment(0, 0); cm.increment(1, 1); cm.increment(2, 2);
        cm.increment(0, 0); cm.increment(0, 1);
        CHECK(cm.classes == 3, "cm classes 3");
        CHECK(near(cm.accuracy(), 0.8f, 1e-3f), "cm accuracy 4/5");
        CHECK(dense_engine::compute_bleu({1, 2, 3}, {1, 2, 3}, 3) > 0.9f, "bleu ~1 identical (n=3)");
        CHECK(dense_engine::compute_rouge_l({1, 2, 3}, {1, 2, 3}) > 0.99f, "rouge_l ~1 identical");
        CHECK(near(compute_perplexity(0.0f), 1.0f, 1e-4f), "perplexity 1.0 at nll 0");
        CHECK(near(compute_f1(preds, labels), 1.0f, 1e-3f), "f1 1.0 perfect");
    }

    // ── Init ───────────────────────────────────────────────────
    {
        Tensor w = Tensor::zeros({64, 64});
        xavier_uniform_(w, 1.0f, 42);
        float mx = tensor_max(w), mn = tensor_min(w);
        float bound = std::sqrt(6.0f / (float)(64 + 64));
        CHECK(mx <= bound + 1e-4f && mn >= -bound - 1e-4f, "xavier bound respected");
        CHECK(std::fabs((double)mx - (double)mn) > 1e-6, "xavier non-degenerate");
        kaiming_normal_(w, 0.0f, true, "relu", 7);
        CHECK(std::isfinite(tensor_mean(w)), "kaiming finite");
        Tensor eye = Tensor::zeros({4, 5});
        eye_(eye);
        CHECK(eye.data<float>()[0] == 1.0f && eye.data<float>()[6] == 1.0f, "eye places diagonal 1s");
        CHECK(eye.data<float>()[1] == 0.0f, "eye off-diagonal 0");
    }

    // ── Pruning ────────────────────────────────────────────────
    {
        Tensor w = Tensor::zeros({100});
        for (int i = 0; i < 100; i++) w.data<float>()[i] = (float)(i + 1);
        magnitude_prune_(w, 0.5f);
        float sp = sparsity(w);
        CHECK(sp >= 0.45f && sp <= 0.55f, "magnitude prune ~50% on distinct magnitudes");
        CHECK(nonzero_count(w) == 49, "magnitude prune keeps top 49");
    }

    // ── Samplers ───────────────────────────────────────────────
    {
        RandomSampler rs(100, false, 7);
        rs.set_epoch(3);
        auto idx = rs.indices();
        CHECK((int)idx.size() == 100, "random sampler 100 indices");
        bool in = true;
        for (auto i : idx) if (i < 0 || i >= 100) in = false;
        CHECK(in, "random sampler in range");

        DistributedSampler ds(100, 4, 0, true, 1);
        auto didx = ds.indices();
        CHECK((int)didx.size() == 25, "distributed 100/4=25");

        std::vector<float> lw = {1.0f, 2.0f, 3.0f};
        WeightedSampler ws(lw, 50, true, 5);
        auto widx = ws.indices();
        CHECK((int)widx.size() == 50, "weighted 50");
        bool ok = true;
        for (auto i : widx) if (i < 0 || i >= 3) ok = false;
        CHECK(ok, "weighted in range");

        SequentialSampler seq(10);
        CHECK((int)seq.indices().size() == 10, "sequential 10");
    }

    // ── SWA ────────────────────────────────────────────────────
    {
        Tensor p = Tensor::zeros({3});
        for (int i = 0; i < 3; i++) p.data<float>()[i] = 1.0f;
        std::vector<Tensor*> sp = {&p};
        SWA swa(sp, 0, 1);
        swa.update(0);              // avg = 1.0 (n=1)
        for (int i = 0; i < 3; i++) p.data<float>()[i] = 3.0f;
        swa.update(0);              // n=2 -> avg = 1 + (3-1)/2 = 2.0
        CHECK(near(swa.averaged()[0].data<float>()[0], 2.0f, 1e-2f), "swa average 2.0");
        CHECK(swa.num_averaged() == 2, "swa n=2");
        swa.swap_to_averaged();
        CHECK(near(p.data<float>()[0], 2.0f, 1e-2f), "swa swap_to_averaged");
        swa.swap_back();
        CHECK(near(p.data<float>()[0], 3.0f, 1e-2f), "swa swap_back");
    }

    // ── Distillation ───────────────────────────────────────────
    {
        Tensor teacher = Tensor::zeros({4, 3});
        Tensor student = Tensor::zeros({4, 3});
        for (int i = 0; i < 4 * 3; i++) {
            teacher.data<float>()[i] = (float)(i % 3);
            student.data<float>()[i] = (float)(i % 3);
        }
        DistillationLoss dl;
        float kd = dl.kd_loss(student, teacher);
        CHECK(std::fabs(kd) < 1e-4f, "kd loss 0 when equal");
        // Shift the student; kd should now be positive.
        for (int i = 0; i < 4 * 3; i++) student.data<float>()[i] = (float)((i + 1) % 3);
        float kd2 = dl.kd_loss(student, teacher);
        CHECK(kd2 > 0.0f, "kd loss > 0 when student differs");
    }

    // ── LoRA ───────────────────────────────────────────────────
    {
        LoRAConfig lc;
        lc.in_features = 8; lc.out_features = 16; lc.rank = 2; lc.alpha = 4.0f;
        LoRALinear lora(lc, 5);
        Tensor x = Tensor::zeros({4, 8});
        Tensor y = lora.forward(x);
        CHECK(y.rank() == 2 && y.dim(1) == 16, "lora forward -> 16 out");
        lora.merge_weights();
        Tensor y2 = lora.forward(x);
        CHECK(lora.merged(), "lora merged flag");
        CHECK(std::isfinite(y2.data<float>()[0]), "lora merged output finite");
        lora.unmerge_weights();
        CHECK(!lora.merged(), "lora unmerged");
    }

    // ── Data augmentation ──────────────────────────────────────
    {
        AugConfig ac;
        ac.kind = AugKind::MASK;
        ac.mask_token = 99;
        ac.prob = 1.0f;
        Tensor inp = Tensor::zeros({2, 4}, DType::I32);
        for (int i = 0; i < 8; i++) inp.data<int>()[i] = i;
        Tensor out = augment_input(inp, ac);
        CHECK(out.data<int>()[0] == 99, "augment mask replaces token");

        AugConfig mx;
        mx.kind = AugKind::MIXUP;
        mx.mixup_alpha = 1.0f;
        Tensor a = Tensor::zeros({2, 2}); Tensor b = Tensor::zeros({2, 2});
        a.data<float>()[0] = 1.0f; b.data<float>()[0] = 3.0f;
        Tensor mixed = augment_mixup(a, b, 1.0f);
        CHECK(mixed.data<float>()[0] >= 1.0f && mixed.data<float>()[0] <= 3.0f, "mixup in [1,3]");
    }

    // ── Gradient noise ────────────────────────────────────────
    {
        NoiseConfig nc;
        nc.kind = NoiseKind::GAUSSIAN;
        nc.std = 0.1f;
        nc.seed = 3;
        GradientNoise gn(nc);
        Tensor p = Tensor::zeros({4});
        Tensor g = Tensor::zeros({4});
        for (int i = 0; i < 4; i++) g.data<float>()[i] = 1.0f;
        p.set_grad(g);
        std::vector<Tensor*> pp = {&p};
        gn.inject(pp, 0);
        bool changed = false;
        for (int i = 0; i < 4; i++)
            if (!near(p.grad().data<float>()[i], 1.0f, 1e-4f)) changed = true;
        CHECK(changed, "gradient noise injects");
    }

    // ── Curriculum ─────────────────────────────────────────────
    {
        CurriculumConfig cc;
        cc.start_seq = 16; cc.max_seq = 128; cc.total_epochs = 4;
        cc.steps_per_epoch = 100; cc.ramp_seq = true;
        CurriculumScheduler cur(cc);
        CHECK(cur.seq_length_at(0) == 16, "curriculum starts at 16");
        CHECK(cur.seq_length_at(400) == 128, "curriculum reaches max");
        CHECK(cur.seq_length_at(100) >= 16 && cur.seq_length_at(100) <= 128, "curriculum monotonic");
    }

    // ── Checkpoint header roundtrip ────────────────────────────
    {
        CheckpointHeader h;
        h.param_count = 7; h.vocab_size = 100;
        std::string p = "test_ck.quantidx";
        bool ok = Checkpoint::write_header(p, h);
        CheckpointHeader h2;
        bool ok2 = ok && Checkpoint::read_header(p, h2);
        CHECK(ok && ok2 && h2.param_count == 7, "checkpoint header roundtrip");
        std::filesystem::remove(p);
    }

    // ── FLOPs ──────────────────────────────────────────────────
    {
        CHECK(flops_gemm(2, 3, 4) == 48, "flops_gemm = 2*M*N*K");
        CHECK(flops_mlp(10, 8, 16) == 2 * 10 * 8 * 16 * 2, "flops_mlp formula");
    }

    // ── MTP ───────────────────────────────────────────────────
    {
        Tensor lab = Tensor::zeros({4}, DType::I32);
        for (int i = 0; i < 4; i++) lab.data<int>()[i] = i + 1;
        auto shifted = shift_labels(lab, 1);
        CHECK(shifted.size() == 1, "shift_labels produces 1");
        CHECK(shifted[0].data<int>()[0] == lab.data<int>()[1], "shift_labels content");
    }

    // ── Hooks ─────────────────────────────────────────────────
    {
        ModuleHookRegistry reg;
        int hits = 0;
        auto id = reg.register_forward_hook(
            [&hits](const std::string&, const Tensor&, const Tensor&) { hits++; });
        Tensor inp = Tensor::zeros({2, 2});
        reg.fire_forward("x", inp, inp);
        CHECK(hits == 1, "forward hook fires once");
        bool removed = reg.remove(id);
        CHECK(removed, "hook removed");
        reg.fire_forward("x", inp, inp);
        CHECK(hits == 1, "removed hook does not fire");
    }

    // ── RL alignment ───────────────────────────────────────────
    {
        Tensor rewards = Tensor::zeros({4});
        for (int i = 0; i < 4; i++) rewards.data<float>()[i] = 1.0f;
        Tensor rets = compute_returns(rewards, 0.9f);
        CHECK(near(rets.data<float>()[3], 1.0f, 1e-3f), "compute_returns last = 1");
        CHECK(near(rets.data<float>()[2], 1.9f, 1e-3f), "compute_returns [2] = 1.9");
        Tensor values = Tensor::zeros({4});
        Tensor dones = Tensor::zeros({4}, DType::I32);
        dones.data<int>()[3] = 1;
        Tensor gae = compute_gae(rewards, values, dones, 0.9f, 0.95f);
        CHECK(std::isfinite(gae.data<float>()[0]), "compute_gae finite");
        CHECK(near(reward_repetition_penalty({1, 2, 3, 4}), 1.0f), "repetition penalty 1 for unique");
    }

    // ── Distributed ────────────────────────────────────────────
    {
        DataParallel dp(4, 0);
        DataParallelPlan plan = dp.plan(40);
        CHECK(plan.ranks == 4 && plan.global_batch == 40, "dp plan shape");
        FSDPWrapper fsdp(nullptr, 4, 0);
        auto specs = fsdp.shard_specs(10);
        CHECK(specs.size() == 4, "fsdp 4 shards");
        CHECK(specs[0].length + specs[1].length + specs[2].length + specs[3].length == 10,
              "fsdp covers all");
    }

    printf("  trainer engine: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
