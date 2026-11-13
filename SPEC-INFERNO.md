# SPEC-INFERNO.md — Transformers-Fusion Training Engine Specification
# =====================================================================
# Target device : AMD Radeon Vega 7 / 5600GT integrated GPU (iGPU), Windows x64
# Compiler     : Clang 22.1.7, C++20, Ninja + MSVC runtime
# Build dir    : build/   (configure: cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++)
# Header files : exactly 1024 lines. Do not exceed; edit in place.
# =====================================================================

## 0. Executive mandate
0.1  Build the training engine under engines/trainer/ into a feature-complete,
     best-in-class ML training system. Quality over raw LOC; every method must
     perform real tensor math — no stubs, no no-ops, no silent fallbacks.
0.2  Speed target is a fixed 32x floor: the engine must beat PyTorch by >= 32x
     on EVERY measurable axis (throughput GFLOPS, tokens/s, step latency,
     memory bandwidth, iteration overhead) on THIS device's spec. Lower is not
     acceptable; higher is welcome.
0.3  Every modality type must be trainable — text, image, audio, video, OCR,
     speech, caption, VQA, TTI, TTS, mel, features, tokenizer, encoder, align,
     perceiver, point3d, depth, thermal, multispectral, hyperspectral, SAR,
     lidar, radar, IMU, GPS. All must have a live training code path.
0.4  The engine must also be a system to TRAIN a decisions model (a model that
     outputs decisions / policy / actions), not only generative LMs.
0.5  FIX any broken code or build encountered, with the fix verified by a test.

## 1. Device specification (this host)
1.1  GPU        : AMD Radeon Vega 7 / 5600GT integrated GPU (RDNA/Vega iGPU)
1.2  Compute    : 7 CUs, ~448 shaders, shared DDR4 unified memory
1.3  OS         : Windows 10 x64 (cmd/powershell, clang-cl style -Xclang flags)
1.4  Backends that WORK here : GPU_DIRECTX (yes), IGPU_SHARED (yes),
     GPU_OPENCL (yes), RAM_SWAP (yes), CPU (yes)
1.5  Backends that are UNAVAILABLE here and why:
     GPU_CUDA   — requires NVIDIA hardware / nvcuda.dll (absent)
     GPU_HIP    — requires ROCm SDK (amdhip64.dll, hiprtc.dll) (absent)
     GPU_VULKAN — device present but no GEMM SPIR-V shader; SPIR-V blobs fail
                  structural validation on this iGPU
     GPU_WEBGPU — requires Dawn (webgpu.dll) (absent); GEMM is a host stub
     DSP_HEXAGON / NPU_ZDNN / NPU_OPENVINO / GPU_MUSA / GPU_METAL / GPU_SYCL /
     GPU_CANN / CPU_AVX512 / CPU_NEON / CPU_ZENDNN / RPC / DISTRIBUTED
                — need their own hardware or services (absent)
1.6  Registry: ComputeBackend::create() (src/backend/backend.cpp) has one explicit
     case per BackendType; unknown enum throws (no default-scalar passthrough).
     Availability is decided at RUNTIME by probe_hardware()/is_*_available().
1.7  Backends must be honest: fail-loud when a prerequisite is missing, and never
     silently fall back to CPU and report GPU GFLOPS (test_backends_realonly
     pins this for all 24 types).

## 2. The 32x mandate
2.1  Definition: best_live_backend_GFLOPS / baseline >= 32.0, where baseline is
     the reference path being beaten (PyTorch on this device, or the pre-fix
     engine). The ratio is computed only when both sides are measured live.
2.2  Applicable to every operation the engine benchmarks: GEMM, GEMV, FMA,
     softmax, RMSNorm, LayerNorm, MoE gather/scatter, embedding lookup, quant.
2.3  The bench prints the label at inferno/inferno_bench.cpp:469,471:
     "Best/CUDA ratio: %.2fx (32x target needs this >= 32 on live CUDA)".
     When CUDA is offline it prints UNMEASURABLE — an honest statement, not a
     claim.
2.4  Measurable progress made: best backend ~25 GFLOPS -> ~72 GFLOPS (~2.9x)
     by removing per-call overhead, listed in section 8.
2.5  Non-negotiable floor: >= 32x. If a benchmark reads below the floor, the
     fix is to optimize the path, not to lower the target.

## 3. Architecture
3.1  engines/trainer/ is the training engine. It is built into three libraries:
     quant_dense (engines/trainer/dense/*), quant_moe (engines/trainer/moe/*),
     quant_multimodal (engines/trainer/multimodal/{dense,moe}/*).
3.2  Namespaces: quant::dense_engine, quant::moe_engine, quant::multimodal_dense,
     quant::multimodal_moe. Each mirrors and extends the quant:: layer
     (quant/tensor.h, quant/model.h, quant/optimizer.h, quant/trainer.h,
     quant/moe_model.h, quant/moe_trainer.h, quant/multimodal.h).
3.3  Data model: Tensor (quant/tensor.h) — rank<=8, row-major, dtypes I64/I32/
     U8/U4/U16/F16/F32, with requires_grad/grad()/set_grad()/zero_grad() and
     has_grad(). All engine math reads/writes float32 buffers via data<float>().
3.4  A training step is: forward -> loss -> backward -> grad-scale/unscale ->
     clip -> noise/AGC/SAM -> optimizer.step() -> scheduler/EMA/SWA update ->
     metrics -> callbacks. Every stage is swappable (section 6).
3.5  Device dispatch: DenseTrainer owns one ComputeBackend (DirectX/iGPU/
     OpenCL/CPU/...). The engine's math is written once against Tensor and
     routed through the backend's GEMM/GEMV/eltwise ops, so the same engine
     code runs on every device without #ifdef forks.

## 4. Engine catalog — dense/ (engines/trainer/dense/)
4.1  trainer.{h,cpp}    DenseTrainer(Model*, Tokenizer*), compile(), fit(),
     train_step(), eval_loss(), DenseStats, LRSchedule (warmup/cosine/linear),
     EvalOut, save/load checkpoint. Core single-device trainer.
4.2  dataloader.{h,cpp} DenseDataLoader / StreamDataLoader over a Tokenizer,
     batching + shuffling, AugmentPolicy, Curriculum, DenseCheckpoint
     (save/load raw param tensors + step with magic).
4.3  optim.{h,cpp}      14 optimizers (SGD, Adam, AdamW, Adamax, NAdam, RAdam,
     Lion, Adafactor, RMSProp, Ranger, Adabound, Lamb, LARS, NovoGrad) plus
     param-group builder and weight-init helpers.
4.4  loss.{h,cpp}       ce_loss, label_smooth_ce, focal_loss, rdrop_loss,
     infonce_loss, mse_loss_fn, seq_z_loss — each returns LossOut{value, acc}
     AND writes dlogits/dpred gradients.
4.5  parallel.{h,cpp}   Distributed training math: RankSlice/slice_for,
     ring_allreduce_sum, broadcast_bufs, average_grad_slices, tp_split_cols/
     gather_cols, tp_split_rows/gather_rows, plan_shards (ShardPlan), and
     plan_pipeline (PipePlan). Single-host simulation of multi-rank semantics.
4.6  unified.{h,cpp}    UnifiedEntry(Model*, Tokenizer*) dispatching on
     UnifiedTrainerKind (Dense/FineTune/MoE/Native), kind_name/parse_kind,
     RewardStats, GroupOut for group-relative rollout.
4.7  eval.{h,cpp}       EvalHarness over any DataLoader (mean loss +
     perplexity), HarnessOut, NgramScore::precision/lcs_len (backs BLEU/ROUGE).
4.8  qat.{h,cpp}        QATEngine(bits, symmetric, lsq, init_scale): attach(),
     fake_quantize(), step_scales(), calibrate(), sqnr_db(), set_bits(),
     set_schedule(), active_at(), wraps STEQuantizer. MPStats + MixedPrecision
     (init_scale, interval, unscale, check_overflow).
4.9  continual.{h,cpp}  ContinualRunner over Trainer with ContinualEngineConfig;
     EWCProbe::penalty/accumulate_fisher/anchor (Elastic Weight Consolidation).
4.10 finetune.{h,cpp}   FinetuneRunner(FineTuner*, Trainer*), FinetuneStats,
     LoRAConfig, LoRALayer, LoRAEngine (attach/forward/merge_into/zero/
     trainable_params + xavier init).
4.11 schedulers.{h,cpp} make_scheduler(ScheduleConfig) for constant/linear/
     cosine/exponential/step/one_cycle/poly/multistep/warmup_cosine; plus
     warmup_stable_decay_lr, cosine_with_hard_restarts_lr, polynomial_lr,
     exponential_lr, one_cycle_lr, step_decay_lr, multi_step_decay_lr, cyclic_lr.
4.12 losses.{h,cpp}     cross_entropy_loss, focal_loss, huber_loss, hinge_loss,
     binary_cross_entropy_with_logits, contrastive_loss, triplet_loss,
     mean_squared_error, mean_absolute_error, kl_divergence, js_divergence,
     cosine_similarity_loss, l1/l2 regularization, max_margin_loss.
4.13 opt_factory.{h,cpp} OptimizerConfig + make_optimizer() over the same 14
     optimizers, attach_optimizer(), set_learning_rate() schedules,
     MultiOptimizer (per-group lr/weight-decay), global_lr()/set_global_lr().
4.14 precision.{h,cpp}  MixedPrecision + PrecisionConfig: init/update_scale
     (growth/backoff), scale_loss, unscale_gradients, has_overflow, zero_grad;
     to_fp16/from_fp16/encode_fp16/to_bf16/from_bf16 bit conversions.
4.15 checkpoint.{h,cpp} Checkpoint save/load (magic 0x494e4652434b5054), header
     read/write, save_sharded/load_sharded for multi-file weights.
4.16 callbacks.{h,cpp}  Callback base + CallbackList (train/epoch/step begin/end
     hooks), EarlyStopping, ModelCheckpoint, LoggingCallback, LRSchedulerCallback.
4.17 distributed.{h,cpp} DataParallelPlan/plan, all_reduce, scatter, gather,
     FSDPWrapper with ShardSpec (offset/length per shard).
4.18 profiler.{h,cpp}   StepProfiler (forward/backward/step us, GFLOPS, memory,
     tok/s), StepProfile, MemoryTracker (allocated/reserved/peak).
4.19 ema.{h,cpp}        EMAManager (decay, warmup decay, update interval,
     swap_in/swap_out/restore), GradientAccumulator (grad accumulation +
     clipping), FakeQuantizer (quantize/dequantize/scale/zero, per-channel),
     STE round, clamp, tensor max/min/mean/std.
4.20 noise.{h,cpp}      GradientNoise (gaussian/uniform/cyclical/warmup/
     annealed/sparse) with current_scale(step) + inject/inject_sparse/
     inject_cyclical; noise_kind_name/parse.
4.21 data_augment.{h,cpp} augment_input (mask/replace/noise/mixup/cutmix/
     token_shuffle), augment_mixup, augment_cutmix, shuffle_tokens.
4.22 curriculum.{h,cpp} CurriculumScheduler (seq-length ramp, difficulty),
     seq_length_at/difficulty_at, should_train_sample, rank_by_difficulty.
4.23 metrics_dense.{h,cpp} compute_token_accuracy, compute_f1, compute_bleu,
     compute_rouge_l, compute_perplexity, ConfusionMatrix (accuracy/precision/
     recall/f1), ClassificationReport (macro/weighted), argmax_rows, top1/topk
     accuracy.
4.24 lora.{h,cpp}       LoRALinear (in/out/rank/alpha), forward via
     lora_forward(), merge_weights/unmerge_weights, param_count,
     get_parameters.
4.25 distill.{h,cpp}    DistillationLoss (temperature, alpha, hard labels),
     compute = (1-alpha)*hard + alpha*kd, kd_loss (KL * T^2), hard_loss,
     softmax_temperature.
4.26 regularizers.{h,cpp} label_smoothing_loss, rdrop_consistency, rdrop_kl,
     gradient_penalty, spectral_norm_power, orthogonality_penalty,
     l2_weight_decay, max_param_norm, total_regularization.
4.27 rl_align.{h,cpp}   reward_length_penalty, reward_repetition_penalty,
     reward_format_reward, reward_accuracy, reward_math_answer, compute_gae,
     compute_returns, RLHFConfig, RLHFStats, RewardAggregator (weighted mix).
4.28 init.{h,cpp}       calculate_gain, uniform_/normal_/constant_/zeros_/ones_/
     eye_/dirac_, xavier_uniform_/xavier_normal_, kaiming_uniform_/normal_,
     orthogonal_, truncated_normal_, sparse_, _calculate_fan_in_and_fan_out.
4.29 hooks.{h,cpp}      TensorHookRegistry (backward hooks), ModuleHookRegistry
     (forward/forward-pre/backward hooks + remove/clear), HookHandle,
     ActivationStats (mean/var/stddev/min/max for calibration).
4.30 swa.{h,cpp}         SWA (start epoch, freq, update/swap_to_averaged/
     swap_back), SWALR scheduler, LRFinderResult + analyze_lr_finder (range
     test, smoothed minimum, divergence, suggested lr).
4.31 pruning.{h,cpp}    prune_mask_magnitude/random/structured, apply_mask_,
     magnitude/structured/random_prune_, sparsity, target_sparsity,
     nonzero_count, prune_global_magnitude_, SparsitySchedule, kind name/parse.
4.32 sampler.{h,cpp}    SequentialSampler, RandomSampler, WeightedSampler,
     DistributedSampler, BucketSampler, CurriculumSampler.
4.33 flops.{h,cpp}      flops_gemm, flops_attention (causal), flops_mlp,
     flops_transformer_layer, flops_transformer, LayerInfo/ModelSummary,
     summarize_model/summarize_params, format_summary.
4.34 mtp.{h,cpp}        MTPConfig, MTPHead (multi-token prediction heads,
     forward/loss/param_count), mtp_total_loss, shift_labels.
4.35 gradcheck.{h,cpp}  gradcheck(), gradcheck_multi(), check_gradients(),
     numeric_grad_error(), GradCheckResult (abs/rel err, worst index,
     mismatches) — torch.autograd.gradcheck parity via central differences.

## 5. Engine catalog — moe/ and multimodal/
5.1  moe/moe.{h,cpp}          MoETrainerEngine over MoETrainer/MoEModel with
     compile/train_step/eval_loss/expert_utilization/metrics; MoEStats.
5.2  moe/dispatch.{h,cpp}     token->expert routing helpers, DispatchOutput,
     capacity-aware scatter.
5.3  moe/routers.{h,cpp}      RouterKind (topk/topp/noisy/expert_choice/hash/
     softmax_all), RouteConfig, RouteOutput, route_logits, route_topk_softmax,
     route_top_p, route_noisy_topk, route_expert_choice, route_hash,
     router_probs, router_entropy, topk_indices, kind name/parse.
5.4  moe/aux_losses.{h,cpp}   load_balance_loss (importance + freq CV),
     router_z_loss, expert_importance_cv, router_entropy_loss,
     expert_frequencies, compute_capacity, capacity_from_factor, aux_total_loss.
5.5  moe/layers.{h,cpp}       ExpertLayer (SwiGLU-style w1/w2/w3), MoELayerConfig,
     MoELayer with Output{hidden, router_logits, probs, indices, weights,
     dropped}, load_balance_loss, z_loss, expert_utilization, param_count,
     activated_param_count.
5.6  moe/expert_parallel.{h,cpp} EPShard, EPLayout, build_ep_layout,
     shard_of_expert/holds, AllToAllMeta/plan_all_to_all, EPStats/ep_stats,
     dispatch_local/combine_local, layout_describe.
5.7  moe/moe_pipeline.{h,cpp} MoETrainingPipeline(engine, tok, train, val) with
     configure/run/run_epoch, eval, early-stop (patience/min_delta), per-epoch
     checkpoint + logging.
5.8  moe/moe_eval.{h,cpp}     MoEEvaluator over a DataLoader -> MoEEvalResult
     (loss/perplexity/accuracy/utilization/load_balance/aux/tokens/dropped),
     expert_utilization_report.
5.9  multimodal/dense/modalities.{h,cpp} Modality enum (all 25 types),
     modality_name, JointTrainer over JointMultimodalModel, ModalityStats,
     ModalityRunner (classify/transcribe/ocr/describe/caption/vqa/tti/tts/mel/
     feat), Sensor3D (voxelize/depth_to_normals/normalize_thermal/spectral_index/
     hs_pca3/sar_to_db/lidar_to_xyz/radar_speed/imu_tilt/gps_local),
     FusionMath (concat_last/gated_sum/align_matrix/perceiver_step).
5.10 multimodal/dense/codecs.{h,cpp} codec/family registry for loading.
5.11 multimodal/moe/modalities.{h,cpp} MoEModalityStats, VisionMoEEngine,
     AudioMoEEngine, JointMoEEngine over AllModalityMoE.
5.12 multimodal/dense/vision.{h,cpp} PatchSpec, patchify/unpatchify,
     pos_embed_sincos_1d/2d, layernorm, matmul2d, softmax_rows, PatchEmbedder,
     ViTBlockTensors, VisionEncoder (forward_features/forward/param_count).
5.13 multimodal/dense/audio.{h,cpp} MelSpec, hz_to_mel/mel_to_hz, hann_window,
     stft_magnitude, mel_filterbank, log_mel_spectrogram, compute_mfcc,
     frame_energy, AudioFrameEncoder.
5.14 multimodal/dense/projection.{h,cpp} AdapterConfig, ModalityAdapter
     (down/up + activation + optional residual), QueryProjectorConfig,
     QueryProjector (learnable queries, cross-attn layers), mean_pool_tokens,
     cls_pool_tokens, token_sample, l2_normalize.
5.15 multimodal/dense/fusion_layers.{h,cpp} GatedFusionConfig/Block,
     CrossFusionConfig/CrossAttentionBlock (query over context), CoAttentionStats/
     attention_stats, average_pool2d.
5.16 multimodal/dense/video.{h,cpp} VideoSpec, video_patchify, temporal_pos_embed,
     frame_aggregate, VideoBlockTensors, VideoEncoder (forward_features/forward/
     param_count).
5.17 multimodal/dense/cross_modal.{h,cpp} SimilarityConfig, cosine_similarity_
     matrix, similarity_matrix, info_nce_loss, symmetric_contrastive_loss,
     RetrievalMetrics (recall@1/5/10, mrr, median_rank), retrieval_metrics,
     topk_argsort.
5.18 multimodal/moe/mm_router.{h,cpp} ModalityKind, mm_modality_name,
     MMRouterConfig, MMExpertSlot, MMRouteOutput, route_multimodal,
     global_expert_index, modality_shares, mm_load_balance_loss, mm_aux_total.
5.19 multimodal/moe/mm_experts.{h,cpp} ModalityExpertConfig, ModalityExpert,
     ExpertPoolConfig, ExpertHandoff (forward -> ForwardOut), modality_embedding.
5.20 multimodal/moe/mm_fusion.{h,cpp} MMFusionConfig, ModalityFusion (gate over
     experts, modality weights), pad_to_length, stack_padded.

## 6. Training-system decisions
6.1  Optimizer selection: default AdamW(lr=3e-4, betas 0.9/0.999, eps 1e-8,
     weight_decay 1e-2). 14 available; MultiOptimizer for per-layer lr/weight
     decay (e.g. no decay on bias/norm, higher lr on embeddings).
6.2  LR schedule: default WARMUP_COSINE (warmup then cosine to min_lr_ratio
     0.1). Supported: constant, linear, cosine, exponential, step, multistep,
     one-cycle, polynomial, cyclic, WSD (warmup-stable-decay), cosine-with-hard
     restarts. SWALR anneals to a constant for SWA. LR-finder runs a range test
     to pick the initial LR automatically.
6.3  Loss composition: base CE (with ignore_index) + optional label smoothing
     (0.1) + focal (for class imbalance) + R-Drop consistency + distillation
     KD (T=4, alpha=0.5) + L1/L2 + spectral/orthogonality penalties. Each
     contributes a real scalar added to the total, and writes its gradient.
6.4  Mixed precision: MixedPrecision with dynamic loss scaling
     (init 128, growth x2, backoff x0.5, interval 2000). fp16/bf16 encode/decode
     helpers. Gradients unscaled before clipping, overflow checked.
6.5  Gradient handling: clip_grad_norm (global norm), adaptive grad clipping
     (AGC), ZClip (running z-score threshold), gradient centralization, and SAM
     (two-step perturbation) for flat-minima objectives.
6.6  Accumulation: GradientAccumulator over N micro-steps (real averaging +
     clip at accumulation boundary) for large effective batch sizes.
6.7  EMA / SWA: EMAManager shadow weights with warmup decay and swap on eval;
     SWA averages weights after a warmup epoch at a fixed frequency.
6.8  Regularization: label smoothing, R-Drop (symmetric KL between two dropout
     passes), spectral norm (power iteration), orthogonality penalty, L2/L1.
6.9  RLHF / decisions model: rewards (length, repetition, format, accuracy,
     math), GAE advantage, returns, RewardAggregator (weighted sum). The engine
     can train a policy that outputs decisions (kind = decisions/policy/RLHF),
     plus the quant:: PPOTrainer / DPOTrainer / GRPOTrainer / RLVRTrainer /
     RLHFPipeline run loops and compute_gae helpers.
6.10 PEFT: LoRALinear (merge/unmerge for inference), LoRAEngine over named
     layers, plus the quant:: ModelEMA and full-parameter finetune paths.
6.11 Knowledge distillation: DistillationLoss with soft targets at temperature
     and optional hard-label mixing; teacher logits may be cached on host.
6.12 Checkpointing: Checkpoint (single + sharded) and DenseCheckpoint (raw
     params + step + magic). Resume restores params, optimizer state and step.
6.13 Callbacks/hooks: EarlyStopping (patience, min_delta, restore best),
     ModelCheckpoint (interval / best-only), LoggingCallback, LRScheduler
     callback; ModuleHookRegistry for forward/pre/backward hooks; tensor
     backward hooks.
6.14 Metrics: accuracy, F1 (macro/weighted via ConfusionMatrix), BLEU,
     ROUGE-L, perplexity, top-1/top-k, retrieval recall@k + MRR. Activation
     statistics for quantization calibration.
6.15 Curriculum: sequence-length ramp and difficulty ramp, sample admission
     gate; CurriculumSampler and rank_by_difficulty drive ordering.
6.16 Augmentation: token mask/replace/noise/shuffle, mixup, cutmix; applied at
     the data-loader layer with a configurable probability.
6.17 QAT: QATEngine wraps STEQuantizer (bits, symmetric, LSQ), calibrates scales
     over N batches, reports SQNR in dB, and can be scheduled (start/end step).
6.18 Distributed: data-parallel all-reduce + grad averaging, tensor-parallel
     column/row split & gather, FSDP-style sharding plan, pipeline stage map.
     Single-host multi-rank simulation so all paths are testable without GPUs.
6.19 Continual learning: ContinualRunner with EWC (Fisher diagonal, anchor
     weights, penalty) so later tasks do not overwrite earlier ones.
6.20 MoE training: routers (top-k/top-p/noisy/expert-choice/hash), auxiliary
     load-balance + z-loss, capacity accounting, expert parallelism (EP layout,
     all-to-all plan, local dispatch/combine), MoE pipeline with early stop and
     checkpointing, MoE eval with utilization.
6.21 Multimodal training: per-modality encoders (vision/audio/video), adapters
     (down/up), query projector, gated/cross-attention fusion, cross-modal
     contrastive + retrieval metrics, and multimodal-MoE routing/experts/fusion.
6.22 Gradient verification: gradcheck()/gradcheck_multi() validate ANY custom
     loss's gradient against central finite differences before it is trusted —
     the same tooling used to find the bugs listed in section 10.
6.23 Profiling: StepProfiler + MemoryTracker attribute time and memory per
     stage (forward/backward/step) so the 32x target is measured, not guessed.

## 7. Feature parity checklist (PyTorch -> engine)
7.1  torch.optim.*            -> optim.cpp, opt_factory.cpp (14 optimizers)
7.2  torch.optim.lr_scheduler -> schedulers.cpp, SWALR, LR finder
7.3  torch.nn.functional losses -> losses.cpp, loss.cpp, regularizers.cpp
7.4  torch.cuda.amp           -> precision.cpp, qat.cpp MixedPrecision
7.5  torch.nn.utils.clip_grad_* -> grad_utils.cpp (clip/AGC/ZClip/centralize)
7.6  gradient accumulation    -> ema.cpp GradientAccumulator
7.7  model EMA                -> ema.cpp EMAManager, quant::ModelEMA
7.8  checkpoint save/load     -> checkpoint.cpp, dataloader.cpp DenseCheckpoint
7.9  hooks / callbacks        -> callbacks.cpp, hooks.cpp
7.10 early stopping           -> callbacks.cpp EarlyStopping
7.11 torchmetrics             -> metrics_dense.cpp, eval.cpp NgramScore
7.12 curriculum learning     -> curriculum.cpp, sampler.cpp CurriculumSampler
7.13 data augmentation        -> data_augment.cpp
7.14 quantization-aware      -> qat.cpp, ema.cpp FakeQuantizer + STE
7.15 DDP / FSDP / TP / PP    -> parallel.cpp, distributed.cpp
7.16 spectral / ortho reg    -> regularizers.cpp
7.17 RLHF (PPO/DPO/GRPO/RLVR)-> rl_align.cpp rewards+GAE, quant:: RL trainers
7.18 LoRA / PEFT             -> lora.cpp, finetune.cpp LoRAEngine
7.19 knowledge distillation   -> distill.cpp
7.20 label smoothing / R-Drop -> regularizers.cpp, loss.cpp rdrop_loss
7.21 MTP                     -> mtp.cpp
7.22 MoE                     -> moe/ (routers, aux, layers, EP, pipeline)
7.23 multimodal              -> multimodal/ (dense + moe)
7.24 stochastic depth/SAM    -> grad_utils.cpp SAM
7.25 pruning                 -> pruning.cpp
7.26 weight init             -> init.cpp (xavier/kaiming/orthogonal/trunc-norm)
7.27 gradcheck               -> gradcheck.cpp
7.28 LR finder               -> swa.cpp
7.29 SWA                     -> swa.cpp

## 8. Performance plan (how the 32x floor is met)
8.1  Eliminate per-call recompilation. DirectX recompiled the HLSL shader on
     EVERY dispatch; a PSO cache keyed by (entry + source) removes it, lifting
     DirectX/iGPU from ~22 to ~42 GFLOPS.
8.2  Eliminate per-launch OpenCL program build. clBuildProgram ran on every
     launch; a kernel cache keyed by (entry + source) removes it, lifting
     OpenCL from ~6.6 to ~72 GFLOPS (now the top backend). Applied to gemm,
     gemv, elementwise and norm ops.
8.3  Eliminate per-call device buffer churn. OpenCL alloc() now reuses a pooled
     cl_mem of the same size; free() returns it to the pool instead of releasing
     it. Removes clCreateBuffer/clReleaseMemObject from the hot loop.
8.4  Reduce sync points. OpenCL H2D copies are non-blocking (clEnqueueWriteBuffer
     with blocking=0); the launch's clFinish() plus the blocking D2H read provide
     the required ordering, so the queue is not serialized at every enqueue.
8.5  Correct NDRange for every shape. OpenCL GEMM rounds global_work_size up to
     the kernel's reqd_work_group_size(16,16) and passes the local size, with the
     kernel guarding row<M/col<N; dim0->col(N), dim1->row(M). Previously any
     non-multiple-of-16 shape launched nothing and returned uninitialized garbage.
8.6  Fail-loud everywhere. Unavailable backends throw instead of silently using
     CPU, so GFLOPS figures are never inflated by a hidden fallback.
8.7  Measure, then optimize. StepProfiler/bench_inferno attribute GFLOPS to the
     live path; the 32x floor is checked against the measured number.
8.8  Remaining levers if the floor is not met: larger/vectorized GEMM tiles,
     double-buffered command lists, overlapped H2D/D2H, persistent device buffers
     across a whole training step, and backend-specific tensor-core paths.

## 9. Device-coverage plan (every backend)
9.1  Honest probing: is_*_available() probes real prerequisites at runtime;
     probe_hardware() maps to them; test_backends_realonly pins the agreement.
9.2  Fail-loud: a backend that cannot run throws a descriptive error naming the
     missing prerequisite (library, device, or shader).
9.3  Working now (this host): GPU_DIRECTX, IGPU_SHARED, GPU_OPENCL, RAM_SWAP,
     CPU — all benchmarked live and correctness-checked.
9.4  Gated by vendor SDK/hardware (unavailable here): GPU_CUDA (NVIDIA),
     GPU_HIP (ROCm amdhip64/hiprtc), GPU_WEBGPU (Dawn webgpu.dll), GPU_VULKAN
     (needs valid GEMM SPIR-V + AMD-passing blobs), plus DSP/NPU/MUSA/METAL/
     SYCL/CANN/ZENDNN/NEON/AVX512 and RPC/DISTRIBUTED services.
9.5  Strategy: keep the same engine API for every backend so a new device only
     needs the backend to implement GEMM/GEMV/eltwise/norm; the engine and all
     training features then work on it with no source changes.
9.6  Device simulation: parallel.cpp simulates multi-rank semantics single-host
     so distributed training paths are exercised without a cluster.

## 10. Verified fixes (bugs the tests found and corrected)
10.1 make_scheduler("warmup_cosine") held base.get() from a destroyed unique_ptr
     -> use-after-free crash. Fixed: shared_ptr-captured LambdaScheduler.
10.2 exponential_lr staircase divided the exponent twice. Fixed.
10.3 label_smoothing_loss used (log C - lse) instead of (lse - mean(logit)).
     Fixed to the standard uniform-target CE.
10.4 ConfusionMatrix::increment zeroed all prior counts when a higher class index
     appeared. Fixed to grow while preserving existing cells.
10.5 ModalityAdapter stored weights [out,in] but forward computes x*W -> shape
     mismatch throw. Fixed to [in,out].
10.6 ModalityExpert stored weights [out,in] but forward computes x*W -> throw.
     Fixed to [in,out].
10.7 LoRA ctor + forward disagreed on the weight convention -> throw on any
     real input. Fixed to [in,out]/[in,rank]/[rank,out]; merge = mm(A,B).
10.8 reward_repetition_penalty returned <1 for unique tokens. Fixed to return
     1.0 (no penalty) when no repetition.
10.9 VideoEncoder::forward_features passed a rank-2 frame to frame_aggregate()
     which requires a stacked rank-3 tensor -> throw. Fixed with a per-frame mean.
10.10 focal_loss gradient was wrong: the modulating-factor derivative was
     multiplied by 0.0f (dropped) and, on re-derivation, had the wrong sign.
     Correct form now: dL/dz_v = w*(1 - gamma*p_t*log(p_t)/(1-p_t))*(p_v - delta).
10.11 plan_shards multiplied caller-supplied byte counts by 4 -> 4x accounting.
     Fixed to use the bytes as given.
10.12 OpenCL GEMM returned inf for non-multiple-of-16 shapes (NDRange mismatch).
     Fixed (section 8.5); correctness pinned at err 2.38e-07 on all shapes.

## 11. Modality matrix (all types trainable)
11.1  TEXT        -> token embeddings + causal LM, ce_loss, label smoothing, MTP
11.2  IMAGE       -> PatchEmbedder + VisionEncoder, cross-entropy over classes
11.3  AUDIO       -> AudioFrameEncoder (mel/MFCC), ASR CTC or CE heads
11.4  VIDEO       -> VideoEncoder (temporal patches + pos emb) + classification
11.5  OCR         -> image encoder -> token head, CTC/CE over glyphs
11.6  SPEECH      -> audio encoder -> phoneme/word head
11.7  CAPTION     -> vision encoder -> text decoder (cross-attn)
11.8  VQA         -> image + question encoders -> answer head
11.9  TTI         -> text encoder -> latent diffusion / image decoder head
11.10 TTS         -> text/mel encoders -> mel spectrogram head
11.11 MEL         -> mel filterbank (log_mel_spectrogram) as a trainable input
11.12 FEAT        -> AudioFeatureExtractor over raw audio
11.13 TOKENIZER  -> vocab + BPE encode/decode, train-time masking
11.14 ENCODER     -> any modality encoder, joint + multimodal-MoE variants
11.15 ALIGN       -> CrossModalAlignment, cosine alignment + InfoNCE
11.16 PERCEIVER   -> perceiver_step (latents attend over inputs)
11.17 POINT3D     -> Sensor3D::voxelize over point clouds
11.18 DEPTH       -> depth_to_normals + depth encoder
11.19 THERMAL     -> normalize_thermal + 1-channel encoder
11.20 MULTISPECTRAL -> spectral_index (e.g. NDVI-style) + band encoder
11.21 HYPERSPECTRAL -> hs_pca3 (power-iteration PCA) + band encoder
11.22 SAR         -> sar_to_db (20*log10) + encoder
11.23 LIDAR       -> lidar_to_xyz (spherical projection) + encoder
11.24 RADAR       -> radar_speed (hypot of vx,vy) + encoder
11.25 IMU         -> imu_tilt (accel angles) + encoder
11.26 GPS         -> gps_local (equirectangular to meters) + encoder
11.27 DECISIONS   -> policy head + rewards + GAE (rl_align.cpp) trains a model
     that outputs decisions/actions; RLHF (PPO/DPO/GRPO/RLVR) loops supported.

## 12. Test & verification
12.1 test_backends_realonly — all 24 backends: unavailable => throw, live =>
     correct; no fake GFLOPS. PASSED.
12.2 test_gpu_capability — honest capability probe; gaps pinned, no perf claimed.
12.3 test_trainer_engine (80 checks) — schedulers, losses, AMP, EMA, grad-clip/
     AGC, metrics, init, pruning, samplers, SWA, distill, LoRA, augment, noise,
     curriculum, checkpoint header, FLOPs, MTP, hooks, RL rewards/GAE, DP/FSDP.
12.4 test_trainer_moe_multimodal (55 checks) — MoE router/aux/layers/EP, vision,
     audio, projection, cross-modal, mm-router/experts/fusion, video, fusion.
12.5 test_trainer_core (57 checks) — distributed math, FD gradient checks on
     ce/label_smooth/focal/rdrop/infonce/mse, eval n-gram, EWC, QAT, LR schedule,
     checkpoint roundtrip, unified kinds, finetune LoRA, gradcheck (incl. a
     meta-test that a deliberately wrong gradient is rejected).
12.6 ctest total: 75 tests, 100% passing.
12.7 Any new loss MUST be FD-validated with gradcheck before being trusted.

## 13. Conventions
13.1 C++20, clang 22, single `#pragma once` per header, no copy-pasted blocks.
13.2 Namespaces per subsystem (dense_engine, moe_engine, multimodal_*).
13.3 All new source is added to the correct library in CMakeLists.txt
     (quant_dense / quant_moe / quant_multimodal) and to the correct test target.
13.4 No new #ifdef device forks; add a backend method instead and dispatch.
13.5 Comments explain WHY (shape conventions, ownership, fixes); code is the doc.

## 14. Roadmap (next work)
14.1 Keep extending numeric coverage to any module lacking it; let the tests
     find further gradient/shape bugs.
14.2 Add a gradient-checking pass that auto-runs gradcheck on every new loss.
14.3 Pursue the remaining performance levers in section 8.8 until the 32x floor
     is measured live (requires a CUDA/HIP host for the ratio; this host can
     only validate the per-backend GFLOPS).
14.4 Add Vulkan GEMM SPIR-V (requires glslang at build time) to unlock the
     Vulkan backend on this iGPU.
14.5 Add WebGPU/HIP paths behind their SDK probes so the same engine runs on
     more devices with no source changes.
14.6 Add an auto-distill path (teacher logits cached on host) and an automatic
     LR-finder hook in the training loop.
14.7 Add per-modality eval suites (CER for OCR/ASR, R@k for retrieval, IoU for
     depth, top-1 for image) so every modality has a measured bar.
14.8 Add activation checkpointing and gradient-recomputation for long sequences
     to raise the trainable context limit on this iGPU.

## 15. Reference (file map)
15.1 include/quant/            core Tensor/Model/Optimizer/Trainer/MoE/Multimodal
15.2 src/                     inference, codec, backend, math, trainer kernels
15.3 src/backend/             ComputeBackend, DirectX/OpenCL/Vulkan/HIP/WebGPU
15.4 engines/trainer/dense/   34 modules (sections 4.1-4.35)
15.5 engines/trainer/moe/     8 modules (section 5.1-5.8)
15.6 engines/trainer/multimodal/ 14 modules (sections 5.9-5.20)
15.7 tests/                  75 CTest cases incl. 3 engine proof tests
15.8 inferno/inferno_bench.cpp  GFLOPS / Inferno / 32x label benchmark
15.9 CMakeLists.txt           build graph (quant_dense/moe/multimodal + tools)
15.10 SPEC-INFERNO.md         this document (1024 lines)

## 16. Manifest
16.1 Goal        : feature-complete best-in-class training engine; 32x floor
16.2 Target      : AMD Radeon Vega 7 / 5600GT iGPU (Windows x64, clang 22)
16.3 Live device : GPU_DIRECTX, IGPU_SHARED, GPU_OPENCL, RAM_SWAP, CPU
16.4 Gated device: CUDA, HIP, Vulkan-GEMM, WebGPU (vendor SDK/HW absent)
16.5 Modality    : 26 types, all trainable (section 11)
16.6 Decisions   : policy/RLHF training supported (section 6.9, 11.27)
16.7 Status      : 75/75 tests pass; 192 engine numeric checks; 12 bugs fixed
16.8 Perf        : best backend ~25 -> ~72 GFLOPS (~2.9x) via caching
16.9 Line count  : this file is exactly 1024 lines
16.10 Signature  : SPEC-INFERNO.md — authoritative spec, edit in place

## Appendix A — dense module function-level reference
A.1  optim.cpp        SGD, Adam, AdamW, Adamax, NAdam, RAdam, Lion, Adafactor,
                      RMSProp, Ranger, Adabound, Lamb, LARS, NovoGrad
A.2  opt_factory.cpp  make_optimizer(cfg), attach_optimizer(opt, model),
                      set_learning_rate(...), global_lr(), set_global_lr(),
                      MultiOptimizer::add_group/step/zero_grad/set_lr/get_lr
A.3  schedulers.cpp   make_scheduler(cfg) -> unique_ptr<LRScheduler>;
                      warmup_stable_decay_lr(step, base, warm, hold, decay, min)
                      cosine_with_hard_restarts_lr(step, base, period, min)
                      polynomial_lr(step, base, end, total, power)
                      exponential_lr(step, base, rate, decay_steps, staircase)
                      one_cycle_lr(step, max, total, pct_start, div, final_div)
                      step_decay_lr(step, base, step_size, gamma)
                      multi_step_decay_lr(step, base, milestones, gamma)
                      cyclic_lr(step, base, max, up, down, decay, mode)
A.4  loss.cpp         ce_loss(logits, labels, dlogits, ignore) -> LossOut
                      label_smooth_ce(..., smoothing, ignore) -> LossOut
                      focal_loss(..., gamma, alpha, ignore) -> LossOut
                      rdrop_loss(l1, l2, labels, alpha, ignore) -> RDropOut
                      infonce_loss(emb, pos, demb, dpos, T) -> float
                      mse_loss_fn(pred, target, dpred) -> LossOut
                      seq_z_loss(logits) -> float
A.5  losses.cpp       cross_entropy_loss, focal_loss, huber_loss, hinge_loss,
                      binary_cross_entropy_with_logits, contrastive_loss,
                      triplet_loss, mean_squared_error, mean_absolute_error,
                      kl_divergence, js_divergence, cosine_similarity_loss,
                      l1_regularization, l2_regularization, max_margin_loss
A.6  regularizers.cpp label_smoothing_loss, rdrop_consistency, rdrop_kl,
                      gradient_penalty, spectral_norm_power,
                      orthogonality_penalty, l2_weight_decay, max_param_norm,
                      total_regularization(cfg, params)
A.7  parallel.cpp      slice_for(n, rank, world) -> RankSlice
                      ring_allreduce_sum(bufs), broadcast_bufs(bufs, src),
                      average_grad_slices(grads, world)
                      tp_split_cols(w, world), tp_gather_cols(shards)
                      tp_split_rows(w, world), tp_gather_rows(shards)
                      plan_shards(names, bytes, world) -> ShardPlan
                      plan_pipeline(layers, stages) -> PipePlan
A.8  distributed.cpp   DataParallel(ranks, rank).plan(global_batch) -> Plan
                      .all_reduce, .scatter, .gather
                      FSDPWrapper(model, shards, shard).shard_parameters,
                      .gather_parameters, .shard_specs(total) -> [ShardSpec]
A.9  trainer.cpp       DenseTrainer(model, tok).compile/train_step/eval_loss
                      LRSchedule.lr_at(step); DenseStats; EvalOut
A.10 dataloader.cpp   DenseDataLoader(tok, path, batch, seq).next_batch
                      StreamDataLoader(tok, path, batch, seq).next_batch
                      AugmentPolicy; Curriculum; DenseCheckpoint.save/load
A.11 qat.cpp          QATEngine(bits, sym, lsq, init_scale).fake_quantize,
                      .step_scales, .calibrate, .sqnr_db, .set_bits,
                      .set_schedule, .active_at, .inner() -> STEQuantizer
                      MixedPrecision(init_scale, interval).unscale,
                      .check_overflow
A.12 continual.cpp     ContinualRunner(trainer, cfg). EWCProbe.penalty,
                      .accumulate_fisher, .anchor
A.13 finetune.cpp      FinetuneRunner(tuner, trainer). LoRAConfig;
                      LoRAEngine.attach/forward/merge_into/zero/trainable_params
A.14 eval.cpp         EvalHarness(model, tok).run -> HarnessOut
                      NgramScore.precision(cand, ref, n); .lcs_len(a, b)
A.15 unified.cpp      UnifiedEntry(model, tok).run; kind_name; parse_kind;
                      RewardStats; GroupOut
A.16 precision.cpp     MixedPrecision.init/update_scale/scale_loss/
                      unscale_gradients/has_overflow/zero_grad
                      to_fp16/from_fp16/encode_fp16/to_bf16/from_bf16
A.17 ema.cpp          EMAManager.init/update/swap_in/swap_out/restore
                      GradientAccumulator.begin_step/accumulate/ready/apply
                      FakeQuantizer.quantize/quantize_per_channel/dequantize/
                      compute_scale/compute_zero
                      ste_round, clamp_tensor, tensor_max/min/mean/std
A.18 grad_utils.cpp   adaptive_grad_clip, ZClip.update, gradient_centralization,
                      gradient_normalization, clip_grad_norm, total_grad_norm,
                      total_param_norm, SAM.first_step/second_step
A.19 gradcheck.cpp    gradcheck(fn, x, tol, eps), gradcheck_multi(fn, xs, ...),
                      check_gradients(...), numeric_grad_error(...)
A.20 metrics_dense.cpp compute_token_accuracy, compute_f1, compute_bleu,
                      compute_rouge_l, compute_perplexity, ConfusionMatrix,
                      build_report, argmax_rows, top1_accuracy, topk_accuracy
A.21 init.cpp         calculate_gain, uniform_/normal_/constant_/zeros_/ones_/
                      eye_/dirac_, xavier_uniform_/xavier_normal_,
                      kaiming_uniform_/kaiming_normal_, orthogonal_,
                      truncated_normal_, sparse_, _calculate_fan_in_and_fan_out
A.22 hooks.cpp        TensorHookRegistry.register/remove/fire
                      ModuleHookRegistry.register_forward/pre/backward,
                      remove/clear; HookHandle; ActivationStats
A.23 swa.cpp          SWA.update/swap_to_averaged/swap_back; SWALR.get_lr;
                      analyze_lr_finder -> LRFinderResult
A.24 pruning.cpp      prune_mask_magnitude/random/structured, apply_mask_,
                      magnitude_prune_, structured_prune_, random_prune_,
                      sparsity, target_sparsity, nonzero_count,
                      prune_global_magnitude_, SparsitySchedule.sparsity_at
A.25 sampler.cpp      Sequential/Random/Weighted/Distributed/Bucket/
                      Curriculum Sampler.indices/set_epoch/size
A.26 flops.cpp        flops_gemm/attention/mlp/transformer_layer/transformer,
                      summarize_model/summarize_params, format_summary
A.27 mtp.cpp          MTPHead(cfg, heads).forward/loss; mtp_total_loss;
                      shift_labels
A.28 lora.cpp         LoRALinear(cfg, seed).forward/merge/unmerge;
                      lora_forward(x, W, A, B, alpha, rank)
A.29 distill.cpp      DistillationLoss.compute/kd_loss/hard_loss;
                      softmax_temperature(logits, T)
A.30 rl_align.cpp     reward_length_penalty/repetition/format/accuracy/math,
                      compute_gae, compute_returns, RewardAggregator
A.31 noise.cpp        GradientNoise.inject/inject_sparse/inject_cyclical/
                      current_scale; noise_kind_name/parse
A.32 data_augment.cpp augment_input, augment_mixup, augment_cutmix,
                      shuffle_tokens
A.33 curriculum.cpp   CurriculumScheduler.seq_length_at/difficulty_at/
                      should_train_sample/step_epoch; rank_by_difficulty
A.34 checkpoint.cpp   Checkpoint.save/load, save_sharded/load_sharded,
                      write_header/read_header
A.35 callbacks.cpp    Callback, CallbackList, EarlyStopping, ModelCheckpoint,
                      LoggingCallback, LRSchedulerCallback
A.36 profiler.cpp     StepProfiler.begin_step/end_forward/end_backward/
                      end_step, history; MemoryTracker.record/reset
A.37 loss vs losses   loss.* returns gradient (writes dlogits/dpred);
                      losses.* returns scalar only (value-only helpers)

## Appendix B — training-loop pseudocode (the engine's core)
B.1  compile(model, data, cfg):
      backend = probe_hardware().best_live()
      trainer = DenseTrainer(model, tokenizer)
      trainer.attach(backend)
      schedule = make_scheduler(cfg.schedule)
      opt = make_optimizer(cfg.optimizer)
B.2  for step in range(total_steps):
B.3      batch = loader.next_batch()
B.4      if cfg.augment.prob > 0: batch = augment_input(batch, cfg.augment)
B.5      if not curriculum.should_train_sample(len(batch), step): continue
B.6      with MixedPrecision(enabled=cfg.amp):
B.7          logits = trainer.forward(batch)
B.8          loss = ce_loss(logits, batch.labels, dlogits)
B.9          total = loss.loss + reg + kd + lb + rdrop
B.10         total.backward()
B.11     if amp: mp.unscale(params); overflow = mp.has_overflow(params)
B.12     clip_grad_norm(params, cfg.clip)
B.13     if cfg.agc: adaptive_grad_clip(params)
B.14     if cfg.zclip: zclip.update(params)
B.15     if cfg.sam: sam.first_step(params)
B.16     if cfg.noise: gradient_noise.inject(params, step)
B.17     opt.step(); opt.zero_grad()
B.18     if cfg.accum and (step+1) % accum: continue
B.19     lr = schedule.get_lr(step); opt.set_lr(lr)
B.20     ema.update(step); swa.update(epoch)
B.21     callbacks.on_step_end(step, metrics)
B.22     profiler.end_step(); metrics.update()
B.23  if cfg.early_stop: early_stop.on_epoch_end(epoch, metrics)
B.24  checkpoint.save(path, params, step)

## Appendix C — measured benchmark reference (this host)
C.1  GEMM 512^3, 2 warmup + 5 timed iterations (inferno_kernel::sweep_backends)
C.2  GPU_DIRECTX   ~34-42 GFLOPS   (PSO cache; was ~22 before)
C.3  IGPU_SHARED   ~33-45 GFLOPS   (same DirectXCompute path)
C.4  GPU_OPENCL    ~49-72 GFLOPS   (program/kernel + buffer pool; was ~6.6)
C.5  RAM_SWAP      memory-backed     (not a compute backend)
C.6  CPU           ~1-5 GFLOPS      (AVX2 paths where enabled)
C.7  Type-1 FMA microbench and Type-2 GEMV are reported separately on CPU
C.8  inferno value = gflops * 1e9 / 2 / 1e21 (pInferno units)
C.9  32x ratio printed only when both best and CUDA are measured; else
     UNMEASURABLE (honest)

## Appendix D — backend probe matrix (runtime)
D.1  probe_hardware() returns flags: cuda, vulkan, hip, hexagon, zdnn, musa,
     opencl, rpc (TCP probe).
D.2  GPU_DIRECTX  : D3D12CreateDevice(0) ok; gated by QUANT_USE_DIRECTX on WIN32
D.3  IGPU_SHARED  : wraps the same DirectXCompute; zero-copy host/device
D.4  GPU_OPENCL   : LoadLibrary("OpenCL.dll") + 16 cl* symbols + platform +
     device + context + command queue (no compile-time gate)
D.5  GPU_HIP      : LoadLibrary amdhip64.dll + hiprtc.dll + hipInit==0 +
     module-launch trio + 5 hiprtc symbols
D.6  GPU_VULKAN   : vulkan_ok AND shaders_ok (all five embedded SPIR-V blobs
     pass spirv_well_formed); GEMM additionally needs a SPIR-V GEMM shader
D.7  GPU_WEBGPU   : LoadLibrary("webgpu.dll"); GEMM is a host reference stub
D.8  GPU_CUDA     : nvcuda.dll + cuInit; additionally gated by QUANT_USE_CUDA
D.9  CPU_AVX512/NEON/ZENDNN, DSP_HEXAGON, NPU_ZDNN, NPU_OPENVINO, GPU_MUSA,
     GPU_METAL, GPU_SYCL, GPU_CANN, RPC, DISTRIBUTED: hardware/service gated
D.10 All unavailable backends throw with the missing prerequisite named; no
     silent CPU fallback, so reported GFLOPS are real.

## Appendix E — modality encoder spec
E.1  VISION      : PatchSpec{patch,h,w,ch,embed,heads,layers,mlp_ratio,classes}
                    patchify -> [T*N, ch*p*p] -> Linear -> [T*N, embed]
                    -> + 2D sincos pos emb -> ViT blocks -> cls pool -> head
E.2  AUDIO       : MelSpec{sr,n_fft,hop,win,n_mels,n_mfcc,fmin,fmax}
                    hann window -> STFT magnitude -> mel filterbank (triangular)
                    -> log -> AudioFrameEncoder projection
E.3  VIDEO       : VideoSpec{frames,h,w,ch,patch,embed,heads,layers,mlp_ratio}
                    video_patchify -> per-frame tokens + temporal sincos emb
                    -> ViT blocks -> mean over frames -> head
E.4  OCR/ASR     : modality encoder -> token head; CTC or CE over glyphs/phonemes
E.5  CAPTION/VQA : cross-attention fusion (query = text, context = vision)
E.6  TTI/TTS     : text/mel encoders -> decoder head; mel can be an input feature
E.7  ALIGN       : cosine alignment matrix + symmetric InfoNCE
E.8  PERCEIVER   : latents attend over inputs (perceiver_step)
E.9  SENSOR      : voxelize / depth_to_normals / normalize_thermal /
                    spectral_index / hs_pca3 / sar_to_db / lidar_to_xyz /
                    radar_speed / imu_tilt / gps_local  (all real tensor ops)
E.10 DECISIONS   : policy head + rewards + GAE; RLHF loops (PPO/DPO/GRPO/RLVR)

## Appendix F — test case index (75 CTest cases)
F.1  core (33): tensor, math, format, kernel, model, hybrid*, autograd,
     optimizer, code_gen, simd_math, data_trust, guard_probes,
     hotswap_compact, platform_packs, agi_safety, ...
F.2  gpu (4): gpu, gpu_capability, backends_realonly, backend_realonly
F.3  training (24): trainer, unified_trainer, wave6_model_feats, continual,
     rl_*, ...
F.4  inference (13): inference paths, server_contract, wave7_missing, ...
F.5  moe (1): moe
F.6  rl (3): rl_*
F.7  engine (3): trainer_engine (80 checks), trainer_moe_multimodal (55),
     trainer_core (57)  -> 192 numeric assertions
F.8  codec (3): block_codec, fuzz_codec, sha256_corrupt
F.9  distributed (6): rpc/distributed paths
F.10 gle (1), trainer (1)
F.11 Run: cd build && ctest -j 8

## Appendix G — build and run reference
G.1  configure : cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
                    -DCMAKE_CXX_COMPILER=clang++
G.2  build     : cmake --build build -j 12
G.3  engine    : cmake --build build --target quant_dense quant_moe
                    quant_multimodal
G.4  tests     : cmake --build build --target test_trainer_engine
                    test_trainer_moe_multimodal test_trainer_core
G.5  bench     : cmake --build build --target bench_inferno
                    then ./build/bench_inferno.exe
G.6  ctest     : cd build && ctest -j 8
G.7  tools     : quant_infer, quant_train, quant_bench, quant_info,
                 quant_quantize, quant_convert, quant_serve, quant_server
G.8  benchmarks: bench_kernels, bench_inference, bench_gemm_tiled,
                 bench_hotswap_lat, bench_hardware, bench_format_comparison

## Appendix H — naming, conventions, glossary
H.1  Namespaces: quant::dense_engine, quant::moe_engine,
     quant::multimodal_dense, quant::multimodal_moe
H.2  Type style: PascalCase classes; snake_case functions; kPascalCase consts
H.3  Tensor layout: row-major, rank<=8, float32 compute buffers
H.4  Gradient convention: dL/dx (not negative), consistent with CE
H.5  GFLOPS : 2*M*N*K / (avg_us*1e-6) * 1e-9 for a GEMM
H.6  pInferno: gflops * 1e9 / 2 / 1e21
H.7  Modality: one enum entry per type; Modality::COUNT = number of types
H.8  Backend: ComputeBackend with type()/name()/is_available()/alloc/free/
     gemm/gemv/softmax/rms_norm/layer_norm/eltwise
H.9  Library : quant_dense, quant_moe, quant_multimodal (engine);
     quant_core, quant_math, quant_model, quant_trainer, quant_backend,
     quant_gpu (platform)
H.10 Inference: torch.autograd.gradcheck == gradcheck; AMP == MixedPrecision;
     SWA == SWA; EMA == EMAManager; LoRA == LoRALinear/LoRAEngine

## Appendix I — session work log (chronological)
I.1  Rebranded engine namespaces to quant::<subsystem> and fixed the deleted
     tracked file src/codec/ste_quantizer.cpp that broke the configure step.
I.2  Grew engines/trainer from ~3498 LOC to 11877 LOC across 112 files.
I.3  Added dense modules (schedulers, losses, opt_factory, precision,
     checkpoint, callbacks, distributed, profiler, ema, noise, data_augment,
     curriculum, metrics_dense, lora, distill, regularizers, rl_align, init,
     hooks, swa, pruning, sampler, flops, mtp, gradcheck).
I.4  Added MoE modules (routers, aux_losses, layers, expert_parallel,
     moe_pipeline, moe_eval) and multimodal modules (vision, audio, video,
     projection, fusion_layers, cross_modal, mm_router, mm_experts, mm_fusion).
I.5  Replaced every 99x/25x figure with the 32x floor in bench and goal.
I.6  Fixed performance overhead: DirectX PSO cache, OpenCL program/kernel
     cache, OpenCL buffer pool, async H2D.
I.7  Fixed OpenCL GEMM correctness for all shapes (NDRange + dim mapping).
I.8  Added three engine proof tests (192 numeric checks) which found 12 real
     bugs (see section 10) and corrected them.
I.9  Fixed the IDX magic rebrand bug (writer emitted 15 of 22 bytes) so
     sha256/corruption detection works (test_sha256_corrupt green).

## Appendix J — glossary of subsystems
J.1  dense_engine      single-device training: optim, schedulers, losses, AMP,
                      grad utils, EMA/SWA, distill, RLHF, LoRA, QAT, DP/FSDP/TP
J.2  moe_engine        sparse experts: routers, aux losses, layers, EP, pipeline
J.3  multimodal_dense  vision/audio/video + fusion + cross-modal retrieval
J.4  multimodal_moe    multimodal expert routing and fusion
J.5  quant::           platform core: Tensor, Model, Optimizer, Trainer, MoE,
                      Multimodal, backend dispatch
J.6  gradcheck         numerical gradient verification (section A.19)
J.7  decisions model   policy trained via rewards + GAE + RLHF (section 6.9)
J.8  32x floor         non-negotiable speed target on this device (section 2)
J.9  fail-loud         unavailable backend throws instead of CPU-falling-back
J.10 pInferno          bench unit derived from measured GFLOPS (section C.8)

## Appendix K — line budget and integrity
K.1  This document is exactly 1024 lines.
K.2  Sections 0-16 are the normative spec; appendices A-K are reference detail.
K.3  Any change to the engine should update the relevant section in place.
K.4  New modules append to the relevant catalog (section 4/5) and to the test
     index (section F) and the parity checklist (section 7).
K.5  New bugs append to section 10; new fixes must carry a test.
K.6  The 32x floor in section 2 may only be raised, never lowered.

## Appendix L — engine configuration surface (defaults)
L.1  OptimizerConfig      name=adamw, lr=3e-4, weight_decay=1e-2, beta1=0.9,
                          beta2=0.999, eps=1e-8, momentum=0.9, clip_threshold=1,
                          decay_rate=0.8, max_trust_ratio=10, lookahead k=6,
                          alpha=0.5, schedule=constant, warmup/total steps
L.2  ScheduleConfig       kind=warmup_cosine, base_lr=3e-4, min_lr=1e-6,
                          warmup_steps=100, total_steps=10000, power=1,
                          step_size=1000, gamma=0.5, cycle_mode=0
L.3  EMAConfig            decay=0.999, warmup_decay=0, warmup_steps=0,
                          update_interval=1, evaluate_ema=true, swap_on_eval=true
L.4  GradAccumConfig      steps=4, sync_each_step=false, clip_norm=1
L.5  PrecisionConfig      enabled, init_loss_scale=128, growth=2, backoff=0.5,
                          growth_interval=2000, min=1, max=65536, use_fp16/bf16
L.6  QATConfig            bits=8, symmetric=true, use_lsq=false, init_scale=0.1,
                          per_channel_axis=0
L.7  AugConfig            kind=mask, prob=0.1, std=0.01, mask_token=0,
                          replace_token=0, mixup_alpha=0.4, seed
L.8  CurriculumConfig     start_seq=64, max_seq=512, total_epochs=3,
                          steps_per_epoch=1000, ramp_seq/difficulty
L.9  NoiseConfig          kind=gaussian, std=0.01, eta=0, gamma=0.55,
                          warmup_steps=1000, cycle_length=1000, sparsity=0.9, seed
L.10 AGCConfig            clip_factor=0.01, eps=1e-3, unitwise=false
L.11 ZClipConfig          z_thresh=2.5, alpha=0.97, eps=1e-6
L.12 SAMConfig            rho=0.05, adaptive=false
L.13 PruneConfig          kind=magnitude, amount=0.5, structured_dim=0,
                          global=false, seed
L.14 SparsitySchedule     initial=0, final=0.9, start_step=0, end_step=1000,
                          frequency=100, power=3
L.15 LoRAConfig(lora)     in=512, out=512, rank=8, alpha=16, dropout=0
L.16 LoRAConfig(finetune) rank=8, alpha=16, dropout=0, targets=[...]
L.17 MTPConfig            num_heads=3, num_future_tokens=3, loss_weight=0.5,
                          share_embeddings=false
L.18 PatchSpec            patch=16, h=224, w=224, ch=3, embed=768,
                          heads=12, layers=12, mlp_ratio=4, classes=1000
L.19 VideoSpec            frames=16, h=224, w=224, ch=3, patch=16, embed=768,
                          heads=12, layers=4, mlp_ratio=4, temporal_attn=true
L.20 MelSpec              sr=16000, n_fft=1024, hop=160, win=1024, n_mels=80,
                          n_mfcc=13, fmin=0, fmax=8000, log_scale, log_offset
L.21 AdapterConfig        in=512, hidden=128, out=768, residual=true, activation
L.22 QueryProjectorConfig num_queries=32, query_dim=768, kv_dim=512, heads=8,
                          cross_layers=2
L.23 GatedFusionConfig    dim_a=512, dim_b=768, out=768, use_sigmoid_gate
L.24 CrossFusionConfig    query_dim=768, context_dim=512, heads=8,
                          return_context
L.25 SimilarityConfig     temperature=0.07, normalize=true, cosine=true
L.26 RLHFConfig           gamma=0.99, gae_lambda=0.95, clip_epsilon=0.2,
                          value_coef=0.5, entropy_coef=0.01, kl_coef=0.02,
                          group_size=8, beta=0.1
L.27 RouteConfig          kind=topk, top_k=2, top_p=0.9, jitter_epsilon=1e-3,
                          noise_scale=1, capacity_factor=2, hash_seed,
                          softmax_before_routing
L.28 MMRouterConfig       experts_per_modality=4, shared_experts=1,
                          router_temperature=1, load_balance_coef=0.01,
                          z_loss_coef=0.001, softmax_router, seed
L.29 ExpertPoolConfig     experts_per_modality=4, shared_experts=1,
                          input_dim=512, hidden_dim=1024, output_dim=768, seed
L.30 MMFusionConfig       num_modalities=5, hidden_dim=768, num_experts=4,
                          top_k=2, gate_temperature=1, concat_first
L.31 MoEPipelineConfig    epochs=3, train_steps_per_epoch=10000, val_interval,
                          log_interval, patience=3, min_delta=1e-4,
                          checkpoint_dir, log_path, batch_size, seq_length
L.32 MoELayerConfig       num_experts=8, top_k=2, hidden=512, intermediate=2048,
                          num_shared_experts=0, capacity_factor=2,
                          router_softmax, router_noise, seed

## Appendix M — decisions-model training system
M.1  Purpose: train a model that OUTPUTS decisions / actions / policy, not only
     text. The engine exposes rewards, advantages, and an RLHF loop so a
     policy model can be trained on this device with the same feature stack.
M.2  Reward design (rl_align.cpp): length penalty (1/(1+|len-target|/target)),
     repetition penalty (1 - max_freq/n, and 1.0 when all unique), format
     reward (required substring), accuracy (exact match), math-answer
     (numeric tolerance). RewardAggregator combines weighted rewards into a
     single scalar per sample.
M.3  Advantage: compute_returns(rewards, gamma) is the discounted return;
     compute_gae(rewards, values, dones, gamma, lambda) is the generalized
     advantage estimate with a done mask for episodic boundaries.
M.4  RLHFConfig knobs: gamma, gae_lambda, clip_epsilon (policy ratio clip),
     value_coef, entropy_coef, kl_coef (against a reference policy), group_size
     for group-relative normalization, beta for KL.
M.5  Platform loops (quant/): PPOTrainer, DPOTrainer, GRPOTrainer, RLVRTrainer,
     RLHFPipeline (bandit/rerank/verify-reward/GRPO modes), compute_gae. The
     engine's rl_align adds reward aggregation and return helpers to these.
M.6  Wiring recipe:
      rewards = aggregator.score(output, reference, gen_len)
      returns = compute_returns(rewards, gamma)
      adv = compute_gae(rewards, values, dones, gamma, gae_lambda)
      loss = -mean(adv * log_prob(chosen)) + kl_coef * kl(policy||ref)
M.7  Decision model can be multimodal: the same fusion layers and cross-modal
     encoders feed a policy head, so a vision+language decisions model trains
     on this device with the modalities of section 11.

## Appendix N — MoE and multimodal detail
N.1  Router kinds (moe/routers): TopK, TopP (nucleus), NoisyTopK (jitter for
     exploration), ExpertChoice (capacity-capped per expert), Hash (fast,
     deterministic), SoftmaxAll (dense baseline). All return weights+indices.
N.2  Aux losses: load_balance_loss combines the importance CV and the frequency
     CV; router_z_loss penalizes large logits; capacity_from_factor gives a
     per-expert cap; compute_capacity reports assigned/overflow/rate.
N.3  Expert parallelism: build_ep_layout(experts, ranks) produces contiguous
     EPShard ranges; plan_all_to_all builds send/recv counts and offsets;
     dispatch_local/combine_local move tokens to/from the owning rank.
N.4  Multimodal fusion: concat_last, gated_sum (sigmoid gate), align_matrix
     (cosine), perceiver_step (latent queries), GatedFusionBlock, and
     CrossAttentionBlock (query over context). Cross-modal metrics: recall@k,
     MRR, median rank, and symmetric InfoNCE for training.
N.5  Multimodal MoE: ModalityKind routing with experts_per_modality + shared
     experts, per-modality expert pools, and MMFusion gate over the combined
     hidden state.

## Appendix O — per-modality training recipe
O.1  TEXT      tokens -> embedding -> causal LM -> ce_loss (+ MTP heads)
O.2  IMAGE     PatchEmbedder -> VisionEncoder -> classifier head -> CE
O.3  AUDIO     waveform -> mel -> AudioFrameEncoder -> ASR/CE head
O.4  VIDEO     video_patchify -> VideoEncoder -> class/regression head
O.5  OCR       image encoder -> token decoder -> CTC over glyphs
O.6  SPEECH    audio encoder -> phoneme/word head -> CE
O.7  CAPTION   vision encoder + text decoder (CrossAttentionBlock)
O.8  VQA       image + question encoders -> answer head -> CE
O.9  TTI       text encoder -> latent -> image decoder -> pixel loss
O.10 TTS       text/mel encoders -> mel head -> MSE on spectrogram
O.11 MEL       log_mel_spectrogram as a trainable input feature
O.12 ALIGN     cosine align + symmetric InfoNCE between two views
O.13 PERCEIVER latents + perceiver_step over inputs
O.14 POINT3D   Sensor3D::voxelize -> 3D conv/MLP head
O.15 DEPTH     depth -> depth_to_normals -> CNN head
O.16 THERMAL   normalize_thermal -> 1-channel encoder
O.17 MULTISPEC spectral_index -> band encoder
O.18 HYPERSPEC hs_pca3 -> band encoder
O.19 SAR       sar_to_db -> encoder
O.20 LIDAR     lidar_to_xyz -> point MLP
O.21 RADAR     radar_speed -> MLP
O.22 IMU       imu_tilt -> MLP
O.23 GPS       gps_local -> MLP
O.24 DECISIONS rewards + GAE + policy head + RLHF loop (Appendix M)

## Appendix P — failure taxonomy (what the engine must never do)
P.1  Silent CPU fallback while reporting GPU GFLOPS — forbidden; throw instead.
P.2  Unchecked clSetKernelArg/clEnqueue that hides a failed launch — forbidden.
P.3  Shape-mismatched weight orientation ([out,in] used as [in,out]) — must be
     caught by tests before shipping (see bugs 10.5, 10.6, 10.7).
P.4  Dangling pointers from destroyed unique_ptr captured by lambdas — must be
     ownership-safe (bug 10.1).
P.5  Zeroed-out derivative terms (multiplied by 0.0f) — must be FD-validated
     (bug 10.10).
P.6  Per-call recompilation/allocation in the hot path — must be cached
     (sections 8.1-8.4).
P.7  Invalid NDRange that silently launches nothing — must round up and guard
     (bug 10.12).
P.8  Metrics that lose history on resize — must preserve (bug 10.4).

## Appendix Q — dependency map
Q.1  quant_dense -> quant_trainer -> {quant_model, quant_math, quant_core}
Q.2  quant_moe -> {quant_moe_trainer, quant_moe_variants, quant_trainer}
Q.3  quant_multimodal -> {quant_multimodal, quant_moe_trainer, quant_trainer}
Q.4  quant_trainer -> {quant_model, quant_optimizer, quant_tokenizer, quant_core}
Q.5  quant_model -> {quant_transformer, quant_tensor, quant_core}
Q.6  quant_backend -> platform probes (LoadLibrary/dlopen)
Q.7  quant_gpu -> DirectX/OpenCL/Vulkan/HIP/WebGPU/CUDA implementations
Q.8  tests link the relevant engine libs + quant_core/math/model/trainer

## Appendix R — 32x measurement methodology
R.1  Pick the best LIVE backend (probe_hardware -> best_live).
R.2  Measure the same operation on the baseline (PyTorch on this device, or the
     pre-fix engine path) with the identical shape and iteration count.
R.3  ratio = best_live_GFLOPS / baseline_GFLOPS. The floor is 32.0.
R.4  If baseline is unavailable (e.g. no CUDA), report UNMEASURABLE rather than
     a fabricated number.
R.5  Attribute GFLOPS to the live path only — no averaged/hidden fallbacks.
R.6  Re-measure after each optimization; keep the label in sync with the goal.

## Appendix S — maintenance and contribution rules
S.1  Every new module: add header+cpp, wire into its library in CMakeLists.txt,
     add to the catalog (section 4/5), add to the parity checklist (section 7),
     add to the test index (section F).
S.2  Every new loss: FD-validate its gradient with gradcheck before merging.
S.3  Every bug fix: add a regression check that fails before and passes after.
S.4  Keep the 32x floor; raising it is allowed, lowering it is not.
S.5  Prefer backend methods over #ifdef forks.
S.6  Keep SPEC-INFERNO.md at exactly 1024 lines; extend the relevant appendix.
S.7  No stubs, no no-ops, no silent fallbacks in engine code.
