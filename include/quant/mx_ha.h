#pragma once
// MX-HA — Hybrid Edge-Seeking Adaptive Allocator (D-43, T-KS4).
//
// Replaces the broken 2-iteration-LS MX tier allocator (D-13 root cause;
// D-35 Gate-Lift). 4-stage, parity-gated pipeline:
//
//   Stage 1  activation-aware saliency (calibration, AWQ lineage; weight-only
//            fallback) + greedy budget-fill.
//   Stage 2  DP refinement — refine-until-no-gain on high-saliency regions,
//            measured quality is the yardstick, compute-capped.
//   Stage 3  learned router / EAIN hook (Grill stack). Default = identity
//            no-op; a router may re-rank but MUST NOT break the byte budget.
//   Stage 4  EXACT byte-budget enforcement (D-38 G-5; D-43: "exact byte
//            budget writer-enforced"). No drift; no 3.78125 class.
//
// Per-256w-block budget = target_bpw * 32 bytes for a full 256-weight block
// (block_claimed_bytes(fmt,256)). This allocator enforces an EXACT total byte
// budget (sum over blocks, adaptive distribution); per-256w EXACTNESS of a mixed
// TARGET is block_claimed_bytes(target,256)==bpw*32 (mx_exact_per_256w),
// writer-enforced separately in block_codec. Honest exact_budget flag.
//
// Menus are versioned + frozen per spec; region maps are self-describing;
// allocator evolution is wire-compatible (old files stay valid; re-encode
// optional). Every stage upgrade passes parity benches (D-13).
//
// MX full grid (D-38): targets per base {3,4,6,8,12,16,24} x plain/GRP, tiers
// {_0,K_L,K_M,K_H}, + Q_MX_1_K_H (D-40). This allocator chooses MEMBER
// formats inside a mixed target; member formats are always codec-available.
//
// NOT Inferno.

#include "quant/types.h"
#include <cstdint>
#include <string>
#include <vector>

namespace quant {

struct MxHaOptions {
    int block = 256;                 // per-block weights; budget unit = 256w
    float target_bpw = 4.0f;         // target mixed BPW
    const float* activations = nullptr;  // calibration activations (AWQ); null => weight-only
    int max_refine_passes = 4;       // Stage-2 compute cap (refine-until-no-gain)
    bool router_enabled = false;     // Stage-3 hook; default no-op
    std::string menu_version = "mx-ha-v1";  // versioned + frozen menu tag
};

struct MxHaBlock {
    int64_t start = 0;
    int len = 0;
    Format member = Format::Q_1;
    float saliency = 0.0f;
    int64_t bytes = 0;    // actual canonical stored bytes for this block
    float loss = 0.0f;    // measured MSE on this block for chosen member
};

struct MxHaPlan {
    std::vector<MxHaBlock> blocks;
    int64_t per_block_budget = 0;  // target_bpw * block / 8 (exact for full blocks)
    int64_t budget_bytes = 0;      // exact total budget
    int64_t bytes_used = 0;        // total canonical bytes emitted
    bool exact_budget = false;     // bytes_used == budget_bytes AND per-block ok
    double total_loss = 0.0;       // sum of measured per-block loss
    std::string menu_version;
    // Stage accounting (honest; for parity benches + telemetry).
    int stage1_greedy_moves = 0;
    int stage2_refine_moves = 0;
    int stage3_router_moves = 0;
    int stage4_budget_adjustments = 0;
};

// Codec-available member menu (format_codec_available + not locked-codecless),
// sorted by ascending wire BPW. MX full-grid TARGETS are NOT members.
std::vector<Format> default_mx_ha_menu();

// Per-256w exactness (D-38 G-5): block_claimed_bytes(fmt,256)==round(bpw*32).
// True for the MX full grid + Q_MX_1_K_H; verified, not assumed.
bool mx_exact_per_256w(Format fmt);

// 4-stage allocator. `data` = n weights; `n`>0. `menu` = member formats
// (codec-available); empty => default_mx_ha_menu().
MxHaPlan mx_ha_allocate(const float* data, int64_t n,
                        const std::vector<Format>& menu,
                        const MxHaOptions& opt);

// Stage-3 learned-router hook. Default identity. A router re-ranks blocks
// (e.g. by saliency) but the caller re-enforces the byte budget afterwards.
// `perm` maps output order -> input order; must be a permutation of [0,n).
using MxHaRouter = void (*)(std::vector<int>& perm,
                            const std::vector<float>& saliency,
                            void* user);
void mx_ha_set_router(MxHaRouter fn, void* user);   // global hook; nullptr => identity
void mx_ha_clear_router();

} // namespace quant

