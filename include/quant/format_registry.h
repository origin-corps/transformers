#pragma once

#include "quant/types.h"
#include <string>
#include <vector>

namespace quant {

enum class RegFormat : uint32_t {
    Q_1 = 0,
    Q_2,
    Q_3,
    Q_4,
    Q_6,
    Q_8,
    Q_12,
    Q_16,
    Q_24,
    Q_32,
    Q_G_1,
    Q_G_2,
    Q_G_3,
    Q_G_4,
    Q_G_6,
    Q_G_8,
    Q_G_12,
    Q_G_16,
    Q_G_24,
    Q_MX_3_K_M,
    Q_MX_4_K_M,
    Q_MX_6_K_M,
    Q_MX_8_K_M,
    Q_MX_12_K_M,
    Q_MX_16_K_M,
    Q_MX_24_K_M,
    Q_G_MX_3_K_M,
    Q_G_MX_4_K_M,
    Q_G_MX_6_K_M,
    Q_G_MX_8_K_M,
    Q_G_MX_12_K_M,
    Q_G_MX_16_K_M,
    Q_G_MX_24_K_M,
    // ---- K-shift wave (D-34..D-41, T-KS1/T-KS2): registered new K-shift ids.
    // All new K-shift ids are D-35 LOCKED at registration: known + mapped,
    // writer-refused, SKIPPED by find_closest_single until T-KS3 codec + T-KS4
    // benches land (LOCKED -> GATED -> LIVE). Registration != eligibility.
    // format_is_quarantined (D-13, exactly the 14 MX ids 91-104) is a SEPARATE
    // axis and is NOT widened by these registrations.
    Q_1_K_H, Q_2_K_H, Q_3_K_H, Q_4_K_H, Q_6_K_H, Q_8_K_H, Q_12_K_H, Q_16_K_H, Q_24_K_H,
    Q_G_1_K_H, Q_G_2_K_H, Q_G_3_K_H, Q_G_4_K_H, Q_G_6_K_H, Q_G_8_K_H, Q_G_12_K_H, Q_G_16_K_H, Q_G_24_K_H,
    Q_5, Q_5_K_L, Q_5_K_M, Q_5_K_H, Q_G_5, Q_G_5_K_L,                 // D-34 ExoSpanFormats
    Q_MX_1_K_H,                                                       // D-40 1.75 mixed target
    Q_F8_E4M3, Q_F8_E5M2,                                             // D-39 native FP8
    // D-59 completion (2026-12-10): Format ids 175-189. Registration only;
    // LOCKED until the codec wave lands (same lifecycle as other LOCKED ids).
    Q_MX_1_0, Q_MX_1_K_L, Q_MX_1_K_M,
    Q_G_MX_1_0, Q_G_MX_1_K_L, Q_G_MX_1_K_M, Q_G_MX_1_K_H,
    Q_MX_2_0, Q_MX_2_K_L, Q_MX_2_K_M, Q_MX_2_K_H,
    Q_G_MX_2_0, Q_G_MX_2_K_L, Q_G_MX_2_K_M, Q_G_MX_2_K_H,

};

struct FormatDescriptor {
    std::string name;
    RegFormat id;
    float bpw;
    int num_centroids;
    bool lossless;
    bool grouped;
    int num_groups;
    float group_size;
    float est_mse;
    std::string description;
};

struct MixDescriptor {
    std::string name;
    RegFormat id;
    int num_tiers;
    RegFormat tier1_fmt;
    float tier1_ratio;
    RegFormat tier2_fmt;
    float tier2_ratio;
    RegFormat tier3_fmt;
    float tier3_ratio;
    RegFormat tier4_fmt;
    float tier4_ratio;
    float effective_bpw;
    // Phase 13 grouped MXQ ladder (mixgap fix #1). Tier convention:
    //   Q_MX_*  (plain control, adaptive=false): tiers are plain Q* singles
    //             (e.g. Q_MX_3.5 = Q1/Q3/Q8/Q32); effective_bpw = wire BPW.
    //   QG_MX_* (grouped, adaptive=true): tiers are the grouped QG*
    //             counterparts (e.g. QG_MX_3.5 = QG1/QG3/QG8/Q32, Q32 top
    //             tier shared); each tier maps via the existing
    //             regformat_to_format() to its grouped wire Format, so the
    //             allocator encodes with the grouped codec. effective_bpw is
    //             the WIRE BPW from types.h format_bpw (Q_G_MX_3_K_M = 3.50
    //             -> 112 bytes at canonical n=256), never the nominal label.
    // Adaptive mixes (QG_MX): blocks are assigned to member formats by
    // measured reconstruction benefit per byte, under a HARD budget equal to
    // the claimed effective_bpw. Non-adaptive mixes keep the registry ratios.
    bool adaptive = false;
    // D-13: the 14 MX mixes are quarantined — kept and measurable, but never
    // a dominance/quality claim (their tier allocator is below industrial
    // parity by -21..-37 dB). Set once, in the registry builder.
    bool quarantined = false;
};

struct QuantResult {
    FormatDescriptor format;
    // Canonical wire payload: the exact bytes the block codec stores on disk,
    // concatenated per 256-weight wire block (block_codec.h). dequantize()
    // walks block_idx_bytes/block_cb_bytes to slice each block's payload.
    std::vector<uint8_t> indices;
    std::vector<uint8_t> codebook;         // wire codebook channel (Q1 block means)
    std::vector<uint32_t> block_idx_bytes; // per wire block: indices payload bytes
    std::vector<uint32_t> block_cb_bytes;  // per wire block: codebook payload bytes
    // In-memory metadata kept for compatibility (Q32 FP32 copy and any
    // caller-visible scales). NOT stored on disk — the wire payload in
    // indices/codebook is the complete serialized form.
    std::vector<float> codebook_fp32;
    std::vector<float> group_scales;
    std::vector<float> group_zero_points;
    float global_scale;
    int64_t num_elements;
    int block_size;
    bool success;
};

class FormatRegistry {
public:
    // Per-block layout produced by the adaptive mix allocator. Block sizes
    // may differ per block (row-aligned segmentation for narrow 2D tensors);
    // every block's byte claim plus the format table entry is fully
    // self-describing on disk (num_weights is stored per block).
    struct MixBlockPlan {
        std::vector<Format> formats;       // per block, wire formats 0..14
        std::vector<int64_t> block_starts; // flat offset of each block in data
        std::vector<int64_t> block_lens;   // weights per block
    };

    static const std::vector<FormatDescriptor>& get_all_singles();
    static const std::vector<MixDescriptor>& get_all_twi_mixes();
    static const std::vector<MixDescriptor>& get_all_four_mixes();
    // All MX mixes (the 14 D-13 quarantined rows), single source for the
    // quarantine check. Concatenation of the twi + four tables.
    static const std::vector<MixDescriptor>& get_all_mixes();

    static FormatDescriptor get_single_format(float target_bpw);
    static MixDescriptor get_twi_mix(float target_bpw);
    static MixDescriptor get_four_mix(float target_bpw);

    static QuantResult quantize(const float* data, int64_t n, const FormatDescriptor& fmt);
    static QuantResult quantize_block(const float* block, size_t block_size, const FormatDescriptor& fmt);
    static void dequantize(const QuantResult& qr, float* output, int64_t n);
    // Counts every byte required to reconstruct the quantized payload.
    static size_t serialized_size_bytes(const QuantResult& qr);
    static float actual_bpw(const QuantResult& qr);
    static float measure_mse(const float* original, const float* dequantized, int64_t n);

    static float evaluate_format_quality(const float* data, int64_t n, const FormatDescriptor& fmt);
    static float evaluate_format_quality_weighted(const float* data, const float* gradients,
                                                  int64_t n, const FormatDescriptor& fmt,
                                                  float fisher_weight = 0.5f);
    static FormatDescriptor select_best_format(float target_bpw, const float* data, int64_t n);
    static MixDescriptor select_best_mix(float target_bpw, const float* data, int64_t n);
    static std::vector<FormatDescriptor> apply_forced_distribution(
            float target_bpw, int num_formats, const float* data, int64_t n);

    static std::string get_format_table();
    static FormatDescriptor parse_format_name(const std::string& name);

    static float compute_average_bpw(const std::vector<FormatDescriptor>& assignment);

    // Per-block member-format assignment that treats the claimed effective
    // BPW as a HARD byte budget: the returned plan NEVER costs more than
    // ceil(effective_bpw * n / 8) bytes, and spends every byte only where it
    // measurably reduces reconstruction error (benefit per byte spent).
    // `shape` (optional): for rank-2 tensors whose column count is below the
    // block size, blocks are aligned to whole ROWS (one block per row) so
    // scales and tiers follow the matrix's row/column structure; otherwise
    // fixed block_size blocks are used, which are row-aligned whenever the
    // block size divides the column count.
    static MixBlockPlan allocate_mix_blocks(const MixDescriptor& mix,
                                            const float* data, int64_t n,
                                            int block_size,
                                            const std::vector<int64_t>* shape = nullptr);

    static QuantResult quantize_q1(const float* data, int64_t n);
    static QuantResult quantize_q2(const float* data, int64_t n);
    static QuantResult quantize_q4(const float* data, int64_t n);
    static QuantResult quantize_q8(const float* data, int64_t n);
    static QuantResult quantize_q_twi_mix_1_5(const float* data, int64_t n, int block_size);
    static QuantResult quantize_q_sparse(const float* data, int64_t n);

private:
    static FormatDescriptor find_closest_single(float target_bpw);
};

inline RegFormat format_to_regformat(Format f) {
    switch(f) {
        case Format::Q_1: case Format::Q_1_K_L: case Format::Q_1_K_M: case Format::Q_G_1: case Format::Q_G_1_K_L: case Format::Q_G_1_K_M: return RegFormat::Q_1;
        case Format::Q_2: case Format::Q_2_K_L: case Format::Q_2_K_M: case Format::Q_G_2: case Format::Q_G_2_K_L: case Format::Q_G_2_K_M: return RegFormat::Q_2;
        case Format::Q_3: case Format::Q_3_K_L: case Format::Q_3_K_M: case Format::Q_G_3: case Format::Q_G_3_K_L: case Format::Q_G_3_K_M: return RegFormat::Q_3;
        case Format::Q_4: case Format::Q_4_K_L: case Format::Q_4_K_M: case Format::Q_G_4: case Format::Q_G_4_K_L: case Format::Q_G_4_K_M: return RegFormat::Q_4;
        case Format::Q_6: case Format::Q_6_K_L: case Format::Q_6_K_M: case Format::Q_G_6: case Format::Q_G_6_K_L: case Format::Q_G_6_K_M: return RegFormat::Q_6;
        case Format::Q_8: case Format::Q_8_K_L: case Format::Q_8_K_M: case Format::Q_G_8: case Format::Q_G_8_K_L: case Format::Q_G_8_K_M: return RegFormat::Q_8;
        case Format::Q_12: case Format::Q_12_K_L: case Format::Q_12_K_M: case Format::Q_G_12: case Format::Q_G_12_K_L: case Format::Q_G_12_K_M: return RegFormat::Q_12;
        case Format::Q_16: case Format::Q_16_K_L: case Format::Q_16_K_M: case Format::Q_G_16: case Format::Q_G_16_K_L: case Format::Q_G_16_K_M: return RegFormat::Q_16;
        case Format::Q_24: case Format::Q_24_K_L: case Format::Q_24_K_M: case Format::Q_G_24: case Format::Q_G_24_K_L: case Format::Q_G_24_K_M: return RegFormat::Q_24;
        case Format::Q_32: return RegFormat::Q_32;
        // K-shift (T-KS2): registered K-shift ids (LOCKED; registration != eligibility).
        case Format::Q_1_K_H: return RegFormat::Q_1_K_H;
        case Format::Q_2_K_H: return RegFormat::Q_2_K_H;
        case Format::Q_3_K_H: return RegFormat::Q_3_K_H;
        case Format::Q_4_K_H: return RegFormat::Q_4_K_H;
        case Format::Q_6_K_H: return RegFormat::Q_6_K_H;
        case Format::Q_8_K_H: return RegFormat::Q_8_K_H;
        case Format::Q_12_K_H: return RegFormat::Q_12_K_H;
        case Format::Q_16_K_H: return RegFormat::Q_16_K_H;
        case Format::Q_24_K_H: return RegFormat::Q_24_K_H;
        case Format::Q_G_1_K_H: return RegFormat::Q_G_1_K_H;
        case Format::Q_G_2_K_H: return RegFormat::Q_G_2_K_H;
        case Format::Q_G_3_K_H: return RegFormat::Q_G_3_K_H;
        case Format::Q_G_4_K_H: return RegFormat::Q_G_4_K_H;
        case Format::Q_G_6_K_H: return RegFormat::Q_G_6_K_H;
        case Format::Q_G_8_K_H: return RegFormat::Q_G_8_K_H;
        case Format::Q_G_12_K_H: return RegFormat::Q_G_12_K_H;
        case Format::Q_G_16_K_H: return RegFormat::Q_G_16_K_H;
        case Format::Q_G_24_K_H: return RegFormat::Q_G_24_K_H;
        case Format::Q_5: return RegFormat::Q_5;
        case Format::Q_5_K_L: return RegFormat::Q_5_K_L;
        case Format::Q_5_K_M: return RegFormat::Q_5_K_M;
        case Format::Q_5_K_H: return RegFormat::Q_5_K_H;
        case Format::Q_G_5: return RegFormat::Q_G_5;
        case Format::Q_G_5_K_L: return RegFormat::Q_G_5_K_L;
        case Format::Q_MX_1_K_H: return RegFormat::Q_MX_1_K_H;
        case Format::Q_F8_E4M3: return RegFormat::Q_F8_E4M3;
        case Format::Q_F8_E5M2: return RegFormat::Q_F8_E5M2;
        case Format::Q_MX_1_0: return RegFormat::Q_MX_1_0;
        case Format::Q_MX_1_K_L: return RegFormat::Q_MX_1_K_L;
        case Format::Q_MX_1_K_M: return RegFormat::Q_MX_1_K_M;
        case Format::Q_G_MX_1_0: return RegFormat::Q_G_MX_1_0;
        case Format::Q_G_MX_1_K_L: return RegFormat::Q_G_MX_1_K_L;
        case Format::Q_G_MX_1_K_M: return RegFormat::Q_G_MX_1_K_M;
        case Format::Q_G_MX_1_K_H: return RegFormat::Q_G_MX_1_K_H;
        case Format::Q_MX_2_0: return RegFormat::Q_MX_2_0;
        case Format::Q_MX_2_K_L: return RegFormat::Q_MX_2_K_L;
        case Format::Q_MX_2_K_M: return RegFormat::Q_MX_2_K_M;
        case Format::Q_MX_2_K_H: return RegFormat::Q_MX_2_K_H;
        case Format::Q_G_MX_2_0: return RegFormat::Q_G_MX_2_0;
        case Format::Q_G_MX_2_K_L: return RegFormat::Q_G_MX_2_K_L;
        case Format::Q_G_MX_2_K_M: return RegFormat::Q_G_MX_2_K_M;
        case Format::Q_G_MX_2_K_H: return RegFormat::Q_G_MX_2_K_H;
        case Format::Q_MX_3_K_M: case Format::Q_G_MX_3_K_M: return RegFormat::Q_G_MX_3_K_M;
        case Format::Q_MX_4_K_M: case Format::Q_G_MX_4_K_M: return RegFormat::Q_G_MX_4_K_M;
        case Format::Q_MX_6_K_M: case Format::Q_G_MX_6_K_M: return RegFormat::Q_G_MX_6_K_M;
        case Format::Q_MX_8_K_M: case Format::Q_G_MX_8_K_M: return RegFormat::Q_G_MX_8_K_M;
        case Format::Q_MX_12_K_M: case Format::Q_G_MX_12_K_M: return RegFormat::Q_G_MX_12_K_M;
        case Format::Q_MX_16_K_M: case Format::Q_G_MX_16_K_M: return RegFormat::Q_G_MX_16_K_M;
        case Format::Q_MX_24_K_M: case Format::Q_G_MX_24_K_M: return RegFormat::Q_G_MX_24_K_M;
        default: return RegFormat::Q_32;
    }
}
inline Format regformat_to_format(RegFormat rf) {
    switch(rf) {
        case RegFormat::Q_1: return Format::Q_1;
        case RegFormat::Q_2: return Format::Q_2;
        case RegFormat::Q_3: return Format::Q_3;
        case RegFormat::Q_4: return Format::Q_4;
        case RegFormat::Q_6: return Format::Q_6;
        case RegFormat::Q_8: return Format::Q_8;
        case RegFormat::Q_12: return Format::Q_12;
        case RegFormat::Q_16: return Format::Q_16;
        case RegFormat::Q_24: return Format::Q_24;
        case RegFormat::Q_32: return Format::Q_32;
        case RegFormat::Q_G_1: return Format::Q_G_1;
        case RegFormat::Q_G_2: return Format::Q_G_2;
        case RegFormat::Q_G_3: return Format::Q_G_3;
        case RegFormat::Q_G_4: return Format::Q_G_4;
        case RegFormat::Q_G_6: return Format::Q_G_6;
        case RegFormat::Q_G_8: return Format::Q_G_8;
        case RegFormat::Q_G_12: return Format::Q_G_12;
        case RegFormat::Q_G_16: return Format::Q_G_16;
        case RegFormat::Q_G_24: return Format::Q_G_24;
        case RegFormat::Q_MX_3_K_M: return Format::Q_MX_3_K_M;
        case RegFormat::Q_MX_4_K_M: return Format::Q_MX_4_K_M;
        case RegFormat::Q_MX_6_K_M: return Format::Q_MX_6_K_M;
        case RegFormat::Q_MX_8_K_M: return Format::Q_MX_8_K_M;
        case RegFormat::Q_MX_12_K_M: return Format::Q_MX_12_K_M;
        case RegFormat::Q_MX_16_K_M: return Format::Q_MX_16_K_M;
        case RegFormat::Q_MX_24_K_M: return Format::Q_MX_24_K_M;
        case RegFormat::Q_G_MX_3_K_M: return Format::Q_G_MX_3_K_M;
        case RegFormat::Q_G_MX_4_K_M: return Format::Q_G_MX_4_K_M;
        case RegFormat::Q_G_MX_6_K_M: return Format::Q_G_MX_6_K_M;
        case RegFormat::Q_G_MX_8_K_M: return Format::Q_G_MX_8_K_M;
        case RegFormat::Q_G_MX_12_K_M: return Format::Q_G_MX_12_K_M;
        case RegFormat::Q_G_MX_16_K_M: return Format::Q_G_MX_16_K_M;
        case RegFormat::Q_G_MX_24_K_M: return Format::Q_G_MX_24_K_M;
        case RegFormat::Q_1_K_H: return Format::Q_1_K_H;
        case RegFormat::Q_2_K_H: return Format::Q_2_K_H;
        case RegFormat::Q_3_K_H: return Format::Q_3_K_H;
        case RegFormat::Q_4_K_H: return Format::Q_4_K_H;
        case RegFormat::Q_6_K_H: return Format::Q_6_K_H;
        case RegFormat::Q_8_K_H: return Format::Q_8_K_H;
        case RegFormat::Q_12_K_H: return Format::Q_12_K_H;
        case RegFormat::Q_16_K_H: return Format::Q_16_K_H;
        case RegFormat::Q_24_K_H: return Format::Q_24_K_H;
        case RegFormat::Q_G_1_K_H: return Format::Q_G_1_K_H;
        case RegFormat::Q_G_2_K_H: return Format::Q_G_2_K_H;
        case RegFormat::Q_G_3_K_H: return Format::Q_G_3_K_H;
        case RegFormat::Q_G_4_K_H: return Format::Q_G_4_K_H;
        case RegFormat::Q_G_6_K_H: return Format::Q_G_6_K_H;
        case RegFormat::Q_G_8_K_H: return Format::Q_G_8_K_H;
        case RegFormat::Q_G_12_K_H: return Format::Q_G_12_K_H;
        case RegFormat::Q_G_16_K_H: return Format::Q_G_16_K_H;
        case RegFormat::Q_G_24_K_H: return Format::Q_G_24_K_H;
        case RegFormat::Q_5: return Format::Q_5;
        case RegFormat::Q_5_K_L: return Format::Q_5_K_L;
        case RegFormat::Q_5_K_M: return Format::Q_5_K_M;
        case RegFormat::Q_5_K_H: return Format::Q_5_K_H;
        case RegFormat::Q_G_5: return Format::Q_G_5;
        case RegFormat::Q_G_5_K_L: return Format::Q_G_5_K_L;
        case RegFormat::Q_MX_1_K_H: return Format::Q_MX_1_K_H;
        case RegFormat::Q_F8_E4M3: return Format::Q_F8_E4M3;
        case RegFormat::Q_F8_E5M2: return Format::Q_F8_E5M2;
        case RegFormat::Q_MX_1_0: return Format::Q_MX_1_0;
        case RegFormat::Q_MX_1_K_L: return Format::Q_MX_1_K_L;
        case RegFormat::Q_MX_1_K_M: return Format::Q_MX_1_K_M;
        case RegFormat::Q_G_MX_1_0: return Format::Q_G_MX_1_0;
        case RegFormat::Q_G_MX_1_K_L: return Format::Q_G_MX_1_K_L;
        case RegFormat::Q_G_MX_1_K_M: return Format::Q_G_MX_1_K_M;
        case RegFormat::Q_G_MX_1_K_H: return Format::Q_G_MX_1_K_H;
        case RegFormat::Q_MX_2_0: return Format::Q_MX_2_0;
        case RegFormat::Q_MX_2_K_L: return Format::Q_MX_2_K_L;
        case RegFormat::Q_MX_2_K_M: return Format::Q_MX_2_K_M;
        case RegFormat::Q_MX_2_K_H: return Format::Q_MX_2_K_H;
        case RegFormat::Q_G_MX_2_0: return Format::Q_G_MX_2_0;
        case RegFormat::Q_G_MX_2_K_L: return Format::Q_G_MX_2_K_L;
        case RegFormat::Q_G_MX_2_K_M: return Format::Q_G_MX_2_K_M;
        case RegFormat::Q_G_MX_2_K_H: return Format::Q_G_MX_2_K_H;
        default: return Format::Q_32;
    }
}


} // namespace quant
