/*
 * Ported from tools/mtmd/mtmd-internal.h @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#pragma once

#include "quant/fusion_mtmd.h"

#include <string>
#include <vector>

// !!! Internal header, to be used by fusion_mtmd and its unit tests only !!!

#define FUSION_MTMD_INTERNAL_HEADER

// bitmap is null for text parts
struct fusion_mtmd_internal_part {
    std::string text;
    const fusion_mtmd_bitmap * bitmap;
    // only used for text parts
    bool parse_special = false;
};

// [QWEN_VIDEO] merged parts are erased from `parts`, so one group always maps to one part
std::vector<std::vector<const fusion_mtmd_bitmap *>> fusion_mtmd_group_mergeable_bitmaps(std::vector<fusion_mtmd_internal_part> & parts, int n_merge);

struct fusion_mtmd_image_preprocessor;

// fusion_mtmd_get_video_config() for a given template, without a context
fusion_mtmd_video_config fusion_mtmd_video_config_init(fusion_mtmd_video_template tmpl, const fusion_mtmd_image_preprocessor * preproc,
                                         int32_t src_width, int32_t src_height,
                                         int32_t src_n_frames, float src_fps);
