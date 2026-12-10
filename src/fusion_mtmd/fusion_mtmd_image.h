/*
 * Ported from tools/mtmd/mtmd-image.h @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#pragma once

#include "quant_tensor.h"
#include "fusion_mtmd_model.h"

#include <vector>
#include <string>

#define FUSION_MTMD_INTERNAL_HEADER

struct fusion_mtmd_image_preproc_out {
    std::vector<fusion_mtmd_image_f32> entries;
    // grid size is required for llava-uhd style models

    fusion_mtmd_image_f32 overview; // overview image (downscaled image)
    int grid_x = 0;
    int grid_y = 0;

    void append(const fusion_mtmd_hparams & hparams, const fusion_mtmd_image_u8 & img, bool normalized = true);
    void append(const fusion_mtmd_hparams & hparams, const std::vector<fusion_mtmd_image_u8> & imgs, bool normalized = true);
    void append(const fusion_mtmd_hparams & hparams, fusion_mtmd_image_f32 & img, bool normalized = true);

    void append_overview(const fusion_mtmd_hparams & hparams, const fusion_mtmd_image_u8 & img, bool normalized = true);
    bool has_overview() const {
        return overview.nx() > 0 || overview.ny() > 0;
    }
};

// base class, models must inherit from this class
struct fusion_mtmd_image_preprocessor {
    const fusion_mtmd_hparams & hparams;

    fusion_mtmd_image_preprocessor(const fusion_mtmd_model * model): hparams(model->hparams) {}
    fusion_mtmd_image_preprocessor(const fusion_mtmd_hparams & hparams): hparams(hparams) {}

    virtual ~fusion_mtmd_image_preprocessor() = default;
    virtual fusion_mtmd_image_preproc_out preprocess(const fusion_mtmd_image_u8 & img) const = 0;
    // Batch form (E-021): default loops the single-image entry point and
    // concatenates entries (grid/overview only honored for size-1 batches,
    // matching the tokenizer's previous per-image loop). Per-model batch
    // overrides can later process multiple images in one call.
    virtual fusion_mtmd_image_preproc_out preprocess_batch(const std::vector<fusion_mtmd_image_u8> & imgs) const {
        fusion_mtmd_image_preproc_out out;
        for (const auto & img : imgs) {
            auto one = preprocess(img);
            for (auto & entry : one.entries) {
                out.entries.emplace_back(std::move(entry));
            }
            if (imgs.size() == 1 && ((one.grid_x > 0 && one.grid_y > 0) || one.has_overview())) {
                out.grid_x = one.grid_x;
                out.grid_y = one.grid_y;
                out.overview = std::move(one.overview);
            }
        }
        return out;
    }
    // frames of a video, which the video helper may have already sized
    virtual fusion_mtmd_image_preproc_out preprocess_video_frame(const fusion_mtmd_image_u8 & img) const { return preprocess(img); }
    // frame size of a video with n_frames sampled frames, as the reference video processor; false if none
    virtual bool get_video_frame_size(int /*n_frames*/, int /*width*/, int /*height*/, fusion_mtmd_image_size & /*out*/) const { return false; }
};

/**
 * implementation of LLaVA-UHD:
 *  - https://arxiv.org/pdf/2403.11703
 *  - https://github.com/thunlp/LLaVA-UHD
 *  - https://github.com/thunlp/LLaVA-UHD/blob/302301bc2175f7e717fb8548516188e89f649753/llava_uhd/train/llava-uhd/slice_logic.py#L118
 *
 * overview:
 *   - an image always have a single overview (downscaled image)
 *   - an image can have 0 or multiple slices, depending on the image size
 *   - each slice can then be considered as a separate image
 *
 * note: the term "slice" and "tile" are used interchangeably
 *
 * for example:
 *
 * [overview] --> [slice 1] --> [slice 2]
 *           |                |
 *           +--> [slice 3] --> [slice 4]
 *
 * NOTE: for the ordering of overview, set "ov_img_first" on the fusion_mtmd_context
 */
struct fusion_mtmd_image_preprocessor_llava_uhd : fusion_mtmd_image_preprocessor {
    fusion_mtmd_image_preprocessor_llava_uhd(const fusion_mtmd_model * model) : fusion_mtmd_image_preprocessor(model) {}
    fusion_mtmd_image_preprocessor_llava_uhd(const fusion_mtmd_hparams & hparams) : fusion_mtmd_image_preprocessor(hparams) {}
    fusion_mtmd_image_preproc_out preprocess(const fusion_mtmd_image_u8 & img) const override;

    struct slice_coordinates {
        int x;
        int y;
        fusion_mtmd_image_size size;
    };

    struct slice_instructions {
        fusion_mtmd_image_size overview_size; // size of downscaled image
        fusion_mtmd_image_size refined_size;  // size of image right before slicing (must be multiple of slice size)
        fusion_mtmd_image_size grid_size;     // grid_size.width * grid_size.height = number of slices
        std::vector<slice_coordinates> slices;
    };

    virtual slice_instructions get_slice_instructions(const fusion_mtmd_image_size & original_size) const;

    struct slice_output {
        fusion_mtmd_image_u8 overview;
        std::vector<fusion_mtmd_image_u8> slices;
    };
    slice_output slice_image(const fusion_mtmd_image_u8 & img, const slice_instructions & inst) const;

protected:
    // align slices to a multiple of the merger factor (integer merger tokens per slice)
    virtual int get_slice_align() const {
        const int merge = hparams.n_merge > 0 ? hparams.n_merge : 1;
        return hparams.patch_size * merge;
    }

    // rounding for snapping a length to a multiple of the align size
    virtual int align_round(double v) const {
        return static_cast<int>(std::round(v));
    }

    fusion_mtmd_image_size get_best_resize(const fusion_mtmd_image_size & original_size, int scale_resolution, int patch_size, bool allow_upscale = false) const;

    /**
     * Selects the best resolution from a list of possible resolutions based on the original size.
     *
     * For example, when given a list of resolutions:
     *  - 100x100
     *  - 200x100
     *  - 100x200
     *  - 200x200
     *
     * And an input image of size 111x200, then 100x200 is the best fit (least wasted resolution).
     *
     * @param original_size The original size of the image
     * @param possible_resolutions A list of possible resolutions
     * @return The best fit resolution
     */
    fusion_mtmd_image_size select_best_resolution(const fusion_mtmd_image_size & original_size, const std::vector<fusion_mtmd_image_size> & possible_resolutions) const;

private:
    fusion_mtmd_image_size resize_maintain_aspect_ratio(const fusion_mtmd_image_size & orig, const fusion_mtmd_image_size & target_max) const;
    int ensure_divide(int length, int patch_size) const;
    fusion_mtmd_image_size get_refine_size(const fusion_mtmd_image_size & original_size, const fusion_mtmd_image_size & grid, int scale_resolution, int patch_size, bool allow_upscale = false) const;
    fusion_mtmd_image_size get_best_grid(const int max_slice_nums, const int multiple, const float log_ratio) const;
};

// downscale or upscale the input image to fixed size
struct fusion_mtmd_image_preprocessor_fixed_size : fusion_mtmd_image_preprocessor {
    fusion_mtmd_image_preprocessor_fixed_size(const fusion_mtmd_model * model) : fusion_mtmd_image_preprocessor(model) {}
    fusion_mtmd_image_preproc_out preprocess(const fusion_mtmd_image_u8 & img) const override;
};

// resize image to multiple of patch_size*n_merge, while preserving aspect ratio
// if image_resize_pad is true, the resized image will be padded, otherwise it will be either stretched or center-cropped depending on image_resize_pad
// this is used by models with native support for dynamic image size, for example: Qwen-VL, Pixtral, Kimi-VL, etc
struct fusion_mtmd_image_preprocessor_dyn_size : fusion_mtmd_image_preprocessor {
    fusion_mtmd_image_preprocessor_dyn_size(const fusion_mtmd_model * model) : fusion_mtmd_image_preprocessor(model) {}
    fusion_mtmd_image_preprocessor_dyn_size(const fusion_mtmd_hparams & hparams) : fusion_mtmd_image_preprocessor(hparams) {}
    static fusion_mtmd_image_size get_target_size(const fusion_mtmd_hparams & hparams, const fusion_mtmd_image_size & original_size);
    fusion_mtmd_image_preproc_out preprocess(const fusion_mtmd_image_u8 & img) const override;
    virtual fusion_mtmd_image_size target_size(const fusion_mtmd_image_size & original_size) const { return get_target_size(hparams, original_size); }
};

// Kimi-K2.5 / K3.1 navit_resize_image: scale down to the patch limits, then pad bottom-right with black to a multiple of patch_size*n_merge
struct fusion_mtmd_image_preprocessor_kimik25 : fusion_mtmd_image_preprocessor {
    fusion_mtmd_image_preprocessor_kimik25(const fusion_mtmd_model * model) : fusion_mtmd_image_preprocessor(model) {}
    fusion_mtmd_image_preproc_out preprocess(const fusion_mtmd_image_u8 & img) const override;
};

// Qwen3-VL, same as dyn_size for images, video frames are sized as Qwen3VLVideoProcessor
struct fusion_mtmd_image_preprocessor_qwen3vl : fusion_mtmd_image_preprocessor_dyn_size {
    using fusion_mtmd_image_preprocessor_dyn_size::fusion_mtmd_image_preprocessor_dyn_size;
    // the video helper sizes the frames (get_video_frame_size), they are only snapped to the grid
    fusion_mtmd_image_preproc_out preprocess_video_frame(const fusion_mtmd_image_u8 & img) const override;
    bool get_video_frame_size(int n_frames, int width, int height, fusion_mtmd_image_size & out) const override;

    fusion_mtmd_image_preproc_out resize_to(const fusion_mtmd_image_u8 & img, const fusion_mtmd_image_size & size) const;
    // with temporal_factor > 1 it is the Qwen3-VL video variant over n_frames
    static fusion_mtmd_image_size smart_resize(int width, int height, int factor, int64_t min_pixels, int64_t max_pixels,
                                        int n_frames = 1, int temporal_factor = 1);
};

// LFM3-VL, same as qwen3vl but images are sized exactly as the transformers Qwen2-VL smart_resize
struct fusion_mtmd_image_preprocessor_lfm3vl : fusion_mtmd_image_preprocessor_qwen3vl {
    using fusion_mtmd_image_preprocessor_qwen3vl::fusion_mtmd_image_preprocessor_qwen3vl;
    fusion_mtmd_image_size target_size(const fusion_mtmd_image_size & original_size) const override;
};

// GLM 5.3 flash, similar to dyn_size, but each edge is aligned up to patch_size*n_merge, and max budget is met by a search over the height with the width scaled proportionally
struct fusion_mtmd_image_preprocessor_glm5v : fusion_mtmd_image_preprocessor {
    fusion_mtmd_image_preprocessor_glm5v(const fusion_mtmd_model * model) : fusion_mtmd_image_preprocessor(model) {}
    fusion_mtmd_image_preproc_out preprocess(const fusion_mtmd_image_u8 & img) const override;
};

// similar to fusion_mtmd_image_preprocessor_dyn_size, but cap the longest edge at hparams.image_longest_edge, while preserving aspect ratio
struct fusion_mtmd_image_preprocessor_longest_edge : fusion_mtmd_image_preprocessor {
    fusion_mtmd_image_preprocessor_longest_edge(const fusion_mtmd_model * model) : fusion_mtmd_image_preprocessor(model) {}
    static fusion_mtmd_image_size get_target_size(const fusion_mtmd_hparams & hparams, const fusion_mtmd_image_size & original_size);
    fusion_mtmd_image_preproc_out preprocess(const fusion_mtmd_image_u8 & img) const override;
};

// ref: inference/image_processor.py in the HF repo (DeepSeek-V4-Flash-Vision)
struct fusion_mtmd_image_preprocessor_deepseek4v : fusion_mtmd_image_preprocessor {
    fusion_mtmd_image_preprocessor_deepseek4v(const fusion_mtmd_model * model) : fusion_mtmd_image_preprocessor(model) {}
    fusion_mtmd_image_preproc_out preprocess(const fusion_mtmd_image_u8 & img) const override;

private:
    struct grid_info {
        int n_llm_h;
        int n_llm_w;
        int n_tokens; // token count of the block (incl. newline/pad rows and start/end, excl. lead pads)
    };
    static grid_info grid_tokens(int best_height, int best_width, int patch_size, int r);
    static void solve_resize_ratio(int height, int width, int p, int r, int max_n_token, int & best_height, int & best_width);
    static void safe_resize(int height, int width, int & best_height, int & best_width, int p, int r, int max_n_token);
};

// ref: inference/image_processor.py in the HF repo (DeepSeek-V4.1-Flash): plan_image_grid / load_image
struct fusion_mtmd_image_preprocessor_deepseek41v : fusion_mtmd_image_preprocessor {
    fusion_mtmd_image_preprocessor_deepseek41v(const fusion_mtmd_model * model) : fusion_mtmd_image_preprocessor(model) {}
    fusion_mtmd_image_preproc_out preprocess(const fusion_mtmd_image_u8 & img) const override;
    // target pixel size (multiples of patch_size) for an image of the given size, exposed for tests
    static void plan_grid(int width, int height, int p, int r, int max_n_token, int min_pixels,
                          int & best_width, int & best_height);
};

// custom llava-uhd slicing logic for MiniCPM-V
struct fusion_mtmd_image_preprocessor_minicpmv : fusion_mtmd_image_preprocessor_llava_uhd {
    using fusion_mtmd_image_preprocessor_llava_uhd::fusion_mtmd_image_preprocessor_llava_uhd;
    slice_instructions get_slice_instructions(const fusion_mtmd_image_size & original_size) const override;

protected:
    // always patch_size * 4, even in 4x mode (the 2x2 vit_merger slot stays)
    int get_slice_align() const override {
        return hparams.patch_size * 4;
    }

    // Python's round() breaks ties to even, unlike std::round
    int align_round(double v) const override {
        const double fl = std::floor(v);
        const double diff = v - fl;
        if (diff > 0.5) {
            return static_cast<int>(fl) + 1;
        }
        if (diff < 0.5) {
            return static_cast<int>(fl);
        }
        const int lo = static_cast<int>(fl);
        return (lo % 2 == 0) ? lo : lo + 1;
    }
};

// MiniCPM-OCR 1.0: find_best_resize aligns to patch_size * n_merge (28 in 4x).
struct fusion_mtmd_image_preprocessor_minicpm_ocr_1_0 : fusion_mtmd_image_preprocessor_minicpmv {
    using fusion_mtmd_image_preprocessor_minicpmv::fusion_mtmd_image_preprocessor_minicpmv;

protected:
    int get_slice_align() const override {
        const int merge = hparams.n_merge > 0 ? hparams.n_merge : 2;
        return hparams.patch_size * merge;
    }
};

// custom llava-uhd slicing logic for LFM2
// tiling params (min/max tiles, tile size, pixels tolerance) come from hparams
// ref: https://github.com/huggingface/transformers/blob/v5.1.0/src/transformers/models/lfm2_vl/image_processing_lfm2_vl_fast.py
struct fusion_mtmd_image_preprocessor_lfm2 : fusion_mtmd_image_preprocessor_llava_uhd {
    using fusion_mtmd_image_preprocessor_llava_uhd::fusion_mtmd_image_preprocessor_llava_uhd;
    fusion_mtmd_image_preproc_out preprocess(const fusion_mtmd_image_u8 & img) const override;
    slice_instructions get_slice_instructions(const fusion_mtmd_image_size & original_size) const override;

    static bool should_tile(const fusion_mtmd_hparams & hparams, const fusion_mtmd_image_size & original_size);
    static fusion_mtmd_image_size smart_resize(const fusion_mtmd_hparams & hparams, const fusion_mtmd_image_size & original_size);
    static fusion_mtmd_image_size get_grid_layout(const fusion_mtmd_hparams & hparams, int height, int width);

private:
    static fusion_mtmd_image_size find_closest_aspect_ratio(
            const fusion_mtmd_hparams & hparams,
            double aspect_ratio,
            const std::vector<fusion_mtmd_image_size> & target_ratios,
            int width, int height);
    static std::vector<fusion_mtmd_image_size> get_target_ratios(const fusion_mtmd_hparams & hparams);
};

struct fusion_mtmd_image_preprocessor_idefics3 : fusion_mtmd_image_preprocessor_llava_uhd {
    fusion_mtmd_image_preprocessor_idefics3(const fusion_mtmd_model * model) : fusion_mtmd_image_preprocessor_llava_uhd(model) {}
    fusion_mtmd_image_preproc_out preprocess(const fusion_mtmd_image_u8 & img) const override;
};

struct fusion_mtmd_image_preprocessor_internvl : fusion_mtmd_image_preprocessor_llava_uhd {
    fusion_mtmd_image_preprocessor_internvl(const fusion_mtmd_model * model) : fusion_mtmd_image_preprocessor_llava_uhd(model) {}
    fusion_mtmd_image_preproc_out preprocess(const fusion_mtmd_image_u8 & img) const override;
};

// stretch the image to a grid of tiles, add a thumbnail if there is more than 1 tile
// ref: https://github.com/huggingface/transformers/blob/main/src/transformers/models/cohere2_vision/image_processing_cohere2_vision.py
struct fusion_mtmd_image_preprocessor_cohere2v : fusion_mtmd_image_preprocessor_llava_uhd {
    fusion_mtmd_image_preprocessor_cohere2v(const fusion_mtmd_model * model) : fusion_mtmd_image_preprocessor_llava_uhd(model) {}
    fusion_mtmd_image_preproc_out preprocess(const fusion_mtmd_image_u8 & img) const override;
    slice_instructions get_slice_instructions(const fusion_mtmd_image_size & original_size) const override;
};

// DeepSeek-OCR (v1/v2) global view + optional local tile grid
struct fusion_mtmd_image_preprocessor_deepseekocr : fusion_mtmd_image_preprocessor {
    fusion_mtmd_image_preprocessor_deepseekocr(const fusion_mtmd_model * model)
        : fusion_mtmd_image_preprocessor(model),
            fuse_row(model->proj_type == FUSION_MTMD_PROJECTOR_TYPE_DEEPSEEKOCR),
          base_size(hparams.image_size),
          tile_size(hparams.preproc_tile_size),
          min_tiles(hparams.preproc_min_tiles),
          max_tiles(hparams.preproc_max_tiles) {}
    fusion_mtmd_image_preproc_out preprocess(const fusion_mtmd_image_u8 & img) const override;

private:
    bool fuse_row; // v1 fuses a tile-row into one image; v2 keeps tiles separate
    int base_size; // global view
    int tile_size; // each tile
    int min_tiles;
    int max_tiles;

    std::vector<fusion_mtmd_image_size> get_target_ratios() const;
    fusion_mtmd_image_size find_closest_aspect_ratio(
            float aspect_ratio,
            const std::vector<fusion_mtmd_image_size> & target_ratios,
            int width, int height) const;
};

// custom image preprocessing for Step3VL
// ref: https://huggingface.co/stepfun-ai/Step3-VL-10B/blob/main/processing_step3.py
struct fusion_mtmd_image_preprocessor_step3vl : fusion_mtmd_image_preprocessor_llava_uhd {
    fusion_mtmd_image_preprocessor_step3vl(const fusion_mtmd_model * model) : fusion_mtmd_image_preprocessor_llava_uhd(model) {}
    fusion_mtmd_image_preproc_out preprocess(const fusion_mtmd_image_u8 & img) const override;
    static slice_instructions build_slice_instructions(const fusion_mtmd_hparams & params, const fusion_mtmd_image_size & prepared_size);

private:
    static constexpr int   default_image_longest_edge = 3024;
    static constexpr int   default_image_crop_size    = 504;
    static constexpr float small_aspect_ratio_limit   = 1.5f;
    static constexpr float wide_aspect_ratio_limit    = 4.0f;
    static constexpr float crop_rounding_threshold    = 0.2f;

    void img_u8_resize_bilinear_to_f32(
            const fusion_mtmd_image_u8 & src,
            fusion_mtmd_image_f32 & dst,
            int target_width,
            int target_height,
            const float mean[3],
            const float std[3]) const;
    static int get_image_longest_edge(const fusion_mtmd_hparams & params);
    static int determine_window_size(const fusion_mtmd_hparams & params, int longer, int shorter);
    static int calc_crop_extent(int length, int window_size);
    static std::vector<int> calc_grid(int length, int window_size);
    static fusion_mtmd_image_u8 prepare_image(const fusion_mtmd_image_u8 & img, const fusion_mtmd_hparams & params);
    static fusion_mtmd_image_u8 crop_with_black_padding(const fusion_mtmd_image_u8 & image, int x, int y, int w, int h);
};

struct fusion_mtmd_image_preprocessor_youtuvl : fusion_mtmd_image_preprocessor {
    fusion_mtmd_image_preprocessor_youtuvl(const fusion_mtmd_model * model) : fusion_mtmd_image_preprocessor(model) {}
    fusion_mtmd_image_preproc_out preprocess(const fusion_mtmd_image_u8 & img) const override;
};

// llava-next "anyres": stacks the overview and all tiles into one image, assembled in a single graph
struct fusion_mtmd_image_preprocessor_granite : fusion_mtmd_image_preprocessor_llava_uhd {
    fusion_mtmd_image_preprocessor_granite(const fusion_mtmd_model * model) : fusion_mtmd_image_preprocessor_llava_uhd(model) {}
    fusion_mtmd_image_preproc_out preprocess(const fusion_mtmd_image_u8 & img) const override;
};

// pick the patch grid closest to the input aspect ratio under the per-image token cap, stretch-resize.
struct fusion_mtmd_image_preprocessor_muse_glimmer : fusion_mtmd_image_preprocessor {
    fusion_mtmd_image_preprocessor_muse_glimmer(const fusion_mtmd_model * model) : fusion_mtmd_image_preprocessor(model) {}
    fusion_mtmd_image_preproc_out preprocess(const fusion_mtmd_image_u8 & img) const override;
};

// pad bottom-right to a multiple of patch_size*n_merge; resize only if the image is above image_max_pixels
struct fusion_mtmd_image_preprocessor_inkling2v : fusion_mtmd_image_preprocessor {
    using fusion_mtmd_image_preprocessor::fusion_mtmd_image_preprocessor;
    fusion_mtmd_image_preproc_out preprocess(const fusion_mtmd_image_u8 & img) const override;
};
