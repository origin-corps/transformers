/*
 * Ported from tools/mtmd/mtmd-helper-common.h @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#pragma once

// shared internal utilities for the fusion_mtmd-helper-*.cpp translation units
// (fusion_mtmd-helper.cpp, fusion_mtmd-helper-gen.cpp, fusion_mtmd-helper-video-ffmpeg.cpp)
// NOT part of the public fusion_mtmd-helper.h API

#include "quant_tensor.h"
#include "quant/fusion_mtmd_text.h"
#include "quant/fusion_mtmd.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <vector>

//
// logging
//

struct fusion_mtmd_helper_logger {
    quant_tensor_log_callback default_callback = [](quant_tensor_log_level level, const char * text, void * user_data) {
        (void) level;
        (void) user_data;
        fputs(text, stderr);
        fflush(stderr);
    };

    quant_tensor_log_callback log_callback = default_callback;
    void * log_callback_user_data;

    void log_v(enum quant_tensor_log_level level, const char * format, va_list args) {
        if (format == NULL) {
            return;
        }
        va_list args_copy;
        va_copy(args_copy, args);
        char buffer[128];
        int len = vsnprintf(buffer, 128, format, args);
        if (len < 128) {
            log_callback(level, buffer, log_callback_user_data);
        } else {
            char * buffer2 = (char *) calloc(len + 1, sizeof(char));
            vsnprintf(buffer2, len + 1, format, args_copy);
            buffer2[len] = 0;
            log_callback(level, buffer2, log_callback_user_data);
            free(buffer2);
        }
        va_end(args_copy);
    }

    void log(enum quant_tensor_log_level level, const char * format, ...) {
        va_list args;
        va_start(args, format);
        log_v(level, format, args);
        va_end(args);
    }
};

// inline, so all TUs including this header share one instance
inline fusion_mtmd_helper_logger g_logger;

#define LOG_DBG(...) g_logger.log(QUANT_TENSOR_LOG_LEVEL_DEBUG, __VA_ARGS__)
#define LOG_INF(...) g_logger.log(QUANT_TENSOR_LOG_LEVEL_INFO,  __VA_ARGS__)
#define LOG_WRN(...) g_logger.log(QUANT_TENSOR_LOG_LEVEL_WARN,  __VA_ARGS__)
#define LOG_ERR(...) g_logger.log(QUANT_TENSOR_LOG_LEVEL_ERROR, __VA_ARGS__)

//
// video
//

struct fusion_mtmd_helper_video_decoder;

// only with FUSION_MTMD_VIDEO; the user_data of open() is ffmpeg_bin_dir
const fusion_mtmd_helper_video_decoder * fusion_mtmd_helper_video_decoder_ffmpeg();

//
// embd batch
//

// helper struct to make working with embd batch easier
// note: this will be removed after fusion_mtmd_text_batch_ext refactoring
struct decode_embd_batch {
    int n_pos_per_embd;
    int n_mmproj_embd;
    int32_t n_tokens;
    const float * embd;              // [n_tokens, n_mmproj_embd], not owned
    std::vector<fusion_mtmd_text_pos> pos;      // [n_pos_per_embd, n_tokens], section-major
    std::vector<fusion_mtmd_text_pos> pos_view; // sliced positions of the last get_view()
    std::vector<int8_t>    logits;
    fusion_mtmd_text_seq_id seq_id = 0;

    fusion_mtmd_text_batch_ext_ptr batch; // rendered sub-batch, see render()

    decode_embd_batch(const float * embd, int32_t n_tokens, int n_pos_per_embd, int n_mmproj_embd)
            : n_pos_per_embd(n_pos_per_embd), n_mmproj_embd(n_mmproj_embd), n_tokens(n_tokens), embd(embd) {
        QUANT_TENSOR_ASSERT(n_tokens > 0 && n_pos_per_embd > 0 && n_mmproj_embd > 0);
        pos   .resize((size_t) n_tokens * (size_t) n_pos_per_embd);
        logits.resize(n_tokens);
    }

    void set_position_normal(fusion_mtmd_text_pos pos_0, fusion_mtmd_text_seq_id seq_id) {
        this->seq_id = seq_id;
        for (int i = 0; i < n_tokens; i++) {
            pos[i] = pos_0 + i;
        }
    }

    // M-RoPE for image
    void set_position_mrope_2d(const std::vector<fusion_mtmd_decoder_pos> & rel_pos, fusion_mtmd_text_seq_id seq_id) {
        QUANT_TENSOR_ASSERT(n_pos_per_embd == 4);
        QUANT_TENSOR_ASSERT(!rel_pos.empty() && (int32_t)rel_pos.size() == n_tokens);
        this->seq_id = seq_id;
        for (int32_t i = 0; i < n_tokens; i++) {
            const size_t idx = (size_t) i;
            const size_t n   = (size_t) n_tokens;
            pos[idx        ] = rel_pos[i].t;
            pos[idx + n    ] = rel_pos[i].y;
            pos[idx + n * 2] = rel_pos[i].x;
            pos[idx + n * 3] = rel_pos[i].z;
        }
    }

    // M-RoPE for audio
    void set_position_mrope_1d(fusion_mtmd_text_pos pos_0, fusion_mtmd_text_seq_id seq_id) {
        QUANT_TENSOR_ASSERT(n_pos_per_embd == 4);
        this->seq_id = seq_id;
        for (int i = 0; i < n_tokens; i++) {
            const size_t idx = (size_t) i;
            const size_t n   = (size_t) n_tokens;
            pos[idx        ] = pos_0 + i;
            pos[idx + n    ] = pos_0 + i;
            pos[idx + n * 2] = pos_0 + i;
            pos[idx + n * 3] = pos_0 + i;
        }
    }

    // describe the entries [offset, offset + n) with section-major positions
    fusion_mtmd_helper_embd_batch get_view(int offset, int n) {
        QUANT_TENSOR_ASSERT(offset >= 0 && n > 0 && offset + n <= n_tokens);
        pos_view.clear();
        pos_view.reserve((size_t) n * (size_t) n_pos_per_embd);
        for (int j = 0; j < n_pos_per_embd; j++) {
            const size_t src = (size_t) j * (size_t) n_tokens + (size_t) offset;
            pos_view.insert(pos_view.end(), pos.data() + src, pos.data() + src + n);
        }
        return {
            /*n_tokens =*/ n,
            /*embd     =*/ embd + (size_t) offset * n_mmproj_embd,
            /*n_embd   =*/ n_mmproj_embd,
            /*pos      =*/ pos_view.data(),
            /*n_pos    =*/ n_pos_per_embd,
            /*seq_id   =*/ seq_id,
        };
    }

    // render the entries [offset, offset + n) into a batch owned by this object, ready for fusion_mtmd_text_process()
    fusion_mtmd_text_batch_ext * render(fusion_mtmd_text_context * lctx, int offset, int n) {
        QUANT_TENSOR_ASSERT(offset >= 0 && n > 0 && offset + n <= n_tokens);
        if (!batch) {
            batch.reset(fusion_mtmd_text_batch_ext_init(lctx));
        }
        fusion_mtmd_text_batch_ext_clear(batch.get());
        for (int i = offset; i < offset + n; i++) {
            const fusion_mtmd_text_embd e = { embd + (size_t) i * n_mmproj_embd, 1, (size_t) n_mmproj_embd };
            const int32_t idx = fusion_mtmd_text_batch_ext_add_embd(batch.get(), seq_id, e);
            QUANT_TENSOR_ASSERT(idx >= 0);

            fusion_mtmd_text_pos p[QUANT_TENSOR_MROPE_SECTIONS] = { 0, 0, 0, 0 };
            for (int j = 0; j < n_pos_per_embd; j++) {
                p[j] = pos[(size_t) j * (size_t) n_tokens + (size_t) i];
            }
            fusion_mtmd_text_batch_ext_set_pos(batch.get(), idx, p);

            if (logits[i]) {
                fusion_mtmd_text_batch_ext_set_output_logits(batch.get(), idx, true);
            }
        }
        return batch.get();
    }
};
