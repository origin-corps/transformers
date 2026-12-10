// FUSION-SERVER-SHIM (real backend, QUANT_FUSION_MTMD=ON only):
// implements ONLY the server-specific overloads declared in
// model_shim_mtmd.h under FUSION_SERVER_HAS_REAL_MTMD. Every shared
// entry point comes from the real fusion_mtmd library (linked by
// quant_model_server in this configuration); the stub TU is
// excluded from the build. Default OFF builds keep the loud stubs.
//
// Boundary: fusion_model* (server) vs fusion_mtmd_text_model* (real
// lib). init/capabilities build the glue text model from the server
// model's file path (GGUF or QW01 .quant via the glue loader;
// FQM1-envelope text loud-fails in the glue by name) and keep it
// alive in a holder map keyed by the real context pointer.
// helper_decode_image_chunk keeps the shim callback contract (the
// server owns text decode): encoded rows are split into n_batch
// sub-batches and handed to the server callback.
// Bitmap-from-file/buf and media-meta reject custom video decoders
// loudly at this boundary (shim decoder layout differs); the real
// built-in (ffmpeg) path is used otherwise.
// Audio generation stays loud stubs (nullptr/-1), same contract as
// the stub TU: no server proof path consumes it.

#include "model_shim_mtmd.h"
#include "model_shim_runtime.h"

#include <cstdio>
#include <unordered_map>

// Real-lib entry points reached with distinct C++ names via asm
// labels (the shim overloads below share the lib's symbol names in
// C++ signature only; the lib TUs export the plain C names).
extern "C" {
fusion_mtmd_context * fusion_mtmd_init_from_file_real(const char * mmproj_fname,
                                                      const fusion_mtmd_text_model * text_model,
                                                      fusion_mtmd_context_params ctx_params) asm("fusion_mtmd_init_from_file");
fusion_mtmd_helper_cap fusion_mtmd_helper_get_capabilities_real(const fusion_mtmd_text_model * model,
                                                                const fusion_mtmd_context * mctx) asm("fusion_mtmd_helper_get_capabilities");
} // extern "C"

namespace {

struct ShimCtxHolder {
    fusion_mtmd_text_model * text_model = nullptr; // owned
    const fusion_model * server_model = nullptr;   // not owned
};


std::unordered_map<const fusion_mtmd_context *, ShimCtxHolder> & ctx_holders() {
    static std::unordered_map<const fusion_mtmd_context *, ShimCtxHolder> holders;
    return holders;
}

fusion_mtmd_text_model * load_glue_text_model(const fusion_model * server_model) {
    const char * path = fusion_model_model_path(server_model);
    if (path == nullptr || path[0] == '\0') {
        std::fprintf(stderr, "fusion_mtmd_init_from_file (shim): server model has no file path; cannot build text model\n");
        return nullptr;
    }
    auto * tm = fusion_mtmd_text_model_load_from_file(path, fusion_mtmd_text_model_default_params());
    if (tm == nullptr) {
        std::fprintf(stderr, "fusion_mtmd_init_from_file (shim): text glue failed to load '%s' (GGUF and QW01 .quant text models supported; FQM1-envelope text loud-fails in glue)\n", path);
    }
    return tm;
}

} // namespace

fusion_mtmd_context * fusion_mtmd_init_from_file(const char * mmproj_fname, const fusion_model * text_model,
                                                 fusion_mtmd_context_params ctx_params) {
    auto * tm = load_glue_text_model(text_model);
    if (tm == nullptr) {
        return nullptr;
    }
    auto * real_ctx = fusion_mtmd_init_from_file_real(mmproj_fname, tm, ctx_params);
    if (real_ctx == nullptr) {
        fusion_mtmd_text_model_free(tm);
        return nullptr;
    }
    ctx_holders()[real_ctx] = ShimCtxHolder{tm, text_model};
    return real_ctx;
}

int32_t fusion_mtmd_helper_decode_image_chunk(fusion_mtmd_context * ctx, fusion_model_context *, const fusion_mtmd_input_chunk * chunk,
                                              float * encoded_embd, fusion_model_pos n_past, fusion_model_seq_id seq_id,
                                              int32_t n_batch, fusion_model_pos * new_n_past,
                                              fusion_mtmd_helper_post_decode_callback callback, void * user_data) {
    if (ctx == nullptr || chunk == nullptr || encoded_embd == nullptr || callback == nullptr) {
        return -1;
    }
    if (fusion_mtmd_input_chunk_get_type(chunk) == FUSION_MTMD_INPUT_CHUNK_TYPE_TEXT) {
        return -1;
    }
    auto it = ctx_holders().find(ctx);
    if (it == ctx_holders().end() || it->second.server_model == nullptr) {
        std::fprintf(stderr, "fusion_mtmd_helper_decode_image_chunk (shim): unknown mtmd context\n");
        return 1;
    }
    const int32_t n_embd = fusion_model_model_n_embd_inp(it->second.server_model);
    const size_t n_tokens = fusion_mtmd_input_chunk_get_n_tokens(chunk);
    if (n_embd <= 0 || n_tokens == 0) {
        return 1;
    }
    const int32_t step = n_batch > 0 ? n_batch : (int32_t) n_tokens;
    std::vector<fusion_model_pos> pos_buf;
    for (size_t off = 0; off < n_tokens; off += (size_t) step) {
        const size_t sub_n = std::min<size_t>((size_t) step, n_tokens - off);
        pos_buf.resize(sub_n);
        for (size_t i = 0; i < sub_n; i++) {
            pos_buf[i] = n_past + (fusion_model_pos) (off + i);
        }
        fusion_mtmd_helper_embd_batch batch{};
        batch.n_tokens = (int32_t) sub_n;
        batch.embd = encoded_embd + off * (size_t) n_embd;
        batch.n_embd = n_embd;
        batch.pos = pos_buf.data();
        batch.n_pos = 1;
        batch.seq_id = seq_id;
        if (callback(&batch, user_data) != 0) {
            return 1;
        }
    }
    if (new_n_past != nullptr) {
        *new_n_past = n_past + (fusion_model_pos) n_tokens;
    }
    return 0;
}

fusion_mtmd_helper_cap fusion_mtmd_helper_get_capabilities(const fusion_model * model, const fusion_mtmd_context * mctx) {
    fusion_mtmd_text_model * tm = nullptr;
    bool own_tm = false;
    if (mctx != nullptr) {
        auto it = ctx_holders().find(mctx);
        if (it != ctx_holders().end()) {
            tm = it->second.text_model;
        }
    }
    if (tm == nullptr && model != nullptr) {
        tm = load_glue_text_model(model);
        own_tm = tm != nullptr;
    }
    if (tm != nullptr) {
        auto cap = fusion_mtmd_helper_get_capabilities_real(tm, mctx);
        if (own_tm) {
            fusion_mtmd_text_model_free(tm);
        }
        return cap;
    }
    // No glue text model (e.g. FQM1-envelope text): honest text-only
    // caps, exactly the stub-TU contract.
    fusion_mtmd_helper_cap cap{};
    if (model != nullptr) {
        cap.chat = true;
        cap.text_gen = true;
    }
    return cap;
}

int32_t fusion_mtmd_batch_max_tokens(const fusion_mtmd_batch * batch) {
    (void) batch;
    return 0;
}

int32_t fusion_mtmd_helper_audio_stream_get_logit_bias(const fusion_mtmd_context *, const fusion_model *, fusion_model_logit_bias *, int32_t) {
    return 0;
}

quant_tensor_log_callback fusion_shim_mtmd_log_bridge() {
    return [](quant_tensor_log_level level, const char * text, void *) {
        // Real-lib levels mirror the shim numbering; forward to the
        // server default logger unchanged.
        fusion_common_log_default_callback((fusion_tensor_log_level) level, text, nullptr);
    };
}

namespace fusion_mtmd_helper {
std::vector<fusion_model_logit_bias> audio_stream_logit_bias_shim(const fusion_mtmd_context * mctx, const fusion_model * model) {
    std::vector<fusion_model_logit_bias> out;
    fusion_mtmd_text_model * tm = nullptr;
    bool own_tm = false;
    if (mctx != nullptr) {
        auto it = ctx_holders().find(mctx);
        if (it != ctx_holders().end()) tm = it->second.text_model;
    }
    if (tm == nullptr && model != nullptr) {
        tm = load_glue_text_model(model);
        own_tm = tm != nullptr;
    }
    if (tm == nullptr) {
        return out;
    }
    auto biases = fusion_mtmd_helper::audio_stream_logit_bias(mctx, tm);
    out.reserve(biases.size());
    for (const auto & b : biases) {
        fusion_model_logit_bias lb;
        lb.token = (fusion_model_token) b.token;
        lb.bias = b.bias;
        out.push_back(lb);
    }
    if (own_tm) fusion_mtmd_text_model_free(tm);
    return out;
}
} // namespace fusion_mtmd_helper

// (fusion_model_context*, ...) init overload, which stays a loud
// shim stub (no shim-boundary proof path consumes it).
fusion_mtmd_helper_gen_audio * fusion_mtmd_helper_gen_audio_init(fusion_model_context *, fusion_mtmd_context *) { return nullptr; }
