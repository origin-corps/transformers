// FUSION-SERVER-SHIM (L3 debt): stub implementations for
// model_shim_mtmd.h. Text chunking in mtmd_tokenize is a minimal honest
// split on the media marker; no media is ever decoded.

#include "model_shim_mtmd.h"

#include <cstring>

struct fusion_mtmd_bitmap {
    uint32_t nx = 0;
    uint32_t ny = 0;
    std::vector<unsigned char> data;
    std::string id;
    bool audio = false;
    bool voice = false;
};

struct fusion_mtmd_image_tokens {
    size_t n_tokens = 0;
    std::string id;
};

struct fusion_mtmd_input_chunk {
    fusion_mtmd_input_chunk_type type = FUSION_MTMD_INPUT_CHUNK_TYPE_TEXT;
    std::vector<fusion_model_token> tokens;
    fusion_mtmd_image_tokens image_tokens;
    std::string id;
    bool placeholder = false;
};

struct fusion_mtmd_input_chunks {
    std::vector<std::unique_ptr<fusion_mtmd_input_chunk>> entries;
};

struct fusion_mtmd_context {};
struct fusion_mtmd_batch {};
struct fusion_mtmd_gen_state {};
struct fusion_mtmd_audio_stream {};
struct fusion_mtmd_helper_resampler {};
struct fusion_mtmd_helper_video {};

namespace {

fusion_mtmd_input_chunk * make_text_chunk(const std::string & text) {
    auto * chunk = new fusion_mtmd_input_chunk();
    chunk->type = FUSION_MTMD_INPUT_CHUNK_TYPE_TEXT;
    chunk->tokens.assign(text.size(), FUSION_MODEL_TOKEN_NULL);
    return chunk;
}

} // namespace

// deleters / wrappers

void fusion_mtmd::fusion_mtmd_context_deleter::operator()(fusion_mtmd_context * val) { fusion_mtmd_free(val); }
void fusion_mtmd::fusion_mtmd_bitmap_deleter::operator()(fusion_mtmd_bitmap * val) { fusion_mtmd_bitmap_free(val); }
void fusion_mtmd::fusion_mtmd_input_chunks_deleter::operator()(fusion_mtmd_input_chunks * val) { fusion_mtmd_input_chunks_free(val); }
void fusion_mtmd::fusion_mtmd_input_chunk_deleter::operator()(fusion_mtmd_input_chunk * val) { fusion_mtmd_input_chunk_free(val); }
void fusion_mtmd::fusion_mtmd_batch_deleter::operator()(fusion_mtmd_batch * val) { fusion_mtmd_batch_free(val); }
void fusion_mtmd::fusion_mtmd_audio_stream_deleter::operator()(fusion_mtmd_audio_stream * val) { fusion_mtmd_audio_stream_free(val); }
void fusion_mtmd::fusion_mtmd_gen_state_deleter::operator()(fusion_mtmd_gen_state * val) { delete val; }

fusion_mtmd::bitmap::bitmap(uint32_t nx_, uint32_t ny_, const unsigned char * data) : ptr(fusion_mtmd_bitmap_init(nx_, ny_, data)) {}
uint32_t fusion_mtmd::bitmap::nx() const { return fusion_mtmd_bitmap_get_nx(ptr.get()); }
uint32_t fusion_mtmd::bitmap::ny() const { return fusion_mtmd_bitmap_get_ny(ptr.get()); }
const unsigned char * fusion_mtmd::bitmap::data() const { return fusion_mtmd_bitmap_get_data(ptr.get()); }
size_t fusion_mtmd::bitmap::n_bytes() const { return fusion_mtmd_bitmap_get_n_bytes(ptr.get()); }
std::string fusion_mtmd::bitmap::id() const {
    const char * v = fusion_mtmd_bitmap_get_id(ptr.get());
    return v ? v : "";
}
void fusion_mtmd::bitmap::set_id(const char * id) const { fusion_mtmd_bitmap_set_id(ptr.get(), id); }

size_t fusion_mtmd::input_chunks::size() const { return fusion_mtmd_input_chunks_size(ptr.get()); }
const fusion_mtmd_input_chunk * fusion_mtmd::input_chunks::operator[](size_t idx) const { return fusion_mtmd_input_chunks_get(ptr.get(), idx); }

// context

const char * fusion_mtmd_default_marker() {
    return "<__media__>";
}

fusion_mtmd_context_params fusion_mtmd_context_params_default() {
    fusion_mtmd_context_params params;
    params.media_marker = fusion_mtmd_default_marker();
    params.image_marker = fusion_mtmd_default_marker();
    return params;
}

fusion_mtmd_context * fusion_mtmd_init_from_file(const char *, const fusion_model *, fusion_mtmd_context_params) {
    return nullptr;
}

void fusion_mtmd_free(fusion_mtmd_context * ctx) {
    delete ctx;
}

bool fusion_mtmd_decode_use_non_causal(const fusion_mtmd_context *, const fusion_mtmd_input_chunk *) { return false; }
bool fusion_mtmd_decode_use_mrope(const fusion_mtmd_context *) { return false; }
bool fusion_mtmd_support_vision(const fusion_mtmd_context *) { return false; }
bool fusion_mtmd_support_audio(const fusion_mtmd_context *) { return false; }
bool fusion_mtmd_support_audio_stream(const fusion_mtmd_context *) { return false; }
int fusion_mtmd_get_audio_sample_rate(const fusion_mtmd_context *) { return -1; }

fusion_mtmd_video_config fusion_mtmd_get_video_config(const fusion_mtmd_context *, int32_t, int32_t, int32_t, float) {
    return {};
}

const char * fusion_mtmd_get_marker(const fusion_mtmd_context *) {
    return fusion_mtmd_default_marker();
}

// bitmap

fusion_mtmd_bitmap * fusion_mtmd_bitmap_init(uint32_t nx, uint32_t ny, const unsigned char * data) {
    auto * bitmap = new fusion_mtmd_bitmap();
    bitmap->nx = nx;
    bitmap->ny = ny;
    if (data != nullptr && nx > 0 && ny > 0) {
        bitmap->data.assign(data, data + (size_t) nx * ny * 3);
    }
    return bitmap;
}

fusion_mtmd_bitmap * fusion_mtmd_bitmap_init_from_audio(size_t n_samples, const float * data) {
    auto * bitmap = new fusion_mtmd_bitmap();
    bitmap->audio = true;
    bitmap->nx = (uint32_t) n_samples;
    bitmap->ny = 1;
    if (data != nullptr) {
        const unsigned char * bytes = reinterpret_cast<const unsigned char *>(data);
        bitmap->data.assign(bytes, bytes + n_samples * sizeof(float));
    }
    return bitmap;
}

uint32_t fusion_mtmd_bitmap_get_nx(const fusion_mtmd_bitmap * bitmap) { return bitmap ? bitmap->nx : 0; }
uint32_t fusion_mtmd_bitmap_get_ny(const fusion_mtmd_bitmap * bitmap) { return bitmap ? bitmap->ny : 0; }
const unsigned char * fusion_mtmd_bitmap_get_data(const fusion_mtmd_bitmap * bitmap) {
    return (bitmap && !bitmap->data.empty()) ? bitmap->data.data() : nullptr;
}
size_t fusion_mtmd_bitmap_get_n_bytes(const fusion_mtmd_bitmap * bitmap) { return bitmap ? bitmap->data.size() : 0; }
bool fusion_mtmd_bitmap_is_audio(const fusion_mtmd_bitmap * bitmap) { return bitmap && bitmap->audio; }
bool fusion_mtmd_bitmap_is_voice(const fusion_mtmd_bitmap * bitmap) { return bitmap && bitmap->voice; }
void fusion_mtmd_bitmap_free(fusion_mtmd_bitmap * bitmap) { delete bitmap; }
const char * fusion_mtmd_bitmap_get_id(const fusion_mtmd_bitmap * bitmap) { return bitmap ? bitmap->id.c_str() : ""; }
void fusion_mtmd_bitmap_set_id(fusion_mtmd_bitmap * bitmap, const char * id) {
    if (bitmap) {
        bitmap->id = id ? id : "";
    }
}
void fusion_mtmd_bitmap_set_mergeable(fusion_mtmd_bitmap *, bool) {}
void fusion_mtmd_bitmap_set_is_video(fusion_mtmd_bitmap *, bool) {}
void fusion_mtmd_bitmap_set_transcript(fusion_mtmd_bitmap *, const char *) {}

// input chunks

fusion_mtmd_input_chunks * fusion_mtmd_input_chunks_init() {
    return new fusion_mtmd_input_chunks();
}

size_t fusion_mtmd_input_chunks_size(const fusion_mtmd_input_chunks * chunks) {
    return chunks ? chunks->entries.size() : 0;
}

const fusion_mtmd_input_chunk * fusion_mtmd_input_chunks_get(const fusion_mtmd_input_chunks * chunks, size_t idx) {
    if (chunks == nullptr || idx >= chunks->entries.size()) {
        return nullptr;
    }
    return chunks->entries[idx].get();
}

void fusion_mtmd_input_chunks_free(fusion_mtmd_input_chunks * chunks) {
    delete chunks;
}

fusion_mtmd_input_chunk_type fusion_mtmd_input_chunk_get_type(const fusion_mtmd_input_chunk * chunk) {
    return chunk ? chunk->type : FUSION_MTMD_INPUT_CHUNK_TYPE_TEXT;
}

const fusion_model_token * fusion_mtmd_input_chunk_get_tokens_text(const fusion_mtmd_input_chunk * chunk, size_t * n_tokens_output) {
    if (n_tokens_output) {
        *n_tokens_output = chunk ? chunk->tokens.size() : 0;
    }
    return chunk ? chunk->tokens.data() : nullptr;
}

const fusion_mtmd_image_tokens * fusion_mtmd_input_chunk_get_tokens_image(const fusion_mtmd_input_chunk * chunk) {
    return (chunk && chunk->type != FUSION_MTMD_INPUT_CHUNK_TYPE_TEXT) ? &chunk->image_tokens : nullptr;
}

size_t fusion_mtmd_input_chunk_get_n_tokens(const fusion_mtmd_input_chunk * chunk) {
    if (chunk == nullptr) {
        return 0;
    }
    return chunk->type == FUSION_MTMD_INPUT_CHUNK_TYPE_TEXT ? chunk->tokens.size() : chunk->image_tokens.n_tokens;
}

const char * fusion_mtmd_input_chunk_get_id(const fusion_mtmd_input_chunk * chunk) {
    return chunk ? chunk->id.c_str() : "";
}

fusion_model_pos fusion_mtmd_input_chunk_get_n_pos(const fusion_mtmd_input_chunk * chunk) {
    return (fusion_model_pos) fusion_mtmd_input_chunk_get_n_tokens(chunk);
}

fusion_mtmd_input_chunk * fusion_mtmd_input_chunk_copy(const fusion_mtmd_input_chunk * chunk) {
    return chunk ? new fusion_mtmd_input_chunk(*chunk) : nullptr;
}

void fusion_mtmd_input_chunk_free(fusion_mtmd_input_chunk * chunk) {
    delete chunk;
}

fusion_mtmd_input_chunk * fusion_mtmd_input_chunk_get_placeholder(const fusion_mtmd_input_chunk * chunk) {
    if (chunk == nullptr) {
        return nullptr;
    }
    auto * copy = new fusion_mtmd_input_chunk(*chunk);
    copy->placeholder = true;
    return copy;
}

int32_t fusion_mtmd_input_chunk_save(const fusion_mtmd_input_chunk * chunk, char * out_buf, size_t out_len, size_t * expected_out_len) {
    struct header {
        int32_t type;
        int32_t placeholder;
        uint64_t n_tokens;
        uint64_t id_len;
    };
    const size_t need = sizeof(header) + (chunk ? chunk->id.size() : 0);
    if (expected_out_len) {
        *expected_out_len = need;
    }
    if (chunk == nullptr || out_buf == nullptr || out_len < need) {
        return -1;
    }
    header h{(int32_t) chunk->type, chunk->placeholder ? 1 : 0,
             (uint64_t) fusion_mtmd_input_chunk_get_n_tokens(chunk), (uint64_t) chunk->id.size()};
    std::memcpy(out_buf, &h, sizeof(h));
    std::memcpy(out_buf + sizeof(h), chunk->id.data(), chunk->id.size());
    return 0;
}

fusion_mtmd_input_chunk * fusion_mtmd_input_chunk_load(const char * buf, size_t len) {
    struct header {
        int32_t type;
        int32_t placeholder;
        uint64_t n_tokens;
        uint64_t id_len;
    };
    if (buf == nullptr || len < sizeof(header)) {
        return nullptr;
    }
    header h;
    std::memcpy(&h, buf, sizeof(h));
    if (len < sizeof(h) + (size_t) h.id_len) {
        return nullptr;
    }
    auto * chunk = new fusion_mtmd_input_chunk();
    chunk->type = (fusion_mtmd_input_chunk_type) h.type;
    chunk->placeholder = h.placeholder != 0;
    chunk->id.assign(buf + sizeof(h), (size_t) h.id_len);
    if (chunk->type == FUSION_MTMD_INPUT_CHUNK_TYPE_TEXT) {
        chunk->tokens.assign((size_t) h.n_tokens, FUSION_MODEL_TOKEN_NULL);
    } else {
        chunk->image_tokens.n_tokens = (size_t) h.n_tokens;
    }
    return chunk;
}

size_t fusion_mtmd_image_tokens_get_n_tokens(const fusion_mtmd_image_tokens * image_tokens) {
    return image_tokens ? image_tokens->n_tokens : 0;
}
const char * fusion_mtmd_image_tokens_get_id(const fusion_mtmd_image_tokens * image_tokens) {
    return image_tokens ? image_tokens->id.c_str() : "";
}
fusion_model_pos fusion_mtmd_image_tokens_get_n_pos(const fusion_mtmd_image_tokens * image_tokens) {
    return (fusion_model_pos) fusion_mtmd_image_tokens_get_n_tokens(image_tokens);
}
fusion_mtmd_decoder_pos fusion_mtmd_image_tokens_get_decoder_pos(const fusion_mtmd_image_tokens *, fusion_model_pos, size_t) {
    return {};
}

// tokenize (minimal marker split; bitmaps become zero-token image chunks)

int32_t fusion_mtmd_tokenize(const fusion_mtmd_context *, fusion_mtmd_input_chunks * output, const fusion_mtmd_input_text * text, const fusion_mtmd_bitmap * const *, size_t n_bitmaps) {
    if (output == nullptr || text == nullptr || text->text == nullptr) {
        return 2;
    }
    const std::string prompt(text->text, text->text_len);
    const std::string marker = fusion_mtmd_default_marker();
    size_t n_markers = 0;
    for (size_t pos = prompt.find(marker); pos != std::string::npos; pos = prompt.find(marker, pos + marker.size())) {
        n_markers++;
    }
    if (n_markers != n_bitmaps) {
        return 1;
    }
    size_t begin = 0;
    while (true) {
        size_t pos = prompt.find(marker, begin);
        if (pos == std::string::npos) {
            output->entries.emplace_back(make_text_chunk(prompt.substr(begin)));
            break;
        }
        if (pos > begin) {
            output->entries.emplace_back(make_text_chunk(prompt.substr(begin, pos - begin)));
        }
        auto * chunk = new fusion_mtmd_input_chunk();
        chunk->type = FUSION_MTMD_INPUT_CHUNK_TYPE_IMAGE;
        chunk->image_tokens.n_tokens = 0;
        output->entries.emplace_back(chunk);
        begin = pos + marker.size();
    }
    return 0;
}

int32_t fusion_mtmd_tokenize_from_parts(const fusion_mtmd_context *, fusion_mtmd_input_chunks * output, const fusion_mtmd_input_part * const * parts, size_t n_parts, bool) {
    if (output == nullptr || parts == nullptr) {
        return 2;
    }
    for (size_t i = 0; i < n_parts; i++) {
        if (parts[i] == nullptr) {
            return 1;
        }
        if (parts[i]->text != nullptr) {
            output->entries.emplace_back(make_text_chunk(std::string(parts[i]->text->text, parts[i]->text->text_len)));
        } else if (parts[i]->bitmap != nullptr) {
            auto * chunk = new fusion_mtmd_input_chunk();
            chunk->type = FUSION_MTMD_INPUT_CHUNK_TYPE_IMAGE;
            output->entries.emplace_back(chunk);
        } else {
            return 1;
        }
    }
    return 0;
}

// batch / encode (stubs)

int32_t fusion_mtmd_encode_chunk(fusion_mtmd_context *, const fusion_mtmd_input_chunk *) { return 1; }
float * fusion_mtmd_get_output_embd(fusion_mtmd_context *) { return nullptr; }
fusion_mtmd_batch * fusion_mtmd_batch_init(fusion_mtmd_context *) { return new fusion_mtmd_batch(); }
void fusion_mtmd_batch_free(fusion_mtmd_batch * batch) { delete batch; }
int32_t fusion_mtmd_batch_add_chunk(fusion_mtmd_batch *, const fusion_mtmd_input_chunk *) { return 1; }
int32_t fusion_mtmd_batch_encode(fusion_mtmd_batch *) { return 1; }
float * fusion_mtmd_batch_get_output_embd(fusion_mtmd_batch *, const fusion_mtmd_input_chunk *) { return nullptr; }
int32_t fusion_mtmd_batch_max_tokens(const fusion_mtmd_batch *) { return 0; }

void fusion_mtmd_log_set(fusion_tensor_log_callback, void *) {}

fusion_mtmd_caps fusion_mtmd_get_cap_from_file(const char *) {
    return {};
}

fusion_mtmd_memory_usage fusion_mtmd_get_memory_usage(const char *, fusion_mtmd_context_params) {
    fusion_mtmd_memory_usage usage;
    usage.image_max_tokens = -1;
    usage.use_non_causal = false;
    return usage;
}

// audio stream (stubs)

fusion_mtmd_audio_stream_params fusion_mtmd_audio_stream_params_default() {
    return {};
}
fusion_mtmd_audio_stream * fusion_mtmd_audio_stream_init(fusion_mtmd_context *, fusion_mtmd_audio_stream_params) { return nullptr; }
void fusion_mtmd_audio_stream_free(fusion_mtmd_audio_stream *) {}
int32_t fusion_mtmd_audio_stream_push(fusion_mtmd_audio_stream *, const float *, size_t) { return 1; }
int32_t fusion_mtmd_audio_stream_flush(fusion_mtmd_audio_stream *, bool) { return 1; }
int32_t fusion_mtmd_audio_stream_step(fusion_mtmd_audio_stream *, fusion_model_token) { return -2; }
const float * fusion_mtmd_audio_stream_get_output_embd(const fusion_mtmd_audio_stream *) { return nullptr; }
bool fusion_mtmd_audio_stream_is_seq_start(const fusion_mtmd_audio_stream *) { return false; }
int64_t fusion_mtmd_audio_stream_get_n_rows(const fusion_mtmd_audio_stream *) { return 0; }
int64_t fusion_mtmd_audio_stream_get_n_rows_flushed(const fusion_mtmd_audio_stream *) { return 0; }

// audio generation (stubs)

fusion_mtmd_gen_audio_info fusion_mtmd_gen_audio_get_info(const fusion_mtmd_context *) {
    return {};
}
const char * fusion_mtmd_gen_audio_voice_name(const fusion_mtmd_context *, int32_t) { return nullptr; }
int32_t fusion_mtmd_gen_audio_g2p(const fusion_mtmd_context *, const char *, char * buf, size_t buf_size) {
    if (buf != nullptr && buf_size > 0) {
        buf[0] = '\0';
    }
    return -1;
}
fusion_mtmd_bitmap * fusion_mtmd_gen_audio_get_voice(const fusion_mtmd_context *, const char *) { return nullptr; }

// helpers (stubs)

fusion_mtmd_helper_video_init_params fusion_mtmd_helper_video_init_params_default() {
    return {};
}
fusion_mtmd_helper_init_opt fusion_mtmd_helper_init_opt_default() {
    return {};
}
void fusion_mtmd_helper_log_set(fusion_tensor_log_callback, void *) {}
fusion_mtmd_helper_bitmap_wrapper fusion_mtmd_helper_bitmap_init_from_file(const fusion_mtmd_context *, const char *, bool, fusion_mtmd_helper_init_opt) {
    return {};
}
fusion_mtmd_helper_bitmap_wrapper fusion_mtmd_helper_bitmap_init_from_buf(const fusion_mtmd_context *, const unsigned char *, size_t, bool, fusion_mtmd_helper_init_opt) {
    return {};
}
int32_t fusion_mtmd_helper_get_media_meta(const unsigned char *, size_t, fusion_mtmd_helper_init_opt, fusion_mtmd_helper_media_meta *) {
    return 1;
}
fusion_mtmd_helper_resampler * fusion_mtmd_helper_resampler_init(int32_t, int32_t) { return nullptr; }
void fusion_mtmd_helper_resampler_free(fusion_mtmd_helper_resampler *) {}
int64_t fusion_mtmd_helper_resampler_process(fusion_mtmd_helper_resampler *, const float *, size_t, const float **) { return -1; }

size_t fusion_mtmd_helper_get_n_tokens(const fusion_mtmd_input_chunks * chunks) {
    size_t total = 0;
    for (size_t i = 0; i < fusion_mtmd_input_chunks_size(chunks); i++) {
        total += fusion_mtmd_input_chunk_get_n_tokens(fusion_mtmd_input_chunks_get(chunks, i));
    }
    return total;
}

fusion_model_pos fusion_mtmd_helper_get_n_pos(const fusion_mtmd_input_chunks * chunks) {
    fusion_model_pos total = 0;
    for (size_t i = 0; i < fusion_mtmd_input_chunks_size(chunks); i++) {
        total += fusion_mtmd_input_chunk_get_n_pos(fusion_mtmd_input_chunks_get(chunks, i));
    }
    return total;
}

int32_t fusion_mtmd_helper_decode_image_chunk(fusion_mtmd_context *, fusion_model_context *, const fusion_mtmd_input_chunk *, float *, fusion_model_pos, fusion_model_seq_id, int32_t, fusion_model_pos *, fusion_mtmd_helper_post_decode_callback, void *) {
    return -1;
}

fusion_mtmd_helper_cap fusion_mtmd_helper_get_capabilities(const fusion_model * model, const fusion_mtmd_context *) {
    fusion_mtmd_helper_cap cap;
    if (model != nullptr) {
        // A loaded text model supports chat/completions and text
        // generation in the tiny runtime; no multimodal capability is
        // claimed (there is no mmproj wired into the server shim).
        cap.chat = true;
        cap.text_gen = true;
    }
    return cap;
}

void fusion_mtmd_helper_video_free(fusion_mtmd_helper_video * video) { delete video; }

struct fusion_mtmd_helper_gen_audio {};

fusion_mtmd_helper_gen_audio_inp fusion_mtmd_helper_gen_audio_inp_default() {
    return {};
}
fusion_mtmd_helper_gen_audio * fusion_mtmd_helper_gen_audio_init(fusion_model_context *, fusion_mtmd_context *) { return nullptr; }
void fusion_mtmd_helper_gen_audio_free(fusion_mtmd_helper_gen_audio * ctx) { delete ctx; }
void fusion_mtmd_helper_gen_audio_reset(fusion_mtmd_helper_gen_audio *) {}
int32_t fusion_mtmd_helper_gen_audio_max_frames(const fusion_mtmd_helper_gen_audio *) { return 0; }
int32_t fusion_mtmd_helper_gen_audio_set_input(fusion_mtmd_helper_gen_audio *, const fusion_mtmd_helper_gen_audio_inp *) { return 1; }
int32_t fusion_mtmd_helper_gen_audio_step_prompt(fusion_mtmd_helper_gen_audio *, int32_t) { return -1; }
int32_t fusion_mtmd_helper_gen_audio_step_gen(fusion_mtmd_helper_gen_audio *, fusion_model_token, const float *, const float ** h_state_out, bool * out_stop) {
    if (h_state_out) {
        *h_state_out = nullptr;
    }
    if (out_stop) {
        *out_stop = true;
    }
    return -1;
}
bool fusion_mtmd_helper_gen_audio_next_is_text(fusion_mtmd_helper_gen_audio *) { return false; }
const fusion_model_logit_bias * fusion_mtmd_helper_gen_audio_get_logit_bias(fusion_mtmd_helper_gen_audio *, size_t * n_bias) {
    if (n_bias) {
        *n_bias = 0;
    }
    return nullptr;
}
int32_t fusion_mtmd_helper_audio_stream_get_logit_bias(const fusion_mtmd_context *, const fusion_model *, fusion_model_logit_bias *, int32_t) { return 0; }
int32_t fusion_mtmd_helper_gen_audio_get_output(fusion_mtmd_helper_gen_audio *, int32_t * out_sample_rate, const char ** out_data, size_t * out_data_len, int64_t * out_n_samples) {
    if (out_sample_rate) {
        *out_sample_rate = 0;
    }
    if (out_data) {
        *out_data = nullptr;
    }
    if (out_data_len) {
        *out_data_len = 0;
    }
    if (out_n_samples) {
        *out_n_samples = 0;
    }
    return -1;
}
int32_t fusion_mtmd_helper_gen_audio_flush(fusion_mtmd_helper_gen_audio *) { return -1; }
