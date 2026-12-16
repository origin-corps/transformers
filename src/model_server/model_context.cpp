// Adapted from the pinned upstream model-server sources (tools/server/server-context.cpp @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#include "model_context.h"
#include <atomic>
#include <thread>
#include "model_shim_misc.h"
#include "model_chat.h"
#include "model_common.h"
#include "model_decision.h"
#include "model_http.h"
#include "model_task.h"
#include "model_queue.h"
#include "model_realtime.h"
#include "model_schema.h"
#include "model_slot_sched.h"
#include "model_stream.h"
#include "quant/server_kv_paging.h" // paged-KV block accounting (alternatives closure)

#include "model_shim_misc.h"
#include "model_shim_common.h"
#include "model_shim_misc.h"
#include "model_shim_runtime.h"
#include "model_shim_runtime.h" // staging API: fusion_model_get_embeddings_pool_span
#include "model_shim_log.h"
#include "model_shim_sampling.h" // fusion_common_init_sampler_from_model (GGUF sampling-meta defaults)
#include "model_shim_misc.h"
#include "model_shim_mtmd.h"
#include "model_shim_mtmd.h"
#include "model_shim_misc.h"

#include <algorithm>
#include <cstddef>
#include <cinttypes>
#include <deque>
#include <exception>
#include <memory>
#include <filesystem>
#include <random>
#include <utility>
#include <fstream>

// fix problem with std::min and std::max
#if defined(_WIN32)
#define FUSION_SERVER_WIN32_LEAN_AND_MEAN
#ifndef FUSION_SERVER_NOMINMAX
#   define FUSION_SERVER_NOMINMAX
#endif
#include <windows.h>
#endif

constexpr int HTTP_POLLING_SECONDS = 1;

static fusion_common_speculative_output_limits fusion_server_output_limits(const fusion_common_params & params) {
    if (!params.mmproj.path.empty()) {
        const auto mcaps = fusion_mtmd_get_cap_from_file(params.mmproj.path.c_str());
        if (mcaps.gen_audio) {
            // some TTS models decode with embeddings output for the whole batch
            return { params.n_batch, params.n_batch };
        }
    }

    if (params.embedding ||
            (params.pooling_type != FUSION_MODEL_POOLING_TYPE_UNSPECIFIED && params.pooling_type != FUSION_MODEL_POOLING_TYPE_NONE)) {
        return { params.n_batch, 1 };
    }

    auto result = fusion_common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, fusion_common_speculative_n_max(&params.speculative));

    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);
    return result;
}

// a checkpoint restore dropped tokens the target had accepted - re-accept them rather than verify again
static std::vector<fusion_model_token> fusion_server_accept_replay(
        fusion_common_sampler * smpl,
        fusion_model_context * ctx,
        const std::vector<int32_t> & idxs,
        const fusion_model_tokens & draft) {
    FUSION_TENSOR_ASSERT(idxs.size() == draft.size() + 1);

    std::vector<fusion_model_token> result;
    result.reserve(idxs.size());

    for (size_t i = 0; i < draft.size(); ++i) {
        // the token is discarded - the call is what advances the sampler over this position
        fusion_common_sampler_sample(smpl, ctx, idxs[i]);
        fusion_common_sampler_accept(smpl, draft[i], true);
        result.push_back(draft[i]);
    }

    const fusion_model_token id = fusion_common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    fusion_common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// synthetic draft verification for benchmarking - accept draft tokens at random instead of by match with the target
// on replay the draft was already accepted before a context checkpoint restore, so repeat the same decisions
static std::vector<fusion_model_token> fusion_server_sample_and_accept_synth(
        fusion_common_sampler * smpl,
        fusion_model_context * ctx,
        const std::vector<int32_t> & idxs,
        const fusion_model_tokens & draft,
        const std::vector<double> & synth_probs,
        std::mt19937 & rng,
        bool is_replay) {
    FUSION_TENSOR_ASSERT(idxs.size() == draft.size() + 1);
    FUSION_TENSOR_ASSERT(synth_probs.size() >= draft.size());

    std::vector<fusion_model_token> result;
    result.reserve(idxs.size());

    const fusion_model_vocab * vocab = fusion_model_model_get_vocab(fusion_model_get_model(ctx));
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < draft.size(); ++i) {
        const fusion_model_token id = fusion_common_sampler_sample(smpl, ctx, idxs[i]);
        const bool accept = is_replay || dist(rng) < synth_probs[i];
        // do not accept a drafted EOG token - it would end the generation early
        // on replay the last token is from the target and can be EOG, so skip this check
        if (accept && (is_replay || !fusion_model_vocab_is_eog(vocab, draft[i]))) {
            // synthetic draft tokens do not advance grammar or reasoning state
            // the last replay token is from the target and must advance both
            const bool is_replay_target = is_replay && i + 1 == draft.size();
            fusion_common_sampler_accept(smpl, draft[i], is_replay_target);
            result.push_back(draft[i]);
            continue;
        }

        fusion_common_sampler_accept(smpl, id, true);
        result.push_back(id);
        return result;
    }

    const fusion_model_token id = fusion_common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    fusion_common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// state diagram: (pinned upstream reference)
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for parent slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
};

struct fusion_server_slot; // forward declaration

struct fusion_server_batch {
    fusion_common_batch view; // the rendered sub-batch [off, off + n_tokens), see render()

    struct token {
        int32_t id_slot;
        fusion_model_token token;
        std::array<fusion_model_pos, FUSION_TENSOR_MROPE_SECTIONS> pos; // only pos[0] is used for text tokens
        bool output;
        bool is_prompt; // for stats tracking
        int32_t span = 0;
        int32_t span_type = 0;
        int32_t attn_scope = 0;
        int32_t i_embd = -1; // row in embd, -1 if this is a token
    };
    std::vector<token> tokens;
    int32_t n_tokens_alloc = 0;
    int32_t n_embd = 0;

    // track if given slot can be batched with slots already in the batch
    fusion_server_slot * slot_batched = nullptr;

    // embedding entries, they can be mixed with tokens if the context supports it
    std::vector<float> embd; // n_embd per row

    // aLoRA temporary-disable state for this batch: the adapter at
    // alora_disabled_id runs at scale 0 until its invocation point, then
    // alora_scale (> 0) is restored. -1 = nothing disabled (E-080).
    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    bool alora_is_disabled() const { return alora_scale > 0.0f; }

    void alora_disable(size_t idx, float scale) {
        alora_disabled_id = idx;
        alora_scale       = scale;
    }

    void alora_reenable() {
        alora_scale = -1.0f;
    }

    void init(fusion_model_context * ctx, int32_t n_tokens_alloc, int32_t n_embd) {
        this->n_tokens_alloc = n_tokens_alloc;
        this->n_embd = n_embd;
        view = fusion_common_batch(ctx);
        tokens.reserve(n_tokens_alloc);
    }

    bool add(int32_t id_slot, fusion_model_token token, fusion_model_pos pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, token, { pos, 0, 0, 0 }, output, is_prompt });
        return true;
    }

    // embd_in has n_embd values, pos has FUSION_TENSOR_MROPE_SECTIONS values
    bool add_embd(int32_t id_slot, const float * embd_in, const fusion_model_pos * pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, FUSION_MODEL_TOKEN_NULL, { pos[0], pos[1], pos[2], pos[3] }, output, is_prompt });
        tokens.back().i_embd = (int32_t) (embd.size() / n_embd);
        embd.insert(embd.end(), embd_in, embd_in + n_embd);
        return true;
    }

    bool has_embd() const {
        return !embd.empty();
    }

    void clear() {
        tokens.clear();
        embd.clear();
        view.clear();
        slot_batched      = nullptr;
        alora_scale       = -1.0f;
        alora_disabled_id = 0;
    }

    int32_t size() const {
        return (int32_t)tokens.size();
    }

    // remove the entries after the first n
    void truncate(int32_t n) {
        FUSION_TENSOR_ASSERT(n >= 0 && n <= size());
        for (int32_t i = n; i < size(); i++) {
            if (tokens[i].i_embd >= 0) {
                embd.resize((size_t) tokens[i].i_embd * n_embd);
                break;
            }
        }
        tokens.resize(n);
    }

    void set_output(int32_t idx, bool output) {
        FUSION_TENSOR_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].output = output;
    }

    void set_span(int32_t idx, int32_t span, int32_t type) {
        FUSION_TENSOR_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].span      = span;
        tokens[idx].span_type = type;
    }

    void set_attn_scope(int32_t idx, int32_t scope) {
        FUSION_TENSOR_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].attn_scope = scope;
    }

    // render the sub-batch [off, off + n_tokens) into view, index i in view is index off + i here
    void fusion_server_render(int32_t off, int32_t n_tokens) {
        FUSION_TENSOR_ASSERT(off >= 0 && off < size());
        FUSION_TENSOR_ASSERT(n_tokens > 0 && off + n_tokens <= size());

        view.clear();
        for (int32_t i = off; i < off + n_tokens; i++) {
            const auto & t = tokens[i];
            if (t.i_embd >= 0) {
                view.add_embd({ embd.data() + (size_t) t.i_embd * n_embd, 1, (size_t) n_embd }, t.pos.data(), t.id_slot, t.output);
            } else {
                view.add(t.token, t.pos[0], t.id_slot, t.output);
            }
            view.tokens.back().span       = t.span;
            view.tokens.back().span_type  = t.span_type;
            view.tokens.back().attn_scope = t.attn_scope;
        }
    }
};

struct fusion_server_slot {
    int id;

    fusion_model_context * ctx_tgt = nullptr;
    fusion_model_context * ctx_dft = nullptr;

    fusion_common_memory mem;

    // multimodal
    fusion_mtmd_context * mctx = nullptr;
    fusion_mtmd::batch_ptr mbatch = nullptr;

    struct tts_ctx {
        fusion_mtmd_helper::gen_audio ctx;
        std::vector<float> h_state_prompt; // the first h_state after step_prompt done
        const float * h_state;
        fusion_model_token   sampled;
        int32_t       n_decoded;
        bool          stop;
        bool is_supported() const {
            return ctx.valid();
        }
        void reset() {
            ctx.reset();
            h_state_prompt.clear();
            h_state   = nullptr;
            sampled   = FUSION_MODEL_TOKEN_NULL;
            n_decoded = 0;
            stop      = false;
        }
    };
    tts_ctx tts;

    // speculative decoding
    fusion_common_speculative * spec;

    fusion_model_tokens spec_draft;

    // draft candidates per token in spec_draft; only draft-simple and draft-mtp fill it
    std::vector<std::vector<fusion_model_token_data>> spec_draft_q;
    fusion_model_tokens spec_prompt;
    std::vector<int32_t> spec_i_batch;
    fusion_common_prompt_checkpoint spec_ckpt;
    bool spec_is_replay = false;
    std::mt19937 spec_synth_rng;

    // NOT-IMPLEMENTED-TRACKED[E-068]: no task_results_state type exists in
    // tree; moving generated/has_new_line/etc. needs that new state type
    // plus a sweep of all slot access sites - blocked on the type design,
    // not a mechanical rename.
    //       see (pinned upstream reference)
    std::unique_ptr<const fusion_server_task> task;
    std::unique_ptr<const fusion_server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // generation props
    int32_t n_ctx   = 0;  // context size per slot
    int32_t n_keep  = 0;
    int32_t i_batch = -1;

    // effective generation limit for the current task, -1 means unlimited
    int32_t n_predict_max = -1;

    size_t last_nl_pos = 0;

    // indent-scan cache for the current line (E-076): scanning resumes at
    // indent_scan_pos instead of recounting the line prefix on every token
    size_t indent_scan_nl  = 0; // last_nl_pos this cache belongs to
    size_t indent_scan_pos = 0; // first not-yet-scanned index (>= indent_scan_nl)
    int    indent_scan_cnt = 0; // whitespace counted up to indent_scan_pos

    fusion_common_chat_input generated;
    std::string  debug_generated_text;
    fusion_model_tokens generated_tokens;
    size_t n_sent_text = 0; // number of sent text character (i.e. handle partial UTF-8 on streaming)

    std::vector<fusion_server_completion_token_output> generated_token_probs;

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;

    fusion_server_stop_type stop;

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    fusion_server_prompt prompt;

    bool prompt_save(fusion_server_prompt_cache & prompt_cache) const {
        if (prompt.tokens.size() == 0) {
            return false;
        }

        const int64_t t_start = fusion_tensor_time_us();

        const size_t cur_size_tgt =           fusion_model_state_seq_get_size_ext(ctx_tgt, id, FUSION_MODEL_STATE_SEQ_FLAGS_NONE);
        const size_t cur_size_dft = ctx_dft ? fusion_model_state_seq_get_size_ext(ctx_dft, id, FUSION_MODEL_STATE_SEQ_FLAGS_NONE) : 0;

        const size_t cur_size = cur_size_tgt + cur_size_dft;

        FUSION_SRV_TRC(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
                (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0));

        auto * cur = prompt_cache.fusion_server_alloc(prompt, cur_size_tgt, cur_size_dft);
        if (cur == nullptr) {
            return false;
        }

        const size_t n_tgt = fusion_model_state_seq_get_data_ext(ctx_tgt, cur->data.main.data(), cur_size_tgt, id, FUSION_MODEL_STATE_SEQ_FLAGS_NONE);
        const size_t n_dft = ctx_dft ? fusion_model_state_seq_get_data_ext(ctx_dft, cur->data.drft.data(), cur_size_dft, id, FUSION_MODEL_STATE_SEQ_FLAGS_NONE) : 0;
        if (n_tgt != cur_size_tgt || n_dft != cur_size_dft) {
            FUSION_SLT_ERR(*this, "%s", "failed to save complete prompt state\n");
            prompt_cache.states.pop_back();
            return false;
        }

        FUSION_SLT_TRC(*this, "prompt cache save took %.2f ms\n", (fusion_tensor_time_us() - t_start) / 1000.0);

        return true;
    }

    bool prompt_load(fusion_server_prompt_cache & prompt_cache, const fusion_server_tokens & tokens, const std::vector<fusion_common_adapter_lora_info> & lora_new) {
        bool res = prompt_cache.load(prompt, tokens, lora_new, ctx_tgt, ctx_dft, id);
        if (!res) {
            FUSION_SLT_WRN(*this, "%s", "failed to load prompt from cache\n");
        }

        return res;
    }

    void prompt_clear() {
        FUSION_SLT_TRC(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        mem.seq_rm(id, -1, -1);

        prompt.clear();
    }

    std::vector<fusion_common_adapter_lora_info> fusion_server_lora;
    int32_t alora_invocation_start = -1;

    // sampling
    fusion_server_json json_schema;

    fusion_common_sampler_ptr smpl;

    fusion_model_token sampled; // in speculative mode, this is the last accepted token

    // for TTS models, this is the embd generated from prev step, decode this to generate next hidden state
    // corresponding to one token position (size = n_embd)
    // for realtime transcription, these are the rows from the last audio stream step (size = n_rows * n_embd)
    std::vector<float> inp_embd;

    // realtime transcription, see SERVER_TASK_TYPE_TRANSCRIBE_RT
    fusion_mtmd::audio_stream_ptr audio_stream;
    bool audio_wait = false; // the stream needs more audio before it can produce rows
    std::deque<int64_t> audio_commit_rows; // end row of each non-final commit not yet completed

    // realtime conversation, see SERVER_TASK_TYPE_REALTIME
    std::unique_ptr<fusion_server_realtime_slot> rt;

    fusion_server_slot_stats stats;

    // accepted tokens per draft position
    // not in server_slot_stats to avoid copying to every task result
    std::vector<uint64_t> n_accepted_per_pos;

    std::function<void(int /* id_slot */)>   callback_on_release;
    std::function<void(const fusion_server_slot &)> callback_on_reset; // called before reset()

    // this is for printing timings with slot progress, not part of metrics
    int64_t t_print_last = 0;
    int32_t n_gen_last = 0;

    void reset() {
        FUSION_SLT_DBG(*this, "%s", "\n");

        spec_is_replay = false;

        last_nl_pos    = 0;
        indent_scan_nl = 0;
        indent_scan_pos = 0;
        indent_scan_cnt = 0;
        generated      = {};
        has_new_line   = false;
        truncated      = false;
        stop           = FUSION_SERVER_STOP_TYPE_NONE;
        stopping_word  = "";
        n_sent_text    = 0;

        if (can_speculate()) {
            spec_draft.clear();
            spec_i_batch.clear();
            spec_ckpt.clear();
        }
        generated_tokens.clear();
        generated_token_probs.clear();
        json_schema = fusion_server_json();

        task_prev = std::move(task);
        task.reset();

        // note: callback_on_reset() must have run before this, see release()
        stats = {};
        n_accepted_per_pos.clear();

        n_predict_max = -1;

        fusion_model_set_sampler(ctx_tgt, id, nullptr);

        // clear alora start
        alora_invocation_start = -1;

        // clear multimodal state
        mbatch.reset();

        tts.reset();

        audio_stream.reset();
        audio_wait = false;
        audio_commit_rows.clear();
        inp_embd.clear();
        rt.reset();
    }

    void init_sampler() const {
        fusion_common_sampler_reset(smpl.get());

        if (!task->fusion_server_need_sampling()) {
            return;
        }

        const int64_t t_start = fusion_tensor_time_us();

        int n_text = 0;

        for (int i = 0; i < (int) prompt.tokens.size(); i++) {
            const fusion_model_token id = prompt.tokens[i];

            if (id != FUSION_MODEL_TOKEN_NULL) {
                fusion_common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        FUSION_SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
                (fusion_tensor_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    bool fusion_server_need_embd() const {
        FUSION_TENSOR_ASSERT(task);
        return task->fusion_server_need_embd();
    }

    bool can_split() const {
        FUSION_TENSOR_ASSERT(task);
        // a decision over a non-causal context reads the whole prompt in one batch
        if (task->type == FUSION_SERVER_TASK_TYPE_DECISION && !fusion_model_get_causal_attn(ctx_tgt)) {
            return false;
        }
        // MTP supports splitting - uses task->need_embd() not need_embd()
        if (!task->fusion_server_need_embd()) {
            return true;
        }
        // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
        if (!fusion_model_get_memory(ctx_tgt)) {
            return false;
        }
        // context can be chunked/split if the pooling type is LAST
        const auto pooling = fusion_model_get_pooling_type(ctx_tgt);
        if (pooling == FUSION_MODEL_POOLING_TYPE_LAST) {
            return true;
        }
        // causal rerankers read the last token and have a KV cache, so they can also be chunked/split.
        if (pooling == FUSION_MODEL_POOLING_TYPE_RANK && fusion_model_get_causal_attn(ctx_tgt)) {
            return true;
        }
        // a decision task reads its outputs from the last batch
        if (task->type == FUSION_SERVER_TASK_TYPE_DECISION) {
            return true;
        }
        return false;
    }

    // set the span and attn scope of the last entry from prompt token i
    void set_batch_decision(fusion_server_batch & batch, int32_t i) const {
        const auto & fusion_server_decision = task->fusion_server_decision;
        if (!fusion_server_decision.span.empty() && fusion_server_decision.span[i] != 0) {
            batch.set_span(batch.size() - 1, fusion_server_decision.span[i], fusion_server_decision.span_types[fusion_server_decision.span[i] - 1]);
        }
        if (!fusion_server_decision.attn_scope.empty()) {
            batch.set_attn_scope(batch.size() - 1, fusion_server_decision.attn_scope[i]);
        }
    }

    bool can_batch_with(fusion_server_slot & other_slot) const {
        FUSION_TENSOR_ASSERT(task);

        // a joint decision head reads the whole batch
        if (!task->fusion_server_decision.span.empty() || !other_slot.task->fusion_server_decision.span.empty()) {
            return false;
        }

        // lfm3 d1 has no memory, its prompt is read as one flat ubatch and the short convs would mix the sequences
        // NOT-IMPLEMENTED-TRACKED[E-069]: sequence-dimension batching needs
        // unequal-length ubatches in the executor; until that surface
        // exists these slots must not batch (current behavior).
        if (task->fusion_server_decision.no_batching || other_slot.task->fusion_server_decision.no_batching) {
            return false;
        }

        return task->type == other_slot.task->type
            && inp_embd.size() == other_slot.inp_embd.size()
            && fusion_server_are_lora_equal(fusion_server_lora, other_slot.fusion_server_lora);
    }

    // returns -1 if the generation is limitless
    int32_t n_remaining() const {
        return n_predict_max == -1 ? -1 : n_predict_max - (int32_t) stats.n_gen;
    }

    bool has_budget() const {
        return n_predict_max == -1 || n_remaining() > 0;
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_speculate() const {
        return !!spec;
    }

    // at temp 0 both p and q are point masses, so rejection is the same as sample-and-match
    bool use_spec_rejection() const {
        return task && task->params.sampling.temp > 0.0f;
    }

    void add_token(const fusion_server_completion_token_output & token) {
        if (!is_processing()) {
            FUSION_SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    int get_n_draft_max() const {
        FUSION_TENSOR_ASSERT(task);

        if (!can_speculate()) {
            return 0;
        }

        // determine the max draft that fits the current slot state
        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts
        int n_draft_max = n_ctx - prompt.n_tokens() - 2;

        if (n_remaining() > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining() - 1);
        }

        FUSION_SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        return n_draft_max;
    }

    // add sampled token of this slot to the batch, optionally add the speculative draft tokens if any
    void handle_last_sampled_token(fusion_server_batch & batch) {
        bool add_ok = true;
        // the audio stream has no token before the first step, track the position with a dummy token
        const fusion_model_token tok_track = sampled == FUSION_MODEL_TOKEN_NULL ? 0 : sampled;
        if (spec_draft.empty()) {
            // no speculative decoding
            i_batch = batch.size();

            if (!inp_embd.empty()) {
                const int32_t n_rows = (int32_t) inp_embd.size() / batch.n_embd;
                FUSION_TENSOR_ASSERT((int32_t) inp_embd.size() == n_rows * batch.n_embd);
                i_batch = batch.size() + n_rows - 1;
                for (int32_t i = 0; i < n_rows; i++) {
                    // text embeddings broadcast the same position across the M-RoPE sections
                    const fusion_model_pos p = prompt.tokens.fusion_server_pos_next();
                    const fusion_model_pos pos[FUSION_TENSOR_MROPE_SECTIONS] = { p, p, p, 0 };
                    add_ok &= batch.add_embd(id, inp_embd.data() + (size_t) i * batch.n_embd, pos, i == n_rows - 1, false);
                    if (i < n_rows - 1) {
                        prompt.tokens.push_back(tok_track);
                    }
                }
                if (audio_stream) {
                    inp_embd.clear(); // rows are consumed, the next step produces new ones
                }
            } else {
                add_ok &= batch.add(id, sampled, prompt.tokens.fusion_server_pos_next(), true, false);
            }

            FUSION_SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                    sampled, n_ctx, prompt.n_tokens(), truncated);
        } else {
            FUSION_SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.fusion_server_pos_next());

            FUSION_TENSOR_ASSERT(spec_i_batch.empty());

            spec_i_batch.push_back(batch.size());
            for (size_t i = 0; i < spec_draft.size(); i++) {
                spec_i_batch.push_back(batch.size() + i + 1);
            }

            auto pos0 = prompt.tokens.fusion_server_pos_next();

            add_ok &= batch.add(id, sampled, pos0++, true, false);
            for (auto token : spec_draft) {
                add_ok &= batch.add(this->id, token, pos0++, true, false);
            }
        }

        FUSION_TENSOR_ASSERT(add_ok && "batch must be large enough to hold the sampled and draft tokens");

        prompt.tokens.push_back(tok_track);
        prompt.tokens.insert(spec_draft);
    }

    void fusion_server_release() {
        if (is_processing()) {
            FUSION_TENSOR_ASSERT(task);

            FUSION_SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            t_last_used = fusion_tensor_time_us();

            state = SLOT_STATE_IDLE;

            // do not keep context of the child slots - the parent's context is enough
            // nor of the stateless slots - no task ever reuses it
            if (task->fusion_server_is_child() || task->fusion_server_is_stateless() || audio_stream || task->type == FUSION_SERVER_TASK_TYPE_REALTIME) {
                prompt_clear();
            }

            // mtmd_helper always re-eval the whole prompt
            if (task->type == FUSION_SERVER_TASK_TYPE_TTS) {
                prompt_clear();
            }

            callback_on_reset(*this);

            reset();

            callback_on_release(id);
        }
    }

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        FUSION_TENSOR_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            if (word.empty()) {
                continue;
            }

            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = fusion_common_string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = FUSION_SERVER_STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings_tg() {
        if (stats.n_gen < 100) {
            return;
        }

        const int64_t t_now = fusion_tensor_time_us();

        if (t_now - t_print_last < 3*1000*1000) {
            return;
        }

        const double n_gen_second     = stats.fusion_server_n_gen_tps();
        const double n_gen_second_win = 1e6 / (t_now - t_print_last) * (stats.n_gen - n_gen_last);

        t_print_last = t_now;
        n_gen_last = stats.n_gen;

        FUSION_SLT_INF(*this, "n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s\n", (int) stats.n_gen, n_gen_second, n_gen_second_win);
    }

    void print_timings_pp() const {
        const double t_prompt_total = stats.fusion_server_t_prompt_ms();

        if (t_prompt_total < 3000.0) {
            return;
        }

        const double n_prompt_second = stats.fusion_server_n_prompt_tps();
        const double f_progress = task->n_tokens() > 0 ? (double) prompt.n_tokens() / task->n_tokens() : 0.0;

        FUSION_SLT_INF(*this, "prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
                (int) stats.n_prompt_processed, f_progress, t_prompt_total / 1e3, n_prompt_second);
    }

    void print_timings() const {
        const double t_prompt_total = stats.fusion_server_t_prompt_ms();
        const double t_gen_total    = stats.fusion_server_t_gen_ms();

        const double t_prompt        = stats.fusion_server_t_prompt_per_token_ms();
        const double n_prompt_second = stats.fusion_server_n_prompt_tps();

        const double t_gen        = stats.fusion_server_t_gen_per_token_ms();
        const double n_gen_second = stats.fusion_server_n_gen_tps();

        FUSION_SLT_INF(*this,
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_prompt_total, (int) stats.n_prompt_processed, t_prompt, n_prompt_second);

        FUSION_SLT_INF(*this,
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_gen_total, (int) stats.n_gen, t_gen, n_gen_second);

        FUSION_SLT_INF(*this,
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_total + t_gen_total, (int) (stats.n_prompt_processed + stats.n_gen));

        FUSION_SLT_INF(*this,
                "   graphs reused = %10d\n",
                fusion_model_perf_context(ctx_tgt).n_reused);

        FUSION_SLT_INF(*this,
                "  graph reallocs = %10d    / %5d        (same size) / (changed size)\n",
                fusion_model_perf_context(ctx_tgt).n_reallocs_same, fusion_model_perf_context(ctx_tgt).n_reallocs_diff);

        const int32_t n_draft_total       = stats.n_draft_tokens;
        const int32_t n_draft_accepted    = stats.n_draft_accepted;
        const int32_t n_draft_verif_steps = stats.n_draft_verif_steps;

        if (n_draft_total > 0) {
            const float  draft_ratio  = (float) n_draft_accepted / n_draft_total;
            const double mean_acc_len = n_draft_verif_steps > 0 ? 1.0 + (double) n_draft_accepted / (double) n_draft_verif_steps : 1.0;

            std::string acceptance_rates_per_pos;
            if (n_draft_verif_steps > 0) {
                for (size_t i = 0; i < n_accepted_per_pos.size(); ++i) {
                    if (i > 0) {
                        acceptance_rates_per_pos += ", ";
                    }
                    acceptance_rates_per_pos += fusion_common_string_format("%.3f", (double) n_accepted_per_pos[i] / (double) n_draft_verif_steps);
                }
            }

            FUSION_SLT_INF(*this,
                    "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f\n",
                    draft_ratio, n_draft_accepted, n_draft_total, mean_acc_len);
            FUSION_SLT_TRC(*this,
                    "     acc per pos = (%s)\n", acceptance_rates_per_pos.c_str());
        }

        fusion_common_speculative_print_stats(spec);
    }

    fusion_server_json fusion_server_to_json(bool only_metrics = false) const {
        fusion_server_json res;

        res = {
            {"id",            id},
            {"n_ctx",         n_ctx},
            {"speculative",   can_speculate()},
            {"is_processing", is_processing()},
        };

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size();
            res["n_prompt_tokens_processed"] = stats.n_prompt_processed;
            res["n_prompt_tokens_cache"]     = stats.n_prompt_cached;
            res["params"] = ptask->params.fusion_server_to_json(only_metrics);
            res["next_token"] = fusion_server_json::array({
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining()},
                    {"n_decoded",      stats.n_gen},
                }
            });

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.fusion_server_detokenize(ctx_tgt, true);
                res["generated"] = generated.empty() ? debug_generated_text : generated.text;
            }
        }

        return res;
    }

    // the other slot continues from the tokens processed so far
    void copy_prompt_to(fusion_server_slot & other) const {
        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.prompt = prompt.clone();
    }

    void copy_state_to(fusion_server_slot & other) const {
        FUSION_TENSOR_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.i_batch = i_batch;

        other.stats = stats;

        other.prompt = prompt.clone();
        other.init_sampler();
    }
};

// encode the mtmd chunk at idx, batched with as many of the next chunks as possible
// returns 0 on success
static int fusion_server_encode_mtmd_chunk(const fusion_server_slot & slot, fusion_mtmd::batch_ptr & mbatch, size_t idx) {
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.fusion_server_find_chunk(idx);

    mbatch.reset(fusion_mtmd_batch_init(mctx));
    int32_t res = fusion_mtmd_batch_add_chunk(mbatch.get(), chunk.get());
    FUSION_TENSOR_ASSERT(res == 0); // we should never have an empty batch

    // try batching as much as possible
    int n_added = 1;
    size_t idx_cur = idx;
    while (res == 0) {
        auto [next_chunk, next_idx] = input_tokens.fusion_server_find_next_media_chunk(idx_cur);
        if (next_chunk == nullptr) {
            break;
        }
        res = fusion_mtmd_batch_add_chunk(mbatch.get(), next_chunk->get());
        n_added += (res == 0 ? 1 : 0);
        idx_cur = next_idx;
        FUSION_SLT_DBG(slot, "try adding media chunk idx = %zu to batch, res = %d\n", next_idx, res);
        // if res != 0, batch is full or chunk is not compatible -> this loop breaks
    }

    // Trace-level only (below debug): kept out of normal logs by verbosity gating.
    FUSION_SLT_TRC(slot, "encoding mtmd batch from idx = %zu, n_chunks = %d\n", idx, n_added);

    res = fusion_mtmd_batch_encode(mbatch.get());
    if (res != 0) {
        FUSION_SLT_ERR(slot, "failed to encode mtmd batch for chunk idx = %zu, res = %d\n", idx, res);
        return -1;
    }

    return 0;
}

// returns 0 on success
// caller need to update prompt.tokens after a successful call to keep track of the processing progress
// note: this is not a member of server_slot because we want to run it inside yield_to_queue
//       slot is passed as const to avoid accidental modification of the slot state
//       some pointers are allowed to be used, they are not used by to_json()
static int fusion_server_process_mtmd_chunk(const fusion_server_slot & slot, fusion_mtmd::batch_ptr & mbatch, size_t idx, size_t & n_tokens_out) {
    FUSION_TENSOR_ASSERT(slot.mctx);
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.fusion_server_find_chunk(idx);
    int32_t res = 0;

    auto try_decode = [&]() -> int32_t {
        if (mbatch) {
            float * embd = fusion_mtmd_batch_get_output_embd(mbatch.get(), chunk.get());
            if (embd) {
                struct cb_data_t {
                    fusion_common_speculative * spec;
                    fusion_model_context * ctx;
                } cb_data = { slot.spec, slot.ctx_tgt };

                static auto cb = [](const fusion_mtmd_helper_embd_batch * b, void * user_data) {
                    const auto * data = static_cast<cb_data_t *>(user_data);

                    fusion_common_batch batch(data->ctx);
                    for (int32_t i = 0; i < b->n_tokens; ++i) {
                        fusion_model_pos pos[FUSION_TENSOR_MROPE_SECTIONS] = { 0, 0, 0, 0 };
                        for (int32_t j = 0; j < b->n_pos; ++j) {
                            pos[j] = b->pos[j * b->n_tokens + i];
                        }
                        batch.add_embd({ b->embd + (size_t) i * b->n_embd, 1, (size_t) b->n_embd }, pos, b->seq_id, false);
                    }

                    return fusion_common_speculative_process(data->spec, batch) ? 0 : 1;
                };

                fusion_model_pos new_n_past; // unused for now
                res = fusion_mtmd_helper_decode_image_chunk(
                    mctx,
                    slot.ctx_tgt,
                    chunk.get(),
                    embd,
                    slot.prompt.tokens.fusion_server_pos_next(),
                    slot.id,
                    fusion_model_n_batch(slot.ctx_tgt),
                    &new_n_past,
                    cb,
                    &cb_data
                );
                if (res != 0) {
                    FUSION_SLT_ERR(slot, "failed to decode mtmd chunk, idx = %zu, res = %d\n", idx, res);
                    return -1;
                }
                n_tokens_out = fusion_mtmd_input_chunk_get_n_tokens(chunk.get());
                return 0; // success
            }
        }
        return 1; // (non-error) need to create & encode batch
    };

    // if the batch is already exist, try searching & encode
    res = try_decode();
    if (res == 0) {
        return 0;
    }
    if (res < 0) {
        // fatal error
        return res;
    }

    // otherwise, the batch is either uninitialized or is used up
    // we need to create & encode a new batch
    if (fusion_server_encode_mtmd_chunk(slot, mbatch, idx) != 0) {
        return -1;
    }

    return try_decode();
}

// add an encoded mtmd chunk to the batch of the text tokens, instead of decoding it on its own like process_mtmd_chunk()
// embd is the output of the encoder for this chunk
// returns false if the batch is full
static bool fusion_server_add_mtmd_chunk(const fusion_server_slot & slot, const fusion_mtmd_input_chunk * chunk, const float * embd, fusion_server_batch & batch) {
    // positions are the ones of mtmd_helper_decode_image_chunk()
    const auto * image    = fusion_mtmd_input_chunk_get_tokens_image(chunk);
    const bool   is_mrope = fusion_mtmd_decode_use_mrope(slot.mctx);
    const size_t n_tokens = fusion_mtmd_input_chunk_get_n_tokens(chunk);
    const size_t n_embd   = batch.n_embd;
    const fusion_model_pos pos_0 = slot.prompt.tokens.fusion_server_pos_next();

    for (size_t i = 0; i < n_tokens; i++) {
        const fusion_model_pos p = pos_0 + (fusion_model_pos) i;
        fusion_model_pos pos[FUSION_TENSOR_MROPE_SECTIONS] = { p, p, p, p };
        if (is_mrope && image) {
            const fusion_mtmd_decoder_pos rel = fusion_mtmd_image_tokens_get_decoder_pos(image, pos_0, i);
            pos[0] = rel.t;
            pos[1] = rel.y;
            pos[2] = rel.x;
            pos[3] = rel.z;
        }
        if (!batch.add_embd(slot.id, embd + i * n_embd, pos, slot.fusion_server_need_embd(), /* is_prompt */ true)) {
            return false;
        }
    }
    return true;
}

//
// server_context_impl (private implementation)
//

struct fusion_server_context_impl {
    friend struct fusion_server_context;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    fusion_model * model_tgt = nullptr;

    fusion_mtmd_context * mctx = nullptr;
    fusion_mtmd_helper_cap fusion_mtmd_cap = {};
    // note: video_params.ffmpeg_bin_dir points into params_base, which outlives this struct
    fusion_mtmd_helper_init_opt init_opt = fusion_mtmd_helper_init_opt_default();
    const fusion_model_vocab * vocab = nullptr;

    // prompt of the "asr" chat template, for live ASR
    fusion_model_tokens asr_prompt;

    bool has_cap_tts() const {
        return fusion_mtmd_cap.audio_gen;
    }

    bool has_cap_chat() const {
        return fusion_mtmd_cap.chat;
    }

    fusion_server_decision_context fusion_server_decision;

    fusion_server_queue    queue_tasks;
    fusion_server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    fusion_server_chat_params chat_params;

    fusion_server_state_callback_t callback_state = [](fusion_server_state, fusion_server_json) -> void {};

    fusion_server_context_impl() {
#ifndef FUSION_SERVER_HAS_REAL_MTMD
        fusion_mtmd_helper_log_set(fusion_common_log_default_callback, nullptr);
#else
        // Real-lib log callback uses quant_tensor_log_level; the
        // server logger stays the sink (shim bridge in shim TU).
        fusion_mtmd_helper_log_set(fusion_shim_mtmd_log_bridge(), nullptr);
#endif
    }

    ~fusion_server_context_impl() {
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

    fusion_server_metrics get_metrics() const {
        return metrics;
    }

    // Paged-KV block accounting layer (alternatives closure): tracks slot
    // prompt/generated tokens in a fixed block pool sized to the total
    // context; stats are reported on GET /props. Tracking failures only
    // untrack the slot — generation is never gated on this layer.
    quant::ServerPagedKVBlockManager kv_paging;
    quant::ServerKVBlockStats kv_paging_stats() const { return kv_paging.stats(); }

    void reset_metrics_bucket() {
        metrics.fusion_server_reset_bucket();
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    fusion_common_params params_base;

    // server-wide LoRA adapters (GET/SET_LORA state); seeded from
    // params_base.lora_adapters at load time, then owned here so runtime
    // updates do not mutate the base params other paths read.
    std::vector<fusion_common_adapter_lora_info> lora_adapters;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    fusion_common_init_result_ptr fusion_model_init;

    fusion_model_context * ctx_tgt = nullptr;

    fusion_server_batch batch;

    fusion_model   * model_dft = nullptr;
    fusion_model_context * ctx_dft   = nullptr;

    fusion_common_speculative_init_result_ptr spec_init;

    fusion_common_context_seq_rm_type ctx_tgt_seq_rm_type = FUSION_COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    fusion_common_context_seq_rm_type ctx_dft_seq_rm_type = FUSION_COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    fusion_common_speculative_ptr spec;

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    // set to fusion_model_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // n_swa for server_prompt::get_reuse(): 0 with a recurrent state, which holds one position only
    int32_t n_swa_reuse;

    // slots / clients
    std::vector<fusion_server_slot> slots;

    int trace = 0;        // env: trace toggle (exact env name in the string literals)
    int slots_debug = 0;  // env: slot debug toggle (exact env name in the string literals)
    int slots_n_diff = 0; // env: slot diff toggle (exact env name in the string literals)

    int n_empty_consecutive = 0;

    std::unique_ptr<fusion_server_prompt_cache> prompt_cache;

    fusion_server_metrics metrics;

    // queued prompt stats - fusion_model_decode() is async, so the timing is only valid after a sync
    // note: kept out of server_metrics, which is copied as-is into the task result
    int64_t  t_decode_start  = 0; // start of the last submitted decode
    int64_t  t_prompt_start  = 0; // start of the oldest queued prompt decode
    uint64_t n_prompt_queued = 0;

    fusion_server_json json_ui_settings = fusion_server_json::object();

    fusion_server_slot_sched slot_sched;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;

    int64_t t_last_load_progress_ms = 0;

    void destroy() {
        spec.reset();
        spec_init.reset();

        ctx_dft   = nullptr;
        model_dft = nullptr;

        fusion_model_init.reset();

        ctx_tgt = nullptr;
        model_tgt = nullptr;

        fusion_mtmd_free(mctx);
        mctx = nullptr;
    }

    void handle_sleeping_state(bool new_state) {
        FUSION_TENSOR_ASSERT(sleeping != new_state);
        if (new_state) {
            if (callback_state) {
                callback_state(FUSION_SERVER_STATE_SLEEPING, {});
                // note: for sleeping == false, event is emitted by load_model()
            }
            FUSION_SRV_INF("%s", "server is entering sleeping state\n");
            destroy();
        } else {
            FUSION_SRV_INF("%s", "server is exiting sleeping state\n");
            if (!fusion_server_load_model(params_base)) {
                FUSION_TENSOR_ABORT("failed to reload model after sleeping");
            }
        }
        sleeping = new_state;
    }

    struct load_progress_data {
        fusion_server_context_impl * ctx;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(fusion_server_context_impl * ctx, const std::string & stage) : ctx(ctx), stage(stage) {}
    };
    static bool fusion_server_load_progress_callback(float progress, void * user_data) {
        auto * d = static_cast<load_progress_data *>(user_data);
        FUSION_TENSOR_ASSERT(d);
        // always emit the first and final sample; throttle the rest to one per 200ms
        {
            auto & t_last = d->t_last_load_progress_ms;
            const int64_t t_now = fusion_tensor_time_ms();
            const bool first = t_last == 0;
            const bool done  = progress >= 1.0f;
            const bool throttled = !first && !done && (t_now - t_last) < 200;
            if (throttled) {
                return true;
            }
            t_last = t_now;
        }
        if (d->ctx->callback_state) {
            d->ctx->callback_state(FUSION_SERVER_STATE_LOADING, {
                {"stages", d->stages},
                {"current", d->stage},
                {"value", progress},
            });
        }
        return true;
    }

    // load the model and initialize fusion_model_context
    // this may also be called to resume from sleeping state
    bool fusion_server_load_model(fusion_common_params & params) {
        load_progress_data load_progress_text  (this, "text_model");
        load_progress_data load_progress_mmproj(this, "mmproj_model");
        load_progress_data load_progress_spec  (this, "spec_model");

        const bool is_resume = sleeping;

        params_base = params;
        lora_adapters = params.lora_adapters;
        const auto output_limits = fusion_server_output_limits(params_base);
        params_base.n_outputs_max = output_limits.total;
        params_base.n_outputs_max_per_seq = output_limits.per_seq;

        const bool has_mmproj = !params.mmproj.path.empty();
        const bool has_draft = params.speculative.has_dft();
        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        FUSION_COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        const bool has_spec = has_draft || spec_mtp;

        if (callback_state) {
            std::vector<std::string> stages = {"text_model"};
            if (has_spec) {
                stages.push_back("spec_model");
            }
            if (has_mmproj) {
                stages.push_back("mmproj_model");
            }
            load_progress_text.stages   = stages;
            load_progress_mmproj.stages = stages;
            load_progress_spec.stages   = stages;

            // trigger 0% progress
            fusion_server_load_progress_callback(0.0f, &load_progress_text);
        }


        FUSION_SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        FUSION_SRV_TRC("local path '%s'\n", params.model.path.c_str());

        std::string & mmproj_path = params_base.mmproj.path;
        const std::string media_marker = fusion_server_get_media_marker();
        fusion_mtmd_context_params mparams = fusion_mtmd_context_params_default();
        if (has_mmproj) {
            mparams.use_gpu          = params_base.mmproj_use_gpu;
#ifndef FUSION_SERVER_HAS_REAL_MTMD
            mparams.device           = params_base.mmproj_device;
#else
            mparams.device           = nullptr; // server shim has no quant_tensor device handle; CPU default
#endif
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
#ifndef FUSION_SERVER_HAS_REAL_MTMD
            mparams.flash_attn_type  = params_base.flash_attn_type;
#else
            mparams.flash_attn_type  = params_base.flash_attn_type == FUSION_MODEL_FLASH_ATTN_TYPE_ENABLED
                                           ? FUSION_MTMD_TEXT_FLASH_ATTN_TYPE_ENABLED
                                           : params_base.flash_attn_type == FUSION_MODEL_FLASH_ATTN_TYPE_DISABLED
                                                 ? FUSION_MTMD_TEXT_FLASH_ATTN_TYPE_DISABLED
                                                 : FUSION_MTMD_TEXT_FLASH_ATTN_TYPE_AUTO;
#endif
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.batch_max_tokens = params_base.fusion_mtmd_batch_max_tokens;
            mparams.media_marker     = media_marker.c_str();
            // progress callback
            mparams.progress_callback           = fusion_server_load_progress_callback;
            mparams.progress_callback_user_data = &load_progress_mmproj;
        }

        // get the memory usage of mmproj, also used to check image_max_tokens against n_ubatch
        fusion_mtmd_memory_usage mmproj_usage = {{}, -1, false};
        int64_t mmproj_usage_t_us = 0;
        if (has_mmproj) {
            int64_t t_start = fusion_tensor_time_us();
            mmproj_usage = fusion_mtmd_get_memory_usage(mmproj_path.c_str(), mparams);
            mmproj_usage_t_us = fusion_tensor_time_us() - t_start;
        }

        // optionally fit mmproj memory usage
        // on resume params_base already holds the margin from the first load
        if (has_mmproj && params_base.fit_params && !is_resume) {
            const auto & mmproj_mem = mmproj_usage.backend_mem_usage;
            const int64_t t_elapsed = mmproj_usage_t_us;
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;
                }
                FUSION_SRV_TRC("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB (took %.2f ms)\n", total / (1024.0 * 1024.0), t_elapsed / 1000.0);
                FUSION_TENSOR_ASSERT(!params_base.fit_params_target.empty());
                for (auto & [dev, size] : mmproj_mem) {
                    for (size_t i = 0; i < fusion_tensor_backend_dev_count(); i++) {
#ifndef FUSION_SERVER_HAS_REAL_MTMD
                        if (fusion_tensor_backend_dev_get(i) == dev) {
                            if (i < params_base.fit_params_target.size()) {
                                FUSION_SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size / (1024.0 * 1024.0), fusion_tensor_backend_dev_name(dev));
                                params_base.fit_params_target[i] += size;
                            }
                            break;
                        }
#else
                        (void) dev;
                        if (i == 0 && i < params_base.fit_params_target.size()) {
                            // Real-lib device handles are quant_tensor
                            // pointers; the shim fit target is indexed
                            // by server device ordinal. CPU (index 0)
                            // is the only shim-supported device.
                            FUSION_SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device CPU\n", size / (1024.0 * 1024.0));
                            params_base.fit_params_target[i] += size;
                        }
                        break;
#endif
                    }
                }
            } else {
                FUSION_SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
            }
        }

        // note: the draft / MTP context is fitted together with the target model, see common_fit_extra_model

        // attach a progress callback
        {
            params_base.fusion_server_load_progress_callback = fusion_server_load_progress_callback;
            params_base.load_progress_callback_user_data = &load_progress_text;
        }

        fusion_model_init = fusion_common_init_from_params(params_base);

        model_tgt = fusion_model_init->model();
        ctx_tgt   = fusion_model_init->context();

        if (model_tgt == nullptr) {
            FUSION_SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        if (ctx_tgt == nullptr) {
            FUSION_SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
            return false;
        }

        vocab = fusion_model_model_get_vocab(model_tgt);

        // Apply GGUF sampling-meta defaults (general.sampling.*) to any
        // sampling fields the user did not set (mirrors pinned
        // common_init_sampler_from_model at context init).
        {
            const fusion_model * meta_model = model_tgt;
            fusion_common_init_sampler_from_model(params_base.sampling,
                [meta_model](const char * key, char * buf, size_t size) {
                    return fusion_model_model_meta_val_str(meta_model, key, buf, size);
                });
        }

        try {
            fusion_server_decision.init(model_tgt);
        } catch (const std::exception & e) {
            FUSION_SRV_ERR("failed to init decision model: %s\n", e.what());
            return false;
        }

        n_ctx = fusion_model_n_ctx(ctx_tgt);

        add_bos_token = fusion_model_vocab_get_add_bos(vocab);

        if (has_spec) {
            // spec_mtp doesn't use load a model internally, so we report 0.0 and 1.0 manually
            fusion_server_load_progress_callback(0.0f, &load_progress_spec);
            load_progress_spec.t_last_load_progress_ms = 0;  // reset so internal cbs aren't delayed

            {
                fusion_common_params params_dft = fusion_common_base_params_to_speculative(params_base);

                // progress callback
                params_dft.fusion_server_load_progress_callback           = fusion_server_load_progress_callback;
                params_dft.load_progress_callback_user_data = &load_progress_spec;

                spec_init = fusion_common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
                model_dft = spec_init->model();
                ctx_dft   = spec_init->context();

                if (has_draft && model_dft == nullptr) {
                    FUSION_SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                    return false;
                }

                if (ctx_dft == nullptr) {
                    FUSION_SRV_ERR("%s", "failed to create MTP context\n");
                    return false;
                }

                params_base.speculative.draft.ctx_tgt = ctx_tgt;
                params_base.speculative.draft.ctx_dft = ctx_dft;
            }

            fusion_server_load_progress_callback(1.0f, &load_progress_spec);
        }

        if (has_mmproj) {
            if (!is_resume) {
#ifndef FUSION_SERVER_HAS_REAL_MTMD
                fusion_mtmd_helper_log_set(fusion_common_log_default_callback, nullptr);
#else
                fusion_mtmd_helper_log_set(fusion_shim_mtmd_log_bridge(), nullptr);
#endif
            }

            // the image must fit in one ubatch if the model needs non-causal attention on it
            // a non-causal model also has the text of the prompt in that ubatch, leave half of it to the text
            {
                const int n_ubatch = fusion_model_n_ubatch(ctx_tgt);
                const bool is_mixed = use_mixed_batch();
                if (is_mixed || mmproj_usage.use_non_causal) {
                    const int n_max = is_mixed ? n_ubatch / 2 : n_ubatch;
                    if (mmproj_usage.image_max_tokens > n_max) {
                        FUSION_SRV_WRN("cap image_max_tokens (original=%d) to %d (n_ubatch = %d) because %s\n", mmproj_usage.image_max_tokens, n_max, n_ubatch,
                                is_mixed ? "the model processes the prompt in one ubatch" : "model needs non-causal attention on image");
                        FUSION_SRV_WRN("%s\n", "increase n_ubatch (-ub) to increase vision token budget");
                        mparams.image_max_tokens = n_max;
                        mparams.image_min_tokens = std::min(mparams.image_min_tokens, n_max);
                    }
                }
            }

            mctx = fusion_mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx == nullptr) {
                FUSION_SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            FUSION_SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

            init_opt.video_params.fps_target = params_base.video_fps;
            init_opt.video_params.timestamp_interval_ms = params_base.video_timestamp_interval_ms;
            init_opt.video_params.ffmpeg_bin_dir = params_base.video_ffmpeg_bin_dir.empty()
                                ? nullptr : params_base.video_ffmpeg_bin_dir.c_str();

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                FUSION_SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                FUSION_SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }
        }

        fusion_mtmd_cap = fusion_mtmd_helper_get_capabilities(model_tgt, mctx);
        // the helper only knows about the built-in video decoder
        fusion_mtmd_cap.video = fusion_mtmd_cap.video || (fusion_mtmd_cap.vision && init_opt.video_params.decoder != nullptr);
        // Modality caps declared in the model's own file metadata
        // (clip.has_vision_encoder / clip.has_audio_encoder in GGUF
        // KV, FQM1 envelope, or QW01 wire metadata) also surface in
        // loaded-model props, matching the router listing; absent
        // keys change nothing.
        if (!params_base.model.path.empty()) {
            const auto wire_info = fusion_common_get_gguf_info(params_base.model.path);
            fusion_mtmd_cap.vision = fusion_mtmd_cap.vision || wire_info.has_vision;
            fusion_mtmd_cap.audio  = fusion_mtmd_cap.audio || wire_info.has_audio;
        }

        if (!fusion_model_memory_can_shift(fusion_model_get_memory(ctx_tgt))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                FUSION_SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                FUSION_SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        if (fusion_model_model_n_swa(model_tgt) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                FUSION_SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        n_swa = params_base.swa_full ? 0 : fusion_model_model_n_swa(model_tgt);

        // the min position of a hybrid memory is the position of its recurrent state, not the start of the SWA window
        n_swa_reuse = fusion_model_model_is_recurrent(model_tgt) || fusion_model_model_is_hybrid(model_tgt) ? 0 : n_swa;

        // Necessary similarity of prompt for slot selection
        slot_sched.slot_prompt_similarity = params_base.slot_prompt_similarity;

        const int n_ctx_train = fusion_model_model_n_ctx_train(model_tgt);

        {
            // note: the capping itself is done in n_ctx_slot(), here we only report it
            const int n_ctx_seq = fusion_model_n_ctx_seq(ctx_tgt);

            if (params_base.kv_unified_per_slot > 0) {
                if (n_ctx_seq > params_base.kv_unified_per_slot) {
                    FUSION_SRV_INF("capping per-slot context (%d) to --kv-unified-per-slot (%d)\n",
                            n_ctx_seq, params_base.kv_unified_per_slot);
                } else if (params_base.kv_unified_per_slot > n_ctx_seq) {
                    // cap is above the per-slot pool capacity, so it can never bind
                    FUSION_SRV_WRN(
                        "--kv-unified-per-slot (%d) exceeds the per-slot pool capacity (%d) - cap has no effect, "
                        "slots are limited to %d (raise the KV pool with -c, or unset -c to size it to "
                        "n_parallel * kv_unified_per_slot)\n",
                        params_base.kv_unified_per_slot, n_ctx_seq, n_ctx_seq);
                }
            }

            const int n_ctx_capped = params_base.kv_unified_per_slot > 0 ?
                std::min(n_ctx_seq, params_base.kv_unified_per_slot) : n_ctx_seq;

            if (n_ctx_capped > n_ctx_train) {
                FUSION_SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n",
                        n_ctx_capped, n_ctx_train);
            }
        }

        slots.clear();

        ctx_tgt_seq_rm_type = fusion_common_context_can_seq_rm(ctx_tgt);
        if (ctx_tgt_seq_rm_type == FUSION_COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            FUSION_SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_tgt_seq_rm_type == FUSION_COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            FUSION_SRV_TRC("%s", "speculative decoding will use checkpoints\n");
        }

        // setup slots
        FUSION_SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d, kv_unified = '%s'\n",
                params_base.n_parallel, n_ctx_slot(), params_base.kv_unified ? "true" : "false");

        // initialize slots
        for (int i = 0; i < params_base.n_parallel; i++) {
            slots.emplace_back();
        }

        // try speculative decoding
        if (ctx_tgt_seq_rm_type != FUSION_COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            try {
                spec.reset(fusion_common_speculative_init(params_base.speculative, params_base.n_parallel));
            } catch (const std::exception & e) {
                FUSION_SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
                if (params_base.speculative.has_synth()) {
                    return false;
                }
            }
        }

        if (ctx_dft) {
            ctx_dft_seq_rm_type = fusion_common_context_can_seq_rm(ctx_dft);
        }

        if (spec) {
            FUSION_SRV_TRC("%s", "speculative decoding context initialized\n");
        } else {
            spec_init.reset();
            ctx_dft   = nullptr;
            model_dft = nullptr;
        }

        if (!spec && params_base.speculative.has_synth()) {
            FUSION_SRV_ERR("%s", "synthetic acceptance requires an initialized speculative decoding context\n");
            return false;
        }

        for (int i = 0; i < params_base.n_parallel; i++) {
            fusion_server_slot & slot = slots[i];

            slot.id      = i;
            slot.ctx_tgt = ctx_tgt;
            slot.ctx_dft = ctx_dft;
            slot.mem.init(ctx_tgt, ctx_dft);
            slot.spec    = spec.get();
            slot.n_ctx   = n_ctx_slot();

            slot.mctx                   = mctx;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;

            if (has_cap_tts()) {
#ifndef FUSION_SERVER_HAS_REAL_MTMD
                slot.tts.ctx.init(ctx_tgt, mctx);
#else
                // Gen-audio stays a loud shim stub in the real build
                // (no shim-boundary proof path); init is skipped and
                // is_supported() correctly reports unsupported below.
                (void) ctx_tgt;
#endif
                if (!slot.tts.is_supported()) {
                    FUSION_SRV_ERR("%s", "the context cannot run the audio generation of this model\n");
                    return false;
                }
            }

            FUSION_SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                kv_paging.release_sequence(id_slot);
                queue_tasks.fusion_server_pop_deferred_task(id_slot);
            };

            slot.callback_on_reset = [this](const fusion_server_slot & slot) {
                // flush the generated token stats before reset()
                if (slot.stats.n_gen > 0) {
                    metrics_on_prediction(slot);
                }
            };

            slot.reset();
        }

        {
            const char * FUSION_MODEL_TRACE = getenv("LLAMA_TRACE");
            trace = FUSION_MODEL_TRACE ? atoi(FUSION_MODEL_TRACE) : 0;

            if (trace) {
                FUSION_SRV_WRN("LLAMA_TRACE = %d\n", trace);
            }
        }

        {
            const char * FUSION_MODEL_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = FUSION_MODEL_SERVER_SLOTS_DEBUG ? atoi(FUSION_MODEL_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                FUSION_SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
            }
        }

        {
            const char * FUSION_MODEL_SERVER_SLOTS_N_DIFF = getenv("LLAMA_SERVER_SLOTS_N_DIFF");
            slots_n_diff = FUSION_MODEL_SERVER_SLOTS_N_DIFF ? atoi(FUSION_MODEL_SERVER_SLOTS_N_DIFF) : 0;

            if (slots_n_diff) {
                FUSION_SRV_WRN("LLAMA_SERVER_SLOTS_N_DIFF = %d\n", slots_n_diff);
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = fusion_model_n_batch(ctx_tgt);
            const int32_t n_embd  = fusion_model_model_n_embd_inp(model_tgt);
            batch.init(ctx_tgt, std::max(n_batch, params_base.n_parallel), n_embd);
        }

        // decision requests rarely repeat a state, the prompt cache is opt-in for decision models
        if (fusion_server_decision.type != FUSION_COMMON_DECISION_TYPE_NONE && !params_base.cache_ram_explicit) {
            FUSION_SRV_INF("%s", "decision model: prompt cache disabled by default, use `--cache-ram N` to enable it\n");
            params_base.cache_ram_mib    = 0;
            params_base.cache_idle_slots = false;
        }

        {
            // Paged-KV block pool sized to the total context over all slots
            // (alternatives closure; see kv_paging member note).
            const int64_t kv_block_tokens = 16;
            const int64_t kv_blocks = std::max<int64_t>(1, (static_cast<int64_t>(n_ctx) + kv_block_tokens - 1) / kv_block_tokens);
            kv_paging.configure(kv_blocks, kv_block_tokens);
            FUSION_SRV_TRC("kv_paging: block pool = %d blocks x %d tokens (total context %d)\n",
                           (int) kv_blocks, (int) kv_block_tokens, (int) n_ctx);
        }

        if (params_base.cache_ram_mib != 0) {
            if (params_base.cache_ram_mib < 0) {
                FUSION_SRV_TRC("prompt cache is enabled, size limit: %s\n", "no limit");
            } else {
                FUSION_SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            }
            FUSION_SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");

            prompt_cache = std::make_unique<fusion_server_prompt_cache>(params_base.cache_ram_mib, n_ctx);
        } else {
            FUSION_SRV_TRC("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");
        }
        FUSION_SRV_TRC("%s", "for more info see the pinned upstream reference");

        if (params_base.n_ctx_checkpoints > 0) {
            FUSION_SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
        } else {
            FUSION_SRV_TRC("%s", "context checkpoints disabled\n");
        }

        model_name = fusion_server_get_model_name(params_base);

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        // propagate new defaults back to caller
        params = params_base;

        if (!is_resume) {
            return init();
        }

        if (callback_state) {
            callback_state(FUSION_SERVER_STATE_READY, {});
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        FUSION_TENSOR_ASSERT(ctx_tgt   != nullptr);
        FUSION_TENSOR_ASSERT(model_tgt != nullptr);

        FUSION_TENSOR_ASSERT(!sleeping);

        // wiring up server queues
        queue_tasks.fusion_server_on_new_task([this](fusion_server_task && task, bool is_yielding) {
            return process_single_task(std::move(task), is_yielding);
        });
        queue_tasks.fusion_server_on_update_slots([this]() {
            update_slots();
        });
        queue_tasks.fusion_server_on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });

        metrics.init();

        if (params_base.cache_idle_slots) {
            if (params_base.cache_ram_mib == 0) {
                FUSION_SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
                params_base.cache_idle_slots = false;
            } else {
                if (params_base.kv_unified) {
                    FUSION_SRV_TRC("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
                } else {
                    // without a unified KV cache, clearing a slot frees no reusable room, so we only
                    // publish a RAM-cache copy of idle slots (their KV stays in VRAM) [TAG_IDLE_SLOT_CLEAR]
                    FUSION_SRV_TRC("%s", "idle slots will be saved to prompt cache upon starting a new task\n");
                }
                FUSION_SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
            }
        }

        {
            const std::string & cfg = params_base.ui_config_json;
            if (!cfg.empty()) {
                try {
                    fusion_server_json json_settings = fusion_server_json::parse(cfg);
                    json_ui_settings = json_settings;
                } catch (const std::exception & e) {
                    FUSION_SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            fusion_common_chat_templates_ptr chat_templates;
            bool enable_thinking = false;

            try {
                chat_templates = fusion_common_chat_templates_init(model_tgt, params_base.chat_template);

                FUSION_SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                    fusion_common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

                // thinking is enabled if:
                // 1. It's not explicitly disabled via --reasoning off
                // 2. The chat template supports it
                const bool template_supports_thinking = params_base.use_jinja && fusion_common_chat_templates_support_enable_thinking(chat_templates.get());
                enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
                FUSION_SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
            } catch (const std::exception & e) {
                FUSION_SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                FUSION_SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                FUSION_SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            try {
                asr_prompt = fusion_server_chat_get_asr_prompt(model_tgt);
            } catch (const std::exception & e) {
                FUSION_SRV_ERR("%s: \"asr\" chat template error: %s\n", __func__, e.what());
                return false;
            }

            // IMPORTANT: chat_params is reused across sleeping / resuming states,
            //            never store fusion_model_context/fusion_model pointers in chat_params,
            //            as they may be invalidated after sleeping
            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ fusion_mtmd_cap.vision,
                /* allow_audio           */ fusion_mtmd_cap.audio,
                /* allow_video           */ fusion_mtmd_cap.video,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* media_allow_private   */ params_base.media_allow_private_urls,
                /* force_pure_content    */ params_base.force_pure_content_parser,
                /* json_schema           */ params_base.sampling.json_schema
            };

            {
                auto caps = fusion_common_chat_templates_get_caps(chat_params.tmpls.get());
                auto it = params_base.default_template_kwargs.find("preserve_reasoning");
                bool supported = caps.at("supports_preserve_reasoning").get<bool>();
                bool specified = params_base.preserve_reasoning_specified;
                // note: the kwarg is enabled by default if not specified explicitly, so check the value
                bool enabled = it != params_base.default_template_kwargs.end() && it->second == "true";
                if (supported) {
                    FUSION_SRV_TRC("preserve_reasoning kwarg: %s\n",
                            it == params_base.default_template_kwargs.end() ? "unset (template default)" : it->second.c_str());
                } else {
                    FUSION_SRV_TRC("%s", "preserve_reasoning kwarg: not supported by template\n");
                }
                if (supported && !specified) {
                    FUSION_SRV_WRN("%s", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)\n");
                }
                if (supported && !enabled) {
                    FUSION_SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
                }
                if (!supported && specified && enabled) {
                    FUSION_SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
                }
            }
        }

        return true;
    }

    fusion_server_slot * get_slot_by_id(int id_slot) {
        // note: allow id_slot to be out of bounds (wrap around)
        id_slot = id_slot % slots.size();

        for (fusion_server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    fusion_server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id) {
        if (cmpl_id.empty()) {
            return nullptr;
        }

        for (fusion_server_slot & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == cmpl_id) {
                return &slot;
            }
        }

        return nullptr;
    }

    std::vector<fusion_server_slot_info> get_slot_infos() const {
        std::vector<fusion_server_slot_info> res;
        for (const fusion_server_slot & slot : slots) {
            res.push_back({ slot.id, slot.task.get(), slot.is_processing(), slot.t_last_used, &slot.prompt });
        }
        return res;
    }

    // save idle slots (except id_slot_keep) to the prompt cache; with a unified KV cache, also clear them
    void cache_idle_slots(int32_t id_slot_keep = -1) {
        if (!params_base.cache_idle_slots) {
            return;
        }

        for (auto & slot : slots) {
            if (slot.id != id_slot_keep && !slot.is_processing()) {
                FUSION_SLT_TRC(slot, "%s", "saving idle slot to prompt cache\n");

                if (slot.prompt_save(*prompt_cache)) {
                    FUSION_SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
                    prompt_cache->update();
                }

                if (params_base.kv_unified) {
                    // [TAG_IDLE_SLOT_CLEAR]
                    slot.prompt_clear();
                }
            }
        }
    }

    // call only when the task is sure to launch on the slot
    void update_prompt_cache(fusion_server_slot & slot, const fusion_server_task & task) {
        FUSION_SRV_TRC("%s", "updating prompt cache\n");

        const int64_t t_start = fusion_tensor_time_us();

        slot.prompt_save(*prompt_cache);

        const auto fusion_server_lora = get_task_lora(task);

        if (!slot.prompt_load(*prompt_cache, task.tokens, fusion_server_lora)) {
            slot.prompt_clear();

            // with a unified KV cache, the restore can fail because idle slots still hold the cells it needs
            // the cache entry is kept on failure, so free those slots and retry once
            if (params_base.kv_unified && params_base.cache_idle_slots) {
                cache_idle_slots(slot.id);

                FUSION_SLT_INF(slot, "%s", "retrying prompt restore after clearing idle slots\n");

                if (!slot.prompt_load(*prompt_cache, task.tokens, fusion_server_lora)) {
                    slot.prompt_clear();
                }
            }
        }

        prompt_cache->update();

        FUSION_SRV_TRC("prompt cache update took %.2f ms\n", (fusion_tensor_time_us() - t_start) / 1000.0);
    }

    // return true if at least one slot has been cleared
    // Clears the idle slot with the longest retained prompt (the one holding
    // the most KV), one slot per call. LRU (t_last_used) would also be
    // defensible, but freeing the largest prompt releases the most memory
    // per purge, which is the point of this fallback path.
    bool try_clear_idle_slots() {
        bool res = false;

        if (!params_base.kv_unified) {
            return res;
        }

        fusion_server_slot * victim = nullptr;
        for (auto & slot : slots) {
            if (slot.is_processing() || slot.prompt.n_tokens() == 0) {
                continue;
            }
            if (victim == nullptr || slot.prompt.n_tokens() > victim->prompt.n_tokens()) {
                victim = &slot;
            }
        }

        if (victim != nullptr) {
            FUSION_SRV_WRN("purging slot %d with %zu tokens\n", victim->id, victim->prompt.tokens.size());
            victim->prompt_clear();
            res = true;
        }

        return res;
    }

    std::vector<fusion_common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
        std::vector<fusion_common_adapter_lora_info> output = lora_adapters; // copy
        for (size_t i = 0; i < output.size(); ++i) {
            auto it = config.find(i);
            if (it != config.end()) {
                output[i].scale = it->second;
            } else {
                output[i].scale = 0.0f;
            }
        }
        return output;
    }

    // per-request lora if given, otherwise the global config
    std::vector<fusion_common_adapter_lora_info> get_task_lora(const fusion_server_task & task) const {
        return task.params.fusion_server_lora.empty() ? lora_adapters : construct_lora_list(task.params.fusion_server_lora);
    }

    // Track a freshly launched slot's prompt in the paged-KV block pool:
    // adopt any cached prefix blocks, then append the remainder. Any
    // failure simply untracks the slot (generation proceeds untracked).
    void kv_paging_track_launch(const fusion_server_slot & slot) {
        if (!kv_paging.enabled() || !slot.task) return;
        kv_paging.release_sequence(slot.id);
        if (!kv_paging.create_sequence(slot.id)) return;
        std::vector<int32_t> toks;
        toks.reserve(slot.task->tokens.size());
        for (size_t i = 0; i < slot.task->tokens.size(); ++i) {
            toks.push_back(static_cast<int32_t>(slot.task->tokens[i]));
        }
        int64_t matched = kv_paging.attach_prefix(slot.id, toks);
        if (matched < 0) matched = 0;
        bool ok = true;
        if (matched < static_cast<int64_t>(toks.size())) {
            ok = kv_paging.append_tokens(slot.id,
                                         std::vector<int32_t>(toks.begin() + static_cast<size_t>(matched), toks.end()));
        }
        if (!ok) {
            kv_paging.release_sequence(slot.id);
            FUSION_SLT_WRN(slot, "%s", "kv_paging: prompt tracking dropped (block pool exhausted)\n");
        }
    }

    bool launch_slot_with_task(fusion_server_slot & slot, fusion_server_task && task) {
        auto task_loras = get_task_lora(task);

        // the state can come from the prompt cache, so it is compared with its own lora config, not with the one of the last task
        if (!fusion_server_are_lora_equal(task_loras, slot.prompt.fusion_server_lora)) {
            // if lora has changed, check to see if the cache should be cleared
            if (fusion_server_lora_should_clear_cache(slot.prompt.fusion_server_lora, task_loras)) {
                FUSION_SLT_TRC(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.prompt.fusion_server_lora.size(), task_loras.size());
                slot.prompt.clear();
            } else {
                FUSION_SLT_TRC(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());
            }
        }
        slot.fusion_server_lora = task_loras;

        // if using alora, make sure it's only a single one requested and active
        size_t alora_invocation_start = task.tokens.size();
        if (fusion_server_lora_all_alora(slot.fusion_server_lora)) {
            const auto & enabled_ids = fusion_server_lora_get_enabled_ids(slot.fusion_server_lora);
            // NOT-IMPLEMENTED-TRACKED[E-072]: two enabled aLoRAs error out
            // below. Keeping only the last one's activation string (vs
            // rejecting) is a product-semantics decision with no spec in
            // tree; blocked on that decision, loud rejection stays.
            if (enabled_ids.size() != 1) {
                send_error(task, "Cannot run multiple aLoRAs in a single request", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            const auto & fusion_server_lora = slot.fusion_server_lora[enabled_ids[0]].ptr;

            // get the pointer and count for the invocation tokens
            const uint64_t      n_invocation_tokens = fusion_model_adapter_get_alora_n_invocation_tokens(fusion_server_lora);
            const fusion_model_token * invocation_tokens   = fusion_model_adapter_get_alora_invocation_tokens  (fusion_server_lora);

            // scan backwards through the prompt tokens to find the last
            // occurrence of the invocation sequence
            int match_idx = static_cast<int>(n_invocation_tokens) - 1;
            for (int i = task.tokens.size() - 1; i >= 0; --i) {
                // the token in this position matches the next token to find in
                // the invocation sequence
                if (task.tokens[i] == invocation_tokens[match_idx]) {
                    // if it's a full match, we've found the start
                    if (match_idx == 0) {
                        alora_invocation_start = i;
                        break;
                    }
                    // otherwise, check the next token in the sequence
                    --match_idx;
                } else {
                    // no match in this position, so start looking over again
                    match_idx = static_cast<int>(n_invocation_tokens) - 1;
                }
            }

            // if the activation string is not found, disable the alora
            if (alora_invocation_start == task.tokens.size()) {
                FUSION_SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
                slot.fusion_server_lora[enabled_ids[0]].scale = 0.0f;
            } else {
                FUSION_SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
                slot.alora_invocation_start = alora_invocation_start;
            }
        }

        slot.prompt.fusion_server_lora = slot.fusion_server_lora;

        if (!task.tokens.fusion_server_validate(ctx_tgt)) {
            send_error(task, "Prompt contains invalid tokens", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        FUSION_SLT_DBG(slot, "launching slot : %s\n", fusion_server_safe_json_to_str(slot.fusion_server_to_json()).c_str());

        if (task.type == FUSION_SERVER_TASK_TYPE_TTS) {
            FUSION_TENSOR_ASSERT(has_cap_tts()); // should already checked in route handler
            if (!slot.tts.is_supported()) {
#ifndef FUSION_SERVER_HAS_REAL_MTMD
                slot.tts.ctx.init(ctx_tgt, slot.mctx);
#endif
            }
            // mtmd_helper always re-eval the whole prompt
            slot.prompt_clear();
            task.tts_inp.data.seq_id = slot.id;
            const int32_t ret = slot.tts.ctx.set_input(task.tts_inp.get());
            if (ret == 2) {
                send_error(task, "invalid TTS input: the model may not support \"speed\", \"loudness\", \"cfg_scale\" or \"flow_steps\", see the server log", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            if (ret != 0) {
                send_error(task, "failed to process TTS prompt", FUSION_SERVER_ERROR_TYPE_SERVER);
                return false;
            }
        }

        // realtime transcription: the rows come from the audio stream, the helper may bias some tokens
        if (task.type == FUSION_SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            auto sparams = fusion_mtmd_audio_stream_params_default();
            sparams.prompt   = asr_prompt.data();
            sparams.n_prompt = asr_prompt.size();
            slot.audio_stream.reset(fusion_mtmd_audio_stream_init(mctx, sparams));
            if (!slot.audio_stream) {
                send_error(task, "failed to initialize the audio stream", FUSION_SERVER_ERROR_TYPE_SERVER);
                return false;
            }
            if (!asr_prompt.empty()) {
#ifndef FUSION_SERVER_HAS_REAL_MTMD
                for (const auto & b : fusion_mtmd_helper::audio_stream_logit_bias(mctx, model_tgt)) {
                    task.params.sampling.logit_bias.push_back(b);
                }
#else
                for (const auto & b : fusion_mtmd_helper::audio_stream_logit_bias_shim(mctx, model_tgt)) {
                    task.params.sampling.logit_bias.push_back(b);
                }
#endif
            }
        }

        // initialize samplers
        if (task.fusion_server_need_sampling()) {
            try {
                slot.smpl.reset(fusion_common_sampler_init(model_tgt, task.params.sampling));
            } catch (std::exception & e) {
                std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
                send_error(task, err_msg, FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            const bool need_pre_sample_logits = task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs;

            bool use_backend_sampling = task.params.sampling.backend_sampling;

            // NOT-IMPLEMENTED-TRACKED[E-073]: getting pre sampling logits is not yet supported with backend sampling
            use_backend_sampling &= !need_pre_sample_logits;

            // NOT-IMPLEMENTED-TRACKED[E-074]: backend sampling with TTS is
            // unverified (TTS drives its own loop); disabled until verified.
            use_backend_sampling &= task.type != FUSION_SERVER_TASK_TYPE_TTS;

            // NOT-IMPLEMENTED-TRACKED[E-075]: backend sampling is not fully
            // implemented (pre-sampling logits unsupported, E-073); the
            // fallback below is the safe path until then.
            if (use_backend_sampling) {
                fusion_model_set_sampler(ctx_tgt, slot.id, fusion_common_sampler_get(slot.smpl.get()));
            } else {
                fusion_model_set_sampler(ctx_tgt, slot.id, nullptr);
            }

            FUSION_SLT_TRC(slot, "sampler chain: %s\n", fusion_common_sampler_print(slot.smpl.get()).c_str());
            FUSION_SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());

            if (spec && !fusion_common_speculative_get_synth_probs(spec.get()).empty()) {
                const uint32_t seed = task.params.sampling.seed == FUSION_MODEL_DEFAULT_SEED
                    ? std::random_device{}()
                    : task.params.sampling.seed;
                slot.spec_synth_rng.seed(seed);
            }
        } else {
            slot.smpl.reset();
        }

        // the per-request limit takes priority over the global one
        slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;

        slot.task = std::make_unique<const fusion_server_task>(std::move(task));

        if (slot.task->type == FUSION_SERVER_TASK_TYPE_TTS) {
            slot.state = SLOT_STATE_PROCESSING_PROMPT;
        } else {
            slot.state = slot.task->fusion_server_is_child()
                ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
                : SLOT_STATE_STARTED;
        }

        // no prompt, the rows come from the audio stream, which audio controls reach from now on
        if (slot.task->type == FUSION_SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            slot.prompt_clear();
            slot.init_sampler();
            slot.sampled = FUSION_MODEL_TOKEN_NULL;
            slot.i_batch = -1;
            slot.stats.fusion_server_update_prompt_start();
            slot.state = SLOT_STATE_GENERATING;
            send_partial_response(slot, {}, false, true);
        }

        // no prompt either, the session appends text and audio and asks for responses with its controls
        if (slot.task->type == FUSION_SERVER_TASK_TYPE_REALTIME) {
            slot.rt = std::make_unique<fusion_server_realtime_slot>(ctx_tgt, mctx, slot.id, slot.n_ctx, slot.task->params.sampling,
                                                             queue_results, slot.task->id);
            slot.prompt_clear();
            slot.stats.fusion_server_update_prompt_start();
            slot.state      = SLOT_STATE_GENERATING;
            slot.audio_wait = true;
            send_partial_response(slot, {}, false, true);
        }

        kv_paging_track_launch(slot);

        // reset server kill-switch counter
        n_empty_consecutive = 0;

        FUSION_SLT_INF(slot, "processing task, is_child = %d\n", slot.task->fusion_server_is_child());
        return true;
    }

    bool process_token(fusion_server_completion_token_output & result, fusion_server_slot & slot) {
        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;
        slot.sampled = result.tok;

        slot.generated.append(token_str, result.tok);
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(result.tok);
        }
        slot.has_next_token = true;

        // check if there is incomplete UTF-8 character at the end
        bool incomplete = fusion_server_validate_utf8(slot.generated.text) < slot.generated.text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated.text.size());

            const std::string str_test = slot.generated.text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated.truncate(pos + stop_pos);
                pos = std::min(slot.n_sent_text, slot.generated.text.size());
            } else if (slot.has_next_token && !fusion_model_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated.text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
                // add the token to slot queue and cache
            } else {
                result.text_to_send = "";
            }

            slot.add_token(result);
            if (kv_paging.enabled()) {
                kv_paging.append_token(slot.id, static_cast<int32_t>(result.tok));
            }
            if (slot.task->params.stream) {
                send_partial_response(slot, result, false);
            }
        }

        if (incomplete) {
            slot.has_next_token = true;
        }

        // if context shifting is disabled, make sure that we don't run out of context
        if (!params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
            slot.truncated      = true;
            slot.stop           = FUSION_SERVER_STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            FUSION_SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_gen = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), (int) slot.stats.n_gen, slot.n_ctx);
        }

        // check the limits
        if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
            slot.stop           = FUSION_SERVER_STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            FUSION_SLT_DBG(slot, "stopped by limit, n_gen = %d, n_predict = %d\n", (int) slot.stats.n_gen, slot.task->params.n_predict);
        }

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation (resume the cached scan for
                // this line instead of recounting its prefix every token)
                if (slot.last_nl_pos > 0) {
                    if (slot.indent_scan_nl != slot.last_nl_pos ||
                            slot.indent_scan_pos > slot.generated.text.size()) {
                        slot.indent_scan_nl  = slot.last_nl_pos;
                        slot.indent_scan_pos = slot.last_nl_pos;
                        slot.indent_scan_cnt = 0;
                    }
                    size_t pos = slot.indent_scan_pos;

                    int n_indent = slot.indent_scan_cnt;
                    while (pos < slot.generated.text.size() && (slot.generated.text[pos] == ' ' || slot.generated.text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }
                    slot.indent_scan_pos = pos;
                    slot.indent_scan_cnt = n_indent;

                    if (pos < slot.generated.text.size() && n_indent < slot.task->params.n_indent) {
                        slot.stop           = FUSION_SERVER_STOP_TYPE_LIMIT;
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated.truncate(pos);

                        FUSION_SLT_DBG(slot, "stopped by indentation limit, n_gen = %d, n_indent = %d\n", (int) slot.stats.n_gen, n_indent);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated.text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.task->params.t_max_predict_ms > 0 && slot.stats.fusion_server_t_gen_ms() > slot.task->params.t_max_predict_ms) {
                slot.stop           = FUSION_SERVER_STOP_TYPE_LIMIT;
                slot.has_next_token = false;

                FUSION_SLT_DBG(slot, "stopped by time limit, n_gen = %d, t_max_predict_ms = %d ms\n", (int) slot.stats.n_gen, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (fusion_model_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = FUSION_SERVER_STOP_TYPE_EOS;
            slot.has_next_token = false;

            FUSION_SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        FUSION_SLT_DBG(slot, "n_gen = %d, n_remaining = %d, next token: %5d '%s'\n", (int) slot.stats.n_gen, slot.n_remaining(), result.tok, token_str.c_str());

        return slot.has_next_token; // continue
    }

    // Probability of the sampled token, set by the caller at the result site.
    // In the non-post-sampling branch the candidate list is optionally moved
    // out so populate_token_probs does not recompute it.
    float fusion_server_token_prob(const fusion_server_slot & slot, fusion_model_token tok, bool post_sampling, int idx,
                                   std::vector<fusion_model_token_data> * precomp_out = nullptr) const {
        if (post_sampling) {
            const auto * cur_p = fusion_common_sampler_get_candidates(slot.smpl.get(), true);
            for (size_t i = 0; i < cur_p->size; i++) {
                if (cur_p->data[i].id == tok) {
                    return cur_p->data[i].p;
                }
            }
            return 1.0f;
        }
        std::vector<fusion_model_token_data> cur =
            fusion_server_get_token_probabilities(ctx_tgt, idx, slot.task->params.sampling.n_probs);
        float prob = 1.0f;
        for (const auto & c : cur) {
            if (c.id == tok) {
                prob = c.p;
                break;
            }
        }
        if (precomp_out != nullptr) {
            *precomp_out = std::move(cur);
        }
        return prob;
    }

    void populate_token_probs(const fusion_server_slot & slot, fusion_server_completion_token_output & result, bool post_sampling, bool special, int idx,
                              const std::vector<fusion_model_token_data> * precomp = nullptr) const {
        const size_t n_probs_request = slot.task->params.sampling.n_probs;

        if (post_sampling) {
            const auto * cur_p = fusion_common_sampler_get_candidates(slot.smpl.get(), true);
            const size_t max_probs = cur_p->size;
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                // Some samplers do return 0.0 probabilities, others don't.
                // Filter 0.0 probailities, to ensure the behavior is consistent.
                if (cur_p->data[i].p == 0.0) {
                    break;
                }

                result.probs.push_back({
                    cur_p->data[i].id,
                    fusion_common_token_to_piece(ctx_tgt, cur_p->data[i].id, special),
                    cur_p->data[i].p
                });
            }
        } else {
            const std::vector<fusion_model_token_data> owned =
                precomp != nullptr ? std::vector<fusion_model_token_data>() :
                                     fusion_server_get_token_probabilities(ctx_tgt, idx, n_probs_request);
            const std::vector<fusion_model_token_data> & cur = precomp != nullptr ? *precomp : owned;
            const size_t n_probs = std::min(cur.size(), n_probs_request);

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur[i].id,
                    fusion_common_token_to_piece(ctx_tgt, cur[i].id, special),
                    cur[i].p
                });
            }
        }
    }

    void send_error(const fusion_server_task & task, const std::string & error, const enum fusion_server_error_type type = FUSION_SERVER_ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const fusion_server_slot & slot, const std::string & error, const enum fusion_server_error_type type = FUSION_SERVER_ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    void send_error(const int id_task, const std::string & error, const enum fusion_server_error_type type = FUSION_SERVER_ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        FUSION_SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

        if (type == FUSION_SERVER_ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            FUSION_TENSOR_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
        }

        auto res = std::make_unique<fusion_server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        queue_results.send(std::move(res));
    }

    void send_partial_response(fusion_server_slot & slot, const fusion_server_completion_token_output & tkn, bool is_progress, bool is_begin = false) {
        auto res = std::make_unique<fusion_server_task_result_cmpl_partial>();

        res->id    = slot.task->id;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.stats.n_prompt_cached;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = slot.stats.fusion_server_t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = slot.generated.substr(slot.n_sent_text - tkn.text_to_send.size(), tkn.text_to_send.size());
            res->tokens.assign(1, tkn.tok);
        }

        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != FUSION_SERVER_STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            res->stats = slot.stats;
        }

        queue_results.send(std::move(res));
    }

    void send_tts_result(fusion_server_slot & slot, int32_t sample_rate, const char * data, size_t data_len, bool final) {
        auto res = std::make_unique<fusion_server_task_result_tts>();

        res->id          = slot.task->id;
        res->sample_rate = sample_rate;
        res->audio.assign(data, data_len);
        res->final       = final;

        queue_results.send(std::move(res));
    }

    void send_final_response(fusion_server_slot & slot) {
        auto res = std::make_unique<fusion_server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = slot.id;


        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated.text;
        }

        // in stream mode, content and tokens are already in last partial chunk
        if (slot.task->params.stream) {
            res->content     = {};
            res->tokens      = fusion_model_tokens{};
        } else {
            res->content     = std::move(slot.generated);
            res->tokens      = std::move(slot.generated_tokens);
        }
        res->stats           = slot.stats;
        res->prompt          = slot.task->tokens.fusion_server_detokenize(ctx_tgt, true);
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated             = slot.truncated;
        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->n_tokens_cached       = slot.prompt.n_tokens();
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == FUSION_SERVER_STOP_TYPE_WORD) {
                const fusion_model_tokens stop_word_toks = fusion_common_tokenize(ctx_tgt, slot.stopping_word, false);

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<fusion_server_completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<fusion_server_completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        queue_results.send(std::move(res));
    }

    void send_embedding(const fusion_server_slot & slot, const fusion_common_batch & batch) {
        auto res = std::make_unique<fusion_server_task_result_embd>();
        res->id        = slot.task->id;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        const int n_embd_out = fusion_model_model_n_embd_out(model_tgt);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = nullptr;
            if (fusion_model_get_pooling_type(slot.ctx_tgt) == FUSION_MODEL_POOLING_TYPE_NONE) {
                embd = fusion_model_get_embeddings_ith(slot.ctx_tgt, i);
            } else {
                embd = fusion_model_get_embeddings_seq(slot.ctx_tgt, batch.tokens[i].seq_id);
            }

            if (embd == nullptr) {
                FUSION_SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // normalize only when there is pooling
            if (fusion_model_get_pooling_type(slot.ctx_tgt) != FUSION_MODEL_POOLING_TYPE_NONE) {
                fusion_common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        FUSION_SLT_DBG(slot, "%s", "sending embeddings\n");

        queue_results.send(std::move(res));
    }

    void send_decision(const fusion_server_slot & slot, const fusion_common_batch & batch, int32_t i_batch) {
        auto res = std::make_unique<fusion_server_task_result_decision>();
        res->id       = slot.task->id;
        res->n_tokens = slot.task->n_tokens();

        const auto & fusion_server_decision = slot.task->fusion_server_decision;

        if (fusion_server_decision.pooled) {
            const float * embd = fusion_model_get_embeddings_seq(slot.ctx_tgt, slot.id);
            if (embd == nullptr) {
                send_error(slot, "failed to get the class scores", FUSION_SERVER_ERROR_TYPE_SERVER);
                return;
            }
            res->scores.assign(embd, embd + fusion_model_model_n_embd_out(model_tgt));
        } else if (!fusion_server_decision.labels.empty()) {
            const int32_t n_vocab = fusion_model_vocab_n_tokens(vocab);
            const size_t  n_out   = fusion_server_decision.label_groups.empty() ? fusion_server_decision.labels.size() : fusion_server_decision.label_groups.size();
            FUSION_TENSOR_ASSERT(fusion_server_decision.label_pos.empty() || fusion_server_decision.label_pos.size() == n_out);
            size_t i = 0;
            for (size_t o = 0; o < n_out; o++) {
                const int32_t i_out  = fusion_server_decision.label_pos.empty() ? i_batch : i_batch - (slot.task->n_tokens() - 1 - fusion_server_decision.label_pos[o]);
                const float * logits = fusion_model_get_logits_ith(slot.ctx_tgt, i_out);
                if (logits == nullptr) {
                    send_error(slot, "failed to get logits", FUSION_SERVER_ERROR_TYPE_SERVER);
                    return;
                }
                const size_t n = fusion_server_decision.label_groups.empty() ? 1 : fusion_server_decision.label_groups[o];
                FUSION_TENSOR_ASSERT(n > 0 && i + n <= fusion_server_decision.labels.size());
                float score = -INFINITY;
                for (size_t j = i; j < i + n; j++) {
                    FUSION_TENSOR_ASSERT(fusion_server_decision.labels[j] >= 0 && fusion_server_decision.labels[j] < n_vocab);
                    score = std::max(score, logits[fusion_server_decision.labels[j]]);
                }
                res->scores.push_back(score);
                i += n;
            }
        } else {
            // the outputs of this slot in this batch are the last tokens of the prompt
            std::vector<int32_t> idx;
            for (int i = 0; i < batch.size(); ++i) {
                if (batch.tokens[i].output && batch.tokens[i].seq_id == slot.id) {
                    idx.push_back(i);
                }
            }
            const int32_t fusion_server_pos_first = slot.prompt.n_tokens() - (int32_t) idx.size();
            auto get_embd = [&](int32_t pos) -> const float * {
                const int32_t i = pos - fusion_server_pos_first;
                return i >= 0 && i < (int32_t) idx.size() ? fusion_model_get_embeddings_ith(slot.ctx_tgt, idx[i]) : nullptr;
            };

            // joint head (decision model): one score per option span
            for (size_t i = 0; i < fusion_server_decision.span_types.size(); i++) {
                if (fusion_server_decision.span_types[i] != FUSION_MODEL_POOL_SPAN_TYPE_DECISION_OPTION) {
                    continue;
                }
                const float * embd = fusion_model_get_embeddings_pool_span(slot.ctx_tgt, i + 1);
                if (embd == nullptr) {
                    send_error(slot, "failed to get embeddings", FUSION_SERVER_ERROR_TYPE_SERVER);
                    return;
                }
                res->scores.push_back(embd[0]);
            }

            const int32_t n_embd_out = fusion_model_model_n_embd_out(model_tgt);
            const int32_t n_pointer  = n_embd_out / 2;
            const float * embd_q = fusion_server_decision.pointer >= 0 ? get_embd(fusion_server_decision.pointer) : nullptr;
            FUSION_TENSOR_ASSERT(fusion_server_decision.column >= 0 && fusion_server_decision.column < n_embd_out);

            for (const int32_t marker : fusion_server_decision.markers) {
                const float * embd = get_embd(marker);
                if (embd == nullptr || (fusion_server_decision.pointer >= 0 && embd_q == nullptr)) {
                    send_error(slot, "failed to get embeddings, the question and its options must fit in one batch", FUSION_SERVER_ERROR_TYPE_SERVER);
                    return;
                }
                if (fusion_server_decision.pointer < 0) {
                    res->scores.push_back(embd[fusion_server_decision.column]);
                    continue;
                }
                float dot = 0.0f;
                for (int32_t i = 0; i < n_pointer; i++) {
                    dot += embd_q[i] * embd[n_pointer + i];
                }
                res->scores.push_back(dot / sqrtf((float) n_pointer));
            }
        }

        FUSION_SLT_DBG(slot, "%s", "sending decision result\n");

        queue_results.send(std::move(res));
    }

    void send_rerank(const fusion_server_slot & slot, const fusion_common_batch & batch) {
        auto res = std::make_unique<fusion_server_task_result_rerank>();
        res->id       = slot.task->id;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = fusion_model_get_embeddings_seq(ctx_tgt, batch.tokens[i].seq_id);
            if (embd == NULL) {
                embd = fusion_model_get_embeddings_ith(ctx_tgt, i);
            }

            if (embd == NULL) {
                FUSION_SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->score = -1e6;
                continue;
            }

            res->score = embd[0];
        }

        FUSION_SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

        queue_results.send(std::move(res));
    }

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(fusion_server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = fusion_server_process_mtmd_prompt(mctx, prompt, task.cli_files, init_opt);
            } else {
                task.tokens = std::move(fusion_server_tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    std::vector<fusion_server_slot *> fusion_server_get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
        std::vector<fusion_server_slot *> free_slots;
        for (int id : slot_sched.fusion_server_get_free_slots(get_slot_infos(), n_slots_needed, exclude_id_slot)) {
            free_slots.push_back(get_slot_by_id(id));
        }
        return free_slots;
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(fusion_server_slot & parent_slot, std::vector<fusion_server_slot *> & child_slots, fusion_server_task && parent_task) {
        FUSION_TENSOR_ASSERT(!parent_slot.is_processing());
        FUSION_TENSOR_ASSERT(parent_task.fusion_server_is_parent());
        FUSION_TENSOR_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        FUSION_SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

        // to be called in case of failure to release all launched slots
        auto release_slots = [this, id_parent]() {
            for (auto & slot : slots) {
                if (slot.is_processing() && (
                        slot.task->id == id_parent ||
                        slot.task->id_parent == id_parent
                )) {
                    slot.fusion_server_release();
                }
            }
        };

        // launch all child tasks first
        size_t idx = 0;
        FUSION_TENSOR_ASSERT(child_slots.size() == parent_task.child_tasks.size());
        for (auto * slot : child_slots) {
            // keep the state that the child task is about to overwrite
            if (prompt_cache && slot->prompt_save(*prompt_cache)) {
                prompt_cache->update();
            }

            int id_child = parent_task.child_tasks[idx].id;
            if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
                FUSION_SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
                release_slots();
                return false;
            }
            idx++;
        }

        // finally, launch the parent task
        if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
            FUSION_SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
            release_slots();
            return false;
        }

        return true;
    }

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    void create_checkpoint(fusion_server_slot & slot, const int64_t n_tokens_cur, fusion_model_pos pos_min, fusion_model_pos pos_max) {
        const int id_task = slot.task->id;

        // the checkpoints of the current task, of the last min-step tokens and the oldest one are kept
        // before the last min-step tokens, only the newest checkpoint of every min-step span is kept
        {
            const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;

            int64_t next = n_tokens_new;
            for (auto it = slot.prompt.checkpoints.end(); it != slot.prompt.checkpoints.begin(); ) {
                --it;
                const auto & cur = **it;

                const bool keep =
                    cur.id_task == id_task ||
                    it == slot.prompt.checkpoints.begin() ||
                    cur.n_tokens + params_base.checkpoint_min_step >= n_tokens_new ||
                    cur.n_tokens + params_base.checkpoint_min_step <= next;

                if (!keep) {
                    FUSION_SLT_TRC(slot, "erasing context checkpoint too close to a later one (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                            cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

                    it = slot.prompt.checkpoints.erase(it);
                    continue;
                }

                next = cur.n_tokens;
            }
        }

        while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
            // make room for the new checkpoint, if needed
            const auto & cur = *slot.prompt.checkpoints.front();

            FUSION_SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                    cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

            slot.prompt.checkpoints.erase(slot.prompt.checkpoints.begin());
        }

        // replace an existing checkpoint at the same n_tokens instead of appending a duplicate
        {
            const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;
            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
                if ((*it)->n_tokens == n_tokens_new) {
                    FUSION_SLT_TRC(slot, "superseding context checkpoint at n_tokens = %" PRId64 "\n", (*it)->n_tokens);
                    it = slot.prompt.checkpoints.erase(it);
                } else {
                    ++it;
                }
            }
        }

        auto ckpt = std::make_shared<fusion_common_prompt_checkpoint>();
        auto & cur = *ckpt;

        cur.id_task = id_task;

        // [TAG_CHECKPOINTS_FIX_POS_MIN]
        // NOT-IMPLEMENTED-TRACKED[E-077]: pos_min/pos_max below record the KV
        // range at creation time, but the saved PARTIAL_ONLY state does not
        // provably cover that whole range for SWA models. Blocked: the
        // state-save API (fusion_model_state_get_data) returns no
        // actual-covered-range out-param, and checkpoint consumers
        // (load/trim at pos_max+1) rely on these fields; fixing this needs
        // the core to report the covered range (or the upstream fix).
        cur.update_pos(slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max);

        cur.update_tgt(ctx_tgt, slot.id, FUSION_MODEL_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        cur.update_dft(ctx_dft, slot.id, FUSION_MODEL_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        // stash the draft's speculative state with the checkpoint
        fusion_common_speculative_get_state(spec.get(), slot.id, cur.data_spec);

        slot.prompt.checkpoints.push_back(std::move(ckpt));

        FUSION_SLT_TRC(slot,
                "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
                cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);
    }

    // checkpoints are appended to the slot save file, after the fusion model state payload
    // they cannot be recreated from the final state alone (a recurrent state cannot be rewound)
    static constexpr uint32_t SLOT_CKPT_MAGIC   = 0x504b4353; // "SCKP"
    static constexpr uint32_t SLOT_CKPT_VERSION = 1;

    static bool fusion_server_ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read) {
        if (!ifs.read((char *) dst, size)) {
            return false;
        }
        n_read += size;
        return true;
    }

    template <typename Buf>
    static bool fusion_server_ckpt_read_buf(std::ifstream & ifs, Buf & buf, size_t n_avail, size_t & n_read) {
        uint64_t n = 0;
        // check the size against the bytes left in the file before allocating, the size field may be corrupted
        if (!fusion_server_ckpt_read(ifs, &n, sizeof(n), n_read) || n > n_avail - n_read) {
            return false;
        }
        buf.resize(n);
        return n == 0 || fusion_server_ckpt_read(ifs, buf.data(), n, n_read);
    }

    static void fusion_server_ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written) {
        ofs.write((const char *) src, size);
        n_written += size;
    }

    template <typename Buf>
    static void fusion_server_ckpt_write_buf(std::ofstream & ofs, const Buf & buf, size_t & n_written) {
        const uint64_t n = buf.size();
        fusion_server_ckpt_write(ofs, &n, sizeof(n), n_written);
        if (n > 0) {
            fusion_server_ckpt_write(ofs, buf.data(), n, n_written);
        }
    }

    // returns false if the appendix could not be written completely
    bool save_slot_checkpoints(const std::string & filepath, const fusion_server_slot & slot, size_t & n_written) const {
        n_written = 0;
        if (slot.prompt.checkpoints.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            FUSION_SLT_WRN(slot, "failed to append context checkpoints to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_CKPT_MAGIC;
        const uint32_t version = SLOT_CKPT_VERSION;
        const uint32_t count   = (uint32_t) slot.prompt.checkpoints.size();
        fusion_server_ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        fusion_server_ckpt_write(ofs, &version, sizeof(version), n_written);
        fusion_server_ckpt_write(ofs, &count,   sizeof(count),   n_written);
        for (const auto & ckpt : slot.prompt.checkpoints) {
            const auto & cur = *ckpt;
            fusion_server_ckpt_write(ofs, &cur.n_tokens, sizeof(cur.n_tokens), n_written);
            fusion_server_ckpt_write(ofs, &cur.pos_min,  sizeof(cur.pos_min),  n_written);
            fusion_server_ckpt_write(ofs, &cur.pos_max,  sizeof(cur.pos_max),  n_written);
            fusion_server_ckpt_write_buf(ofs, cur.data_tgt,  n_written);
            fusion_server_ckpt_write_buf(ofs, cur.data_dft,  n_written);
            fusion_server_ckpt_write_buf(ofs, cur.data_spec, n_written);
        }
        ofs.flush();
        if (!ofs) {
            FUSION_SLT_WRN(slot, "failed to append context checkpoints to '%s' - the appendix is incomplete\n", filepath.c_str());
            return false;
        }
        FUSION_SLT_INF(slot, "appended %u context checkpoint(s) (%.3f MiB) to '%s'\n",
                count, (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable appendix
    size_t load_slot_checkpoints(const std::string & filepath, size_t offset, fusion_server_slot & slot) const {
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset; // bytes after the fusion model state payload
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        uint32_t count   = 0;
        if (!fusion_server_ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_CKPT_MAGIC) {
            return 0;
        }
        if (!fusion_server_ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_CKPT_VERSION ||
            !fusion_server_ckpt_read(ifs, &count,   sizeof(count),   n_read)) {
            FUSION_SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        std::list<std::shared_ptr<fusion_common_prompt_checkpoint>> checkpoints;
        for (uint32_t i = 0; i < count; ++i) {
            auto ckpt = std::make_shared<fusion_common_prompt_checkpoint>();
            auto & cur = *ckpt;
            cur.id_task = -1; // not created by a task - marks a checkpoint restored from a slot file
            if (!fusion_server_ckpt_read(ifs, &cur.n_tokens, sizeof(cur.n_tokens), n_read) ||
                !fusion_server_ckpt_read(ifs, &cur.pos_min,  sizeof(cur.pos_min),  n_read) ||
                !fusion_server_ckpt_read(ifs, &cur.pos_max,  sizeof(cur.pos_max),  n_read) ||
                !fusion_server_ckpt_read_buf(ifs, cur.data_tgt,  n_avail, n_read) ||
                !fusion_server_ckpt_read_buf(ifs, cur.data_dft,  n_avail, n_read) ||
                !fusion_server_ckpt_read_buf(ifs, cur.data_spec, n_avail, n_read)) {
                FUSION_SLT_WRN(slot, "truncated context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            // a saved checkpoint always holds a target state - an empty blob would roll back without restoring anything
            if (cur.data_tgt.empty()) {
                FUSION_SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            checkpoints.push_back(std::move(ckpt));
            if (checkpoints.size() > (size_t) params_base.n_ctx_checkpoints) {
                checkpoints.pop_front();
            }
        }
        // the slot file does not check the draft context - test-load one draft checkpoint, drop the draft data if it does not fit
        if (ctx_dft != nullptr && !checkpoints.empty() && !checkpoints.back()->data_dft.empty()) {
            const bool ok = checkpoints.back()->load_dft(ctx_dft, slot.id, FUSION_MODEL_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            fusion_model_memory_seq_rm(fusion_model_get_memory(ctx_dft), slot.id, -1, -1);
            if (!ok) {
                FUSION_SLT_WRN(slot, "draft context checkpoint data in '%s' does not match the draft context - dropped\n", filepath.c_str());
                for (auto & cur : checkpoints) {
                    cur->clear_dft();
                }
            }
        }
        slot.prompt.checkpoints.assign(checkpoints.begin(), checkpoints.end());
        FUSION_SLT_INF(slot, "restored %zu context checkpoint(s) from '%s'\n", slot.prompt.checkpoints.size(), filepath.c_str());
        return n_read;
    }

    // the live draft state follows the checkpoints: the full draft context and the speculative state
    // the fusion model state payload holds the target context only
    static constexpr uint32_t SLOT_DRAFT_MAGIC   = 0x54464453; // "SDFT"
    static constexpr uint32_t SLOT_DRAFT_VERSION = 1;

    // the prompt's LoRA configuration follows the draft state (E-113):
    // per-adapter path + scale + task/prefix strings; the runtime adapter
    // pointer is re-resolved by path on restore
    static constexpr uint32_t SLOT_LORA_MAGIC   = 0x524f4c53; // "SLOR"
    static constexpr uint32_t SLOT_LORA_VERSION = 1;

    // returns false if the draft state could not be written completely
    bool save_slot_draft(const std::string & filepath, const fusion_server_slot & slot, size_t & n_written) const {
        n_written = 0;
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (ctx_dft != nullptr) {
            data_dft.resize(fusion_model_state_seq_get_size_ext(ctx_dft, slot.id, FUSION_MODEL_STATE_SEQ_FLAGS_NONE));
            fusion_model_state_seq_get_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, FUSION_MODEL_STATE_SEQ_FLAGS_NONE);
        }
        fusion_common_speculative_get_state(spec.get(), slot.id, data_spec);
        if (data_dft.empty() && data_spec.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            FUSION_SLT_WRN(slot, "failed to append the draft state to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_DRAFT_MAGIC;
        const uint32_t version = SLOT_DRAFT_VERSION;
        fusion_server_ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        fusion_server_ckpt_write(ofs, &version, sizeof(version), n_written);
        fusion_server_ckpt_write_buf(ofs, data_dft,  n_written);
        fusion_server_ckpt_write_buf(ofs, data_spec, n_written);
        ofs.flush();
        if (!ofs) {
            FUSION_SLT_WRN(slot, "failed to append the draft state to '%s' - the draft state is incomplete\n", filepath.c_str());
            return false;
        }
        FUSION_SLT_INF(slot, "appended the draft state (%.3f MiB) to '%s'\n", (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable draft state
    // the draft starts empty unless the file holds a draft state that fits the draft context
    size_t load_slot_draft(const std::string & filepath, size_t offset, fusion_server_slot & slot) const {
        if (ctx_dft != nullptr) {
            fusion_model_memory_seq_rm(fusion_model_get_memory(ctx_dft), slot.id, -1, -1);
        }
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset;
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        if (!fusion_server_ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_DRAFT_MAGIC) {
            return 0;
        }
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (!fusion_server_ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_DRAFT_VERSION ||
            !fusion_server_ckpt_read_buf(ifs, data_dft,  n_avail, n_read) ||
            !fusion_server_ckpt_read_buf(ifs, data_spec, n_avail, n_read)) {
            FUSION_SLT_WRN(slot, "invalid draft state in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        if (!data_dft.empty()) {
            if (ctx_dft == nullptr ||
                fusion_model_state_seq_set_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, FUSION_MODEL_STATE_SEQ_FLAGS_NONE) != data_dft.size()) {
                if (ctx_dft != nullptr) {
                    fusion_model_memory_seq_rm(fusion_model_get_memory(ctx_dft), slot.id, -1, -1);
                }
                FUSION_SLT_WRN(slot, "draft state in '%s' does not match the draft context - dropped\n", filepath.c_str());
                return n_read;
            }
        }
        if (!data_spec.empty()) {
            fusion_common_speculative_set_state(spec.get(), slot.id, data_spec);
        }
        FUSION_SLT_INF(slot, "restored the draft state (%.3f MiB) from '%s'\n", (float) n_read / 1024 / 1024, filepath.c_str());
        return n_read;
    }

    // returns false if the LoRA section could not be written completely;
    // an empty LoRA config writes nothing (old files stay valid)
    bool save_slot_lora(const std::string & filepath, const fusion_server_slot & slot, size_t & n_written) const {
        n_written = 0;
        const auto & loras = slot.prompt.fusion_server_lora;
        if (loras.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            FUSION_SLT_WRN(slot, "failed to append the LoRA config to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_LORA_MAGIC;
        const uint32_t version = SLOT_LORA_VERSION;
        const uint64_t count   = loras.size();
        fusion_server_ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        fusion_server_ckpt_write(ofs, &version, sizeof(version), n_written);
        fusion_server_ckpt_write(ofs, &count,   sizeof(count),   n_written);
        for (const auto & lora : loras) {
            fusion_server_ckpt_write_buf(ofs, lora.path,          n_written);
            fusion_server_ckpt_write(ofs, &lora.scale, sizeof(lora.scale), n_written);
            fusion_server_ckpt_write_buf(ofs, lora.task_name,     n_written);
            fusion_server_ckpt_write_buf(ofs, lora.prompt_prefix, n_written);
        }
        ofs.flush();
        if (!ofs) {
            FUSION_SLT_WRN(slot, "failed to append the LoRA config to '%s' - it is incomplete\n", filepath.c_str());
            return false;
        }
        FUSION_SLT_INF(slot, "appended the LoRA config (%zu adapters) to '%s'\n", loras.size(), filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable LoRA
    // section (pre-E-113 files, or an empty saved config). Saved scales are
    // applied to currently loaded adapters matched by path; unmatched
    // entries are dropped with a warning.
    size_t load_slot_lora(const std::string & filepath, size_t offset, fusion_server_slot & slot) {
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset;
        size_t n_read = 0;
        uint32_t magic = 0, version = 0;
        if (!fusion_server_ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_LORA_MAGIC) {
            return 0;
        }
        uint64_t count = 0;
        if (!fusion_server_ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_LORA_VERSION ||
            !fusion_server_ckpt_read(ifs, &count, sizeof(count), n_read)) {
            FUSION_SLT_WRN(slot, "invalid LoRA config in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        std::vector<fusion_common_adapter_lora_info> restored;
        for (uint64_t i = 0; i < count; ++i) {
            fusion_common_adapter_lora_info entry;
            std::string path, task_name, prompt_prefix;
            float scale = 1.0f;
            if (!fusion_server_ckpt_read_buf(ifs, path, n_avail, n_read) ||
                !fusion_server_ckpt_read(ifs, &scale, sizeof(scale), n_read) ||
                !fusion_server_ckpt_read_buf(ifs, task_name, n_avail, n_read) ||
                !fusion_server_ckpt_read_buf(ifs, prompt_prefix, n_avail, n_read)) {
                FUSION_SLT_WRN(slot, "invalid LoRA config in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            entry.path          = path;
            entry.scale         = scale;
            entry.task_name     = task_name;
            entry.prompt_prefix = prompt_prefix;
            restored.push_back(std::move(entry));
        }
        std::vector<fusion_common_adapter_lora_info> applied;
        for (auto & entry : restored) {
            const auto it = std::find_if(lora_adapters.begin(), lora_adapters.end(),
                                         [&](const fusion_common_adapter_lora_info & l) { return l.path == entry.path; });
            if (it == lora_adapters.end()) {
                FUSION_SLT_WRN(slot, "saved LoRA adapter '%s' is not loaded - dropped\n", entry.path.c_str());
                continue;
            }
            entry.ptr = it->ptr;
            applied.push_back(std::move(entry));
        }
        slot.prompt.fusion_server_lora = std::move(applied);
        FUSION_SLT_INF(slot, "restored the LoRA config (%zu adapters) from '%s'\n",
                       slot.prompt.fusion_server_lora.size(), filepath.c_str());
        return n_read;
    }

    // returns false to decline the task, it is offered again after the decode is done
    bool process_single_task(fusion_server_task && task, bool is_yielding) {
        // while yielding, an encode / decode is running and only reading the server state is safe
        if (is_yielding && task.type != FUSION_SERVER_TASK_TYPE_METRICS && task.type != FUSION_SERVER_TASK_TYPE_SLOT_GET) {
            FUSION_SRV_DBG("decoding, decline task, id_task = %d\n", task.id);
            return false;
        }

        switch (task.type) {
            case FUSION_SERVER_TASK_TYPE_COMPLETION:
            case FUSION_SERVER_TASK_TYPE_INFILL:
            case FUSION_SERVER_TASK_TYPE_TRANSCRIBE_RT:
            case FUSION_SERVER_TASK_TYPE_REALTIME:
            case FUSION_SERVER_TASK_TYPE_EMBEDDING:
            case FUSION_SERVER_TASK_TYPE_RERANK:
            case FUSION_SERVER_TASK_TYPE_TTS:
            case FUSION_SERVER_TASK_TYPE_DECISION:
                {
                    if (task.fusion_server_need_sampling() && !fusion_server_decision.fusion_server_can_generate()) {
                        send_error(task, "This model is a decision model without text generation, use /v1/systemone", FUSION_SERVER_ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_task = task.id;

                    const auto plan = slot_sched.fusion_server_select(get_slot_infos(), task, get_task_lora(task), prompt_cache.get());

                    fusion_server_slot * slot = plan.id_slot == -1 ? nullptr : get_slot_by_id(plan.id_slot);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        // if no slot is available, we defer this task for processing later
                        FUSION_SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        queue_tasks.fusion_server_defer(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        FUSION_SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.fusion_server_defer(std::move(task));
                        break;
                    }

                    std::vector<fusion_server_slot *> child_slots;
                    if (task.fusion_server_is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        child_slots = fusion_server_get_free_slots(n_child_tasks, slot->id);
                        if (child_slots.size() < n_child_tasks) {
                            FUSION_SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            queue_tasks.fusion_server_defer(std::move(task));
                            break;
                        }
                    }

                    // the task is not deferred past this point
                    if (plan.update_cache && prompt_cache) {
                        update_prompt_cache(*slot, task);
                    }

                    if (task.fusion_server_is_parent()) {
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            FUSION_SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        FUSION_SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }

                    cache_idle_slots();
                } break;
            case FUSION_SERVER_TASK_TYPE_CANCEL:
                {
                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            slot.fusion_server_release();
                            break;
                        }
                    }
                } break;
            case FUSION_SERVER_TASK_TYPE_CONTROL:
                {
                    auto res = std::make_unique<fusion_server_task_result_control>();
                    res->id = task.id;

                    fusion_server_slot * slot = get_slot_by_cmpl_id(task.params.control_cmpl_id);
                    if (slot == nullptr) {
                        FUSION_SRV_WRN("control %d on unknown completion id=%s, no live slot\n",
                                (int) task.params.control_action, task.params.control_cmpl_id.c_str());
                        res->success = false;
                        res->message = "no active completion for this id";
                        queue_results.send(std::move(res));
                        break;
                    }

                    if (task.params.control_action == FUSION_SERVER_CONTROL_ACTION_REASONING_END) {
                        // the budget sampler only exists when reasoning control was armed
                        if (!slot->task->params.sampling.reasoning_control) {
                            res->success = false;
                            res->message = "reasoning control not enabled for this completion";
                            queue_results.send(std::move(res));
                            break;
                        }
                        // act on the live slot mid generation, never defer
                        fusion_common_sampler_reasoning_budget_force(slot->smpl.get());
                        res->success = true;
                    } else if (slot->rt) {
                        // a cancel acts now, everything else runs after what is already queued
                        if (task.params.control_action == FUSION_SERVER_CONTROL_ACTION_RESPONSE_CANCEL) {
                            slot->rt->fusion_server_cancel();
                        } else {
                            slot->rt->push({
                                task.params.control_action,
                                std::move(task.params.control_text),
                                std::move(task.params.control_audio),
                                task.params.control_response,
                            });
                        }
                        slot->audio_wait = false;
                        res->success = true;
                    } else if (task.params.control_action == FUSION_SERVER_CONTROL_ACTION_AUDIO_APPEND
                            || task.params.control_action == FUSION_SERVER_CONTROL_ACTION_AUDIO_COMMIT
                            || task.params.control_action == FUSION_SERVER_CONTROL_ACTION_AUDIO_END) {
                        if (!slot->audio_stream) {
                            res->success = false;
                            res->message = "not a realtime transcription slot";
                        } else {
                            auto * stream = slot->audio_stream.get();
                            if (task.params.control_action == FUSION_SERVER_CONTROL_ACTION_AUDIO_APPEND) {
                                fusion_mtmd_audio_stream_push(stream, task.params.control_audio.data(), task.params.control_audio.size());
                            } else {
                                const int32_t ret = fusion_mtmd_audio_stream_flush(stream, task.params.control_action == FUSION_SERVER_CONTROL_ACTION_AUDIO_END);
                                // a non-final commit completes its item once the rows of its audio are decoded
                                if (ret == 0 && task.params.control_action == FUSION_SERVER_CONTROL_ACTION_AUDIO_COMMIT) {
                                    slot->audio_commit_rows.push_back(fusion_mtmd_audio_stream_get_n_rows_flushed(stream));
                                }
                            }
                            slot->audio_wait = false;
                            res->success = true;
                        }
                    } else {
                        res->success = false;
                        res->message = "unknown control action";
                    }

                    queue_results.send(std::move(res));
                } break;
            case FUSION_SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case FUSION_SERVER_TASK_TYPE_METRICS:
                {
                    int n_processing_slots = 0;

                    for (fusion_server_slot & slot : slots) {
                        if (slot.is_processing()) {
                            n_processing_slots++;
                        }
                    }
                    FUSION_SRV_DBG("n_processing_slots = %d\n", n_processing_slots);

                    auto res = std::make_unique<fusion_server_task_result_metrics>();
                    res->id                  = task.id;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.fusion_server_queue_tasks_deferred_size();
                    res->metrics             = metrics;

                    if (task.metrics_reset_bucket) {
                        metrics.fusion_server_reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case FUSION_SERVER_TASK_TYPE_SLOT_GET:
                {
                    fusion_server_json slots_data = fusion_server_json::array();

                    int n_idle_slots = 0;

                    for (fusion_server_slot & slot : slots) {
                        if (!slot.is_processing()) {
                            n_idle_slots++;
                        }

                        slots_data.push_back(slot.fusion_server_to_json(slots_debug == 0));
                    }
                    FUSION_SRV_DBG("n_idle_slots = %d\n", n_idle_slots);

                    auto res = std::make_unique<fusion_server_task_result_slots>();
                    res->id           = task.id;
                    res->slots_data   = std::move(slots_data);
                    res->n_idle_slots = n_idle_slots;

                    queue_results.send(std::move(res));
                } break;
            case FUSION_SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    const int id_slot = task.fusion_server_slot_action.id_slot;
                    fusion_server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        FUSION_SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.fusion_server_defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = fusion_tensor_time_us();

                    std::string filename = task.fusion_server_slot_action.filename;
                    std::string filepath = task.fusion_server_slot_action.filepath;

                    std::vector<char> packed;
                    try {
                        packed = slot->prompt.tokens.fusion_server_serialize();
                    } catch (const std::exception & err) {
                        send_error(task, err.what(), FUSION_SERVER_ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    FUSION_TENSOR_ASSERT(packed.size() % sizeof(fusion_model_token) == 0);
                    const size_t nwrite = fusion_model_state_seq_save_file(
                        ctx_tgt, filepath.c_str(), slot->id,
                        reinterpret_cast<const fusion_model_token *>(packed.data()), packed.size() / sizeof(fusion_model_token));
                    if (nwrite == 0) {
                        send_error(task, "Unable to save slot", FUSION_SERVER_ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_ckpt = 0;
                    if (!save_slot_checkpoints(filepath, *slot, nwrite_ckpt)) {
                        send_error(task, "Unable to save slot: incomplete context checkpoints", FUSION_SERVER_ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_dft = 0;
                    if (!save_slot_draft(filepath, *slot, nwrite_dft)) {
                        send_error(task, "Unable to save slot: incomplete draft state", FUSION_SERVER_ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_lora = 0;
                    if (!save_slot_lora(filepath, *slot, nwrite_lora)) {
                        send_error(task, "Unable to save slot: incomplete LoRA config", FUSION_SERVER_ERROR_TYPE_SERVER);
                        break;
                    }

                    const int64_t t_end = fusion_tensor_time_us();
                    const double t_save_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<fusion_server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = true;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nwrite + nwrite_ckpt + nwrite_dft + nwrite_lora;
                    res->t_ms     = t_save_ms;
                    queue_results.send(std::move(res));
                } break;
            case FUSION_SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    const int id_slot = task.fusion_server_slot_action.id_slot;
                    fusion_server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        FUSION_SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.fusion_server_defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = fusion_tensor_time_us();

                    std::string filename = task.fusion_server_slot_action.filename;
                    std::string filepath = task.fusion_server_slot_action.filepath;

                    size_t nread = 0;
                    try {
                        size_t n_packed = 0;
                        fusion_model_tokens packed;
                        nread = fusion_model_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, nullptr, 0, &n_packed);
                        if (nread != 0) {
                            packed.resize(std::max<size_t>(1, n_packed));
                            nread = fusion_model_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, packed.data(), packed.size(), &n_packed);
                        }
                        if (nread == 0) {
                            throw std::runtime_error("No available space in KV cache or invalid slot save file");
                        }
                        packed.resize(n_packed);

                        fusion_server_tokens restored = fusion_server_tokens::fusion_server_deserialize(packed, mctx != nullptr);

                        if (restored.size() > (size_t) slot->n_ctx) {
                            throw std::runtime_error("Restored prompt does not fit in the slot context");
                        }

                        if (!restored.fusion_server_validate(ctx_tgt)) {
                            throw std::runtime_error("Invalid tokens in slot save file");
                        }

                        slot->prompt.clear();
                        slot->prompt.tokens = std::move(restored);
                    } catch (const std::exception & err) {
                        slot->prompt_clear();
                        send_error(task, std::string("Unable to restore slot: ") + err.what(), FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }

                    // nread is the end offset of the fusion model state payload within the file
                    const size_t nread_ckpt = load_slot_checkpoints(filepath, nread, *slot);
                    const size_t nread_dft  = load_slot_draft(filepath, nread + nread_ckpt, *slot);
                    const size_t nread_lora = load_slot_lora(filepath, nread + nread_ckpt + nread_dft, *slot);

                    const int64_t t_end = fusion_tensor_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<fusion_server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nread + nread_ckpt + nread_dft + nread_lora;
                    res->t_ms     = t_restore_ms;
                    queue_results.send(std::move(res));
                } break;
            case FUSION_SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    const int id_slot = task.fusion_server_slot_action.id_slot;
                    fusion_server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        FUSION_SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.fusion_server_defer(std::move(task));
                        break;
                    }

                    // Erase token cache
                    const size_t n_erased = slot->prompt.tokens.size();

                    slot->prompt_clear();

                    auto res = std::make_unique<fusion_server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
            case FUSION_SERVER_TASK_TYPE_GET_LORA:
                {
                    auto & loras = lora_adapters;
                    auto res = std::make_unique<fusion_server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & fusion_server_lora = loras[i];
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = fusion_model_adapter_get_alora_n_invocation_tokens(fusion_server_lora.ptr);
                        fusion_model_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const fusion_model_token * alora_tokens = fusion_model_adapter_get_alora_invocation_tokens(fusion_server_lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += fusion_common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(fusion_server_task_result_get_lora::fusion_server_lora{
                            fusion_server_lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    queue_results.send(std::move(res));
                } break;
            case FUSION_SERVER_TASK_TYPE_SET_LORA:
                {
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        FUSION_SRV_TRC("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    lora_adapters = new_loras;
                    auto res = std::make_unique<fusion_server_task_result_apply_lora>();
                    res->id = task.id;
                    queue_results.send(std::move(res));
                } break;
        }

        return true;
    }

    void iterate(std::vector<fusion_server_slot> & slots, std::function<void(fusion_server_slot &)> callback) {
        for (int pass = 0; pass < 2; ++pass) {
            for (auto & slot : slots) {
                const bool fusion_server_is_child = slot.is_processing() && slot.task->fusion_server_is_child();
                if (fusion_server_is_child != (pass == 1)) {
                    continue;
                }
                try {
                    callback(slot);
                } catch (const std::exception & e) {
                    FUSION_SLT_ERR(slot, "got exception: %s\n", e.what());
                    send_error(slot, std::string("got exception: ") + e.what(), FUSION_SERVER_ERROR_TYPE_SERVER);
                    slot.fusion_server_release();
                }
            }
        }
    }

    void iterate(std::vector<fusion_server_slot *> & slots, std::function<void(fusion_server_slot &)> callback) {
        for (auto & slot : slots) {
            try {
                callback(*slot);
            } catch (const std::exception & e) {
                FUSION_SLT_ERR(*slot, "got exception: %s\n", e.what());
                send_error(*slot, std::string("got exception: ") + e.what(), FUSION_SERVER_ERROR_TYPE_SERVER);
                slot->fusion_server_release();
            }
        }
    }

    void abort_all_slots(const std::string & reason) {
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                send_error(slot, reason, FUSION_SERVER_ERROR_TYPE_SERVER);
                slot.fusion_server_release();

                // The failed batch may not have reached memory, so the cached prompt cannot be trusted.
                slot.prompt_clear();
            }
        }
    }

    // @ngxson : for debugging only
    int64_t t_pre_decode  = 0;
    int64_t t_decode      = 0;
    int64_t t_post_decode = 0;
    int64_t t_sampl       = 0;
    int64_t n_pre_decode  = 0;
    int64_t n_decode      = 0;
    int64_t n_post_decode = 0;
    int64_t n_sampl       = 0;
// #define DEBUG_TIMINGS
#ifdef DEBUG_TIMINGS
    struct scoped_timer {
        int64_t & t;
        int64_t & n;
        int64_t t_start;
        scoped_timer(int64_t & t_, int64_t & n_) : t(t_), n(n_) {
            t_start = fusion_tensor_time_us();
        }
        ~scoped_timer() {
            t += fusion_tensor_time_us() - t_start;
            n++;
        }
    };
#else
    struct scoped_timer {
        scoped_timer(int64_t &, int64_t &) {}
        ~scoped_timer() {}
    };
#endif

    // fill slot.inp_embd with the next rows of the audio stream
    // returns false if the slot has nothing to decode now
    bool slot_audio_step(fusion_server_slot & slot) {
        if (!slot.inp_embd.empty()) {
            return true; // rows from a previous step, not decoded yet
        }

        const int32_t n = fusion_mtmd_audio_stream_step(slot.audio_stream.get(), slot.sampled);

        // complete the commits whose rows have their text sampled, before the new rows: their text goes to the next item
        const int64_t n_rows = fusion_mtmd_audio_stream_get_n_rows(slot.audio_stream.get());
        while (!slot.audio_commit_rows.empty() && slot.audio_commit_rows.front() <= n_rows) {
            slot.audio_commit_rows.pop_front();
            auto res = std::make_unique<fusion_server_task_result_cmpl_partial>();
            res->id                   = slot.task->id;
            res->n_decoded            = slot.stats.n_gen;
            res->n_prompt_tokens      = slot.task->n_tokens();
            res->res_type             = slot.task->params.res_type;
            res->oaicompat_model      = slot.task->params.oaicompat_model;
            res->oaicompat_cmpl_id    = slot.task->params.oaicompat_cmpl_id;
            res->audio_commit_drained = true;
            queue_results.send(std::move(res));
        }

        if (n > 0) {
            // new sequence (e.g. live ASR restart): drop the old one, the text goes on in a new line
            if (fusion_mtmd_audio_stream_is_seq_start(slot.audio_stream.get())) {
                slot.prompt_clear();
                if (slot.n_sent_text > 0) {
                    fusion_server_completion_token_output sep;
                    sep.tok          = FUSION_MODEL_TOKEN_NULL;
                    sep.text_to_send = "\n";
                    slot.generated.append(fusion_common_chat_input(sep.text_to_send));
                    slot.n_sent_text += sep.text_to_send.size();
                    send_partial_response(slot, sep, false);
                }
            }
            const float * rows = fusion_mtmd_audio_stream_get_output_embd(slot.audio_stream.get());
            slot.inp_embd.assign(rows, rows + (size_t) n * batch.n_embd);
            slot.audio_wait = false;
            return true;
        }
        if (n == 0) {
            slot.audio_wait = true;
            return false;
        }
        if (n == -2) {
            send_error(slot, "audio stream error", FUSION_SERVER_ERROR_TYPE_SERVER);
            slot.fusion_server_release();
            return false;
        }

        // end of stream
        slot.stop           = FUSION_SERVER_STOP_TYPE_EOS;
        slot.has_next_token = false;
        slot.print_timings();
        send_final_response(slot);
        slot.fusion_server_release();
        return false;
    }

    void update_slots() {
#ifdef DEBUG_TIMINGS
        static int64_t t_prev = 0;
        int64_t t_start = fusion_tensor_time_us();
        if (t_start - t_prev > 5 * 1000 * 1000) { // every 5 seconds
            t_prev = t_start;
            FUSION_SRV_INF("n_pre_decode      = %" PRId64 "\n", n_pre_decode);
            FUSION_SRV_INF("avg t_pre_decode  = %f ms\n", (double) t_pre_decode / n_pre_decode / 1000.0);
            FUSION_SRV_INF("avg t_decode      = %f ms\n", (double) t_decode / n_decode / 1000.0);
            FUSION_SRV_INF("avg t_post_decode = %f ms\n", (double) t_post_decode / n_post_decode / 1000.0);
            FUSION_SRV_INF("avg t_sampl       = %f ms\n", (double) t_sampl / n_sampl / 1000.0);
        }
#endif

        // check if all slots are idle
        // a realtime slot waiting for audio has no work, the next audio control task wakes the loop
        {
            bool all_idle = true;

            for (auto & slot : slots) {
                if (slot.is_processing() && !slot.audio_wait) {
                    all_idle = false;
                    break;
                }
            }

            if (all_idle) {
                FUSION_SRV_TRC("%s", "all slots are idle\n");

                metrics_flush_idle();

                return; // skip further processing

            } else {
                FUSION_SRV_DBG("%s", "posting NEXT_RESPONSE\n");

                fusion_server_task task(FUSION_SERVER_TASK_TYPE_NEXT_RESPONSE);
                task.id = queue_tasks.fusion_server_get_new_id();
                queue_tasks.post(std::move(task));
            }
        }

        try {
            scoped_timer t(t_pre_decode, n_pre_decode);
            pre_decode();
        } catch (const std::exception & e) {
            FUSION_SRV_ERR("pre_decode() failed: %s\n", e.what());
            abort_all_slots("pre_decode() failed: " + std::string(e.what()));

            // the batch is half-built and not rendered, skip now to avoid UB
            return;
        }

        // note: TTS slots bypass the shared batch entirely
        try {
            process_tts_slots();
        } catch (const std::exception & e) {
            FUSION_SRV_ERR("process_tts_slots() failed: %s\n", e.what());
            abort_all_slots("process_tts_slots() failed: " + std::string(e.what()));
        }

        // so do the realtime conversations
        try {
            process_realtime_slots();
        } catch (const std::exception & e) {
            FUSION_SRV_ERR("process_realtime_slots() failed: %s\n", e.what());
            abort_all_slots("process_realtime_slots() failed: " + std::string(e.what()));
        }

        FUSION_TENSOR_ASSERT(batch.slot_batched || batch.size() == 0);

        if (batch.slot_batched) {
            auto & slot_batched = batch.slot_batched;

            // apply lora, only need to do it once per batch (E-080: the
            // disable/re-enable state lives on the batch; see alora_*())
            fusion_common_set_adapter_lora(ctx_tgt, slot_batched->fusion_server_lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (batch.alora_is_disabled()) {
                FUSION_SRV_DBG("re-enabling alora with scale %f\n", batch.alora_scale);
                slot_batched->fusion_server_lora[batch.alora_disabled_id].scale = batch.alora_scale;
                batch.alora_reenable();
            }

            fusion_model_set_embeddings(ctx_tgt, slot_batched->fusion_server_need_embd());
        }

        int32_t off_next = 0;
        int32_t n_batch = fusion_model_n_batch(ctx_tgt);
        for (int32_t off = 0; off < batch.size(); off = off_next) {
            const int32_t n_tokens = std::min(n_batch, batch.size() - off);
            try {
                scoped_timer t(t_decode, n_decode);
                // NOT-IMPLEMENTED-TRACKED[E-081]: handling n_batch==1 here
                // would still need decode()'s ret-code handling (ret==1
                // context-overflow path lives there); blocked on splitting
                // decode() without duplicating that logic.

                batch.fusion_server_render(off, n_tokens);
                bool ok = decode(n_batch, off);
#ifdef DEBUG_TIMINGS
                fusion_model_synchronize(ctx_tgt);
#endif

                if (ok) {
                    // move the head of the batch forward with the number of tokens we just processed
                    off_next = off + n_tokens;

                    // on successful decode, restore the original batch size
                    n_batch = fusion_model_n_batch(ctx_tgt);
                } else {
                    // try again with the updated n_batch
                    continue;
                }
            } catch (const std::exception & e) {
                FUSION_SRV_ERR("decode() failed: %s\n", e.what());
                abort_all_slots("decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }

            try {
                scoped_timer t(t_post_decode, n_post_decode);
                post_decode(n_tokens, off);
            } catch (const std::exception & e) {
                FUSION_SRV_ERR("post_decode() failed: %s\n", e.what());
                abort_all_slots("post_decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }
        }
    }

    // realtime conversations (SERVER_TASK_TYPE_REALTIME) drive their own decode loop, see server_realtime_slot
    void process_realtime_slots() {
        iterate(slots, [&](fusion_server_slot & slot) {
            if (!slot.is_processing() || !slot.rt) {
                return;
            }
            if (!slot.rt->update()) {
                send_error(slot, slot.rt->error, slot.rt->fusion_server_error_type);
                slot.fusion_server_release();
                return;
            }
            slot.audio_wait = slot.rt->fusion_server_is_idle();
        });
    }

    void process_tts_slots() {
        iterate(slots, [&](fusion_server_slot & slot) {
            if (!slot.is_processing() || slot.task->type != FUSION_SERVER_TASK_TYPE_TTS) {
                return;
            }

            fusion_model_set_embeddings(ctx_tgt, true);

            if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                const int32_t ret = slot.tts.ctx.step_prompt(fusion_model_n_batch(ctx_tgt));
                if (ret < 0) {
                    send_error(slot, "TTS prompt processing failed", FUSION_SERVER_ERROR_TYPE_SERVER);
                    slot.fusion_server_release();
                } else if (ret == 0) {
                    // done prompt, do sample and save h_state_prompt
                    slot.tts.sampled = fusion_common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                    fusion_common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
                    const float * h_embd = fusion_model_get_embeddings_ith(ctx_tgt, -1);
                    slot.tts.h_state_prompt.assign(h_embd, h_embd + fusion_model_model_n_embd(model_tgt));
                    slot.tts.h_state = slot.tts.h_state_prompt.data();
                    slot.state = SLOT_STATE_GENERATING;
                }
                return;
            }

            const int32_t n_predict = slot.tts.ctx.max_frames(slot.n_predict_max);
            if (slot.tts.stop || slot.tts.n_decoded >= n_predict) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                // generation truly ends here: force out any sub-window remainder still buffered
                if (slot.tts.ctx.flush() != 0 || slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "failed to finalize TTS output", FUSION_SERVER_ERROR_TYPE_SERVER);
                } else {
                    send_tts_result(slot, sample_rate, data, data_len, true);
                }
                slot.fusion_server_release();
                return;
            }

            const float * h_state_next = nullptr;
            bool          stop         = false;
            if (slot.tts.ctx.step_gen(slot.tts.sampled, slot.tts.h_state, &h_state_next, &stop) != 0) {
                send_error(slot, "TTS generation failed", FUSION_SERVER_ERROR_TYPE_SERVER);
                slot.fusion_server_release();
                return;
            }
            if (h_state_next == nullptr) {
                // end-of-speech without a new frame (e.g. pocket-tts eos head)
                slot.tts.stop = true;
                return;
            }
            slot.tts.h_state = h_state_next;
            slot.tts.n_decoded++;
            slot.tts.stop = stop;

            if (!stop) {
                slot.tts.sampled = fusion_common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                fusion_common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
            }

            if (slot.task->params.stream) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                if (slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "TTS streaming output failed", FUSION_SERVER_ERROR_TYPE_SERVER);
                    slot.fusion_server_release();
                } else if (data_len > 0) {
                    send_tts_result(slot, sample_rate, data, data_len, false);
                }
            }
        });
    }

    // Discard the middle of a generating slot's prompt to stay within its
    // context (keep the head, drop n_discard tokens after it) and shift the
    // KV cache + token list accordingly. Callers gate on state/context full.
    void fusion_server_slot_apply_ctx_shift(fusion_server_slot & slot) {
        // Shift context
        int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

        if (add_bos_token) {
            n_keep += 1;
        }

        n_keep = std::min(slot.n_ctx - 4, n_keep);

        const int n_left    = slot.prompt.n_tokens() - n_keep;
        int       n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

        // ref: (pinned upstream reference)
        n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));

        FUSION_SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

        slot.mem.seq_rm (slot.id, n_keep            , n_keep + n_discard);
        slot.mem.seq_add(slot.id, n_keep + n_discard, slot.prompt.tokens.fusion_server_pos_next(), -n_discard);

        // sync the token list with the shifted cache
        {
            FUSION_TENSOR_ASSERT(!slot.prompt.tokens.has_mtmd);

            fusion_model_tokens new_tokens = slot.prompt.tokens.fusion_server_get_tokens(); // copy
            for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                new_tokens[i - n_discard] = new_tokens[i];
            }
            new_tokens.resize(new_tokens.size() - n_discard);

            slot.prompt.clear();
            slot.prompt.tokens.insert(new_tokens);
        }

        slot.truncated = true;
    }

    void pre_decode() {
        // apply context-shift if needed
        iterate(slots, [&](fusion_server_slot & slot) {
            if (slot.task && (slot.task->type == FUSION_SERVER_TASK_TYPE_TTS || slot.task->type == FUSION_SERVER_TASK_TYPE_REALTIME)) {
                // TTS and realtime conversation slots drive their own decode loop, never enter the shared batch
                return;
            }
            if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", FUSION_SERVER_ERROR_TYPE_SERVER);
                    slot.fusion_server_release();
                    return;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    FUSION_TENSOR_ABORT("not supported by multimodal");
                }

                if (slot.task->fusion_server_is_parent() || slot.task->fusion_server_is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", FUSION_SERVER_ERROR_TYPE_SERVER);
                    slot.fusion_server_release();
                    return;
                }

                fusion_server_slot_apply_ctx_shift(slot);
            }
        });

        // start populating the batch for this iteration
        batch.clear();

        // track if given slot can be batched with slots already in the batch
        auto & slot_batched = batch.slot_batched;

        std::vector<fusion_server_slot *> generating;
        std::vector<fusion_server_slot *> drafting;

        // determine which slots are generating and drafting
        iterate(slots, [&](fusion_server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || slot.task->type == FUSION_SERVER_TASK_TYPE_TTS || slot.task->type == FUSION_SERVER_TASK_TYPE_REALTIME) {
                return;
            }

            if (slot.audio_stream && !slot_audio_step(slot)) {
                return; // waiting for audio, or the stream ended
            }

            // check if we can batch this slot with the previous one
            if (!slot_batched) {
                slot_batched = &slot;
            } else if (!slot_batched->can_batch_with(slot)) {
                return;
            }

            generating.push_back(&slot);

            if (spec) {
                fusion_common_speculative_get_draft_params(spec.get(), slot.id).drafting = false;

                const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == FUSION_COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
                const bool use_ckpt_dft = ctx_dft_seq_rm_type == FUSION_COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                const int n_draft_max = slot.get_n_draft_max();

                if (n_draft_max > 0) {
                    FUSION_TENSOR_ASSERT(slot.can_speculate());

                    // stale candidates: a replay never reads them, a new draft refills them
                    slot.spec_draft_q.clear();

                    if (!slot.spec_draft.empty()) {
                        // we have a previous (partial) draft to reuse
                        if (use_ckpt_tgt) {
                            FUSION_TENSOR_ASSERT(!slot.spec_ckpt.empty());
                        }
                    } else {
                        FUSION_TENSOR_ASSERT(slot.spec_i_batch.empty());

                        slot.spec_ckpt.update_pos(
                                slot.prompt.n_tokens(),
                                fusion_model_memory_seq_pos_min(fusion_model_get_memory(ctx_tgt), slot.id),
                                fusion_model_memory_seq_pos_max(fusion_model_get_memory(ctx_tgt), slot.id));

                        if (use_ckpt_dft) {
                            slot.spec_ckpt.update_dft(ctx_dft, slot.id, FUSION_MODEL_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        }

                        slot.spec_prompt = slot.prompt.tokens.fusion_server_get_text_tokens();

                        const bool spec_reject = slot.use_spec_rejection();

                        fusion_common_speculative_get_draft_params(spec.get(), slot.id) = {
                            /* .drafting = */ true,
                            /* .n_max    = */ n_draft_max,
                            /* .pos0     = */ slot.prompt.tokens.fusion_server_pos_next(),
                            /* .id_last  = */ slot.sampled,
                            /* .prompt   = */ &slot.spec_prompt,
                            /* .result   = */ &slot.spec_draft,
                            /* .result_q = */ spec_reject ? &slot.spec_draft_q : nullptr,
                            /* .temp     = */ slot.task->params.sampling.temp,
                            /* .seed     = */ slot.task->params.sampling.seed,
                        };

                        drafting.push_back(&slot);
                    }
                }
            }
        });

        // generate the actual drafts (if any)
        if (!drafting.empty()) {
            queue_tasks.fusion_server_yield_to_queue([&]() {
                fusion_common_speculative_draft(spec.get());
            });
        }

        // make checkpoints if needed
        iterate(drafting, [&](fusion_server_slot & slot) {
            auto & draft = slot.spec_draft;
            auto & ckpt  = slot.spec_ckpt;

            slot.stats.n_draft_tokens += draft.size();

            // NOT-IMPLEMENTED-TRACKED[E-083]: re-eval avoidance is gated on the
            // real per-context n_rs_seq, but the shim fusion_model_n_rs_seq()
            // is a stub returning 0 (model_shim_runtime.cpp), so the
            // RS-conditional checkpoint paths below always take the
            // checkpoint branch. Blocked on a real n_rs_seq surface.
            const bool use_ckpt_dft = ctx_dft_seq_rm_type == FUSION_COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

            if (ctx_dft) {
                if (use_ckpt_dft) {
                    FUSION_TENSOR_ASSERT(ckpt.load_dft(ctx_dft, slot.id, FUSION_MODEL_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                }

                if (!fusion_model_memory_seq_rm(fusion_model_get_memory(ctx_dft), slot.id, ckpt.pos_max + 1, -1)) {
                    FUSION_TENSOR_ABORT("failed to remove sequence %d\n", slot.id);
                }
            }

            if (!draft.empty()) {
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == FUSION_COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                   (ctx_tgt_seq_rm_type == FUSION_COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > fusion_model_n_rs_seq(ctx_tgt));

                const bool use_ckpt_dft =
                   (ctx_dft_seq_rm_type == FUSION_COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > fusion_model_n_rs_seq(ctx_dft));

                if (use_ckpt_tgt) {
                    //const int64_t t_start = fusion_tensor_time_us();

                    ckpt.update_tgt(ctx_tgt, slot.id, FUSION_MODEL_STATE_SEQ_FLAGS_PARTIAL_ONLY);

                    //const int64_t t_total = fusion_tensor_time_us() - t_start;
                    //printf("checkpoint total: %f ms\n", t_total / 1000.0);

                    FUSION_SLT_DBG(slot, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                            ckpt.pos_min, ckpt.pos_max, slot.prompt.n_tokens(),
                            (float) ckpt.size() / 1024 / 1024,
                            (float) ckpt.data_dft.size() / 1024 / 1024);
                }

                if (use_ckpt_dft) {
                    ckpt.update_dft(ctx_dft, slot.id, FUSION_MODEL_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }
        });

        // update the batch with the sampled/drafted tokens
        iterate(generating, [&](fusion_server_slot & slot) {
            slot.handle_last_sampled_token(batch);
        });

        // process in chunks of params.n_batch
        int32_t n_batch  = fusion_model_n_batch(ctx_tgt);
        int32_t n_ubatch = fusion_model_n_ubatch(ctx_tgt);

        // next, batch any pending prompts without exceeding n_batch
        if (params_base.cont_batching || batch.size() == 0) {
            bool add_ok = true; // false means the batch is full, skip remaining slots

            iterate(slots, [&](fusion_server_slot & slot) {
                if (!add_ok || batch.size() >= n_batch) {
                    return; // batch is full, skip remaining slots
                }

                if (!slot.is_processing() || slot.task->type == FUSION_SERVER_TASK_TYPE_TTS || slot.task->type == FUSION_SERVER_TASK_TYPE_REALTIME) {
                    return;
                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    return;
                }

                // check if this is a child slot
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    FUSION_SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                    FUSION_SLT_DBG(slot, "%s", "__TEST_TAG_WAIT_PARENT_SLOT__\n");
                    return;
                }

                // no prompt, the rows come from the audio stream
                if (slot.task->type == FUSION_SERVER_TASK_TYPE_TRANSCRIBE_RT) {
                    return;
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    const auto & input_tokens = slot.task->tokens;

                    // used to determine the number of tokens added to the batch for the current slot
                    const auto n_tokens_prev = batch.size();

                    // NOT-IMPLEMENTED-TRACKED[E-084]: hoisting this STARTED
                    // transition out of the loop would transition slots that
                    // this round's batch-full checks may not admit (prompt
                    // start stats would be stamped early); blocked on
                    // splitting admission from transition.
                    if (slot.state == SLOT_STATE_STARTED) {
                        slot.stats.fusion_server_update_prompt_start();

                        slot.state = SLOT_STATE_PROCESSING_PROMPT;

                        FUSION_SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                        // print prompt tokens (for debugging)
                        /*if (1) {
                            // first 16 tokens (avoid flooding logs)
                            for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        } else {
                            // all
                            for (int i = 0; i < (int) input_tokens.size(); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        }*/

                        // keep track how many tokens we can reuse from the previous state
                        int n_past = 0;

                        // empty prompt passed -> release the slot and send empty response
                        if (input_tokens.empty()) {
                            FUSION_SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                            slot.print_timings();
                            send_final_response(slot);
                            slot.fusion_server_release();

                            return;
                        }

                        // NOT-IMPLEMENTED-TRACKED[E-085]: memory-less logits
                        // need a logits-kept flag on the batch call;
                        // fusion_model_get_logits_ith exists but the batch
                        // render path does not request logits without memory.
                        if (slot.task->fusion_server_need_logits() && !fusion_model_get_memory(ctx_tgt) && slot.task->type != FUSION_SERVER_TASK_TYPE_DECISION) {
                            send_error(slot, "the current context does not support logits computation. skipping", FUSION_SERVER_ERROR_TYPE_SERVER);
                            slot.fusion_server_release();
                            return;
                        }

                        if (!slot.can_split()) {
                            if (slot.task->n_tokens() > n_ubatch) {
                                send_error(slot,
                                           fusion_common_string_format(
                                               "input (%d tokens) is too large to process. increase the physical batch "
                                               "size (current batch size: %d)",
                                               slot.task->n_tokens(), n_ubatch),
                                           FUSION_SERVER_ERROR_TYPE_SERVER);
                                slot.fusion_server_release();
                                return;
                            }

                            if (slot.task->n_tokens() > slot.n_ctx) {
                                send_error(
                                    slot,
                                    fusion_common_string_format(
                                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                        slot.task->n_tokens(), slot.n_ctx),
                                    FUSION_SERVER_ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.fusion_server_release();
                                return;
                            }
                        } else {
                            if (slot.task->n_tokens() >= slot.n_ctx) {
                                send_error(slot,
                                           fusion_common_string_format("request (%d tokens) exceeds the available context size (%d "
                                                         "tokens), try increasing it",
                                                         slot.task->n_tokens(), slot.n_ctx),
                                           FUSION_SERVER_ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.fusion_server_release();
                                return;
                            }

                            // the outputs of a decision are read from one batch
                            const int32_t n_decision_first = slot.task->type == FUSION_SERVER_TASK_TYPE_DECISION ? slot.task->fusion_server_decision.fusion_server_pos_first() : -1;
                            if (n_decision_first >= 0 && slot.task->n_tokens() - n_decision_first > n_batch) {
                                send_error(slot,
                                           fusion_common_string_format("the question and its options (%d tokens) are too large to process. "
                                                         "increase the batch size (current batch size: %d)",
                                                         slot.task->n_tokens() - n_decision_first, n_batch),
                                           FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST);
                                slot.fusion_server_release();
                                return;
                            }

                            if (slot.task->params.cache_prompt && !slot.task->fusion_server_is_stateless()) {
                                // reuse any previously computed tokens that are common with the new prompt
                                n_past = slot.prompt.tokens.fusion_server_get_common_prefix(input_tokens);

                                // the children start from the shared prefix, do not go past it
                                if (slot.task->n_tokens_shared > 0) {
                                    n_past = std::min(n_past, slot.task->n_tokens_shared);
                                }

                                // the outputs of a decision are read from the batch, so its first position must be evaluated
                                if (n_decision_first >= 0) {
                                    n_past = std::min(n_past, n_decision_first);
                                }

                                // if there is an alora invoked, don't cache after the invocation start
                                if (slot.alora_invocation_start > 0) {
                                    FUSION_SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                                }

                                const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                                const bool can_cache_reuse =
                                    fusion_model_memory_can_shift(fusion_model_get_memory(ctx_tgt)) &&
                                    !slot.prompt.tokens.has_mtmd;

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    FUSION_SLT_WRN(slot, "cache reuse is not supported - ignoring n_cache_reuse = %d\n", n_cache_reuse);
                                }

                                // reuse chunks from the cached prompt by shifting their KV cache in the new position
                                if (can_cache_reuse && n_cache_reuse > 0) {
                                    FUSION_TENSOR_ASSERT(!slot.prompt.tokens.has_mtmd);

                                    size_t head_c = n_past; // cache
                                    size_t head_p = n_past; // current prompt

                                    if (mctx) {
                                        // we should never reach this
                                        FUSION_TENSOR_ABORT("not supported by multimodal");
                                    }

                                    FUSION_SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                    while (head_c < slot.prompt.tokens.size() &&
                                           head_p < input_tokens.size()) {

                                        size_t n_match = 0;
                                        while (head_c + n_match < slot.prompt.tokens.size() &&
                                               head_p + n_match < input_tokens.size()       &&
                                               slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                                            n_match++;
                                        }

                                        if (n_match >= (size_t) n_cache_reuse) {
                                            FUSION_SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                            //for (size_t i = head_p; i < head_p + n_match; i++) {
                                            //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx_tgt, prompt_tokens[i]).c_str());
                                            //}

                                            const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                            slot.mem.seq_rm (slot.id, head_p, head_c);
                                            slot.mem.seq_add(slot.id, head_c, head_c + n_match, kv_shift);

                                            for (size_t i = 0; i < n_match; i++) {
                                                slot.prompt.tokens.fusion_server_set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                                n_past++;
                                            }

                                            head_c += n_match;
                                            head_p += n_match;
                                        } else {
                                            head_c += 1;
                                        }
                                    }

                                    FUSION_SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                                }
                            } else {
                                // if we don't cache the prompt, we have to remove all previous tokens
                                n_past = 0;
                            }

                            fusion_model_pos fusion_server_pos_next = slot.prompt.tokens.fusion_server_pos_next(n_past);

                            // number of cached tokens shared with the new prompt, before any checkpoint is restored
                            const int n_prefix = n_past;

                            // ref: (pinned upstream reference)
                            const bool has_new_tokens = (n_past < slot.task->n_tokens());

                            if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                                const auto pos_min = fusion_model_memory_seq_pos_min(fusion_model_get_memory(ctx_tgt), slot.id);
                                if (pos_min == -1) {
                                    FUSION_SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min);
                                    FUSION_TENSOR_ABORT("pos_min == -1, but n_past > 0 - should not happen: the pinned upstream reference");
                                }

                                // when the prompt prefix does not match, print the tokens around the mismatch
                                // this is useful for debugging prompt caching
                                if (slots_debug) {
                                    const int np0 = std::max<int>(n_past - slots_n_diff, 0);
                                    const int np1 = std::min<int>(n_past + slots_n_diff + 2, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                    std::stringstream ss0;
                                    std::stringstream ss1;

                                    std::stringstream st0;
                                    std::stringstream st1;

                                    ss0 << "old: ... ";
                                    ss1 << "new: ... ";

                                    for (int i = np0; i < np1; i++) {
                                        if (i == n_past) {
                                            ss0 << " | ";
                                            ss1 << " | ";
                                        }

                                        {
                                            const auto token = slot.prompt.tokens[i];
                                            const auto fusion_server_piece = token != FUSION_MODEL_TOKEN_NULL ? fusion_common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss0 << fusion_server_piece;
                                            st0 << std::setw(8) << token;
                                        }

                                        {
                                            const auto token = slot.task->tokens[i];
                                            const auto fusion_server_piece = token != FUSION_MODEL_TOKEN_NULL ? fusion_common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss1 << fusion_server_piece;
                                            st1 << std::setw(8) << token;
                                        }
                                    }

                                    FUSION_SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                    FUSION_SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                    FUSION_SLT_WRN(slot, "%s\n", st0.str().c_str());
                                    FUSION_SLT_WRN(slot, "%s\n", st1.str().c_str());
                                }

                                auto reuse = slot.prompt.fusion_server_get_reuse(n_past, has_new_tokens, n_swa_reuse, pos_min);

                                if (reuse.ckpt) {
                                    const auto & cur = *reuse.ckpt;

                                    // restore the context checkpoint
                                    if (!cur.load_tgt(ctx_tgt, slot.id, FUSION_MODEL_STATE_SEQ_FLAGS_PARTIAL_ONLY) ||
                                        !cur.load_dft(ctx_dft, slot.id, FUSION_MODEL_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                                        if (cur.id_task != -1) {
                                            FUSION_TENSOR_ABORT("failed to restore context checkpoint\n");
                                        }
                                        // restored from a slot file, not guaranteed to load - fall back to full prompt re-processing
                                        FUSION_SLT_WRN(slot, "%s", "failed to load context checkpoint restored from a slot file\n");
                                        reuse = {};
                                    } else {
                                        // restore the draft's speculative state
                                        fusion_common_speculative_set_state(spec.get(), slot.id, cur.data_spec);

                                        FUSION_SLT_TRC(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, reuse.n_past, (float) cur.size() / 1024 / 1024);
                                    }
                                }

                                if (reuse.n_past == 0 && !reuse.ckpt) {
                                    FUSION_SLT_TRC(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                                            "the pinned upstream reference");
                                }

                                fusion_server_pos_next = reuse.fusion_server_pos_next;
                                n_past   = reuse.n_past;
                            }

                            {
                                // erase any checkpoints with pos_max > pos_next, or that cover tokens not shared with the new prompt
                                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                    const auto & cur = **it;
                                    if (cur.pos_max > fusion_server_pos_next || cur.n_tokens > n_prefix) {
                                        FUSION_SLT_TRC(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, fusion_server_pos_next, (float) cur.size() / 1024 / 1024);
                                        it = slot.prompt.checkpoints.erase(it);
                                    } else {
                                        ++it;
                                    }
                                }
                            }
                        }

                        // [TAG_PROMPT_LOGITS]
                        if (n_past == slot.task->n_tokens() && n_past > 0) {
                            FUSION_SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                            n_past--;
                            FUSION_SLT_WRN(slot, "n_past was set to %d\n", n_past);
                        }

                        slot.stats.n_prompt_cached    = n_past;
                        slot.stats.n_prompt_processed = 0;

                        metrics.fusion_server_add_prompt_cached(n_past);

                        slot.prompt.tokens.fusion_server_keep_first(n_past);

                        // this is to signal the client that the request has started processing
                        if (slot.task->params.stream) {
                            if (slot.task->params.return_progress) {
                                // send initial 0% progress update if needed
                                send_partial_response(slot, {}, true);
                            } else {
                                // otherwise, for streaming without progress, signal HTTP to send the headers (i.e. 200 status)
                                send_partial_response(slot, {}, false, true);
                            }
                        }
                    } // end of SLOT_STATE_STARTED

                    if (!slot.can_split()) {
                        // cannot fit the prompt in the current batch - will try next iter
                        // with non-causal attention the whole batch must fit in one ubatch, see fusion_model_decode
                        const int32_t n_batch_max = fusion_model_get_causal_attn(ctx_tgt) ? n_batch : std::min(n_batch, n_ubatch);
                        if (batch.size() + slot.task->n_tokens() > n_batch_max) {
                            return;
                        }
                    }

                    // note: the prompt timing is advanced in post_decode(), so it does not cover
                    //       the tokens added to the batch below
                    slot.print_timings_pp();

                    // truncate any tokens that are beyond n_past for this slot
                    const fusion_model_pos p0 = slot.prompt.tokens.fusion_server_pos_next();

                    FUSION_SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                    slot.mem.seq_rm(slot.id, p0, -1);

                    // shared prompt prefix: once it is processed, the children continue from it with their own prompt
                    bool wait_shared = false;
                    if (slot.task->n_tokens_shared > 0) {
                        const bool is_shared_done = slot.prompt.n_tokens() == slot.task->n_tokens_shared;
                        for (auto & other : slots) {
                            if (other.state != SLOT_STATE_WAIT_OTHER || other.task->id_parent != slot.task->id) {
                                continue;
                            }
                            if (is_shared_done) {
                                FUSION_SLT_TRC(slot, " - copying shared prompt (%d tokens) to child %d\n", slot.prompt.n_tokens(), other.id);
                                slot.copy_prompt_to(other);
                                other.state = SLOT_STATE_STARTED;
                            } else {
                                wait_shared = true;
                            }
                        }
                    }

                    // If using an alora, there may be uncached tokens that come
                    // before the invocation sequence. When this happens, the
                    // tokens before the invocation sequence need to be
                    // processed without the adapter in a separate batch, then
                    // the adapter needs to be enabled for the remaining tokens.
                    if (fusion_server_lora_all_alora(slot.fusion_server_lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                        FUSION_SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        const auto & enabled_loras = fusion_server_lora_get_enabled_ids(slot.fusion_server_lora);
                        FUSION_TENSOR_ASSERT(enabled_loras.size() == 1);
                        batch.alora_disable(enabled_loras[0], slot.fusion_server_lora[enabled_loras[0]].scale);
                        slot.fusion_server_lora[enabled_loras[0]].scale = 0.0f;
                    }

                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0;

                    // make checkpoints only for completion tasks
                    do_checkpoint = do_checkpoint && slot.task->type == FUSION_SERVER_TASK_TYPE_COMPLETION;

                    // make a checkpoint of the parts of the memory that cannot be rolled back.
                    // checkpoints are created only if:
                    // - the model does not support partial sequence removal
                    // - the model uses SWA (and we are not using `swa_full`)
                    // - the model supports partial sequence removal but only up to a fixed bound
                    do_checkpoint = do_checkpoint && (
                            ctx_tgt_seq_rm_type == FUSION_COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == FUSION_COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                            n_swa > 0);

                    // NOT-IMPLEMENTED-TRACKED[E-086]: the mixed path above
                    // only runs when use_mixed_batch(); removing
                    // process_mtmd_chunk() needs mixed batching for every
                    // context (memory/causal support), which the core does
                    // not yet guarantee - see use_mixed_batch().
                    if (use_mixed_batch() && !slot.can_split() && input_tokens.has_mtmd) {
                        if (!add_prompt_mixed(slot)) {
                            return;
                        }
                    }

                    bool has_mtmd = false;

                    // check if we should process the mtmd chunk
                    while (true) {
                        auto cur_token_idx = slot.prompt.n_tokens();
                        if (
                            cur_token_idx >= slot.task->n_tokens() ||
                            input_tokens[cur_token_idx] != FUSION_MODEL_TOKEN_NULL // encountered a text token
                        ) {
                            break;
                        }

                        // process the mtmd chunk
                        // note: it submits its own decode, potentially be async
                        //       so the timing is queued and flushed on the next sync
                        metrics_pre_decode();

                        // encode on the worker thread, so we can still handle metrics tasks
                        size_t n_tokens_out = 0;
                        int32_t res = 0;
                        queue_tasks.fusion_server_yield_to_queue([&]() {
                            res = fusion_server_process_mtmd_chunk(slot, slot.mbatch, cur_token_idx, n_tokens_out);
                        });

                        if (res != 0) {
                            FUSION_SLT_ERR(slot, "failed to process mtmd chunk, res = %d\n", res);
                            send_error(slot, "failed to process mtmd chunk", FUSION_SERVER_ERROR_TYPE_SERVER);
                            slot.fusion_server_release();
                            return; // the slot is done, skip it entirely
                        }

                        metrics_queue_prompt(n_tokens_out);
                        slot.stats.n_prompt_processed += n_tokens_out;
                        slot.stats.fusion_server_update_prompt_last();

                        // add the mtmd chunk to cache
                        {
                            const auto & chunk = input_tokens.fusion_server_find_chunk(cur_token_idx);
                            // the chunk is already in the KV cache at this point, so we don't need to keep its data around
                            slot.prompt.tokens.fusion_server_push_back_placeholder(chunk.get());
                        }

                        has_mtmd = true;
                    }

                    const auto & spans = slot.task->params.message_spans;
                    const auto last_user_pos = spans.last_user_message_pos();

                    const int32_t n_decision_first = slot.task->type == FUSION_SERVER_TASK_TYPE_DECISION ? slot.task->fusion_server_decision.fusion_server_pos_first() : -1;

                    // add prompt tokens for processing in the current batch
                    while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.size() < n_batch) {
                        // enforce the prompt-processing time limit (t_max_prompt_ms)
                        if (slot.task->params.t_max_prompt_ms > 0 && slot.stats.t_start > 0 &&
                                (fusion_tensor_time_us() - slot.stats.t_start) / 1000 > slot.task->params.t_max_prompt_ms) {
                            FUSION_SLT_ERR(slot, "prompt processing time limit exceeded, t_max_prompt_ms = %d ms\n", (int) slot.task->params.t_max_prompt_ms);
                            send_error(slot, "prompt processing time limit exceeded", FUSION_SERVER_ERROR_TYPE_SERVER);
                            slot.fusion_server_release();
                            return; // the slot is done, skip it entirely
                        }
                        // get next token to process
                        fusion_model_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == FUSION_MODEL_TOKEN_NULL) {
                            break; // end of text chunk
                        }

                        // stop at the end of the shared prefix, the children are started from this state
                        if (wait_shared && slot.prompt.n_tokens() == slot.task->n_tokens_shared) {
                            break;
                        }

                        // the outputs of a decision are read from one batch, do not split them
                        if (slot.prompt.n_tokens() == n_decision_first && batch.size() + slot.task->n_tokens() - n_decision_first > n_batch) {
                            break;
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (batch.alora_is_disabled() && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            FUSION_SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            break;
                        }

                        // embedding requires all tokens in the batch to be output;
                        // MTP also wants logits at every prompt position so the
                        // streaming hook can mirror t_h_nextn into ctx_dft.
                        add_ok &= batch.add(slot.id,
                            cur_tok,
                            /* pos       = */ slot.prompt.tokens.fusion_server_pos_next(),
                            /* output    = */ slot.fusion_server_need_embd(),
                            /* is_prompt = */ true);
                        slot.set_batch_decision(batch, slot.prompt.n_tokens());
                        slot.prompt.tokens.push_back(cur_tok);

                        // break at the last user message, or at user messages at least min step past the last checkpoint
                        if (do_checkpoint && spans.is_user_start(slot.prompt.n_tokens())) {
                            const auto pos = slot.prompt.n_tokens();
                            const auto & checkpoints = slot.prompt.checkpoints;

                            if (pos == last_user_pos || checkpoints.empty() || pos > checkpoints.back()->n_tokens + params_base.checkpoint_min_step) {
                                break;
                            }
                        }

                        // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                        // create checkpoints that many tokens before the end of the prompt:
                        //  - 4 + n_ubatch
                        //  - 4
                        // ref: (pinned upstream reference)
                        if (do_checkpoint) {
                            static const int checkpoint_offsets[] = {4 + n_ubatch, 4};

                            bool should_break = false;
                            for (int offset : checkpoint_offsets) {
                                const int n_last = std::min(n_batch, offset);
                                if (slot.task->n_tokens() == slot.prompt.n_tokens() + n_last) {
                                    should_break = true;
                                    break;
                                }
                            }
                            if (should_break) {
                                break;
                            }
                        }
                    }

                    // the number of tokens added to the batch for the current slot
                    const auto n_tokens_cur = batch.size() - n_tokens_prev;

                    const auto n_tokens_start = slot.prompt.n_tokens() - n_tokens_cur;

                    const bool near_prompt_end = slot.task->n_tokens() < slot.prompt.n_tokens() + n_ubatch;

                    const bool is_user_start = spans.is_user_start(n_tokens_start);
                    const bool is_last_user_message = n_tokens_start == last_user_pos;

                    // entire prompt has been processed
                    if (slot.prompt.n_tokens() == slot.task->n_tokens()) {
                        slot.state = SLOT_STATE_DONE_PROMPT;

                        FUSION_TENSOR_ASSERT(batch.size() > 0);

                        // extract the logits only for the last token
                        batch.set_output(batch.size() - 1, true);

                        // and at the answer of each packed question
                        for (const int32_t pos : slot.task->fusion_server_decision.label_pos) {
                            batch.set_output(batch.size() - slot.task->n_tokens() + pos, true);
                        }

                        slot.stats.n_gen = 0;
                        slot.i_batch     = batch.size() - 1;

                        slot.init_sampler();
                    } else {
                        // skip ordinary mid-prompt checkpoints, unless the batch starts a user
                        // message or we are near the end of the prompt
                        if (!is_user_start && !near_prompt_end) {
                            do_checkpoint = false;
                        }
                    }

                    const auto pos_min = fusion_model_memory_seq_pos_min(fusion_model_get_memory(ctx_tgt), slot.id);
                    const auto pos_max = fusion_model_memory_seq_pos_max(fusion_model_get_memory(ctx_tgt), slot.id);

                    // nothing to checkpoint yet: pos_min < 0 means the sequence
                    // has no KV range (fusion_model_memory_seq_pos_min() == -1),
                    // so a checkpoint would record an invalid position range.
                    if (do_checkpoint && pos_min < 0) {
                        do_checkpoint = false;
                    }

                    // do not checkpoint after mtmd chunks
                    do_checkpoint = do_checkpoint && !has_mtmd;

                    // no need to create checkpoints that are too close together, unless it's the last user message
                    do_checkpoint = do_checkpoint && (
                            slot.prompt.checkpoints.empty() ||
                            is_last_user_message || near_prompt_end ||
                            n_tokens_start > slot.prompt.checkpoints.back()->n_tokens + params_base.checkpoint_min_step);
                    FUSION_SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                    // note: we create the checkpoint before calling fusion_model_decode(), so the current batch is not
                    //       yet processed and therefore it is not part of the checkpoint.
                    if (do_checkpoint) {
                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max);
                    }
                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }
            });
        }
    }

    // see (pinned upstream reference)
    // NOT-IMPLEMENTED-TRACKED[E-088]: removable only once every context has
    // memory + causal attention (the two conditions below); the shim
    // reports memory-less contexts for some backends today, so the mixed
    // fallback must stay.
    bool use_mixed_batch() const {
        return !fusion_model_get_memory(ctx_tgt) || !fusion_model_get_causal_attn(ctx_tgt);
    }

    // add the rest of the prompt to the batch, the mtmd chunks are added as embeddings next to the text tokens
    // the caller makes sure that it fits in the batch
    // returns false on error, the slot is then released
    bool add_prompt_mixed(fusion_server_slot & slot) {
        const auto & input_tokens = slot.task->tokens;
        const auto n_tokens_prev = batch.size();

        while (slot.prompt.n_tokens() < slot.task->n_tokens()) {
            const auto cur_token_idx = slot.prompt.n_tokens();
            const fusion_model_token cur_tok = input_tokens[cur_token_idx];

            if (cur_tok != FUSION_MODEL_TOKEN_NULL) {
                const bool add_ok = batch.add(slot.id,
                    cur_tok,
                    /* pos       = */ slot.prompt.tokens.fusion_server_pos_next(),
                    /* output    = */ slot.fusion_server_need_embd(),
                    /* is_prompt = */ true);
                FUSION_TENSOR_ASSERT(add_ok);
                slot.set_batch_decision(batch, cur_token_idx);
                slot.prompt.tokens.push_back(cur_tok);
                continue;
            }

            const auto & chunk = input_tokens.fusion_server_find_chunk(cur_token_idx);

            float * embd = slot.mbatch ? fusion_mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            if (!embd) {
                // encode on the worker thread, so we can still handle metrics tasks
                int32_t res = 0;
                queue_tasks.fusion_server_yield_to_queue([&]() {
                    res = fusion_server_encode_mtmd_chunk(slot, slot.mbatch, cur_token_idx);
                });
                embd = res == 0 ? fusion_mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            }

            if (!embd || !fusion_server_add_mtmd_chunk(slot, chunk.get(), embd, batch)) {
                FUSION_SLT_ERR(slot, "%s", "failed to process mtmd chunk\n");
                // the batch must not keep the entries of a released slot
                batch.truncate(n_tokens_prev);
                send_error(slot, "failed to process mtmd chunk", FUSION_SERVER_ERROR_TYPE_SERVER);
                slot.fusion_server_release();
                return false;
            }

            slot.prompt.tokens.fusion_server_push_back_placeholder(chunk.get());
        }

        return true;
    }

    // returns true = success ; false = retry with smaller batch size
    // throw std::runtime_error on fatal error
    bool decode(int32_t & n_batch, int32_t off) {
        FUSION_SRV_DBG("n_batch (effective) = %d, off = %d\n", n_batch, off);

        metrics_pre_decode();

        if (batch.size() == 0) {
            FUSION_SRV_WRN("%s", "no tokens to decode\n");

            if (++n_empty_consecutive > 3) {
                FUSION_TENSOR_ABORT("fatal error - please provide logs and repro in %s\n", "the pinned upstream reference");
            }

            return true; // nothing to decode
        } else {
            n_empty_consecutive = 0;
        }

        // Deliberate limitation: a draft model with a different n_embd_inp
        // cannot be combined with embedding batches in speculative decoding;
        // reject loudly below instead of feeding mismatched embeddings.
        if (spec && batch.has_embd()) {
            if (fusion_model_model_n_embd_inp(model_dft) != fusion_model_model_n_embd_inp(model_tgt)) {
                FUSION_SRV_ERR("%s", "unsupported batch.has_embd + spec case\n");
                throw std::runtime_error("unsupported batch.has_embd + spec case");
            }
        }

        bool fusion_server_has_output = false;
        for (int i = off; i < off + batch.view.size(); ++i) {
            fusion_server_has_output |= batch.tokens[i].output;
        }

        // yield to the queue, so we can still handle metrics tasks while decoding
        // note: the sync is done here too, so that the wait is also covered by the yield
        int ret = 0;
        queue_tasks.fusion_server_yield_to_queue([&]() {
            ret = fusion_model_process(ctx_tgt, FUSION_MODEL_PROCESS_TYPE_DECODE, batch.view.get());
            if (ret == 0 && fusion_server_has_output) {
                fusion_model_synchronize(ctx_tgt);
            }
        });

        if (ret != 0) {
            {
                std::string err;

                if (n_batch == 1 && ret == 1) {
                    // NOT-IMPLEMENTED-TRACKED[E-090]: terminating only the
                    // largest sequence needs removing its tokens from the
                    // already-rendered batch.view: no batch token-removal API
                    // exists in the shim (fusion_model_batch view is
                    // read-only here), so all processing slots are failed
                    // below instead. Blocked on that batch API.
                    err = "Context size has been exceeded.";
                }

                if (ret == -1) {
                    err = "Invalid input batch.";
                }

                if (ret < -1) {
                    // NOT-IMPLEMENTED-TRACKED[E-091]: per-slot state repair
                    // from seq pos ranges needs a policy for partially
                    // processed batches (how many tokens landed before the
                    // compute error is not reported by fusion_model_process);
                    // blocked on a processed-token-count error surface.
                    err = "Compute error.";
                }

                // NOT-IMPLEMENTED-TRACKED[E-092]: ret == 2 (abort) handling is
                // inert until an abort path exists to return it; when one
                // lands, slots must be failed individually, not all-or-throw.

                if (!err.empty()) {
                    FUSION_SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", err.c_str(), off, n_batch, ret);

                    for (auto & slot : slots) {
                        if (slot.is_processing()) {
                            send_error(slot, err);
                            slot.fusion_server_release();

                            // note: it's complicated to keep track of how much of the current batch has been
                            //       processed before the error occurred, so we simply clear the entire context
                            slot.prompt_clear();
                        }
                    }

                    // stop, do not retry with smaller batch size
                    throw std::runtime_error(err);
                }
            }

            // retry with half the batch size to try to find a free slot in the KV cache
            if (!try_clear_idle_slots()) {
                n_batch /= 2;
            }

            FUSION_SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, off = %d, n_batch = %d, ret = %d\n", off, n_batch, ret);

            return false; // retry with the updated n_batch
        } else {
            // success, apply batch metrics
            metrics_post_decode(off, batch.view.size(), fusion_server_has_output);
        }

        // NOT-IMPLEMENTED-TRACKED[E-093]: draft-context restore/re-eval is
        // always taken after a successful decode. Avoiding it when the
        // checkpoint already covers the accepted tokens is blocked on the
        // same stubbed fusion_model_n_rs_seq() surface as E-083 (shim
        // returns 0), which gates the RS checkpoint-conditional paths.
        if (spec) {
            bool ok = true;
            queue_tasks.fusion_server_yield_to_queue([&]() {
                ok = fusion_common_speculative_process(spec.get(), batch.view);
            });

            if (!ok) {
                FUSION_SRV_ERR("%s", "failed to process speculative batch\n");

                // NOT-IMPLEMENTED-TRACKED[E-094]: graceful handling needs a
                // per-slot failure surface; fusion_common_speculative_process
                // returns only bool, so the only safe action today is the
                // loud throw below (no partial-state recovery is possible).
                throw std::runtime_error("failed to process speculative batch");
            }
        }

        // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->fusion_server_is_parent()) {
                std::vector<fusion_server_slot *> children;
                for (auto & other : slots) {
                    if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                        children.push_back(&other);
                    }
                }

                // all children slots should already launched by launch_slots_with_parent_task()
                // copy state to the child slots
                for (auto & child : children) {
                    FUSION_SLT_TRC(slot, " - copying state to child %d\n", child->id);

                    FUSION_TENSOR_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);
                    // children with their own prompt are started at the end of the shared prefix
                    FUSION_TENSOR_ASSERT(slot.task->n_tokens_shared == 0);

                    slot.copy_state_to(*child);
                    child->state = SLOT_STATE_DONE_PROMPT;
                }
            }
        }

        return true;
    }

    void post_decode(int32_t n_batch_tokens, int32_t off) {
        // for checking if a given batch index is inside the current sub-batch
        auto is_inside_view = [&](int32_t idx) {
            return idx >= off && idx < off + n_batch_tokens;
        };

        // NOT-IMPLEMENTED-TRACKED[E-095]: sub-batch compatibility with
        // common_sampler_sample_and_accept_n is blocked on a sampler API
        // that accepts per-sub-batch candidate sets; until then the loud
        // throw below is the safe failure mode.
        iterate(slots, [&](fusion_server_slot & slot) {
            for (auto & i : slot.spec_i_batch) {
                if (!is_inside_view(i)) {
                    throw std::runtime_error(fusion_common_string_format("speculative batch index %d is not inside the current sub-batch [%d, %d)", i, off, off + n_batch_tokens));
                }
            }
        });

        auto accept_special_token = [&](fusion_server_slot & slot, fusion_model_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        iterate(slots, [&](fusion_server_slot & slot) {
            // optionally send prompt processing progress
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->params.stream && slot.task->params.return_progress) {
                    send_partial_response(slot, {}, true);
                }
            }

            if (!is_inside_view(slot.i_batch)) {
                // the required token not in this sub-batch, skip
                return;
            }

            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->type == FUSION_SERVER_TASK_TYPE_EMBEDDING) {
                    // prompt evaluated for embedding
                    send_embedding(slot, batch.view);
                    slot.fusion_server_release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == FUSION_SERVER_TASK_TYPE_RERANK) {
                    send_rerank(slot, batch.view);
                    slot.fusion_server_release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == FUSION_SERVER_TASK_TYPE_DECISION) {
                    send_decision(slot, batch.view, slot.i_batch - off);
                    slot.fusion_server_release();
                    slot.i_batch = -1;
                    return;
                }

                FUSION_TENSOR_ASSERT(slot.task->fusion_server_need_sampling());

                // prompt evaluated for next-token prediction
                slot.state = SLOT_STATE_GENERATING;

                if (slot.can_speculate()) {
                    fusion_common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.fusion_server_get_text_tokens());
                }
            } else if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            if (slot.can_speculate() && !slot.spec_draft.empty()) {
                return; // sample using speculative decoding
            }

            // shifted according to the current sub-batch
            const int tok_idx = slot.i_batch - off;

            fusion_model_token id;
            {
                scoped_timer timer(t_sampl, n_sampl);
                id = fusion_common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);
            }

            slot.i_batch = -1;

            fusion_common_sampler_accept(slot.smpl.get(), id, true);

            // here we have synchronized the fusion_model_context (due to the sampling above), so we can do time measurement
            const int64_t t_now = fusion_tensor_time_us();

            slot.stats.n_gen += 1;

            if (slot.stats.n_gen == 1) {
                slot.stats.fusion_server_update_prompt_last();
                slot.t_print_last = t_now;
                slot.n_gen_last = 0;
            }

            slot.stats.fusion_server_update_gen_last();

            fusion_server_completion_token_output result;
            result.tok          = id;
            result.text_to_send = fusion_common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
            result.prob         = 1.0f;

            if (slot.task->params.sampling.n_probs > 0) {
                std::vector<fusion_model_token_data> precomp;
                result.prob = fusion_server_token_prob(slot, result.tok, slot.task->params.post_sampling_probs, tok_idx,
                                                       slot.task->params.post_sampling_probs ? nullptr : &precomp);
                populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx,
                                     slot.task->params.post_sampling_probs ? nullptr : &precomp);
            }

            if (!process_token(result, slot)) {
                // release slot because of stop condition
                slot.print_timings();
                send_final_response(slot);
                slot.fusion_server_release();

                return;
            }

            slot.print_timings_tg();
        });

        // speculative decoding - main model sample and accept
        iterate(slots, [&](fusion_server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() ||
                    slot.spec_draft.empty() || slot.spec_i_batch.empty()) {
                return;
            }

            // save the original draft size
            const size_t n_draft = slot.spec_draft.size();

            FUSION_TENSOR_ASSERT(n_draft > 0);

            // batch indices of the draft tokens, used to get the token probabilities below
            auto spec_i_batch = std::move(slot.spec_i_batch);

            // verify and try to accept the draft
            {
                fusion_common_sampler_ptr smpl_save(fusion_common_sampler_clone(slot.smpl.get()));

                FUSION_TENSOR_ASSERT(spec_i_batch.size() == n_draft + 1);
                FUSION_TENSOR_ASSERT(slot.spec_draft_q.empty() || (slot.spec_draft_q.size() == slot.spec_draft.size()));
                const auto & synth_probs = fusion_common_speculative_get_synth_probs(spec.get());

                // drafters that fill no distribution fall back here
                const bool use_rejection = slot.use_spec_rejection() && !slot.spec_draft_q.empty();

                std::vector<fusion_model_token> accepted;
                if (!synth_probs.empty()) {
                    // synthetic acceptance replaces verification entirely, so it comes first
                    accepted = fusion_server_sample_and_accept_synth(
                            slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft,
                            synth_probs, slot.spec_synth_rng, slot.spec_is_replay);
                } else if (slot.spec_is_replay) {
                    accepted = fusion_server_accept_replay(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                } else if (use_rejection) {
                    accepted = fusion_common_sampler_sample_and_accept_n_rejection(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, slot.spec_draft_q);
                } else {
                    accepted = fusion_common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                }

                FUSION_TENSOR_ASSERT(accepted.size() >= 1);

                const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();

                // the recurrent snapshots are only guaranteed for batches of up to n_rs_seq + 1 tokens, so a longer draft uses its checkpoint
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == FUSION_COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                    (ctx_tgt_seq_rm_type == FUSION_COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > fusion_model_n_rs_seq(ctx_tgt));

                // check for partial draft acceptance
                if (n_rollback > 0) {
                    if (use_ckpt_tgt) {
                        if (trace > 0) {
                            FUSION_SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n", accepted.size() - 1, slot.spec_draft.size());
                        }

                        // partial acceptance is not supported by the context -> truncate the draft and restore the state
                        slot.spec_is_replay = true;
                        slot.spec_draft = std::move(accepted);

                        const auto & ckpt = slot.spec_ckpt;

                        FUSION_SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n", ckpt.pos_min, ckpt.pos_max, ckpt.size());

                        FUSION_TENSOR_ASSERT(ckpt.load_tgt(slot.ctx_tgt, slot.id, FUSION_MODEL_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                        if (slot.ctx_dft) {
                            FUSION_TENSOR_ASSERT(ckpt.load_dft(slot.ctx_dft, slot.id, FUSION_MODEL_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                        }

                        slot.mem.seq_rm(slot.id, ckpt.pos_max + 1, -1);

                        slot.prompt.tokens.fusion_server_keep_first(ckpt.n_tokens);
                        fusion_common_sampler_copy(smpl_save.get(), slot.smpl.get());

                        return;
                    }
                }

                if (trace > 0) {
                    FUSION_SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft);
                }

                fusion_common_speculative_accept(spec.get(), slot.id, accepted.size() - 1);

                slot.spec_draft = std::move(accepted);
            }

            const auto fusion_server_ids = std::move(slot.spec_draft);

            size_t n_accepted = fusion_server_ids.size() - 1;
            if (slot.spec_is_replay && n_accepted > 0) {
                n_accepted--;
            }
            slot.spec_is_replay = false;

            slot.stats.fusion_server_update_gen_last();

            // update how many tokens out of those tested were accepted
            slot.stats.n_draft_accepted += n_accepted;
            slot.stats.n_draft_verif_steps += 1;

            auto & n_accepted_per_pos = slot.n_accepted_per_pos;
            if (n_accepted_per_pos.empty()) {
                n_accepted_per_pos.resize(fusion_common_speculative_n_max(spec.get()), 0);
            }
            for (size_t i = 0; i < n_accepted && i < n_accepted_per_pos.size(); ++i) {
                n_accepted_per_pos[i]++;
            }

            // add accepted tokens to the prompt
            slot.prompt.tokens.fusion_server_keep_first(slot.prompt.n_tokens() - n_draft);
            slot.prompt.tokens.insert({fusion_server_ids.begin(), fusion_server_ids.end() - 1});

            slot.sampled = fusion_server_ids.back(); // last accepted token
            FUSION_SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, fusion_server_ids.size(), n_draft);

            slot.mem.seq_rm(slot.id, slot.prompt.tokens.fusion_server_pos_next(), -1);

            for (size_t i = 0; i < fusion_server_ids.size(); ++i) {
                fusion_server_completion_token_output result;

                result.tok          = fusion_server_ids[i];
                result.text_to_send = fusion_common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f;

                // post_sampling_probs is not supported with speculative decoding
                if (slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs) {
                    std::vector<fusion_model_token_data> precomp;
                    result.prob = fusion_server_token_prob(slot, result.tok, false, spec_i_batch[i], &precomp);
                    populate_token_probs(slot, result, false, params_base.special, spec_i_batch[i], &precomp);
                }

                slot.stats.n_gen += 1;

                if (!process_token(result, slot)) {
                    slot.print_timings();
                    send_final_response(slot);
                    slot.fusion_server_release();

                    return;
                }
            }

            slot.print_timings_tg();

            FUSION_SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) n_accepted, (int) n_draft, slot.prompt.n_tokens());
        });
    }

    // context size of a single slot, capped by --kv-unified-per-slot and by the training context of the model
    int n_ctx_slot() const {
        int res = fusion_model_n_ctx_seq(ctx_tgt);

        if (params_base.kv_unified_per_slot > 0) {
            res = std::min(res, params_base.kv_unified_per_slot);
        }

        return std::min(res, fusion_model_model_n_ctx_train(model_tgt));
    }

    fusion_server_response_reader fusion_server_get_response_reader() {
        return fusion_server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }

    //
    // metrics helpers
    //

    // call before submitting a decode, so that the queued prompt stats can be timed
    void metrics_pre_decode() {
        t_decode_start = fusion_tensor_time_us();
    }

    // the batch is submitted, but its compute may not be done yet
    void metrics_queue_prompt(uint64_t n_tokens) {
        if (n_tokens == 0) {
            return;
        }
        if (n_prompt_queued == 0) {
            t_prompt_start = t_decode_start;
        }
        n_prompt_queued += n_tokens;
    }

    // call only after the context is synchronized, otherwise the time is meaningless
    void metrics_flush_prompt() {
        if (n_prompt_queued == 0) {
            return;
        }
        metrics.fusion_server_add_prompt(n_prompt_queued, fusion_tensor_time_us() - t_prompt_start);
        n_prompt_queued = 0;
    }

    // has_output is computed by the caller, which also already synchronized the context if it is set
    void metrics_post_decode(int32_t off, int32_t n_tokens, bool fusion_server_has_output) {
        metrics.n_decode++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                metrics.n_busy_slots++;
            }
            metrics.n_tokens_max = std::max(metrics.n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }

        // apply enqueued prompt tokens stats
        // note: a slot can be released before we get here, which clears its stats
        //       the tokens were still computed, counted in the global metrics, not in slot
        uint64_t n_prompt_tokens = 0;

        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];

            if (!t.is_prompt) {
                continue; // generated tokens are handled after sampling
            }

            n_prompt_tokens++;

            auto & slot = slots[t.id_slot];
            if (slot.stats.fusion_server_is_set()) {
                slot.stats.n_prompt_processed++;
            }
        }

        metrics_queue_prompt(n_prompt_tokens);

        if (fusion_server_has_output) {
            // the context is already synchronized, so the timings are correct
            metrics_flush_prompt();
        }

        // advance the prompt timing of the slots that had tokens in this batch
        // note: a second pass, it must run after the sync to reflect the compute
        const int64_t t_now = fusion_tensor_time_us();
        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];
            auto & slot = slots[t.id_slot];
            if (t.is_prompt && slot.stats.fusion_server_is_set()) {
                slot.stats.fusion_server_set_prompt_last(t_now);
            }
        }
    }

    // flush any queued prompt metrics if all slots are now idle
    void metrics_flush_idle() {
        if (n_prompt_queued == 0) {
            return;
        }

        fusion_model_synchronize(ctx_tgt);
        metrics_flush_prompt();
    }

    void metrics_on_prediction(const fusion_server_slot & slot) {
        const uint64_t t_us    = slot.stats.fusion_server_t_gen_us();
        const uint64_t n       = slot.stats.n_gen;
        const uint64_t n_steps = slot.stats.fusion_server_n_gen_steps();

        metrics.predict       .add(n, n_steps, t_us);
        metrics.predict_bucket.add(n, n_steps, t_us);

        metrics.n_draft_tokens      += slot.stats.n_draft_tokens;
        metrics.n_draft_accepted    += slot.stats.n_draft_accepted;
        metrics.n_draft_verif_steps += slot.stats.n_draft_verif_steps;

        auto & dst = metrics.n_accepted_per_pos;
        const auto & src = slot.n_accepted_per_pos;

        if (dst.size() < src.size()) {
            dst.resize(src.size(), 0);
        }
        for (size_t i = 0; i < src.size(); i++) {
            dst[i] += src[i];
        }
    }
};

//
// server_context (public API)
//

fusion_server_context::fusion_server_context() : impl(new fusion_server_context_impl()) {}
fusion_server_context::~fusion_server_context() = default;

bool fusion_server_context::fusion_server_load_model(fusion_common_params & params) {
    return impl->fusion_server_load_model(params);
}

void fusion_server_context::fusion_server_start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.fusion_server_start_loop(params.sleep_idle_seconds * 1000);
}

void fusion_server_context::terminate() {
    impl->queue_tasks.terminate();
    impl->queue_results.terminate();
}

fusion_model_context * fusion_server_context::fusion_server_get_model_context() const {
    return impl->ctx_tgt;
}

fusion_server_response_reader fusion_server_context::fusion_server_get_response_reader() {
    return impl->fusion_server_get_response_reader();
}

fusion_server_context_meta fusion_server_context::fusion_server_get_meta() const {
    auto bos_id = fusion_model_vocab_bos(impl->vocab);
    auto eos_id = fusion_model_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != FUSION_MODEL_TOKEN_NULL ? fusion_common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != FUSION_MODEL_TOKEN_NULL ? fusion_common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const char * ftype_name = fusion_model_ftype_name(fusion_model_model_ftype(impl->model_tgt));

    std::vector<std::string> tts_voices;
    if (impl->mctx) {
        for (int32_t i = 0; i < fusion_mtmd_gen_audio_get_info(impl->mctx).n_voices; i++) {
            tts_voices.push_back(fusion_mtmd_gen_audio_voice_name(impl->mctx, i));
        }
    }

    return fusion_server_context_meta {
        /* build_info              */ std::string(fusion_model_build_info()),
        /* model_name              */ impl->model_name,
        /* model_aliases           */ impl->model_aliases,
        /* model_tags              */ impl->model_tags,
        /* model_path              */ impl->params_base.model.path,
        /* model_output_modalities */ fusion_server_model_output_modalities(impl->model_tgt, impl->has_cap_chat(), impl->has_cap_tts()),
        /* has_mtmd                */ impl->mctx != nullptr,
        /* has_inp_image           */ impl->chat_params.allow_image,
        /* has_inp_audio           */ impl->chat_params.allow_audio,
        /* has_inp_video           */ impl->chat_params.allow_video,
        /* has_cap_chat            */ impl->has_cap_chat(),
        /* has_cap_tts             */ impl->has_cap_tts(),
        /* has_audio_stream        */ impl->fusion_mtmd_cap.audio_stream,
        /* tts_voices              */ std::move(tts_voices),
        /* json_ui_settings        */ impl->json_ui_settings,
        /* slot_n_ctx              */ impl->n_ctx_slot(),
        /* pooling_type            */ fusion_model_get_pooling_type(impl->ctx_tgt),

        /* chat_params             */ impl->chat_params,
        /* chat_template_caps      */ fusion_common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str           */ bos_token_str,
        /* eos_token_str           */ eos_token_str,
        /* fim_pre_token           */ fusion_model_vocab_fim_pre(impl->vocab),
        /* fim_sub_token           */ fusion_model_vocab_fim_suf(impl->vocab),
        /* fim_mid_token           */ fusion_model_vocab_fim_mid(impl->vocab),
        /* fim_pad_token           */ fusion_model_vocab_fim_pad(impl->vocab),
        /* fim_rep_token           */ fusion_model_vocab_fim_rep(impl->vocab),
        /* fim_sep_token           */ fusion_model_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog          */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type        */ fusion_model_vocab_type(impl->vocab),
        /* model_vocab_n_tokens    */ fusion_model_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train       */ fusion_model_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp        */ fusion_model_model_n_embd(impl->model_tgt),
        /* model_n_params          */ fusion_model_model_n_params(impl->model_tgt),
        /* model_size              */ fusion_model_model_size(impl->model_tgt),
        /* model_ftype             */ ftype_name,
    };
}

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct fusion_server_res_generator : fusion_server_res_spipe {
    fusion_server_response_reader rd;
    fusion_server_queue * queue_awake = nullptr; // set while this response keeps the server awake
    fusion_server_res_generator(fusion_server_queue & queue_tasks, fusion_server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.fusion_server_wait_until_no_sleep();
            queue_awake = &queue_tasks;
        }
    }
    ~fusion_server_res_generator() {
        if (queue_awake) {
            queue_awake->fusion_server_release_inflight();
        }
    }
    void ok(const fusion_server_json & response_data) {
        status = 200;
        data = fusion_server_safe_json_to_str(response_data);
    }
    void error(const fusion_server_json & error_data) {
        status = fusion_server_json_value(error_data, "code", 500);
        data = fusion_server_safe_json_to_str({{ "error", error_data }});
    }
};

void fusion_server_context::fusion_server_set_state_callback(fusion_server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
}

void fusion_server_context::fusion_server_set_video_decoder(const fusion_mtmd_helper_video_decoder * decoder) {
    impl->init_opt.video_params.decoder = decoder;
}

//
// server_routes
//

std::unique_ptr<fusion_server_res_generator> fusion_server_routes::handle_completions_impl(
            const fusion_server_http_req & req,
            fusion_server_task_type type,
            const fusion_server_json & data,
            const std::vector<fusion_server_raw_buffer> & files,
            fusion_server_task_response_type res_type,
            const fusion_common_chat_session & chat_session) {
    FUSION_TENSOR_ASSERT(type == FUSION_SERVER_TASK_TYPE_COMPLETION || type == FUSION_SERVER_TASK_TYPE_INFILL);

    auto res = fusion_server_create_response();
    auto completion_id = fusion_server_gen_chatcmplid();
    auto & rd = res->rd;
    auto & params = this->params;

    res->fusion_server_set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_chat()) {
        res->error(fusion_server_format_error_response("this server does not support chat/completions", FUSION_SERVER_ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    int32_t sse_ping_interval = params.sse_ping_interval;

    try {
        std::vector<fusion_server_task> tasks;

        const auto & prompt = data.at("prompt");

        if (!params.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params.path_prompts_log_dir) / fusion_common_string_format("%012" PRId64 ".txt", fusion_tensor_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << (prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());
            } else {
                FUSION_SRV_ERR("failed to create %s\n", file_path.string().c_str());
            }
        }

        // process prompt
        std::vector<fusion_server_tokens> inputs;

        if (ctx_server.mctx != nullptr && chat_session.has_template()) {
            // chat path, only the media markers from the chat template are replaced by files
            inputs.push_back(fusion_server_process_mtmd_chat_prompt(ctx_server.mctx, chat_session, files, ctx_server.init_opt));
        } else if (res_type != FUSION_SERVER_TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
            // OAI compatible path with MTMD and a raw prompt string. NOT-IMPLEMENTED-TRACKED[E-098]: cannot merge into the generic path below:
            // files here come from already-extracted OAI content parts, while
            // tokenize_input_prompts reloads media from the prompt JSON.
            inputs.push_back(fusion_server_process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt));
        } else {
            // Everything else, including multimodal completions.
            inputs = fusion_server_tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true, ctx_server.init_opt);
        }

        for (size_t i = 0; i < inputs.size(); i++) {
            fusion_server_task task = fusion_server_task(type);

            task.id = rd.fusion_server_get_new_id();

            task.tokens = std::move(inputs[i]);
            task.params = fusion_server_schema::fusion_server_eval_model_cmpl_schema(
                    ctx_server.vocab,
                    params,
                    meta->logit_bias_eog,
                    data);

            task.fusion_server_apply_chat_session(chat_session);

            task.id_slot = fusion_server_json_value(data, "id_slot", -1);
            sse_ping_interval = task.params.sse_ping_interval;

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.fusion_server_add_child(task.id, rd.fusion_server_get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        rd.post_tasks(std::move(tasks), chat_session);
    } catch (const std::exception & e) {
        res->error(fusion_server_format_error_response(e.what(), FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool stream = fusion_server_json_value(data, "stream", false);

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.fusion_server_wait_for_all(req.fusion_server_should_stop);
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->fusion_server_to_json());
            return res;
        } else {
            fusion_server_json arr = fusion_server_json::array();
            for (auto & res : all_results.results) {
                FUSION_TENSOR_ASSERT(dynamic_cast<fusion_server_task_result_cmpl_final*>(res.get()) != nullptr);
                arr.push_back(res->fusion_server_to_json());
            }
            FUSION_TENSOR_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
            } else if (res_type == FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_CHAT || res_type == FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                fusion_server_json & usage   = arr[0]["usage"];
                fusion_server_json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }

                // OAI counts generated tokens across all choices
                int64_t n_completion_tokens = 0;
                for (auto & item : arr) {
                    n_completion_tokens += item["usage"]["completion_tokens"].get<int64_t>();
                }
                usage["completion_tokens"] = n_completion_tokens;
                usage["total_tokens"]      = usage["prompt_tokens"].get<int64_t>() + n_completion_tokens;

                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
        }
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: (pinned upstream reference)
        auto first_result = rd.fusion_server_next(req.fusion_server_should_stop);
        if (first_result == nullptr) {
            FUSION_TENSOR_ASSERT(req.fusion_server_should_stop());
            return res; // connection is closed
        }

        if (first_result->fusion_server_is_error()) {
            res->error(first_result->fusion_server_to_json());
            return res;
        }

        FUSION_TENSOR_ASSERT(
            dynamic_cast<fusion_server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<fusion_server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        // next responses are streamed
        // to be sent immediately
        fusion_server_json first_result_json = first_result->fusion_server_to_json();
        if (first_result_json == nullptr) {
            res->data = ""; // simply send HTTP headers and status code
        } else if (res_type == FUSION_SERVER_TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = fusion_server_format_anthropic_sse(first_result_json);
        } else if (res_type == FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = fusion_server_format_oai_resp_sse(first_result_json);
        } else {
            res->data = fusion_server_format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->fusion_server_set_next([res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
            static auto format_error = [](fusion_server_task_response_type res_type, const fusion_server_json & res_json) {
                if (res_type == FUSION_SERVER_TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return fusion_server_format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return fusion_server_format_oai_sse(fusion_server_json {{ "error", res_json }});
                }
            };

            auto effective_should_stop = [&res_this]() {
                return res_this->fusion_server_should_stop();
            };

            try {
                if (effective_should_stop()) {
                    FUSION_SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                fusion_server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.fusion_server_has_next()) {
                    switch (res_type) {
                        case FUSION_SERVER_TASK_RESPONSE_TYPE_NONE:
                        case FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_RESP:
                        case FUSION_SERVER_TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    FUSION_SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                bool timeout = false;
                int64_t start_time = fusion_tensor_time_ms();
                auto result = rd.fusion_server_next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true; // should_stop condition met
                    } else if (sse_ping_interval > 0 && fusion_tensor_time_ms() - start_time > (int64_t)sse_ping_interval * 1000) {
                        timeout = true;
                        return true; // timeout
                    }
                    return false;
                });

                if (timeout) {
                    // some clients may time out (e.g. undici) will time out if no data is received for a while, so we need to send a ping to keep the connection alive
                    FUSION_SRV_DBG("%s", "sending SSE ping\n");
                    output = ":\n\n";
                    return true;
                }

                if (result == nullptr) {
                    FUSION_SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    FUSION_TENSOR_ASSERT(effective_should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->fusion_server_is_error()) {
                    fusion_server_json res_json = result->fusion_server_to_json();
                    output = format_error(res_type, res_json);
                    FUSION_SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else {
                    FUSION_TENSOR_ASSERT(
                        dynamic_cast<fusion_server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<fusion_server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    fusion_server_json res_json = result->fusion_server_to_json();
                    if (res_type == FUSION_SERVER_TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = fusion_server_format_anthropic_sse(res_json);
                    } else if (res_type == FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = fusion_server_format_oai_resp_sse(res_json);
                    } else {
                        output = fusion_server_format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                fusion_server_json error_json = fusion_server_format_error_response(e.what(), FUSION_SERVER_ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on exception
                return false;
            }
        });
    }

    return res;
}

std::unique_ptr<fusion_server_res_generator> fusion_server_routes::fusion_server_create_response(bool bypass_sleep) {
    return std::make_unique<fusion_server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

fusion_server_routes::fusion_server_routes(const fusion_common_params & params, fusion_server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    fusion_server_init_routes();

    // note: this must be registered before load_model()
    //       so that on sleep phase, the callback is called before ctx is destroyed
    queue_tasks.fusion_server_on_sleeping_state([this](bool fusion_server_is_sleeping) {
        fusion_server_update_cached_responses(fusion_server_is_sleeping);
    });
}

static fusion_server_json fusion_server_get_res_model_info(const fusion_server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return {
        {"id",       meta.model_name},
        {"aliases",  meta.model_aliases},
        {"tags",     meta.model_tags},
        {"object",   "model"},
        {"architecture", fusion_server_model_architecture_json(
            meta.has_inp_image,
            meta.has_inp_audio,
            meta.has_inp_video,
            meta.model_output_modalities)},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta",     {
            {"vocab_type",  meta.model_vocab_type},
            {"n_vocab",     meta.model_vocab_n_tokens},
            {"n_ctx",       meta.slot_n_ctx},
            {"n_ctx_train", meta.model_n_ctx_train},
            {"n_embd",      meta.model_n_embd_inp},
            {"n_params",    meta.model_n_params},
            {"size",        meta.model_size},
            {"ftype",       meta.model_ftype},
        }},
    };
}

static fusion_server_json fusion_server_get_res_models(const fusion_server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    // Container format from the model file magic (QUA1 => "quant",
    // FTINY001 => "ftiny", otherwise the GGUF-family default).
    std::string container_format = "gguf";
    {
        std::ifstream probe(meta.model_path, std::ios::binary);
        char magic8[8] = {};
        if (probe && probe.read(magic8, sizeof(magic8))) {
            if (std::memcmp(magic8, "QUA1", 4) == 0) {
                container_format = "quant";
            } else if (std::memcmp(magic8, "FTINY001", 8) == 0) {
                container_format = "ftiny";
            }
        }
    }

    return fusion_server_json{
        {"models", fusion_server_json::array({
            {
                {"name",  meta.model_name},
                {"model", meta.model_name},
                {"modified_at", ""},
                {"size", ""},
                {"digest", ""}, // dummy value, the pinned upstream server does not support managing model file's hash
                {"type", "model"},
                {"description", ""},
                {"tags", fusion_server_json::array({""})},
                {"capabilities", meta.has_mtmd ? fusion_server_json::array({"completion","multimodal"}) : fusion_server_json::array({"completion"})},
                {"parameters", ""},
                {"details", {
                    {"parent_model", ""},
                    {"format", container_format},
                    {"family", ""},
                    {"families", fusion_server_json::array({""})},
                    {"parameter_size", ""},
                    {"quantization_level", ""}
                }}
            }
        })},
        {"object", "list"},
        {"data", fusion_server_json::array({
            fusion_server_get_res_model_info(meta),
        })}
    };
}

// Paged-KV block-pool snapshot for GET /props (alternatives closure).
static fusion_server_json fusion_server_kv_paging_json(const quant::ServerKVBlockStats & ks) {
    return fusion_server_json {
        { "enabled",           ks.enabled },
        { "total_blocks",      ks.total_blocks },
        { "tokens_per_block",  ks.tokens_per_block },
        { "free_blocks",       ks.free_blocks },
        { "cached_blocks",     ks.cached_blocks },
        { "active_blocks",     ks.active_blocks },
        { "shared_blocks",     ks.shared_blocks },
        { "active_sequences",  ks.active_sequences },
        { "tracked_tokens",    ks.tracked_tokens },
    };
}

static fusion_server_json fusion_server_get_res_props(const fusion_server_context_meta & meta, const fusion_common_params & params, bool fusion_server_is_sleeping) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    fusion_server_task_params tparams;
    tparams.sampling = params.sampling;
    fusion_server_json default_generation_settings_for_props = fusion_server_json {
        { "params", tparams.fusion_server_to_json(true) },
        { "n_ctx",  meta.slot_n_ctx },
    };

    std::string tmpl_default = fusion_common_chat_templates_source(meta.chat_params.tmpls.get(), "");
    std::string tmpl_tools   = fusion_common_chat_templates_source(meta.chat_params.tmpls.get(), "tool_use");

    fusion_server_json props = {
        { "default_generation_settings", default_generation_settings_for_props },
        // UI role detection (ServerRole in apps/chat): a single-model instance
        // reports "model"; the router reports "router" from get_router_props.
        { "role",                        "model" },
        { "total_slots",                 params.n_parallel },
        { "model_alias",                 meta.model_name },
        { "model_ftype",                 meta.model_ftype },
        { "model_path",                  meta.model_path },
        { "modalities",                  fusion_server_json {
            {"vision", meta.has_inp_image},
            {"video",  meta.has_inp_video},
            {"audio",  meta.has_inp_audio},
        } },
        { "media_marker",                fusion_server_get_media_marker() },
        { "endpoint_slots",              params.endpoint_slots },
        { "endpoint_props",              params.endpoint_props },
        { "endpoint_metrics",            params.endpoint_metrics },
        { "ui",                          params.ui },
        { "ui_settings",                 meta.json_ui_settings },
        { "chat_template",               tmpl_default },
        { "chat_template_caps",          meta.chat_template_caps },
        { "bos_token",                   meta.bos_token_str },
        { "eos_token",                   meta.eos_token_str },
        { "build_info",                  meta.build_info },
        { "is_sleeping",                 fusion_server_is_sleeping },
        { "cors_proxy_enabled",          params.fusion_mcp_proxy },
        { "ui_agent",                    params.ui_agent },
    };

    if (!params.fusion_server_connect_code.empty()) {
        props["connect_code"] = params.fusion_server_connect_code;
    }
    if (!meta.tts_voices.empty()) {
        props["voices"] = meta.tts_voices;
    }
    if (params.use_jinja) {
        if (!tmpl_tools.empty()) {
            props["chat_template_tool_use"] = tmpl_tools;
        }
    }

    return props;
}

fusion_server_json fusion_server_routes::fusion_server_get_model_info() const {
    return fusion_server_get_res_model_info(*meta);
}

const fusion_common_params & fusion_server_routes::fusion_server_get_params() const {
    return params;
}

// body of /tts and /v1/audio/speech; multipart form fields arrive as strings, the numeric and boolean params get their types back
static fusion_server_json fusion_server_parse_tts_body(const fusion_server_http_req & req) {
    fusion_server_json body = fusion_server_json::parse(req.body);
    for (const char * k : { "top_k", "n_predict", "max_tokens", "seed", "flow_steps" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stoll(body[k].get<std::string>());
        }
    }
    for (const char * k : { "top_p", "temperature", "repeat_penalty", "repetition_penalty", "speed", "loudness", "cfg_scale" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stof(body[k].get<std::string>());
        }
    }
    if (body.contains("stream") && body["stream"].is_string()) {
        body["stream"] = body["stream"] == "true";
    }
    return body;
}

void fusion_server_routes::fusion_server_init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_health = [this](const fusion_server_http_req &) {
        // error and loading states are handled by middleware
        auto res = fusion_server_create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        FUSION_TENSOR_UNUSED(ctx_server);

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_metrics = [this](const fusion_server_http_req & req) {
        auto res = fusion_server_create_response(true);
        if (!params.endpoint_metrics) {
            res->error(fusion_server_format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", FUSION_SERVER_ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // render response using cached_metrics
        auto use_cached_metrics = [&]() {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->headers["Process-Start-Time-Unix"] = std::to_string(cached_metrics.t_start);
            fusion_server_task_result_metrics tmp;
            tmp.metrics = cached_metrics;
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = tmp.fusion_server_to_metrics();
            // the gauges are averaged over the window between two scrapes
            cached_metrics.fusion_server_reset_bucket();
            should_reset_buckets = true;
        };

        if (queue_tasks.fusion_server_is_sleeping()) {
            use_cached_metrics();

        } else {
            // request slots data using task queue
            {
                fusion_server_task task(FUSION_SERVER_TASK_TYPE_METRICS);
                task.id = res->rd.fusion_server_get_new_id();
                // the gauges are averaged over the window between two scrapes
                task.metrics_reset_bucket = true;
                res->rd.fusion_server_post_task(std::move(task), true); // high-priority task
            }

            // a task posted right before sleeping is never processed, do not wait for it
            auto result = res->rd.fusion_server_next([&]{
                return req.fusion_server_should_stop() || queue_tasks.fusion_server_is_sleeping();
            });
            if (!result) {
                if (!req.fusion_server_should_stop()) {
                    use_cached_metrics();
                }
                return res;
            }

            if (result->fusion_server_is_error()) {
                res->error(result->fusion_server_to_json());
                return res;
            }

            auto res_task = dynamic_cast<fusion_server_task_result_metrics*>(result.get());
            FUSION_TENSOR_ASSERT(res_task != nullptr);

            res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->metrics.t_start);
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = res_task->fusion_server_to_metrics();
        }

        return res;
    };

    this->get_slots = [this](const fusion_server_http_req & req) {
        auto res = fusion_server_create_response();
        if (!params.endpoint_slots) {
            res->error(fusion_server_format_error_response("This server does not support slots endpoint. Start it with `--slots`", FUSION_SERVER_ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            fusion_server_task task(FUSION_SERVER_TASK_TYPE_SLOT_GET);
            task.id = res->rd.fusion_server_get_new_id();
            res->rd.fusion_server_post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.fusion_server_next(req.fusion_server_should_stop);
        if (!result) {
            // connection was closed
            FUSION_TENSOR_ASSERT(req.fusion_server_should_stop());
            return res;
        }

        if (result->fusion_server_is_error()) {
            res->error(result->fusion_server_to_json());
            return res;
        }

        auto * res_task = dynamic_cast<fusion_server_task_result_slots*>(result.get());
        FUSION_TENSOR_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.fusion_server_get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(fusion_server_format_error_response("no slot available", FUSION_SERVER_ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->fusion_server_to_json());
        return res;
    };

    this->post_slots = [this](const fusion_server_http_req & req) {
        auto res = fusion_server_create_response();
        if (params.slot_save_path.empty()) {
            res->error(fusion_server_format_error_response("This server does not support slots action. Start it with `--slot-save-path`", FUSION_SERVER_ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.fusion_server_get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(fusion_server_format_error_response("Invalid slot ID", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.fusion_server_get_param("action");

        if (action == "save") {
            return fusion_server_handle_slots_save(req, id_slot);
        }
        if (action == "restore") {
            return fusion_server_handle_slots_restore(req, id_slot);
        }
        if (action == "erase") {
            return fusion_server_handle_slots_erase(req, id_slot);
        }

        res->error(fusion_server_format_error_response("Invalid action", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const fusion_server_http_req &) {
        auto res = fusion_server_create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.fusion_server_is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_props);
        } else {
            fusion_server_json props = fusion_server_get_res_props(*meta, params, false);
            props["kv_paging"] = fusion_server_kv_paging_json(ctx_server.kv_paging_stats());
            res->ok(props);
        }
        return res;
    };

    this->post_props = [this](const fusion_server_http_req &) {
        auto res = fusion_server_create_response();
        if (!params.endpoint_props) {
            res->error(fusion_server_format_error_response("This server does not support changing global properties. Start it with `--props`", FUSION_SERVER_ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const fusion_server_http_req & req) {
        auto res = fusion_server_create_response();
        // check model compatibility
        std::string err;
        if (fusion_model_vocab_fim_pre(ctx_server.vocab) == FUSION_MODEL_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (fusion_model_vocab_fim_suf(ctx_server.vocab) == FUSION_MODEL_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (fusion_model_vocab_fim_mid(ctx_server.vocab) == FUSION_MODEL_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(fusion_server_format_error_response(fusion_common_string_format("Infill is not supported by this model: %s", err.c_str()), FUSION_SERVER_ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        fusion_server_json data = fusion_server_json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(fusion_server_format_error_response("\"prompt\" must be a string", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(fusion_server_format_error_response("\"input_prefix\" is required", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(fusion_server_format_error_response("\"input_suffix\" is required", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(fusion_server_format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        fusion_server_json input_extra = fusion_server_json_value(data, "input_extra", fusion_server_json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(fusion_server_format_error_response("extra_context chunk must contain a \"text\" field with a string value", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(fusion_server_format_error_response("extra_context chunk's \"filename\" field must be a string", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = fusion_server_json_value(data, "prompt", std::string());
        std::vector<fusion_server_tokens> tokenized_prompts = fusion_server_tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true, ctx_server.init_opt);
        FUSION_SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());

        // FIM formatting splices raw prompt tokens; media placeholders would
        // silently corrupt the infill prompt, so reject them instead.
        for (const auto & tokenized_prompt : tokenized_prompts) {
            if (tokenized_prompt.has_mtmd) {
                res->error(fusion_server_format_error_response("infill does not support multimodal prompts", FUSION_SERVER_ERROR_TYPE_NOT_SUPPORTED));
                return res;
            }
        }
        data["prompt"] = fusion_server_format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].fusion_server_get_tokens(), // multimodal prompts rejected above
            fusion_server_json_value(data, "fim_project_name", std::string("myproject")),
            fusion_server_json_value(data, "fim_current_filename", std::string("filename")),
            fusion_server_json_value(data, "fim_prefix_ratio", 3));

        std::vector<fusion_server_raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            FUSION_SERVER_TASK_TYPE_INFILL,
            data,
            files,
            FUSION_SERVER_TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const fusion_server_http_req & req) {
        auto res = fusion_server_create_response();
        std::vector<fusion_server_raw_buffer> files; // dummy
        const fusion_server_json body = fusion_server_json::parse(req.body);
        return handle_completions_impl(
            req,
            FUSION_SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            FUSION_SERVER_TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const fusion_server_http_req & req) {
        auto res = fusion_server_create_response();
        std::vector<fusion_server_raw_buffer> files; // dummy
        const fusion_server_json body = fusion_server_json::parse(req.body);
        return handle_completions_impl(
            req,
            FUSION_SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const fusion_server_http_req & req) {
        auto res = fusion_server_create_response();
        std::vector<fusion_server_raw_buffer> files;
        fusion_server_json body = fusion_server_json::parse(req.body);
        fusion_common_chat_session session;
        fusion_server_json body_parsed = fusion_server_oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            FUSION_SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_CHAT,
            session);
    };

    this->post_chat_completions_tok = [this](const fusion_server_http_req & req) {
        return fusion_server_handle_count_tokens(req, FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_control = [this](const fusion_server_http_req & req) {
        auto res = fusion_server_create_response();
        const fusion_server_json body = fusion_server_json::parse(req.body);

        const std::string cmpl_id = fusion_server_json_value(body, "id", std::string());
        const std::string action  = fusion_server_json_value(body, "action", std::string());
        if (cmpl_id.empty()) {
            res->error(fusion_server_format_error_response("missing completion id", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (action != "reasoning_end") {
            res->error(fusion_server_format_error_response("unknown control action", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            fusion_server_task task(FUSION_SERVER_TASK_TYPE_CONTROL);
            task.id              = rd.fusion_server_get_new_id();
            task.params.control_cmpl_id = cmpl_id;
            task.params.control_action  = FUSION_SERVER_CONTROL_ACTION_REASONING_END;
            rd.fusion_server_post_task(std::move(task));
        }

        auto result = rd.fusion_server_next(req.fusion_server_should_stop);
        if (!result) {
            FUSION_TENSOR_ASSERT(req.fusion_server_should_stop());
            return res;
        }
        if (result->fusion_server_is_error()) {
            res->error(result->fusion_server_to_json());
            return res;
        }
        res->ok(result->fusion_server_to_json());
        return res;
    };

    this->post_responses_oai = [this](const fusion_server_http_req & req) {
        auto res = fusion_server_create_response();
        std::vector<fusion_server_raw_buffer> files;
        fusion_server_json body = fusion_server_chat_convert_responses_to_chatcmpl(fusion_server_json::parse(req.body));
        FUSION_SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        FUSION_SRV_DBG("converted request: %s\n", body.dump().c_str());
        fusion_common_chat_session session;
        fusion_server_json body_parsed = fusion_server_oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            FUSION_SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_RESP,
            session);
    };

    this->post_responses_tok_oai = [this](const fusion_server_http_req & req) {
        return fusion_server_handle_count_tokens(req, FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const fusion_server_http_req & req) {
        auto res = fusion_server_create_response();

        if (!meta->has_mtmd || !meta->chat_params.allow_audio) {
            res->error(fusion_server_format_error_response("The current model does not support audio input.", FUSION_SERVER_ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<fusion_server_raw_buffer> files;
        fusion_server_json body = fusion_server_convert_transcriptions_to_chatcmpl(
            fusion_server_json::parse(req.body),
            meta->chat_params.tmpls.get(),
            req.files,
            files);
        FUSION_SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        FUSION_SRV_DBG("converted request: %s\n", body.dump().c_str());
        fusion_common_chat_session session;
        fusion_server_json body_parsed = fusion_server_oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session,
            /* allow_media_marker_parts */ true);
        return handle_completions_impl(
            req,
            FUSION_SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_ASR,
            session);
    };

    // realtime transcription over websocket, modeled after the OpenAI realtime API
    // audio is PCM16 mono at the model sample rate, sent as base64 in input_audio_buffer.append events
    // input_audio_buffer.commit with "final": true ends the input, closing the socket also ends it
    this->ws_realtime = [this](const fusion_server_http_req & req, fusion_server_http_context::fusion_server_ws_conn & conn) {
        // make sure sleep state is handled by create_response()
        auto res = fusion_server_create_response();

        auto send_event = [&conn](fusion_server_json ev) {
            ev["event_id"] = "event_" + fusion_server_random_string();
            conn.send(fusion_server_safe_json_to_str(ev));
        };
        auto send_error_event = [&send_event](const std::string & message, const std::string & type) {
            send_event(fusion_server_json {
                {"type", "error"},
                {"error", {
                    {"type",    type},
                    {"code",    nullptr},
                    {"message", message},
                    {"param",   nullptr},
                }},
            });
        };

        // models that answer after the audio hold a conversation, see server-realtime.h
        // live transcription: Voxtral Realtime (no chat), or an "asr" model in a session opened with ?intent=transcription
        const bool live_asr = !ctx_server.asr_prompt.empty() && req.fusion_server_get_param("intent") == "transcription";
        if (ctx_server.fusion_mtmd_cap.audio_duplex || (ctx_server.fusion_mtmd_cap.audio_stream && ctx_server.fusion_mtmd_cap.chat && !live_asr)) {
            fusion_server_realtime_conversation({queue_tasks, queue_results, *meta, params, ctx_server.mctx, ctx_server.fusion_mtmd_cap, ctx_server.vocab}, conn);
            return;
        }

        if (!meta->has_audio_stream) {
            send_error_event("The current model does not support realtime transcription.", "invalid_request_error");
            conn.close();
            return;
        }

        const std::string session_id = "sess_" + fusion_server_random_string();
        const int model_rate = fusion_mtmd_get_audio_sample_rate(ctx_server.mctx);
        fusion_server_json session_config = fusion_server_json {
            {"id",     session_id},
            {"object", "realtime.transcription_session"},
            {"type",   "transcription"},
            {"audio",  {{"input", {
                {"format",          {{"type", "audio/pcm"}, {"rate", model_rate}}},
                {"transcription",   {{"model", meta->model_name}}},
                {"turn_detection",  nullptr},
                {"noise_reduction", nullptr},
            }}}},
        };

        auto & rd = res->rd;
        {
            fusion_server_task task(FUSION_SERVER_TASK_TYPE_TRANSCRIBE_RT);
            task.id = rd.fusion_server_get_new_id();
            task.params.sampling          = params.sampling;
            task.params.stream            = true;
            task.params.oaicompat_cmpl_id = session_id;
            task.params.oaicompat_model   = meta->model_name;
            rd.fusion_server_post_task(std::move(task));
        }

        // the slot answers once its audio stream is live, the session starts there
        {
            auto result = rd.fusion_server_next([&conn]() { return !conn.is_open(); });
            if (!result || result->fusion_server_is_error()) {
                if (result) {
                    send_error_event(fusion_server_json_value(result->fusion_server_to_json(), "message", std::string("server error")), "server_error");
                }
                conn.close();
                return;
            }
        }
        send_event(fusion_server_json {{"type", "session.created"}, {"session", session_config}});

        // one item per committed audio buffer, deltas are attributed to the current item
        std::mutex  mutex_item;
        std::string item_id = "item_" + fusion_server_random_string();
        std::string item_prev; // the committed item before item_id, empty for the first one
        std::string item_text;

        // called with mutex_item held
        auto send_completed = [&]() {
            send_event(fusion_server_json {
                {"type",          "conversation.item.input_audio_transcription.completed"},
                {"item_id",       item_id},
                {"content_index", 0},
                {"transcript",    item_text},
            });
            item_text.clear();
        };

        auto post_control = [&](fusion_server_control_action action, std::vector<float> && audio) {
            fusion_server_response_reader ctl(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
            fusion_server_task task(FUSION_SERVER_TASK_TYPE_CONTROL);
            task.id                     = ctl.fusion_server_get_new_id();
            task.params.control_action  = action;
            task.params.control_cmpl_id = session_id;
            task.params.control_audio   = std::move(audio);
            ctl.fusion_server_post_task(std::move(task));
            auto result = ctl.fusion_server_next([&conn]() { return !conn.is_open(); });
            auto * control = result ? dynamic_cast<fusion_server_task_result_control *>(result.get()) : nullptr;
            return control && control->success;
        };

        // client events are read on this thread, the transcript is sent from the thread below
        std::atomic<bool> input_ended{false};
        std::thread reader([&]() {
            int                        input_rate = model_rate;
            fusion_mtmd_helper::resampler_ptr resampler; // input_rate -> model_rate
            std::string msg;
            while (conn.read(msg) != 0) {
                fusion_server_json ev;
                try {
                    ev = fusion_server_json::parse(msg);
                } catch (const std::exception &) {
                    send_error_event("invalid JSON", "invalid_request_error");
                    continue;
                }
                const std::string type = fusion_server_json_value(ev, "type", std::string());
                if (type == "session.update" || type == "transcription_session.update") {
                    const fusion_server_json session = fusion_server_json_value(ev, "session", fusion_server_json::object());
                    const fusion_server_json audio   = session.is_object() ? session.value("audio", fusion_server_json::object()) : fusion_server_json::object();
                    const fusion_server_json in      = audio.is_object() ? audio.value("input", fusion_server_json::object()) : fusion_server_json::object();
                    if (in.is_object() && in.contains("format") && in["format"].is_object()) {
                        const int rate = fusion_server_json_value(in["format"], "rate", input_rate);
                        if (rate < 8000 || rate > 192000) {
                            send_error_event("session.update: the input audio rate must be between 8000 and 192000 Hz", "invalid_request_error");
                            continue;
                        }
                        if (rate != input_rate) {
                            input_rate = rate;
                            resampler.reset();
                            session_config["audio"]["input"]["format"]["rate"] = rate;
                        }
                    }
                    send_event(fusion_server_json {{"type", "session.updated"}, {"session", session_config}});
                } else if (type == "input_audio_buffer.append") {
                    std::string pcm;
                    try {
                        pcm = base64::decode(fusion_server_json_value(ev, "audio", std::string()));
                    } catch (const std::exception &) {
                        send_error_event("invalid base64 audio", "invalid_request_error");
                        continue;
                    }
                    std::vector<float> samples(pcm.size() / 2);
                    for (size_t i = 0; i < samples.size(); i++) {
                        int16_t v;
                        memcpy(&v, pcm.data() + 2 * i, sizeof(v));
                        samples[i] = v / 32768.0f;
                    }
                    if (!resampler) {
                        resampler.reset(fusion_mtmd_helper_resampler_init(input_rate, model_rate));
                        if (!resampler) {
                            send_error_event("failed to initialize the audio resampler", "server_error");
                            break;
                        }
                    }
                    const float * out = nullptr;
                    const int64_t n   = fusion_mtmd_helper_resampler_process(resampler.get(), samples.data(), samples.size(), &out);
                    if (n < 0) {
                        send_error_event("failed to resample the audio", "server_error");
                        break;
                    }
                    if (n == 0) {
                        continue;
                    }
                    if (out != samples.data()) {
                        samples.assign(out, out + n);
                    }
                    if (!post_control(FUSION_SERVER_CONTROL_ACTION_AUDIO_APPEND, std::move(samples))) {
                        break;
                    }
                } else if (type == "input_audio_buffer.commit") {
                    // "final": true ends the input, the last item is completed when the stream drains
                    if (fusion_server_json_value(ev, "final", false)) {
                        input_ended = true;
                        post_control(FUSION_SERVER_CONTROL_ACTION_AUDIO_END, {});
                        continue;
                    }
                    if (!post_control(FUSION_SERVER_CONTROL_ACTION_AUDIO_COMMIT, {})) {
                        break;
                    }
                    // completed is sent once the rows of the committed audio are decoded (audio_commit_drained below)
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_event(fusion_server_json {
                        {"type",             "input_audio_buffer.committed"},
                        {"previous_item_id", item_prev.empty() ? fusion_server_json(nullptr) : fusion_server_json(item_prev)},
                        {"item_id",          item_id},
                    });
                } else if (type == "input_audio_buffer.clear") {
                    send_event(fusion_server_json {{"type", "input_audio_buffer.cleared"}});
                } else {
                    send_error_event("unknown event type: " + type, "invalid_request_error");
                }
            }
            if (!input_ended.exchange(true)) {
                post_control(FUSION_SERVER_CONTROL_ACTION_AUDIO_END, {});
            }
            // the result loop waits on the socket, nobody reads it from here on
            conn.close();
        });

        while (true) {
            auto result = rd.fusion_server_next([&conn]() { return !conn.is_open(); });
            if (!result) {
                break; // connection closed
            }
            if (result->fusion_server_is_error()) {
                send_error_event(fusion_server_json_value(result->fusion_server_to_json(), "message", std::string("server error")), "server_error");
                break;
            }
            if (auto * partial = dynamic_cast<fusion_server_task_result_cmpl_partial *>(result.get())) {
                if (partial->audio_commit_drained) {
                    // complete the committed item and open the next one
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_completed();
                    item_prev = item_id;
                    item_id   = "item_" + fusion_server_random_string();
                } else if (!partial->content.text.empty()) {
                    std::lock_guard<std::mutex> lock(mutex_item);
                    item_text += partial->content.text;
                    send_event(fusion_server_json {
                        {"type",          "conversation.item.input_audio_transcription.delta"},
                        {"item_id",       item_id},
                        {"content_index", 0},
                        {"delta",         partial->content.text},
                    });
                }
            } else if (result->fusion_server_is_stop()) {
                std::lock_guard<std::mutex> lock(mutex_item);
                send_completed();
                break;
            }
        }

        input_ended = true;
        conn.close();
        reader.join();
    };

    this->post_anthropic_messages = [this](const fusion_server_http_req & req) {
        auto res = fusion_server_create_response();
        std::vector<fusion_server_raw_buffer> files;
        fusion_server_json body = fusion_server_chat_convert_anthropic_to_oai(fusion_server_json::parse(req.body));
        FUSION_SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        FUSION_SRV_DBG("converted request: %s\n", body.dump().c_str());
        fusion_common_chat_session session;
        fusion_server_json body_parsed = fusion_server_oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            FUSION_SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            FUSION_SERVER_TASK_RESPONSE_TYPE_ANTHROPIC,
            session);
    };

    this->post_anthropic_count_tokens = [this](const fusion_server_http_req & req) {
        return fusion_server_handle_count_tokens(req, FUSION_SERVER_TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const fusion_server_http_req & req) {
        auto res = fusion_server_create_response();
        std::vector<fusion_server_raw_buffer> files; // dummy, unused
        fusion_common_chat_session session;   // dummy, unused
        fusion_server_json body = fusion_server_json::parse(req.body);
        fusion_server_json data = fusion_server_oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const fusion_server_http_req &) {
        auto res = fusion_server_create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.fusion_server_is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_models);
        } else {
            res->ok(fusion_server_get_res_models(*meta));
        }
        return res;
    };

    this->post_tokenize = [this](const fusion_server_http_req & req) {
        auto res = fusion_server_create_response();
        const fusion_server_json body = fusion_server_json::parse(req.body);
        fusion_server_json tokens_response = fusion_server_json::array();
        if (body.count("content") != 0) {
            const bool add_special = fusion_server_json_value(body, "add_special", false);
            const bool parse_special = fusion_server_json_value(body, "parse_special", true);
            const bool with_pieces = fusion_server_json_value(body, "with_pieces", false);

            fusion_model_tokens tokens = fusion_server_tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string fusion_server_piece = fusion_common_token_to_piece(ctx_server.vocab, token);
                    fusion_server_json piece_json;

                    // Check if the piece is valid UTF-8
                    if (fusion_server_is_valid_utf8(fusion_server_piece)) {
                        piece_json = fusion_server_piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = fusion_server_json::array();
                        for (unsigned char c : fusion_server_piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(fusion_server_json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const fusion_server_http_req & req) {
        auto res = fusion_server_create_response();
        const fusion_server_json body = fusion_server_json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const fusion_model_tokens tokens = body.at("tokens").get<fusion_model_tokens>();
            content = fusion_common_detokenize(ctx_server.vocab, tokens);
        }

        res->ok(fusion_server_json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const fusion_server_http_req & req) {
        return fusion_server_handle_embeddings_impl(req, FUSION_SERVER_TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const fusion_server_http_req & req) {
        return fusion_server_handle_embeddings_impl(req, FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_rerank = [this](const fusion_server_http_req & req) {
        return fusion_server_handle_rerank_impl(req);
    };

    this->post_tts = [this](const fusion_server_http_req & req) {
        return fusion_server_handle_tts_impl(req, fusion_server_parse_tts_body(req));
    };

    this->post_speech_oai = [this](const fusion_server_http_req & req) {
        fusion_server_json body = fusion_server_convert_speech_to_tts(fusion_server_parse_tts_body(req));
        FUSION_SRV_DBG("%s\n", "Request converted: OpenAI Speech -> TTS");
        FUSION_SRV_DBG("converted request: %s\n", body.dump().c_str());
        return fusion_server_handle_tts_impl(req, std::move(body));
    };

    this->post_systemone = [this](const fusion_server_http_req & req) {
        auto res = fusion_server_create_response();
        const auto & fusion_server_decision = ctx_server.fusion_server_decision;
        if (fusion_server_decision.type == FUSION_COMMON_DECISION_TYPE_NONE) {
            res->error(fusion_server_format_error_response("This model is not a decision model", FUSION_SERVER_ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const fusion_server_json body = fusion_server_json::parse(req.body);
        const auto questions = fusion_server_decision.fusion_server_parse_questions(body, meta->has_inp_audio);
        const size_t fusion_server_set_size = fusion_server_decision.fusion_server_set_size(questions);

        std::vector<fusion_server_raw_buffer> files;
        const fusion_server_json state = fusion_server_decision.fusion_server_prepare_state(fusion_server_decision.fusion_server_parse_state(body, files));
        if (!files.empty() && (!fusion_server_decision.fusion_server_can_use_images() || !meta->has_inp_image)) {
            res->error(fusion_server_format_error_response("This server does not support image input for decisions. For a model that supports it, start it with `--mmproj`", FUSION_SERVER_ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // one task per variant of each question, or one task for all the questions, or per packed set
        const bool is_packed = fusion_server_decision.fusion_server_is_joint() || fusion_server_set_size > 0;
        auto & rd = res->rd;
        {
            std::vector<fusion_server_task> tasks;
            if (fusion_server_decision.fusion_server_is_joint()) {
                fusion_server_task task = fusion_server_task(FUSION_SERVER_TASK_TYPE_DECISION);
                task.id = rd.fusion_server_get_new_id();
                fusion_server_decision.fusion_server_fill_task_joint(state, questions, files, ctx_server.mctx, ctx_server.init_opt, task);
                tasks.push_back(std::move(task));
            } else if (fusion_server_set_size > 0) {
                for (size_t i = 0; i < questions.size(); i += fusion_server_set_size) {
                    const std::vector<fusion_server_decision_question> set(questions.begin() + i, questions.begin() + std::min(questions.size(), i + fusion_server_set_size));
                    fusion_server_task task = fusion_server_task(FUSION_SERVER_TASK_TYPE_DECISION);
                    task.id = rd.fusion_server_get_new_id();
                    fusion_server_decision.fusion_server_fill_task_set(state, set, files, ctx_server.mctx, ctx_server.init_opt, task);
                    tasks.push_back(std::move(task));
                }
            } else {
                for (const auto & question : questions) {
                    for (size_t variant = 0; variant < fusion_server_decision.fusion_server_n_variants(question); variant++) {
                        fusion_server_task task = fusion_server_task(FUSION_SERVER_TASK_TYPE_DECISION);
                        task.id = rd.fusion_server_get_new_id();
                        fusion_server_decision.fusion_server_fill_task(state, questions, question, variant, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                }
            }
            if (fusion_server_decision.fusion_server_can_share_prompt()) {
                tasks = fusion_server_decision_group_tasks(std::move(tasks), params.n_parallel);
            }
            rd.post_tasks(std::move(tasks));
        }

        auto all_results = rd.fusion_server_wait_for_all(req.fusion_server_should_stop);

        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->fusion_server_to_json());
            return res;
        }

        fusion_server_json answers = fusion_server_json::object();
        int32_t n_tokens = 0;
        size_t i_result = 0;
        size_t i_score  = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> scores;
            if (is_packed) {
                auto * result = dynamic_cast<fusion_server_task_result_decision *>(all_results.results[i_result].get());
                FUSION_TENSOR_ASSERT(result != nullptr && i_score + question.options.size() <= result->scores.size());
                scores.emplace_back(result->scores.begin() + i_score, result->scores.begin() + i_score + question.options.size());
                if (i_score == 0) {
                    n_tokens += result->n_tokens;
                }
                i_score += question.options.size();
                if (i_score == result->scores.size()) {
                    i_result++;
                    i_score = 0;
                }
            }
            for (size_t variant = 0; !is_packed && variant < fusion_server_decision.fusion_server_n_variants(question); variant++) {
                auto * result = dynamic_cast<fusion_server_task_result_decision *>(all_results.results[i_result++].get());
                FUSION_TENSOR_ASSERT(result != nullptr);
                scores.push_back(result->scores);
                n_tokens += result->n_tokens;
            }
            answers[question.id] = fusion_server_decision.fusion_server_format_answer(question, scores, !files.empty());
        }

        res->ok(fusion_server_json{
            {"model",   meta->model_name},
            {"answers", answers},
            {"usage",   {
                {"input_tokens",  n_tokens},
                {"output_tokens", 0},
            }},
        });
        return res;
    };

    this->get_lora_adapters = [this](const fusion_server_http_req & req) {
        auto res = fusion_server_create_response();

        auto & rd = res->rd;
        {
            fusion_server_task task(FUSION_SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.fusion_server_get_new_id();
            rd.fusion_server_post_task(std::move(task));
        }

        // get the result
        auto result = rd.fusion_server_next(req.fusion_server_should_stop);
        if (!result) {
            // connection was closed
            FUSION_TENSOR_ASSERT(req.fusion_server_should_stop());
            return res;
        }

        if (result->fusion_server_is_error()) {
            res->error(result->fusion_server_to_json());
            return res;
        }

        FUSION_TENSOR_ASSERT(dynamic_cast<fusion_server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->fusion_server_to_json());
        return res;
    };

    this->post_lora_adapters = [this](const fusion_server_http_req & req) {
        auto res = fusion_server_create_response();
        const fusion_server_json body = fusion_server_json::parse(req.body);
        if (!body.is_array()) {
            res->error(fusion_server_format_error_response("Request body must be an array", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            fusion_server_task task(FUSION_SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.fusion_server_get_new_id();
            task.set_lora = fusion_server_parse_lora_request(body);
            rd.fusion_server_post_task(std::move(task));
        }

        // get the result
        auto result = rd.fusion_server_next(req.fusion_server_should_stop);
        if (!result) {
            // connection was closed
            FUSION_TENSOR_ASSERT(req.fusion_server_should_stop());
            return res;
        }

        if (result->fusion_server_is_error()) {
            res->error(result->fusion_server_to_json());
            return res;
        }

        FUSION_TENSOR_ASSERT(dynamic_cast<fusion_server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->fusion_server_to_json());
        return res;
    };
}

std::unique_ptr<fusion_server_res_generator> fusion_server_routes::fusion_server_handle_slots_save(const fusion_server_http_req & req, int id_slot) {
    auto res = fusion_server_create_response();
    const fusion_server_json request_data = fusion_server_json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(fusion_server_format_error_response("Invalid filename", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        fusion_server_task task(FUSION_SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.fusion_server_get_new_id();
        task.fusion_server_slot_action.id_slot  = id_slot;
        task.fusion_server_slot_action.filename = filename;
        task.fusion_server_slot_action.filepath = filepath;
        rd.fusion_server_post_task(std::move(task));
    }

    auto result = rd.fusion_server_next(req.fusion_server_should_stop);
    if (!result) {
        // connection was closed
        FUSION_TENSOR_ASSERT(req.fusion_server_should_stop());
        return res;
    }

    if (result->fusion_server_is_error()) {
        res->error(result->fusion_server_to_json());
        return res;
    }

    res->ok(result->fusion_server_to_json());
    return res;
}

std::unique_ptr<fusion_server_res_generator> fusion_server_routes::fusion_server_handle_slots_restore(const fusion_server_http_req & req, int id_slot) {
    auto res = fusion_server_create_response();
    const fusion_server_json request_data = fusion_server_json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(fusion_server_format_error_response("Invalid filename", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        fusion_server_task task(FUSION_SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.fusion_server_get_new_id();
        task.fusion_server_slot_action.id_slot  = id_slot;
        task.fusion_server_slot_action.filename = filename;
        task.fusion_server_slot_action.filepath = filepath;
        rd.fusion_server_post_task(std::move(task));
    }

    auto result = rd.fusion_server_next(req.fusion_server_should_stop);
    if (!result) {
        // connection was closed
        FUSION_TENSOR_ASSERT(req.fusion_server_should_stop());
        return res;
    }

    if (result->fusion_server_is_error()) {
        res->error(result->fusion_server_to_json());
        return res;
    }

    FUSION_TENSOR_ASSERT(dynamic_cast<fusion_server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->fusion_server_to_json());
    return res;
}

std::unique_ptr<fusion_server_res_generator> fusion_server_routes::fusion_server_handle_slots_erase(const fusion_server_http_req & req, int id_slot) {
    auto res = fusion_server_create_response();
    auto & rd = res->rd;
    {
        fusion_server_task task(FUSION_SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.fusion_server_get_new_id();
        task.fusion_server_slot_action.id_slot = id_slot;
        rd.fusion_server_post_task(std::move(task));
    }

    auto result = rd.fusion_server_next(req.fusion_server_should_stop);
    if (!result) {
        // connection was closed
        FUSION_TENSOR_ASSERT(req.fusion_server_should_stop());
        return res;
    }

    if (result->fusion_server_is_error()) {
        res->error(result->fusion_server_to_json());
        return res;
    }

    FUSION_TENSOR_ASSERT(dynamic_cast<fusion_server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->fusion_server_to_json());
    return res;
}

std::unique_ptr<fusion_server_res_generator> fusion_server_routes::fusion_server_handle_embeddings_impl(const fusion_server_http_req & req, fusion_server_task_response_type res_type) {
    auto res = fusion_server_create_response();
    if (!params.embedding) {
        res->error(fusion_server_format_error_response("This server does not support embeddings. Start it with `--embeddings`", FUSION_SERVER_ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != FUSION_SERVER_TASK_RESPONSE_TYPE_NONE && meta->pooling_type == FUSION_MODEL_POOLING_TYPE_NONE) {
        res->error(fusion_server_format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const fusion_server_json body = fusion_server_json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    fusion_server_json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = FUSION_SERVER_TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(fusion_server_format_error_response("\"input\" or \"content\" must be provided", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(fusion_server_format_error_response("The format to return the embeddings in. Can be either float or base64", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    // same shapes as tokenize_input_prompts(), plus OAI content: { "content": [ { "type": "text"|"image_url"|"input_audio"|"input_video", ... } ] }
    auto tokenize_entry = [&](const fusion_server_json & p) {
        if (p.is_object() && p.contains("content")) {
            return fusion_server_tokenize_oai_content_array(ctx_server.vocab, ctx_server.mctx, meta->chat_params, p.at("content"), true, true, ctx_server.init_opt);
        }
        return fusion_server_tokenize_input_subprompt(ctx_server.vocab, ctx_server.mctx, p, true, true, ctx_server.init_opt);
    };

    // dispatch to the appropriate tokenizer based on the shape of the input
    std::vector<fusion_server_tokens> tokenized_prompts;
    if (prompt.is_array() && !fusion_server_json_is_array_and_contains_numbers(prompt)) {
        for (const auto & p : prompt) {
            tokenized_prompts.push_back(tokenize_entry(p));
        }
    } else {
        tokenized_prompts.push_back(tokenize_entry(prompt));
    }
    if (tokenized_prompts.empty()) {
        res->error(fusion_server_format_error_response("\"input\" must not be empty", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(fusion_server_format_error_response("Input content cannot be empty", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize").get<int>();
        if (meta->pooling_type == FUSION_MODEL_POOLING_TYPE_NONE) {
            FUSION_SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // create and queue the task
    fusion_server_json responses = fusion_server_json::array();
    auto & rd = res->rd;
    {
        std::vector<fusion_server_task> tasks;
        for (size_t i = 0; i < tokenized_prompts.size(); i++) {
            fusion_server_task task = fusion_server_task(FUSION_SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.fusion_server_get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;

            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.fusion_server_wait_for_all(req.fusion_server_should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->fusion_server_to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            FUSION_TENSOR_ASSERT(dynamic_cast<fusion_server_task_result_embd*>(res.get()) != nullptr);
            responses.push_back(res->fusion_server_to_json());
        }
    }

    // write JSON response
    fusion_server_json root = res_type == FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_EMBD
        ? fusion_server_format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : fusion_server_json(responses);
    res->ok(root);
    return res;
}

std::unique_ptr<fusion_server_res_generator> fusion_server_routes::fusion_server_handle_rerank_impl(const fusion_server_http_req & req) {
    auto res = fusion_server_create_response();
    if (!params.embedding || params.pooling_type != FUSION_MODEL_POOLING_TYPE_RANK) {
        res->error(fusion_server_format_error_response("This server does not support reranking. Start it with `--reranking`", FUSION_SERVER_ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const fusion_server_json body = fusion_server_json::parse(req.body);

    // if true, use TEI API format, otherwise use Jina API format
    // Jina: https://jina.ai/reranker/
    // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
    bool is_tei_format = body.contains("texts");

    // expand one rerank input item: plain string or {"text": str|[str], "image": url|data-uri|raw-base64|[urls]}
    auto parse_item = [&](const fusion_server_json & item, std::string & out_text, std::vector<fusion_server_raw_buffer> & out_files) {
        if (item.is_string()) {
            out_text = item.get<std::string>();
            return;
        }
        if (!item.is_object()) {
            throw std::invalid_argument("rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}");
        }
        if (item.contains("video") || item.contains("fps") || item.contains("max_frames")) {
            throw std::invalid_argument("video/fps/max_frames are not supported for rerank input");
        }
        fusion_server_json text = item.value("text", fusion_server_json());
        if (text.is_string()) {
            out_text += text.get<std::string>();
        } else if (text.is_array()) {
            for (const auto & t : text) {
                if (!t.is_string()) {
                    throw std::invalid_argument("\"text\" array elements must be strings");
                }
                out_text += t.get<std::string>();
            }
        } else if (!text.is_null()) {
            throw std::invalid_argument("\"text\" must be a string or an array of strings");
        }
        fusion_server_json image = item.value("image", fusion_server_json());
        auto add_image = [&](const std::string & url) {
            // marker is appended by format_prompt_rerank, one per decoded file
            try {
                fusion_server_handle_media(out_files, url, params.media_path, params.media_allow_private_urls);
            } catch (const std::runtime_error & e) {
                throw std::invalid_argument(e.what());
            }
        };
        if (image.is_string()) {
            add_image(image.get<std::string>());
        } else if (image.is_array()) {
            for (const auto & u : image) {
                if (!u.is_string()) {
                    throw std::invalid_argument("\"image\" array elements must be strings");
                }
                add_image(u.get<std::string>());
            }
        } else if (!image.is_null()) {
            throw std::invalid_argument("\"image\" must be a string or an array of strings");
        }
    };

    // Parse query
    std::string query_str;
    std::vector<fusion_server_raw_buffer> query_files;
    if (body.count("query") == 1) {
        try {
            parse_item(body.at("query"), query_str, query_files);
        } catch (const std::invalid_argument & e) {
            res->error(fusion_server_format_error_response(e.what(), FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    } else {
        res->error(fusion_server_format_error_response("\"query\" must be provided", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Resolve Jina/TEI format ambiguity
    fusion_server_json documents_json = fusion_server_json_value(body, "documents",
        fusion_server_json_value(body, "texts", fusion_server_json::array()));
    if (!documents_json.is_array() || documents_json.empty()) {
        res->error(fusion_server_format_error_response("\"documents\" must be a non-empty array of strings or objects", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Parse documents
    std::vector<std::string>          documents(documents_json.size());
    std::vector<std::vector<fusion_server_raw_buffer>> document_files(documents_json.size());
    for (size_t i = 0; i < documents_json.size(); i++) {
        try {
            parse_item(documents_json[i], documents[i], document_files[i]);
        } catch (const std::invalid_argument & e) {
            res->error(fusion_server_format_error_response(e.what(), FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int top_n = fusion_server_json_value(body, "top_n", (int)documents.size());
    if (top_n < 0) {
        res->error(fusion_server_format_error_response("\"top_n\" must be >= 0", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // create and queue the task
    fusion_server_json responses = fusion_server_json::array();
    auto & rd = res->rd;
    {
        std::vector<fusion_server_task> tasks;
        tasks.reserve(documents.size());
        for (size_t i = 0; i < documents.size(); i++) {
            auto tmp = fusion_server_format_prompt_rerank(ctx_server.model_tgt, ctx_server.vocab, ctx_server.mctx, query_str, documents[i], query_files, document_files[i], ctx_server.init_opt);
            fusion_server_task task = fusion_server_task(FUSION_SERVER_TASK_TYPE_RERANK);
            task.id     = rd.fusion_server_get_new_id();
            task.tokens = std::move(tmp);
            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.fusion_server_wait_for_all(req.fusion_server_should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->fusion_server_to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            FUSION_TENSOR_ASSERT(dynamic_cast<fusion_server_task_result_rerank*>(res.get()) != nullptr);
            responses.push_back(res->fusion_server_to_json());
        }
    }

    // write JSON response
    fusion_server_json root = fusion_server_format_response_rerank(
        body,
        meta->model_name,
        responses,
        is_tei_format,
        documents,
        top_n);

    res->ok(root);
    return res;
}

std::unique_ptr<fusion_server_res_generator> fusion_server_routes::fusion_server_handle_tts_impl(const fusion_server_http_req & req, fusion_server_json body) {
    auto res = fusion_server_create_response();
    res->fusion_server_set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_tts()) {
        res->error(fusion_server_format_error_response("this server does not support audio generation", FUSION_SERVER_ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const auto info = fusion_mtmd_gen_audio_get_info(ctx_server.mctx);

    std::string prompt = fusion_server_json_value(body, "input", fusion_server_json_value(body, "prompt", std::string()));
    if (prompt.empty()) {
        res->error(fusion_server_format_error_response("\"input\" must be a non-empty string", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const std::string response_format = fusion_server_json_value(body, "response_format", std::string("wav"));
    const bool pcm16 = response_format == "pcm16";

    fusion_server_task task(FUSION_SERVER_TASK_TYPE_TTS);
    fusion_server_schema::fusion_server_eval_tts_schema(params, task, body);
    const bool stream = task.params.stream;
    // a model with a "tts" chat template (e.g. LFM3-Audio) speaks the prompt rendered from it
    const std::string lang       = fusion_server_json_value(body, "lang", params.tts_lang);
    // speaker_ref in the request overrides the default voice
    const bool has_speaker_ref   = req.files.count("speaker_ref") > 0 || !fusion_server_json_value(body, "speaker_ref_b64", std::string()).empty();
    const std::string voice      = fusion_server_json_value(body, "voice", has_speaker_ref ? std::string() : params.tts_voice);
    // raw_prompt: the input goes to the model as is (e.g. phonemes), the "tts" chat template is skipped
    const bool raw_prompt        = fusion_server_json_value(body, "raw_prompt", false);
    const auto g2p = [this](const std::string & word) {
        char buf[512];
        return fusion_mtmd_gen_audio_g2p(ctx_server.mctx, word.c_str(), buf, sizeof(buf)) > 0 ? std::string(buf) : std::string();
    };
    const std::string tts_prompt = raw_prompt ? std::string() : fusion_common_chat_get_tts_prompt(meta->chat_params.tmpls.get(), prompt, lang, voice, g2p);
    // a model with predefined voices only speaks with one of them
    fusion_mtmd::bitmap_ptr voice_ref;
    if (!voice.empty() && info.n_voices > 0) {
        voice_ref.reset(fusion_mtmd_gen_audio_get_voice(ctx_server.mctx, voice.c_str()));
        if (!voice_ref) {
            res->error(fusion_server_format_error_response("unknown voice \"" + voice + "\", see \"voices\" in GET /props", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }
    task.tts_inp.set_prompt(tts_prompt.empty() ? prompt : tts_prompt);
    task.tts_inp.set_lang(lang);
    task.tts_inp.set_speaker_ref_text(fusion_server_json_value(body, "speaker_ref_text", std::string()));
    task.tts_inp.data.stream    = stream;
    task.tts_inp.data.out_type  = response_format == "pcm" || pcm16
        ? FUSION_MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM
        : FUSION_MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    // note: -1 is clamped to 0 by the sampler, it will disable the penalty
    task.params.sampling.penalty_last_n = task.params.n_predict > 0 ? task.params.n_predict : 512;
    task.params.sampling.seed = task.tts_inp.data.seed; // same seed for the codec/vocoder RNG
    if (task.tts_inp.data.top_k > 0) {
        task.params.sampling.top_k = task.tts_inp.data.top_k;
    }
    if (task.tts_inp.data.top_p > 0) {
        task.params.sampling.top_p = task.tts_inp.data.top_p;
    }
    if (task.tts_inp.data.temp >= 0) {
        task.params.sampling.temp = task.tts_inp.data.temp;
    }

    // speaker reference: either an uploaded form file ("speaker_ref") or a base64 JSON field ("speaker_ref_b64")
    const unsigned char * speaker_ref_data = nullptr;
    size_t speaker_ref_len  = 0;
    std::string speaker_ref_b64_decoded;

    auto speaker_ref_file = req.files.find("speaker_ref");
    if (speaker_ref_file != req.files.end()) {
        speaker_ref_data = speaker_ref_file->second.data.data();
        speaker_ref_len  = speaker_ref_file->second.data.size();
    } else {
        std::string speaker_ref_b64 = fusion_server_json_value(body, "speaker_ref_b64", std::string());
        if (!speaker_ref_b64.empty()) {
            try {
                speaker_ref_b64_decoded = base64::decode(speaker_ref_b64);
            } catch (const std::exception &) {
                res->error(fusion_server_format_error_response("\"speaker_ref_b64\" is not valid base64", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            speaker_ref_data = (const unsigned char *) speaker_ref_b64_decoded.data();
            speaker_ref_len  = speaker_ref_b64_decoded.size();
        }
    }

    if (speaker_ref_len > 0) {
        if (voice_ref) {
            res->error(fusion_server_format_error_response("\"voice\" and \"speaker_ref\" cannot be used together", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!fusion_mtmd_support_audio(ctx_server.mctx)) {
            res->error(fusion_server_format_error_response("this model has no voice encoder, \"speaker_ref\" cannot be used", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto wrapper = fusion_mtmd_helper_bitmap_init_from_buf(ctx_server.mctx, speaker_ref_data, speaker_ref_len, false, ctx_server.init_opt);
        if (!wrapper.bitmap) {
            res->error(fusion_server_format_error_response("failed to decode \"speaker_ref\"", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        task.tts_inp.set_speaker_ref(fusion_mtmd::bitmap_ptr(wrapper.bitmap));
    } else if (voice_ref) {
        task.tts_inp.set_speaker_ref(std::move(voice_ref));
    } else if (info.n_voices > 0) {
        // without a voice prompt the model produces near silence: the first voice is the default
        const char * first = fusion_mtmd_gen_audio_voice_name(ctx_server.mctx, 0);
        FUSION_SRV_WRN("no voice given, speaking with \"%s\"\n", first);
        task.tts_inp.set_speaker_ref(fusion_mtmd::bitmap_ptr(fusion_mtmd_gen_audio_get_voice(ctx_server.mctx, first)));
    } else {
        FUSION_SRV_WRN("%s", "no speaker reference provided, the model may behave randomly\n");
    }

    auto & rd = res->rd;
    task.id = rd.fusion_server_get_new_id();
    rd.fusion_server_post_task(std::move(task));

    // raw LE samples, channels interleaved; audio/L16 would imply 16-bit big-endian (RFC 2586)
    const std::string pcm_type = "audio/pcm;rate=" + std::to_string(info.sample_rate) +
        (info.n_channels > 1 ? ";channels=" + std::to_string(info.n_channels) : "");
    const std::string content_type = pcm16 ? pcm_type + ";encoding=signed-int;bits=16"
        : response_format == "pcm" ? pcm_type + ";encoding=float;bits=32"
        : "audio/wav";

    // the pipeline outputs float32 samples
    auto take_audio = [pcm16](fusion_server_task_result_tts * tts_res) {
        const std::string & audio = tts_res->audio;
        return pcm16 ? fusion_server_pcm_f32_to_s16((const float *) audio.data(), audio.size() / sizeof(float)) : std::move(tts_res->audio);
    };

    if (!stream) {
        auto result = rd.fusion_server_next(req.fusion_server_should_stop);
        if (!result) {
            FUSION_TENSOR_ASSERT(req.fusion_server_should_stop());
            return res; // connection is closed
        }
        if (result->fusion_server_is_error()) {
            res->error(result->fusion_server_to_json());
            return res;
        }
        auto * tts_res = dynamic_cast<fusion_server_task_result_tts *>(result.get());
        FUSION_TENSOR_ASSERT(tts_res != nullptr);
        res->status       = 200;
        res->content_type = content_type;
        res->data         = take_audio(tts_res);
        return res;
    } else {
        auto first_result = rd.fusion_server_next(req.fusion_server_should_stop);
        if (!first_result) {
            FUSION_TENSOR_ASSERT(req.fusion_server_should_stop());
            return res; // connection is closed
        }
        if (first_result->fusion_server_is_error()) {
            res->error(first_result->fusion_server_to_json());
            return res;
        }
        auto * first_tts_res = dynamic_cast<fusion_server_task_result_tts *>(first_result.get());
        FUSION_TENSOR_ASSERT(first_tts_res != nullptr);

        res->status       = 200;
        res->content_type = content_type;
        res->data          = take_audio(first_tts_res);
        bool fusion_server_is_done       = first_tts_res->final;

        res->fusion_server_set_next([res_this = res.get(), fusion_server_is_done, take_audio](std::string & output) mutable -> bool {
            // flush buffered audio before is_done - the first result can already be final
            if (!res_this->data.empty()) {
                output = std::move(res_this->data);
                res_this->data.clear();
                return true;
            }
            if (fusion_server_is_done) {
                return false;
            }
            if (res_this->fusion_server_should_stop()) {
                return false;
            }

            fusion_server_response_reader & rd = res_this->rd;
            if (!rd.fusion_server_has_next()) {
                return false;
            }
            auto result = rd.fusion_server_next([&res_this]() { return res_this->fusion_server_should_stop(); });
            if (!result || result->fusion_server_is_error()) {
                return false;
            }
            auto * tts_res = dynamic_cast<fusion_server_task_result_tts *>(result.get());
            FUSION_TENSOR_ASSERT(tts_res != nullptr);
            output  = take_audio(tts_res);
            fusion_server_is_done = tts_res->final;
            return true;
        });
    }

    return res;
}

std::unique_ptr<fusion_server_res_generator> fusion_server_routes::fusion_server_handle_count_tokens(const fusion_server_http_req & req, fusion_server_task_response_type res_type) {
    auto res = fusion_server_create_response();
    std::vector<fusion_server_raw_buffer> files;
    fusion_server_json body = fusion_server_json::parse(req.body);
    bool is_oai = false;

    switch (res_type) {
        case FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_CHAT:
            {
                is_oai = true;
            } break;
        case FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_RESP:
            {
                is_oai = true;
                body = fusion_server_chat_convert_responses_to_chatcmpl(body);
            } break;
        case FUSION_SERVER_TASK_RESPONSE_TYPE_ANTHROPIC:
            {
                body = fusion_server_chat_convert_anthropic_to_oai(body);
            } break;
        default:
            res->error(fusion_server_format_error_response("invalid res_type", FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST));
            return res;
    }

    fusion_common_chat_session session;
    fusion_server_json body_parsed = fusion_server_oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
    fusion_server_json prompt = body_parsed.at("prompt");
    // SRV_DBG("prompt = %s\n", prompt.dump().c_str());

    const size_t n_tokens = fusion_server_count_chat_tokens(
        ctx_server.mctx, ctx_server.vocab, session, prompt, files, ctx_server.init_opt);

    fusion_server_json response = {{"input_tokens", static_cast<int64_t>(n_tokens)}};
    if (is_oai) {
        response["object"] = "response.input_tokens";
    }
    res->ok(response);
    return res;
}

void fusion_server_routes::fusion_server_update_cached_responses(bool fusion_server_is_sleeping) {
    // caller is task_queue, so ctx_server can be accessed without holding locks
    std::unique_lock<std::mutex> lock(mutex_cache);

    if (fusion_server_is_sleeping) {
        cached_models  = fusion_server_get_res_models(*meta);
        cached_props   = fusion_server_get_res_props(*meta, params, true);
        cached_props["kv_paging"] = fusion_server_kv_paging_json(ctx_server.kv_paging_stats());
        cached_metrics = ctx_server.get_metrics();

        should_reset_buckets = false;

        FUSION_SRV_DBG("%s\n", "cached responses updated");

    } else if (should_reset_buckets) {
        // a scrape during sleep already reported these buckets
        ctx_server.reset_metrics_bucket();

        should_reset_buckets = false;
    }
}
