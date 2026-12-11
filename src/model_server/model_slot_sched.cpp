// Adapted from the pinned upstream model-server sources (tools/server/server-slot-sched.cpp @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#include "model_slot_sched.h"

#include "model_shim_common.h"
#include "model_shim_json.h"
#include "model_shim_runtime.h"
#include "model_shim_log.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

//
// server_prompt
//

fusion_server_prompt_reuse fusion_server_prompt::fusion_server_get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, fusion_model_pos pos_min) const {
    fusion_server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.fusion_server_pos_next = tokens.fusion_server_pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const fusion_model_pos pos_eval = res.fusion_server_pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            FUSION_SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.fusion_server_pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.fusion_server_pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.fusion_server_pos_next = std::min(res.fusion_server_pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.fusion_server_size_up_to_pos(res.fusion_server_pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

//
// server_prompt_cache
//

size_t fusion_server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t fusion_server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

fusion_server_prompt_cache_state * fusion_server_prompt_cache::fusion_server_alloc(const fusion_server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.fusion_server_get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() && fusion_server_are_lora_equal(it->prompt.fusion_server_lora, prompt.fusion_server_lora)) {
            FUSION_SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size += ckpt->size();
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new > limit_size) {
        FUSION_SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.fusion_server_get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && fusion_server_are_lora_equal(it->prompt.fusion_server_lora, prompt.fusion_server_lora)) {
            FUSION_SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (!states.empty() && size() + state_size_new > limit_size) {
            FUSION_SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                    states.front().size() / (1024.0 * 1024.0));

            states.pop_front();
        }
    }

    fusion_common_state_data state_data_tgt;
    fusion_common_state_data state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        FUSION_SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        FUSION_SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ {
            /*.tokens      =*/ prompt.tokens.clone(),
            /*.checkpoints =*/ prompt.checkpoints,
            /*.lora        =*/ prompt.fusion_server_lora,
        },
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
    });

    return &states.back();
}

std::list<fusion_server_prompt_cache_state>::const_iterator fusion_server_prompt_cache::fusion_server_find_better(const fusion_server_prompt & prompt, const fusion_server_tokens & tokens_new, const std::vector<fusion_common_adapter_lora_info> & lora_new, int & lcp) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || fusion_server_lora_should_clear_cache(prompt.fusion_server_lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.fusion_server_get_common_prefix(tokens_new);

    float f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size(); // empty slot: any cache entry wins
    float f_sim_best  = float(lcp) / tokens_new.size();

    FUSION_SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (fusion_server_lora_should_clear_cache(it->prompt.fusion_server_lora, lora_new)) {
            FUSION_SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        const int lcp_cur = it->prompt.tokens.fusion_server_get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        FUSION_SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    if (it_best != states.cend()) {
        FUSION_SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return it_best;
}

bool fusion_server_prompt_cache::fusion_server_has_better(const fusion_server_prompt & prompt, const fusion_server_tokens & tokens_new, const std::vector<fusion_common_adapter_lora_info> & lora_new) const {
    int lcp = 0;

    return fusion_server_find_better(prompt, tokens_new, lora_new, lcp) != states.cend();
}

bool fusion_server_prompt_cache::load(fusion_server_prompt & prompt, const fusion_server_tokens & tokens_new, const std::vector<fusion_common_adapter_lora_info> & lora_new, fusion_model_context * ctx_tgt, fusion_model_context * ctx_dft, int32_t id_slot) {
    int lcp_best = 0;

    const auto it_found = fusion_server_find_better(prompt, tokens_new, lora_new, lcp_best);

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found, it_found);

    if (it_best != states.end()) {
        const int64_t t_start = fusion_tensor_time_us();

        {
            const auto & data = it_best->data.main;

            const size_t size = data.size();
            const size_t n = fusion_model_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                FUSION_SRV_ERR("failed to restore state with size %zu\n", size);

                return false;
            }
        }

        {
            const auto & data = it_best->data.drft;

            if (!data.empty()) {
                FUSION_TENSOR_ASSERT(ctx_dft);

                const size_t size = data.size();
                const size_t n = fusion_model_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    FUSION_SRV_WRN("failed to restore state with size %zu\n", size);

                    return false;
                }
            }
        }

        FUSION_SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) it_best->prompt.tokens.size()) {
            FUSION_SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        prompt = std::move(it_best->prompt);

        states.erase(it_best);

        FUSION_SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (fusion_tensor_time_us() - t_start) / 1000.0);
    }

    return true;
}

void fusion_server_prompt_cache::update() {
    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            FUSION_SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));

            states.pop_front();
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            FUSION_SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, states.front().size() / (1024.0 * 1024.0));

            states.pop_front();
        }
    }

    FUSION_SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        FUSION_SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_slot_sched
//

static std::vector<const fusion_server_slot_info *> fusion_server_get_free_slot_infos(const std::vector<fusion_server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const fusion_server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const fusion_server_slot_info * a, const fusion_server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> fusion_server_slot_sched::fusion_server_get_free_slots(const std::vector<fusion_server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : fusion_server_get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

fusion_server_slot_plan fusion_server_slot_sched::fusion_server_select(const std::vector<fusion_server_slot_info> & slots, const fusion_server_task & task, const std::vector<fusion_common_adapter_lora_info> & fusion_server_lora, const fusion_server_prompt_cache * prompt_cache) const {
    const fusion_server_slot_info * ret = nullptr;

    bool update_cache = false;

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            FUSION_SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                FUSION_SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                FUSION_SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (fusion_server_lora_should_clear_cache(slot.prompt->fusion_server_lora, fusion_server_lora)) {
                FUSION_SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.fusion_server_get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            FUSION_SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                FUSION_SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = fusion_server_get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            FUSION_SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.fusion_server_is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->fusion_server_has_better(*ret->prompt, task.tokens, fusion_server_lora);

    return { ret->id, update_cache };
}

// ---------------------------------------------------------------------------
// safetensors export
// ---------------------------------------------------------------------------

namespace {

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char tmp[8];
                    std::snprintf(tmp, sizeof(tmp), "\\u%04x", c);
                    out += tmp;
                } else {
                    out += char(c);
                }
        }
    }
    return out;
}

struct safetensors_tensor {
    std::string name;
    std::string dtype;               // F32 | I32 | I64 | U8
    std::vector<uint64_t> shape;
    std::vector<uint8_t> bytes;      // raw little-endian payload
};

template <typename T>
void append_scalar_bytes(std::vector<uint8_t> & out, T value) {
    static_assert(std::is_trivially_copyable_v<T>);
    const size_t off = out.size();
    out.resize(off + sizeof(T));
    std::memcpy(out.data() + off, &value, sizeof(T));
}

void append_blob_bytes(std::vector<uint8_t> & out, const void * data, size_t len) {
    const size_t off = out.size();
    out.resize(off + len);
    if (len > 0 && data != nullptr) {
        std::memcpy(out.data() + off, data, len);
    }
}

std::vector<uint8_t> i32_bytes(const std::vector<int32_t> & values) {
    std::vector<uint8_t> out;
    out.reserve(values.size() * sizeof(int32_t));
    for (int32_t v : values) append_scalar_bytes(out, v);
    return out;
}

std::vector<uint8_t> i64_bytes(const std::vector<int64_t> & values) {
    std::vector<uint8_t> out;
    out.reserve(values.size() * sizeof(int64_t));
    for (int64_t v : values) append_scalar_bytes(out, v);
    return out;
}

std::vector<uint8_t> f32_bytes(const std::vector<float> & values) {
    std::vector<uint8_t> out;
    out.reserve(values.size() * sizeof(float));
    for (float v : values) append_scalar_bytes(out, v);
    return out;
}

std::string lora_json(const std::vector<fusion_common_adapter_lora_info> & loras) {
    std::string out = "[";
    bool first = true;
    for (const auto & lora : loras) {
        if (!first) out += ",";
        first = false;
        out += "{\"path\":\"" + json_escape(lora.path) + "\"";
        out += ",\"scale\":" + std::to_string(lora.scale);
        out += ",\"task_name\":\"" + json_escape(lora.task_name) + "\"";
        out += ",\"prompt_prefix\":\"" + json_escape(lora.prompt_prefix) + "\"}";
    }
    out += "]";
    return out;
}

void append_little_endian_u64(std::vector<uint8_t> & out, uint64_t value) {
    for (int i = 0; i < 8; i++) out.push_back(uint8_t((value >> (8 * i)) & 0xFF));
}

} // namespace

bool fusion_server_prompt_cache_export_safetensors(const fusion_server_prompt_cache & cache, const std::string & path, std::string & error) {
    std::vector<safetensors_tensor> tensors;
    std::vector<std::pair<std::string, std::string>> metadata; // __metadata__ string map

    metadata.emplace_back("format", "fusion-server-prompt-cache-v1");
    metadata.emplace_back("n_states", std::to_string(cache.states.size()));

    size_t state_idx = 0;
    for (const auto & state : cache.states) {
        const std::string prefix = "cache" + std::to_string(state_idx) + ".";
        const fusion_server_prompt & prompt = state.prompt;

        // --- tokens (I32); FUSION_MODEL_TOKEN_NULL placeholders preserved
        {
            const auto & toks = prompt.tokens.fusion_server_get_tokens_raw();
            safetensors_tensor t;
            t.name = prefix + "tokens";
            t.dtype = "I32";
            t.shape = { toks.size() };
            t.bytes = i32_bytes(toks);
            tensors.push_back(std::move(t));
        }

        // --- main + draft runtime state bytes (U8 verbatim); empty legal
        {
            safetensors_tensor t;
            t.name = prefix + "data_main";
            t.dtype = "U8";
            t.shape = { state.data.main.size() };
            append_blob_bytes(t.bytes, state.data.main.data(), state.data.main.size());
            tensors.push_back(std::move(t));
        }
        {
            safetensors_tensor t;
            t.name = prefix + "data_drft";
            t.dtype = "U8";
            t.shape = { state.data.drft.size() };
            append_blob_bytes(t.bytes, state.data.drft.data(), state.data.drft.size());
            tensors.push_back(std::move(t));
        }

        // --- checkpoints
        size_t ckpt_idx = 0;
        for (const auto & ckpt_ptr : prompt.checkpoints) {
            if (!ckpt_ptr) continue;
            const fusion_common_prompt_checkpoint & ckpt = *ckpt_ptr;
            const std::string cprefix = prefix + "checkpoint" + std::to_string(ckpt_idx) + ".";

            {
                safetensors_tensor t;
                t.name = cprefix + "pos"; // [n_tokens, id_task, pos_min, pos_max]
                t.dtype = "I64";
                t.shape = { 4 };
                t.bytes = i64_bytes({ ckpt.n_tokens, int64_t(ckpt.id_task), int64_t(ckpt.pos_min), int64_t(ckpt.pos_max) });
                tensors.push_back(std::move(t));
            }
            {
                safetensors_tensor t; t.name = cprefix + "data_tgt"; t.dtype = "U8"; t.shape = { ckpt.data_tgt.size() };
                append_blob_bytes(t.bytes, ckpt.data_tgt.data(), ckpt.data_tgt.size()); tensors.push_back(std::move(t));
            }
            {
                safetensors_tensor t; t.name = cprefix + "data_dft"; t.dtype = "U8"; t.shape = { ckpt.data_dft.size() };
                append_blob_bytes(t.bytes, ckpt.data_dft.data(), ckpt.data_dft.size()); tensors.push_back(std::move(t));
            }
            {
                safetensors_tensor t; t.name = cprefix + "data_spec"; t.dtype = "U8"; t.shape = { ckpt.data_spec.size() };
                append_blob_bytes(t.bytes, ckpt.data_spec.data(), ckpt.data_spec.size()); tensors.push_back(std::move(t));
            }
            ckpt_idx++;
        }
        metadata.emplace_back(prefix + "n_checkpoints", std::to_string(ckpt_idx));

        // --- lora config: scales as F32 tensor; rest in __metadata__
        {
            std::vector<float> scales;
            scales.reserve(prompt.fusion_server_lora.size());
            for (const auto & lora : prompt.fusion_server_lora) scales.push_back(lora.scale);
            safetensors_tensor t;
            t.name = prefix + "lora_scales";
            t.dtype = "F32";
            t.shape = { scales.size() };
            t.bytes = f32_bytes(scales);
            tensors.push_back(std::move(t));
        }
        metadata.emplace_back(prefix + "lora", lora_json(prompt.fusion_server_lora));
        metadata.emplace_back(prefix + "has_mtmd", prompt.tokens.has_mtmd ? "true" : "false");
        metadata.emplace_back(prefix + "n_checkpoints_emitted", std::to_string(ckpt_idx));

        state_idx++;
    }

    // --- assemble JSON header
    std::string header = "{";
    bool first = true;
    {
        header += "\"__metadata__\":{";
        bool mfirst = true;
        for (const auto & kv : metadata) {
            if (!mfirst) header += ",";
            mfirst = false;
            header += "\"" + json_escape(kv.first) + "\":\"" + json_escape(kv.second) + "\"";
        }
        header += "}";
        first = false;
    }
    (void)first;

    uint64_t data_offset = 0;
    std::vector<uint8_t> payload;
    for (const auto & t : tensors) {
        if (!first) header += ",";
        first = false; // always false; comma logic starts after __metadata__
        header += "\"" + json_escape(t.name) + "\":{";
        header += "\"dtype\":\"" + t.dtype + "\",";
        header += "\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); i++) {
            if (i) header += ",";
            header += std::to_string(t.shape[i]);
        }
        header += "],";
        header += "\"data_offsets\":[" + std::to_string(data_offset) + "," + std::to_string(data_offset + t.bytes.size()) + "]}";
        append_blob_bytes(payload, t.bytes.data(), t.bytes.size());
        data_offset += t.bytes.size();
    }
    header += "}";

    // --- write file: 8-byte LE header length + header + payload
    std::vector<uint8_t> out;
    out.reserve(8 + header.size() + payload.size());
    append_little_endian_u64(out, uint64_t(header.size()));
    append_blob_bytes(out, header.data(), header.size());
    append_blob_bytes(out, payload.data(), payload.size());

    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) { error = "cannot open output file: " + path; return false; }
    const size_t written = std::fwrite(out.data(), 1, out.size(), f);
    const int close_rc = std::fclose(f);
    if (written != out.size()) { error = "short write to: " + path; return false; }
    if (close_rc != 0) { error = "close failed on: " + path; return false; }
    return true;
}

bool fusion_server_prompt_cache_import_safetensors(const std::string & path, std::vector<fusion_server_prompt_cache_state> & out_states, std::string & error) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { error = "cannot open input file: " + path; return false; }
    std::vector<uint8_t> file_bytes;
    {
        uint8_t buf[65536];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) file_bytes.insert(file_bytes.end(), buf, buf + n);
    }
    std::fclose(f);
    if (file_bytes.size() < 8) { error = "safetensors file too small: " + path; return false; }

    uint64_t header_len = 0;
    for (int i = 0; i < 8; i++) header_len |= uint64_t(file_bytes[size_t(i)]) << (8 * i);
    if (header_len == 0 || header_len > file_bytes.size() - 8) { error = "safetensors header length out of range"; return false; }

    fusion_server_json header;
    try {
        header = fusion_server_json::parse(std::string(reinterpret_cast<const char*>(file_bytes.data() + 8), size_t(header_len)));
    } catch (const std::exception & e) {
        error = std::string("safetensors header is not valid JSON: ") + e.what();
        return false;
    }
    if (!header.is_object() || !header.contains("__metadata__")) { error = "missing __metadata__"; return false; }
    const auto & meta = header["__metadata__"];
    auto meta_str = [&](const std::string & key) -> std::string {
        return (meta.contains(key) && meta[key].is_string()) ? meta[key].get<std::string>() : std::string();
    };
    if (meta_str("format") != "fusion-server-prompt-cache-v1") { error = "unsupported prompt-cache format tag"; return false; }
    size_t n_states = 0;
    try { n_states = size_t(std::stoull(meta_str("n_states"))); } catch (...) { error = "bad n_states metadata"; return false; }

    const uint8_t* payload = file_bytes.data() + 8 + header_len;
    const size_t payload_size = file_bytes.size() - 8 - size_t(header_len);

    // Generic byte-vector parameter: fusion_common_state_data uses the
    // mmap no-init allocator on __APPLE__ (model_shim_common.h), so a
    // plain std::vector<uint8_t>& parameter cannot bind it there
    // (Apple Clang error at the data_main/data_tgt call sites). Templating
    // the destination keeps both allocator flavors on every platform.
    auto read_tensor = [&](const std::string & name, const char* want_dtype, auto & bytes, std::string & dtype_out) -> bool {
        if (!header.contains(name)) { error = "missing tensor: " + name; return false; }
        const auto & t = header[name];
        dtype_out = t.value("dtype", std::string());
        if (dtype_out != want_dtype) { error = "tensor " + name + " dtype " + dtype_out + " != " + want_dtype; return false; }
        if (!t.contains("data_offsets") || !t["data_offsets"].is_array() || t["data_offsets"].size() != 2) { error = "tensor " + name + " bad data_offsets"; return false; }
        const uint64_t b = t["data_offsets"][0].get<uint64_t>();
        const uint64_t e = t["data_offsets"][1].get<uint64_t>();
        if (e < b || e > payload_size) { error = "tensor " + name + " offsets out of range"; return false; }
        bytes.assign(payload + b, payload + e);
        return true;
    };

    std::vector<fusion_server_prompt_cache_state> states;
    states.reserve(n_states);
    for (size_t idx = 0; idx < n_states; idx++) {
        const std::string prefix = "cache" + std::to_string(idx) + ".";
        fusion_server_prompt_cache_state state;
        std::string dtype;

        // tokens (I32)
        {
            std::vector<uint8_t> bytes;
            if (!read_tensor(prefix + "tokens", "I32", bytes, dtype)) return false;
            if (bytes.size() % sizeof(int32_t) != 0) { error = "tokens byte size not multiple of 4"; return false; }
            std::vector<int32_t> toks(bytes.size() / sizeof(int32_t));
            if (!toks.empty()) std::memcpy(toks.data(), bytes.data(), bytes.size());
            const bool has_mtmd = meta_str(prefix + "has_mtmd") == "true";
            state.prompt.tokens = fusion_server_tokens(toks, has_mtmd);
        }
        // state blobs (U8)
        if (!read_tensor(prefix + "data_main", "U8", state.data.main, dtype)) return false;
        if (!read_tensor(prefix + "data_drft", "U8", state.data.drft, dtype)) return false;

        // checkpoints
        for (size_t ck = 0;; ck++) {
            const std::string cprefix = prefix + "checkpoint" + std::to_string(ck) + ".";
            if (!header.contains(cprefix + "pos")) break;
            auto ckpt = std::make_shared<fusion_common_prompt_checkpoint>();
            {
                std::vector<uint8_t> bytes;
                if (!read_tensor(cprefix + "pos", "I64", bytes, dtype)) return false;
                if (bytes.size() != 4 * sizeof(int64_t)) { error = "checkpoint pos tensor must have 4 int64 values"; return false; }
                int64_t vals[4];
                std::memcpy(vals, bytes.data(), sizeof(vals));
                ckpt->n_tokens = vals[0];
                ckpt->id_task = int(vals[1]);
                ckpt->pos_min = fusion_model_pos(vals[2]);
                ckpt->pos_max = fusion_model_pos(vals[3]);
            }
            if (!read_tensor(cprefix + "data_tgt", "U8", ckpt->data_tgt, dtype)) return false;
            if (!read_tensor(cprefix + "data_dft", "U8", ckpt->data_dft, dtype)) return false;
            if (!read_tensor(cprefix + "data_spec", "U8", ckpt->data_spec, dtype)) return false;
            state.prompt.checkpoints.push_back(std::move(ckpt));
        }

        // LoRA: scales tensor authoritative; config strings from metadata
        {
            std::vector<uint8_t> bytes;
            if (!read_tensor(prefix + "lora_scales", "F32", bytes, dtype)) return false;
            if (bytes.size() % sizeof(float) != 0) { error = "lora_scales byte size not multiple of 4"; return false; }
            std::vector<float> scales(bytes.size() / sizeof(float));
            if (!scales.empty()) std::memcpy(scales.data(), bytes.data(), bytes.size());

            fusion_server_json lora_meta;
            const std::string lora_json_str = meta_str(prefix + "lora");
            try { lora_meta = lora_json_str.empty() ? fusion_server_json::array() : fusion_server_json::parse(lora_json_str); }
            catch (const std::exception & e) { error = std::string("bad lora metadata JSON: ") + e.what(); return false; }
            if (!lora_meta.is_array() || lora_meta.size() != scales.size()) { error = "lora metadata/scales count mismatch"; return false; }
            for (size_t li = 0; li < scales.size(); li++) {
                fusion_common_adapter_lora_info info;
                info.path = lora_meta[li].value("path", std::string());
                info.scale = scales[li];
                info.task_name = lora_meta[li].value("task_name", std::string());
                info.prompt_prefix = lora_meta[li].value("prompt_prefix", std::string());
                state.prompt.fusion_server_lora.push_back(std::move(info));
            }
        }

        states.push_back(std::move(state));
    }

    out_states = std::move(states);
    return true;
}
