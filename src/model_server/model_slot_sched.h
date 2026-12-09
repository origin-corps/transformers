// Adapted from the pinned upstream model-server sources (tools/server/server-slot-sched.h @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#pragma once

#include "model_common.h"
#include "model_task.h"

#include <list>
#include <memory>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct fusion_server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    fusion_model_pos fusion_server_pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const fusion_common_prompt_checkpoint> ckpt;
};

struct fusion_server_prompt {
    fusion_server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const fusion_common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back;
    // slot files store it in the SLOR appendix (save/load_slot_lora)
    std::vector<fusion_common_adapter_lora_info> fusion_server_lora;

    void clear() {
        tokens.clear();
        checkpoints.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    fusion_server_prompt clone() const {
        return fusion_server_prompt {
            tokens.clone(),
            checkpoints,
            fusion_server_lora,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    fusion_server_prompt_reuse fusion_server_get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, fusion_model_pos pos_min) const;
};

struct fusion_server_prompt_data {
    fusion_common_state_data main;
    fusion_common_state_data drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct fusion_server_prompt_cache_state {
    fusion_server_prompt prompt;
    fusion_server_prompt_data data;

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }
};

struct fusion_server_prompt_cache {
    fusion_server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    std::list<fusion_server_prompt_cache_state> states;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    size_t size() const;

    size_t n_tokens() const;

    fusion_server_prompt_cache_state * fusion_server_alloc(const fusion_server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<fusion_server_prompt_cache_state>::const_iterator fusion_server_find_better(const fusion_server_prompt & prompt, const fusion_server_tokens & tokens_new, const std::vector<fusion_common_adapter_lora_info> & lora_new, int & lcp) const;

    bool fusion_server_has_better(const fusion_server_prompt & prompt, const fusion_server_tokens & tokens_new, const std::vector<fusion_common_adapter_lora_info> & lora_new) const;

    // restore the result of find_better into the slot `id_slot`
    bool load(fusion_server_prompt & prompt, const fusion_server_tokens & tokens_new, const std::vector<fusion_common_adapter_lora_info> & lora_new, fusion_model_context * ctx_tgt, fusion_model_context * ctx_dft, int32_t id_slot);

    void update();
};

// Export every cached prompt state to `path` in safetensors format.
// Fidelity: per-state prompt tokens (I32), main/draft state bytes (U8),
// checkpoint payloads (U8) + checkpoint scalars (I64 [4]: n_tokens, id_task,
// pos_min, pos_max), LoRA scales (F32) + per-state metadata (__metadata__,
// JSON-in-string: lora config, has_mtmd). Media chunks referenced by tokens
// are not serialized (token placeholders are preserved); an honest note:
// `fusion_server_prompt::checkpoints` payloads are exported verbatim but
// runtime reload into a live model requires the owning runtime.
// Returns false + `error` on write failure. Never partial-claims success.
bool fusion_server_prompt_cache_export_safetensors(const fusion_server_prompt_cache & cache, const std::string & path, std::string & error);

// Import a prompt cache written by the export above. Reconstructs tokens
// (media placeholders preserved; media chunks themselves were never
// serialized), main/draft state bytes, checkpoints, LoRA config and
// has_mtmd. On any format/bounds error returns false with `error` and
// leaves `out_states` unchanged. Restoring state bytes into a live
// runtime is the caller's job via fusion_model_state_seq_set_data_ext
// (GGUF contexts support it; checkpoint load_tgt/load_dft are
// implemented over the same FSQ1 blobs in model_shim_common.cpp).
bool fusion_server_prompt_cache_import_safetensors(const std::string & path, std::vector<fusion_server_prompt_cache_state> & out_states, std::string & error);

// what the scheduler needs to know about a slot
struct fusion_server_slot_info {
    int id = -1;
    const fusion_server_task * task = nullptr; // only for logging

    bool is_processing = false;
    int64_t t_last_used = -1;

    const fusion_server_prompt * prompt = nullptr;
};

struct fusion_server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// decides only, the caller applies the plan
struct fusion_server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> fusion_server_get_free_slots(const std::vector<fusion_server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    fusion_server_slot_plan fusion_server_select(const std::vector<fusion_server_slot_info> & slots, const fusion_server_task & task, const std::vector<fusion_common_adapter_lora_info> & fusion_server_lora, const fusion_server_prompt_cache * prompt_cache) const;
};
