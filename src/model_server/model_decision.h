// Adapted from the pinned upstream model-server sources (tools/server/server-decision.h @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#pragma once

#include "model_common.h"
#include "model_task.h"

#include <algorithm>
#include <map>
#include <memory>
#include <string>
#include <vector>

// typed decision models (TypeSafe /v1/systemone API)
// the model answers each question in one forward pass, no token is generated

enum fusion_server_decision_question_type {
    FUSION_SERVER_DECISION_QUESTION_CHOICE,
    FUSION_SERVER_DECISION_QUESTION_SCORE,
    FUSION_SERVER_DECISION_QUESTION_NOUL,
};

struct fusion_server_decision_option {
    std::string key;
    fusion_server_json description; // null if not provided
};

struct fusion_server_decision_question {
    std::string id;
    fusion_server_decision_question_type type;
    fusion_server_json instructions;
    std::vector<fusion_server_decision_option> options; // in the order of the model outputs
};

struct fusion_server_decision_context {
    fusion_common_decision_type type = FUSION_COMMON_DECISION_TYPE_NONE;

    // read the "<arch>.decision.*" metadata, type stays NONE if the model has none
    void init(const fusion_model * model);

    // true if the questions of a request start with the same tokens, and the model can continue from them
    bool fusion_server_can_share_prompt() const {
        switch (type) {
            case FUSION_COMMON_DECISION_TYPE_OPENJEV:
            case FUSION_COMMON_DECISION_TYPE_GRANITE_SWITCH:
            case FUSION_COMMON_DECISION_TYPE_LEV:
            case FUSION_COMMON_DECISION_TYPE_KEV:
            case FUSION_COMMON_DECISION_TYPE_NIMBLE:
            case FUSION_COMMON_DECISION_TYPE_PPLX_DECIDER:
            case FUSION_COMMON_DECISION_TYPE_VLLM_DECISION2:
            case FUSION_COMMON_DECISION_TYPE_LFM2_D1:
            case FUSION_COMMON_DECISION_TYPE_H2O_LIGHTNING:
                return true;
            default:
                return false;
        }
    }

    // true if all the questions of a request go in one prompt, see fill_task_joint()
    bool fusion_server_is_joint() const {
        return type == FUSION_COMMON_DECISION_TYPE_CLEF || type == FUSION_COMMON_DECISION_TYPE_CLEF_OMNI;
    }

    bool fusion_server_is_lfm3_d1() const {
        return type == FUSION_COMMON_DECISION_TYPE_LFM3_D1 || type == FUSION_COMMON_DECISION_TYPE_LFM3_D1_OMNI;
    }

    // true if the prompt of the model has a place for images
    bool fusion_server_can_use_images() const {
        switch (type) {
            case FUSION_COMMON_DECISION_TYPE_OPENJEV:
            case FUSION_COMMON_DECISION_TYPE_CLEF:
            case FUSION_COMMON_DECISION_TYPE_PPLX_DECIDER:
            case FUSION_COMMON_DECISION_TYPE_VLLM_D3:
            case FUSION_COMMON_DECISION_TYPE_LFM2_D1:
            case FUSION_COMMON_DECISION_TYPE_LFM2_D1_OMNI:
            case FUSION_COMMON_DECISION_TYPE_H2O_LIGHTNING:
            case FUSION_COMMON_DECISION_TYPE_MINICPM_OCR_JEV:
            case FUSION_COMMON_DECISION_TYPE_LFM3_D1:
            case FUSION_COMMON_DECISION_TYPE_LFM3_D1_OMNI:
            case FUSION_COMMON_DECISION_TYPE_CLEF_OMNI:
                return true;
            default:
                return false;
        }
    }

    // false for a decision-only model, it serves no text generation
    bool fusion_server_can_generate() const {
        const auto out = fusion_server_model_output_modalities(type, true, false);
        return std::find(out.begin(), out.end(), "text") != out.end();
    }

    // throw std::invalid_argument on bad input
    // support_audio_input: false if the server has no audio encoder, a spoken question is then rejected
    std::vector<fusion_server_decision_question> fusion_server_parse_questions(const fusion_server_json & body, bool support_audio_input) const;

    // the state as the model reads it, done once per request; returns the state for most models
    fusion_server_json fusion_server_prepare_state(const fusion_server_json & state) const;

    // returns the state without its images, they are appended to files in order
    // images come from "files" (aliases "images" and "audio") and from the image_url and input_audio parts of a state made of chat messages
    // an image can be an audio clip if the model supports it
    fusion_server_json fusion_server_parse_state(const fusion_server_json & body, std::vector<fusion_server_raw_buffer> & files) const;

    // number of prompts that are evaluated to answer this question, each one shows the options in a different order
    size_t fusion_server_n_variants(const fusion_server_decision_question & question) const;

    // set the prompt of one variant of this question, and where to read its result
    // mctx is only used if there are files
    void fusion_server_fill_task(
            const fusion_server_json & state,
            const std::vector<fusion_server_decision_question> & questions,
            const fusion_server_decision_question & question,
            size_t variant,
            const std::vector<fusion_server_raw_buffer> & files,
            fusion_mtmd_context * mctx,
            const fusion_mtmd_helper_init_opt & init_opt,
            fusion_server_task & task) const;

    // set the prompt of all the questions, the result has the scores of all their options, in order
    // mctx is only used if there are files
    void fusion_server_fill_task_joint(
            const fusion_server_json & state,
            const std::vector<fusion_server_decision_question> & questions,
            const std::vector<fusion_server_raw_buffer> & files,
            fusion_mtmd_context * mctx,
            const fusion_mtmd_helper_init_opt & init_opt,
            fusion_server_task & task) const;

    // lfm3-d1: max questions per prompt, 0 if each question has its own prompt
    size_t fusion_server_set_size(const std::vector<fusion_server_decision_question> & questions) const;

    // set the prompt of these questions packed after their state, the result has the scores of all their options
    void fusion_server_fill_task_set(
            const fusion_server_json & state,
            const std::vector<fusion_server_decision_question> & questions,
            const std::vector<fusion_server_raw_buffer> & files,
            fusion_mtmd_context * mctx,
            const fusion_mtmd_helper_init_opt & init_opt,
            fusion_server_task & task) const;

    // scores: the raw model outputs of each variant
    fusion_server_json fusion_server_format_answer(const fusion_server_decision_question & question, const std::vector<std::vector<float>> & scores, bool has_media = false) const;

private:
    const fusion_model_vocab * vocab = nullptr;
    std::shared_ptr<const fusion_common_chat_template> tmpl; // the "systemone" template

    std::map<std::string, float> temperatures; // "<type>" or "<type>.<n_options bucket>"
    std::map<size_t, std::vector<float>> score_bias; // added to the scores of a score question, by number of levels
    size_t n_options_max   = 0;
    bool   noul_true_first = false; // noul options are [true, false] instead of [false, true]
    bool   noul_criteria_order = false; // noul options are in the order of the criteria keys, if given
    bool   choice_sorted   = false; // choice options are in the order of their keys
    bool   strict_payload  = false; // state, instructions and descriptions must be text, an object or an array
    bool   canonical_legend = false; // non-string score descriptions are returned as canonical JSON text

    // OPENJEV, LEV, NIMBLE, PPLX_DECIDER, VLLM_D3, H2O_LIGHTNING
    std::vector<fusion_model_token> labels;
    std::vector<std::string> label_texts; // only if the label of an option is given to the template

    // LAYA, KEV
    fusion_model_token token_marker      = FUSION_MODEL_TOKEN_NULL;
    fusion_model_token token_sep         = FUSION_MODEL_TOKEN_NULL;
    std::string text_marker;
    size_t      max_head_tokens   = 0; // question + options
    size_t      max_option_tokens = 48;

    // H2O_LIGHTNING
    std::vector<std::string> quoted_spellings; // texts of the special tokens, quoted in the input, longest first
    std::string              quoted_first;     // the first bytes of these texts

    std::string fusion_server_render(
            const fusion_server_json & state,
            const std::vector<fusion_server_decision_question> & questions,
            const fusion_server_decision_question & question,
            size_t variant,
            size_t n_images,
            bool is_audio = false) const;
    fusion_server_json fusion_server_render_options(const fusion_server_decision_question & question, size_t variant) const;
    size_t fusion_server_n_outputs(const fusion_server_decision_question & question) const;
    // LFM2_D1: label text and tokens of each option
    void fusion_server_d1_labels(const fusion_server_decision_question & question, std::vector<std::string> & texts, std::vector<fusion_model_tokens> & groups) const;
    // H2O_LIGHTNING: the input of the template, its texts are rendered as the reference shim does
    fusion_server_json fusion_server_render_h2o(const fusion_server_json & state, const fusion_server_decision_question & question) const;
    std::string fusion_server_h2o_cut_state(const std::string & text) const;
    std::string fusion_server_h2o_quote(const std::string & text) const;
    // the texts of the tokens with these attributes, quoted_spellings and quoted_first
    void fusion_server_init_quoted_spellings(uint32_t attrs, size_t min_size);
    // LFM3_D1: a zero-width space after the first character of each special token text (d1 prompt.py: plain)
    std::string fusion_server_d1_break(const std::string & text) const;
    void fusion_server_fill_task_laya(fusion_model_tokens & tokens, const fusion_server_decision_question & question, fusion_server_task & task) const;
    void fusion_server_fill_task_d1omni(
            const fusion_server_json & state,
            const std::vector<fusion_server_decision_question> & questions,
            const fusion_server_decision_question & question,
            size_t variant,
            const std::vector<fusion_server_raw_buffer> & files,
            fusion_mtmd_context * mctx,
            const fusion_mtmd_helper_init_opt & init_opt,
            fusion_server_task & task) const;

    float fusion_server_get_temperature(const fusion_server_decision_question & question) const;
    double fusion_server_get_decision_confidence(fusion_server_decision_question_type type, const std::vector<double> & probs) const;
};

// group the tasks so that the common prefix of their prompts is evaluated only once
// each group is one parent and its children, it takes at most n_slots slots
// note: the order of the tasks is preserved
std::vector<fusion_server_task> fusion_server_decision_group_tasks(std::vector<fusion_server_task> && tasks, size_t n_slots);

// order the media as the joint head reads them: images, then audio, then video
// throw std::invalid_argument on a video if allow_video is false
std::vector<fusion_server_raw_buffer> fusion_server_decision_order_media(const std::vector<fusion_server_raw_buffer> & files, const fusion_mtmd_helper_init_opt & init_opt, bool allow_video = true);

// write "<|name|>" with U+00A6 in place of "|", so text from the request is not parsed as special tokens
std::string fusion_server_decision_escape_special_tokens(const std::string & text);
