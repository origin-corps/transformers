// Adapted from the pinned upstream model-server sources (tools/server/server-chat.h @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

// Chat conversion functions for server (Responses API, Anthropic API, OAI streaming diffs)

#pragma once

#include "model_shim_chat.h"
#include "model_common.h"
#include "model_http.h"

#include "model_shim_json.h"

// Convert OpenAI Responses API format to OpenAI Chat Completions API format
fusion_server_json fusion_server_chat_convert_responses_to_chatcmpl(const fusion_server_json & body);

// Convert OpenAI Responses API tools to OpenAI Chat Completions API tools, non-function tools are skipped
fusion_server_json fusion_server_chat_convert_responses_tools(const fusion_server_json & tools);

// Convert Anthropic Messages API format to OpenAI Chat Completions API format
fusion_server_json fusion_server_chat_convert_anthropic_to_oai(const fusion_server_json & body);

// convert OpenAI transcriptions API format to OpenAI Chat Completions API format
fusion_server_json fusion_server_convert_transcriptions_to_chatcmpl(
    const fusion_server_json & body,
    const fusion_common_chat_templates * tmpls,
    const std::map<std::string, fusion_server_uploaded_file> & in_files,
    std::vector<fusion_server_raw_buffer> & out_files);

// convert OpenAI speech API format to the /tts format
fusion_server_json fusion_server_convert_speech_to_tts(const fusion_server_json & body);

// prompt of the "asr" chat template, live ASR models (e.g. LFM3-Audio live ASR) transcribe with it
// empty if the model has no such template, throws on a template error
fusion_model_tokens fusion_server_chat_get_asr_prompt(const fusion_model * model);

fusion_server_json fusion_server_chat_msg_diff_to_json_oaicompat(const fusion_common_chat_msg_diff & diff);
