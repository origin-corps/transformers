// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/json-schema-to-grammar.h @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// Text generation only: GBNF text here, grammar-engine consumption (parsing/matching) stays with the grammar slice.
#pragma once

#include "fusion/common/fusion_json_schema.h"
#include "fusion/common/fusion_json.h"

#include <functional>
#include <string>

std::string fusion_schema_to_grammar(const fusion_json & schema, bool force_gbnf = false);
std::string fusion_schema_to_grammar(const fusion_chat_schema_document & schema);

struct fusion_grammar_builder {
    std::function<std::string(const std::string &, const std::string &)>    add_rule;
    std::function<std::string(const std::string &, const fusion_chat_schema &)> add_schema;
};

struct fusion_grammar_options {
    bool dotall = false;
};

std::string fusion_gbnf_format_literal(const std::string & literal);
std::string fusion_gbnf_format_rule_name(const std::string & name);

std::string fusion_build_grammar(const std::function<void(const fusion_grammar_builder &)> & cb, const fusion_grammar_options & options = {});
