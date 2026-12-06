#pragma once

// FUSION-SERVER-SHIM (L3 debt): the fusion_common JSON surface consumed by the
// model server. The backing store is the vendored ordered JSON library
// (third_party/nlohmann); the common slice (L5) owns the real wrapper and
// replaces this header at integration. Parse/type errors surface as
// fusion_common_json_error (alias of the backing library's exception base).
//
// Consumed surface (audit of src/model_server): parse/parse with
// allow_exceptions=false, array()/object() makers, operator[]/at/get<T>/
// contains/contains-key, is_* predicates, dump(indent), items() iteration,
// front/back, push_back of values and braced objects, erase, value(), ==
// against values, and implicit conversion to std::string.

#include <nlohmann/json.hpp>

#include <stdexcept>

using fusion_common_json = nlohmann::ordered_json;
using fusion_common_json_error = nlohmann::json::exception;

// The translated server code refers to the JSON type as plain `json`
// (as the pinned upstream server did). Keep that alias here so every
// translation unit sees it without an extra include of model_common.h.
using json = fusion_common_json;

// dump_safe replacement: like dump(), but invalid UTF-8 is replaced instead
// of throwing. Two call sites in the translated server used the wrapper-only
// dump_safe(); they were rewritten to this helper (labelled adaptation).
inline std::string fusion_common_json_dump_safe(const fusion_common_json & data) {
    return data.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}
