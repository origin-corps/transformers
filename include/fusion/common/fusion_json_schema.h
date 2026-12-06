// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/json-schema.h @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// Renamed to Fusion symbols/headers (fusion_*); includes rewired to the fusion-common layout.
#pragma once

#include "fusion/common/fusion_json.h"

#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <vector>

// JSON schema, covering the subset that json_schema_to_grammar() can convert.

struct fusion_chat_schema {
    enum node_kind {
        KIND_ANY,
        KIND_REF,
        KIND_ANY_OF,
        KIND_ALL_OF,
        KIND_CONST,
        KIND_ENUM,
        KIND_NULL,
        KIND_BOOLEAN,
        KIND_NUMBER,
        KIND_INTEGER,
        KIND_STRING,
        KIND_ARRAY,
        KIND_TUPLE,
        KIND_OBJECT,
    };

    enum value_type {
        TYPE_NULL,
        TYPE_BOOLEAN,
        TYPE_NUMBER,
        TYPE_INTEGER,
        TYPE_STRING,
        TYPE_ARRAY,
        TYPE_OBJECT,
    };

    enum string_format {
        FORMAT_NONE,
        FORMAT_UUID,  // uuid, uuid1 .. uuid5
        FORMAT_DATE,
        FORMAT_TIME,
        FORMAT_DATE_TIME,
    };

    class type_set {
        uint32_t mask_ = 0;

      public:
        type_set() = default;
        type_set(std::initializer_list<value_type> types) {
            for (auto type : types) {
                add(type);
            }
        }

        static type_set all() {
            return { TYPE_NULL, TYPE_BOOLEAN, TYPE_NUMBER, TYPE_INTEGER, TYPE_STRING, TYPE_ARRAY, TYPE_OBJECT };
        }

        void add(value_type type) { mask_ |= 1u << type; }

        bool has(value_type type) const { return (mask_ & (1u << type)) != 0; }
        bool is_only(value_type type) const { return mask_ == (1u << type); }
        bool empty() const { return mask_ == 0; }

        type_set & operator|=(const type_set & other) { mask_ |= other.mask_; return *this; }
        type_set & operator&=(const type_set & other) { mask_ &= other.mask_; return *this; }

        bool operator==(const type_set & other) const { return mask_ == other.mask_; }
        bool operator!=(const type_set & other) const { return mask_ != other.mask_; }
    };

    virtual ~fusion_chat_schema() = default;
    virtual node_kind kind() const = 0;

    type_set value_types() const;

    // Whether a value matching the schema may be a string, through any branch of it.
    bool may_be_string() const;

    static const char * kind_name(node_kind kind);
    static const char * type_name(value_type type);

    template <typename T>
    const T & as() const {
        FUSION_ASSERT(kind() == T::KIND);
        return static_cast<const T &>(*this);
    }
};

using fusion_chat_schema_ptr = std::unique_ptr<fusion_chat_schema>;

struct fusion_chat_schema_any : fusion_chat_schema {
    static constexpr node_kind KIND = KIND_ANY;

    node_kind kind() const override { return KIND; }
};

// {"$ref": "#/..."}, only references into the same document are supported
struct fusion_chat_schema_ref : fusion_chat_schema {
    static constexpr node_kind KIND = KIND_REF;

    std::string                ref;
    const fusion_chat_schema * target = nullptr;  // owned by fusion_chat_schema_document::refs

    explicit fusion_chat_schema_ref(std::string ref) : ref(std::move(ref)) {}

    node_kind kind() const override { return KIND; }
};

// oneOf / anyOf, or a "type" array expanded to one alternative per type
struct fusion_chat_schema_any_of : fusion_chat_schema {
    static constexpr node_kind KIND = KIND_ANY_OF;

    std::vector<fusion_chat_schema_ptr> children;

    node_kind kind() const override { return KIND; }
};

struct fusion_chat_schema_all_of : fusion_chat_schema {
    static constexpr node_kind KIND = KIND_ALL_OF;

    std::vector<fusion_chat_schema_ptr> children;

    node_kind kind() const override { return KIND; }
};

struct fusion_chat_schema_const : fusion_chat_schema {
    static constexpr node_kind KIND = KIND_CONST;

    fusion_json value;

    explicit fusion_chat_schema_const(fusion_json value) : value(std::move(value)) {}

    node_kind kind() const override { return KIND; }
};

struct fusion_chat_schema_enum : fusion_chat_schema {
    static constexpr node_kind KIND = KIND_ENUM;

    std::vector<fusion_json> values;

    node_kind kind() const override { return KIND; }
};

struct fusion_chat_schema_null : fusion_chat_schema {
    static constexpr node_kind KIND = KIND_NULL;

    node_kind kind() const override { return KIND; }
};

struct fusion_chat_schema_boolean : fusion_chat_schema {
    static constexpr node_kind KIND = KIND_BOOLEAN;

    node_kind kind() const override { return KIND; }
};

struct fusion_chat_schema_number : fusion_chat_schema {
    static constexpr node_kind KIND = KIND_NUMBER;

    node_kind kind() const override { return KIND; }
};

// bounds are inclusive, exclusiveMinimum / exclusiveMaximum are folded in
struct fusion_chat_schema_integer : fusion_chat_schema {
    static constexpr node_kind KIND = KIND_INTEGER;

    int64_t minimum = INT64_MIN;  // INT64_MIN for unbounded
    int64_t maximum = INT64_MAX;  // INT64_MAX for unbounded

    node_kind kind() const override { return KIND; }
};

struct fusion_chat_schema_string : fusion_chat_schema {
    static constexpr node_kind KIND = KIND_STRING;

    std::string   pattern;  // empty when absent
    string_format format     = FORMAT_NONE;
    int           min_length = 0;
    int           max_length = -1;  // -1 for unbounded

    node_kind kind() const override { return KIND; }
};

struct fusion_chat_schema_array : fusion_chat_schema {
    static constexpr node_kind KIND = KIND_ARRAY;

    fusion_chat_schema_ptr items;  // a fusion_chat_schema_any when "items" is absent
    int                    min_items = 0;
    int                    max_items = -1;  // -1 for unbounded

    node_kind kind() const override { return KIND; }
};

struct fusion_chat_schema_tuple : fusion_chat_schema {
    static constexpr node_kind KIND = KIND_TUPLE;

    std::vector<fusion_chat_schema_ptr> items;

    node_kind kind() const override { return KIND; }
};

struct fusion_chat_schema_property {
    std::string            name;
    fusion_chat_schema_ptr schema;
    bool                   required = false;
};

struct fusion_chat_schema_object : fusion_chat_schema {
    static constexpr node_kind KIND = KIND_OBJECT;

    std::vector<fusion_chat_schema_property> properties;             // in schema order
    fusion_chat_schema_ptr                   additional_properties;  // null when not allowed

    node_kind kind() const override { return KIND; }
};

struct fusion_chat_schema_document {
    fusion_chat_schema_ptr                        root;
    std::map<std::string, fusion_chat_schema_ptr> refs;
};

// A document shared by the PEG parsers built from its nodes, which it keeps alive
using fusion_chat_schema_document_ptr = std::shared_ptr<const fusion_chat_schema_document>;

// Throws std::runtime_error when the schema falls outside the supported subset.
fusion_chat_schema_document fusion_chat_schema_from_json(const fusion_json & schema);
