// Change notice: ported from the pinned reference implementation (4f96610e), JSON-schema document model declarations.
// Identifiers renamed to the quant namespace; behavior preserved except where noted.
#pragma once
#include "quant/json_parser.h"
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace quant {



// JSON schema, covering the subset that json_schema_to_grammar() can convert.

struct SchemaNode {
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

    virtual ~SchemaNode() = default;
    virtual node_kind kind() const = 0;

    type_set value_types() const;

    // Whether a value matching the schema may be a string, through any branch of it.
    bool may_be_string() const;

    static const char * kind_name(node_kind kind);
    static const char * type_name(value_type type);

    template <typename T>
    const T & as() const {
        assert(kind() == T::KIND);
        return static_cast<const T &>(*this);
    }
};

using SchemaPtr = std::unique_ptr<SchemaNode>;

struct SchemaAny : SchemaNode {
    static constexpr node_kind KIND = KIND_ANY;

    node_kind kind() const override { return KIND; }
};

// {"$ref": "#/..."}, only references into the same document are supported
struct SchemaRef : SchemaNode {
    static constexpr node_kind KIND = KIND_REF;

    std::string                ref;
    const SchemaNode * target = nullptr;  // owned by SchemaDocument::refs

    explicit SchemaRef(std::string ref) : ref(std::move(ref)) {}

    node_kind kind() const override { return KIND; }
};

// oneOf / anyOf, or a "type" array expanded to one alternative per type
struct SchemaAnyOf : SchemaNode {
    static constexpr node_kind KIND = KIND_ANY_OF;

    std::vector<SchemaPtr> children;

    node_kind kind() const override { return KIND; }
};

struct SchemaAllOf : SchemaNode {
    static constexpr node_kind KIND = KIND_ALL_OF;

    std::vector<SchemaPtr> children;

    node_kind kind() const override { return KIND; }
};

struct SchemaConst : SchemaNode {
    static constexpr node_kind KIND = KIND_CONST;

    JsonValue value;

    explicit SchemaConst(JsonValue value) : value(std::move(value)) {}

    node_kind kind() const override { return KIND; }
};

struct SchemaEnum : SchemaNode {
    static constexpr node_kind KIND = KIND_ENUM;

    std::vector<JsonValue> values;

    node_kind kind() const override { return KIND; }
};

struct SchemaNull : SchemaNode {
    static constexpr node_kind KIND = KIND_NULL;

    node_kind kind() const override { return KIND; }
};

struct SchemaBoolean : SchemaNode {
    static constexpr node_kind KIND = KIND_BOOLEAN;

    node_kind kind() const override { return KIND; }
};

struct SchemaNumber : SchemaNode {
    static constexpr node_kind KIND = KIND_NUMBER;

    node_kind kind() const override { return KIND; }
};

// bounds are inclusive, exclusiveMinimum / exclusiveMaximum are folded in
struct SchemaInteger : SchemaNode {
    static constexpr node_kind KIND = KIND_INTEGER;

    int64_t minimum = INT64_MIN;  // INT64_MIN for unbounded
    int64_t maximum = INT64_MAX;  // INT64_MAX for unbounded

    node_kind kind() const override { return KIND; }
};

struct SchemaString : SchemaNode {
    static constexpr node_kind KIND = KIND_STRING;

    std::string   pattern;  // empty when absent
    string_format format     = FORMAT_NONE;
    int           min_length = 0;
    int           max_length = -1;  // -1 for unbounded

    node_kind kind() const override { return KIND; }
};

struct SchemaArray : SchemaNode {
    static constexpr node_kind KIND = KIND_ARRAY;

    SchemaPtr items;  // a SchemaAny when "items" is absent
    int                    min_items = 0;
    int                    max_items = -1;  // -1 for unbounded

    node_kind kind() const override { return KIND; }
};

struct SchemaTuple : SchemaNode {
    static constexpr node_kind KIND = KIND_TUPLE;

    std::vector<SchemaPtr> items;

    node_kind kind() const override { return KIND; }
};

struct SchemaProperty {
    std::string            name;
    SchemaPtr schema;
    bool                   required = false;
};

struct SchemaObject : SchemaNode {
    static constexpr node_kind KIND = KIND_OBJECT;

    std::vector<SchemaProperty> properties;             // in schema order
    SchemaPtr                   additional_properties;  // null when not allowed

    node_kind kind() const override { return KIND; }
};

struct SchemaDocument {
    SchemaPtr                        root;
    std::map<std::string, SchemaPtr> refs;
};

// A document shared by the PEG parsers built from its nodes, which it keeps alive
using SchemaDocumentPtr = std::shared_ptr<const SchemaDocument>;

// Throws std::runtime_error when the schema falls outside the supported subset.
SchemaDocument schema_from_json(const JsonValue & schema);
} // namespace quant
