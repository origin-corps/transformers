// Change notice: ported from the pinned reference implementation (4f96610e), JSON-schema document model (builder over ordered JsonValue).
// Identifiers renamed to the quant namespace; behavior preserved except where noted.
#include "quant/json_schema.h"
#include "quant/json_parser.h"

#include <cassert>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace quant {

namespace {
constexpr int kSchemaRecursiveLimit = 128;
std::vector<std::string> split_str(const std::string & str, const std::string & delimiter) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (true) {
        size_t next = str.find(delimiter, pos);
        out.push_back(str.substr(pos, next == std::string::npos ? std::string::npos : next - pos));
        if (next == std::string::npos) break;
        pos = next + delimiter.size();
    }
    return out;
}
} // namespace


namespace {
struct depth_guard {
    int & depth;
    depth_guard(int & depth) : depth(depth) {
        if (++depth > kSchemaRecursiveLimit) {
            throw std::invalid_argument("JSON schema is nested more than " + std::to_string(kSchemaRecursiveLimit) + " levels deep");
        }
    }
    ~depth_guard() { depth--; }
};
} // namespace

class SchemaBuilder {
    const JsonValue &      root_;
    SchemaDocument & doc_;

    // the targets built here, moved into doc_ once the whole schema is built
    std::map<std::string, SchemaPtr> refs_;

    // ref nodes get their target once every $ref is built, a cycle would otherwise need it too early
    std::vector<SchemaRef *> pending_;

    [[noreturn]] static void fail(const std::string & path, const std::string & msg) {
        throw std::runtime_error("JSON schema error at " + path + ": " + msg);
    }

    static int get_count(const JsonValue & schema, const std::string & key, const std::string & path, int def) {
        if (!schema.contains(key)) {
            return def;
        }
        const JsonValue & value = schema.at(key);
        if (!value.is_number_integer() || value.get<int>() < 0) {
            fail(path, key + " must be a non-negative integer");
        }
        return value.get<int>();
    }

    // a fractional bound is rounded inwards, towards the integers it still admits
    static int64_t get_bound(const JsonValue & schema, const std::string & key, const std::string & path, bool round_up) {
        const JsonValue & value = schema.at(key);
        if (value.is_number_integer()) {
            return value.get<int64_t>();
        }
        if (!value.is_number()) {
            fail(path, key + " must be a number");
        }
        double d = value.get<double>();
        return (int64_t) (round_up ? std::ceil(d) : std::floor(d));
    }

    static SchemaNode::string_format get_format(const JsonValue & schema, const std::string & path) {
        if (!schema.contains("format")) {
            return SchemaNode::FORMAT_NONE;
        }
        const JsonValue & value = schema.at("format");
        if (!value.is_string()) {
            fail(path, "format must be a string");
        }
        std::string format = value.get<std::string>();
        if (format == "date") {
            return SchemaNode::FORMAT_DATE;
        }
        if (format == "time") {
            return SchemaNode::FORMAT_TIME;
        }
        if (format == "date-time") {
            return SchemaNode::FORMAT_DATE_TIME;
        }
        if (format == "uuid" || (format.size() == 5 && format.compare(0, 4, "uuid") == 0 && format[4] >= '1' && format[4] <= '5')) {
            return SchemaNode::FORMAT_UUID;
        }
        return SchemaNode::FORMAT_NONE;
    }

    const JsonValue & resolve_ref(const std::string & ref, const std::string & path) {
        const JsonValue * target = &root_;
        auto tokens = split_str(ref.substr(1), "/");
        for (size_t i = 1; i < tokens.size(); i++) {
            const std::string & sel = tokens[i];
            if (target->is_object() && target->contains(sel)) {
                target = &target->at(sel);
            } else if (target->is_array()) {
                size_t idx;
                try {
                    idx = std::stoull(sel);
                } catch (const std::logic_error &) {
                    idx = target->size();
                }
                if (idx >= target->size()) {
                    fail(path, "cannot resolve $ref " + ref + ", " + sel + " is out of range");
                }
                target = &target->at(idx);
            } else {
                fail(path, "cannot resolve $ref " + ref + ", " + sel + " not found");
            }
        }
        return *target;
    }

    SchemaPtr build_ref(const JsonValue & value, const std::string & path) {
        if (!value.is_string()) {
            fail(path, "$ref must be a string");
        }
        std::string ref = value.get<std::string>();
        if (ref.compare(0, 2, "#/") != 0) {
            fail(path, "unsupported $ref " + ref + ", only references into the same document are supported");
        }
        if (refs_.find(ref) == refs_.end()) {
            // reserve the key first, so that a cycle back to this $ref stops here
            refs_[ref] = nullptr;
            refs_[ref] = build_node(resolve_ref(ref, path), ref);
        }
        auto node = std::make_unique<SchemaRef>(ref);
        pending_.push_back(node.get());
        return node;
    }

    template <typename T>
    SchemaPtr build_alternatives(const JsonValue & alts, const std::string & path) {
        if (!alts.is_array()) {
            fail(path, "must be an array of schemas");
        }
        if (alts.empty()) {
            fail(path, "must not be empty");
        }
        auto node = std::make_unique<T>();
        size_t i = 0;
        for (const auto & alt : alts) {
            node->children.push_back(build_node(alt, path + "/" + std::to_string(i++)));
        }
        return node;
    }

    SchemaPtr build_object(const JsonValue & schema, const std::string & path) {
        auto node = std::make_unique<SchemaObject>();

        std::unordered_set<std::string> required;
        if (schema.contains("required") && schema.at("required").is_array()) {
            for (const auto & name : schema.at("required")) {
                if (name.is_string()) {
                    required.insert(name.get<std::string>());
                }
            }
        }

        if (schema.contains("properties")) {
            const JsonValue & properties = schema.at("properties");
            if (!properties.is_object()) {
                fail(path, "properties must be an object");
            }
            for (const auto & [name, prop] : properties.items()) {
                node->properties.push_back({name, build_node(prop, path + "/properties/" + name), required.count(name) > 0});
            }
        }

        if (schema.contains("additionalProperties")) {
            const JsonValue & additional = schema.at("additionalProperties");
            if (additional.is_boolean()) {
                if (additional.get<bool>()) {
                    node->additional_properties = std::make_unique<SchemaAny>();
                }
            } else if (additional.is_object()) {
                node->additional_properties = build_node(additional, path + "/additionalProperties");
            } else {
                fail(path, "additionalProperties must be a boolean or a schema");
            }
        } else if (!schema.contains("properties")) {
            // {"type": "object"} on its own accepts any object
            node->additional_properties = std::make_unique<SchemaAny>();
        }

        return node;
    }

    SchemaPtr build_array(const JsonValue & schema, const std::string & path) {
        auto node = std::make_unique<SchemaArray>();
        if (schema.contains("items") || schema.contains("prefixItems")) {
            // "items" wins when both are present; as in the converter, a schema instead of an array is the item schema
            const std::string key = schema.contains("items") ? "items" : "prefixItems";
            const JsonValue & items = schema.at(key);
            if (items.is_array()) {
                auto tuple = std::make_unique<SchemaTuple>();
                size_t i = 0;
                for (const auto & item : items) {
                    tuple->items.push_back(build_node(item, path + "/" + key + "/" + std::to_string(i++)));
                }
                return tuple;
            }
            node->items = build_node(items, path + "/" + key);
        } else {
            node->items = std::make_unique<SchemaAny>();
        }
        node->min_items = get_count(schema, "minItems", path, 0);
        node->max_items = get_count(schema, "maxItems", path, -1);
        return node;
    }

    SchemaPtr build_string(const JsonValue & schema, const std::string & path) {
        auto node = std::make_unique<SchemaString>();
        if (schema.contains("pattern")) {
            const JsonValue & pattern = schema.at("pattern");
            if (!pattern.is_string()) {
                fail(path, "pattern must be a string");
            }
            node->pattern = pattern.get<std::string>();
        }
        node->format     = get_format(schema, path);
        node->min_length = get_count(schema, "minLength", path, 0);
        node->max_length = get_count(schema, "maxLength", path, -1);
        return node;
    }

    SchemaPtr build_integer(const JsonValue & schema, const std::string & path) {
        auto node = std::make_unique<SchemaInteger>();
        if (schema.contains("minimum")) {
            node->minimum = get_bound(schema, "minimum", path, /* round_up */ true);
        } else if (schema.contains("exclusiveMinimum")) {
            node->minimum = get_bound(schema, "exclusiveMinimum", path, /* round_up */ false) + 1;
        }
        if (schema.contains("maximum")) {
            node->maximum = get_bound(schema, "maximum", path, /* round_up */ false);
        } else if (schema.contains("exclusiveMaximum")) {
            node->maximum = get_bound(schema, "exclusiveMaximum", path, /* round_up */ true) - 1;
        }
        return node;
    }

    int depth_ = 0;

    SchemaPtr build_node(const JsonValue & schema, const std::string & path) {
        depth_guard guard(depth_);
        return build_node_impl(schema, path);
    }

    SchemaPtr build_node_impl(const JsonValue & schema, const std::string & path) {
        if (schema.is_boolean()) {
            if (schema.get<bool>()) {
                return std::make_unique<SchemaAny>(); // true matches any value, like {}
            }
            fail(path, "false schema is not supported"); // false matches nothing, the grammar cannot express it
        }
        if (!schema.is_object()) {
            fail(path, "schema must be an object");
        }
        if (schema.contains("$ref")) {
            return build_ref(schema.at("$ref"), path);
        }
        if (schema.contains("oneOf") || schema.contains("anyOf")) {
            const std::string key = schema.contains("oneOf") ? "oneOf" : "anyOf";
            return build_alternatives<SchemaAnyOf>(schema.at(key), path + "/" + key);
        }

        JsonValue type;
        if (schema.contains("type")) {
            type = schema.at("type");
        }
        if (type.is_array()) {
            // {"type": ["a", "b"], ...} is {"anyOf": [{"type": "a", ...}, {"type": "b", ...}]}
            if (type.empty()) {
                fail(path, "type must not be empty");
            }
            auto node = std::make_unique<SchemaAnyOf>();
            size_t i = 0;
            for (const auto & t : type) {
                JsonValue alt = schema;
                alt["type"] = t;
                node->children.push_back(build_node(alt, path + "/type/" + std::to_string(i++)));
            }
            return node;
        }
        if (schema.contains("const")) {
            return std::make_unique<SchemaConst>(schema.at("const"));
        }
        if (schema.contains("enum")) {
            const JsonValue & values = schema.at("enum");
            if (!values.is_array() || values.empty()) {
                fail(path, "enum must be a non-empty array");
            }
            auto node = std::make_unique<SchemaEnum>();
            for (const auto & value : values) {
                node->values.push_back(value);
            }
            return node;
        }
        if (!type.is_null() && !type.is_string()) {
            fail(path, "type must be a string or an array of strings");
        }

        const std::string type_name = type.is_string() ? type.get<std::string>() : "";
        const bool has_properties = schema.contains("properties") ||
            (schema.contains("additionalProperties") && schema.at("additionalProperties") != true);

        if (type_name.empty()) {
            // without a type the structural keywords decide, in the same order as the converter
            if (has_properties) {
                return build_object(schema, path);
            }
            if (schema.contains("allOf")) {
                return build_alternatives<SchemaAllOf>(schema.at("allOf"), path + "/allOf");
            }
            if (schema.contains("items") || schema.contains("prefixItems")) {
                return build_array(schema, path);
            }
            if (schema.contains("pattern") || schema.contains("minLength") || schema.contains("maxLength") || get_format(schema, path) != SchemaNode::FORMAT_NONE) {
                return build_string(schema, path);
            }
            return std::make_unique<SchemaAny>();
        }
        if (type_name == "object") {
            if (!has_properties && schema.contains("allOf")) {
                return build_alternatives<SchemaAllOf>(schema.at("allOf"), path + "/allOf");
            }
            return build_object(schema, path);
        }
        if (type_name == "string") {
            if (schema.contains("allOf")) {
                return build_alternatives<SchemaAllOf>(schema.at("allOf"), path + "/allOf");
            }
            return build_string(schema, path);
        }
        if (type_name == "array") {
            return build_array(schema, path);
        }
        if (type_name == "integer") {
            return build_integer(schema, path);
        }
        if (type_name == "number") {
            return std::make_unique<SchemaNumber>();
        }
        if (type_name == "boolean") {
            return std::make_unique<SchemaBoolean>();
        }
        if (type_name == "null") {
            return std::make_unique<SchemaNull>();
        }
        fail(path, "unrecognized type " + type_name);
    }

  public:
    SchemaBuilder(const JsonValue & root, SchemaDocument & doc) : root_(root), doc_(doc) {}

    SchemaPtr build() {
        auto node = build_node(root_, "#");
        for (auto & entry : refs_) {
            doc_.refs[entry.first] = std::move(entry.second);
        }
        for (auto * ref : pending_) {
            ref->target = doc_.refs.at(ref->ref).get();
        }
        return node;
    }
};

SchemaDocument schema_from_json(const JsonValue & schema) {
    SchemaDocument doc;
    doc.root = SchemaBuilder(schema, doc).build();
    return doc;
}

static SchemaNode::value_type json_type(const JsonValue & value) {
    if (value.is_null()) {
        return SchemaNode::TYPE_NULL;
    }
    if (value.is_boolean()) {
        return SchemaNode::TYPE_BOOLEAN;
    }
    if (value.is_number_integer()) {
        return SchemaNode::TYPE_INTEGER;
    }
    if (value.is_number()) {
        return SchemaNode::TYPE_NUMBER;
    }
    if (value.is_string()) {
        return SchemaNode::TYPE_STRING;
    }
    if (value.is_array()) {
        return SchemaNode::TYPE_ARRAY;
    }
    return SchemaNode::TYPE_OBJECT;
}

// depth counts the $ref, anyOf and allOf hops, a $ref chain is not bounded by the builder
static SchemaNode::type_set value_types_impl(const SchemaNode & s, std::unordered_set<const SchemaNode *> & visited, int & depth) {
    depth_guard guard(depth);
    switch (s.kind()) {
        case SchemaNode::KIND_ANY:
            return SchemaNode::type_set::all();
        case SchemaNode::KIND_NULL:
            return { SchemaNode::TYPE_NULL };
        case SchemaNode::KIND_BOOLEAN:
            return { SchemaNode::TYPE_BOOLEAN };
        case SchemaNode::KIND_NUMBER:
            return { SchemaNode::TYPE_NUMBER, SchemaNode::TYPE_INTEGER };
        case SchemaNode::KIND_INTEGER:
            return { SchemaNode::TYPE_INTEGER };
        case SchemaNode::KIND_STRING:
            return { SchemaNode::TYPE_STRING };
        case SchemaNode::KIND_ARRAY:
        case SchemaNode::KIND_TUPLE:
            return { SchemaNode::TYPE_ARRAY };
        case SchemaNode::KIND_OBJECT:
            return { SchemaNode::TYPE_OBJECT };
        case SchemaNode::KIND_CONST:
            return { json_type(static_cast<const SchemaConst &>(s).value) };
        case SchemaNode::KIND_ENUM: {
            SchemaNode::type_set types;
            for (const auto & value : static_cast<const SchemaEnum &>(s).values) {
                types.add(json_type(value));
            }
            return types;
        }
        case SchemaNode::KIND_REF: {
            const auto * target = static_cast<const SchemaRef &>(s).target;
            if (!target || !visited.insert(target).second) {
                // a cycle contributes no type, to be safe
                return {};
            }
            auto types = value_types_impl(*target, visited, depth);
            visited.erase(target);
            return types;
        }
        case SchemaNode::KIND_ANY_OF: {
            SchemaNode::type_set types;
            for (const auto & child : static_cast<const SchemaAnyOf &>(s).children) {
                types |= value_types_impl(*child, visited, depth);
            }
            return types;
        }
        case SchemaNode::KIND_ALL_OF: {
            auto types = SchemaNode::type_set::all();
            for (const auto & child : static_cast<const SchemaAllOf &>(s).children) {
                types &= value_types_impl(*child, visited, depth);
            }
            return types;
        }
    }
    return {};
}

SchemaNode::type_set SchemaNode::value_types() const {
    std::unordered_set<const SchemaNode *> visited;
    int depth = 0;
    return value_types_impl(*this, visited, depth);
}

static bool may_be_string_impl(const SchemaNode & s, std::unordered_set<const SchemaNode *> & visited, int & depth) {
    depth_guard guard(depth);
    switch (s.kind()) {
        case SchemaNode::KIND_STRING:
            return true;
        case SchemaNode::KIND_CONST:
            return static_cast<const SchemaConst &>(s).value.is_string();
        case SchemaNode::KIND_ENUM:
            for (const auto & v : static_cast<const SchemaEnum &>(s).values) {
                if (v.is_string()) {
                    return true;
                }
            }
            return false;
        case SchemaNode::KIND_REF: {
            // a cycle is taken as not a string, to be safe
            const auto * target = static_cast<const SchemaRef &>(s).target;
            if (!target || !visited.insert(target).second) {
                return false;
            }
            bool result = may_be_string_impl(*target, visited, depth);
            visited.erase(target);
            return result;
        }
        case SchemaNode::KIND_ANY_OF:
            for (const auto & child : static_cast<const SchemaAnyOf &>(s).children) {
                if (may_be_string_impl(*child, visited, depth)) {
                    return true;
                }
            }
            return false;
        case SchemaNode::KIND_ALL_OF: {
            // every child must allow a string, an any child constrains nothing
            bool any_string = false;
            for (const auto & child : static_cast<const SchemaAllOf &>(s).children) {
                if (child->kind() == SchemaNode::KIND_ANY) {
                    continue;
                }
                if (!may_be_string_impl(*child, visited, depth)) {
                    return false;
                }
                any_string = true;
            }
            return any_string;
        }
        default:
            return false;
    }
}

bool SchemaNode::may_be_string() const {
    std::unordered_set<const SchemaNode *> visited;
    int depth = 0;
    return may_be_string_impl(*this, visited, depth);
}

const char * SchemaNode::kind_name(node_kind kind) {
    switch (kind) {
        case KIND_ANY:     return "any";
        case KIND_REF:     return "ref";
        case KIND_ANY_OF:  return "anyOf";
        case KIND_ALL_OF:  return "allOf";
        case KIND_CONST:   return "const";
        case KIND_ENUM:    return "enum";
        case KIND_NULL:    return "null";
        case KIND_BOOLEAN: return "boolean";
        case KIND_NUMBER:  return "number";
        case KIND_INTEGER: return "integer";
        case KIND_STRING:  return "string";
        case KIND_ARRAY:   return "array";
        case KIND_TUPLE:   return "tuple";
        case KIND_OBJECT:  return "object";
    }
    return "?";
}

const char * SchemaNode::type_name(value_type type) {
    switch (type) {
        case TYPE_NULL:    return "null";
        case TYPE_BOOLEAN: return "boolean";
        case TYPE_NUMBER:  return "number";
        case TYPE_INTEGER: return "integer";
        case TYPE_STRING:  return "string";
        case TYPE_ARRAY:   return "array";
        case TYPE_OBJECT:  return "object";
    }
    return "?";
}
} // namespace quant
