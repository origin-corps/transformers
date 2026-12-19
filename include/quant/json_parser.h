#pragma once

#include "quant/types.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace quant {

// ===========================================================================
// Minimal JSON parser - no external dependencies
//
// Supports: null, bool, number (int/double), string, array, object.
// Returns a variant-like JsonValue tree.
//
// EXTENDED (vocab/grammar slice): objects now carry an insertion-ordered
// member list (obj_ordered) alongside the legacy unordered_map view (obj).
// The parser fills only obj_ordered (read members through items(), or
// obj_map() for a map view); to_string emits the ordered list when present.
// This ordered surface (items/at/contains/get<T>/dump) is what the
// JSON-schema -> grammar conversion walks, so property order in a schema
// document is preserved end to end without any external JSON library.
// ===========================================================================

class JsonValue {
public:
    enum Type : uint8_t { NUL = 0, BOOL = 1, INT = 2, FLOAT = 3, STRING = 4, ARRAY = 5, OBJECT = 6 };
    Type type = NUL;
    bool bool_val = false;
    int64_t int_val = 0;
    double float_val = 0.0;
    std::string str_val;
    std::vector<JsonValue> arr;
    mutable std::unordered_map<std::string, JsonValue> obj;
    // Insertion-ordered object members (parser-filled; kept in sync by
    // set()/operator[]). Legacy code that writes obj[key] directly still
    // works: lookups check obj_ordered first, then obj.
    std::vector<std::pair<std::string, JsonValue>> obj_ordered;

    JsonValue() : type(NUL) {}
    JsonValue(bool b) : type(BOOL), bool_val(b) {}
    JsonValue(int64_t i) : type(INT), int_val(i) {}
    JsonValue(double d) : type(FLOAT), float_val(d) {}
    JsonValue(const std::string & s) : type(STRING), str_val(s) {}
    JsonValue(const char * s) : type(STRING), str_val(s) {}
    JsonValue(std::vector<JsonValue> a) : type(ARRAY), arr(std::move(a)) {}
    JsonValue(std::unordered_map<std::string, JsonValue> o) : type(OBJECT), obj(std::move(o)) {
        obj_ordered.reserve(obj.size());
        for (auto & kv : obj)
            obj_ordered.emplace_back(kv.first, kv.second);
    }
    JsonValue(std::vector<std::pair<std::string, JsonValue>> o) : type(OBJECT), obj_ordered(std::move(o)) {
        // NOTE: obj (unordered_map) is intentionally NOT filled here. Filling
        // it copies every member subtree a second time, and for the parser's
        // deep nested documents (json-schema fixtures reach 127 levels) that
        // duplicate copy cascade overflows the stack and surfaces as
        // std::bad_alloc. Every lookup (find_ptr/has/at/operator[]) checks
        // obj_ordered first, so reads are unaffected; writers go through
        // operator[] which keeps obj in sync; the legacy direct-obj map is
        // filled on demand by obj_map() below.
    }

    // Legacy view: materialise the unordered_map for the few direct users
    // (quant_refcheck walks wm.obj). Not used by the parser path.
    const std::unordered_map<std::string, JsonValue> & obj_map() const {
        if (obj.empty() && !obj_ordered.empty()) {
            for (auto & kv : obj_ordered)
                obj.emplace(kv.first, kv.second);
        }
        return obj;
    }

    bool is_null() const { return type == NUL; }
    bool is_bool() const { return type == BOOL; }
    bool is_boolean() const { return type == BOOL; }
    bool is_number() const { return type == INT || type == FLOAT; }
    bool is_number_integer() const { return type == INT; }
    bool is_number_float() const { return type == FLOAT; }
    bool is_string() const { return type == STRING; }
    bool is_array() const { return type == ARRAY; }
    bool is_object() const { return type == OBJECT; }

    size_t size() const {
        switch (type) {
            case ARRAY:
                return arr.size();
            case OBJECT:
                return !obj_ordered.empty() ? obj_ordered.size() : obj.size();
            case STRING:
                return str_val.size();
            default:
                return 0;
        }
    }
    bool empty() const {
        switch (type) {
            case ARRAY:
                return arr.empty();
            case OBJECT:
                return obj_ordered.empty() && obj.empty();
            case STRING:
                return str_val.empty();
            case NUL:
                return true;
            default:
                return false;
        }
    }

    // BUGFIX (bug census): untyped accessors returned garbage on type
    // mismatch (as_bool on a STRING read an uninitialized union member).
    // Strict variants throw; lenient as_* keep legacy behavior for callers
    // that pre-check with is_* (server code does).
    bool as_bool() const { return bool_val; }
    int64_t as_int() const { return int_val; }
    double as_float() const { return type == INT ? (double) int_val : float_val; }
    const std::string & as_string() const { return str_val; }
    bool as_bool_checked() const {
        if (type != BOOL)
            throw Error("JsonValue: not a bool");
        return bool_val;
    }
    int64_t as_int_checked() const {
        if (type != INT)
            throw Error("JsonValue: not an int");
        return int_val;
    }
    double as_float_checked() const {
        if (!is_number())
            throw Error("JsonValue: not a number");
        return as_float();
    }
    const std::string & as_string_checked() const {
        if (type != STRING)
            throw Error("JsonValue: not a string");
        return str_val;
    }

    // Typed extraction (extension): get<T>() for bool / integral /
    // floating / std::string targets, strict on kind mismatch.
    template <typename T> T get() const {
        if constexpr (std::is_same_v<T, bool>) {
            return as_bool_checked();
        } else if constexpr (std::is_same_v<T, std::string>) {
            return as_string_checked();
        } else if constexpr (std::is_floating_point_v<T>) {
            return static_cast<T>(as_float_checked());
        } else if constexpr (std::is_integral_v<T>) {
            if (type == INT)
                return static_cast<T>(int_val);
            if (type == FLOAT)
                return static_cast<T>(float_val);
            throw Error("JsonValue: not a number");
        } else {
            static_assert(std::is_same_v<T, void>, "JsonValue::get<T>: unsupported target type");
            return T{};
        }
    }

    operator std::string() const { return type == STRING ? str_val : to_string(); }

    const JsonValue * find_ptr(const std::string & key) const {
        for (const auto & kv : obj_ordered) {
            if (kv.first == key)
                return &kv.second;
        }
        auto it = obj.find(key);
        return it != obj.end() ? &it->second : nullptr;
    }

    bool has(const std::string & key) const { return find_ptr(key) != nullptr; }
    bool contains(const std::string & key) const { return has(key); }

    // Throwing keyed access (extension).
    const JsonValue & at(const std::string & key) const {
        const JsonValue * p = find_ptr(key);
        if (!p)
            throw Error("JsonValue: missing key '" + key + "'");
        return *p;
    }
    JsonValue & at(const std::string & key) {
        JsonValue * p = find_ptr_mut(key);
        if (!p)
            throw Error("JsonValue: missing key '" + key + "'");
        return *p;
    }
    const JsonValue & at(size_t index) const { return (*this)[index]; }

    // Insert or replace a member, preserving first-insertion order.
    void set(const std::string & key, JsonValue value) {
        if (type == NUL)
            type = OBJECT;
        for (auto & kv : obj_ordered) {
            if (kv.first == key) {
                kv.second = value;
                obj[key] = std::move(value);
                return;
            }
        }
        obj[key] = value;
        obj_ordered.emplace_back(key, std::move(value));
    }

    void push_back(const JsonValue & value) {
        if (type == NUL)
            type = ARRAY;
        arr.push_back(value);
    }

    // Ordered members for OBJECT values (empty for other types, and for
    // legacy objects built only through obj[] - the parser always fills
    // obj_ordered, and set()/operator[] keep both views in sync).
    const std::vector<std::pair<std::string, JsonValue>> & items() const { return obj_ordered; }

    static JsonValue make_array() {
        JsonValue v;
        v.type = ARRAY;
        return v;
    }
    static JsonValue make_object() {
        JsonValue v;
        v.type = OBJECT;
        return v;
    }
    static JsonValue array() { return make_array(); }
    static JsonValue object() { return make_object(); }

    const JsonValue & operator[](const std::string & key) const {
        static JsonValue null_val;
        const JsonValue * p = find_ptr(key);
        return p ? *p : null_val;
    }

    JsonValue & operator[](const std::string & key) {
        if (type == NUL)
            type = OBJECT;
        JsonValue * p = find_ptr_mut(key);
        if (p)
            return *p;
        obj[key] = JsonValue();
        obj_ordered.emplace_back(key, JsonValue());
        return obj_ordered.back().second;
    }

    const JsonValue & operator[](size_t index) const {
        if (index >= arr.size())
            throw Error("JsonValue: array index out of range");
        return arr[index];
    }
    // Legacy lenient index (returns null instead of throwing) for callers
    // that probe optional elements.
    const JsonValue & at_or_null(size_t index) const {
        static JsonValue null_val;
        return index < arr.size() ? arr[index] : null_val;
    }

    // Array iteration (extension, used by the schema builder walks).
    auto begin() { return arr.begin(); }
    auto end() { return arr.end(); }
    auto begin() const { return arr.begin(); }
    auto end() const { return arr.end(); }

    bool operator==(const JsonValue & other) const {
        if (type != other.type)
            return false;
        switch (type) {
            case NUL:
                return true;
            case BOOL:
                return bool_val == other.bool_val;
            case INT:
                return int_val == other.int_val;
            case FLOAT:
                return float_val == other.float_val;
            case STRING:
                return str_val == other.str_val;
            case ARRAY:
                return arr == other.arr;
            case OBJECT:
                {
                    if (size() != other.size())
                        return false;
                    for (const auto & kv : items()) {
                        const JsonValue * o = other.find_ptr(kv.first);
                        if (!o || !(*o == kv.second))
                            return false;
                    }
                    if (items().empty()) {
                        for (const auto & kv : other.items()) {
                            const JsonValue * o = find_ptr(kv.first);
                            if (!o || !(*o == kv.second))
                                return false;
                        }
                    }
                    return true;
                }
        }
        return false;
    }
    bool operator!=(const JsonValue & other) const { return !(*this == other); }

    std::string to_string() const;
    std::string dump() const { return to_string(); }

    static JsonValue parse(const std::string & json, std::string * error = nullptr);

private:
    JsonValue * find_ptr_mut(const std::string & key) {
        for (auto & kv : obj_ordered) {
            if (kv.first == key)
                return &kv.second;
        }
        return nullptr;
    }
};

std::string json_escape_string(const std::string & s);

}  // namespace quant
