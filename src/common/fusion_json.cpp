// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/json.cpp @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// Core assert macro replaced by the Fusion assert; the wrapped library is included here only (PRIVATE).
#include "fusion/common/fusion_json.h"


#include "fusion/common/fusion_core_seam.h"
#define JSON_ASSERT FUSION_ASSERT
#include <nlohmann/json.hpp>

#include <iterator>
#include <new>
#include <set>
#include <unordered_map>
#include <vector>

using nlohmann::ordered_json;

// a fusion_json is the backing value, so any value of a tree can be used as a fusion_json
static_assert(sizeof(ordered_json)  <= sizeof(fusion_json),  "fusion_json storage is too small");
static_assert(alignof(ordered_json) <= alignof(fusion_json), "fusion_json alignment is too weak");

// runs fn and gives every error of the backing library as a fusion_json_error
template <typename F>
static decltype(auto) guard(F && fn) {
    try {
        return fn();
    } catch (const ordered_json::exception & e) {
        throw fusion_json_error(e.what());
    }
}

static ordered_json & as_json(fusion_json * self) {
    return *reinterpret_cast<ordered_json *>(self);
}

static const ordered_json & as_json(const fusion_json * self) {
    return *reinterpret_cast<const ordered_json *>(self);
}

static fusion_json & as_common(ordered_json & json) {
    return *reinterpret_cast<fusion_json *>(&json);
}

static const fusion_json & as_common(const ordered_json & json) {
    return *reinterpret_cast<const fusion_json *>(&json);
}

static ordered_json to_json(const fusion_json_value & val) {
    switch (val.type) {
        case fusion_json_value::VAL_NULL:   return nullptr;
        case fusion_json_value::VAL_BOOL:   return val.val_bool;
        case fusion_json_value::VAL_INT:    return val.val_int;
        case fusion_json_value::VAL_UINT:   return val.val_uint;
        case fusion_json_value::VAL_DOUBLE: return val.val_double;
        case fusion_json_value::VAL_STRING: return val.val_string;
        case fusion_json_value::VAL_JSON:
            // one owner means no one else can see this tree, so it is safe to move it out
            // note: this makes a value single use, same as the json_ref of the backing library
            if (val.val_json.use_count() == 1) {
                return std::move(as_json(val.val_json.get()));
            }
            return as_json(val.val_json.get());
    }

    return nullptr;
}

fusion_json_value::fusion_json_value(const char * val) {
    if (val) {
        type       = VAL_STRING;
        val_string = val;
    } else {
        type = VAL_NULL;
    }
}

fusion_json_value::fusion_json_value(const fusion_json & val) :
    type(VAL_JSON), val_json(std::make_shared<fusion_json>(val)) {}

fusion_json_value::fusion_json_value(fusion_json && val) :
    type(VAL_JSON), val_json(std::make_shared<fusion_json>(std::move(val))) {}

// the ctors and get<T>() below are explicit specializations, giving strong symbols
// an explicit instantiation is a weak symbol, dropped by some LTO builds (clang-cl)
template <typename T>
static std::shared_ptr<fusion_json> set_json(const std::set<T> & vals) {
    fusion_json out = fusion_json::array();

    for (const auto & val : vals) {
        out.push_back(val);
    }

    return std::make_shared<fusion_json>(std::move(out));
}

// a set value is usable only for the types below
#define FUSION_JSON_SET(...) template <> fusion_json_value::fusion_json_value(const std::set<__VA_ARGS__> & vals) : type(VAL_JSON), val_json(set_json(vals)) {}

FUSION_JSON_SET(int)
FUSION_JSON_SET(std::string)

#undef FUSION_JSON_SET

template <typename T>
static std::shared_ptr<fusion_json> map_json(const T & vals) {
    fusion_json out = fusion_json::object();

    for (const auto & val : vals) {
        out.set({ val.first, val.second });
    }

    return std::make_shared<fusion_json>(std::move(out));
}

// a map value is usable only for the types below
#define FUSION_JSON_MAP(...) template <> fusion_json_value::fusion_json_value(const std::map<std::string, __VA_ARGS__> & vals) : type(VAL_JSON), val_json(map_json(vals)) {}

FUSION_JSON_MAP(bool)
FUSION_JSON_MAP(std::string)

#undef FUSION_JSON_MAP

// an unordered map value is usable only for the types below
#define FUSION_JSON_UMAP(...) template <> fusion_json_value::fusion_json_value(const std::unordered_map<std::string, __VA_ARGS__> & vals) : type(VAL_JSON), val_json(map_json(vals)) {}

FUSION_JSON_UMAP(size_t)

#undef FUSION_JSON_UMAP

template <typename T>
static std::shared_ptr<fusion_json> vec_json(const std::vector<T> & vals) {
    fusion_json out = fusion_json::array();

    for (const auto & val : vals) {
        out.push_back(val);
    }

    return std::make_shared<fusion_json>(std::move(out));
}

// a vector value is usable only for the types below
// note: std::vector<bool> is not here, its proxy reference does not convert
#define FUSION_JSON_VEC(...) template <> fusion_json_value::fusion_json_value(const std::vector<__VA_ARGS__> & vals) : type(VAL_JSON), val_json(vec_json(vals)) {}

FUSION_JSON_VEC(int)
FUSION_JSON_VEC(unsigned char)
FUSION_JSON_VEC(unsigned int)
FUSION_JSON_VEC(long)
FUSION_JSON_VEC(unsigned long)
FUSION_JSON_VEC(long long)
FUSION_JSON_VEC(unsigned long long)
FUSION_JSON_VEC(float)
FUSION_JSON_VEC(double)
FUSION_JSON_VEC(std::string)
FUSION_JSON_VEC(std::vector<float>)
FUSION_JSON_VEC(fusion_json)

#undef FUSION_JSON_VEC

fusion_json_value::fusion_json_value(std::initializer_list<fusion_json_item> items) :
    type(VAL_JSON), val_json(std::make_shared<fusion_json>(items)) {}

// null, same as the backing library
// operator[] turns it into an object, push_back() into an array
fusion_json::fusion_json() {
    new (storage) ordered_json();
}

fusion_json::fusion_json(const fusion_json & other) {
    new (storage) ordered_json(as_json(&other));
}

fusion_json::fusion_json(fusion_json && other) noexcept {
    new (storage) ordered_json(std::move(as_json(&other)));
}

fusion_json::fusion_json(std::initializer_list<fusion_json_item> items) {
    new (storage) ordered_json(ordered_json::object());

    for (const auto & item : items) {
        set(item);
    }
}

fusion_json::fusion_json(const fusion_json_value & val) {
    new (storage) ordered_json(to_json(val));
}

fusion_json::fusion_json(std::nullptr_t) {
    new (storage) ordered_json(nullptr);
}

fusion_json & fusion_json::operator=(fusion_json other) noexcept {
    as_json(this).swap(as_json(&other));

    return *this;
}

fusion_json::~fusion_json() {
    as_json(this).~basic_json();
}

fusion_json fusion_json::parse(const std::string & text) {
    try {
        // the assignment moves the parsed tree in, it does not copy
        fusion_json out;
        as_json(&out) = ordered_json::parse(text);
        return out;
    } catch (const std::exception & e) {
        throw fusion_json_error(e.what());
    }
}

fusion_json fusion_json::parse_no_throw(const std::string & text) {
    fusion_json out;
    as_json(&out) = ordered_json::parse(text, nullptr, false);
    return out;
}

bool fusion_json::is_discarded() const {
    return as_json(this).is_discarded();
}

fusion_json fusion_json::array() {
    fusion_json out;
    as_json(&out) = ordered_json::array();
    return out;
}

fusion_json fusion_json::array(std::initializer_list<fusion_json_value> vals) {
    fusion_json out;
    ordered_json & arr = as_json(&out);
    arr = ordered_json::array();

    for (const auto & val : vals) {
        arr.push_back(to_json(val));
    }

    return out;
}

fusion_json fusion_json::object() {
    fusion_json out;
    as_json(&out) = ordered_json::object();
    return out;
}

fusion_json fusion_json::object(std::initializer_list<fusion_json_item> items) {
    return fusion_json(items);
}

fusion_json fusion_json::make(const fusion_json_value & val) {
    return fusion_json(val);
}

bool fusion_json::is_null()           const { return as_json(this).is_null(); }
bool fusion_json::is_object()         const { return as_json(this).is_object(); }
bool fusion_json::is_array()          const { return as_json(this).is_array(); }
bool fusion_json::is_string()         const { return as_json(this).is_string(); }
bool fusion_json::is_boolean()        const { return as_json(this).is_boolean(); }
bool fusion_json::is_number()         const { return as_json(this).is_number(); }
bool fusion_json::is_number_integer() const { return as_json(this).is_number_integer(); }
bool fusion_json::is_number_float()   const { return as_json(this).is_number_float(); }

bool   fusion_json::empty() const { return as_json(this).empty(); }
size_t fusion_json::size()  const { return as_json(this).size(); }

bool fusion_json::contains(const std::string & key) const {
    return as_json(this).contains(key);
}

bool fusion_json::operator==(const fusion_json_value & val) const {
    // compare a tree in place, to_json() would copy it
    if (val.type == fusion_json_value::VAL_JSON) {
        return as_json(this) == as_json(val.val_json.get());
    }
    return as_json(this) == to_json(val);
}

bool fusion_json::operator!=(const fusion_json_value & val) const {
    return !(*this == val);
}

fusion_json       & fusion_json::at(const std::string & key)       { return guard([&]() -> fusion_json       & { return as_common(as_json(this).at(key)); }); }
const fusion_json & fusion_json::at(const std::string & key) const { return guard([&]() -> const fusion_json & { return as_common(as_json(this).at(key)); }); }
fusion_json       & fusion_json::at(size_t idx)                    { return guard([&]() -> fusion_json       & { return as_common(as_json(this).at(idx)); }); }
const fusion_json & fusion_json::at(size_t idx)              const { return guard([&]() -> const fusion_json & { return as_common(as_json(this).at(idx)); }); }

fusion_json       & fusion_json::operator[](const std::string & key)       { return guard([&]() -> fusion_json       & { return as_common(as_json(this)[key]); }); }
const fusion_json & fusion_json::operator[](const std::string & key) const { return guard([&]() -> const fusion_json & { return as_common(as_json(this).at(key)); }); }
fusion_json       & fusion_json::operator[](size_t idx)                    { return guard([&]() -> fusion_json       & { return as_common(as_json(this)[idx]); }); }
const fusion_json & fusion_json::operator[](size_t idx)              const { return guard([&]() -> const fusion_json & { return as_common(as_json(this).at(idx)); }); }

fusion_json       & fusion_json::front()       { return as_common(as_json(this).front()); }
const fusion_json & fusion_json::front() const { return as_common(as_json(this).front()); }
fusion_json       & fusion_json::back()        { return as_common(as_json(this).back()); }
const fusion_json & fusion_json::back()  const { return as_common(as_json(this).back()); }

void fusion_json::clear() {
    as_json(this).clear();
}

void fusion_json::erase(const std::string & key) {
    guard([&] { as_json(this).erase(key); });
}

void fusion_json::erase(size_t idx) {
    guard([&] { as_json(this).erase(idx); });
}

void fusion_json::assign(const fusion_json_value & val) {
    as_json(this) = to_json(val);
}

void fusion_json::set(const fusion_json_item & item) {
    guard([&] { as_json(this)[item.key] = to_json(item.val); });
}

void fusion_json::push_back(const fusion_json_value & val) {
    guard([&] { as_json(this).push_back(to_json(val)); });
}

void fusion_json::push_back(std::initializer_list<fusion_json_item> items) {
    fusion_json val(items);

    guard([&] { as_json(this).push_back(std::move(as_json(&val))); });
}

size_t fusion_json::count(const std::string & key) const {
    return as_json(this).count(key);
}

void fusion_json::insert(const fusion_json & vals) {
    guard([&] {
        ordered_json & self = as_json(this);

        self.insert(self.end(), as_json(&vals).begin(), as_json(&vals).end());
    });
}

std::string fusion_json::dump(int indent) const {
    return guard([&] { return as_json(this).dump(indent); });
}

std::string fusion_json::dump_safe(int indent) const {
    return as_json(this).dump(indent, ' ', false, ordered_json::error_handler_t::replace);
}

// an array is indexed directly, an object needs a walk from the start
fusion_json & fusion_json::iterator::operator*() const {
    return guard([&]() -> fusion_json & {
        ordered_json & j = as_json(node);

        if (j.is_object()) {
            return as_common(std::next(j.begin(), idx).value());
        }
        if (j.is_array()) {
            return as_common(j[idx]);
        }

        // a plain value gives itself once, same as the backing library
        return *node;
    });
}

std::string fusion_json::iterator::key() const {
    return guard([&] { return std::next(as_json(node).begin(), idx).key(); });
}

fusion_json::iterator fusion_json::begin() const {
    return iterator(const_cast<fusion_json *>(this), 0);
}

fusion_json::iterator fusion_json::end() const {
    return iterator(const_cast<fusion_json *>(this), size());
}

// the keys follow the backing library: the index for an array, "" for a plain value
fusion_json::items_view::entry fusion_json::items_view::iterator::operator*() const {
    return guard([&]() -> entry {
        ordered_json & j = as_json(node);

        if (j.is_object()) {
            auto it = std::next(j.begin(), idx);

            return { it.key(), as_common(it.value()) };
        }
        if (j.is_array()) {
            return { std::to_string(idx), as_common(j[idx]) };
        }

        return { std::string(), *node };
    });
}

fusion_json::items_view fusion_json::items() const {
    return items_view(const_cast<fusion_json *>(this), size());
}

// the backing library cannot build a fusion_json, so this one is just a copy
template <> fusion_json fusion_json::get<fusion_json>() const {
    return *this;
}

// get<T>() is usable only for the types below

#define FUSION_JSON_GET(...) template <> __VA_ARGS__ fusion_json::get<__VA_ARGS__>() const { return guard([&] { return as_json(this).get<__VA_ARGS__>(); }); }

FUSION_JSON_GET(bool)
FUSION_JSON_GET(int)
FUSION_JSON_GET(unsigned int)
FUSION_JSON_GET(long)
FUSION_JSON_GET(unsigned long)
FUSION_JSON_GET(long long)
FUSION_JSON_GET(unsigned long long)
FUSION_JSON_GET(float)
FUSION_JSON_GET(double)
FUSION_JSON_GET(std::string)
FUSION_JSON_GET(std::vector<float>)
FUSION_JSON_GET(std::vector<std::string>)
FUSION_JSON_GET(std::set<std::string>)
FUSION_JSON_GET(std::vector<int>)
FUSION_JSON_GET(std::vector<size_t>)
FUSION_JSON_GET(std::unordered_map<std::string, size_t>)

#undef FUSION_JSON_GET

// must stay below the get<std::string> specialization
fusion_json::operator std::string() const {
    return get<std::string>();
}

std::string fusion_json::value(const std::string & key, const char * def) const {
    return contains(key) ? at(key).get<std::string>() : std::string(def);
}
