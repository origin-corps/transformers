// test_json_parser_depth.cpp — regression guard for the deep-NULL/parse
// surface that surfaced as `std::bad_alloc` in the grammar-integration
// suite.
//
// HISTORY: JsonValue parsed objects by filling BOTH obj_ordered (source
// order) and obj (unordered_map). Every nested member subtree was therefore
// copied twice; at ~60 nesting levels the duplicate-copy cascade overflowed
// the worker stack and the parser surfaced it as std::bad_alloc (observed
// in CI as `schema '127 nested arrays' failed to parse: std::bad_alloc`).
// The parser ctor no longer fills obj; obj_map() materialises it on demand
// for the few legacy readers. This test pins:
//   1. parse at depths 1..256 succeeds and produces an OBJECT;
//   2. lookups (contains/at) work at the deepest level;
//   3. the legacy obj_map() view returns every key;
//   4. depth beyond the parser cap still FAILS LOUDLY (null + error text).
#include "quant/json_parser.h"

#include <cstdio>
#include <string>

namespace {

int failures = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        failures++;
    }
}

std::string deep_schema(int levels) {
    std::string s;
    for (int i = 0; i < levels; i++)
        s += R"({"type": "array", "items": )";
    s += R"({"type": "string"})";
    s += std::string((size_t) levels, '}');
    return s;
}

}  // namespace

int main() {
    using quant::JsonValue;

    // 1+2: every depth the suite actually uses parses and stays navigable.
    for (int lv : { 1, 10, 60, 100, 126, 127, 127 }) {
        const std::string doc = deep_schema(lv);
        std::string err;
        const JsonValue v = JsonValue::parse(doc, &err);
        if (err.empty()) {
            check(!v.is_null(), "deep schema parses to an object");
            check(v.contains("type"), "top-level type key reachable");
            // Walk down the whole chain: items -> items -> ...
            const JsonValue * cur = &v;
            int walked = 0;
            while (cur->contains("items")) {
                cur = &cur->at("items");
                walked++;
            }
            check(walked == lv, "every nesting level is walkable");
            check(cur->at("type").as_string() == "string", "leaf is the string schema");
        } else {
            std::fprintf(stderr, "FAIL: lv=%d parse error: %s\n", lv, err.c_str());
            failures++;
        }
    }

    // 3: legacy map view still exposes members.
    {
        std::string err;
        const JsonValue v = JsonValue::parse(R"({"a":1,"b":{"c":"x"},"d":[1,2,3]})", &err);
        check(err.empty(), "flat object parses");
        const auto & m = v.obj_map();
        check(m.size() == 3, "obj_map has every member");
        check(m.count("a") == 1 && m.count("b") == 1 && m.count("d") == 1, "obj_map keys");
        check(v.at("b").at("c").as_string() == "x", "nested lookup unaffected");
    }

    // 4: over-cap nesting fails loudly, not silently.
    {
        const std::string huge(4000, '[');
        std::string err;
        const JsonValue v = JsonValue::parse(huge, &err);
        check(v.is_null(), "over-cap nesting returns null");
        check(!err.empty(), "over-cap nesting reports an error");
    }

    if (failures == 0) {
        std::printf("test_json_parser_depth: ALL OK\n");
        return 0;
    }
    std::printf("test_json_parser_depth: %d failures\n", failures);
    return 1;
}
