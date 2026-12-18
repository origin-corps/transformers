// test_jinja_fixes.cpp - Targeted proof for the engine TODO completion slice
// (docs/engine-todo-census.md). Covers the host-verifiable implemented jinja
// clusters: UTF-8 codepoint iteration/indexing/slicing, whitespace
// split/rsplit, case_sensitive sort/min/max/unique, array/tuple repetition,
// comment whitespace control, and the circular-reference depth guard.
#include "quant/test.h"

#include "fusion/common/jinja/lexer.h"
#include "fusion/common/jinja/parser.h"
#include "fusion/common/jinja/runtime.h"
#include "fusion/common/jinja/value.h"

#include <string>
#include <utility>
#include <vector>

using namespace fusion_jinja;

// Render a template to its final string output.
static std::string render(const std::string & tmpl,
                          const std::vector<std::pair<std::string, value>> & vars = {}) {
    lexer lx;
    const auto lex = lx.tokenize(tmpl);
    const auto prog = parse_from_tokens(lex);
    context ctx(tmpl);
    for (const auto & kv : vars) {
        ctx.set_val(kv.first, kv.second);
    }
    runtime rt(ctx);
    const auto parts = rt.execute(prog);
    return runtime::gather_string_parts(parts)->as_string().str();
}

// Evaluate a single-expression template and return the value, so tests can
// assert on the real result (array/tuple structure) instead of the flattened
// string rendering used for template output.
static value eval_expr(const std::string & tmpl,
                       const std::vector<std::pair<std::string, value>> & vars = {}) {
    lexer lx;
    const auto lex = lx.tokenize(tmpl);
    const auto prog = parse_from_tokens(lex);
    context ctx(tmpl);
    for (const auto & kv : vars) {
        ctx.set_val(kv.first, kv.second);
    }
    runtime rt(ctx);
    const auto parts = rt.execute(prog);
    return parts->as_array().at(0);
}

static std::string repr(const std::string & tmpl,
                        const std::vector<std::pair<std::string, value>> & vars = {}) {
    return value_to_string_repr(eval_expr(tmpl, vars));
}

static std::string as_str(const std::string & tmpl,
                          const std::vector<std::pair<std::string, value>> & vars = {}) {
    return eval_expr(tmpl, vars)->as_string().str();
}

static value str_val(const std::string & s) {
    return mk_val<value_string>(s);
}

static value arr_val(std::initializer_list<value> items) {
    return mk_val<value_array>(std::vector<value>(items));
}

int main() {
    TEST_SUITE("Jinja TODO Fixes");

    // "a" + U+00E9 (2 bytes) + U+4E2D (3 bytes) + "b": 4 codepoints, 7 bytes.
    const std::string uni = "a\xC3\xA9\xE4\xB8\xAD" "b";

    // UTF-8 codepoint iteration in for loops.
    TEST_CHECK(render("{% for c in s %}[{{ c }}]{% endfor %}", {{"s", str_val(uni)}}) ==
                   "[a][\xC3\xA9][\xE4\xB8\xAD][b]",
               "for-loop string iteration is codepoint-based");

    // UTF-8 codepoint indexing (positive and negative).
    TEST_CHECK(as_str("{{ s[0] }}", {{"s", str_val(uni)}}) == "a", "string index 0");
    TEST_CHECK(as_str("{{ s[1] }}", {{"s", str_val(uni)}}) == "\xC3\xA9", "string index 1 is one codepoint");
    TEST_CHECK(as_str("{{ s[2] }}", {{"s", str_val(uni)}}) == "\xE4\xB8\xAD", "string index 2 is one codepoint");
    TEST_CHECK(as_str("{{ s[-1] }}", {{"s", str_val(uni)}}) == "b", "string index -1");
    TEST_CHECK(as_str("{{ s[-4] }}", {{"s", str_val(uni)}}) == "a", "string index -4");

    // UTF-8 codepoint slicing.
    TEST_CHECK(as_str("{{ s.slice(1, 3) }}", {{"s", str_val(uni)}}) == "\xC3\xA9\xE4\xB8\xAD",
               "string slice(1, 3) by codepoints");
    TEST_CHECK(as_str("{{ s.slice(0, 2) }}", {{"s", str_val(uni)}}) == "a\xC3\xA9",
               "string slice(0, 2) by codepoints");

    // Array/tuple repetition.
    TEST_CHECK(repr("{{ [1, 2] * 3 }}") == "[1, 2, 1, 2, 1, 2]", "array repetition [1, 2] * 3");
    TEST_CHECK(repr("{{ 2 * [7] }}") == "[7, 7]", "array repetition 2 * [7]");
    TEST_CHECK(repr("{{ [1] * 0 }}") == "[]", "array repetition by zero is empty");
    TEST_CHECK(repr("{{ (1, 2) * 2 }}") == "(1, 2, 1, 2)", "tuple repetition keeps tuple type");

    // Whitespace split/rsplit (no separator argument).
    TEST_CHECK(repr("{{ s.split() }}", {{"s", str_val("  a  b c ")}}) == "['a', 'b', 'c']",
               "split() whitespace runs");
    TEST_CHECK(repr("{{ s.split(none, 1) }}", {{"s", str_val("a b  c")}}) == "['a', 'b  c']",
               "split(none, 1) keeps remainder whitespace");
    TEST_CHECK(repr("{{ s.rsplit(none, 1) }}", {{"s", str_val("a b  c")}}) == "['a b', 'c']",
               "rsplit(none, 1) keeps head whitespace");
    TEST_CHECK(repr("{{ s.rsplit() }}", {{"s", str_val(" a b ")}}) == "['a', 'b']",
               "rsplit() whitespace runs");
    TEST_CHECK(repr("{{ s.split() }}", {{"s", str_val("   ")}}) == "[]",
               "split() of all-whitespace is empty");

    // case_sensitive honored by sort/min/max/unique (default: insensitive).
    const value ba = arr_val({str_val("B"), str_val("a")});
    TEST_CHECK(repr("{{ arr | sort }}", {{"arr", ba}}) == "['a', 'B']", "sort default case-insensitive");
    TEST_CHECK(repr("{{ arr | sort(true) }}", {{"arr", ba}}) == "['B', 'a']", "sort case_sensitive=true");
    TEST_CHECK(repr("{{ arr | min }}", {{"arr", ba}}) == "'a'", "min default case-insensitive");
    TEST_CHECK(repr("{{ arr | min(true) }}", {{"arr", ba}}) == "'B'", "min case_sensitive=true");
    TEST_CHECK(repr("{{ arr | max }}", {{"arr", ba}}) == "'B'", "max default case-insensitive");
    TEST_CHECK(repr("{{ arr | max(true) }}", {{"arr", ba}}) == "'a'", "max case_sensitive=true");
    const value aab = arr_val({str_val("A"), str_val("a"), str_val("B")});
    TEST_CHECK(repr("{{ arr | unique }}", {{"arr", aab}}) == "['A', 'B']", "unique default case-insensitive");
    TEST_CHECK(repr("{{ arr | unique(true) }}", {{"arr", aab}}) == "['A', 'a', 'B']",
               "unique case_sensitive=true");

    // dictsort case_sensitive.
    {
        auto obj = mk_val<value_object>();
        obj->insert("B", mk_val<value_int>(1));
        obj->insert("a", mk_val<value_int>(2));
        TEST_CHECK(repr("{{ obj | dictsort }}", {{"obj", obj}}) == "{'a': 2, 'B': 1}",
                   "dictsort default case-insensitive");
        TEST_CHECK(repr("{{ obj | dictsort(true) }}", {{"obj", obj}}) == "{'B': 1, 'a': 2}",
                   "dictsort case_sensitive=true (ASCII order B < a)");
    }

    // Comment whitespace control ({#- / -#}).
    TEST_CHECK(render("a  {#- c #}  b") == "a  b", "comment lstrip marker rstrips preceding text");
    TEST_CHECK(render("a  {# c -#}  b") == "a  b", "comment rstrip marker lstrips following text");
    TEST_CHECK(render("a {# c #} b") == "a  b", "plain comment keeps surrounding spaces");

    // Circular-reference depth guard: self-referential array must throw, not hang.
    {
        auto self = mk_val<value_array>();
        self->push_back(self);
        bool threw = false;
        try {
            (void) render("{{ x }}", {{"x", self}});
        } catch (const std::exception &) {
            threw = true;
        }
        TEST_CHECK(threw, "self-referential array render throws instead of recursing forever");

        bool threw_repr = false;
        try {
            (void) value_to_string_repr(self);
        } catch (const std::exception &) {
            threw_repr = true;
        }
        TEST_CHECK(threw_repr, "value_to_string_repr depth guard throws on circular value");

        // Break the shared_ptr cycle so LeakSanitizer does not report the fixture.
        self->val_arr.clear();
    }

    // strftime_now: fixed-epoch formatting + long-format buffer growth (E-013).
    {
        const std::time_t fixed = 1704164645; // 2024-01-02 03:04:05 UTC (localtime in expect via same CRT)
        auto render_at = [&](const std::string & tmpl) {
            lexer lx;
            const auto lex = lx.tokenize(tmpl);
            const auto prog = parse_from_tokens(lex);
            context ctx(tmpl);
            ctx.current_time = fixed;
            runtime rt(ctx);
            const auto parts = rt.execute(prog);
            return runtime::gather_string_parts(parts)->as_string().str();
        };
        auto expect_crt = [&](const char * fmt) {
            char buf[1024];
            const std::tm * tm = std::localtime(&fixed);
            const size_t n = std::strftime(buf, sizeof(buf), fmt, tm);
            return std::string(buf, n);
        };
        TEST_CHECK(render_at("{{ strftime_now('%Y-%m-%d %H:%M:%S') }}") == expect_crt("%Y-%m-%d %H:%M:%S"),
                   "strftime_now formats fixed epoch");
        TEST_CHECK(render_at("{{ strftime_now('%a %b %e %Y') }}") == expect_crt("%a %b %e %Y"),
                   "strftime_now weekday/month specifiers");
        TEST_CHECK(render_at("{{ strftime_now('') }}").empty(), "strftime_now empty format is empty");

        const std::string long_fmt(500, 'x'); // > old 100-byte buffer
        TEST_CHECK(render_at("{{ strftime_now('" + long_fmt + "') }}") == long_fmt,
                   "strftime_now long format grows buffer");
    }

    // None renders as "None" (E-002).
    TEST_CHECK(render("{{ none }}") == "None", "{{ none }} renders as None");
    TEST_CHECK(render("x={{ v }}", {{"v", mk_val<value_none>()}}) == "x=None",
               "none variable renders as None");

    return ::quant::test::TestRunner::instance().report();
}
