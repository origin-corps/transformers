// SPDX-License-Identifier: Apache-2.0
// Fusion change notice: new Fusion-authored smoke test for fusion-common.
// Covers: fusion_json ordered keys + dump + parse round-trip, jinja chat
// template apply on a tiny template, arg parse smoke (params_parse ->
// map), schema->GBNF text generation. Exits non-zero on any failure.

#include "fusion/common/fusion_arg.h"
#include "fusion/common/fusion_sampler.h"
#include "fusion/common/fusion_chat.h"
#include "fusion/common/fusion_json.h"
#include "fusion/common/fusion_json_schema.h"
#include "fusion/common/fusion_schema_grammar.h"
#include "fusion/common/jinja/value.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>

static int failures = 0;
#define CHECK(cond) do { \
    if (!(cond)) { ++failures; printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
    else { printf("ok: %s\n", #cond); } \
} while (0)

int main() {
    // --- fusion_json: ordered keys, dump, parse round-trip ---
    {
        auto j = fusion_json::parse(R"({"b": 1, "a": [1, 2, 3], "c": {"x": true}})");
        CHECK(j.is_object());
        CHECK(j.size() == 3);
        // insertion order preserved: b, a, c
        std::string keys;
        for (const auto & [k, v] : j.items()) { (void) v; keys += k; keys += ","; }
        CHECK(keys == "b,a,c,");
        CHECK(j.at("b").get<int>() == 1);
        CHECK(j.at("a").size() == 3);
        CHECK(j.at("a").at(1).get<int>() == 2);
        CHECK(j.at("c").at("x").get<bool>() == true);
        std::string dumped = j.dump();
        CHECK(dumped.find("\"b\":1") != std::string::npos ||
              dumped.find("\"b\": 1") != std::string::npos);
        auto j2 = fusion_json::parse(dumped);
        CHECK(j2 == j.at("b").get<int>() || j2.at("a").size() == 3);
        // build + dump
        fusion_json built = fusion_json::object({{"z", fusion_json(42)}, {"y", fusion_json(std::string("hi"))}});
        CHECK(built.dump().find("\"z\":42") != std::string::npos);
        printf("json dump: %s\n", dumped.c_str());
    }

    // --- jinja chat template apply on a tiny template ---
    {
        const std::string tmpl =
            "{% for message in messages %}{{ message.role }}: {{ message.content }}\n{% endfor %}"
            "{% if add_generation_prompt %}assistant:{% endif %}";
        auto tmpls = fusion_chat_templates_init(tmpl);
        CHECK(tmpls != nullptr);
        CHECK(fusion_chat_verify_template(tmpl, true));
        fusion_chat_templates_inputs inputs;
        inputs.messages = {
            {"system", "You are helpful.", {}, {}, "", "", "", ""},
            {"user", "Hello", {}, {}, "", "", "", ""},
        };
        inputs.add_generation_prompt = true;
        inputs.use_jinja = true;
        auto params = fusion_chat_templates_apply(tmpls.get(), inputs);
        std::string prompt = params.prompt.str();
        printf("rendered prompt:\n%s\n", prompt.c_str());
        CHECK(prompt.find("system: You are helpful.") != std::string::npos);
        CHECK(prompt.find("user: Hello") != std::string::npos);
        CHECK(prompt.find("assistant:") != std::string::npos);
        CHECK(params.generation_prompt.find("assistant:") != std::string::npos);
    }

    // --- jinja scalar/container comparison + float rendering ---
    {
        using fusion_jinja::mk_val;
        using fusion_jinja::value;
        using fusion_jinja::value_array;
        using fusion_jinja::value_compare;
        using fusion_jinja::value_compare_op;
        using fusion_jinja::value_int;
        using fusion_jinja::value_none;
        using fusion_jinja::value_object;

        value none = mk_val<value_none>();
        value one = mk_val<value_int>(1);
        value array = mk_val<value_array>();
        value object = mk_val<value_object>();

        CHECK(value_compare(none, none, value_compare_op::eq));
        CHECK(!value_compare(none, none, value_compare_op::ne));
        CHECK(value_compare(none, one, value_compare_op::ne));
        CHECK(!value_compare(none, one, value_compare_op::eq));
        CHECK(value_compare(array, mk_val<value_array>(), value_compare_op::eq));
        CHECK(!value_compare(array, mk_val<value_array>(), value_compare_op::ne));
        CHECK(value_compare(object, mk_val<value_object>(), value_compare_op::eq));
        CHECK(!value_compare(object, mk_val<value_object>(), value_compare_op::ne));

        CHECK(mk_val<fusion_jinja::value_float>(5e-7)->as_string().str() == "5e-07");
        CHECK(mk_val<fusion_jinja::value_float>(40.6892494)->as_string().str() == "40.6892494");
        CHECK(mk_val<fusion_jinja::value_float>(0.30000000000000004)->as_string().str() == "0.30000000000000004");
        CHECK(mk_val<fusion_jinja::value_float>(1.0)->as_string().str() == "1.0");
        CHECK(mk_val<fusion_jinja::value_float>(-0.0)->as_string().str() == "-0.0");
    }

    // --- json-schema oneOf/anyOf with root properties ---
    {
        auto doc_one = fusion_chat_schema_from_json(fusion_json::parse(
            R"({"type":"object","properties":{"entity_id":{"type":"string"},"document_id":{"type":"string"}},"additionalProperties":false,"oneOf":[{"required":["entity_id"]},{"required":["document_id"]}]})"));
        CHECK(doc_one.root->kind() == fusion_chat_schema::KIND_OBJECT);
        if (doc_one.root->kind() == fusion_chat_schema::KIND_OBJECT) {
            CHECK(static_cast<const fusion_chat_schema_object &>(*doc_one.root).properties.size() == 2);
        }

        auto doc_any = fusion_chat_schema_from_json(fusion_json::parse(
            R"({"properties":{"a":{"type":"string"}},"anyOf":[{"required":["a"]}]})"));
        CHECK(doc_any.root->kind() == fusion_chat_schema::KIND_OBJECT);
        if (doc_any.root->kind() == fusion_chat_schema::KIND_OBJECT) {
            CHECK(static_cast<const fusion_chat_schema_object &>(*doc_any.root).properties.size() == 1);
        }
    }

    // --- arg parse smoke ---
    {
        fusion_params params;
        params.model.path = "dummy.gguf"; // skip download-require path check via SERVER example
        const char * argv[] = {"prog", "--host", "127.0.0.1", "--port", "18099",
                               "-c", "512", "--temp", "0.7", "-t", "2", nullptr};
        int argc = 0; while (argv[argc] != nullptr) ++argc;
        bool ok = fusion_params_parse(argc, const_cast<char **>(argv), params, FUSION_EXAMPLE_SERVER);
        CHECK(ok);
        CHECK(params.port == 18099);
        CHECK(params.n_ctx == 512);
        CHECK(params.cpuparams.n_threads == 2);
        CHECK(params.sampling.temp == 0.7f);
        CHECK(params.hostnames.size() == 1 && params.hostnames[0] == "127.0.0.1");

        // to_map smoke
        std::map<fusion_arg, std::string> out_map;
        const char * argv2[] = {"prog", "--port", "1234", nullptr};
        int argc2 = 0; while (argv2[argc2] != nullptr) ++argc2;
        CHECK(fusion_params_to_map(argc2, const_cast<char **>(argv2), FUSION_EXAMPLE_SERVER, out_map));
        CHECK(!out_map.empty());
        bool found_port = false;
        for (const auto & [opt, val] : out_map) {
            (void) opt;
            if (val == "1234") found_port = true;
        }
        CHECK(found_port);
    }

    // --- GGUF sampling-meta ingestion (fusion_init_sampler_from_model) ---
    {
        std::map<std::string, std::string> meta = {
            {"general.sampling.temp",     "0.42"},
            {"general.sampling.top_k",    "7"},
            {"general.sampling.top_p",    "0.9"},
            {"general.sampling.sequence", "top-k;temperature;min-p"},
            {"general.sampling.min_p",    "abc"}, // invalid: must be ignored
        };
        auto reader = [&meta](const char * key, char * buf, size_t size) -> int32_t {
            auto it = meta.find(key);
            if (it == meta.end()) {
                if (size > 0) { buf[0] = '\0'; }
                return 0;
            }
            const size_t n = std::min(it->second.size(), size - 1);
            std::memcpy(buf, it->second.data(), n);
            buf[n] = '\0';
            return (int32_t) n;
        };

        fusion_params_sampling sp;
        fusion_init_sampler_from_model(sp, reader);
        CHECK(sp.temp == 0.42f);
        CHECK(sp.top_k == 7);
        CHECK(sp.top_p == 0.9f);
        CHECK(sp.min_p == 0.05f); // invalid meta value ignored (default kept)
        CHECK(sp.samplers.size() == 3);
        if (sp.samplers.size() == 3) {
            CHECK(sp.samplers[0] == FUSION_SAMPLER_TYPE_TOP_K);
            CHECK(sp.samplers[1] == FUSION_SAMPLER_TYPE_TEMPERATURE);
            CHECK(sp.samplers[2] == FUSION_SAMPLER_TYPE_MIN_P);
        }

        // User-set fields win over meta (user_sampling_config gates).
        fusion_params_sampling sp2;
        sp2.temp  = 0.7f;
        sp2.top_k = 99;
        sp2.user_sampling_config = FUSION_PARAMS_SAMPLING_CONFIG_TEMP | FUSION_PARAMS_SAMPLING_CONFIG_TOP_K;
        fusion_init_sampler_from_model(sp2, reader);
        CHECK(sp2.temp == 0.7f);
        CHECK(sp2.top_k == 99);
        CHECK(sp2.top_p == 0.9f); // ungated field still applied
    }

    // --- schema -> GBNF text generation ---
    {
        auto schema = fusion_json::parse(R"({"type":"object","properties":{"name":{"type":"string"},"n":{"type":"integer"}},"required":["name"]})");
        std::string gbnf = fusion_schema_to_grammar(schema);
        printf("gbnf:\n%s\n", gbnf.c_str());
        CHECK(!gbnf.empty());
        CHECK(gbnf.find("root") != std::string::npos);
    }

    if (failures != 0) {
        printf("test_fusion_common: %d FAILURES\n", failures);
        return 1;
    }
    printf("test_fusion_common: ALL OK\n");
    return 0;
}
