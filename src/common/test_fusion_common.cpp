// SPDX-License-Identifier: Apache-2.0
// Fusion change notice: new Fusion-authored smoke test for fusion-common.
// Covers: fusion_json ordered keys + dump + parse round-trip, jinja chat
// template apply on a tiny template, arg parse smoke (params_parse ->
// map), schema->GBNF text generation. Exits non-zero on any failure.

#include "fusion/common/fusion_arg.h"
#include "fusion/common/fusion_chat.h"
#include "fusion/common/fusion_json.h"
#include "fusion/common/fusion_schema_grammar.h"

#include <cstdio>
#include <cstring>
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
