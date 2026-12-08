// test_preset_env.cpp - Proof for fusion_preset::to_env() (engine marker
// round 2, E-001 in docs/engine-todo-census.md): options with an env name
// export env->value; options without one are omitted.
#include "quant/test.h"

#include "fusion/common/fusion_preset.h"

#include <string>

static fusion_arg make_arg(const char * arg, const char * env) {
    fusion_arg a;
    a.args = {arg};
    a.env  = env;
    return a;
}

int main() {
    TEST_SUITE("Preset to_env");

    fusion_preset preset;
    preset.name = "test";

    preset.options[make_arg("--model", "LLAMA_ARG_MODEL")]     = "model.gguf";
    preset.options[make_arg("--ctx-size", "LLAMA_ARG_CTX_SIZE")] = "4096";
    preset.options[make_arg("--verbose", nullptr)] = "1"; // no env name: omitted below

    const auto envs = preset.to_env();

    TEST_CHECK(envs.size() == 2, "to_env exports only options with an env name");
    TEST_CHECK(envs.count("LLAMA_ARG_MODEL") && envs.at("LLAMA_ARG_MODEL") == "model.gguf",
               "LLAMA_ARG_MODEL exported");
    TEST_CHECK(envs.count("LLAMA_ARG_CTX_SIZE") && envs.at("LLAMA_ARG_CTX_SIZE") == "4096",
               "LLAMA_ARG_CTX_SIZE exported");

    // empty preset -> empty map (no crash, no invented entries)
    fusion_preset empty;
    TEST_CHECK(empty.to_env().empty(), "empty preset yields empty env map");

    // to_args falsey-flag behavior (E-012, deliberate): with a negative arg
    // the negative form is emitted; without one the flag is skipped silently.
    {
        fusion_preset p;
        fusion_arg with_neg;
        with_neg.args     = {"--verbose"};
        with_neg.args_neg = {"--no-verbose"};
        p.options[with_neg] = "false";
        const auto args = p.to_args();
        TEST_CHECK(args.size() == 1 && args[0] == "--no-verbose",
                   "falsey flag with negative arg emits the negative form");
    }
    {
        fusion_preset p;
        fusion_arg no_neg;
        no_neg.args = {"--verbose"};
        p.options[no_neg] = "false";
        TEST_CHECK(p.to_args().empty(), "falsey flag without negative arg is skipped");
    }
    {
        fusion_preset p;
        fusion_arg flag;
        flag.args = {"--verbose"};
        p.options[flag] = "true";
        const auto args = p.to_args();
        TEST_CHECK(args.size() == 1 && args[0] == "--verbose", "truthy flag is emitted");
    }

    return ::quant::test::TestRunner::instance().report();
}
