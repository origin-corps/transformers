// test_docker_cache_list.cpp - Proof for the docker manifest sidecar
// listing (engine marker round 8, E-011 in docs/engine-todo-census.md):
// a flat cache .gguf plus its .docker.json sidecar appears in
// fusion_list_cached_models(), and resolves offline by repo:tag.
#include "quant/test.h"

#include "fusion/common/fusion_download.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

int main() {
    TEST_SUITE("Docker Cache List");

    const std::filesystem::path tmp = "test_docker_cache_tmp";
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::filesystem::create_directories(tmp);

#ifdef _WIN32
    _putenv_s("FUSION_CACHE", tmp.string().c_str());
#else
    setenv("FUSION_CACHE", tmp.string().c_str(), 1);
#endif

    // flat docker-downloaded model + manifest sidecar, as written by
    // fusion_docker_resolve_model()
    const std::string model_name = "ai_smollm2_135M-Q4_0.gguf";
    {
        std::ofstream model(tmp / model_name, std::ios::binary);
        model << "GGUF-fake-payload";
        std::ofstream sidecar(tmp / (model_name + ".docker.json"));
        sidecar << R"({"repo":"ai/smollm2","tag":"135M-Q4_0","manifest":{"layers":[]}})";
    }

    const auto models = fusion_list_cached_models();
    bool found = false;
    for (const auto & m : models) {
        if (m.repo == "ai/smollm2" && m.tag == "135M-Q4_0") { found = true; }
    }
    TEST_CHECK(found, "docker sidecar model appears in cached model list");

    const std::string resolved = fusion_download_resolve_path("ai/smollm2:135M-Q4_0");
    TEST_CHECK(!resolved.empty() &&
                   resolved.find(model_name) != std::string::npos,
               "docker model resolves offline by repo:tag");

    // removing the sidecar unlists it (manifest is the listing source)
    std::filesystem::remove(tmp / (model_name + ".docker.json"), ec);
    bool still = false;
    for (const auto & m : fusion_list_cached_models()) {
        if (m.repo == "ai/smollm2") { still = true; }
    }
    TEST_CHECK(!still, "model unlists when sidecar removed");

    std::filesystem::remove_all(tmp, ec);
    return ::quant::test::TestRunner::instance().report();
}
