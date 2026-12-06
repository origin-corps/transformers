#pragma once

// Fusion-owned empty frontend asset stub (UI severance).
//
// The Fusion model server bundles no web frontend: the asset table is empty,
// find_asset always misses, gzip is unsupported, and the assets macro
// (FUSION_SERVER_UI_HAS_ASSETS) is never defined, so the asset-serving block
// in model_http.cpp compiles out. GET / is answered by an explicit JSON
// error handler instead. The service-worker cleanup routes remain.

#include <array>
#include <cstddef>
#include <string>

struct fusion_server_ui_asset {
    std::string name;
    const unsigned char * data = nullptr;
    std::size_t size = 0;
    std::string etag;
    std::string type;
};

const fusion_server_ui_asset * fusion_server_ui_find_asset(const std::string & name);
bool fusion_server_ui_use_gzip();
const std::array<fusion_server_ui_asset, 0> & fusion_server_ui_get_assets();
