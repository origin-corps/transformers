// Fusion-owned empty frontend asset stub (UI severance): no assets exist.

#include "model_ui_stub.h"

const fusion_server_ui_asset * fusion_server_ui_find_asset(const std::string &) {
    return nullptr;
}

bool fusion_server_ui_use_gzip() {
    return false;
}

const std::array<fusion_server_ui_asset, 0> & fusion_server_ui_get_assets() {
    static const std::array<fusion_server_ui_asset, 0> assets {};
    return assets;
}
