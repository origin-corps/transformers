// Fusion-owned empty frontend asset stub (UI severance): no assets exist.

#include "model_ui_stub.h"

const fusion_server_ui_asset * fusion_server_ui_find_asset(const std::string &) {
    return nullptr;
}

bool fusion_server_ui_use_gzip() {
    return false;
}

const fusion_server_ui_asset * fusion_server_ui_get_assets(std::size_t & count) {
    count = 0;
    return nullptr;
}
