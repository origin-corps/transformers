#include "quant/format_registry.h"
#include "quant/safe_load.h"

#include <cstdio>

int main() {
    quant::safe_load::harden_process_search_path();
    std::string table = quant::FormatRegistry::get_format_table();
    std::printf("%s", table.c_str());
    return 0;
}
