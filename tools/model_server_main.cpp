// fusion-model-server executable entry point.
// The server implementation lives in src/model_server/model_server.cpp.

#include "quant/model_server.h"
#include "quant/safe_load.h"

int main(int argc, char ** argv) {
    quant::safe_load::harden_process_search_path();
    return fusion_server_main(argc, argv);
}
