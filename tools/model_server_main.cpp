// fusion-model-server executable entry point.
// The server implementation lives in src/model_server/model_server.cpp.

#include "quant/model_server.h"

int main(int argc, char ** argv) {
    return fusion_server_main(argc, argv);
}
