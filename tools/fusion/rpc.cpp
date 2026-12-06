// ============================================================================
// fusion-rpc - tensor-core RPC compute server.
//
// Ported from the reference rpc server tool in the pinned upstream tree
// (tools/rpc/rpc-server.cpp @4f96610). The Fusion base tree vendors the
// compute backend as tensor-core, whose public API already exposes the
// RPC server entry point (quant_tensor_backend_rpc_start_server), so this
// tool is a faithful thin host: load backends, then serve the endpoint
// until killed. Protocol compatibility is tensor-core's RPC_PROTO_*
// version (see quant_tensor_rpc.h in the vendored tree); clients must use
// the matching tensor-core backend registration.
// ============================================================================
#include "fusion_common.h"

extern "C" {
#include "quant_tensor_backend.h"
#include "quant_tensor_rpc.h"
}

namespace {

const char* kUsage =
    "Usage: fusion-rpc [--endpoint <host:port>] [--cache-dir <dir>] [-t <threads>]\n"
    "  --endpoint <addr>   Listen endpoint, e.g. 127.0.0.1:50052 (default: 127.0.0.1:50052)\n"
    "  --cache-dir <dir>   Tensor cache directory (default: .)\n"
    "  -t, --threads <n>   Worker threads (default: hardware concurrency)\n"
    "  --version           Print version and exit\n"
    "Runs until terminated (Ctrl+C / SIGTERM).";

}  // namespace

int main(int argc, char** argv) {
    using namespace quant::cli_parse;
    if (fusion_tools::handle_help_version(argc, argv, kUsage)) return 0;

    std::string endpoint = "127.0.0.1:50052";
    std::string cache_dir = ".";
    int threads = 0;
    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (std::strcmp(a, "--endpoint") == 0)
            endpoint = next_value(argc, argv, i);
        else if (std::strcmp(a, "--cache-dir") == 0)
            cache_dir = next_value(argc, argv, i);
        else if (std::strcmp(a, "-t") == 0 || std::strcmp(a, "--threads") == 0)
            threads = parse_int(a, next_value(argc, argv, i));
        else
            unknown_argument(a);
    }
    if (threads < 0) {
        std::cerr << "Error: -t/--threads must be >= 0 (0 = hardware concurrency)\n";
        return 1;
    }

    // Register/load backend devices, then hand control to tensor-core's
    // RPC server loop. The server API rejects null/empty device lists, so
    // enumerate every registered device (the CPU backend at minimum).
    quant_tensor_backend_load_all();
    const size_t ndev = quant_tensor_backend_dev_count();
    if (ndev == 0) {
        std::cerr << "Error: no tensor-core backend devices registered\n";
        return 1;
    }
    std::vector<quant_tensor_backend_dev_t> devices;
    devices.reserve(ndev);
    for (size_t i = 0; i < ndev; i++)
        devices.push_back(quant_tensor_backend_dev_get(i));
    std::fprintf(stderr,
                 "fusion-rpc: serving %s (cache=%s, threads=%d, devices=%zu, "
                 "proto=%d.%d.%d)\n",
                 endpoint.c_str(), cache_dir.c_str(), threads, ndev,
                 RPC_PROTO_MAJOR_VERSION, RPC_PROTO_MINOR_VERSION,
                 RPC_PROTO_PATCH_VERSION);
    quant_tensor_backend_rpc_start_server(endpoint.c_str(), cache_dir.c_str(),
                                          (size_t)threads, devices.size(),
                                          devices.data());
    return 0;
}
