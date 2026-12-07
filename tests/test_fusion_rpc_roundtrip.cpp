// fusion-rpc client<->server round-trip test.
//
// Starts the tensor-core RPC server on a thread (same entry point and
// device list fusion-rpc uses), then runs the shared client probe
// (tools/fusion/rpc_client.h): remote allocation, data copy to the server,
// remote graph compute, result copy back, numeric verification. The probe
// retries briefly while the server thread binds its socket. The server loop
// never exits on its own, so a passing main return ends the process via the
// normal runtime exit path.
//
// Endpoint port is fixed but uncommon; if the bind fails the probe retries
// exhaust and the test fails loudly instead of passing vacuously.

#include "../tools/fusion/rpc_client.h"

#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

int main() {
    const char* endpoint = "127.0.0.1:50123";

    quant_tensor_backend_load_all();
    const size_t ndev = quant_tensor_backend_dev_count();
    if (ndev == 0) {
        std::fprintf(stderr, "FAIL: no tensor-core devices registered\n");
        return 1;
    }
    std::vector<quant_tensor_backend_dev_t> devices;
    for (size_t i = 0; i < ndev; i++) devices.push_back(quant_tensor_backend_dev_get(i));

    std::thread server([&] {
        quant_tensor_backend_rpc_start_server(endpoint, nullptr, 1,
                                              devices.size(), devices.data());
    });
    server.detach();

    fusion_tools::RpcProbeReport rep;
    int rc = 1;
    for (int attempt = 0; attempt < 50 && rc != 0; attempt++) {
        rc = fusion_tools::rpc_probe(endpoint, 64, rep);
        if (rc != 0) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (rc != 0) {
        std::fprintf(stderr, "FAIL: rpc round-trip probe failed at: %s\n",
                     rep.failed_step.c_str());
        return 1;
    }
    std::printf("PASS: rpc round-trip endpoint=%s free=%zu total=%zu n=%d "
                "max_abs_err=%.3g proto=%d.%d.%d devices=%zu\n",
                endpoint, rep.device_free, rep.device_total, rep.n_elems,
                rep.max_abs_err, RPC_PROTO_MAJOR_VERSION,
                RPC_PROTO_MINOR_VERSION, RPC_PROTO_PATCH_VERSION, ndev);
    return 0;
}
