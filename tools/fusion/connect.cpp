// ============================================================================
// fusion-connect - diagnostic only. There is no connect implementation here,
// and this binary deliberately refuses to pretend otherwise.
//
// Evidence from the pinned upstream tree (@4f96610ea3b7, read-only):
//   * Its tools/connect directory contains exactly one file,
//     CMakeLists.txt (3302 bytes). There are no C/C++ sources, headers,
//     protocol definitions, or tests for a connect tool in the pinned tree.
//   * That CMakeLists states in its first comment that the connect tool is
//     developed in a separate repository, nothing is compiled from this
//     tree, and only a prebuilt binary is downloaded at build time.
//   * The download is driven by a CMake script-mode file in its scripts/
//     directory, fetching a release asset (zip/tar.gz by platform) from
//     the external project's GitHub releases, with the release tag or
//     "latest" selected by cache variables. The download is opt-in (the
//     upstream build option defaults OFF).
//   * Consequence: there is no source surface to port to C++20 under
//     tools/fusion/. Inventing a protocol to match an unseen prebuilt
//     binary would be a fabricated capability, and shipping/downloading
//     the external binary is a product/supply-chain decision, not a port.
//
// What to use instead: fusion-rpc serves tensor-core RPC compute endpoints
// and fusion-server (model server build) serves inference endpoints on
// loopback; neither needs a relay. Revisit only if the external project's
// source is vendored into the pinned tree with a license we can ship.
//
// Exit codes: 0 for --help/--version/--explain (this diagnostic ran),
// 2 for any connection attempt (refused by design, nothing was contacted).
// ============================================================================
#include <cstdio>
#include <cstring>

namespace {

const char* kExplain =
    "fusion-connect: NOT IMPLEMENTED - diagnostic only\n"
    "\n"
    "Why: in the pinned upstream tree (@4f96610) the connect tool has no\n"
    "source at all. Its tools/connect directory holds only a CMakeLists.txt\n"
    "which states the tool is developed in a separate repository and that\n"
    "nothing is compiled from the pinned tree; a build-time script downloads\n"
    "a prebuilt release binary from the external project instead (opt-in,\n"
    "off by default upstream). Ports need source; there is none to port.\n"
    "\n"
    "What this means:\n"
    "  * No connect protocol is implemented here and no network connection\n"
    "    was or will be attempted by this binary.\n"
    "  * Shipping or downloading the external prebuilt binary would be a\n"
    "    product/supply-chain decision, not a source port.\n"
    "  * Use fusion-rpc (tensor-core RPC compute server, with --probe client\n"
    "    checks) or the model server for loopback serving instead.\n"
    "\n"
    "Full file-level evidence is recorded in tools/fusion/README-L7.md\n"
    "under the tools-gaps closure section.\n";

void print_usage(const char* argv0) {
    std::printf(
        "Usage: %s [--explain] [--help] [--version]\n"
        "  --explain   Print why fusion-connect is not implemented (file evidence)\n"
        "  --help      Show this help\n"
        "  --version   Print version and exit\n"
        "Any other argument is treated as a connection attempt and refused (exit 2).\n",
        argv0);
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (std::strcmp(a, "-h") == 0 || std::strcmp(a, "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        }
        if (std::strcmp(a, "--version") == 0 || std::strcmp(a, "-V") == 0) {
            std::printf("%s (Transformers-Fusion tools; diagnostic only, see --explain)\n", argv[0]);
            return 0;
        }
        if (std::strcmp(a, "--explain") == 0) {
            std::fputs(kExplain, stdout);
            return 0;
        }
        std::fprintf(stderr,
                     "fusion-connect: refusing connection attempt (%s): fusion-connect is not "
                     "implemented (no upstream source in the pinned tree; see --explain).\n",
                     a);
        return 2;
    }
    std::fputs(kExplain, stdout);
    return 0;
}
