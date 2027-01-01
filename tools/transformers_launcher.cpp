// ============================================================================
// transformers-launcher — `transformers` / `tf` shim (OpenCode-style combine).
//   no args           -> launch INTERACTIVE `transformers-tui` (stays open,
//                        panels + arrow keys)
//   with args         -> `transformers-cli <args...>` SCRIPTABLE ONE-SHOT + exit
// `transformers-cli` itself remains scriptable one-shot. `transformers-tui`
// remains interactive. Terminal != CLI != TUI.
// NOT llama.cpp. NOT Inferno. NOT claim model-run/CUDA. No commit/push/merge.
// ============================================================================
#include "quant/safe_load.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>
#ifdef _WIN32
#    include <process.h>
#    include <windows.h>
#else
#    include <sys/wait.h>
#    include <unistd.h>
#endif

namespace fs = std::filesystem;
static std::string self_dir() {
#ifdef _WIN32
    char buf[MAX_PATH];
    DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n > 0)
        return fs::path(std::string(buf, n)).parent_path().string();
#else
    char buf[4096];
    ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = 0;
        return fs::path(buf).parent_path().string();
    }
#endif
    return fs::current_path().string();
}
static std::string exe_name(const std::string & n) {
#ifdef _WIN32
    if (n.size() >= 4 && n.substr(n.size() - 4) == ".exe")
        return n;
    return n + ".exe";
#else
    return n;
#endif
}
static std::string find(const std::string & name) {
    std::string en = exe_name(name);
    std::string d = self_dir();
    std::error_code ec;
    if (fs::exists(fs::path(d) / en, ec))
        return (fs::path(d) / en).lexically_normal().string();
    if (const char * e = std::getenv("QUANT_TOOLS_DIR")) {
        if (fs::exists(fs::path(e) / en, ec))
            return (fs::path(e) / en).lexically_normal().string();
    }
    return en;
}
static int exec(const std::string & bin, std::vector<std::string> args) {
    std::vector<std::string> store;
    store.push_back(bin);
    for (auto & a : args)
        store.push_back(a);
    std::vector<const char *> argv;
    for (auto & s : store)
        argv.push_back(s.c_str());
    argv.push_back(nullptr);
#ifdef _WIN32
    intptr_t rc = _spawnvp(_P_WAIT, bin.c_str(), argv.data());
    if (rc == -1) {
        std::fprintf(stderr, "cannot exec %s\n", bin.c_str());
        return 127;
    }
    return (int) rc;
#else
    pid_t pid = ::fork();
    if (pid == 0) {
        ::execvp(bin.c_str(), (char * const *) argv.data());
        _exit(127);
    }
    int st = 0;
    ::waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 1;
#endif
}
int main(int argc, char ** argv) {
    quant::safe_load::harden_process_search_path();
    if (argc <= 1)
        return exec(find("transformers-tui"), {});  // no args -> interactive TUI
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i)
        args.push_back(argv[i]);
    return exec(find("transformers-cli"), args);  // args -> one-shot CLI
}
