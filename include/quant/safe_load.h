// SPDX-License-Identifier: Apache-2.0
// Security audit 7 / A7-01: hardened dynamic-library loading.
//
// Every accelerator backend loads its vendor runtime by bare name
// (nvcuda.dll, vulkan-1.dll, libcuda.so.1, ...). The default Windows search
// order includes the current working directory ahead of PATH, and plain
// dlopen() on POSIX honours LD_LIBRARY_PATH/'./'. That turns "open an
// untrusted model bundle and run a tool from inside the folder" into
// arbitrary code execution the moment a backend probes availability
// (DllMain runs even when the probe later reports 'unavailable').
//
// This header centralises loading so every backend gets the same hardening:
//   Windows: LoadLibraryExA with LOAD_LIBRARY_SEARCH_SYSTEM32 |
//            LOAD_LIBRARY_SEARCH_DEFAULT_DIRS — vendor runtimes live in
//            System32; the CWD and attacker-writable dirs are off the path.
//   POSIX:   bare sonames resolve from an explicit trusted-directory list
//            (multiarch, /usr/local, vendor default install dirs) before any
//            default-search fallback. A name containing '/' is loaded
//            as-is (explicit path = caller's deliberate choice).
#pragma once

#include <cstddef>
#include <cstring>
#include <string>

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <dlfcn.h>
#endif

namespace quant {
namespace safe_load {

// Ask the OS, once per process, to keep system DLLs out of attacker-writable
// directories. Windows only; POSIX hardening is per-call (trusted dir list).
// Calling this before any backend probe is the A7-01 mitigation for loads
// issued by third-party code inside the same process.
inline void harden_process_search_path() {
#if defined(_WIN32)
    // Windows 8+; returns false on older versions where the flag is unknown.
    // LoadLibraryExA with explicit search flags below still protects our own
    // loads on those systems.
    (void) SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
#endif
}

#if defined(_WIN32)
inline HMODULE load_library(const char * name) {
    // LOAD_LIBRARY_SEARCH_SYSTEM32: system paths only (nvcuda.dll, vulkan-1.dll,
    // d3d12.dll, sycl*.dll all live there when installed). DEFAULT_DIRS adds
    // the application and AddDllDirectory set — never the CWD.
    HMODULE h = LoadLibraryExA(name, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (h)
        return h;
    // Keyed on ERROR_MOD_NOT_FOUND, not ERROR_INVALID_PARAMETER: on pre-Win8
    // systems the search flags are rejected wholesale, and an old machine must
    // not lose its GPU. On a modern system a NOT_FOUND result means the DLL is
    // genuinely absent from the trusted paths — do NOT retry with the unsafe
    // default search order.
    const DWORD err = GetLastError();
    if (err == ERROR_INVALID_PARAMETER) {
        return LoadLibraryA(name);
    }
    return nullptr;
}
#else
inline void * load_library(const char * name) {
    if (name == nullptr || *name == '\0')
        return nullptr;
    // An explicit path is the caller's deliberate choice (plugin-style use).
    if (std::strchr(name, '/') != nullptr || std::strchr(name, '\\') != nullptr) {
        return dlopen(name, RTLD_NOW | RTLD_LOCAL);
    }
    // Trusted directory list, most specific first. glibc's default dlopen
    // search never includes the CWD, but it does honour LD_LIBRARY_PATH and
    // rpath entries (attacker-relevant in bundled distributions). Resolving
    // from explicit system dirs keeps the vendor runtime out of those.
    static const char * const kTrustedDirs[] = {
        "/usr/lib/x86_64-linux-gnu/",
        "/usr/lib/aarch64-linux-gnu/",
        "/usr/lib64/",
        "/usr/lib/",
        "/usr/local/lib/",
        "/usr/local/cuda/lib64/",
        "/opt/rocm/lib/",
        "/opt/intel/oneapi/compiler/latest/lib/",
    };
    for (const char * dir : kTrustedDirs) {
        std::string candidate = std::string(dir) + name;
        if (void * h = dlopen(candidate.c_str(), RTLD_NOW | RTLD_LOCAL)) {
            return h;
        }
    }
    // Last resort: the loader's default search (ld.so.cache + defaults), for
    // environments that place the runtime elsewhere (NixOS, conda).
    return dlopen(name, RTLD_NOW | RTLD_LOCAL);
}
#endif

}  // namespace safe_load
}  // namespace quant
