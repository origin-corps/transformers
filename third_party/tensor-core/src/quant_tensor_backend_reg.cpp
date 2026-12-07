#include "quant_tensor_backend_impl.h"
#include "quant_tensor_backend.h"
#include "quant_tensor_backend_dl.h"
#include "quant_tensor_impl.h"
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>
#include <cctype>

#ifdef _WIN32
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#elif defined(__APPLE__)
#    include <mach-o/dyld.h>
#    include <dlfcn.h>
#else
#    include <dlfcn.h>
#    include <unistd.h>
#endif

// Backend registry
#ifdef QUANT_TENSOR_USE_CPU
#include "quant_tensor_cpu.h"
#endif

#ifdef QUANT_TENSOR_USE_CUDA
#include "quant_tensor_cuda.h"
#endif

#ifdef QUANT_TENSOR_USE_METAL
#include "quant_tensor_metal.h"
#endif

#ifdef QUANT_TENSOR_USE_HRX
#include "quant_tensor_hrx.h"
#endif // QUANT_TENSOR_USE_HRX

#ifdef QUANT_TENSOR_USE_SYCL
#include "quant_tensor_sycl.h"
#endif

#ifdef QUANT_TENSOR_USE_VULKAN
#include "quant_tensor_vulkan.h"
#endif

#ifdef QUANT_TENSOR_USE_WEBGPU
#include "quant_tensor_webgpu.h"
#endif

#ifdef QUANT_TENSOR_USE_ZDNN
#include "quant_tensor_zdnn.h"
#endif

#ifdef QUANT_TENSOR_USE_OPENCL
#include "quant_tensor_opencl.h"
#endif

#ifdef QUANT_TENSOR_USE_HEXAGON
#include "quant_tensor_hexagon.h"
#endif

#ifdef QUANT_TENSOR_USE_BLAS
#include "quant_tensor_blas.h"
#endif

#ifdef QUANT_TENSOR_USE_RPC
#include "quant_tensor_rpc.h"
#endif

#ifdef QUANT_TENSOR_USE_VIRTGPU_FRONTEND
#include "quant_tensor_virtgpu.h"
#endif

#ifdef QUANT_TENSOR_USE_CANN
#include "quant_tensor_cann.h"
#endif

#ifdef QUANT_TENSOR_USE_ZENDNN
#include "quant_tensor_zendnn.h"
#endif

#ifdef QUANT_TENSOR_USE_OPENVINO
#include "quant_tensor_openvino.h"
#endif

#ifdef QUANT_TENSOR_USE_ET
#include "quant_tensor_et.h"
#endif

// Fusion-native backends added this wave. TPU/Trainium/Groq/Nitro are
// registration stubs whose operations loud-fail by name (and whose
// supports_op rejects all compute work); Graviton delegates to the cpu
// backend on aarch64 only (its CMakeLists refuses other processors).
#ifdef QUANT_TENSOR_USE_TPU
#include "quant_tensor_tpu.h"
#endif

#ifdef QUANT_TENSOR_USE_TRAINIUM
#include "quant_tensor_trainium.h"
#endif

#ifdef QUANT_TENSOR_USE_GRAVITON
#include "quant_tensor_graviton.h"
#endif

#ifdef QUANT_TENSOR_USE_NITRO
#include "quant_tensor_nitro.h"
#endif

#ifdef QUANT_TENSOR_USE_GROQ
#include "quant_tensor_groq.h"
#endif

// Fusion-native candidate-accelerator registrations added this wave
// (honest stubs; ops loud-fail by name, training=false).
#ifdef QUANT_TENSOR_USE_GAUDI
#include "quant_tensor_gaudi.h"
#endif

#ifdef QUANT_TENSOR_USE_TENSTORRENT
#include "quant_tensor_tenstorrent.h"
#endif

#ifdef QUANT_TENSOR_USE_IPU
#include "quant_tensor_ipu.h"
#endif

#ifdef QUANT_TENSOR_USE_CEREBRAS
#include "quant_tensor_cerebras.h"
#endif

#ifdef QUANT_TENSOR_USE_SAMBANOVA
#include "quant_tensor_sambanova.h"
#endif

// Fusion-native strategy registrations added this wave (thin stubs in
// tensor-core; real implementations live in the quant engine).
#ifdef QUANT_TENSOR_USE_IGPU_SHARED
#include "quant_tensor_igpu_shared.h"
#endif

#ifdef QUANT_TENSOR_USE_RAM_SWAP
#include "quant_tensor_ram_swap.h"
#endif

#ifdef QUANT_TENSOR_USE_DISTRIBUTED
#include "quant_tensor_distributed.h"
#endif

namespace fs = std::filesystem;

static std::string path_str(const fs::path & path) {
    try {
#if defined(__cpp_lib_char8_t)
        // C++20 and later: u8string() returns std::u8string
        const std::u8string u8str = path.u8string();
        return std::string(reinterpret_cast<const char *>(u8str.data()), u8str.size());
#else
        // C++17: u8string() returns std::string
        return path.u8string();
#endif
    } catch (...) {
        return std::string();
    }
}

struct quant_tensor_backend_reg_entry {
    quant_tensor_backend_reg_t reg;
    dl_handle_ptr handle;
};

struct quant_tensor_backend_registry {
    std::vector<quant_tensor_backend_reg_entry> backends;
    std::vector<quant_tensor_backend_dev_t> devices;

    quant_tensor_backend_registry() {
#ifdef QUANT_TENSOR_USE_CUDA
        register_backend(quant_tensor_backend_cuda_reg());
#endif
#ifdef QUANT_TENSOR_USE_METAL
        register_backend(quant_tensor_backend_metal_reg());
#endif
#ifdef QUANT_TENSOR_USE_HRX
        register_backend(quant_tensor_backend_hrx_reg());
#endif // QUANT_TENSOR_USE_HRX
#ifdef QUANT_TENSOR_USE_SYCL
        register_backend(quant_tensor_backend_sycl_reg());
#endif
#ifdef QUANT_TENSOR_USE_VULKAN
    // Add runtime disable check
    if (getenv("QUANT_TENSOR_DISABLE_VULKAN") == nullptr) {
        register_backend(quant_tensor_backend_vk_reg());
    } else {
        QUANT_TENSOR_LOG_DEBUG("Vulkan backend disabled by QUANT_TENSOR_DISABLE_VULKAN environment variable\n");
    }
#endif
#ifdef QUANT_TENSOR_USE_WEBGPU
        register_backend(quant_tensor_backend_webgpu_reg());
#endif
#ifdef QUANT_TENSOR_USE_ZDNN
        register_backend(quant_tensor_backend_zdnn_reg());
#endif
#ifdef QUANT_TENSOR_USE_VIRTGPU_FRONTEND
        register_backend(quant_tensor_backend_virtgpu_reg());
#endif

#ifdef QUANT_TENSOR_USE_OPENCL
        register_backend(quant_tensor_backend_opencl_reg());
#endif
#ifdef QUANT_TENSOR_USE_ZENDNN
        register_backend(quant_tensor_backend_zendnn_reg());
#endif
#ifdef QUANT_TENSOR_USE_HEXAGON
        register_backend(quant_tensor_backend_hexagon_reg());
#endif
#ifdef QUANT_TENSOR_USE_CANN
        register_backend(quant_tensor_backend_cann_reg());
#endif
#ifdef QUANT_TENSOR_USE_BLAS
        register_backend(quant_tensor_backend_blas_reg());
#endif
#ifdef QUANT_TENSOR_USE_RPC
        register_backend(quant_tensor_backend_rpc_reg());
#endif
#ifdef QUANT_TENSOR_USE_OPENVINO
        register_backend(quant_tensor_backend_openvino_reg());
#endif
#ifdef QUANT_TENSOR_USE_ET
        register_backend(quant_tensor_backend_et_reg());
#endif
#ifdef QUANT_TENSOR_USE_TPU
        register_backend(quant_tensor_backend_tpu_reg());
#endif
#ifdef QUANT_TENSOR_USE_TRAINIUM
        register_backend(quant_tensor_backend_trainium_reg());
#endif
#ifdef QUANT_TENSOR_USE_GRAVITON
        register_backend(quant_tensor_backend_graviton_reg());
#endif
#ifdef QUANT_TENSOR_USE_NITRO
        register_backend(quant_tensor_backend_nitro_reg());
#endif
#ifdef QUANT_TENSOR_USE_GROQ
        register_backend(quant_tensor_backend_groq_reg());
#endif
#ifdef QUANT_TENSOR_USE_GAUDI
        register_backend(quant_tensor_backend_gaudi_reg());
#endif
#ifdef QUANT_TENSOR_USE_TENSTORRENT
        register_backend(quant_tensor_backend_tenstorrent_reg());
#endif
#ifdef QUANT_TENSOR_USE_IPU
        register_backend(quant_tensor_backend_ipu_reg());
#endif
#ifdef QUANT_TENSOR_USE_CEREBRAS
        register_backend(quant_tensor_backend_cerebras_reg());
#endif
#ifdef QUANT_TENSOR_USE_SAMBANOVA
        register_backend(quant_tensor_backend_sambanova_reg());
#endif
#ifdef QUANT_TENSOR_USE_IGPU_SHARED
        register_backend(quant_tensor_backend_igpu_shared_reg());
#endif
#ifdef QUANT_TENSOR_USE_RAM_SWAP
        register_backend(quant_tensor_backend_ram_swap_reg());
#endif
#ifdef QUANT_TENSOR_USE_DISTRIBUTED
        register_backend(quant_tensor_backend_distributed_reg());
#endif
#ifdef QUANT_TENSOR_USE_CPU
        register_backend(quant_tensor_backend_cpu_reg());
#endif
    }

    ~quant_tensor_backend_registry() {
        // QT-TRACKED: backends cannot be safely unloaded without a function to destroy all the backend resources,
        // since backend threads may still be running and accessing resources from the dynamic library
        for (auto & entry : backends) {
            if (entry.handle) {
                entry.handle.release(); // NOLINT
            }
        }
    }

    void register_backend(quant_tensor_backend_reg_t reg, dl_handle_ptr handle = nullptr) {
        if (!reg) {
            return;
        }

        for (auto & entry : backends) {
            if (entry.reg == reg) {
                return;
            }
        }

#ifndef NDEBUG
        QUANT_TENSOR_LOG_DEBUG("%s: registered backend %s (%zu devices)\n",
            __func__, quant_tensor_backend_reg_name(reg), quant_tensor_backend_reg_dev_count(reg));
#endif
        backends.push_back({ reg, std::move(handle) });
        for (size_t i = 0; i < quant_tensor_backend_reg_dev_count(reg); i++) {
            register_device(quant_tensor_backend_reg_dev_get(reg, i));
        }
    }

    void register_device(quant_tensor_backend_dev_t device) {
        for (auto & dev : devices) {
            if (dev == device) {
                return;
            }
        }

#ifndef NDEBUG
        QUANT_TENSOR_LOG_DEBUG("%s: registered device %s (%s)\n", __func__, quant_tensor_backend_dev_name(device), quant_tensor_backend_dev_description(device));
#endif
        devices.push_back(device);
    }

    quant_tensor_backend_reg_t load_backend(const fs::path & path, bool silent) {
        dl_handle_ptr handle { dl_load_library(path) };
        if (!handle) {
            if (!silent) {
                QUANT_TENSOR_LOG_ERROR("%s: failed to load %s: %s\n", __func__, path_str(path).c_str(), dl_error());
            }
            return nullptr;
        }

        auto score_fn = (quant_tensor_backend_score_t) dl_get_sym(handle.get(), "quant_tensor_backend_score");
        if (score_fn && score_fn() == 0) {
            if (!silent) {
                QUANT_TENSOR_LOG_INFO("%s: backend %s is not supported on this system\n", __func__, path_str(path).c_str());
            }
            return nullptr;
        }

        auto backend_init_fn = (quant_tensor_backend_init_t) dl_get_sym(handle.get(), "quant_tensor_backend_init");
        if (!backend_init_fn) {
            if (!silent) {
                QUANT_TENSOR_LOG_ERROR("%s: failed to find quant_tensor_backend_init in %s\n", __func__, path_str(path).c_str());
            }
            return nullptr;
        }

        quant_tensor_backend_reg_t reg = backend_init_fn();
        if (!reg || reg->api_version != QUANT_TENSOR_BACKEND_API_VERSION) {
            if (!silent) {
                if (!reg) {
                    QUANT_TENSOR_LOG_ERROR("%s: failed to initialize backend from %s: quant_tensor_backend_init returned NULL\n",
                        __func__, path_str(path).c_str());
                } else {
                    QUANT_TENSOR_LOG_ERROR("%s: failed to initialize backend from %s: incompatible API version (backend: %d, current: %d)\n",
                        __func__, path_str(path).c_str(), reg->api_version, QUANT_TENSOR_BACKEND_API_VERSION);
                }
            }
            return nullptr;
        }

        QUANT_TENSOR_LOG_INFO("%s: loaded %s backend from %s\n", __func__, quant_tensor_backend_reg_name(reg), path_str(path).c_str());

        register_backend(reg, std::move(handle));

        return reg;
    }

    void unload_backend(quant_tensor_backend_reg_t reg, bool silent) {
        auto it = std::find_if(backends.begin(), backends.end(),
                               [reg](const quant_tensor_backend_reg_entry & entry) { return entry.reg == reg; });

        if (it == backends.end()) {
            if (!silent) {
                QUANT_TENSOR_LOG_ERROR("%s: backend not found\n", __func__);
            }
            return;
        }

        if (!silent) {
            QUANT_TENSOR_LOG_DEBUG("%s: unloading %s backend\n", __func__, quant_tensor_backend_reg_name(reg));
        }

        // remove devices
        devices.erase(
            std::remove_if(devices.begin(), devices.end(),
                            [reg](quant_tensor_backend_dev_t dev) { return quant_tensor_backend_dev_backend_reg(dev) == reg; }),
            devices.end());

        // remove backend
        backends.erase(it);
    }
};

static quant_tensor_backend_registry & get_reg() {
    static quant_tensor_backend_registry reg;
    return reg;
}

// Internal API
void quant_tensor_backend_register(quant_tensor_backend_reg_t reg) {
    get_reg().register_backend(reg);
}

void quant_tensor_backend_device_register(quant_tensor_backend_dev_t device) {
    get_reg().register_device(device);
}

// Backend (reg) enumeration
static bool striequals(const char * a, const char * b) {
    for (; *a && *b; a++, b++) {
        if (std::tolower(*a) != std::tolower(*b)) {
            return false;
        }
    }
    return *a == *b;
}

size_t quant_tensor_backend_reg_count() {
    return get_reg().backends.size();
}

quant_tensor_backend_reg_t quant_tensor_backend_reg_get(size_t index) {
    QUANT_TENSOR_ASSERT(index < quant_tensor_backend_reg_count());
    return get_reg().backends[index].reg;
}

quant_tensor_backend_reg_t quant_tensor_backend_reg_by_name(const char * name) {
    for (size_t i = 0; i < quant_tensor_backend_reg_count(); i++) {
        quant_tensor_backend_reg_t reg = quant_tensor_backend_reg_get(i);
        if (striequals(quant_tensor_backend_reg_name(reg), name)) {
            return reg;
        }
    }
    return nullptr;
}

// Device enumeration
size_t quant_tensor_backend_dev_count() {
    return get_reg().devices.size();
}

quant_tensor_backend_dev_t quant_tensor_backend_dev_get(size_t index) {
    QUANT_TENSOR_ASSERT(index < quant_tensor_backend_dev_count());
    return get_reg().devices[index];
}

quant_tensor_backend_dev_t quant_tensor_backend_dev_by_name(const char * name) {
    for (size_t i = 0; i < quant_tensor_backend_dev_count(); i++) {
        quant_tensor_backend_dev_t dev = quant_tensor_backend_dev_get(i);
        if (striequals(quant_tensor_backend_dev_name(dev), name)) {
            return dev;
        }
    }
    return nullptr;
}

quant_tensor_backend_dev_t quant_tensor_backend_dev_by_type(enum quant_tensor_backend_dev_type type) {
    for (size_t i = 0; i < quant_tensor_backend_dev_count(); i++) {
        quant_tensor_backend_dev_t dev = quant_tensor_backend_dev_get(i);
        if (quant_tensor_backend_dev_type(dev) == type) {
            return dev;
        }
    }
    return nullptr;
}

// Convenience functions
quant_tensor_backend_t quant_tensor_backend_init_by_name(const char * name, const char * params) {
    quant_tensor_backend_dev_t dev = quant_tensor_backend_dev_by_name(name);
    if (!dev) {
        return nullptr;
    }
    return quant_tensor_backend_dev_init(dev, params);
}

quant_tensor_backend_t quant_tensor_backend_init_by_type(enum quant_tensor_backend_dev_type type, const char * params) {
    quant_tensor_backend_dev_t dev = quant_tensor_backend_dev_by_type(type);
    if (!dev) {
        return nullptr;
    }
    return quant_tensor_backend_dev_init(dev, params);
}

quant_tensor_backend_t quant_tensor_backend_init_best(void) {
    quant_tensor_backend_dev_t dev = quant_tensor_backend_dev_by_type(QUANT_TENSOR_BACKEND_DEVICE_TYPE_GPU);
    dev = dev ? dev : quant_tensor_backend_dev_by_type(QUANT_TENSOR_BACKEND_DEVICE_TYPE_IGPU);
    dev = dev ? dev : quant_tensor_backend_dev_by_type(QUANT_TENSOR_BACKEND_DEVICE_TYPE_CPU);
    if (!dev) {
        return nullptr;
    }
    return quant_tensor_backend_dev_init(dev, nullptr);
}

// Dynamic loading
quant_tensor_backend_reg_t quant_tensor_backend_load(const char * path) {
    return get_reg().load_backend(path, false);
}

void quant_tensor_backend_unload(quant_tensor_backend_reg_t reg) {
    get_reg().unload_backend(reg, true);
}

static fs::path get_executable_path() {
#if defined(__APPLE__)
    // get executable path
    std::vector<char> path;
    uint32_t size;
    while (true) {
        size = path.size();
        if (_NSGetExecutablePath(path.data(), &size) == 0) {
            break;
        }
        path.resize(size);
    }
    std::string base_path(path.data(), size);
    // remove executable name
    auto last_slash = base_path.find_last_of('/');
    if (last_slash != std::string::npos) {
        base_path = base_path.substr(0, last_slash);
    }
    return base_path + "/";
#elif defined(__linux__) || defined(__FreeBSD__)
    std::string base_path = ".";
    std::vector<char> path(1024);
    while (true) {
        // get executable path
#    if defined(__linux__)
        ssize_t len = readlink("/proc/self/exe", path.data(), path.size());
#    elif defined(__FreeBSD__)
        ssize_t len = readlink("/proc/curproc/file", path.data(), path.size());
#    endif
        if (len == -1) {
            break;
        }
        if (len < (ssize_t) path.size()) {
            base_path = std::string(path.data(), len);
            // remove executable name
            auto last_slash = base_path.find_last_of('/');
            if (last_slash != std::string::npos) {
                base_path = base_path.substr(0, last_slash);
            }
            break;
        }
        path.resize(path.size() * 2);
    }

    return base_path + "/";
#elif defined(_WIN32)
    std::vector<wchar_t> path(MAX_PATH);
    DWORD len = GetModuleFileNameW(NULL, path.data(), path.size());
    if (len == 0) {
        return {};
    }
    std::wstring base_path(path.data(), len);
    // remove executable name
    auto last_slash = base_path.find_last_of('\\');
    if (last_slash != std::string::npos) {
        base_path = base_path.substr(0, last_slash);
    }
    return base_path + L"\\";
#else
    return {};
#endif
}

static fs::path backend_filename_prefix() {
#ifdef _WIN32
    return fs::u8path("quant-tensor-");
#else
    return fs::u8path("libquant-tensor-");
#endif
}

static fs::path backend_filename_extension() {
#ifdef _WIN32
    return fs::u8path(".dll");
#else
    return fs::u8path(".so");
#endif
}

static quant_tensor_backend_reg_t quant_tensor_backend_load_best(const char * name, bool silent, const char * user_search_path) {
    // enumerate all the files that match [lib]quant-tensor-name-*.[so|dll] in the search paths
    const fs::path name_path = fs::u8path(name);
    const fs::path file_prefix = backend_filename_prefix().native() + name_path.native() + fs::u8path("-").native();
    const fs::path file_extension = backend_filename_extension();

    std::vector<fs::path> search_paths;
    if (user_search_path == nullptr) {
#ifdef QUANT_TENSOR_BACKEND_DIR
        search_paths.push_back(fs::u8path(QUANT_TENSOR_BACKEND_DIR));
#endif
        // default search paths: executable directory, current directory
        search_paths.push_back(get_executable_path());
        std::error_code cwd_ec;
        const fs::path cwd = fs::current_path(cwd_ec);
        if (cwd_ec) {
            QUANT_TENSOR_LOG_DEBUG("%s: failed to get current directory: %s\n", __func__, cwd_ec.message().c_str());
        } else {
            search_paths.push_back(cwd);
        }
    } else {
        search_paths.push_back(fs::u8path(user_search_path));
    }

    int best_score = 0;
    fs::path best_path;
    std::error_code ec;

    for (const auto & search_path : search_paths) {
        std::error_code dir_ec;
        fs::directory_iterator dir_it(search_path, dir_ec);

        for (const fs::directory_iterator end; dir_it != end; dir_it.increment(dir_ec)) {
            const auto & entry = *dir_it;
            if (entry.is_regular_file(ec)) {
                auto filename = entry.path().filename();
                auto ext = entry.path().extension();
                if (filename.native().find(file_prefix) == 0 && ext == file_extension) {
                    dl_handle_ptr handle { dl_load_library(entry) };
                    if (!handle && !silent) {
                        QUANT_TENSOR_LOG_ERROR("%s: failed to load %s: %s\n", __func__, path_str(entry.path()).c_str(), dl_error());
                    }
                    if (handle) {
                        auto score_fn = (quant_tensor_backend_score_t) dl_get_sym(handle.get(), "quant_tensor_backend_score");
                        if (score_fn) {
                            int s = score_fn();
#ifndef NDEBUG
                            QUANT_TENSOR_LOG_DEBUG("%s: %s score: %d\n", __func__, path_str(entry.path()).c_str(), s);
#endif
                            if (s > best_score) {
                                best_score = s;
                                best_path = entry.path();
                            }
                        } else {
                            if (!silent) {
                                QUANT_TENSOR_LOG_INFO("%s: failed to find quant_tensor_backend_score in %s\n", __func__, path_str(entry.path()).c_str());
                            }
                        }
                    }
                }
            }
        }

        if (dir_ec) {
            QUANT_TENSOR_LOG_DEBUG("%s: failed to enumerate %s: %s\n", __func__, path_str(search_path).c_str(), dir_ec.message().c_str());
        }
    }

    if (best_score == 0) {
        // try to load the base backend
        for (const auto & search_path : search_paths) {
            fs::path filename = backend_filename_prefix().native() + name_path.native() + backend_filename_extension().native();
            fs::path path = search_path / filename;
            if (std::error_code ec; fs::exists(path, ec)) {
                return get_reg().load_backend(path, silent);
            } else {
                if (ec) {
                    QUANT_TENSOR_LOG_DEBUG("%s: posix_stat(%s) failure, error-message: %s\n", __func__, path_str(path).c_str(), ec.message().c_str());
                }
            }
        }
        return nullptr;
    }

    return get_reg().load_backend(best_path, silent);
}

void quant_tensor_backend_load_all() {
    quant_tensor_backend_load_all_from_path(nullptr);
}

void quant_tensor_backend_load_all_from_path(const char * dir_path) {
#ifdef NDEBUG
    bool silent = true;
#else
    bool silent = false;
#endif

    quant_tensor_backend_load_best("blas",     silent, dir_path);
    quant_tensor_backend_load_best("zendnn",   silent, dir_path);  // AMD ZenDNN backend
    quant_tensor_backend_load_best("zdnn",     silent, dir_path);  // IBM zDNN backend
    quant_tensor_backend_load_best("cann",     silent, dir_path);
    quant_tensor_backend_load_best("cuda",     silent, dir_path);
    quant_tensor_backend_load_best("hip",      silent, dir_path);
    quant_tensor_backend_load_best("hrx",      silent, dir_path);
    quant_tensor_backend_load_best("metal",    silent, dir_path);
    quant_tensor_backend_load_best("rpc",      silent, dir_path);
    quant_tensor_backend_load_best("sycl",     silent, dir_path);
    quant_tensor_backend_load_best("vulkan",   silent, dir_path);
    quant_tensor_backend_load_best("virtgpu",  silent, dir_path);
    quant_tensor_backend_load_best("opencl",   silent, dir_path);
    quant_tensor_backend_load_best("hexagon",  silent, dir_path);
    quant_tensor_backend_load_best("musa",     silent, dir_path);
    quant_tensor_backend_load_best("openvino", silent, dir_path);
    // Fusion-native backends/registrations added this wave (stubs/delegation;
    // see docs/backend-verification-matrix.md). Graviton only ever exists on
    // aarch64 builds; the other names loud-fail by op name when used.
    quant_tensor_backend_load_best("tpu",          silent, dir_path);
    quant_tensor_backend_load_best("trainium",     silent, dir_path);
    quant_tensor_backend_load_best("graviton",     silent, dir_path);
    quant_tensor_backend_load_best("nitro",        silent, dir_path);
    quant_tensor_backend_load_best("groq",         silent, dir_path);
    quant_tensor_backend_load_best("gaudi",        silent, dir_path);
    quant_tensor_backend_load_best("tenstorrent",  silent, dir_path);
    quant_tensor_backend_load_best("ipu",          silent, dir_path);
    quant_tensor_backend_load_best("cerebras",     silent, dir_path);
    quant_tensor_backend_load_best("sambanova",    silent, dir_path);
    quant_tensor_backend_load_best("igpu-shared",  silent, dir_path);
    quant_tensor_backend_load_best("ram-swap",     silent, dir_path);
    quant_tensor_backend_load_best("distributed",  silent, dir_path);
    quant_tensor_backend_load_best("cpu",      silent, dir_path);
    // check the environment variable QUANT_TENSOR_BACKEND_PATH to load an out-of-tree backend
    const char * backend_path = std::getenv("QUANT_TENSOR_BACKEND_PATH");
    if (backend_path) {
        quant_tensor_backend_load(backend_path);
    }
}
