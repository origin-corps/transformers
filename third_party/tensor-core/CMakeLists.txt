# Fusion change (upstream CMakeLists.txt @ 4b326040f9303c302abf1ab9703261be2286b167): CPU SGEMM option renamed QUANT_TENSOR_SGEMM (Fusion naming).
cmake_minimum_required(VERSION 3.14...3.28) # for add_link_options and implicit target directories.

project("quant-tensor" C CXX ASM)

### QUANT_TENSOR Version
set(QUANT_TENSOR_VERSION_MAJOR 1)
set(QUANT_TENSOR_VERSION_MINOR 2)
set(QUANT_TENSOR_VERSION_PATCH 0)
set(QUANT_TENSOR_VERSION_BASE "${QUANT_TENSOR_VERSION_MAJOR}.${QUANT_TENSOR_VERSION_MINOR}.${QUANT_TENSOR_VERSION_PATCH}")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/")

find_program(GIT_EXE NAMES git git.exe NO_CMAKE_FIND_ROOT_PATH)
if(GIT_EXE)
    # Get current git commit hash
    execute_process(COMMAND ${GIT_EXE} rev-parse --short HEAD
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        OUTPUT_VARIABLE QUANT_TENSOR_BUILD_COMMIT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )

    # Check if the working directory is dirty (i.e., has uncommitted changes)
    execute_process(COMMAND ${GIT_EXE} diff-index --quiet HEAD -- .
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        RESULT_VARIABLE QUANT_TENSOR_GIT_DIRTY
        ERROR_QUIET
    )
endif()

set(QUANT_TENSOR_VERSION "${QUANT_TENSOR_VERSION_BASE}")

if(NOT QUANT_TENSOR_BUILD_COMMIT)
    set(QUANT_TENSOR_BUILD_COMMIT "unknown")
endif()

# Build the commit string with optional dirty flag
if(DEFINED QUANT_TENSOR_GIT_DIRTY AND QUANT_TENSOR_GIT_DIRTY EQUAL 1)
    set(QUANT_TENSOR_BUILD_COMMIT "${QUANT_TENSOR_BUILD_COMMIT}-dirty")
endif()

include(CheckIncludeFileCXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if (NOT XCODE AND NOT MSVC AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(QUANT_TENSOR_STANDALONE ON)

    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    # configure project version
    project(quant-tensor VERSION "${QUANT_TENSOR_VERSION}" LANGUAGES C CXX ASM)
else()
    set(QUANT_TENSOR_STANDALONE OFF)

    if (NOT CMAKE_RUNTIME_OUTPUT_DIRECTORY)
        set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    endif()
endif()

if (EMSCRIPTEN)
    set(BUILD_SHARED_LIBS_DEFAULT OFF)

    option(QUANT_TENSOR_WASM_SINGLE_FILE "quant-tensor: embed WASM inside the generated quant_tensor.js" ON)
else()
    if (MINGW)
        set(BUILD_SHARED_LIBS_DEFAULT OFF)
    else()
        set(BUILD_SHARED_LIBS_DEFAULT ON)
    endif()
endif()

# remove the lib prefix on win32 mingw
if (WIN32)
    set(CMAKE_STATIC_LIBRARY_PREFIX "")
    set(CMAKE_SHARED_LIBRARY_PREFIX "")
    set(CMAKE_SHARED_MODULE_PREFIX  "")
endif()

option(BUILD_SHARED_LIBS           "quant-tensor: build shared libraries" ${BUILD_SHARED_LIBS_DEFAULT})
option(QUANT_TENSOR_BACKEND_DL             "quant-tensor: build backends as dynamic libraries (requires BUILD_SHARED_LIBS)" OFF)
set(QUANT_TENSOR_BACKEND_DIR "" CACHE PATH "quant-tensor: directory to load dynamic backends from (requires QUANT_TENSOR_BACKEND_DL")

#
# option list
#

if (APPLE)
    set(QUANT_TENSOR_METAL_DEFAULT ON)
    set(QUANT_TENSOR_BLAS_DEFAULT ON)
    set(QUANT_TENSOR_BLAS_VENDOR_DEFAULT "Apple")
else()
    set(QUANT_TENSOR_METAL_DEFAULT OFF)
    set(QUANT_TENSOR_BLAS_DEFAULT OFF)
    set(QUANT_TENSOR_BLAS_VENDOR_DEFAULT "Generic")
endif()

if (CMAKE_CROSSCOMPILING OR DEFINED ENV{SOURCE_DATE_EPOCH})
    message(STATUS "Setting QUANT_TENSOR_NATIVE_DEFAULT to OFF")
    set(QUANT_TENSOR_NATIVE_DEFAULT OFF)
else()
    set(QUANT_TENSOR_NATIVE_DEFAULT ON)
endif()

# defaults
if (NOT QUANT_TENSOR_SGEMM_DEFAULT)
    set(QUANT_TENSOR_SGEMM_DEFAULT OFF)
endif()

if (NOT QUANT_TENSOR_CUDA_GRAPHS_DEFAULT)
    set(QUANT_TENSOR_CUDA_GRAPHS_DEFAULT OFF)
endif()

# general
option(QUANT_TENSOR_STATIC "quant-tensor: static link libraries"                     OFF)
option(QUANT_TENSOR_NATIVE "quant-tensor: optimize the build for the current system" ${QUANT_TENSOR_NATIVE_DEFAULT})
option(QUANT_TENSOR_LTO    "quant-tensor: enable link time optimization"             OFF)
option(QUANT_TENSOR_CCACHE "quant-tensor: use ccache if available"                   ON)

# debug
option(QUANT_TENSOR_ALL_WARNINGS           "quant-tensor: enable all compiler warnings"                   ON)
option(QUANT_TENSOR_ALL_WARNINGS_3RD_PARTY "quant-tensor: enable all compiler warnings in 3rd party libs" OFF)
option(QUANT_TENSOR_GPROF                  "quant-tensor: enable gprof"                                   OFF)

# build
option(QUANT_TENSOR_FATAL_WARNINGS    "quant-tensor: enable -Werror flag"    OFF)

# sanitizers
option(QUANT_TENSOR_SANITIZE_THREAD    "quant-tensor: enable thread sanitizer"    OFF)
option(QUANT_TENSOR_SANITIZE_ADDRESS   "quant-tensor: enable address sanitizer"   OFF)
option(QUANT_TENSOR_SANITIZE_UNDEFINED "quant-tensor: enable undefined sanitizer" OFF)

# instruction set specific
if (QUANT_TENSOR_NATIVE OR NOT QUANT_TENSOR_NATIVE_DEFAULT)
    set(INS_ENB OFF)
else()
    set(INS_ENB ON)
endif()

message(DEBUG "QUANT_TENSOR_NATIVE         : ${QUANT_TENSOR_NATIVE}")
message(DEBUG "QUANT_TENSOR_NATIVE_DEFAULT : ${QUANT_TENSOR_NATIVE_DEFAULT}")
message(DEBUG "INS_ENB             : ${INS_ENB}")

option(QUANT_TENSOR_CPU_HBM          "quant-tensor: use memkind for CPU HBM" OFF)
option(QUANT_TENSOR_CPU_REPACK       "quant-tensor: use runtime weight conversion of Q4_0 to Q4_X_X" ON)
option(QUANT_TENSOR_CPU_KLEIDIAI     "quant-tensor: use KleidiAI optimized kernels if applicable" OFF)
option(QUANT_TENSOR_SSE42            "quant-tensor: enable SSE 4.2"          ${INS_ENB})
option(QUANT_TENSOR_AVX              "quant-tensor: enable AVX"              ${INS_ENB})
option(QUANT_TENSOR_AVX_VNNI         "quant-tensor: enable AVX-VNNI"         OFF)
option(QUANT_TENSOR_AVX2             "quant-tensor: enable AVX2"             ${INS_ENB})
option(QUANT_TENSOR_BMI2             "quant-tensor: enable BMI2"             ${INS_ENB})
option(QUANT_TENSOR_AVX512           "quant-tensor: enable AVX512F"          OFF)
option(QUANT_TENSOR_AVX512_VBMI      "quant-tensor: enable AVX512-VBMI"      OFF)
option(QUANT_TENSOR_AVX512_VNNI      "quant-tensor: enable AVX512-VNNI"      OFF)
option(QUANT_TENSOR_AVX512_BF16      "quant-tensor: enable AVX512-BF16"      OFF)
if (NOT MSVC)
    # in MSVC F16C and FMA is implied with AVX2/AVX512
    option(QUANT_TENSOR_FMA          "quant-tensor: enable FMA"              ${INS_ENB})
    option(QUANT_TENSOR_F16C         "quant-tensor: enable F16C"             ${INS_ENB})
    # MSVC does not seem to support AMX
    option(QUANT_TENSOR_AMX_TILE     "quant-tensor: enable AMX-TILE"         OFF)
    option(QUANT_TENSOR_AMX_INT8     "quant-tensor: enable AMX-INT8"         OFF)
    option(QUANT_TENSOR_AMX_BF16     "quant-tensor: enable AMX-BF16"         OFF)
endif()
option(QUANT_TENSOR_LASX             "quant-tensor: enable lasx"              ON)
option(QUANT_TENSOR_LSX              "quant-tensor: enable lsx"               ON)
option(QUANT_TENSOR_RVV              "quant-tensor: enable rvv"               ON)
option(QUANT_TENSOR_RV_ZFH           "quant-tensor: enable riscv zfh"         ON)
option(QUANT_TENSOR_RV_ZVFH          "quant-tensor: enable riscv zvfh"        ON)
option(QUANT_TENSOR_RV_ZICBOP        "quant-tensor: enable riscv zicbop"      ON)
option(QUANT_TENSOR_RV_ZIHINTPAUSE   "quant-tensor: enable riscv zihintpause" ON)
option(QUANT_TENSOR_RV_ZVFBFWMA      "quant-tensor: enable riscv zvfbfwma"    OFF)
option(QUANT_TENSOR_XTHEADVECTOR     "quant-tensor: enable xtheadvector"      OFF)
option(QUANT_TENSOR_VXE              "quant-tensor: enable vxe"               ${QUANT_TENSOR_NATIVE})

option(QUANT_TENSOR_CPU_ALL_VARIANTS "quant-tensor: build all variants of the CPU backend (requires QUANT_TENSOR_BACKEND_DL)" OFF)
set(QUANT_TENSOR_CPU_ARM_ARCH        "" CACHE STRING "quant-tensor: CPU architecture for ARM")
set(QUANT_TENSOR_CPU_POWERPC_CPUTYPE "" CACHE STRING "quant-tensor: CPU type for PowerPC")

# quant-tensor core
set(QUANT_TENSOR_SCHED_MAX_COPIES  "4" CACHE STRING "quant-tensor: max input copies for pipeline parallelism")
option(QUANT_TENSOR_CPU                             "quant-tensor: enable CPU backend"                        ON)
option(QUANT_TENSOR_SCHED_NO_REALLOC                "quant-tensor: disallow reallocations in quant-tensor-alloc (for debugging)" OFF)

# 3rd party libs / backends
option(QUANT_TENSOR_ACCELERATE                      "quant-tensor: enable Accelerate framework"               ON)
option(QUANT_TENSOR_BLAS                            "quant-tensor: use BLAS"                                  ${QUANT_TENSOR_BLAS_DEFAULT})
set(QUANT_TENSOR_BLAS_VENDOR ${QUANT_TENSOR_BLAS_VENDOR_DEFAULT} CACHE STRING
                                            "quant-tensor: BLAS library vendor")
option(QUANT_TENSOR_SGEMM                       "quant-tensor: use SGEMM (cpu-backend templated SGEMM kernels)"                             ${QUANT_TENSOR_SGEMM_DEFAULT})

option(QUANT_TENSOR_CUDA                            "quant-tensor: use CUDA"                                  OFF)
set   (QUANT_TENSOR_CUDA_CCCL_VERSION "" CACHE STRING "quant-tensor: CCCL git tag to fetch, empty to use the version bundled with the installed CUDA Toolkit")
# Fusion change (upstream CMakeLists.txt @ 4b326040f9303c302abf1ab9703261be2286b167): QUANT_TENSOR_CANN was never declared (dynamic backend registration in src/CMakeLists.txt checks it); declare OFF so the CANN backend is discoverable/gated like every other backend.
option(QUANT_TENSOR_CANN                            "quant-tensor: use CANN"                                  OFF)
option(QUANT_TENSOR_MUSA                            "quant-tensor: use MUSA"                                  OFF)
option(QUANT_TENSOR_CUDA_FORCE_MMQ                  "quant-tensor: use mmq kernels instead of cuBLAS"         OFF)
option(QUANT_TENSOR_CUDA_FORCE_CUBLAS               "quant-tensor: always use cuBLAS instead of mmq kernels"  OFF)
option(QUANT_TENSOR_CUDA_NO_PEER_COPY               "quant-tensor: do not use peer to peer copies"            OFF)
option(QUANT_TENSOR_CUDA_NO_VMM                     "quant-tensor: do not try to use CUDA VMM"                OFF)
option(QUANT_TENSOR_CUDA_FA                         "quant-tensor: compile quant-tensor FlashAttention CUDA kernels"  ON)
option(QUANT_TENSOR_CUDA_FA_ALL_QUANTS              "quant-tensor: compile all quants for FlashAttention"     OFF)
set   (QUANT_TENSOR_CUDA_FA_QUANTS "q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3" CACHE STRING
                                            "quant-tensor: FlashAttention K-V type combinations to compile, \"all\" or a list such as \"q8_0-q8_0;q8_0-q4_0\"")
option(QUANT_TENSOR_CUDA_GRAPHS                     "quant-tensor: use CUDA graphs (llama.cpp only)"          ${QUANT_TENSOR_CUDA_GRAPHS_DEFAULT})
option(QUANT_TENSOR_CUDA_NCCL                       "quant-tensor: use NVIDIA Collective Comm. Library"       ON)
set   (QUANT_TENSOR_CUDA_COMPRESSION_MODE "size" CACHE STRING
                                            "quant-tensor: cuda link binary compression mode; requires cuda 12.8+")
set_property(CACHE QUANT_TENSOR_CUDA_COMPRESSION_MODE PROPERTY STRINGS "none;speed;balance;size")

option(QUANT_TENSOR_HIP                             "quant-tensor: use HIP"                                   OFF)
option(QUANT_TENSOR_HIP_GRAPHS                      "quant-tensor: use HIP graph"                              ON)
option(QUANT_TENSOR_HIP_RCCL                        "quant-tensor: use ROCm Collective Comm. Library"         OFF)
option(QUANT_TENSOR_HIP_NO_VMM                      "quant-tensor: do not try to use HIP VMM"                 ON)
option(QUANT_TENSOR_HRX                             "quant-tensor: use HRX (experimental)"                    OFF)
option(QUANT_TENSOR_HIP_MMQ_MFMA                    "quant-tensor: enable MFMA MMA for CDNA in MMQ"           ON)
option(QUANT_TENSOR_HIP_EXPORT_METRICS              "quant-tensor: enable kernel perf metrics output"         OFF)
option(QUANT_TENSOR_MUSA_GRAPHS                     "quant-tensor: use MUSA graph, experimental, unstable"    OFF)
option(QUANT_TENSOR_MUSA_MUDNN_COPY                 "quant-tensor: enable muDNN for accelerated copy"         OFF)
option(QUANT_TENSOR_VULKAN                          "quant-tensor: use Vulkan"                                OFF)
option(QUANT_TENSOR_VULKAN_CHECK_RESULTS            "quant-tensor: run Vulkan op checks"                      OFF)
option(QUANT_TENSOR_VULKAN_DEBUG                    "quant-tensor: enable Vulkan debug output"                OFF)
option(QUANT_TENSOR_VULKAN_MEMORY_DEBUG             "quant-tensor: enable Vulkan memory debug output"         OFF)
option(QUANT_TENSOR_VULKAN_SHADER_DEBUG_INFO        "quant-tensor: enable Vulkan shader debug info"           OFF)
option(QUANT_TENSOR_VULKAN_VALIDATE                 "quant-tensor: enable Vulkan validation"                  OFF)
option(QUANT_TENSOR_VULKAN_RUN_TESTS                "quant-tensor: run Vulkan tests"                          OFF)
set   (QUANT_TENSOR_VULKAN_SPIRV_INCLUDE_DIR "" CACHE PATH "quant-tensor: override the SPIRV-Headers include directory")
option(QUANT_TENSOR_WEBGPU                          "quant-tensor: use WebGPU"                                OFF)
option(QUANT_TENSOR_WEBGPU_DEBUG                    "quant-tensor: enable WebGPU debug output"                OFF)
option(QUANT_TENSOR_WEBGPU_CPU_PROFILE              "quant-tensor: enable WebGPU profiling (CPU)"             OFF)
option(QUANT_TENSOR_WEBGPU_GPU_PROFILE              "quant-tensor: enable WebGPU profiling (GPU)"             OFF)
option(QUANT_TENSOR_WEBGPU_JSPI                     "quant-tensor: use JSPI for WebGPU"                       ON)
option(QUANT_TENSOR_ZDNN                            "quant-tensor: use zDNN"                                  OFF)
option(QUANT_TENSOR_VIRTGPU                         "quant-tensor: use the VirtGPU/Virglrenderer API Remoting frontend"     OFF)
option(QUANT_TENSOR_VIRTGPU_BACKEND                 "quant-tensor: build the VirtGPU/Virglrenderer API Remoting backend"    OFF)
option(QUANT_TENSOR_METAL                           "quant-tensor: use Metal"                                 ${QUANT_TENSOR_METAL_DEFAULT})
option(QUANT_TENSOR_METAL_NDEBUG                    "quant-tensor: disable Metal debugging"                   OFF)
option(QUANT_TENSOR_METAL_SHADER_DEBUG              "quant-tensor: compile Metal with -fno-fast-math"         OFF)
option(QUANT_TENSOR_METAL_EMBED_LIBRARY             "quant-tensor: embed Metal library"                       ${QUANT_TENSOR_METAL})
set   (QUANT_TENSOR_METAL_MACOSX_VERSION_MIN "" CACHE STRING
                                            "quant-tensor: metal minimum macOS version")
set   (QUANT_TENSOR_METAL_STD "" CACHE STRING       "quant-tensor: metal standard version (-std flag)")
set   (QUANT_TENSOR_METAL_TARGET_OS "macos" CACHE STRING
                                            "quant-tensor: metal -mtargetos OS name (macos, ios, xros, tvos)")
option(QUANT_TENSOR_OPENMP                          "quant-tensor: use OpenMP"                                ON)
option(QUANT_TENSOR_OPENMP_FETCH                    "quant-tensor: fetch LLVM OpenMP"                         OFF)
option(QUANT_TENSOR_RPC                             "quant-tensor: use RPC"                                   OFF)
option(QUANT_TENSOR_SYCL                            "quant-tensor: use SYCL"                                  OFF)
option(QUANT_TENSOR_SYCL_F16                        "quant-tensor: use 16 bit floats for sycl calculations"   OFF)
option(QUANT_TENSOR_SYCL_SUPPORT_XMX                "quant-tensor: build the XMX (DPAS) code paths in the SYCL backend" ON)
option(QUANT_TENSOR_SYCL_GRAPH                      "quant-tensor: enable graphs in the SYCL backend"         ON)
option(QUANT_TENSOR_SYCL_HOST_MEM_FALLBACK          "quant-tensor: allow host memory fallback in SYCL reorder (requires kernel 6.8+)" ON)
option(QUANT_TENSOR_SYCL_SUPPORT_LEVEL_ZERO_API     "quant-tensor: use Level Zero API in SYCL backend"  ON)
option(QUANT_TENSOR_SYCL_DNN                        "quant-tensor: enable oneDNN in the SYCL backend"         ON)
set   (QUANT_TENSOR_SYCL_TARGET "INTEL" CACHE STRING
                                            "quant-tensor: sycl target device")
set   (QUANT_TENSOR_SYCL_DEVICE_ARCH "" CACHE STRING
                                            "quant-tensor: sycl device architecture")

option(QUANT_TENSOR_OPENVINO                        "quant-tensor: use OPENVINO"                              OFF)
option(QUANT_TENSOR_ET                              "quant-tensor: use ET backend"                            OFF)
option(QUANT_TENSOR_ET_SYSEMU                       "quant-tensor: use ET backend via sysemu"                 OFF)

option(QUANT_TENSOR_OPENCL                          "quant-tensor: use OpenCL"                                OFF)
option(QUANT_TENSOR_OPENCL_PROFILING                "quant-tensor: use OpenCL profiling (increases overhead)" OFF)
option(QUANT_TENSOR_OPENCL_EMBED_KERNELS            "quant-tensor: embed kernels"                             ON)
option(QUANT_TENSOR_OPENCL_USE_ADRENO_KERNELS       "quant-tensor: use optimized kernels for Adreno"          ON)
option(QUANT_TENSOR_OPENCL_USE_ADRENO_BIN_KERNELS   "quant-tensor: load the Adreno binary kernel library"     ON)
option(QUANT_TENSOR_OPENCL_ADRENO_BIN_KERNELS_FETCH "quant-tensor: fetch the Adreno binary kernel library"    ON)
set   (QUANT_TENSOR_OPENCL_TARGET_VERSION "300" CACHE STRING
                                            "quant-tensor: OpenCL API version to target")

option(QUANT_TENSOR_HEXAGON                         "quant-tensor: enable Hexagon backend"                    OFF)

# toolchain for vulkan-shaders-gen
set   (QUANT_TENSOR_VULKAN_SHADERS_GEN_TOOLCHAIN "" CACHE FILEPATH "quant-tensor: toolchain file for vulkan-shaders-gen")

option(QUANT_TENSOR_ZENDNN                          "quant-tensor: use ZenDNN"                                OFF)
option(ZENDNN_ROOT                          "quant-tensor: path to ZenDNN installation"               "")
# Fusion-native backends added this wave (registration stubs / delegation; see
# docs/backend-verification-matrix.md). All default OFF and none claims
# verified compute: TPU/Trainium/Groq are stub-unverified (ops loud-fail by
# name), Nitro is not a tensor compute device at all, and Graviton is an
# aarch64-only cpu-backend delegation that refuses to configure elsewhere.
option(QUANT_TENSOR_TPU                             "quant-tensor: use TPU via PJRT/libtpu (unverified on hardware)" OFF)
option(QUANT_TENSOR_TRAINIUM                       "quant-tensor: use Trainium (stub, unverified)"           OFF)
option(QUANT_TENSOR_GRAVITON                        "quant-tensor: use Graviton aarch64 CPU (unverified)"     OFF)
option(QUANT_TENSOR_NITRO                           "quant-tensor: Nitro registration stub (not a compute device)" OFF)
option(QUANT_TENSOR_GROQ                            "quant-tensor: use Groq LPU (stub, unverified)"           OFF)
# Fusion-native candidate-accelerator registrations added this wave
# (honest registration stubs; see docs/backend-verification-matrix.md).
# All default OFF and none claims verified compute: ops loud-fail by
# name, training=false, and SDK detection fails cleanly when absent.
option(QUANT_TENSOR_GAUDI                           "quant-tensor: use Intel Gaudi (stub, unverified)"        OFF)
option(QUANT_TENSOR_TENSTORRENT                     "quant-tensor: use Tenstorrent (stub, unverified)"        OFF)
option(QUANT_TENSOR_IPU                             "quant-tensor: use Graphcore IPU (stub, unverified)"      OFF)
option(QUANT_TENSOR_CEREBRAS                        "quant-tensor: use Cerebras (stub, unverified)"           OFF)
option(QUANT_TENSOR_SAMBANOVA                       "quant-tensor: use SambaNova (stub, unverified)"          OFF)
# Fusion-native strategy registrations added this wave (thin registration in
# tensor-core; real implementations live in the quant engine, see
# docs/backend-verification-matrix.md). These register listed names whose
# tensor-core operations loud-fail by name; they claim no tensor-core
# execution path.
option(QUANT_TENSOR_IGPU_SHARED                     "quant-tensor: register IGPU_SHARED (thin stub)"          OFF)
option(QUANT_TENSOR_RAM_SWAP                        "quant-tensor: register RAM_SWAP (thin stub)"              OFF)
option(QUANT_TENSOR_DISTRIBUTED                     "quant-tensor: register DISTRIBUTED (thin stub)"           OFF)

# extra artifacts
option(QUANT_TENSOR_BUILD_TESTS    "quant-tensor: build tests"    ${QUANT_TENSOR_STANDALONE})
option(QUANT_TENSOR_BUILD_EXAMPLES "quant-tensor: build examples" ${QUANT_TENSOR_STANDALONE})

#
# dependencies
#

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED true)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED true)

set(THREADS_PREFER_PTHREAD_FLAG ON)

find_package(Threads REQUIRED)

include(GNUInstallDirs)

#
# build the library
#

add_subdirectory(src)

#
# tests and examples
#

# Fusion change (upstream CMakeLists.txt @ 4b326040f9303c302abf1ab9703261be2286b167): vendored tree ships no tests/ or examples/ dirs; guard so standalone configure succeeds instead of erroring on missing subdirs.
if (QUANT_TENSOR_BUILD_TESTS)
    if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt)
        enable_testing()
        add_subdirectory(tests)
    else()
        message(STATUS "QUANT_TENSOR_BUILD_TESTS=ON but no tests/ in vendored tree; skipping")
    endif()
endif ()

if (QUANT_TENSOR_BUILD_EXAMPLES)
    if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/examples/CMakeLists.txt)
        add_subdirectory(examples)
    else()
        message(STATUS "QUANT_TENSOR_BUILD_EXAMPLES=ON but no examples/ in vendored tree; skipping")
    endif()
endif ()

#
# install
#

include(CMakePackageConfigHelpers)

# all public headers
set(QUANT_TENSOR_PUBLIC_HEADERS
    include/quant_tensor.h
    include/quant_tensor_cpu.h
    include/quant_tensor_alloc.h
    include/quant_tensor_backend.h
    include/quant_tensor_blas.h
    include/quant_tensor_cann.h
    include/quant_tensor_cpp.h
    include/quant_tensor_cuda.h
    include/quant_tensor_opt.h
    include/quant_tensor_metal.h
    include/quant_tensor_rpc.h
    include/quant_tensor_virtgpu.h
    include/quant_tensor_sycl.h
    include/quant_tensor_vulkan.h
    include/quant_tensor_webgpu.h
    include/quant_tensor_zendnn.h
    include/quant_tensor_openvino.h
    include/quant_tensor_tpu.h
    include/quant_tensor_trainium.h
    include/quant_tensor_graviton.h
    include/quant_tensor_nitro.h
    include/quant_tensor_groq.h
    include/quant_tensor_igpu_shared.h
    include/quant_tensor_ram_swap.h
    include/quant_tensor_distributed.h
    include/quant_gguf.h)

set_target_properties(quant-tensor PROPERTIES PUBLIC_HEADER "${QUANT_TENSOR_PUBLIC_HEADERS}")
install(TARGETS quant-tensor LIBRARY PUBLIC_HEADER)
install(TARGETS quant-tensor-base LIBRARY)

if (QUANT_TENSOR_STANDALONE)
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/quant-tensor.pc.in
        ${CMAKE_CURRENT_BINARY_DIR}/quant_tensor.pc
        @ONLY)

    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/quant_tensor.pc
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
endif()

#
# Create CMake package
#



# Capture variables prefixed with QUANT_TENSOR_.

set(variable_set_statements
"
####### Expanded from @QUANT_TENSOR_VARIABLES_EXPANED@ by configure_package_config_file() #######
####### Any changes to this file will be overwritten by the next CMake run        #######

")

set(QUANT_TENSOR_SHARED_LIB ${BUILD_SHARED_LIBS})

get_cmake_property(all_variables VARIABLES)
foreach(variable_name IN LISTS all_variables)
    if(variable_name MATCHES "^QUANT_TENSOR_")
        string(REPLACE ";" "\\;"
               variable_value "${${variable_name}}")

        set(variable_set_statements
            "${variable_set_statements}set(${variable_name} \"${variable_value}\")\n")
    endif()
endforeach()

set(QUANT_TENSOR_VARIABLES_EXPANDED ${variable_set_statements})

# Create the CMake package and set install location.

set(QUANT_TENSOR_INSTALL_VERSION ${QUANT_TENSOR_VERSION})
set(QUANT_TENSOR_INCLUDE_INSTALL_DIR ${CMAKE_INSTALL_INCLUDEDIR} CACHE PATH "Location of header  files")
set(QUANT_TENSOR_LIB_INSTALL_DIR     ${CMAKE_INSTALL_LIBDIR}     CACHE PATH "Location of library files")
set(QUANT_TENSOR_BIN_INSTALL_DIR     ${CMAKE_INSTALL_BINDIR}     CACHE PATH "Location of binary  files")

configure_package_config_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/quant-tensor-config.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/quant-tensor-config.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/quant-tensor
    PATH_VARS QUANT_TENSOR_INCLUDE_INSTALL_DIR
              QUANT_TENSOR_LIB_INSTALL_DIR
              QUANT_TENSOR_BIN_INSTALL_DIR)

write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/quant-tensor-config-version.cmake
    VERSION ${QUANT_TENSOR_INSTALL_VERSION}
    COMPATIBILITY SameMajorVersion)

message(STATUS "quant-tensor version: ${QUANT_TENSOR_INSTALL_VERSION}")
message(STATUS "quant-tensor commit:  ${QUANT_TENSOR_BUILD_COMMIT}")

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/quant-tensor-config.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/quant-tensor-config-version.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/quant-tensor)

if (MSVC)
    set(MSVC_WARNING_FLAGS
        /wd4005  # Macro redefinition
        /wd4244  # Conversion from one type to another type, possible loss of data
        /wd4267  # Conversion from 'size_t' to a smaller type, possible loss of data
        /wd4305  # Conversion from 'type1' to 'type2', possible loss of data
        /wd4566  # Conversion from 'char' to 'wchar_t', possible loss of data
        /wd4996  # Disable POSIX deprecation warnings
        /wd4702  # Unreachable code warnings
    )
    set(MSVC_COMPILE_OPTIONS
        "$<$<COMPILE_LANGUAGE:C>:/utf-8>"
        "$<$<COMPILE_LANGUAGE:CXX>:/utf-8>"
    )
    function(configure_msvc_target target_name)
        if(TARGET ${target_name})
            target_compile_options(${target_name} PRIVATE ${MSVC_WARNING_FLAGS})
            target_compile_options(${target_name} PRIVATE ${MSVC_COMPILE_OPTIONS})
        endif()
    endfunction()

    configure_msvc_target(quant-tensor-base)
    configure_msvc_target(quant-tensor)
    configure_msvc_target(quant-tensor-cpu)
    configure_msvc_target(quant-tensor-cpu-x64)
    configure_msvc_target(quant-tensor-cpu-sse42)
    configure_msvc_target(quant-tensor-cpu-sandybridge)
    # __FMA__ and __F16C__ are not defined in MSVC, however they are implied with AVX2/AVX512
    # skipping            quant-tensor-cpu-ivybridge
    # skipping            quant-tensor-cpu-piledriver
    configure_msvc_target(quant-tensor-cpu-haswell)
    configure_msvc_target(quant-tensor-cpu-skylakex)
    configure_msvc_target(quant-tensor-cpu-cannonlake)
    configure_msvc_target(quant-tensor-cpu-cascadelake)
    configure_msvc_target(quant-tensor-cpu-icelake)
    # MSVC 2022 doesn't support BF16 intrinsics without `/arch:AVX10.1` ?!
    # https://learn.microsoft.com/en-us/cpp/intrinsics/x64-amd64-intrinsics-list?view=msvc-170
    # https://learn.microsoft.com/en-us/cpp/build/reference/arch-x64?view=msvc-170
    # skipping            quant-tensor-cpu-cooperlake
    # skipping            quant-tensor-cpu-zen4
    configure_msvc_target(quant-tensor-cpu-alderlake)
    # MSVC doesn't support AMX
    # skipping            quant-tensor-cpu-sapphirerapids

    if (QUANT_TENSOR_BUILD_EXAMPLES)
        configure_msvc_target(common-quant-tensor)
        configure_msvc_target(common)

        configure_msvc_target(mnist-common)
        configure_msvc_target(mnist-eval)
        configure_msvc_target(mnist-train)

        configure_msvc_target(gpt-2-ctx)
        configure_msvc_target(gpt-2-alloc)
        configure_msvc_target(gpt-2-backend)
        configure_msvc_target(gpt-2-sched)
        configure_msvc_target(gpt-2-quantize)
        configure_msvc_target(gpt-2-batched)

        configure_msvc_target(gpt-j)
        configure_msvc_target(gpt-j-quantize)

        configure_msvc_target(magika)
        configure_msvc_target(yolov3-tiny)
        configure_msvc_target(sam)

        configure_msvc_target(simple-ctx)
        configure_msvc_target(simple-backend)
    endif()

    if (QUANT_TENSOR_BUILD_TESTS)
        configure_msvc_target(test-mul-mat)
        configure_msvc_target(test-arange)
        configure_msvc_target(test-backend-ops)
        configure_msvc_target(test-cont)
        configure_msvc_target(test-conv-transpose)
        configure_msvc_target(test-conv-transpose-1d)
        configure_msvc_target(test-conv1d)
        configure_msvc_target(test-conv2d)
        configure_msvc_target(test-conv2d-dw)
        configure_msvc_target(test-customop)
        configure_msvc_target(test-dup)
        configure_msvc_target(test-opt)
        configure_msvc_target(test-pool)
    endif ()
endif()


# Mark all cached knobs as advanced when built as a subproject; a standalone
# configure keeps everything visible.
if (NOT QUANT_TENSOR_STANDALONE)
    get_cmake_property(quant_tensor_all_cache_vars CACHE_VARIABLES)
    foreach(quant_tensor_cache_var IN LISTS quant_tensor_all_cache_vars)
        if (NOT quant_tensor_cache_var STREQUAL "")
            mark_as_advanced(${quant_tensor_cache_var})
        endif()
    endforeach()
endif()
