# Fusion change (upstream src/CMakeLists.txt @ 4b326040f9303c302abf1ab9703261be2286b167): comment updated for SGEMM rename.
include(CheckCXXCompilerFlag)
include("../cmake/common.cmake")

add_compile_definitions(QUANT_TENSOR_SCHED_MAX_COPIES=${QUANT_TENSOR_SCHED_MAX_COPIES})

# enable libstdc++ assertions for debug builds
if (CMAKE_SYSTEM_NAME MATCHES "Linux")
    add_compile_definitions($<$<CONFIG:Debug>:_GLIBCXX_ASSERTIONS>)
endif()

if (NOT MSVC)
    if (QUANT_TENSOR_SANITIZE_THREAD)
        add_compile_options(-fsanitize=thread)
        link_libraries     (-fsanitize=thread)
    endif()

    if (QUANT_TENSOR_SANITIZE_ADDRESS)
        add_compile_options(-fsanitize=address -fno-omit-frame-pointer)
        link_libraries     (-fsanitize=address)
    endif()

    if (QUANT_TENSOR_SANITIZE_UNDEFINED)
        add_compile_options(-fsanitize=undefined)
        link_libraries     (-fsanitize=undefined)
    endif()
endif()

if (QUANT_TENSOR_FATAL_WARNINGS)
    if (CMAKE_CXX_COMPILER_ID MATCHES "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        list(APPEND C_FLAGS   -Werror)
        list(APPEND CXX_FLAGS -Werror)
    elseif (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        add_compile_options(/WX)
    endif()
endif()

if (QUANT_TENSOR_ALL_WARNINGS)
    if (NOT MSVC)
        list(APPEND WARNING_FLAGS -Wall -Wextra -Wpedantic -Wcast-qual -Wno-unused-function)
        list(APPEND C_FLAGS       -Wshadow -Wstrict-prototypes -Wpointer-arith -Wmissing-prototypes
                                  -Werror=implicit-int -Werror=implicit-function-declaration)
        list(APPEND CXX_FLAGS     -Wmissing-declarations -Wmissing-noreturn)

        list(APPEND C_FLAGS   ${WARNING_FLAGS})
        list(APPEND CXX_FLAGS ${WARNING_FLAGS})

        quant_tensor_get_flags(${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION})

        add_compile_options("$<$<COMPILE_LANGUAGE:C>:${C_FLAGS};${GF_C_FLAGS}>"
                            "$<$<COMPILE_LANGUAGE:CXX>:${CXX_FLAGS};${GF_CXX_FLAGS}>")
    else()
        # todo : msvc
        set(C_FLAGS   "")
        set(CXX_FLAGS "")
    endif()
endif()

if (QUANT_TENSOR_LTO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT result OUTPUT output)
    if (result)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)
    else()
        message(WARNING "IPO is not supported: ${output}")
    endif()
endif()

if (QUANT_TENSOR_CCACHE AND NOT CMAKE_C_COMPILER_LAUNCHER AND NOT CMAKE_CXX_COMPILER_LAUNCHER)
    find_program(QUANT_TENSOR_CCACHE_FOUND ccache)
    find_program(QUANT_TENSOR_SCCACHE_FOUND sccache)

    if (QUANT_TENSOR_CCACHE_FOUND OR QUANT_TENSOR_SCCACHE_FOUND)
        if(QUANT_TENSOR_CCACHE_FOUND)
            set(QUANT_TENSOR_CCACHE_VARIANT ccache)
        else()
            set(QUANT_TENSOR_CCACHE_VARIANT sccache)
        endif()
        # QT-TRACKED: should not be set globally
        if (QUANT_TENSOR_SYCL AND QUANT_TENSOR_CCACHE_FOUND AND WIN32)
            set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "ccache compiler_type=icl")
        else ()
            set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "${QUANT_TENSOR_CCACHE_VARIANT}")
        endif ()
        set(ENV{CCACHE_SLOPPINESS} time_macros)
        message(STATUS "${QUANT_TENSOR_CCACHE_VARIANT} found, compilation results will be cached. Disable with QUANT_TENSOR_CCACHE=OFF.")
    else()
        message(STATUS "Warning: ccache not found - consider installing it for faster compilation or disable this warning with QUANT_TENSOR_CCACHE=OFF")
    endif ()
endif()

# this version of Apple ld64 is buggy
execute_process(
    COMMAND ${CMAKE_C_COMPILER} ${CMAKE_EXE_LINKER_FLAGS} -Wl,-v
    ERROR_VARIABLE output
    OUTPUT_QUIET
)

if (output MATCHES "dyld-1015\.7")
    add_compile_definitions(HAVE_BUGGY_APPLE_LINKER)
endif()

# architecture specific
# QT-TRACKED: probably these flags need to be tweaked on some architectures
#       feel free to update the Makefile for your architecture and send a pull request or issue
message(STATUS "CMAKE_SYSTEM_PROCESSOR: ${CMAKE_SYSTEM_PROCESSOR}")
if (MSVC)
    string(TOLOWER "${CMAKE_GENERATOR_PLATFORM}" CMAKE_GENERATOR_PLATFORM_LWR)
    message(STATUS "CMAKE_GENERATOR_PLATFORM: ${CMAKE_GENERATOR_PLATFORM}")
else ()
    set(CMAKE_GENERATOR_PLATFORM_LWR "")
endif ()
quant_tensor_get_system_arch()
message(STATUS "QUANT_TENSOR_SYSTEM_ARCH: ${QUANT_TENSOR_SYSTEM_ARCH}")

if (NOT MSVC)
    if (QUANT_TENSOR_STATIC)
        if (UNIX AND NOT APPLE)
            set(CMAKE_FIND_LIBRARY_SUFFIXES ".a;.so")
        endif()
        add_link_options(-static)
        if (MINGW)
            add_link_options(-static-libgcc -static-libstdc++)
        endif()
    endif()
    if (QUANT_TENSOR_GPROF)
        add_compile_options(-pg)
    endif()
endif()

#
# POSIX conformance
#

# POSIX.1-2001 with XSI extensions provides clock_gettime, CLOCK_MONOTONIC, posix_memalign and M_PI.
# OpenBSD needs POSIX.1-2008 for locale_t. FreeBSD needs it for F_DUPFD_CLOEXEC and strnlen.
if (CMAKE_SYSTEM_NAME MATCHES "OpenBSD|FreeBSD")
    add_compile_definitions(_XOPEN_SOURCE=700)
elseif (CMAKE_SYSTEM_NAME MATCHES "AIX")
    # Don't define _XOPEN_SOURCE.  We need _ALL_SOURCE, which is the default,
    # in order to define _SC_PHYS_PAGES.
else()
    add_compile_definitions(_XOPEN_SOURCE=600)
endif()

# Data types, macros and functions related to controlling CPU affinity and
# some memory allocation are available on Linux through GNU extensions in libc
if (CMAKE_SYSTEM_NAME MATCHES "Linux" OR CMAKE_SYSTEM_NAME MATCHES "Android")
    add_compile_definitions(_GNU_SOURCE)
endif()

# RLIMIT_MEMLOCK came in BSD, is not specified in POSIX.1,
# and on macOS its availability depends on enabling Darwin extensions
# similarly on DragonFly, enabling BSD extensions is necessary
if (
    CMAKE_SYSTEM_NAME MATCHES "Darwin" OR
    CMAKE_SYSTEM_NAME MATCHES "iOS"    OR
    CMAKE_SYSTEM_NAME MATCHES "tvOS"   OR
    CMAKE_SYSTEM_NAME MATCHES "DragonFly"
)
    add_compile_definitions(_DARWIN_C_SOURCE)
endif()

# alloca is a non-standard interface that is not visible on BSDs when
# POSIX conformance is specified, but not all of them provide a clean way
# to enable it in such cases
if (CMAKE_SYSTEM_NAME MATCHES "FreeBSD")
    add_compile_definitions(__BSD_VISIBLE)
endif()
if (CMAKE_SYSTEM_NAME MATCHES "NetBSD")
    add_compile_definitions(_NETBSD_SOURCE)
endif()
if (CMAKE_SYSTEM_NAME MATCHES "OpenBSD")
    add_compile_definitions(_BSD_SOURCE)
endif()

if (WIN32)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()

# quant-tensor

if (QUANT_TENSOR_BACKEND_DL AND NOT BUILD_SHARED_LIBS)
    message(FATAL_ERROR "QUANT_TENSOR_BACKEND_DL requires BUILD_SHARED_LIBS")
endif()

add_library(quant-tensor-base
            ../include/quant_tensor.h
            ../include/quant_tensor_alloc.h
            ../include/quant_tensor_backend.h
            ../include/quant_tensor_cpp.h
            ../include/quant_tensor_opt.h
            ../include/quant_gguf.h
            quant_tensor.c
            quant_tensor.cpp
            quant_tensor_alloc.c
            quant_tensor_backend.cpp
            quant_tensor_backend_meta.cpp
            quant_tensor_opt.cpp
            quant_tensor_threading.cpp
            quant_tensor_threading.h
            quant_tensor_quants.c
            quant_tensor_quants.h
            quant_gguf.cpp)

set_target_properties(quant-tensor-base PROPERTIES
    VERSION ${QUANT_TENSOR_VERSION}
    SOVERSION ${QUANT_TENSOR_VERSION_MAJOR}
)

configure_file(quant_tensor_version.h.in ${CMAKE_CURRENT_BINARY_DIR}/quant_tensor_version.h @ONLY)

target_include_directories(quant-tensor-base PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})

# icx/icpx default to -fp-model=fast, which contracts and reassociates the reference quantizers, so their output
# depends on the compiler; keep quant-tensor-base IEEE-exact so the CPU reference matches gcc/clang builds
if (CMAKE_C_COMPILER_ID STREQUAL "IntelLLVM")
    target_compile_options(quant-tensor-base PRIVATE -fp-model=precise)
endif()
if (QUANT_TENSOR_BACKEND_DL)
    target_compile_definitions(quant-tensor-base PUBLIC QUANT_TENSOR_BACKEND_DL)
endif()

if (QUANT_TENSOR_SCHED_NO_REALLOC)
    target_compile_definitions(quant-tensor-base PUBLIC QUANT_TENSOR_SCHED_NO_REALLOC)
endif()

if (QUANT_TENSOR_OPENMP_FETCH)
    if (NOT QUANT_TENSOR_OPENMP)
        message(FATAL_ERROR "QUANT_TENSOR_OPENMP_FETCH requires QUANT_TENSOR_OPENMP")
    elseif (NOT WIN32 OR NOT (CMAKE_C_COMPILER_ID MATCHES "Clang"))
        message(FATAL_ERROR "QUANT_TENSOR_OPENMP_FETCH currently requires Clang on Windows")
    endif()

    set(QUANT_TENSOR_OPENMP_LLVM_VERSION "22.1.8")
    string(REGEX MATCH "^[0-9]+" QUANT_TENSOR_OPENMP_LLVM_VERSION_MAJOR "${QUANT_TENSOR_OPENMP_LLVM_VERSION}")
    string(REGEX MATCH "^[0-9]+" QUANT_TENSOR_OPENMP_COMPILER_VERSION_MAJOR "${CMAKE_C_COMPILER_VERSION}")
    if (NOT QUANT_TENSOR_OPENMP_COMPILER_VERSION_MAJOR STREQUAL QUANT_TENSOR_OPENMP_LLVM_VERSION_MAJOR)
        message(FATAL_ERROR "LLVM OpenMP ${QUANT_TENSOR_OPENMP_LLVM_VERSION} requires Clang ${QUANT_TENSOR_OPENMP_LLVM_VERSION_MAJOR}.x")
    endif()

    string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" QUANT_TENSOR_OPENMP_SYSTEM_PROCESSOR)
    if (QUANT_TENSOR_OPENMP_SYSTEM_PROCESSOR MATCHES "^(amd64|x86_64)$")
        set(QUANT_TENSOR_OPENMP_ARCH "x64")
        set(QUANT_TENSOR_OPENMP_INSTALLER_SUFFIX "win64")
        set(QUANT_TENSOR_OPENMP_INSTALLER_SHA256 "16e5709785fef73c854646241c4a92c5cd574318d1b33c63330dd7721903e55c")
    elseif (QUANT_TENSOR_OPENMP_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
        set(QUANT_TENSOR_OPENMP_ARCH "arm64")
        set(QUANT_TENSOR_OPENMP_INSTALLER_SUFFIX "woa64")
        set(QUANT_TENSOR_OPENMP_INSTALLER_SHA256 "76f44ef1ba6eeb5a65904e9500f042f588fade49952778ce48f0374daa934396")
    else()
        message(FATAL_ERROR "QUANT_TENSOR_OPENMP_FETCH does not support ${CMAKE_SYSTEM_PROCESSOR}")
    endif()

    set(QUANT_TENSOR_OPENMP_CACHE_DIR "${CMAKE_BINARY_DIR}/_deps")
    set(QUANT_TENSOR_OPENMP_ROOT "${QUANT_TENSOR_OPENMP_CACHE_DIR}/llvm-openmp-${QUANT_TENSOR_OPENMP_LLVM_VERSION}-${QUANT_TENSOR_OPENMP_ARCH}")
    set(QUANT_TENSOR_OPENMP_LIBRARY "${QUANT_TENSOR_OPENMP_ROOT}/lib/libomp.lib")
    set(QUANT_TENSOR_OPENMP_RUNTIME "${QUANT_TENSOR_OPENMP_ROOT}/bin/libomp.dll")
    set(QUANT_TENSOR_OPENMP_HEADER "${QUANT_TENSOR_OPENMP_ROOT}/include/omp.h")
    set(QUANT_TENSOR_OPENMP_LICENSE "${QUANT_TENSOR_OPENMP_ROOT}/LICENSE.TXT")
    set(QUANT_TENSOR_OPENMP_LICENSE_SHA256 "fdad1758a9e1f9d5a81e18879b3406772115edc92c24bfa36b70c654f325e8e4")

    if (NOT EXISTS "${QUANT_TENSOR_OPENMP_LIBRARY}" OR NOT EXISTS "${QUANT_TENSOR_OPENMP_RUNTIME}" OR NOT EXISTS "${QUANT_TENSOR_OPENMP_HEADER}")
        find_program(QUANT_TENSOR_OPENMP_7Z NAMES 7z 7zz 7za)
        if (NOT QUANT_TENSOR_OPENMP_7Z)
            message(FATAL_ERROR "QUANT_TENSOR_OPENMP_FETCH requires 7-Zip to extract the LLVM installer")
        endif()

        set(QUANT_TENSOR_OPENMP_INSTALLER "${QUANT_TENSOR_OPENMP_ROOT}/LLVM-${QUANT_TENSOR_OPENMP_LLVM_VERSION}-${QUANT_TENSOR_OPENMP_INSTALLER_SUFFIX}.exe")
        set(QUANT_TENSOR_OPENMP_EXTRACT_DIR "${QUANT_TENSOR_OPENMP_ROOT}/extract")
        set(QUANT_TENSOR_OPENMP_INSTALLER_URL "https://github.com/llvm/llvm-project/releases/download/llvmorg-${QUANT_TENSOR_OPENMP_LLVM_VERSION}/LLVM-${QUANT_TENSOR_OPENMP_LLVM_VERSION}-${QUANT_TENSOR_OPENMP_INSTALLER_SUFFIX}.exe")

        file(MAKE_DIRECTORY "${QUANT_TENSOR_OPENMP_EXTRACT_DIR}")
        file(DOWNLOAD "${QUANT_TENSOR_OPENMP_INSTALLER_URL}" "${QUANT_TENSOR_OPENMP_INSTALLER}"
            EXPECTED_HASH "SHA256=${QUANT_TENSOR_OPENMP_INSTALLER_SHA256}"
            SHOW_PROGRESS
            STATUS QUANT_TENSOR_OPENMP_DOWNLOAD_STATUS)
        list(GET QUANT_TENSOR_OPENMP_DOWNLOAD_STATUS 0 QUANT_TENSOR_OPENMP_DOWNLOAD_RESULT)
        if (NOT QUANT_TENSOR_OPENMP_DOWNLOAD_RESULT EQUAL 0)
            list(GET QUANT_TENSOR_OPENMP_DOWNLOAD_STATUS 1 QUANT_TENSOR_OPENMP_DOWNLOAD_ERROR)
            message(FATAL_ERROR "Failed to download LLVM OpenMP: ${QUANT_TENSOR_OPENMP_DOWNLOAD_ERROR}")
        endif()

        execute_process(
            COMMAND "${QUANT_TENSOR_OPENMP_7Z}" e -y "-o${QUANT_TENSOR_OPENMP_EXTRACT_DIR}" "${QUANT_TENSOR_OPENMP_INSTALLER}" -r libomp.lib libomp.dll omp.h
            RESULT_VARIABLE QUANT_TENSOR_OPENMP_EXTRACT_RESULT
            OUTPUT_QUIET)
        if (NOT QUANT_TENSOR_OPENMP_EXTRACT_RESULT EQUAL 0 OR
            NOT EXISTS "${QUANT_TENSOR_OPENMP_EXTRACT_DIR}/libomp.lib" OR
            NOT EXISTS "${QUANT_TENSOR_OPENMP_EXTRACT_DIR}/libomp.dll" OR
            NOT EXISTS "${QUANT_TENSOR_OPENMP_EXTRACT_DIR}/omp.h")
            message(FATAL_ERROR "Failed to extract libomp from ${QUANT_TENSOR_OPENMP_INSTALLER}")
        endif()

        file(MAKE_DIRECTORY "${QUANT_TENSOR_OPENMP_ROOT}/lib" "${QUANT_TENSOR_OPENMP_ROOT}/bin" "${QUANT_TENSOR_OPENMP_ROOT}/include")
        file(COPY "${QUANT_TENSOR_OPENMP_EXTRACT_DIR}/libomp.lib" DESTINATION "${QUANT_TENSOR_OPENMP_ROOT}/lib")
        file(COPY "${QUANT_TENSOR_OPENMP_EXTRACT_DIR}/libomp.dll" DESTINATION "${QUANT_TENSOR_OPENMP_ROOT}/bin")
        file(COPY "${QUANT_TENSOR_OPENMP_EXTRACT_DIR}/omp.h" DESTINATION "${QUANT_TENSOR_OPENMP_ROOT}/include")
        file(REMOVE_RECURSE "${QUANT_TENSOR_OPENMP_INSTALLER}" "${QUANT_TENSOR_OPENMP_EXTRACT_DIR}")
    endif()

    # The NSIS installer embeds LLVM's general license in its UI but does not install it as a file; use OpenMP's license to include its additional notices.
    if (EXISTS "${QUANT_TENSOR_OPENMP_LICENSE}")
        file(SHA256 "${QUANT_TENSOR_OPENMP_LICENSE}" QUANT_TENSOR_OPENMP_LICENSE_ACTUAL_SHA256)
    endif()
    if (NOT QUANT_TENSOR_OPENMP_LICENSE_ACTUAL_SHA256 STREQUAL QUANT_TENSOR_OPENMP_LICENSE_SHA256)
        file(DOWNLOAD "https://raw.githubusercontent.com/llvm/llvm-project/llvmorg-${QUANT_TENSOR_OPENMP_LLVM_VERSION}/openmp/LICENSE.TXT" "${QUANT_TENSOR_OPENMP_LICENSE}"
            EXPECTED_HASH "SHA256=${QUANT_TENSOR_OPENMP_LICENSE_SHA256}")
    endif()

    if (COMMAND license_add_file)
        license_add_file("LLVM OpenMP" "${QUANT_TENSOR_OPENMP_LICENSE}")
    endif()

    add_library(quant-tensor-openmp-c INTERFACE)
    target_compile_options(quant-tensor-openmp-c INTERFACE "$<$<COMPILE_LANGUAGE:C>:-fopenmp=libomp>")
    target_include_directories(quant-tensor-openmp-c SYSTEM INTERFACE "${QUANT_TENSOR_OPENMP_ROOT}/include")
    target_link_libraries(quant-tensor-openmp-c INTERFACE "${QUANT_TENSOR_OPENMP_LIBRARY}")

    add_library(quant-tensor-openmp-cxx INTERFACE)
    target_compile_options(quant-tensor-openmp-cxx INTERFACE "$<$<COMPILE_LANGUAGE:CXX>:-fopenmp=libomp>")
    target_include_directories(quant-tensor-openmp-cxx SYSTEM INTERFACE "${QUANT_TENSOR_OPENMP_ROOT}/include")
    target_link_libraries(quant-tensor-openmp-cxx INTERFACE "${QUANT_TENSOR_OPENMP_LIBRARY}")

    set(QUANT_TENSOR_OPENMP_RUNTIME_OUTPUT_DIR "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
    if (CMAKE_CONFIGURATION_TYPES)
        string(APPEND QUANT_TENSOR_OPENMP_RUNTIME_OUTPUT_DIR "/$<CONFIG>")
    endif()
    add_custom_target(quant-tensor-openmp-runtime ALL
        COMMAND ${CMAKE_COMMAND} -E make_directory "${QUANT_TENSOR_OPENMP_RUNTIME_OUTPUT_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${QUANT_TENSOR_OPENMP_RUNTIME}" "${QUANT_TENSOR_OPENMP_RUNTIME_OUTPUT_DIR}/libomp.dll"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${QUANT_TENSOR_OPENMP_LICENSE}" "${QUANT_TENSOR_OPENMP_RUNTIME_OUTPUT_DIR}/LICENSE-LLVM-OpenMP")
    add_dependencies(quant-tensor-base quant-tensor-openmp-runtime)
    install(FILES "${QUANT_TENSOR_OPENMP_RUNTIME}" DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(FILES "${QUANT_TENSOR_OPENMP_LICENSE}" DESTINATION ${CMAKE_INSTALL_BINDIR} RENAME LICENSE-LLVM-OpenMP)

    set(QUANT_TENSOR_OPENMP_TARGET_C quant-tensor-openmp-c)
    set(QUANT_TENSOR_OPENMP_TARGET_CXX quant-tensor-openmp-cxx)
    set(QUANT_TENSOR_OPENMP_ENABLED "ON" CACHE INTERNAL "")
elseif (QUANT_TENSOR_OPENMP)
    find_package(OpenMP)
    if (OpenMP_FOUND)
        set(QUANT_TENSOR_OPENMP_TARGET_C OpenMP::OpenMP_C)
        set(QUANT_TENSOR_OPENMP_TARGET_CXX OpenMP::OpenMP_CXX)
        set(QUANT_TENSOR_OPENMP_ENABLED "ON" CACHE INTERNAL "")
    else()
        set(QUANT_TENSOR_OPENMP_ENABLED "OFF" CACHE INTERNAL "")
        message(WARNING "OpenMP not found")
    endif()
else()
    set(QUANT_TENSOR_OPENMP_ENABLED "OFF" CACHE INTERNAL "")
endif()

if (QUANT_TENSOR_OPENMP_ENABLED)
    target_compile_definitions(quant-tensor-base PRIVATE QUANT_TENSOR_USE_OPENMP)
    target_link_libraries(quant-tensor-base PRIVATE ${QUANT_TENSOR_OPENMP_TARGET_C} ${QUANT_TENSOR_OPENMP_TARGET_CXX})
endif()

add_library(quant-tensor
            quant_tensor_backend_dl.cpp
            quant_tensor_backend_reg.cpp)
add_library(quant_tensor::quant-tensor ALIAS quant-tensor)

set_target_properties(quant-tensor PROPERTIES
    VERSION ${QUANT_TENSOR_VERSION}
    SOVERSION ${QUANT_TENSOR_VERSION_MAJOR}
)

if (QUANT_TENSOR_BACKEND_DIR)
    if (NOT QUANT_TENSOR_BACKEND_DL)
        message(FATAL_ERROR "QUANT_TENSOR_BACKEND_DIR requires QUANT_TENSOR_BACKEND_DL")
    endif()
    target_compile_definitions(quant-tensor PUBLIC QUANT_TENSOR_BACKEND_DIR="${QUANT_TENSOR_BACKEND_DIR}")
endif()

target_link_libraries(quant-tensor PUBLIC quant-tensor-base)

if (CMAKE_SYSTEM_NAME MATCHES "Linux")
    target_link_libraries(quant-tensor PRIVATE dl)
endif()

function(quant_tensor_add_backend_library backend)
    if (QUANT_TENSOR_BACKEND_DL)
        add_library(${backend} MODULE ${ARGN})
        # write the shared library to the output directory
        set_target_properties(${backend} PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
        target_compile_definitions(${backend} PRIVATE QUANT_TENSOR_BACKEND_DL)
        add_dependencies(quant-tensor ${backend})
        if (QUANT_TENSOR_BACKEND_DIR)
            install(TARGETS ${backend} LIBRARY DESTINATION ${QUANT_TENSOR_BACKEND_DIR})
        else()
            install(TARGETS ${backend} LIBRARY DESTINATION ${CMAKE_INSTALL_BINDIR})
        endif()
    else()
        add_library(${backend} ${ARGN})
        target_link_libraries(quant-tensor PUBLIC ${backend})
        install(TARGETS ${backend} LIBRARY)
    endif()

    target_link_libraries(${backend} PRIVATE quant-tensor-base)
    target_include_directories(${backend} PRIVATE ..)

    if (${BUILD_SHARED_LIBS})
        target_compile_definitions(${backend} PRIVATE QUANT_TENSOR_BACKEND_BUILD)
        target_compile_definitions(${backend} PUBLIC  QUANT_TENSOR_BACKEND_SHARED)
    endif()

    # Set versioning properties for all backend libraries
    # Building a MODULE library with a version is not supported on macOS (https://gitlab.kitware.com/cmake/cmake/-/issues/20782)
    if (NOT (APPLE AND QUANT_TENSOR_BACKEND_DL))
        set_target_properties(${backend} PROPERTIES
            VERSION ${QUANT_TENSOR_VERSION}
            SOVERSION ${QUANT_TENSOR_VERSION_MAJOR}
        )
    endif()

    if(NOT QUANT_TENSOR_AVAILABLE_BACKENDS)
        set(QUANT_TENSOR_AVAILABLE_BACKENDS "${backend}"
            CACHE INTERNAL "List of backends for cmake package")
    else()
        list(FIND QUANT_TENSOR_AVAILABLE_BACKENDS "${backend}" has_backend)
        if(has_backend EQUAL -1)
            set(QUANT_TENSOR_AVAILABLE_BACKENDS "${QUANT_TENSOR_AVAILABLE_BACKENDS};${backend}"
                CACHE INTERNAL "List of backends for cmake package")
        endif()
    endif()
endfunction()

function(quant_tensor_add_backend backend)
    string(TOUPPER "QUANT_TENSOR_${backend}" backend_id)
    if (${backend_id})
        string(TOLOWER "${backend}-backend" backend_target)
        add_subdirectory(${backend_target})
        message(STATUS "Including ${backend} backend")
        if (NOT QUANT_TENSOR_BACKEND_DL)
            string(TOUPPER "QUANT_TENSOR_USE_${backend}" backend_use)
            target_compile_definitions(quant-tensor PUBLIC ${backend_use})
        endif()
    endif()
endfunction()

function(quant_tensor_add_cpu_backend_variant tag_name)
    set(QUANT_TENSOR_CPU_TAG_NAME ${tag_name})
    # other: OPENMP SGEMM CPU_HBM
    if (QUANT_TENSOR_SYSTEM_ARCH STREQUAL "x86")
        foreach (feat NATIVE
                      SSE42
                      AVX AVX2 BMI2 AVX_VNNI FMA F16C
                      AVX512 AVX512_VBMI AVX512_VNNI AVX512_BF16
                      AMX_TILE AMX_INT8 AMX_BF16)
            set(QUANT_TENSOR_${feat} OFF)
        endforeach()

        foreach (feat ${ARGN})
            set(QUANT_TENSOR_${feat} ON)
        endforeach()
    elseif (QUANT_TENSOR_SYSTEM_ARCH STREQUAL "ARM")
        foreach (feat ${ARGN})
            set(QUANT_TENSOR_INTERNAL_${feat} ON)
        endforeach()
    elseif (QUANT_TENSOR_SYSTEM_ARCH STREQUAL "PowerPC")
        foreach (feat ${ARGN})
            set(QUANT_TENSOR_INTERNAL_${feat} ON)
        endforeach()
    elseif (QUANT_TENSOR_SYSTEM_ARCH STREQUAL "s390x")
        set(QUANT_TENSOR_NATIVE OFF)

        foreach (feat VXE2 NNPA)
            set(QUANT_TENSOR_INTERNAL_${feat} OFF)
        endforeach()

        foreach (feat ${ARGN})
            set(QUANT_TENSOR_INTERNAL_${feat} ON)
        endforeach()
    elseif (QUANT_TENSOR_SYSTEM_ARCH STREQUAL "riscv64")
        foreach (feat RVV)
            set(QUANT_TENSOR_INTERNAL_${feat} OFF)
        endforeach()

        foreach (feat ${ARGN})
            set(QUANT_TENSOR_INTERNAL_${feat} ON)
        endforeach()
    endif()

    quant_tensor_add_cpu_backend_variant_impl(${tag_name})
endfunction()

quant_tensor_add_backend(CPU)

if (QUANT_TENSOR_CPU_ALL_VARIANTS)
    if (NOT QUANT_TENSOR_BACKEND_DL)
        message(FATAL_ERROR "QUANT_TENSOR_CPU_ALL_VARIANTS requires QUANT_TENSOR_BACKEND_DL")
    elseif (QUANT_TENSOR_CPU_ARM_ARCH)
        message(FATAL_ERROR "Cannot use both QUANT_TENSOR_CPU_ARM_ARCH and QUANT_TENSOR_CPU_ALL_VARIANTS")
    endif()
    if (QUANT_TENSOR_SYSTEM_ARCH STREQUAL "x86")
        quant_tensor_add_cpu_backend_variant(x64)
        quant_tensor_add_cpu_backend_variant(sse42              SSE42)
        quant_tensor_add_cpu_backend_variant(sandybridge        SSE42 AVX)
        if (NOT MSVC)
            # __FMA__ and __F16C__ are not defined in MSVC, however they are implied with AVX2/AVX512
            quant_tensor_add_cpu_backend_variant(ivybridge      SSE42 AVX F16C)
            quant_tensor_add_cpu_backend_variant(piledriver     SSE42 AVX F16C FMA)
        endif()
        quant_tensor_add_cpu_backend_variant(haswell            SSE42 AVX F16C FMA AVX2 BMI2)
        quant_tensor_add_cpu_backend_variant(skylakex           SSE42 AVX F16C FMA AVX2 BMI2 AVX512)
        quant_tensor_add_cpu_backend_variant(cannonlake         SSE42 AVX F16C FMA AVX2 BMI2 AVX512 AVX512_VBMI)
        quant_tensor_add_cpu_backend_variant(cascadelake        SSE42 AVX F16C FMA AVX2 BMI2 AVX512 AVX512_VNNI)
        quant_tensor_add_cpu_backend_variant(icelake            SSE42 AVX F16C FMA AVX2 BMI2 AVX512 AVX512_VBMI AVX512_VNNI)
        if (NOT MSVC)
            # MSVC 2022 doesn't support BF16 intrinsics without `/arch:AVX10.1` ?!
            # https://learn.microsoft.com/en-us/cpp/intrinsics/x64-amd64-intrinsics-list?view=msvc-170
            # https://learn.microsoft.com/en-us/cpp/build/reference/arch-x64?view=msvc-170
            quant_tensor_add_cpu_backend_variant(cooperlake     SSE42 AVX F16C FMA AVX2 BMI2 AVX512 AVX512_VNNI AVX512_BF16)
            quant_tensor_add_cpu_backend_variant(zen4           SSE42 AVX F16C FMA AVX2 BMI2 AVX512 AVX512_VBMI AVX512_VNNI AVX512_BF16)
        endif()
        quant_tensor_add_cpu_backend_variant(alderlake          SSE42 AVX F16C FMA AVX2 BMI2 AVX_VNNI)
        if (NOT MSVC)
            # MSVC doesn't support AMX
            quant_tensor_add_cpu_backend_variant(sapphirerapids SSE42 AVX F16C FMA AVX2 BMI2 AVX512 AVX512_VBMI AVX512_VNNI AVX512_BF16 AMX_TILE AMX_INT8)
        endif()
    elseif(QUANT_TENSOR_SYSTEM_ARCH STREQUAL "ARM")
        if (CMAKE_SYSTEM_NAME MATCHES "Linux")
            # Many of these features are optional so we build versions with popular
            # combinations and name the backends based on the version they were
            # first released with
            quant_tensor_add_cpu_backend_variant(armv8.0_1)
            quant_tensor_add_cpu_backend_variant(armv8.2_1    DOTPROD)
            quant_tensor_add_cpu_backend_variant(armv8.2_2    DOTPROD FP16_VECTOR_ARITHMETIC)
            quant_tensor_add_cpu_backend_variant(armv8.2_3    DOTPROD FP16_VECTOR_ARITHMETIC SVE)
            quant_tensor_add_cpu_backend_variant(armv8.6_1    DOTPROD FP16_VECTOR_ARITHMETIC SVE MATMUL_INT8)
            quant_tensor_add_cpu_backend_variant(armv8.6_2    DOTPROD FP16_VECTOR_ARITHMETIC SVE MATMUL_INT8 SVE2)
            quant_tensor_add_cpu_backend_variant(armv9.2_1    DOTPROD FP16_VECTOR_ARITHMETIC SVE MATMUL_INT8 SME)
            quant_tensor_add_cpu_backend_variant(armv9.2_2    DOTPROD FP16_VECTOR_ARITHMETIC SVE MATMUL_INT8 SVE2 SME)
        elseif (CMAKE_SYSTEM_NAME MATCHES "Android")
            # Android-specific backends with SoC-compatible feature sets
            quant_tensor_add_cpu_backend_variant(android_armv8.0_1)
            quant_tensor_add_cpu_backend_variant(android_armv8.2_1    DOTPROD)
            quant_tensor_add_cpu_backend_variant(android_armv8.2_2    DOTPROD FP16_VECTOR_ARITHMETIC)
            quant_tensor_add_cpu_backend_variant(android_armv8.6_1    DOTPROD FP16_VECTOR_ARITHMETIC MATMUL_INT8)
            quant_tensor_add_cpu_backend_variant(android_armv9.0_1    DOTPROD MATMUL_INT8 FP16_VECTOR_ARITHMETIC SVE2)
            quant_tensor_add_cpu_backend_variant(android_armv9.2_1    DOTPROD MATMUL_INT8 FP16_VECTOR_ARITHMETIC SVE SME)
            quant_tensor_add_cpu_backend_variant(android_armv9.2_2    DOTPROD MATMUL_INT8 FP16_VECTOR_ARITHMETIC SVE SVE2 SME)
        elseif (APPLE)
            quant_tensor_add_cpu_backend_variant(apple_m1             DOTPROD)
            quant_tensor_add_cpu_backend_variant(apple_m2_m3          DOTPROD MATMUL_INT8)
            quant_tensor_add_cpu_backend_variant(apple_m4             DOTPROD MATMUL_INT8 NOSVE SME)
        else()
            message(FATAL_ERROR "Unsupported ARM target OS: ${CMAKE_SYSTEM_NAME}")
        endif()
    elseif (QUANT_TENSOR_SYSTEM_ARCH STREQUAL "PowerPC")
        if (CMAKE_SYSTEM_NAME MATCHES "Linux|AIX")
            quant_tensor_add_cpu_backend_variant(power0)
            quant_tensor_add_cpu_backend_variant(power7_1       POWER7)
            quant_tensor_add_cpu_backend_variant(power7_2       POWER7  VSX)
            quant_tensor_add_cpu_backend_variant(power8_1       POWER8)
            quant_tensor_add_cpu_backend_variant(power8_2       POWER8  VSX)
            quant_tensor_add_cpu_backend_variant(power9         POWER9  VSX)
            quant_tensor_add_cpu_backend_variant(power10        POWER10 VSX)
            # POWER11 backend: only if compiler supports -mcpu=power11
            check_cxx_compiler_flag("-mcpu=power11" QUANT_TENSOR_CXX_SUPPORTS_POWER11)
            if (QUANT_TENSOR_CXX_SUPPORTS_POWER11)
                message(STATUS "Compiler supports -mcpu=power11, enabling POWER11 backend")
                quant_tensor_add_cpu_backend_variant(power11 POWER11 VSX)
            else()
                message(STATUS "Skipping POWER11 backend: compiler does not support -mcpu=power11")
            endif()
        else()
            message(FATAL_ERROR "Unsupported PowerPC target OS: ${CMAKE_SYSTEM_NAME}")
        endif()
    elseif (QUANT_TENSOR_SYSTEM_ARCH STREQUAL "s390x")
        if (CMAKE_SYSTEM_NAME MATCHES "Linux")
            quant_tensor_add_cpu_backend_variant(z15    Z15 VXE2)
            quant_tensor_add_cpu_backend_variant(z16    Z16 VXE2 NNPA)

            # check if compiler supports "-march=z17" codename
            check_cxx_compiler_flag("-march=arch15" QUANT_TENSOR_CXX_SUPPORTS_Z17)
            if (QUANT_TENSOR_CXX_SUPPORTS_Z17)
                quant_tensor_add_cpu_backend_variant(arch15 Z17 VXE2 NNPA)
            else()
                message(WARNING "Skipping z17 target: compiler must be GCC 15.1 and later")
            endif()
        else()
            message(FATAL_ERROR "Unsupported s390x target OS: ${CMAKE_SYSTEM_NAME}")
        endif()
    elseif (QUANT_TENSOR_SYSTEM_ARCH STREQUAL "riscv64")
        if (CMAKE_SYSTEM_NAME MATCHES "Linux")
            quant_tensor_add_cpu_backend_variant(riscv64_0)
            quant_tensor_add_cpu_backend_variant(riscv64_v   RVV)
        else()
            message(FATAL_ERROR "Unsupported RISC-V target OS: ${CMAKE_SYSTEM_NAME}")
        endif()
    else()
        message(FATAL_ERROR "QUANT_TENSOR_CPU_ALL_VARIANTS not yet supported with ${QUANT_TENSOR_SYSTEM_ARCH} on ${CMAKE_SYSTEM_NAME}")
    endif()
elseif (QUANT_TENSOR_CPU)
    quant_tensor_add_cpu_backend_variant_impl("")
endif()

quant_tensor_add_backend(BLAS)
quant_tensor_add_backend(CANN)
quant_tensor_add_backend(CUDA)
quant_tensor_add_backend(ET)
quant_tensor_add_backend(HIP)
quant_tensor_add_backend(HRX)
quant_tensor_add_backend(METAL)
quant_tensor_add_backend(MUSA)
quant_tensor_add_backend(RPC)
quant_tensor_add_backend(VirtGPU)
quant_tensor_add_backend(SYCL)
quant_tensor_add_backend(Vulkan)
quant_tensor_add_backend(WebGPU)
quant_tensor_add_backend(zDNN)
quant_tensor_add_backend(OpenCL)
quant_tensor_add_backend(Hexagon)
quant_tensor_add_backend(ZenDNN)
quant_tensor_add_backend(OPENVINO)
# Fusion-native backends added this wave: registration stubs (TPU/Trainium/
# Groq/Nitro, ops loud-fail by name) and the aarch64-only Graviton
# cpu-backend delegation (refuses to configure on non-aarch64 hosts).
# Graviton is listed after the CPU backend above so its CMakeLists can
# require the quant-tensor-cpu target it delegates to.
quant_tensor_add_backend(TPU)
quant_tensor_add_backend(Trainium)
quant_tensor_add_backend(Graviton)
quant_tensor_add_backend(Nitro)
quant_tensor_add_backend(Groq)
quant_tensor_add_backend(Distributed)
# Fusion-native candidate-accelerator registrations added this wave:
# honest stubs (ops loud-fail by name, training=false) so no candidate
# accelerator name remains unlisted.
quant_tensor_add_backend(Gaudi)
quant_tensor_add_backend(Tenstorrent)
quant_tensor_add_backend(IPU)
quant_tensor_add_backend(Cerebras)
quant_tensor_add_backend(SambaNova)
# Fusion-native strategy registrations (thin tensor-core stubs; real
# implementations live in the quant engine). The igpu-shared and ram-swap
# directories are wired manually, replicating quant_tensor_add_backend()
# exactly, because that helper derives its CMake variable and compile
# definition by upper-casing the backend argument: a hyphenated argument
# would produce invalid identifiers (QUANT_TENSOR_IGPU-SHARED), while an
# unhyphenated argument would derive the wrong directory name. The public
# identifiers therefore use underscores (QUANT_TENSOR_USE_IGPU_SHARED,
# QUANT_TENSOR_USE_RAM_SWAP) while directories/targets keep hyphens.
if (QUANT_TENSOR_IGPU_SHARED)
    add_subdirectory(igpu-shared-backend)
    message(STATUS "Including IGPU-Shared backend")
    if (NOT QUANT_TENSOR_BACKEND_DL)
        target_compile_definitions(quant-tensor PUBLIC QUANT_TENSOR_USE_IGPU_SHARED)
    endif()
endif()
if (QUANT_TENSOR_RAM_SWAP)
    add_subdirectory(ram-swap-backend)
    message(STATUS "Including RAM-Swap backend")
    if (NOT QUANT_TENSOR_BACKEND_DL)
        target_compile_definitions(quant-tensor PUBLIC QUANT_TENSOR_USE_RAM_SWAP)
    endif()
endif()

foreach (target quant-tensor-base quant-tensor)
    target_include_directories(${target} PUBLIC    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include> $<INSTALL_INTERFACE:include>)
    target_compile_features   (${target} PRIVATE c_std_11 cxx_std_17) # don't bump
endforeach()

target_link_libraries(quant-tensor-base PRIVATE Threads::Threads)

if (MATH_LIBRARY)
    target_link_libraries(quant-tensor-base PRIVATE ${MATH_LIBRARY})
elseif (NOT WIN32 AND NOT DEFINED ENV{ONEAPI_ROOT})
    target_link_libraries(quant-tensor-base PRIVATE m)
endif()

if (CMAKE_SYSTEM_NAME MATCHES "Android")
    target_link_libraries(quant-tensor-base PRIVATE dl)
endif()

if(CMAKE_SYSTEM_NAME MATCHES "visionOS")
    target_compile_definitions(quant-tensor-base PUBLIC _DARWIN_C_SOURCE)
endif()

if (BUILD_SHARED_LIBS)
    foreach (target quant-tensor-base quant-tensor)
        set_target_properties(${target} PROPERTIES
            POSITION_INDEPENDENT_CODE ON
            C_VISIBILITY_PRESET hidden
            CXX_VISIBILITY_PRESET hidden
        )
        target_compile_definitions(${target} PRIVATE QUANT_TENSOR_BUILD)
        target_compile_definitions(${target} PUBLIC  QUANT_TENSOR_SHARED)
    endforeach()
endif()
