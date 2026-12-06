message(STATUS "Using RPC backend")

quant_tensor_add_backend_library(quant-tensor-rpc
                         rpc-backend.cpp
                         log.cpp
                         transport.cpp
                        )

if (WIN32)
    target_link_libraries(quant-tensor-rpc PRIVATE ws2_32)
endif()

# RDMA auto-detection: Linux RoCE/IB via libibverbs, Apple RDMA-over-Thunderbolt via librdma
if (APPLE)
    set(RDMA_LIB_NAME rdma)
    set(RDMA_DESC "Apple RDMA-over-Thunderbolt, UC")
elseif (NOT WIN32)
    set(RDMA_LIB_NAME ibverbs)
    set(RDMA_DESC "auto-detected")
endif()

if (RDMA_LIB_NAME)
    find_library(RDMA_LIB ${RDMA_LIB_NAME})
    if (RDMA_LIB)
        option(QUANT_TENSOR_RPC_RDMA "quant-tensor: enable RDMA transport for RPC" ON)
    else()
        option(QUANT_TENSOR_RPC_RDMA "quant-tensor: enable RDMA transport for RPC" OFF)
    endif()
else()
    set(QUANT_TENSOR_RPC_RDMA OFF CACHE BOOL "RDMA not available on this platform" FORCE)
endif()

if (QUANT_TENSOR_RPC_RDMA)
    if (NOT RDMA_LIB)
        find_library(RDMA_LIB ${RDMA_LIB_NAME} REQUIRED)
    endif()
    target_compile_definitions(quant-tensor-rpc PRIVATE QUANT_TENSOR_RPC_RDMA)
    if (APPLE)
        # librdma.dylib only exists on macOS 26.2 and later. Link it weakly so a build made
        # where it exists still loads where it does not; checked at runtime before use
        # but with BUILD_SHARED_LIBS=OFF quant-tensor-rpc is a static archive and never links
        # so the librdma symbols used by transport-apple.cpp stay undefined.
        target_link_options(quant-tensor-rpc PUBLIC "LINKER:-weak_library,${RDMA_LIB}")
        target_compile_definitions(quant-tensor-rpc PRIVATE QUANT_TENSOR_RPC_RDMA_APPLE)
        target_sources(quant-tensor-rpc PRIVATE transport-apple.cpp)
    else()
        target_link_libraries(quant-tensor-rpc PRIVATE ${RDMA_LIB})
    endif()
    message(STATUS "  RDMA transport enabled (${RDMA_DESC})")
else()
    message(STATUS "  RDMA transport disabled")
endif()
