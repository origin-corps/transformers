cmake_minimum_required(VERSION 3.19)
cmake_policy(SET CMP0114 NEW)

include(ExternalProject)

message(STATUS "Including the VirtGPU/Virglrenderer API Remoting")

# Download venus_hw.h from virglrenderer repository
ExternalProject_Add(
    venus_hw_header
    URL https://gitlab.freedesktop.org/virgl/virglrenderer/-/raw/virglrenderer-1.2.0/src/venus_hw.h
    DOWNLOAD_NO_EXTRACT YES
    DOWNLOAD_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include
    DOWNLOAD_NAME venus_hw.h
    CONFIGURE_COMMAND ""
    BUILD_COMMAND ""
    INSTALL_COMMAND ""
    LOG_DOWNLOAD ON
)

if (NOT QUANT_TENSOR_VIRTGPU_BACKEND STREQUAL "ONLY")
    message(STATUS "Enable the VirtGPU/Virglrenderer API Remoting frontend library")

    find_package(PkgConfig REQUIRED)
    pkg_check_modules(DRM REQUIRED libdrm)
    if (NOT QUANT_TENSOR_BACKEND_DL)
      # cannot simply use USE_VIRTGPU, as in the 'else()' case the
      # frontend isn't compiled
      target_compile_definitions(quant-tensor PUBLIC "QUANT_TENSOR_USE_VIRTGPU_FRONTEND")
    endif()

    quant_tensor_add_backend_library(quant-tensor-virtgpu
                             quant_tensor_backend_buffer.cpp
                             quant_tensor_backend.cpp
                             quant_tensor_backend_device.cpp
                             quant_tensor_backend_reg.cpp
                             quant_tensor_backend_buffer_type.cpp
                             virtgpu-apir.h
                             virtgpu-forward.gen.h
                             virtgpu.cpp
                             virtgpu-shm.cpp
                             virtgpu-utils.cpp
                             virtgpu-forward-device.cpp
                             virtgpu-forward-buffer-type.cpp
                             virtgpu-forward-buffer.cpp
                             virtgpu-forward-backend.cpp
                             virtgpu-forward-impl.h
                             apir_cs_quant_tensor-rpc-front.cpp
                             ../../include/quant_tensor_virtgpu.h)

    target_include_directories(quant-tensor-virtgpu PUBLIC /usr/include/libdrm/)

    target_link_libraries(quant-tensor-virtgpu PUBLIC ${DRM_LIBRARIES})
    target_include_directories(quant-tensor-virtgpu PUBLIC ${DRM_INCLUDE_DIRS})
    target_compile_options(quant-tensor-virtgpu PUBLIC ${DRM_CFLAGS_OTHER})

    target_include_directories(quant-tensor-virtgpu PUBLIC ./include)
    target_include_directories(quant-tensor-virtgpu PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

    # Ensure venus_hw.h is downloaded before building quant-tensor-virtgpu
    add_dependencies(quant-tensor-virtgpu venus_hw_header)

    target_compile_options(quant-tensor-virtgpu PRIVATE -std=c++20)
else()
    message(STATUS "Not building the VirtGPU/Virglrenderer API Remoting frontend library")
endif()

if (NOT QUANT_TENSOR_VIRTGPU_BACKEND STREQUAL "OFF")
    add_subdirectory("backend")
endif()
