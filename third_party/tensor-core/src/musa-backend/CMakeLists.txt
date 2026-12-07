# Fusion change (upstream src/musa-backend/CMakeLists.txt @ 4b326040f9303c302abf1ab9703261be2286b167): point shared CUDA/MUSA source globs at the Fusion cuda-backend / musa-backend dirs.
if (NOT EXISTS $ENV{MUSA_PATH})
    if (NOT EXISTS /opt/musa)
        set(MUSA_PATH /usr/local/musa)
    else()
        set(MUSA_PATH /opt/musa)
    endif()
else()
    set(MUSA_PATH $ENV{MUSA_PATH})
endif()

set(CMAKE_C_COMPILER "${MUSA_PATH}/bin/clang")
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_COMPILER "${MUSA_PATH}/bin/clang++")
set(CMAKE_CXX_EXTENSIONS OFF)

list(APPEND CMAKE_MODULE_PATH "${MUSA_PATH}/cmake")

find_package(MUSAToolkit)

if (MUSAToolkit_FOUND)
    message(STATUS "MUSA Toolkit found")

    if (NOT DEFINED MUSA_ARCHITECTURES)
        set(MUSA_ARCHITECTURES "22;31")
    endif()
    if ("21" IN_LIST MUSA_ARCHITECTURES)
        message(WARNING "MUSA architecture 21 (MTT S70, MTT S80, MTT S3000) is deprecated and no longer tested")
    endif()
    message(STATUS "Using MUSA architectures: ${MUSA_ARCHITECTURES}")

    file(GLOB   QUANT_TENSOR_HEADERS_MUSA "../cuda-backend/*.cuh")
    list(APPEND QUANT_TENSOR_HEADERS_MUSA "../../include/quant_tensor_cuda.h")
    list(APPEND QUANT_TENSOR_HEADERS_MUSA "../musa-backend/mudnn.cuh")

    file(GLOB   QUANT_TENSOR_SOURCES_MUSA "../cuda-backend/*.cu")
    file(GLOB   SRCS "../cuda-backend/template-instances/mmq*.cu")
    list(APPEND QUANT_TENSOR_SOURCES_MUSA ${SRCS})

    if (QUANT_TENSOR_MUSA_MUDNN_COPY)
        file(GLOB   SRCS "../musa-backend/*.cu")
        list(APPEND QUANT_TENSOR_SOURCES_MUSA ${SRCS})
        add_compile_definitions(QUANT_TENSOR_MUSA_MUDNN_COPY)
    endif()

    quant_tensor_cuda_fattn_instances(${CMAKE_CURRENT_SOURCE_DIR}/../cuda-backend SRCS)
    list(APPEND QUANT_TENSOR_SOURCES_MUSA ${SRCS})

    set_source_files_properties(${QUANT_TENSOR_SOURCES_MUSA} PROPERTIES LANGUAGE CXX)
    foreach(SOURCE ${QUANT_TENSOR_SOURCES_MUSA})
        set(COMPILE_FLAGS "-Od3 -fno-strict-aliasing -ffast-math -fsigned-char -x musa -mtgpu -fmusa-flush-denormals-to-zero")
        foreach(ARCH ${MUSA_ARCHITECTURES})
            set(COMPILE_FLAGS "${COMPILE_FLAGS} --cuda-gpu-arch=mp_${ARCH}")
        endforeach()
        set_property(SOURCE ${SOURCE} PROPERTY COMPILE_FLAGS ${COMPILE_FLAGS})
    endforeach()

    quant_tensor_add_backend_library(quant-tensor-musa
                             ${QUANT_TENSOR_HEADERS_MUSA}
                             ${QUANT_TENSOR_SOURCES_MUSA}
                            )

    # QT-UNVERIFIED-GPU: do not use CUDA definitions for MUSA
    if (NOT QUANT_TENSOR_BACKEND_DL)
        target_compile_definitions(quant-tensor PUBLIC QUANT_TENSOR_USE_CUDA)
    endif()

    add_compile_definitions(QUANT_TENSOR_USE_MUSA)

    if (QUANT_TENSOR_MUSA_GRAPHS)
        add_compile_definitions(QUANT_TENSOR_MUSA_GRAPHS)
    endif()

    if (QUANT_TENSOR_CUDA_FORCE_MMQ)
        add_compile_definitions(QUANT_TENSOR_CUDA_FORCE_MMQ)
    endif()

    if (QUANT_TENSOR_CUDA_FORCE_CUBLAS)
        add_compile_definitions(QUANT_TENSOR_CUDA_FORCE_CUBLAS)
    endif()

    if (QUANT_TENSOR_CUDA_NO_VMM)
        add_compile_definitions(QUANT_TENSOR_CUDA_NO_VMM)
    endif()

    if (NOT QUANT_TENSOR_CUDA_FA)
        add_compile_definitions(QUANT_TENSOR_CUDA_NO_FA)
    endif()

    if (QUANT_TENSOR_CUDA_NO_PEER_COPY)
        add_compile_definitions(QUANT_TENSOR_CUDA_NO_PEER_COPY)
    endif()

    if (QUANT_TENSOR_STATIC)
        target_link_libraries(quant-tensor-musa PRIVATE MUSA::musart_static MUSA::mublas_static)
        # QT-UNVERIFIED-GPU: mudnn has not provided static libraries yet
        # if (QUANT_TENSOR_MUSA_MUDNN_COPY)
        #     target_link_libraries(quant-tensor-musa PRIVATE mudnn_static)
        # endif()
    else()
        target_link_libraries(quant-tensor-musa PRIVATE MUSA::musart MUSA::mublas)
        if (QUANT_TENSOR_MUSA_MUDNN_COPY)
            target_link_libraries(quant-tensor-musa PRIVATE mudnn)
        endif()
    endif()

    if (QUANT_TENSOR_CUDA_NO_VMM)
        # No VMM requested, no need to link directly with the musa driver lib (libmusa.so)
    else()
        target_link_libraries(quant-tensor-musa PRIVATE MUSA::musa_driver)
    endif()
else()
    message(FATAL_ERROR "MUSA Toolkit not found")
endif()
