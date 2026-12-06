cmake_minimum_required(VERSION 3.19)
cmake_policy(SET CMP0114 NEW)
cmake_policy(SET CMP0116 NEW)
if (POLICY CMP0147)
    # Parallel build custom build steps
    cmake_policy(SET CMP0147 NEW)
endif()

find_package(Vulkan COMPONENTS glslc REQUIRED)

if (DEFINED ENV{VULKAN_SDK})
    list(APPEND CMAKE_PREFIX_PATH "$ENV{VULKAN_SDK}")
endif()
find_package(SPIRV-Headers CONFIG REQUIRED)

if (QUANT_TENSOR_VULKAN_SPIRV_INCLUDE_DIR)
    set_property(TARGET SPIRV-Headers::SPIRV-Headers PROPERTY
        INTERFACE_INCLUDE_DIRECTORIES "${QUANT_TENSOR_VULKAN_SPIRV_INCLUDE_DIR}")
endif()

if (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    # Parallel build object files
    add_definitions(/MP)
endif()

function(detect_host_compiler)
    if (CMAKE_HOST_SYSTEM_NAME STREQUAL "Windows")
        find_program(HOST_C_COMPILER NAMES cl gcc clang NO_CMAKE_FIND_ROOT_PATH)
        find_program(HOST_CXX_COMPILER NAMES cl g++ clang++ NO_CMAKE_FIND_ROOT_PATH)
    else()
        find_program(HOST_C_COMPILER NAMES gcc clang NO_CMAKE_FIND_ROOT_PATH)
        find_program(HOST_CXX_COMPILER NAMES g++ clang++ NO_CMAKE_FIND_ROOT_PATH)
    endif()
    set(HOST_C_COMPILER "${HOST_C_COMPILER}" PARENT_SCOPE)
    set(HOST_CXX_COMPILER "${HOST_CXX_COMPILER}" PARENT_SCOPE)
endfunction()

# Function to test shader extension support
# Parameters:
#  EXTENSION_NAME - Name of the extension to test (e.g., "GL_EXT_integer_dot_product")
#  TEST_SHADER_FILE - Path to the test shader file
#  RESULT_VARIABLE - Name of the variable to set (ON/OFF) based on test result
function(test_shader_extension_support EXTENSION_NAME TEST_SHADER_FILE RESULT_VARIABLE)
    execute_process(
        COMMAND ${Vulkan_GLSLC_EXECUTABLE} -o - -fshader-stage=compute --target-env=vulkan1.3 "${TEST_SHADER_FILE}"
        OUTPUT_VARIABLE glslc_output
        ERROR_VARIABLE glslc_error
    )

    if (${glslc_error} MATCHES ".*extension not supported: ${EXTENSION_NAME}.*")
        message(STATUS "${EXTENSION_NAME} not supported by glslc")
        set(${RESULT_VARIABLE} OFF PARENT_SCOPE)
    else()
        message(STATUS "${EXTENSION_NAME} supported by glslc")
        set(${RESULT_VARIABLE} ON PARENT_SCOPE)
        add_compile_definitions(${RESULT_VARIABLE})

        # Ensure the extension support is forwarded to vulkan-shaders-gen
        list(APPEND VULKAN_SHADER_GEN_CMAKE_ARGS -D${RESULT_VARIABLE}=ON)
        set(VULKAN_SHADER_GEN_CMAKE_ARGS "${VULKAN_SHADER_GEN_CMAKE_ARGS}" PARENT_SCOPE)
    endif()
endfunction()

if (Vulkan_FOUND)
    message(STATUS "Vulkan found")

    quant_tensor_add_backend_library(quant-tensor-vulkan
                             vulkan-backend.cpp
                             ../../include/quant_tensor_vulkan.h
                             vulkan-backend-types.h
                             vulkan-backend-push-constants.h
                             vulkan-backend-common.h
                             vulkan-backend-buffers.cpp
                             vulkan-backend-comm.cpp
                             vulkan-backend-debug.cpp
                            )

    # hide symbols, so dlclosed duplicate copies cannot interpose them
    set_target_properties(quant-tensor-vulkan PROPERTIES
                          CXX_VISIBILITY_PRESET hidden
                          VISIBILITY_INLINES_HIDDEN ON)

    set(VULKAN_SHADER_GEN_CMAKE_ARGS "")

    # Test all shader extensions
    test_shader_extension_support(
        "GL_KHR_cooperative_matrix"
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/coopmat.comp"
        "QUANT_TENSOR_VULKAN_COOPMAT_GLSLC_SUPPORT"
    )

    test_shader_extension_support(
        "GL_NV_cooperative_matrix2"
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/coopmat2.comp"
        "QUANT_TENSOR_VULKAN_COOPMAT2_GLSLC_SUPPORT"
    )

    test_shader_extension_support(
        "GL_NV_cooperative_matrix_decode_vector"
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/coopmat2_decode_vector.comp"
        "QUANT_TENSOR_VULKAN_COOPMAT2_DECODE_VECTOR_GLSLC_SUPPORT"
    )

    test_shader_extension_support(
        "GL_EXT_cooperative_matrix_maintenance1"
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/coopmat_maintenance1.comp"
        "QUANT_TENSOR_VULKAN_COOPMAT_MAINTENANCE1_GLSLC_SUPPORT"
    )

    test_shader_extension_support(
        "GL_EXT_integer_dot_product"
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/integer_dot.comp"
        "QUANT_TENSOR_VULKAN_INTEGER_DOT_GLSLC_SUPPORT"
    )

    test_shader_extension_support(
        "GL_EXT_bfloat16"
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/bfloat16.comp"
        "QUANT_TENSOR_VULKAN_BFLOAT16_GLSLC_SUPPORT"
    )

    test_shader_extension_support(
        "GL_EXT_float_e2m1"
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/float_e2m1.comp"
        "QUANT_TENSOR_VULKAN_FLOAT_E2M1_GLSLC_SUPPORT"
    )

    test_shader_extension_support(
        "GL_EXT_float_e4m3"
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/float_e4m3.comp"
        "QUANT_TENSOR_VULKAN_FLOAT_E4M3_GLSLC_SUPPORT"
    )

    target_link_libraries(quant-tensor-vulkan PRIVATE Vulkan::Vulkan SPIRV-Headers::SPIRV-Headers)
    target_include_directories(quant-tensor-vulkan PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

    # Workaround to the "can't dereference invalidated vector iterator" bug in clang-cl debug build
    # Possibly relevant: https://stackoverflow.com/questions/74748276/visual-studio-no-displays-the-correct-length-of-stdvector
    if (MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        add_compile_definitions(_ITERATOR_DEBUG_LEVEL=0)
    endif()

    if (QUANT_TENSOR_VULKAN_CHECK_RESULTS)
        add_compile_definitions(QUANT_TENSOR_VULKAN_CHECK_RESULTS)
        # the result-checking path computes a CPU reference graph via
        # quant_tensor_graph_compute_with_ctx(), which is defined in quant-tensor-cpu
        target_link_libraries(quant-tensor-vulkan PRIVATE quant-tensor-cpu)
    endif()

    if (QUANT_TENSOR_VULKAN_DEBUG)
        add_compile_definitions(QUANT_TENSOR_VULKAN_DEBUG)
    endif()

    if (QUANT_TENSOR_VULKAN_MEMORY_DEBUG)
        add_compile_definitions(QUANT_TENSOR_VULKAN_MEMORY_DEBUG)
    endif()

    if (QUANT_TENSOR_VULKAN_SHADER_DEBUG_INFO)
        add_compile_definitions(QUANT_TENSOR_VULKAN_SHADER_DEBUG_INFO)
        list(APPEND VULKAN_SHADER_GEN_CMAKE_ARGS -DQUANT_TENSOR_VULKAN_SHADER_DEBUG_INFO=ON)
    endif()

    if (QUANT_TENSOR_VULKAN_VALIDATE)
        add_compile_definitions(QUANT_TENSOR_VULKAN_VALIDATE)
    endif()

    if (QUANT_TENSOR_VULKAN_RUN_TESTS)
        add_compile_definitions(QUANT_TENSOR_VULKAN_RUN_TESTS)
        # the test path also calls quant_tensor_graph_compute_with_ctx() (quant-tensor-cpu)
        target_link_libraries(quant-tensor-vulkan PRIVATE quant-tensor-cpu)
    endif()

    # Set up toolchain for host compilation whether cross-compiling or not
    if (CMAKE_CROSSCOMPILING)
        if (QUANT_TENSOR_VULKAN_SHADERS_GEN_TOOLCHAIN)
            set(HOST_CMAKE_TOOLCHAIN_FILE ${QUANT_TENSOR_VULKAN_SHADERS_GEN_TOOLCHAIN})
        else()
            detect_host_compiler()
            if (NOT HOST_C_COMPILER OR NOT HOST_CXX_COMPILER)
                message(FATAL_ERROR "Host compiler not found")
            else()
                message(STATUS "Host compiler: ${HOST_C_COMPILER} ${HOST_CXX_COMPILER}")
            endif()
            configure_file(${CMAKE_CURRENT_SOURCE_DIR}/cmake/host-toolchain.cmake.in ${CMAKE_BINARY_DIR}/host-toolchain.cmake @ONLY)
            set(HOST_CMAKE_TOOLCHAIN_FILE ${CMAKE_BINARY_DIR}/host-toolchain.cmake)
        endif()
    else()
        # For non-cross-compiling, use empty toolchain (use host compiler)
        set(HOST_CMAKE_TOOLCHAIN_FILE "")
    endif()

    include(ExternalProject)

    if (CMAKE_CROSSCOMPILING)
        list(APPEND VULKAN_SHADER_GEN_CMAKE_ARGS -DCMAKE_TOOLCHAIN_FILE=${HOST_CMAKE_TOOLCHAIN_FILE})
        message(STATUS "vulkan-shaders-gen toolchain file: ${HOST_CMAKE_TOOLCHAIN_FILE}")
    endif()

    ExternalProject_Add(
        vulkan-shaders-gen
        SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders
        CMAKE_ARGS -DCMAKE_INSTALL_PREFIX=${CMAKE_BINARY_DIR}/$<CONFIG>
                   -DCMAKE_INSTALL_BINDIR=.
                   -DCMAKE_BUILD_TYPE=$<CONFIG>
                   ${VULKAN_SHADER_GEN_CMAKE_ARGS}

        BUILD_COMMAND ${CMAKE_COMMAND} --build . --config $<CONFIG>
        BUILD_ALWAYS  TRUE

        # NOTE: When DESTDIR is set using Makefile generators and
        # "make install" triggers the build step, vulkan-shaders-gen
        # would be installed into the DESTDIR prefix, so it is unset
        # to ensure that does not happen.

        INSTALL_COMMAND ${CMAKE_COMMAND} -E env --unset=DESTDIR
                        ${CMAKE_COMMAND} --install . --config $<CONFIG>
    )

    set (_quant_tensor_vk_host_suffix $<IF:$<STREQUAL:${CMAKE_HOST_SYSTEM_NAME},Windows>,.exe,>)
    set (_quant_tensor_vk_genshaders_dir "${CMAKE_BINARY_DIR}/$<CONFIG>")
    set (_quant_tensor_vk_genshaders_cmd "${_quant_tensor_vk_genshaders_dir}/vulkan-shaders-gen${_quant_tensor_vk_host_suffix}")
    set (_quant_tensor_vk_header     "${CMAKE_CURRENT_BINARY_DIR}/quant-tensor-vulkan-shaders.hpp")
    set (_quant_tensor_vk_input_dir  "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders")
    set (_quant_tensor_vk_output_dir "${CMAKE_CURRENT_BINARY_DIR}/vulkan-shaders.spv")
    set (_quant_tensor_vk_generated_shader_files ${_quant_tensor_vk_header})

    file(GLOB _quant_tensor_vk_shader_files CONFIGURE_DEPENDS "${_quant_tensor_vk_input_dir}/*.comp")
    set_source_files_properties(${_quant_tensor_vk_shader_files} PROPERTIES HEADER_FILE_ONLY TRUE)
    target_sources(quant-tensor-vulkan PRIVATE ${_quant_tensor_vk_shader_files})

    # Because external projects do not provide source-level tracking,
    # the vulkan-shaders-gen sources need to be explicitly added to
    # ensure that changes will cascade into shader re-generation.

    file(GLOB _quant_tensor_vk_shaders_gen_sources
              CONFIGURE_DEPENDS "${_quant_tensor_vk_input_dir}/*.cpp"
                                "${_quant_tensor_vk_input_dir}/*.h")

    add_custom_command(
        OUTPUT ${_quant_tensor_vk_header}
        COMMAND ${_quant_tensor_vk_genshaders_cmd}
            --output-dir ${_quant_tensor_vk_output_dir}
            --target-hpp ${_quant_tensor_vk_header}
        DEPENDS ${_quant_tensor_vk_shaders_gen_sources}
                vulkan-shaders-gen
        COMMENT "Generate vulkan shaders header"
    )
    target_sources(quant-tensor-vulkan PRIVATE ${_quant_tensor_vk_header})

    foreach (file_full ${_quant_tensor_vk_shader_files})
        get_filename_component(file ${file_full} NAME)
        set (_quant_tensor_vk_target_cpp "${CMAKE_CURRENT_BINARY_DIR}/${file}.cpp")

        add_custom_command(
            OUTPUT  ${_quant_tensor_vk_target_cpp}
            DEPFILE ${_quant_tensor_vk_target_cpp}.d
            COMMAND ${_quant_tensor_vk_genshaders_cmd}
                --glslc      ${Vulkan_GLSLC_EXECUTABLE}
                --source     ${file_full}
                --output-dir ${_quant_tensor_vk_output_dir}
                --target-hpp ${_quant_tensor_vk_header}
                --target-cpp ${_quant_tensor_vk_target_cpp}
            DEPENDS ${file_full}
                    ${_quant_tensor_vk_shaders_gen_sources}
                    vulkan-shaders-gen
            COMMENT "Generate vulkan shaders for ${file}"
        )
        target_sources(quant-tensor-vulkan PRIVATE ${_quant_tensor_vk_target_cpp})
        list(APPEND _quant_tensor_vk_generated_shader_files ${_quant_tensor_vk_target_cpp})
    endforeach()

    source_group("Vulkan shaders" FILES ${_quant_tensor_vk_shader_files})
    source_group("Generated Vulkan shaders" FILES ${_quant_tensor_vk_generated_shader_files})
else()
    message(WARNING "Vulkan not found")
endif()
