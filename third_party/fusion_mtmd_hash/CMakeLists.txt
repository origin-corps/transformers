# SHA-256 (public domain, see LICENSE) plus the tiny C++ hex wrapper.
# Part of the L4 vendor set for the multimodal library.
add_library(fusion_mtmd_hash STATIC
    fusion_mtmd_hash.cpp
    fusion_mtmd_hash.h
    sha256.c
    sha256.h
)
add_library(fusion_mtmd_hash_alias ALIAS fusion_mtmd_hash)
target_include_directories(fusion_mtmd_hash PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(fusion_mtmd_hash PRIVATE cxx_std_20)

if (CMAKE_C_COMPILER_ID STREQUAL "MSVC")
    set_source_files_properties(sha256.c PROPERTIES COMPILE_OPTIONS /w)
else()
    set_source_files_properties(sha256.c PROPERTIES COMPILE_OPTIONS -w)
endif()
