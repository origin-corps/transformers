# stb_image: public-domain single-header image loader (header notice retained
# in stb_image.h). Header-only: consumers get this directory on the include
# path and include "stb_image.h"; the implementation is compiled in exactly
# one translation unit of the consumer (fusion_mtmd_helper.cpp).
add_library(fusion_mtmd_stb_image INTERFACE)
target_include_directories(fusion_mtmd_stb_image INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
