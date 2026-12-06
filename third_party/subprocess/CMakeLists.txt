# sheredom subprocess: public-domain single-header subprocess helper
# (deduplicated during L4+L5 integration: one canonical copy at
# include/sheredom/subprocess.h; two INTERFACE targets preserve the
# existing mtmd/common consumer names, both exposing include/ and
# include/sheredom/ so `#include "subprocess.h"` and
# `#include <sheredom/subprocess.h>` both resolve to the same header).
if(NOT TARGET fusion_mtmd_subprocess)
  add_library(fusion_mtmd_subprocess INTERFACE)
  target_include_directories(fusion_mtmd_subprocess INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/sheredom>)
endif()
if(NOT TARGET fusion_subprocess)
  add_library(fusion_subprocess INTERFACE)
  target_include_directories(fusion_subprocess INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/sheredom>)
endif()
