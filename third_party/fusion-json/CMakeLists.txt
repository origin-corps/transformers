# fusion-json: vendored JSON library (single header), PRIVATE to fusion-common.
# Fusion change notice: vendored as-is from pinned upstream vendor/nlohmann
# @4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT, see LICENSE). Only the
# directory was renamed to Fusion layout; the header itself is unmodified
# third-party code and is never part of the fusion_json public API.
if(NOT TARGET fusion_json_vendor)
  add_library(fusion_json_vendor INTERFACE)
  target_include_directories(fusion_json_vendor INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
endif()
