# cpp-httplib target: vendored HTTP client/server library (MIT, see LICENSE).
# Fusion change notice: vendored as-is from pinned upstream vendor/cpp-httplib
# @4f96610ea3b7f35e27e16664dd5f3ece21cde843; only CMake target wiring below is
# Fusion-authored. Consumers link this target PRIVATE (fusion-common does);
# the fusion_http wrapper header does not require it (pimpl client).
if(NOT TARGET httplib)
  add_library(httplib STATIC httplib.cpp include/httplib.h)
  target_include_directories(httplib PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
  set_target_properties(httplib PROPERTIES POSITION_INDEPENDENT_CODE ON)
  if(MSVC)
    target_compile_options(httplib PRIVATE /w)
  else()
    target_compile_options(httplib PRIVATE -w)
  endif()
  find_package(Threads REQUIRED)
  target_link_libraries(httplib PRIVATE Threads::Threads)
  if(WIN32)
    target_link_libraries(httplib PUBLIC ws2_32)
  endif()
  target_compile_features(httplib PRIVATE cxx_std_17)
  target_compile_definitions(httplib PRIVATE
    CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=1048576
    CPPHTTPLIB_LISTEN_BACKLOG=512
    CPPHTTPLIB_REQUEST_URI_MAX_LENGTH=32768
    CPPHTTPLIB_TCP_NODELAY=1)
endif()
