# miniaudio: public domain or MIT-0 at your option (header notice retained in
# miniaudio.h). Header-only for this use: the implementation is compiled in
# exactly one translation unit of the consumer (fusion_mtmd_helper.cpp) with
# MA_NO_DEVICE_IO and friends, so no audio device is opened at runtime.
add_library(fusion_mtmd_miniaudio INTERFACE)
target_include_directories(fusion_mtmd_miniaudio INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
