# sheredom subprocess: public-domain single-header subprocess helper (header
# notice retained in subprocess.h). Header-only INTERFACE target; the video
# helper includes it with its implementation macro in its own TU.
add_library(fusion_mtmd_subprocess INTERFACE)
target_include_directories(fusion_mtmd_subprocess INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
