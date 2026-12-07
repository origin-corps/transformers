# embed-wgsl.cmake -- Fusion-native WGSL shader embedding (CMake script).
#
# Generates quant-tensor-wgsl-shaders.hpp from this backend's own .wgsl
# sources. This replaces the upstream Python embedder (which was never
# vendored into this tree, leaving the WebGPU backend unconfigurable):
# no Python is required or shipped -- generation runs as a CMake script
# (-P) at configure time and again as the generate_shaders build step.
#
# Output format reproduces the upstream embedder's format exactly
# (studied read-only from the pinned reference tree):
#   // Auto-generated shader embedding
#   #include <string>
#   const char* wgsl_<name> = R"<delim>(<source>)<delim>";
# for every sorted *.wgsl file in INPUT_DIR, with #include "..." lines
# expanded recursively (files relative to INPUT_DIR) and sources longer
# than 60000 characters split into wgsl_<name>_part<N> chunks joined by
# a wgsl_<name>_str() helper. The raw-string delimiter starts at "wgsl"
# and gains "_x" suffixes while ")<delim>\"" occurs in the source,
# exactly as upstream.
#
# Usage: cmake -DINPUT_DIR=<dir> -DOUTPUT_FILE=<file> -P embed-wgsl.cmake

if(NOT DEFINED INPUT_DIR OR INPUT_DIR STREQUAL "")
    message(FATAL_ERROR "embed-wgsl.cmake: INPUT_DIR is required")
endif()
if(NOT DEFINED OUTPUT_FILE OR OUTPUT_FILE STREQUAL "")
    message(FATAL_ERROR "embed-wgsl.cmake: OUTPUT_FILE is required")
endif()

# Expand `#include "file"` lines with the (recursively expanded) contents
# of `file`, searched relative to INPUT_DIR. This mirrors upstream's
# single-pass re.sub(r'^\s*#include\s+"..."\s*$', MULTILINE) -- including
# its whitespace semantics (blank lines immediately before the include
# line are consumed by the leading \s*; the trailing \s* run is consumed
# except for its last newline) and its single-pass nature (replaced text
# is never rescanned, so blank lines created by an expansion survive).
# Included files are expanded recursively first, exactly as upstream.
# A "\n" sentinel is prepended so an include on the very first line, and
# the start-of-string ^ anchor, behave the same as upstream.
function(quant_tensor_wgsl_expand_includes code depth out_var)
    if(depth GREATER 32)
        message(FATAL_ERROR "embed-wgsl.cmake: #include expansion too deep (cycle?)")
    endif()
    set(code "\n${code}")
    string(LENGTH "${code}" _total)
    set(_result "")
    set(_pos 0)
    while(TRUE)
        math(EXPR _tail_len "${_total} - ${_pos}")
        if(_tail_len LESS 1)
            break()
        endif()
        string(SUBSTRING "${code}" ${_pos} ${_tail_len} _tail)
        # Is _pos a MULTILINE ^ position (start-of-string or just after a
        # newline in the ORIGINAL code)? If so, prepend a "\n" so the
        # pattern below can match an include starting right at _pos.
        set(_search "${_tail}")
        set(_search_off 0)
        if(_pos EQUAL 0)
            set(_at_line_start TRUE)
        else()
            math(EXPR _prev "${_pos} - 1")
            string(SUBSTRING "${code}" ${_prev} 1 _prev_char)
            if(_prev_char STREQUAL "\n")
                set(_at_line_start TRUE)
            else()
                set(_at_line_start FALSE)
            endif()
        endif()
        if(_at_line_start)
            set(_search "\n${_tail}")
            set(_search_off 1)
        endif()
        string(REGEX MATCH "\n[ \t\n]*#include[ \t]+\"([^\"]+)\"[ \t\n]*\n" _matched "${_search}")
        set(_at_eof FALSE)
        if(NOT CMAKE_MATCH_0)
            string(REGEX MATCH "\n[ \t\n]*#include[ \t]+\"([^\"]+)\"[ \t]*$" _matched "${_search}")
            set(_at_eof TRUE)
        endif()
        if(NOT CMAKE_MATCH_0)
            break()
        endif()
        set(_match0 "${CMAKE_MATCH_0}")
        set(_fname "${CMAKE_MATCH_1}")
        string(FIND "${_search}" "${_match0}" _found)
        math(EXPR _pat_start "${_pos} + ${_found} - ${_search_off}")
        math(EXPR _py_start "${_pat_start} + 1")
        string(LENGTH "${_match0}" _match_len)
        math(EXPR _pat_end "${_pat_start} + ${_match_len}")
        if(_at_eof)
            set(_py_end ${_pat_end})
        else()
            # The pattern consumed the trailing whitespace run including
            # its last newline; upstream's $ anchor stops before it.
            math(EXPR _py_end "${_pat_end} - 1")
        endif()
        set(_path "${INPUT_DIR}/${_fname}")
        if(NOT EXISTS "${_path}")
            message(FATAL_ERROR "embed-wgsl.cmake: included file not found: ${_path}")
        endif()
        file(READ "${_path}" _included)
        # Upstream reads in text mode (universal newlines); mirror that.
        string(REPLACE "\r\n" "\n" _included "${_included}")
        string(REPLACE "\r" "\n" _included "${_included}")
        math(EXPR _next_depth "${depth} + 1")
        quant_tensor_wgsl_expand_includes("${_included}" ${_next_depth} _included)
        # Copy the untouched text before the match, append the expansion,
        # and resume scanning right after the upstream match end.
        math(EXPR _verbatim_len "${_py_start} - ${_pos}")
        string(SUBSTRING "${code}" ${_pos} ${_verbatim_len} _verbatim)
        string(APPEND _result "${_verbatim}${_included}")
        set(_pos ${_py_end})
    endwhile()
    math(EXPR _rest_len "${_total} - ${_pos}")
    if(_rest_len GREATER 0)
        string(SUBSTRING "${code}" ${_pos} ${_rest_len} _rest)
        string(APPEND _result "${_rest}")
    endif()
    # Drop the sentinel newline (present unless a first-line include
    # consumed it as part of its match, which the copy above reflects).
    string(SUBSTRING "${_result}" 0 1 _first_char)
    if(_first_char STREQUAL "\n")
        string(LENGTH "${_result}" _result_len)
        math(EXPR _result_rest "${_result_len} - 1")
        string(SUBSTRING "${_result}" 1 ${_result_rest} _result)
    endif()
    set(${out_var} "${_result}" PARENT_SCOPE)
endfunction()

file(GLOB _shader_paths "${INPUT_DIR}/*.wgsl")
list(SORT _shader_paths)

file(WRITE "${OUTPUT_FILE}" "// Auto-generated shader embedding\n#include <string>\n\n")

foreach(_shader_path IN LISTS _shader_paths)
    get_filename_component(_fname "${_shader_path}" NAME)
    string(REPLACE ".wgsl" "" _shader_name "${_fname}")

    file(READ "${_shader_path}" _code)
    string(REPLACE "\r\n" "\n" _code "${_code}")
    string(REPLACE "\r" "\n" _code "${_code}")

    quant_tensor_wgsl_expand_includes("${_code}" 0 _code)

    # Raw-string delimiter: "wgsl", then "_x" appended while the closing
    # sequence appears in the source.
    set(_delim "wgsl")
    while(TRUE)
        string(FIND "${_code}" ")${_delim}\"" _delim_pos)
        if(_delim_pos EQUAL -1)
            break()
        endif()
        string(APPEND _delim "_x")
    endwhile()

    string(LENGTH "${_code}" _len)
    if(_len EQUAL 0)
        set(_nchunks 0)
    else()
        math(EXPR _nchunks "(${_len} + 59999) / 60000")
    endif()

    if(_nchunks EQUAL 1)
        file(APPEND "${OUTPUT_FILE}" "const char* wgsl_${_shader_name} = R\"${_delim}(${_code})${_delim}\";\n\n")
    else()
        math(EXPR _last_chunk "${_nchunks} - 1")
        foreach(_idx RANGE 0 ${_last_chunk})
            math(EXPR _offset "${_idx} * 60000")
            string(SUBSTRING "${_code}" ${_offset} 60000 _chunk)
            file(APPEND "${OUTPUT_FILE}" "static const char wgsl_${_shader_name}_part${_idx}[] = R\"${_delim}(${_chunk})${_delim}\";\n\n")
        endforeach()
        file(APPEND "${OUTPUT_FILE}" "static const std::string& wgsl_${_shader_name}_str() {\n")
        file(APPEND "${OUTPUT_FILE}" "    static const std::string s = []{\n")
        file(APPEND "${OUTPUT_FILE}" "        std::string tmp;\n")
        file(APPEND "${OUTPUT_FILE}" "        tmp.reserve(${_len});\n")
        foreach(_idx RANGE 0 ${_last_chunk})
            file(APPEND "${OUTPUT_FILE}" "        tmp.append(wgsl_${_shader_name}_part${_idx});\n")
        endforeach()
        file(APPEND "${OUTPUT_FILE}" "        return tmp;\n")
        file(APPEND "${OUTPUT_FILE}" "    }();\n")
        file(APPEND "${OUTPUT_FILE}" "    return s;\n")
        file(APPEND "${OUTPUT_FILE}" "}\n")
        file(APPEND "${OUTPUT_FILE}" "const char* wgsl_${_shader_name} = wgsl_${_shader_name}_str().c_str();\n\n")
    endif()
endforeach()
