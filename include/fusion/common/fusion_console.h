// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/console.h @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// Console namespace and display enum renamed to the Fusion prefix.
// Console functions

#pragma once

#include "fusion/common/fusion_common.h"

#include <functional>
#include <string>
#include <vector>

enum fusion_display_type {
    FUSION_DISPLAY_TYPE_RESET = 0,
    FUSION_DISPLAY_TYPE_INFO,
    FUSION_DISPLAY_TYPE_PROMPT,
    FUSION_DISPLAY_TYPE_REASONING,
    FUSION_DISPLAY_TYPE_USER_INPUT,
    FUSION_DISPLAY_TYPE_ERROR
};

namespace fusion_console {
    void init(bool use_simple_io, bool use_advanced_display);
    void cleanup();
    void set_display(fusion_display_type display);
    bool readline(std::string & line, bool multiline_input);

    using completion_callback = std::function<std::vector<std::pair<std::string, size_t>>(std::string_view, size_t)>;
    void set_completion_callback(completion_callback cb);

    namespace spinner {
        void start();
        void stop();
    }

    // note: the logging API below output directly to stdout
    // it can negatively impact performance if used on inference thread
    // only use in in a dedicated CLI thread
    // for logging in inference thread, use log.h instead

    FUSION_ATTRIBUTE_FORMAT(1, 2)
    void log(const char * fmt, ...);

    FUSION_ATTRIBUTE_FORMAT(1, 2)
    void error(const char * fmt, ...);

    void flush();
}
