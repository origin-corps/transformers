// FUSION-SERVER-SHIM (L3 debt): synchronous stderr logger behind
// model_shim_log.h. Info-and-above goes to stdout, the rest to stderr, which
// matches the pinned upstream default stream split closely enough for a shim.

#include "model_shim_log.h"

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

struct fusion_common_log {
    FILE * file = nullptr;
    bool stdo = true; // true: info+ to stdout; false: everything to stderr
    fusion_log_colors colors = FUSION_LOG_COLORS_DISABLED;
    bool prefix = false;
    bool timestamps = false;
    std::mutex mutex;
    bool paused = false;
};

namespace {
std::atomic<int> verbosity_thold{FUSION_LOG_LEVEL_INFO};
std::atomic<bool> jsonl{false};
fusion_common_log * main_log = nullptr;
std::mutex main_log_mutex;

char level_char(fusion_tensor_log_level level) {
    switch (level) {
        case FUSION_TENSOR_LOG_LEVEL_ERROR: return 'E';
        case FUSION_TENSOR_LOG_LEVEL_WARN:  return 'W';
        case FUSION_TENSOR_LOG_LEVEL_INFO:  return 'I';
        case FUSION_TENSOR_LOG_LEVEL_TRACE: return 'T';
        case FUSION_TENSOR_LOG_LEVEL_DEBUG: return 'D';
        case FUSION_TENSOR_LOG_LEVEL_CONT:  return ' ';
        default:                            return 'O';
    }
}
} // namespace

int fusion_common_log_get_verbosity_thold() {
    return verbosity_thold.load();
}

void fusion_common_log_set_verbosity_thold(int verbosity) {
    verbosity_thold.store(verbosity);
}

bool fusion_common_log_get_jsonl() {
    return jsonl.load();
}

void fusion_common_log_set_jsonl(bool value) {
    jsonl.store(value);
}

int fusion_common_log_get_verbosity(fusion_tensor_log_level level) {
    switch (level) {
        case FUSION_TENSOR_LOG_LEVEL_ERROR: return FUSION_LOG_LEVEL_ERROR;
        case FUSION_TENSOR_LOG_LEVEL_WARN:  return FUSION_LOG_LEVEL_WARN;
        case FUSION_TENSOR_LOG_LEVEL_INFO:  return FUSION_LOG_LEVEL_INFO;
        case FUSION_TENSOR_LOG_LEVEL_DEBUG: return FUSION_LOG_LEVEL_DEBUG;
        default:                            return FUSION_LOG_LEVEL_OUTPUT;
    }
}

void fusion_common_log_default_callback(fusion_tensor_log_level level, const char * text, void * /*user_data*/) {
    FILE * out = (level == FUSION_TENSOR_LOG_LEVEL_INFO || level == FUSION_TENSOR_LOG_LEVEL_CONT) ? stdout : stderr;
    std::fprintf(out, "%c %s", level_char(level), text ? text : "");
    std::fflush(out);
}

fusion_common_log * fusion_common_log_init() {
    return new fusion_common_log();
}

fusion_common_log * fusion_common_log_main() {
    std::lock_guard<std::mutex> lock(main_log_mutex);
    if (main_log == nullptr) {
        main_log = new fusion_common_log();
    }
    return main_log;
}

void fusion_common_log_pause(fusion_common_log * log) {
    if (log) {
        std::lock_guard<std::mutex> lock(log->mutex);
        log->paused = true;
    }
}

void fusion_common_log_resume(fusion_common_log * log) {
    if (log) {
        std::lock_guard<std::mutex> lock(log->mutex);
        log->paused = false;
    }
}

void fusion_common_log_free(fusion_common_log * log) {
    if (log && log->file && log->file != stderr && log->file != stdout) {
        std::fclose(log->file);
    }
    delete log;
}

void fusion_common_log_add(fusion_common_log * log, fusion_tensor_log_level level, const char * fmt, ...) {
    if (log == nullptr) {
        log = fusion_common_log_main();
    }
    {
        std::lock_guard<std::mutex> lock(log->mutex);
        if (log->paused) {
            return;
        }
    }
    char buf[8192];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);

    std::lock_guard<std::mutex> lock(log->mutex);
    FILE * out = log->file ? log->file
                           : ((log->stdo && level == FUSION_TENSOR_LOG_LEVEL_INFO) ? stdout : stderr);
    if (log->prefix) {
        std::fprintf(out, "%c ", level_char(level));
    }
    std::fputs(buf, out);
    std::fflush(out);
}

void fusion_common_log_set_file(fusion_common_log * log, const char * file) {
    if (log == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(log->mutex);
    if (log->file && log->file != stderr && log->file != stdout) {
        std::fclose(log->file);
    }
    log->file = file ? std::fopen(file, "a") : nullptr;
}

void fusion_common_log_set_stdo(fusion_common_log * log, bool enabled) {
    if (log) {
        log->stdo = enabled;
    }
}

void fusion_common_log_set_colors(fusion_common_log * log, fusion_log_colors colors) {
    if (log) {
        log->colors = colors;
    }
}

bool fusion_common_log_get_colors(fusion_common_log * log) {
    return log && log->colors == FUSION_LOG_COLORS_ENABLED;
}

void fusion_common_log_set_prefix(fusion_common_log * log, bool prefix) {
    if (log) {
        log->prefix = prefix;
    }
}

void fusion_common_log_set_timestamps(fusion_common_log * log, bool timestamps) {
    if (log) {
        log->timestamps = timestamps;
    }
}

void fusion_common_log_flush(fusion_common_log * log) {
    if (log == nullptr) {
        log = fusion_common_log_main();
    }
    std::fflush(stdout);
    std::fflush(stderr);
    if (log->file) {
        std::fflush(log->file);
    }
}

void fusion_common_log_add_json(fusion_common_log * /*log*/, const char * /*type*/, const fusion_common_json & /*data*/) {
    // SHIM: JSONL log sink is a no-op in this slice.
}
