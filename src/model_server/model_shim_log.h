#pragma once

// FUSION-SERVER-SHIM (L3 debt): logging surface consumed by the model server
// (log macros + the fusion_common_log_* functions). The implementation is a
// small synchronous stderr logger; the common slice (L5) replaces it.
//
// Log levels keep the pinned upstream numbering (OUTPUT 0 .. DEBUG 5) because
// several server paths compare verbosity thresholds numerically.

#include <cstdarg>
#include <cstdio>

enum fusion_tensor_log_level {
    FUSION_TENSOR_LOG_LEVEL_NONE  = 0,
    FUSION_TENSOR_LOG_LEVEL_CONT  = 1,
    FUSION_TENSOR_LOG_LEVEL_ERROR = 2,
    FUSION_TENSOR_LOG_LEVEL_WARN  = 3,
    FUSION_TENSOR_LOG_LEVEL_INFO  = 4,
    FUSION_TENSOR_LOG_LEVEL_TRACE = 5,
    FUSION_TENSOR_LOG_LEVEL_DEBUG = 6,
};

// verbosity thresholds, as in the pinned upstream log header
#define FUSION_LOG_LEVEL_OUTPUT 0
#define FUSION_LOG_LEVEL_ERROR  1
#define FUSION_LOG_LEVEL_WARN   2
#define FUSION_LOG_LEVEL_INFO   3
#define FUSION_LOG_LEVEL_TRACE  4
#define FUSION_LOG_LEVEL_DEBUG  5

enum fusion_log_colors {
    FUSION_LOG_COLORS_AUTO     = -1,
    FUSION_LOG_COLORS_DISABLED = 0,
    FUSION_LOG_COLORS_ENABLED  = 1,
};

struct fusion_common_log;

int  fusion_common_log_get_verbosity_thold();
void fusion_common_log_set_verbosity_thold(int verbosity);
bool fusion_common_log_get_jsonl();
void fusion_common_log_set_jsonl(bool jsonl);
int  fusion_common_log_get_verbosity(fusion_tensor_log_level level);
void fusion_common_log_default_callback(fusion_tensor_log_level level, const char * text, void * user_data);

fusion_common_log * fusion_common_log_init();
fusion_common_log * fusion_common_log_main();

void fusion_common_log_pause(fusion_common_log * log);
void fusion_common_log_resume(fusion_common_log * log);
void fusion_common_log_free(fusion_common_log * log);

#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 3, 4)))
#endif
void fusion_common_log_add(fusion_common_log * log, fusion_tensor_log_level level, const char * fmt, ...);

void fusion_common_log_set_file(fusion_common_log * log, const char * file);
void fusion_common_log_set_stdo(fusion_common_log * log, bool enabled);
void fusion_common_log_set_colors(fusion_common_log * log, fusion_log_colors colors);
bool fusion_common_log_get_colors(fusion_common_log * log);
void fusion_common_log_set_prefix(fusion_common_log * log, bool prefix);
void fusion_common_log_set_timestamps(fusion_common_log * log, bool timestamps);
void fusion_common_log_flush(fusion_common_log * log);

#include "model_shim_json.h"

void fusion_common_log_add_json(fusion_common_log * log, const char * type, const fusion_common_json & data);

#define FUSION_LOG_TMPL(level, verbosity, ...) \
    do { \
        if ((verbosity) <= fusion_common_log_get_verbosity_thold()) { \
            fusion_common_log_add(fusion_common_log_main(), (level), __VA_ARGS__); \
        } \
    } while (0)

#define FUSION_LOG(...)             FUSION_LOG_TMPL(FUSION_TENSOR_LOG_LEVEL_NONE,  FUSION_LOG_LEVEL_OUTPUT, __VA_ARGS__)
// Bare spelling used by a few translated call sites (upstream log macro).
#define LOG(...) FUSION_LOG(__VA_ARGS__)
#define FUSION_LOGV(verbosity, ...) FUSION_LOG_TMPL(FUSION_TENSOR_LOG_LEVEL_NONE,  verbosity,               __VA_ARGS__)
#define FUSION_LOG_DBG(...)         FUSION_LOG_TMPL(FUSION_TENSOR_LOG_LEVEL_DEBUG, FUSION_LOG_LEVEL_DEBUG,  __VA_ARGS__)
#define FUSION_LOG_TRC(...)         FUSION_LOG_TMPL(FUSION_TENSOR_LOG_LEVEL_INFO,  FUSION_LOG_LEVEL_TRACE,  __VA_ARGS__)
#define FUSION_LOG_INF(...)         FUSION_LOG_TMPL(FUSION_TENSOR_LOG_LEVEL_INFO,  FUSION_LOG_LEVEL_INFO,   __VA_ARGS__)
#define FUSION_LOG_WRN(...)         FUSION_LOG_TMPL(FUSION_TENSOR_LOG_LEVEL_WARN,  FUSION_LOG_LEVEL_WARN,   __VA_ARGS__)
#define FUSION_LOG_ERR(...)         FUSION_LOG_TMPL(FUSION_TENSOR_LOG_LEVEL_ERROR, FUSION_LOG_LEVEL_ERROR,  __VA_ARGS__)
#define FUSION_LOG_CNT(...)         FUSION_LOG_TMPL(FUSION_TENSOR_LOG_LEVEL_CONT,  FUSION_LOG_LEVEL_INFO,   __VA_ARGS__)

#define FUSION_LOG_DBGV(verbosity, ...) FUSION_LOG_TMPL(FUSION_TENSOR_LOG_LEVEL_DEBUG, verbosity, __VA_ARGS__)
#define FUSION_LOG_TRCV(verbosity, ...) FUSION_LOG_TMPL(FUSION_TENSOR_LOG_LEVEL_TRACE, verbosity, __VA_ARGS__)
#define FUSION_LOG_INFV(verbosity, ...) FUSION_LOG_TMPL(FUSION_TENSOR_LOG_LEVEL_INFO,  verbosity, __VA_ARGS__)
#define FUSION_LOG_WRNV(verbosity, ...) FUSION_LOG_TMPL(FUSION_TENSOR_LOG_LEVEL_WARN,  verbosity, __VA_ARGS__)
#define FUSION_LOG_ERRV(verbosity, ...) FUSION_LOG_TMPL(FUSION_TENSOR_LOG_LEVEL_ERROR, verbosity, __VA_ARGS__)
#define FUSION_LOG_CNTV(verbosity, ...) FUSION_LOG_TMPL(FUSION_TENSOR_LOG_LEVEL_CONT,  verbosity, __VA_ARGS__)

#define FUSION_LOG_JSON(type, data) \
    do { \
        if (fusion_common_log_get_jsonl()) { \
            fusion_common_log_add_json(fusion_common_log_main(), type, data); \
        } \
    } while (0)
