// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/log.h @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// Log-level enum is now the Fusion enum with the pinned numeric values; core header include removed.
#pragma once

#include "fusion/common/fusion_core_seam.h" // for fusion_log_level (defined below)


// Log level (numeric values follow the pinned core enum; TRACE is added so
// the FUSION_LOG_TRCV macro below is usable - the pinned enum had no TRACE).
enum fusion_log_level {
    FUSION_LOG_LEVEL_NONE  = 0,
    FUSION_LOG_LEVEL_DEBUG = 1,
    FUSION_LOG_LEVEL_INFO  = 2,
    FUSION_LOG_LEVEL_WARN  = 3,
    FUSION_LOG_LEVEL_ERROR = 4,
    FUSION_LOG_LEVEL_CONT  = 5, // continue previous log
    FUSION_LOG_LEVEL_TRACE = 6,
};

#define FUSION_LOG_CLR_TO_EOL  "\033[K\r"
#define FUSION_LOG_COL_DEFAULT "\033[0m"
#define FUSION_LOG_COL_BOLD    "\033[1m"
#define FUSION_LOG_COL_RED     "\033[31m"
#define FUSION_LOG_COL_GREEN   "\033[32m"
#define FUSION_LOG_COL_YELLOW  "\033[33m"
#define FUSION_LOG_COL_BLUE    "\033[34m"
#define FUSION_LOG_COL_MAGENTA "\033[35m"
#define FUSION_LOG_COL_CYAN    "\033[36m"
#define FUSION_LOG_COL_WHITE   "\033[37m"

#ifndef __GNUC__
#    define FUSION_LOG_ATTRIBUTE_FORMAT(...)
#elif defined(__MINGW32__) && !defined(__clang__)
#    define FUSION_LOG_ATTRIBUTE_FORMAT(...) __attribute__((format(gnu_printf, __VA_ARGS__)))
#else
#    define FUSION_LOG_ATTRIBUTE_FORMAT(...) __attribute__((format(printf, __VA_ARGS__)))
#endif

#define FUSION_LOG_VLEVEL_DEBUG  5
#define FUSION_LOG_VLEVEL_TRACE  4
#define FUSION_LOG_VLEVEL_INFO   3
#define FUSION_LOG_VLEVEL_WARN   2
#define FUSION_LOG_VLEVEL_ERROR  1
#define FUSION_LOG_VLEVEL_OUTPUT 0 // output data from tools

#define FUSION_LOG_DEFAULT_DEBUG FUSION_LOG_VLEVEL_DEBUG
#define FUSION_LOG_DEFAULT_APP FUSION_LOG_VLEVEL_INFO

enum fusion_log_colors {
    FUSION_LOG_COLORS_AUTO     = -1,
    FUSION_LOG_COLORS_DISABLED = 0,
    FUSION_LOG_COLORS_ENABLED  = 1,
};

// needed by the FUSION_LOG_TMPL macro to avoid computing log arguments if the verbosity lower
// set via fusion_log_set_verbosity()
int  fusion_log_get_verbosity_thold(void);

void fusion_log_set_verbosity_thold(int verbosity); // not thread-safe

bool fusion_log_get_jsonl(void);

void fusion_log_set_jsonl(bool jsonl); // not thread-safe

int fusion_log_get_verbosity(enum fusion_log_level level);

void fusion_log_default_callback(enum fusion_log_level level, const char * text, void * user_data);

// the fusion_log uses an internal worker thread to print/write log messages
// when the worker thread is paused, incoming log messages are discarded
struct fusion_log;

struct fusion_log * fusion_log_init();

// Singleton, intentionally leaked to avoid Windows teardown hangs.
// Call fusion_log_flush() before exit if you want to ensure all logs are flushed.
struct fusion_log * fusion_log_main();

void                fusion_log_pause (struct fusion_log * log); // pause  the worker thread, not thread-safe
void                fusion_log_resume(struct fusion_log * log); // resume the worker thread, not thread-safe
void                fusion_log_free  (struct fusion_log * log);

FUSION_LOG_ATTRIBUTE_FORMAT(3, 4)
void fusion_log_add(struct fusion_log * log, enum fusion_log_level level, const char * fmt, ...);

// defaults: file = NULL, colors = false, prefix = false, timestamps = false
//
// regular log output:
//
//   <backend>_load_tensors: allocated buffer, size =  6695.84 MiB, ( 6695.91 / 21845.34)
//   load_tensors: ctx size =    0.27 MiB
//   llm_load_tensors: offloading 32 repeating layers to GPU
//   llm_load_tensors: offloading non-repeating layers to GPU
//
// with prefix = true, timestamps = true, the log output will look like this:
//
//   0.00.035.060 D <backend>_log_allocated_size: allocated buffer, size =  6695.84 MiB, ( 6695.91 / 21845.34)
//   0.00.035.064 I load_tensors: ctx size =    0.27 MiB
//   0.00.090.578 I llm_load_tensors: offloading 32 repeating layers to GPU
//   0.00.090.579 I llm_load_tensors: offloading non-repeating layers to GPU
//
// D - debug   (stderr, V = FUSION_LOG_DEFAULT_DEBUG)
// I - info    (stdout, V = FUSION_LOG_VLEVEL_INFO)
// W - warning (stderr, V = FUSION_LOG_VLEVEL_WARN)
// E - error   (stderr, V = FUSION_LOG_VLEVEL_ERROR)
// O - output  (stdout, V = FUSION_LOG_VLEVEL_OUTPUT)
//

void fusion_log_set_file      (struct fusion_log * log, const char * file); // not thread-safe
void fusion_log_set_stdo      (struct fusion_log * log, bool enabled);      // whether to output to stdout/stderr
void fusion_log_set_colors    (struct fusion_log * log, fusion_log_colors colors); // not thread-safe
bool fusion_log_get_colors    (struct fusion_log * log);                    // whether colors are enabled
void fusion_log_set_prefix    (struct fusion_log * log, bool prefix);       // whether to output prefix to each log
void fusion_log_set_timestamps(struct fusion_log * log, bool timestamps);   // whether to output timestamps in the prefix
void fusion_log_flush         (struct fusion_log * log);                    // flush all pending log messages

// helper macros for logging
// use these to avoid computing log arguments if the verbosity of the log is higher than the threshold
//
// for example:
//
//   FUSION_LOG_DBG("this is a debug message: %d\n", expensive_function());
//
// this will avoid calling expensive_function() if FUSION_LOG_DEFAULT_DEBUG > fusion_log_verbosity_thold
//

#define FUSION_LOG_TMPL(level, verbosity, ...) \
    do { \
        if ((verbosity) <= fusion_log_get_verbosity_thold()) { \
            fusion_log_add(fusion_log_main(), (level), __VA_ARGS__); \
        } \
    } while (0)

#define FUSION_LOG(...)             FUSION_LOG_TMPL(FUSION_LOG_LEVEL_NONE, FUSION_LOG_VLEVEL_OUTPUT, __VA_ARGS__)
#define FUSION_LOGV(verbosity, ...) FUSION_LOG_TMPL(FUSION_LOG_LEVEL_NONE, verbosity,        __VA_ARGS__)

#define FUSION_LOG_DBG(...) FUSION_LOG_TMPL(FUSION_LOG_LEVEL_DEBUG, FUSION_LOG_VLEVEL_DEBUG,  __VA_ARGS__)
#define FUSION_LOG_TRC(...) FUSION_LOG_TMPL(FUSION_LOG_LEVEL_INFO, FUSION_LOG_VLEVEL_TRACE,  __VA_ARGS__)
#define FUSION_LOG_INF(...) FUSION_LOG_TMPL(FUSION_LOG_LEVEL_INFO, FUSION_LOG_VLEVEL_INFO,   __VA_ARGS__)
#define FUSION_LOG_WRN(...) FUSION_LOG_TMPL(FUSION_LOG_LEVEL_WARN, FUSION_LOG_VLEVEL_WARN,   __VA_ARGS__)
#define FUSION_LOG_ERR(...) FUSION_LOG_TMPL(FUSION_LOG_LEVEL_ERROR, FUSION_LOG_VLEVEL_ERROR,  __VA_ARGS__)
#define FUSION_LOG_CNT(...) FUSION_LOG_TMPL(FUSION_LOG_LEVEL_CONT, FUSION_LOG_VLEVEL_INFO,   __VA_ARGS__) // same as INFO

#define FUSION_LOG_DBGV(verbosity, ...) FUSION_LOG_TMPL(FUSION_LOG_LEVEL_DEBUG, verbosity, __VA_ARGS__)
#define FUSION_LOG_TRCV(verbosity, ...) FUSION_LOG_TMPL(FUSION_LOG_LEVEL_TRACE, verbosity, __VA_ARGS__)
#define FUSION_LOG_INFV(verbosity, ...) FUSION_LOG_TMPL(FUSION_LOG_LEVEL_INFO,  verbosity, __VA_ARGS__)
#define FUSION_LOG_WRNV(verbosity, ...) FUSION_LOG_TMPL(FUSION_LOG_LEVEL_WARN,  verbosity, __VA_ARGS__)
#define FUSION_LOG_ERRV(verbosity, ...) FUSION_LOG_TMPL(FUSION_LOG_LEVEL_ERROR, verbosity, __VA_ARGS__)
#define FUSION_LOG_CNTV(verbosity, ...) FUSION_LOG_TMPL(FUSION_LOG_LEVEL_CONT,  verbosity, __VA_ARGS__)

class fusion_json; // defined in common/json.h

// helper allows different types of json output
// no-op if --log-jsonl is not set
void fusion_log_add_json(struct fusion_log * log, const char * type, const fusion_json & data);

// will only print if --log-jsonl is set
#define FUSION_LOG_JSON(type, data) \
    do { \
        if (fusion_log_get_jsonl()) { \
            fusion_log_add_json(fusion_log_main(), type, data); \
        } \
    } while (0)
