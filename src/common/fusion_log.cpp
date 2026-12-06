// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/log.cpp @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// Dropped the unused params header include; assert macro fused.
#include "fusion/common/fusion_log.h"
#include "fusion/common/fusion_common.h"
#include "fusion/common/fusion_json.h"

#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>
#include <algorithm>

int fusion_log_verbosity_thold = FUSION_LOG_DEFAULT_APP;

int fusion_log_get_verbosity_thold(void) {
    return fusion_log_verbosity_thold;
}

void fusion_log_set_verbosity_thold(int verbosity) {
    fusion_log_verbosity_thold = verbosity;
}

static bool fusion_log_jsonl = false;

bool fusion_log_get_jsonl(void) {
    return fusion_log_jsonl;
}

void fusion_log_set_jsonl(bool jsonl) {
    fusion_log_jsonl = jsonl;
}

static int64_t t_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// colors
enum fusion_log_col : int {
    FUSION_LOGCOL_DEFAULT = 0,
    FUSION_LOGCOL_BOLD,
    FUSION_LOGCOL_RED,
    FUSION_LOGCOL_GREEN,
    FUSION_LOGCOL_YELLOW,
    FUSION_LOGCOL_BLUE,
    FUSION_LOGCOL_MAGENTA,
    FUSION_LOGCOL_CYAN,
    FUSION_LOGCOL_WHITE,
};

// disable colors by default
static const char* g_col[] = {
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
};

static const char * level_str(enum fusion_log_level level) {
    switch (level) {
        case FUSION_LOG_LEVEL_DEBUG: return "debug";
        case FUSION_LOG_LEVEL_INFO:  return "info";
        case FUSION_LOG_LEVEL_WARN:  return "warn";
        case FUSION_LOG_LEVEL_ERROR: return "error";
        case FUSION_LOG_LEVEL_CONT:  return "cont";
        default:                   return "none";
    }
}

struct fusion_log_entry {
    enum fusion_log_level level {FUSION_LOG_LEVEL_INFO};

    std::vector<char> msg;

    int64_t timestamp { 0 };
    bool is_end       { false }; // signals the worker thread to stop
    bool prefix       { false };
    bool jsonl        { false };
    bool is_json      { false }; // msg already holds a serialized JSON object

    fusion_log_entry(size_t size = 256) : msg(size) { }

    void print(FILE * file = nullptr) const {
        FILE * fcur = file;
        if (!fcur) {
            // stderr displays DBG messages only when their verbosity level is not higher than the threshold
            // these messages will still be logged to a file
            if (level == FUSION_LOG_LEVEL_DEBUG && fusion_log_verbosity_thold < FUSION_LOG_DEFAULT_DEBUG) {
                return;
            }

            fcur = stdout;

            if (level != FUSION_LOG_LEVEL_NONE && !jsonl) {
                fcur = stderr;
            }
        }

        if (jsonl) {
            if (is_json) {
                fprintf(fcur, "%s\n", msg.data());
                fflush(fcur);
                return;
            }

            fusion_json obj = {
                {"type",  "log"},
                {"time",  timestamp},
                {"level", level_str(level)},
                {"msg",   msg.data()},
            };
            fprintf(fcur, "%s\n", obj.dump_safe().c_str());
            fflush(fcur);
            return;
        }

        if (level != FUSION_LOG_LEVEL_NONE && level != FUSION_LOG_LEVEL_CONT && prefix) {
            if (timestamp) {
                // [M.s.ms.us]
                fprintf(fcur, "%s%d.%02d.%03d.%03d%s ",
                        g_col[FUSION_LOGCOL_BLUE],
                        (int) (timestamp / 1000000 / 60),
                        (int) (timestamp / 1000000 % 60),
                        (int) (timestamp / 1000 % 1000),
                        (int) (timestamp % 1000),
                        g_col[FUSION_LOGCOL_DEFAULT]);
            }

            switch (level) {
                case FUSION_LOG_LEVEL_INFO:  fprintf(fcur, "%sI %s", g_col[FUSION_LOGCOL_GREEN],   g_col[FUSION_LOGCOL_DEFAULT]); break;
                case FUSION_LOG_LEVEL_WARN:  fprintf(fcur, "%sW %s", g_col[FUSION_LOGCOL_MAGENTA], ""                        ); break;
                case FUSION_LOG_LEVEL_ERROR: fprintf(fcur, "%sE %s", g_col[FUSION_LOGCOL_RED],     ""                        ); break;
                case FUSION_LOG_LEVEL_DEBUG: fprintf(fcur, "%sD %s", g_col[FUSION_LOGCOL_YELLOW],  ""                        ); break;
                default:
                    break;
            }
        }

        // the reset goes before the trailing newlines, so that every line carries its own colors
        const bool reset = level == FUSION_LOG_LEVEL_WARN || level == FUSION_LOG_LEVEL_ERROR || level == FUSION_LOG_LEVEL_DEBUG;

        size_t end = strlen(msg.data());
        while (end > 0 && msg[end - 1] == '\n') {
            end--;
        }

        fprintf(fcur, "%.*s%s%s", (int) end, msg.data(), reset ? g_col[FUSION_LOGCOL_DEFAULT] : "", msg.data() + end);

        fflush(fcur);
    }
};

struct fusion_log {
    // default capacity
    fusion_log(size_t capacity = 512) {
        file       = nullptr;
        stdo       = true;
        colors     = false;
        prefix     = false;
        timestamps = false;
        running    = false;
        t_start    = t_us();

        queue.resize(capacity, fusion_log_entry(256));
        head = 0;
        tail = 0;

        resume();
    }

    ~fusion_log() {
        pause();
        if (file) {
            fclose(file);
        }
    }

private:
    std::mutex              mtx;
    std::thread             thrd;
    std::condition_variable cv_new;  // new entry
    std::condition_variable cv_full; // wait on full

    FILE * file;

    bool stdo;
    bool colors;
    bool prefix;
    bool timestamps;
    bool running;

    int64_t t_start;

    // queue of entries
    std::vector<fusion_log_entry> queue;
    size_t head;
    size_t tail;

    bool print_entry(const fusion_log_entry & e) const {
        if (e.is_end) return true;

        if (stdo) {
            e.print();
        }
        if (file) {
            e.print(file);
        }
        return false;
    }

    bool flush_queue(size_t start_head, size_t end_tail, size_t & out_head) const {
        bool stop = false;
        size_t h = start_head;
        while (h != end_tail && !stop) {
            stop = print_entry(queue[h]);
            h = (h + 1) % queue.size();
        }
        out_head = h;
        return stop;
    }

public:
    bool is_full() const {
        return ((tail + 1) % queue.size()) == head;
    }

    bool is_empty() const {
        return head == tail;
    }

    void add(enum fusion_log_level level, const char * fmt, va_list args) {
        std::unique_lock<std::mutex> lock(mtx);

        // block if the queue is full
        cv_full.wait(lock, [this]() { return !running || !is_full(); });

        if (!running) {
            // discard messages while the worker thread is paused
            return;
        }

        auto & entry = queue[tail];

        {
            // cannot use args twice, so make a copy in case we need to expand the buffer
            va_list args_copy;
            va_copy(args_copy, args);

#if 1
            const size_t n = vsnprintf(entry.msg.data(), entry.msg.size(), fmt, args);
            if (n >= entry.msg.size()) {
                entry.msg.resize(n + 1);
                vsnprintf(entry.msg.data(), entry.msg.size(), fmt, args_copy);
            }
#else
            // hack for bolding arguments

            std::stringstream ss;
            for (int i = 0; fmt[i] != 0; i++) {
                if (fmt[i] == '%') {
                    ss << FUSION_LOG_COL_BOLD;
                    while (fmt[i] != ' ' && fmt[i] != ')' && fmt[i] != ']' && fmt[i] != 0) ss << fmt[i++];
                    ss << FUSION_LOG_COL_DEFAULT;
                    if (fmt[i] == 0) break;
                }
                ss << fmt[i];
            }
            const size_t n = vsnprintf(entry.msg.data(), entry.msg.size(), ss.str().c_str(), args);
            if (n >= entry.msg.size()) {
                entry.msg.resize(n + 1);
                vsnprintf(entry.msg.data(), entry.msg.size(), ss.str().c_str(), args_copy);
            }
#endif
            va_end(args_copy);
        }

        entry.is_end    = false;
        entry.level     = level;
        entry.prefix    = prefix;
        entry.jsonl     = fusion_log_jsonl;
        entry.is_json   = false;
        entry.timestamp = 0;
        if (timestamps) {
            entry.timestamp = t_us() - t_start;
        }

        tail = (tail + 1) % queue.size();
        cv_new.notify_one();
    }

    void add_json(const char * type, const fusion_json & obj) {
        const fusion_json full = {
            {"type", type},
            {"data", obj},
        };

        const std::string text = full.dump_safe();

        std::unique_lock<std::mutex> lock(mtx);

        // block if the queue is full
        cv_full.wait(lock, [this]() { return !running || !is_full(); });

        if (!running) {
            // discard messages while the worker thread is paused
            return;
        }

        auto & entry = queue[tail];

        if (entry.msg.size() < text.size() + 1) {
            entry.msg.resize(text.size() + 1);
        }
        memcpy(entry.msg.data(), text.c_str(), text.size() + 1);

        entry.is_end    = false;
        entry.level     = FUSION_LOG_LEVEL_NONE;
        entry.prefix    = false;
        entry.jsonl     = true;
        entry.is_json   = true;
        entry.timestamp = 0;

        tail = (tail + 1) % queue.size();
        cv_new.notify_one();
    }

    void resume() {
        std::lock_guard<std::mutex> lock(mtx);

        if (running) {
            return;
        }

        running = true;

        thrd = std::thread([this]() {
            while (true) {
                std::unique_lock<std::mutex> lock(mtx);
                cv_new.wait(lock, [this]() { return !is_empty(); });

                size_t cached_head = head;
                size_t cached_tail = tail;

                lock.unlock(); // drop the lock during flush

                size_t next_head;
                bool stop = flush_queue(cached_head, cached_tail, next_head);

                lock.lock();
                head = next_head;
                cv_full.notify_all();

                if (stop) {
                    break;
                }
            }
        });
    }

    void pause() {
        {
            std::lock_guard<std::mutex> lock(mtx);

            if (!running) {
                return;
            }

            running = false;

            // push an entry to signal the worker thread to stop
            auto & entry = queue[tail];
            entry.is_end = true;
            tail = (tail + 1) % queue.size();

            // wakeup everyone
            cv_new.notify_one();
            cv_full.notify_all();
        }

        thrd.join();
    }

    void set_file(const char * path) {
        pause();

        if (file) {
            fclose(file);
        }

        if (path) {
            file = fopen(path, "w");
        } else {
            file = nullptr;
        }

        resume();
    }

    void set_stdo(bool enabled) {
        pause();

        stdo = enabled;

        resume();
    }

    bool get_colors() const {
        return colors;
    }

    void set_colors(bool colors) {
        pause();

        this->colors = colors && tty_enable_ansi();

        if (this->colors) {
            g_col[FUSION_LOGCOL_DEFAULT] = FUSION_LOG_COL_DEFAULT;
            g_col[FUSION_LOGCOL_BOLD]    = FUSION_LOG_COL_BOLD;
            g_col[FUSION_LOGCOL_RED]     = FUSION_LOG_COL_RED;
            g_col[FUSION_LOGCOL_GREEN]   = FUSION_LOG_COL_GREEN;
            g_col[FUSION_LOGCOL_YELLOW]  = FUSION_LOG_COL_YELLOW;
            g_col[FUSION_LOGCOL_BLUE]    = FUSION_LOG_COL_BLUE;
            g_col[FUSION_LOGCOL_MAGENTA] = FUSION_LOG_COL_MAGENTA;
            g_col[FUSION_LOGCOL_CYAN]    = FUSION_LOG_COL_CYAN;
            g_col[FUSION_LOGCOL_WHITE]   = FUSION_LOG_COL_WHITE;
        } else {
            for (size_t i = 0; i < std::size(g_col); i++) {
                g_col[i] = "";
            }
        }

        resume();
    }

    void set_prefix(bool prefix) {
        std::lock_guard<std::mutex> lock(mtx);

        this->prefix = prefix;
    }

    void set_timestamps(bool timestamps) {
        std::lock_guard<std::mutex> lock(mtx);

        this->timestamps = timestamps;
    }
};

//
// public API
//

struct fusion_log * fusion_log_init() {
    return new fusion_log;
}

struct fusion_log * fusion_log_main() {
    // We intentionally leak (i.e. do not delete) the logger singleton because
    // fusion_log destructor called at DLL teardown phase will cause hanging on Windows.
    // OS will release resources anyway so it should not be a significant issue,
    // though this design may cause logs to be lost if not flushed before the program exits.
    // (see the ported issue reference in docs/fusion-common.md)
    static struct fusion_log * log;
    static std::once_flag    init_flag;
    std::call_once(init_flag, [&]() {
        log = new fusion_log;
        // Set default to auto-detect colors
        log->set_colors(tty_can_use_colors());
    });

    return log;
}

void fusion_log_pause(struct fusion_log * log) {
    log->pause();
}

void fusion_log_resume(struct fusion_log * log) {
    log->resume();
}

void fusion_log_free(struct fusion_log * log) {
    delete log;
}

void fusion_log_add(struct fusion_log * log, enum fusion_log_level level, const char * fmt, ...) {
    va_list args;
    va_start(args, fmt);
    log->add(level, fmt, args);
    va_end(args);
}

void fusion_log_add_json(struct fusion_log * log, const char * type, const fusion_json & obj) {
    if (!fusion_log_jsonl) {
        return;
    }

    log->add_json(type, obj);
}

void fusion_log_set_file(struct fusion_log * log, const char * file) {
    log->set_file(file);
}

void fusion_log_set_stdo(struct fusion_log * log, bool enabled) {
    log->set_stdo(enabled);
}

void fusion_log_set_colors(struct fusion_log * log, fusion_log_colors colors) {
    if (colors == FUSION_LOG_COLORS_AUTO) {
        log->set_colors(tty_can_use_colors());
        return;
    }

    if (colors == FUSION_LOG_COLORS_DISABLED) {
        log->set_colors(false);
        return;
    }

    FUSION_ASSERT(colors == FUSION_LOG_COLORS_ENABLED);
    log->set_colors(true);
}

bool fusion_log_get_colors(struct fusion_log * log) {
    return log->get_colors();
}

void fusion_log_set_prefix(struct fusion_log * log, bool prefix) {
    log->set_prefix(prefix);
}

void fusion_log_set_timestamps(struct fusion_log * log, bool timestamps) {
    log->set_timestamps(timestamps);
}

void fusion_log_flush(struct fusion_log * log) {
    log->pause();
    log->resume();
}

int fusion_log_get_verbosity(enum fusion_log_level level) {
    switch (level) {
        case FUSION_LOG_LEVEL_DEBUG: return FUSION_LOG_VLEVEL_DEBUG;
        case FUSION_LOG_LEVEL_INFO:  return FUSION_LOG_VLEVEL_TRACE;
        case FUSION_LOG_LEVEL_WARN:  return FUSION_LOG_VLEVEL_WARN;
        case FUSION_LOG_LEVEL_ERROR: return FUSION_LOG_VLEVEL_ERROR;
        case FUSION_LOG_LEVEL_CONT:  return FUSION_LOG_VLEVEL_TRACE;
        case FUSION_LOG_LEVEL_NONE:
        default:
            return FUSION_LOG_VLEVEL_OUTPUT;
    }
}

void fusion_log_default_callback(enum fusion_log_level level, const char * text, void * /*user_data*/) {
    auto verbosity = fusion_log_get_verbosity(level);
    if (verbosity <= fusion_log_verbosity_thold) {
        fusion_log_add(fusion_log_main(), level, "%s", text);
    }
}
