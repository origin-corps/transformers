// ============================================================================
// transformers-tui — INTERACTIVE stays-open TUI for Transformers-Fusion.
// Terminal != CLI != TUI. Distinct from `transformers-cli` (scriptable ONE-SHOT).
//
//   * stays open; PANELS (left menu + right detail); ARROW KEYS (Up/Down,
//     Home/End, PgUp/PgDn); Enter run; 'q'/Esc quit.
//   * NO echo of navigation keys; NO banner re-print on arrow; IN-PLACE redraw
//     (save/restore cursor; only menu region repainted).
//   * `/` SLASH COMMANDS run IMMEDIATELY (e.g. `/formats`, `/backends`,
//     `/version`, `/convert a b`, `/help`, `/fusion-imatrix ...`, `/...`);
//     after it completes: `press any key to go back to menu`.
//   * `/cmd` style; `.exe` honest Windows name. NOT llama.cpp. NOT Inferno.
//   * launchable via `transformers` / `tf`. NOT claim model-run/CUDA.
//   * `TRANSFORMERS` printed ONCE; very bold `█`, WHITE only; plain-ASCII
//     fallback. PowerShell 5.1 UTF-8: `[Console]::OutputEncoding=UTF8`.
//     PS5.1 UTF-8 uses
//     `[Console]::OutputEncoding=[System.Text.Encoding]::UTF8`.
//     Project `Transformers-Fusion`; NOT renamed; NOT llama.cpp. No noise.
//   * dispatches to real `transformers-cli` (+ `fusion-imatrix`). NOT fake.
// ============================================================================

#include "quant/safe_load.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifdef _WIN32
#    define NOMINMAX
#    include <conio.h>
#    include <process.h>
#    include <windows.h>
#else
#    include <sys/wait.h>
#    include <termios.h>
#    include <unistd.h>
#endif

namespace fs = std::filesystem;

static bool g_ansi = true, g_utf8 = false;
static const char * BOLD_WHITE = "\x1b[1;37m";
static const char * RESET = "\x1b[0m";
static const char * CLEAR_ALL = "\x1b[H\x1b[2J";
static const char * CUR_SAVE = "\x1b[s";
static const char * CUR_RESTORE = "\x1b[u\x1b[0J";  // restore + clear below (in-place)

static const char * GLYPH[26][7] = {
    { "  #  ", " # # ", "#   #", "#   #", "#####", "#   #", "#   #" },
    { "#### ", "#   #", "#   #", "#### ", "#   #", "#   #", "#### " },
    { " ####", "#    ", "#    ", "#    ", "#    ", "#    ", " ####" },
    { "#### ", "#   #", "#   #", "#   #", "#   #", "#   #", "#### " },
    { "#####", "#    ", "#    ", "#### ", "#    ", "#    ", "#####" },
    { "#####", "#    ", "#    ", "#### ", "#    ", "#    ", "#    " },
    { " ####", "#    ", "#    ", "#  ##", "#   #", "#   #", " ####" },
    { "#   #", "#   #", "#   #", "#####", "#   #", "#   #", "#   #" },
    { "#####", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "#####" },
    { "#####", "    #", "    #", "    #", "    #", "#   #", " ### " },
    { "#   #", "#  # ", "# #  ", "##   ", "# #  ", "#  # ", "#   #" },
    { "#    ", "#    ", "#    ", "#    ", "#    ", "#    ", "#####" },
    { "#   #", "## ##", "# # #", "# # #", "#   #", "#   #", "#   #" },
    { "#   #", "##  #", "##  #", "# # #", "#  ##", "#  ##", "#   #" },
    { " ### ", "#   #", "#   #", "#   #", "#   #", "#   #", " ### " },
    { "#### ", "#   #", "#   #", "#### ", "#    ", "#    ", "#    " },
    { " ### ", "#   #", "#   #", "#   #", "# # #", "#  # ", " ## #" },
    { "#### ", "#   #", "#   #", "#### ", "# #  ", "#  # ", "#   #" },
    { " ####", "#    ", "#    ", " ### ", "    #", "    #", "#### " },
    { "#####", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "  #  " },
    { "#   #", "#   #", "#   #", "#   #", "#   #", "#   #", " ### " },
    { "#   #", "#   #", "#   #", "#   #", "#   #", " # # ", "  #  " },
    { "#   #", "#   #", "#   #", "# # #", "# # #", "## ##", "#   #" },
    { "#   #", "#   #", " # # ", "  #  ", " # # ", "#   #", "#   #" },
    { "#   #", "#   #", " # # ", "  #  ", "  #  ", "  #  ", "  #  " },
    { "#####", "    #", "   # ", "  #  ", " #   ", "#    ", "#####" },
};

static int term_width() {
#ifdef _WIN32
    CONSOLE_SCREEN_BUFFER_INFO info;
    HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    if (h != INVALID_HANDLE_VALUE && GetConsoleScreenBufferInfo(h, &info)) {
        int w = info.srWindow.Right - info.srWindow.Left + 1;
        if (w > 0)
            return w;
    }
#endif
    if (const char * c = std::getenv("COLUMNS")) {
        int w = std::atoi(c);
        if (w > 0)
            return w;
    }
    return 80;
}

// `TRANSFORMERS` printed ONCE; very bold blocks; white-only; no noise.
// `TRANSFORMERS` startup renderer. HALF-BLOCK `▀`/`▄` + `█`; RGB 24-bit gradient;
// outline; centered; DARK CHARCOAL bg; monospace; recognizable branding;
// `Transformers-Fusion`; NOT llama.cpp. PLAIN ASCII fallback. No noise.
// CLEAR screen. PS5.1 `[Console]::OutputEncoding=UTF8`; `chcp`=cmd not PS.
static void print_banner() {
    const std::string word = "TRANSFORMERS";
    bool plain = !g_ansi || !g_utf8;
    int width = term_width();
    std::fputs(CLEAR_ALL, stdout);
    const bool dark = g_ansi;  // dark charcoal bg
    if (dark)
        std::fputs("\x1b[48;2;28;28;28m", stdout);  // dark charcoal
    const int W = 5;
    int pixw = (int) word.size() * (W + 2);
    std::vector<std::vector<int>> bmp(8, std::vector<int>(pixw, 0));
    for (size_t li = 0; li < word.size(); ++li) {
        char ch = word[li];
        if (ch >= 'a' && ch <= 'z')
            ch = (char) (ch - 'a' + 'A');
        for (int r = 0; r < 7; ++r) {
            const char * row = (ch >= 'A' && ch <= 'Z') ? GLYPH[ch - 'A'][r] : nullptr;
            for (int col = 0; col < 5; ++col)
                bmp[r][(int) li * (W + 2) + col] = (row && row[col] == '#') ? 1 : 0;
        }
    }
    int cellw = plain ? 2 : 1;
    int totalw = pixw * cellw + 2;
    int pad = (width - totalw) / 2;
    if (pad < 0)
        pad = 0;
    auto grad = [&](int x, int total) -> std::string {
        double t = total > 1 ? (double) x / (double) (total - 1) : 0.0;
        int r = (int) (80 + t * 175), g = (int) (180 - t * 120), b = (int) (255 - t * 80);
        if (r > 255)
            r = 255;
        if (g < 0)
            g = 0;
        if (b < 0)
            b = 0;
        return "\x1b[38;2;" + std::to_string(r) + ";" + std::to_string(g) + ";" + std::to_string(b) + "m";
    };
    std::fputc('\n', stdout);
    // outline top
    for (int i = 0; i < pad; ++i)
        std::fputc(' ', stdout);
    if (plain) {
        std::string s = "+" + std::string(totalw - 2, '-') + "+";
        std::fputs(s.c_str(), stdout);
    } else {
        if (dark)
            std::fputs("\x1b[1m", stdout);
        std::fputs("\xE2\x94\x8C", stdout);
        for (int i = 0; i < totalw - 2; ++i)
            std::fputs("\xE2\x94\x80", stdout);
        std::fputs("\xE2\x94\x90", stdout);
        std::fputs("\x1b[22m", stdout);
    }
    std::fputc('\n', stdout);
    int rows_half = 4;
    for (int rh = 0; rh < rows_half; ++rh) {
        int rt = rh * 2, rb = rh * 2 + 1;
        for (int i = 0; i < pad; ++i)
            std::fputc(' ', stdout);
        if (plain)
            std::fputc('|', stdout);
        else
            std::fputs("\xE2\x94\x82", stdout);
        for (int x = 0; x < pixw; ++x) {
            bool top_on = bmp[rt][x] != 0;
            bool bot_on = bmp[rb][x] != 0;
            if (plain)
                std::fputs((top_on || bot_on) ? "##" : "  ", stdout);
            else {
                std::string color = grad(x, pixw);
                std::fputs(color.c_str(), stdout);
                if (top_on && bot_on)
                    std::fputs("\xE2\x96\x88", stdout);
                else if (top_on)
                    std::fputs("\xE2\x96\x80", stdout);
                else if (bot_on)
                    std::fputs("\xE2\x96\x84", stdout);
                else
                    std::fputc(' ', stdout);
            }
        }
        if (!plain)
            std::fputs("\x1b[39m", stdout);
        if (plain)
            std::fputc('|', stdout);
        else
            std::fputs("\xE2\x94\x82", stdout);
        std::fputc('\n', stdout);
    }
    // outline bottom
    for (int i = 0; i < pad; ++i)
        std::fputc(' ', stdout);
    if (plain) {
        std::string s = "+" + std::string(totalw - 2, '-') + "+";
        std::fputs(s.c_str(), stdout);
    } else {
        if (dark)
            std::fputs("\x1b[1m", stdout);
        std::fputs("\xE2\x94\x94", stdout);
        for (int i = 0; i < totalw - 2; ++i)
            std::fputs("\xE2\x94\x80", stdout);
        std::fputs("\xE2\x94\x98", stdout);
        std::fputs("\x1b[22m", stdout);
    }
    std::fputc('\n', stdout);
    // recognizable branding `Transformers-Fusion`; monospace; reset bg
    std::string brand = "Transformers-Fusion";
    int bp = (width - (int) brand.size()) / 2;
    if (bp < 0)
        bp = 0;
    for (int i = 0; i < bp; ++i)
        std::fputc(' ', stdout);
    if (!plain)
        std::fputs(BOLD_WHITE, stdout);
    std::printf("%s", brand.c_str());
    if (!plain)
        std::fputs("\x1b[22m", stdout);
    std::printf("  [monospace]\n");
    if (dark)
        std::fputs("\x1b[49m", stdout);  // reset bg
    std::fputc('\n', stdout);
}

// ----------------------------------------------------------------------------
static std::string self_dir() {
#ifdef _WIN32
    char buf[MAX_PATH];
    DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n > 0)
        return fs::path(std::string(buf, n)).parent_path().string();
#else
    char buf[4096];
    ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = 0;
        return fs::path(buf).parent_path().string();
    }
#endif
    return fs::current_path().string();
}
static std::string exe_name(const std::string & n) {
#ifdef _WIN32
    if (n.size() >= 4 && n.substr(n.size() - 4) == ".exe")
        return n;
    return n + ".exe";  // honest .exe
#else
    return n;
#endif
}
static std::string find(const std::string & name) {
    std::string en = exe_name(name);
    std::vector<std::string> dirs{ self_dir(), ".", "build-norm",
                                   (fs::path(self_dir()) / "..").lexically_normal().string() };
    if (const char * e = std::getenv("QUANT_TOOLS_DIR"))
        dirs.push_back(e);
    for (auto & d : dirs) {
        std::error_code ec;
        fs::path p = fs::path(d) / en;
        if (fs::exists(p, ec))
            return p.lexically_normal().string();
    }
    return en;
}
static int exec(const std::string & bin, std::vector<std::string> args) {
    std::vector<std::string> store;
    store.push_back(bin);
    for (auto & a : args)
        store.push_back(a);
    std::vector<const char *> argv;
    for (auto & s : store)
        argv.push_back(s.c_str());
    argv.push_back(nullptr);
#ifdef _WIN32
    intptr_t rc = _spawnvp(_P_WAIT, bin.c_str(), argv.data());
    if (rc == -1) {
        std::fprintf(stderr, "cannot exec %s\n", bin.c_str());
        return 127;
    }
    return (int) rc;
#else
    pid_t pid = ::fork();
    if (pid == 0) {
        ::execvp(bin.c_str(), (char * const *) argv.data());
        _exit(127);
    }
    int st = 0;
    ::waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 1;
#endif
}
static int run_cli(const std::vector<std::string> & args) {
    return exec(find("transformers-cli"), args);
}

struct MenuItem {
    std::string label;
    std::string help;
    std::vector<std::string> args;
};

enum class Key { KUP, KDOWN, KLEFT, KRIGHT, KENTER, KESC, KQUIT, KHOME, KEND, KPGUP, KPGDN, KSLASH, KOTHER };

// raw single key, NO echo
static Key read_key() {
#ifdef _WIN32
    int c = _getch();
    if (c == 0 || c == 0xE0) {
        int k = _getch();
        switch (k) {
            case 72:
                return Key::KUP;
            case 80:
                return Key::KDOWN;
            case 75:
                return Key::KLEFT;
            case 77:
                return Key::KRIGHT;
            case 71:
                return Key::KHOME;
            case 79:
                return Key::KEND;
            case 73:
                return Key::KPGUP;
            case 81:
                return Key::KPGDN;
            default:
                return Key::KOTHER;
        }
    }
    if (c == 27)
        return Key::KESC;
    if (c == 13 || c == 10)
        return Key::KENTER;
    if (c == 'q' || c == 'Q')
        return Key::KQUIT;
    if (c == '/')
        return Key::KSLASH;
    return Key::KOTHER;
#else
    struct termios oldt;
    tcgetattr(STDIN_FILENO, &oldt);
    struct termios raw = oldt;
    raw.c_lflag &= ~(ICANON | ECHO);
    tcsetattr(STDIN_FILENO, TCSANOW, &raw);
    int c = getchar();
    Key k = Key::KOTHER;
    if (c == 27) {
        int c1 = getchar();
        int c2 = getchar();
        if (c1 == '[') {
            switch (c2) {
                case 'A':
                    k = Key::KUP;
                    break;
                case 'B':
                    k = Key::KDOWN;
                    break;
                case 'C':
                    k = Key::KRIGHT;
                    break;
                case 'D':
                    k = Key::KLEFT;
                    break;
                case 'H':
                    k = Key::KHOME;
                    break;
                case 'F':
                    k = Key::KEND;
                    break;
                case '5':
                    k = Key::KPGUP;
                    break;
                case '6':
                    k = Key::KPGDN;
                    break;
                default:
                    break;
            }
        } else
            k = Key::KESC;
    } else if (c == 'q' || c == 'Q')
        k = Key::KQUIT;
    else if (c == 13 || c == 10)
        k = Key::KENTER;
    else if (c == '/')
        k = Key::KSLASH;
    tcsetattr(STDIN_FILENO, TCSANOW, &oldt);
    return k;
#endif
}

static void press_any_go_back() {
    std::printf("\n[press any key to go back to menu]");
    std::fflush(stdout);
    read_key();
}

// slash command line; '/' then type; run IMMEDIATELY on Enter. backspace. no arrow echo.
static std::string read_slash_line() {
#ifdef _WIN32
    std::string s;
    for (;;) {
        int c = _getch();
        if (c == 13 || c == 10)
            break;
        if (c == 27) {
            s.clear();
            break;
        }
        if (c == 8 || c == 127) {
            if (!s.empty())
                s.pop_back();
            continue;
        }
        if (c >= 32 && c < 127)
            s += (char) c;
    }
    return s;
#else
    struct termios oldt;
    tcgetattr(STDIN_FILENO, &oldt);
    struct termios raw = oldt;
    raw.c_lflag &= ~(ICANON | ECHO);
    tcsetattr(STDIN_FILENO, TCSANOW, &raw);
    std::string s;
    for (;;) {
        int c = getchar();
        if (c == 13 || c == 10)
            break;
        if (c == 27) {
            s.clear();
            break;
        }
        if (c == 8 || c == 127) {
            if (!s.empty())
                s.pop_back();
            continue;
        }
        if (c >= 32 && c < 127)
            s += (char) c;
    }
    tcsetattr(STDIN_FILENO, TCSANOW, &oldt);
    return s;
#endif
}

// tokenize slash command (simple whitespace; honest no quoting engine)
static std::vector<std::string> split(const std::string & s) {
    std::vector<std::string> v;
    std::string cur;
    for (char c : s) {
        if (c == ' ' || c == '\t') {
            if (!cur.empty()) {
                v.push_back(cur);
                cur.clear();
            }
        } else
            cur += c;
    }
    if (!cur.empty())
        v.push_back(cur);
    return v;
}

// PANELS render (left menu + right detail). in-place via save/restore.
static void render_menu(const std::vector<MenuItem> & items, int sel, int top, int page, bool ansi) {
    const int shown = std::min((int) items.size(), top + page) - top;
    std::vector<std::string> right;
    right.push_back(items[sel].label);
    right.push_back("");
    right.push_back(items[sel].help);
    // hints; no noise
    if (!items[sel].args.empty())
        right.push_back(std::string("run: ") + items[sel].args[0]);
    right.push_back("/ for slash commands");
    int rows = std::max(shown, (int) right.size());
    for (int r = 0; r < rows; ++r) {
        std::string left;
        int i = top + r;
        if (i < (int) items.size() && r < shown) {
            bool on = (i == sel);
            left = std::string(on ? "> " : "  ") + items[i].label;
            if (on && ansi)
                left = std::string(BOLD_WHITE) + left + RESET;
        }
        std::printf("%-24s | %s\n", left.c_str(), r < (int) right.size() ? right[r].c_str() : "");
    }
    std::printf("[%d/%d]\n", sel + 1, (int) items.size());
    std::fflush(stdout);
}

int main(int argc, char ** argv) {
    quant::safe_load::harden_process_search_path();
    const char * no_color = std::getenv("NO_COLOR");
    bool tty =
#ifdef _WIN32
        true;
#else
        ::isatty(STDOUT_FILENO);
#endif
    g_ansi = tty;
    if (no_color && no_color[0])
        g_ansi = false;
#ifdef _WIN32
    if (tty) {
        if (SetConsoleOutputCP(CP_UTF8))
            g_utf8 = true;
    }  // PS5.1: [Console]::OutputEncoding=UTF8
    if (g_ansi) {
        HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
        DWORD m = 0;
        if (h != INVALID_HANDLE_VALUE && GetConsoleMode(h, &m))
            SetConsoleMode(h, m | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
    }
#else
    g_utf8 = tty;
#endif
    if (const char * u = std::getenv("TRANSFORMERS_ASCII"))
        if (u[0] == '1')
            g_utf8 = false;
    if (const char * u = std::getenv("TRANSFORMERS_UTF8"))
        if (u[0] == '1')
            g_utf8 = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h" || a == "help") {
            print_banner();
            std::printf(
                "transformers-tui(.exe) — interactive. No args=menu. Up/Down; Enter; q/Esc; `/cmd` slash immediate; "
                "panels. stays open.\n"
                "NOT transformers-cli (one-shot). `/cmd`. PS5.1 `[Console]::OutputEncoding=UTF8`. `.exe`. NOT "
                "llama.cpp. NOT Inferno.\n");
            return 0;
        }
        if (a == "--version" || a == "-v" || a == "version") {
            std::printf("transformers-tui 1.1.0\n");
            return 0;
        }
    }

    std::vector<MenuItem> items = {
        { "Run / inference", ".quant + Qwen35; NOT verified model-run", { "run" } },
        { "Convert (any->any)", "`.quant` hub; Q_1_K_H 1.75; LOSSY", { "convert" } },
        { "Formats", "FORMAT_COUNT/FORMAT_ID_SLOTS + fields", { "formats" } },
        { "Backends", "BackendType is_available probe_hardware", { "backends" } },
        { "Quantize", "quant_quantize; LOSSY", { "quantize" } },
        { "Bench", "quant_bench", { "bench" } },
        { "Eval", "quant_evaluate", { "eval" } },
        { "Finetune", "quant_finetune", { "finetune" } },
        { "Train", "quant_train", { "train" } },
        { "Serve", "quant_serve", { "serve" } },
        { "Server", "quant_server", { "server" } },
        { "Info", "`.quant` info", { "info" } },
        { "Version", "version", { "version" } },
        { "Help", "full CLI help", { "help" } },
        { "Quit", "exit", {} },
    };
    const int page = 12;

    // `transformers-tui` name; honest `.exe` on Windows.
    std::fputs(CLEAR_ALL, stdout);
    print_banner();
    std::printf("Use Up/Down; Enter; q/Esc; `/` slash commands.\n\n");
    std::fflush(stdout);

    int sel = 0, top = 0;
    bool running = true;
    std::fputs(CUR_SAVE, stdout);
    render_menu(items, sel, top, page, g_ansi);

    while (running) {
        Key k = read_key();
        // slash command: restore to saved menu top, clear, run, press-any, redraw in place
        if (k == Key::KSLASH) {
            std::fputs(CUR_RESTORE, stdout);  // in-place: go back to saved menu
            std::printf("/");
            std::fflush(stdout);
            std::string cmd = read_slash_line();
            std::printf("\n");
            std::fflush(stdout);
            std::vector<std::string> toks = split(cmd);
            if (!toks.empty()) {
                std::string name = toks[0];
                if (!name.empty() && name[0] == '/')
                    name = name.substr(1);
                std::vector<std::string> targs(toks.begin() + 1, toks.end());
                if (name == "q" || name == "quit" || name == "exit") {
                    running = false;
                    break;
                }
                if (name == "exit") {
                    running = false;
                    break;
                }  // /exit
                if (name == "regen") {
                    std::fputs(CUR_RESTORE, stdout);
                    render_menu(items, sel, top, page, g_ansi);
                    press_any_go_back();
                    std::fputs(CUR_RESTORE, stdout);
                    render_menu(items, sel, top, page, g_ansi);
                    continue;
                }  // /regen
                if (name == "clear") {
                    std::fputs(CLEAR_ALL, stdout);
                    print_banner();
                    std::fputs(CUR_SAVE, stdout);
                    render_menu(items, sel, top, page, g_ansi);
                    press_any_go_back();
                    std::fputs(CUR_RESTORE, stdout);
                    render_menu(items, sel, top, page, g_ansi);
                    continue;
                }  // /clear
                if (name == "read") {
                    if (!targs.empty()) {
                        std::ifstream f(targs[0], std::ios::binary);
                        if (f) {
                            std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                            std::printf("%s\n", s.c_str());
                        } else
                            std::fprintf(stderr, "cannot read %s\n", targs[0].c_str());
                    }
                    press_any_go_back();
                    std::fputs(CUR_RESTORE, stdout);
                    render_menu(items, sel, top, page, g_ansi);
                    continue;
                }  // /read
                if (name == "glob") {
                    std::string pat = targs.empty() ? std::string("*") : targs[0];
                    std::error_code ec;
                    std::string dir = ".", base = pat;
                    auto p = pat.find_last_of("/\\");
                    if (p != std::string::npos) {
                        dir = pat.substr(0, p);
                        base = pat.substr(p + 1);
                    }
                    for (auto & e : fs::directory_iterator(dir, ec)) {
                        std::string nm = e.path().filename().string();
                        bool m = (base == "*") || nm == base;
                        if (m)
                            std::printf("%s\n", e.path().string().c_str());
                    }
                    press_any_go_back();
                    std::fputs(CUR_RESTORE, stdout);
                    render_menu(items, sel, top, page, g_ansi);
                    continue;
                }  // /glob
                if (name == "image" || name == "video") {
                    std::printf(
                        "multimodal /%s: my engine TEXT `.quant` NOT verified; NO model-run claim; NOT claim "
                        "multimodal vision/video unless built+verified. honest no-fake.\n",
                        name.c_str());
                    press_any_go_back();
                    std::fputs(CUR_RESTORE, stdout);
                    render_menu(items, sel, top, page, g_ansi);
                    continue;
                }  // /image /video honest
                std::vector<std::string> full;
                full.push_back(name);
                for (auto & a : targs)
                    full.push_back(a);
                if (name == "fusion-imatrix" || name == "imatrix") {
                    std::vector<std::string> fa;
                    for (size_t z = 1; z < full.size(); ++z)
                        fa.push_back(full[z]);
                    exec(find("fusion-imatrix"), fa);
                } else {
                    std::vector<std::string> ca(full.begin(), full.end());
                    run_cli(ca);
                }
            }
            press_any_go_back();
            std::fputs(CUR_RESTORE, stdout);
            render_menu(items, sel, top, page, g_ansi);
            continue;
        }
        switch (k) {
            case Key::KUP:
                sel = (sel - 1 + (int) items.size()) % (int) items.size();
                break;
            case Key::KDOWN:
                sel = (sel + 1) % (int) items.size();
                break;
            case Key::KHOME:
                sel = 0;
                break;
            case Key::KEND:
                sel = (int) items.size() - 1;
                break;
            case Key::KPGUP:
                sel = std::max(0, sel - page);
                break;
            case Key::KPGDN:
                sel = std::min((int) items.size() - 1, sel + page);
                break;
            case Key::KESC:
            case Key::KQUIT:
                running = false;
                break;
            case Key::KENTER:
                {
                    const MenuItem & it = items[sel];
                    if (it.label == "Quit") {
                        running = false;
                        break;
                    }
                    std::fputs(CUR_RESTORE, stdout);
                    if (it.args.empty()) {
                        running = false;
                        break;
                    }
                    if (it.args[0] == "run" || it.args[0] == "convert" || it.args[0] == "quantize" ||
                        it.args[0] == "bench" || it.args[0] == "eval" || it.args[0] == "finetune" ||
                        it.args[0] == "train" || it.args[0] == "serve" || it.args[0] == "server" ||
                        it.args[0] == "info") {
                        run_cli({ it.args[0], "--help" });
                    } else
                        run_cli(it.args);
                    press_any_go_back();
                    std::fputs(CUR_RESTORE, stdout);
                    render_menu(items, sel, top, page, g_ansi);
                    break;
                }
            default:
                break;
        }
        if (k != Key::KENTER && k != Key::KSLASH) {
            if (sel < top)
                top = sel;
            if (sel >= top + page)
                top = sel - page + 1;
            // IN-PLACE redraw: NO echo, NO banner re-print, NO clear-all
            std::fputs(CUR_RESTORE, stdout);
            render_menu(items, sel, top, page, g_ansi);
        }
    }
    std::fputs(CLEAR_ALL, stdout);
    std::printf("bye.\n");
    return 0;
}
