// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/subproc.cpp @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// Renamed to Fusion symbols/headers (fusion_*); includes rewired to the fusion-common layout.
#include "fusion/common/fusion_subproc.h"

bool fusion_subproc::is_supported() {
#ifdef FUSION_SUBPROCESS
    return true;
#else
    return false;
#endif
}

#ifdef FUSION_SUBPROCESS

static std::vector<char *> to_cstr_vec(const std::vector<std::string> & v) {
    std::vector<char *> r;
    r.reserve(v.size() + 1);
    for (const auto & s : v) {
        r.push_back(const_cast<char *>(s.c_str()));
    }
    r.push_back(nullptr);
    return r;
}

fusion_subproc::~fusion_subproc() {
    if (is_created) {
        subprocess_destroy(&proc);
        is_created = false;
    }
}

bool fusion_subproc::create(
        const std::vector<std::string> & args,
        int options,
        const std::vector<std::string> & env,
        const char * cwd) {
    auto argv = to_cstr_vec(args);

    int result;
    if (env.empty() && cwd == nullptr) {
        result = subprocess_create(argv.data(), options, &proc);
    } else {
        auto envp = to_cstr_vec(env);
        result = subprocess_create_ex(argv.data(), options, env.empty() ? nullptr : envp.data(), cwd, &proc);
    }

    is_created = result == 0;
    return is_created;
}

bool fusion_subproc::has_handle() const {
    if (!is_created) {
        return false;
    }
#if defined(_WIN32)
    return proc.hProcess != nullptr;
#else
    return proc.child > 0;
#endif
}

bool fusion_subproc::alive() {
    return is_created && subprocess_alive(&proc);
}

FILE * fusion_subproc::stdin_file() {
    return is_created ? subprocess_stdin(&proc) : nullptr;
}

FILE * fusion_subproc::stdout_file() {
    return is_created ? subprocess_stdout(&proc) : nullptr;
}

FILE * fusion_subproc::stderr_file() {
    return is_created ? subprocess_stderr(&proc) : nullptr;
}

void fusion_subproc::close_stdin() {
    if (is_created && proc.stdin_file) {
        fclose(proc.stdin_file);
        proc.stdin_file = nullptr;
    }
}

void fusion_subproc::terminate() {
    if (has_handle()) {
        subprocess_terminate(&proc);
    }
}

int fusion_subproc::join() {
    int exit_code = -1;
    if (is_created) {
        subprocess_join(&proc, &exit_code);
        subprocess_destroy(&proc);
        is_created = false;
    }
    return exit_code;
}

#else // !FUSION_SUBPROCESS

fusion_subproc::~fusion_subproc() = default;

bool fusion_subproc::create(
        const std::vector<std::string> &,
        int,
        const std::vector<std::string> &,
        const char *) {
    (void)(proc);
    (void)(is_created);
    return false;
}

bool fusion_subproc::has_handle() const {
    return false;
}

bool fusion_subproc::alive() {
    return false;
}

FILE * fusion_subproc::stdin_file() {
    return nullptr;
}

FILE * fusion_subproc::stdout_file() {
    return nullptr;
}

FILE * fusion_subproc::stderr_file() {
    return nullptr;
}

void fusion_subproc::close_stdin() {
}

void fusion_subproc::terminate() {
}

int fusion_subproc::join() {
    return -1;
}

#endif // FUSION_SUBPROCESS
