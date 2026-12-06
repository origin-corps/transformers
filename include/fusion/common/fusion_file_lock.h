// SPDX-License-Identifier: Apache-2.0
// Fusion change notice (Apache-2.0 s.4(b)): adapted from pinned upstream
// common/file-lock.h @4f96610ea3b7f35e27e16664dd5f3ece21cde843.
// Renamed to Fusion symbols/headers (fusion_*); includes rewired to the fusion-common layout.
#pragma once

#include <functional>
#include <string>

// Cross-process exclusive lock (flock on POSIX, LockFileEx on Windows).
// Lazy: acquire() opens the lock file, so a read-only cache works if the lock is never acquired.
class fusion_file_lock {
public:
    fusion_file_lock(const std::string & lock_path);
    ~fusion_file_lock();

    // take the lock, waiting while another process holds it;
    // keep_waiting is polled before each retry, false cancels the wait.
    // Also returns false when locking is unavailable.
    bool acquire(const std::function<bool()> & keep_waiting = {});

    void close();

    fusion_file_lock(const fusion_file_lock &) = delete;
    fusion_file_lock & operator=(const fusion_file_lock &) = delete;

private:
    enum class status {
        acquired,
        busy,  // another process holds the lock
        error, // file locking is unavailable: no exclusion is possible
    };

    status try_lock();

    std::string lock_path;

    int  fd     = -1;
    bool locked = false;
};
