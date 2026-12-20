#undef NDEBUG
#include "watchdog.h"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

static void put(int fd, const char * kb) {  // same length every time, so a reader never sees half a file
    char s[64];
    const int n = snprintf(s, sizeof s, "MemTotal: 999999 kB\nMemAvailable: %8s kB\n", kb);
    assert(pwrite(fd, s, n, 0) == n);
}

static long threads() {
    const std::filesystem::directory_iterator d("/proc/self/task");
    return std::distance(begin(d), end(d));
}

int main() {
    assert(!watchdog_start(100, "/nonexistent/meminfo"));

    char path[] = "/tmp/q4o-meminfo-XXXXXX";
    const int fd = mkstemp(path);
    put(fd, "500000");
    const pid_t pid = fork();
    if (pid == 0) {
        if (!watchdog_start(100, path)) _exit(1);
        usleep(300'000);
        if (watchdog_low_mib() != 500000 / 1024) _exit(2);
        // a second arena in the same process: one thread still, and the lowest value is the process's
        const long n = threads();
        if (!watchdog_start(100) || threads() != n || watchdog_low_mib() != 500000 / 1024) _exit(3);
        pause();
    }
    usleep(500'000);
    assert(waitpid(pid, nullptr, WNOHANG) == 0);  // still alive above the floor
    put(fd, "90000");
    const auto t0 = std::chrono::steady_clock::now();
    int st;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 75);
    assert(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1));
    close(fd);
    unlink(path);
    puts("test_watchdog OK");
}
