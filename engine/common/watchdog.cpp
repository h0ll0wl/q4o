#include "watchdog.h"
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <thread>
#include <time.h>
#include <unistd.h>

static std::atomic<int> low{INT_MAX};

static int read_mib(int fd) {  // -1 = unreadable
    char s[1024];
    const ssize_t n = pread(fd, s, sizeof s - 1, 0);
    if (n <= 0) return -1;
    s[n] = 0;
    const char * p = strstr(s, "MemAvailable:");
    return p ? (int) (atol(p + 13) / 1024) : -1;
}

static void watch(int fd, int floor_mib) {
    // Lock what is mapped now (code, this stack). Not MCL_FUTURE: it would also pin everything CUDA maps later.
    const bool locked = mlockall(MCL_CURRENT) == 0;
    sched_param sp{};
    sp.sched_priority = 10;
    const bool rt = sched_setscheduler(0, SCHED_FIFO, &sp) == 0;
    if (!locked || !rt) fprintf(stderr, "watchdog: running without%s%s (not root?)\n", locked ? "" : " mlockall", rt ? "" : " SCHED_FIFO");
    for (;;) {
        const int mib = read_mib(fd);
        if (mib < low) low = mib;
        if (mib < floor_mib) {  // unreadable counts as below: never run unwatched
            char s[80];
            const int n = snprintf(s, sizeof s, "watchdog: MemAvailable %d MiB < %d\n", mib, floor_mib);
            if (write(2, s, n)) {}
            _exit(75);
        }
        const timespec t{0, 100'000'000};
        nanosleep(&t, nullptr);
    }
}

bool watchdog_start(int floor_mib, const char * meminfo_path) {
    static bool running = false;  // only the main thread opens arenas
    if (running) return true;
    const int fd = open(meminfo_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    const int mib = read_mib(fd);
    if (mib < 0) { close(fd); return false; }
    low = mib;
    std::thread(watch, fd, floor_mib).detach();
    return running = true;
}

int watchdog_low_mib() { return low; }

int mem_available_mib() {
    const int fd = open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;
    const int mib = read_mib(fd);
    close(fd);
    return mib;
}
