// usage: test_uring DIR
#undef NDEBUG
#include "uring.h"
#include "directio.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <vector>

int main(int, char ** argv) {
    const std::string path = std::string(argv[1]) + "/uring.bin";
    constexpr uint64_t FILE_BYTES = 64 << 20;
    constexpr uint32_t REC = 1253376;
    constexpr int DEPTH = 16;
    std::vector<uint64_t> data(FILE_BYTES / 8);
    std::mt19937_64 rng(1);
    for (uint64_t & v : data) v = rng();
    const int fd = open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    assert(fd >= 0 && dio_write(fd, data.data(), FILE_BYTES, 0));
    assert(fsync(fd) == 0);
    close(fd);

    const int d = open(path.c_str(), O_RDONLY | O_DIRECT);
    void * bufs[DEPTH];
    for (void *& b : bufs) b = dio_alloc(REC);
    uring u;
    if (!uring_init(&u, d, bufs, DEPTH, REC)) {
        assert(errno == EPERM || errno == ENOSYS);
        printf("test_uring SKIPPED: io_uring_setup: %s\n", strerror(errno));
        unlink(path.c_str());
        return 0;
    }
    printf("test_uring: %s buffers\n", u.fixed ? "registered" : "plain");
    uint64_t off[DEPTH];
    int sent = 0, got = 0;
    auto send = [&](int b) {
        off[b] = rng() % ((FILE_BYTES - REC) / 4096) * 4096;
        uring_read(&u, b, REC, off[b], 1000 + b);
        sent++;
    };
    for (int b = 0; b < DEPTH; b++) send(b);
    uring_submit(&u);
    for (uint64_t tag; got < 100; got++) {
        int res;
        assert(uring_wait(&u, &tag, &res) && res == (int) REC);
        const int b = tag - 1000;
        assert(memcmp(bufs[b], (const char *) data.data() + off[b], REC) == 0);
        if (sent < 100) { send(b); uring_submit(&u); }
    }
    assert(!uring_ready(&u));
    uint64_t tag;
    int res;
    uring_read(&u, 3, REC, FILE_BYTES - 8192, 7);  // runs past the end
    uring_submit(&u);
    assert(uring_wait(&u, &tag, &res) && tag == 7 && res == 8192);
    uring_close(&u);
    for (void * b : bufs) free(b);
    close(d);
    unlink(path.c_str());
    puts("test_uring OK");
}
