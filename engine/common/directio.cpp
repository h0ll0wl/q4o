#include "directio.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#ifdef __aarch64__
#include <arm_acle.h>
#define CRC8  __crc32cb
#define CRC64 __crc32cd
#else
#include <nmmintrin.h>
#define CRC8  _mm_crc32_u8
#define CRC64 _mm_crc32_u64
#endif

uint32_t crc32c(uint32_t crc, const void * p, size_t n) {
    const uint8_t * b = (const uint8_t *) p;
    crc = ~crc;
    for (; n >= 8; n -= 8, b += 8) {
        uint64_t v;
        memcpy(&v, b, 8);
        crc = (uint32_t) CRC64(crc, v);
    }
    for (; n; n--) crc = CRC8(crc, *b++);
    return ~crc;
}

void * dio_alloc(size_t bytes) {
    void * p = aligned_alloc(DIO_ALIGN, align_up(bytes, DIO_ALIGN));
    if (!p) { fprintf(stderr, "dio_alloc: out of memory (%zu bytes)\n", bytes); abort(); }
    return p;
}

// Reads until `need` of the `n` bytes are there (the end of a file may cut the rest off).
static bool read_at_least(int fd, uint8_t * buf, size_t n, size_t need, uint64_t off) {
    for (int attempt = 0; attempt < 2; attempt++) {
        if (pread(fd, buf, n, off) >= (ssize_t) need) return true;
    }
    return false;
}

bool dio_read(int fd, void * buf, size_t n, uint64_t off) { return read_at_least(fd, (uint8_t *) buf, n, n, off); }

bool dio_read_range(int fd, void * dst, size_t n, uint64_t off) {
    constexpr size_t BOUNCE = 4 << 20;
    static thread_local struct bounce {
        uint8_t * p = (uint8_t *) dio_alloc(BOUNCE);
        ~bounce() { free(p); }
    } b;
    for (uint8_t * d = (uint8_t *) dst; n;) {
        const size_t lead = off % DIO_ALIGN, take = std::min(n, BOUNCE - lead);
        if (!read_at_least(fd, b.p, align_up(lead + take, DIO_ALIGN), lead + take, off - lead)) return false;
        memcpy(d, b.p + lead, take);
        d += take; off += take; n -= take;
    }
    return true;
}

bool dio_write(int fd, const void * buf, size_t n, uint64_t off) {
    for (size_t at = 0; at < n;) {
        const ssize_t w = pwrite(fd, (const uint8_t *) buf + at, n - at, off + at);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        at += w;
    }
    return true;
}
