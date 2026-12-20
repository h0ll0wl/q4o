#include "arena.h"
#include "directio.h"
#include "watchdog.h"
#include <algorithm>
#include <cstdio>
#include <cuda_runtime.h>

static std::string mib(size_t n) { return std::to_string(n >> 20) + " MiB"; }

size_t arena_avail(int margin_mib, std::string & err) {
    if (!watchdog_start(margin_mib)) { err = "cannot read MemAvailable"; return 0; }
    int dev;
    if (const cudaError_t e = cudaGetDevice(&dev); e != cudaSuccess) { err = std::string("cuda: ") + cudaGetErrorString(e); return 0; }
    cudaFree(nullptr);  // creates the context, which takes memory of its own
    // cudaMalloc cannot reclaim the page cache, whatever MemAvailable says; and the driver keeps the pages of ended processes in a pool
    // that MemAvailable does not count. This empties both. Needs root; without it the cache comes out smaller or fails to allocate
    if (FILE * f = fopen("/proc/sys/vm/drop_caches", "w")) fputs("3", f), fclose(f);
    return (size_t) std::max(1, mem_available_mib()) << 20;
}

bool arena_open(arena & a, const arena_plan & p, int margin_mib, std::string & err) {
    const size_t avail = arena_avail(margin_mib, err), margin = (size_t) margin_mib << 20;
    if (!avail) return false;
    if (arena_budget(avail, margin, p.total) == 0) {
        err = "needs " + mib(p.total) + " and a margin of " + mib(margin) + ", but only " + mib(avail) + " are available";
        return false;
    }
    if (const cudaError_t e = cudaMalloc(&a.dev, p.total); e != cudaSuccess) { a.dev = nullptr; err = std::string("cudaMalloc: ") + cudaGetErrorString(e); return false; }
    a.p = p;
    if (const int left = mem_available_mib(); left < margin_mib) {
        arena_close(a);
        err = "only " + std::to_string(left) + " MiB left after the allocation, the margin is " + mib(margin);
        return false;
    }
    return true;
}

void arena_close(arena & a) {
    if (a.dev) cudaFree(a.dev);
    a.dev = nullptr;
}

bool load_dense(const q4o_file & f, const dense_layout & d, arena & a, std::string & err) {
    constexpr size_t CAP = 8 << 20;
    err.clear();
    uint8_t * buf = nullptr;
    if (cudaHostAlloc(&buf, CAP + DIO_ALIGN, 0) != cudaSuccess) { err = "cannot pin the staging buffer"; return false; }
    for (const auto & [t, to] : d.at) {
        uint32_t crc = 0;
        for (size_t at = 0; at < t->bytes && err.empty();) {
            const uint64_t from = f.dense_off + t->off + at, page = from / DIO_ALIGN * DIO_ALIGN;  // tensors start on 256, reads on 4096
            const size_t skip = from - page, n = std::min<size_t>(CAP - skip, t->bytes - at);
            if (!dio_read(f.dense_fd, buf, align_up(skip + n, DIO_ALIGN), page)) err = std::string("cannot read ") + t->name;
            else if (crc = crc32c(crc, buf + skip, n); cudaMemcpy(a.dev + to + at, buf + skip, n, cudaMemcpyHostToDevice) != cudaSuccess) err = std::string("cannot copy to the GPU: ") + t->name;
            at += n;
        }
        if (err.empty() && crc != t->crc32c) err = std::string(t->name) + ": wrong checksum";
        if (!err.empty()) break;
    }
    cudaFreeHost(buf);
    return err.empty();
}
