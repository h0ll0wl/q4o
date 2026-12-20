// Shared by the board tests and benchmarks.
#pragma once
#include "directio.h"
#include "q4o_file.h"
#include "watchdog.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(1); } } while (0)
#define REQUIRE(c) do { if (!(c)) { printf("%s:%d FAILED: %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)

struct expert_source {  // raw access to the records of a packed file
    int fd;
    uint64_t off[N_LAYER][N_EXPERT];
    explicit expert_source(const char * path) {
        fd = open(path, O_RDONLY | O_DIRECT);
        REQUIRE(fd >= 0);
        q4o_header h;
        REQUIRE(dio_read_range(fd, &h, sizeof h, 0) && memcmp(h.magic, Q4O_MAGIC, 8) == 0);
        REQUIRE(dio_read_range(fd, off, sizeof off, h.toc_off));
    }
    void read(int il, int e, void * dst) { REQUIRE(dio_read(fd, dst, EXPERT_REC[xclass_of(il)].size, off[il][e])); }
};

template <class A, class B> double rel_l2(const A * a, const B * ref, size_t n) {
    double d = 0, r = 0;
    for (size_t i = 0; i < n; i++) { d += (a[i] - ref[i]) * (double) (a[i] - ref[i]); r += (double) ref[i] * ref[i]; }
    return std::sqrt(d / r);
}

template <class T> T * dev_alloc(size_t n) { T * p; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
template <class T> void to_dev(T * d, const std::vector<T> & h) { CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
template <class T> std::vector<T> to_host(const T * d, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}
