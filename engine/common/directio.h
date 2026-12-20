// O_DIRECT helpers: model data never goes through the page cache.
#pragma once
#include <cstddef>
#include <cstdint>

constexpr uint64_t DIO_ALIGN = 4096;
constexpr uint64_t align_up(uint64_t n, uint64_t a) { return (n + a - 1) / a * a; }

uint32_t crc32c(uint32_t crc, const void * p, size_t n);               // start with 0, chain by passing the last result
void *   dio_alloc(size_t bytes);                                      // 4096-aligned, free() it; aborts when out of memory
bool     dio_read(int fd, void * buf, size_t n, uint64_t off);         // all aligned; one retry on error or short read, then false
bool     dio_read_range(int fd, void * dst, size_t n, uint64_t off);   // any offset and length, through a bounce buffer
bool     dio_write(int fd, const void * buf, size_t n, uint64_t off);  // all aligned
