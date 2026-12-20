// The few lines of io_uring the engine needs, on raw system calls: O_DIRECT reads of one file into a fixed set of buffers.
// No IOPOLL: it timed out on Tegra in warpgrid's log.
#pragma once
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#include <vector>

struct uring {
    int ring = -1;
    bool fixed = false;       // buffers registered; otherwise every read pins its pages again
    void ** bufs = nullptr;
    unsigned * sq_tail, * sq_mask, * sq_array, * cq_head, * cq_tail, * cq_mask;
    io_uring_sqe * sqes;
    io_uring_cqe * cqes;
    void * map = nullptr;
    size_t map_bytes = 0, sqe_bytes = 0;
    unsigned queued = 0;      // written but not submitted
};

// bufs must stay valid. At most 64 reads may be in flight. False + errno on failure.
static inline bool uring_init(uring * u, int fd, void ** bufs, int n_bufs, size_t buf_bytes) {
    io_uring_params p{};
    p.flags = IORING_SETUP_COOP_TASKRUN;
    u->ring = (int) syscall(__NR_io_uring_setup, 64, &p);
    if (u->ring < 0) return false;
    if (!(p.features & IORING_FEAT_SINGLE_MMAP)) { errno = ENOSYS; return false; }
    const size_t sq = p.sq_off.array + p.sq_entries * sizeof(unsigned), cq = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    u->map_bytes = sq > cq ? sq : cq;
    u->sqe_bytes = p.sq_entries * sizeof(io_uring_sqe);
    u->map = mmap(nullptr, u->map_bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, u->ring, IORING_OFF_SQ_RING);
    u->sqes = (io_uring_sqe *) mmap(nullptr, u->sqe_bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, u->ring, IORING_OFF_SQES);
    if (u->map == MAP_FAILED || u->sqes == MAP_FAILED) return false;
    char * m = (char *) u->map;
    u->sq_tail  = (unsigned *) (m + p.sq_off.tail);
    u->sq_mask  = (unsigned *) (m + p.sq_off.ring_mask);
    u->sq_array = (unsigned *) (m + p.sq_off.array);
    u->cq_head  = (unsigned *) (m + p.cq_off.head);
    u->cq_tail  = (unsigned *) (m + p.cq_off.tail);
    u->cq_mask  = (unsigned *) (m + p.cq_off.ring_mask);
    u->cqes     = (io_uring_cqe *) (m + p.cq_off.cqes);
    if (syscall(__NR_io_uring_register, u->ring, IORING_REGISTER_FILES, &fd, 1) < 0) return false;
    std::vector<iovec> iov(n_bufs);
    for (int i = 0; i < n_bufs; i++) iov[i] = {bufs[i], buf_bytes};
    u->bufs = bufs;
    u->fixed = syscall(__NR_io_uring_register, u->ring, IORING_REGISTER_BUFFERS, iov.data(), n_bufs) == 0;
    if (!u->fixed) fprintf(stderr, "uring: buffers not registered (%s), using plain reads\n", strerror(errno));
    return true;
}

static inline void uring_close(uring * u) {
    munmap(u->map, u->map_bytes);
    munmap(u->sqes, u->sqe_bytes);
    close(u->ring);
}

static inline void uring_read(uring * u, int buf, uint32_t len, uint64_t off, uint64_t tag) {
    const unsigned tail = *u->sq_tail, i = tail & *u->sq_mask;
    io_uring_sqe & s = u->sqes[i];
    memset(&s, 0, sizeof s);
    s.opcode = u->fixed ? IORING_OP_READ_FIXED : IORING_OP_READ;
    s.flags = IOSQE_FIXED_FILE;
    s.fd = 0;
    s.addr = (uint64_t) u->bufs[buf];
    s.len = len;
    s.off = off;
    s.buf_index = u->fixed ? buf : 0;
    s.user_data = tag;
    u->sq_array[i] = i;
    std::atomic_ref<unsigned>(*u->sq_tail).store(tail + 1, std::memory_order_release);
    u->queued++;
}

static inline void uring_enter(uring * u, unsigned wait_for, unsigned flags) {
    int r;
    while ((r = (int) syscall(__NR_io_uring_enter, u->ring, u->queued, wait_for, flags, nullptr, 0)) < 0 && errno == EINTR) {}
    if (r < 0) { perror("io_uring_enter"); _exit(1); }
    u->queued -= r;
}

static inline void uring_submit(uring * u) { while (u->queued) uring_enter(u, 0, 0); }

static inline bool uring_pending(uring * u) {
    return std::atomic_ref<unsigned>(*u->cq_tail).load(std::memory_order_acquire) != *u->cq_head;
}

// Whether uring_wait would return at once. Enters the kernel, because COOP_TASKRUN posts completions only there.
static inline bool uring_ready(uring * u) {
    if (!uring_pending(u)) uring_enter(u, 0, IORING_ENTER_GETEVENTS);
    return uring_pending(u);
}

// Blocks for one completion. res = bytes read or -errno.
static inline bool uring_wait(uring * u, uint64_t * tag, int * res) {
    while (!uring_pending(u)) uring_enter(u, 1, IORING_ENTER_GETEVENTS);
    const unsigned head = *u->cq_head;
    const io_uring_cqe & c = u->cqes[head & *u->cq_mask];
    *tag = c.user_data;
    *res = c.res;
    std::atomic_ref<unsigned>(*u->cq_head).store(head + 1, std::memory_order_release);
    return true;
}
