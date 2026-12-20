#include "experts.h"
#include "directio.h"
#include <algorithm>

static uint32_t size_of(int key) { return EXPERT_REC[xclass_of(key / N_EXPERT)].size; }
static std::string cannot_read(int il, int e) { return "cannot read layer " + std::to_string(il) + " expert " + std::to_string(e); }

bool experts_load(const q4o_file & f, int il, const int32_t ids[N_USED], uint8_t * staging, std::string & err) {
    const size_t bytes = EXPERT_REC[xclass_of(il)].size;
    for (int k = 0; k < N_USED; k++) {
        if (ids[k] < 0 || ids[k] >= N_EXPERT || !dio_read(f.fd, staging + k * bytes, bytes, f.expert_off[il][ids[k]])) {
            err = cannot_read(il, ids[k]);
            return false;
        }
    }
    return true;
}

bool expert_reader::open(const q4o_file & file, uint8_t * staging, std::string & err) {
    for (int i = 0; i < N_BUF; i++) mem[i] = staging + i * SLOT_BYTES;
    if (!uring_init(&ring, file.fd, mem, N_BUF, SLOT_BYTES)) { err = std::string("io_uring: ") + strerror(errno); return false; }
    f = &file;
    return true;
}

expert_reader::~expert_reader() {
    std::string err;
    if (f) drain(err), uring_close(&ring);  // the kernel must not write into buffers that are gone
}

int expert_reader::find(int key) const {
    for (int i = 0; i < N_BUF; i++) if ((b[i].st == READING || b[i].st == LANDED) && !b[i].stale && b[i].key == key) return i;
    return -1;
}

int expert_reader::start(int key) {
    for (int i = 0; i < N_BUF; i++) {
        if (b[i].st != FREE) continue;
        b[i] = {READING, false, key};
        if (in_flight++ == 0) since = std::chrono::steady_clock::now();
        uring_read(&ring, i, size_of(key), f->expert_off[key / N_EXPERT][key % N_EXPERT], i);
        return i;
    }
    return -1;
}

int expert_reader::wait(std::string & err) {
    uint64_t i;
    int res;
    uring_wait(&ring, &i, &res);
    if (--in_flight == 0) busy_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - since).count();
    buffer & x = b[i];
    bytes += size_of(x.key);
    if (x.stale) { x.st = FREE; return -1; }
    const int il = x.key / N_EXPERT, e = x.key % N_EXPERT;
    if (res != (int) size_of(x.key) && !dio_read(f->fd, mem[i], size_of(x.key), f->expert_off[il][e])) {
        x.st = FREE;
        err = cannot_read(il, e);
        return -2;
    }
    x.st = LANDED;
    return (int) i;
}

void expert_reader::forget(int il, const int32_t * ids, int n) {
    for (buffer & x : b) {
        if ((x.st != READING && x.st != LANDED) || x.key / N_EXPERT != il || std::find(ids, ids + n, x.key % N_EXPERT) != ids + n) continue;
        if (x.st == LANDED) x.st = FREE;
        else x.stale = true;
    }
}

void expert_reader::release() { for (buffer & x : b) if (x.st == HELD) x.st = FREE; }

bool expert_reader::drain(std::string & err) {
    submit();
    bool ok = true;
    while (in_flight) ok &= wait(err) != -2;
    for (buffer & x : b) x.st = FREE;
    return ok;
}
