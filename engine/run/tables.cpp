#include "tables.h"
#include "directio.h"
#include "ple_hash.h"
#include <cstdlib>

constexpr size_t BUF = 2 * DIO_ALIGN;  // a row may straddle a page

bool table_reader::open(const q4o_file & file, std::string & err) {
    mem = (uint8_t *) dio_alloc(DEPTH * BUF);
    for (int i = 0; i < DEPTH; i++) bufs[i] = mem + i * BUF;
    if (!uring_init(&ring, file.fd, bufs, DEPTH, BUF)) { err = std::string("io_uring: ") + strerror(errno); return false; }
    f = &file;
    return true;
}

table_reader::~table_reader() {
    if (f) uring_close(&ring);
    free(mem);
}

bool table_reader::rows(uint32_t section, const std::vector<uint64_t> & row, size_t bytes, uint8_t * out) {
    const q4o_section * s = q4o_sec(*f, section);
    if (!s) return false;
    for (const uint64_t r : row) if ((r + 1) * bytes > s->bytes) return false;
    size_t of[DEPTH], next = 0, done = 0;  // which row a buffer holds
    bool ok = true;
    const auto at = [&](size_t i) { return s->off + row[i] * bytes; };
    const auto start = [&](int b) {
        of[b] = next++;
        const uint64_t skip = at(of[b]) % DIO_ALIGN;
        uring_read(&ring, b, (uint32_t) align_up(skip + bytes, DIO_ALIGN), at(of[b]) - skip, b);
    };
    for (int b = 0; b < DEPTH && next < row.size(); b++) start(b);
    while (done < next) {  // after a failure nothing new starts, but what is under way must land
        uring_submit(&ring);
        uint64_t b;
        int res;
        uring_wait(&ring, &b, &res);
        done++;
        const uint64_t skip = at(of[b]) % DIO_ALIGN;
        uint8_t * to = out + of[b] * bytes;
        if (res >= (int) (skip + bytes)) memcpy(to, mem + b * BUF + skip, bytes);
        else ok = ok && dio_read_range(f->fd, to, bytes, at(of[b]));  // once more
        if (ok && next < row.size()) start((int) b);
    }
    return ok;
}

bool table_reader::embeddings(const int32_t * tok, int n, uint8_t * raw) {
    for (int i = 0; i < n; i++) if (tok[i] < 0 || tok[i] >= N_VOCAB) return false;
    return rows(SEC_EMBD, {tok, tok + n}, ROW_BYTES, raw);
}

bool table_reader::ple(const int32_t * hist, int len, int n, uint8_t * raw) {
    std::vector<uint64_t> r;
    r.reserve(n * 16);
    for (int i = len - n; i < len; i++) {
        uint32_t t[16];
        ple_rows(f->ple, hist, i + 1, t);
        r.insert(r.end(), t, t + 16);
    }
    return rows(SEC_PLE, r, ROW_BYTES / 16, raw);
}
