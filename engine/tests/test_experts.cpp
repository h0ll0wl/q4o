#undef NDEBUG
#include "directio.h"
#include "experts.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <unistd.h>

int main(int, char ** argv) {
    const std::string path = std::string(argv[1]) + "/experts.bin";
    const size_t rec = EXPERT_REC[0].size;
    q4o_file f;
    f.fd = open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_DIRECT, 0644);
    assert(f.fd >= 0 && ftruncate(f.fd, 10 * rec) == 0);          // sparse
    uint32_t * page = (uint32_t *) dio_alloc(4096);
    for (uint32_t e = 0; e < 10; e++) {
        f.expert_off[1][e] = (9 - e) * rec;                       // not in order of id
        page[0] = 1000 + e;
        assert(dio_write(f.fd, page, 4096, f.expert_off[1][e]));
    }
    uint8_t * staging = (uint8_t *) dio_alloc(8 * rec);
    const int32_t ids[8] = {3, 9, 0, 5, 1, 7, 2, 4};
    std::string err;
    assert(experts_load(f, 1, ids, staging, err));
    for (int k = 0; k < 8; k++) assert(*(uint32_t *) (staging + k * rec) == 1000u + (uint32_t) ids[k]);

    uint8_t * bufs = (uint8_t *) dio_alloc(expert_reader::N_BUF * SLOT_BYTES);
    {
        expert_reader r;
        assert(r.open(f, bufs, err));
        const auto key = [](int e) { return N_EXPERT + e; };
        for (const int e : {3, 9, 0, 5}) assert(r.start(key(e)) >= 0);
        r.submit();
        r.forget(1, ids, 1);                                          // only 3 is still wanted
        assert(r.find(key(3)) >= 0 && r.find(key(9)) == -1);
        int landed = 0;
        while (r.in_flight) if (const int i = r.wait(err); i >= 0) landed++, assert(r.b[i].key == key(3) && *(uint32_t *) r.mem[i] == 1003), r.b[i].st = r.HELD;
        assert(landed == 1 && r.find(key(3)) == -1);                  // the GPU has it, the next reader must not
        r.release();
        for (int i = 0; i < r.N_BUF; i++) assert(r.start(key(i % 10)) >= 0);
        assert(r.start(key(1)) == -1 && r.drain(err) && r.start(key(1)) >= 0);
        r.submit();
        assert(r.drain(err));
        assert(ftruncate(f.fd, 0) == 0 && r.start(key(1)) >= 0);
        r.submit();
        assert(r.wait(err) == -2 && err.find("layer 1 expert 1") != std::string::npos);
        assert(ftruncate(f.fd, 10 * rec) == 0);
    }
    free(bufs);
    // test_short_read_is_an_error: the file ends inside the record of expert 3
    assert(ftruncate(f.fd, (off_t) (f.expert_off[1][3] + rec - 4096)) == 0);
    assert(!experts_load(f, 1, ids, staging, err) && err.find("layer 1 expert 3") != std::string::npos);
    const int32_t bad[8] = {4, 5, 6, 7, 8, 256, 9, 5};
    assert(!experts_load(f, 1, bad, staging, err) && err.find("256") != std::string::npos);
    free(page), free(staging);
    unlink(path.c_str());
    puts("test_experts OK");
}
