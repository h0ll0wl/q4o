// usage: test_pack_experts FIXTURE_DIR
#undef NDEBUG
#include "directio.h"
#include "gguf.h"
#include "pack.h"
#include "q4o_file.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <unistd.h>
#include <vector>

static std::vector<uint8_t> slice(const std::string & path, uint64_t off, size_t n) {
    std::vector<uint8_t> v(n);
    const int fd = open(path.c_str(), O_RDONLY);
    assert(fd >= 0 && pread(fd, v.data(), n, off) == (ssize_t) n);
    close(fd);
    return v;
}

int main(int, char ** argv) {
    const std::string dir = argv[1], shard1 = dir + "/tiny-00001-of-00002.gguf", out = dir + "/experts.q4o";
    std::string err;

    assert(crc32c(0, "123456789", 9) == 0xE3069283);
    assert(crc32c(crc32c(0, "1234", 4), "56789", 5) == 0xE3069283);   // chains

    if (pack_run(shard1.c_str(), out.c_str(), PACK_EXPERTS, err) != 0) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    assert(!std::filesystem::exists(out + ".tmp"));

    q4o_header h;
    memcpy(&h, slice(out, 0, sizeof h).data(), sizeof h);
    assert(memcmp(h.magic, "Q4OPACK", 8) == 0 && h.version == 1 && h.layer_first == 0 && h.layer_count == 2);
    assert(h.n_sections == 1 && h.sec[0].id == SEC_EXPERT && h.sec[0].off % 4096 == 0);
    assert(h.sec[0].off + h.sec[0].bytes == std::filesystem::file_size(out));
    const auto toc = slice(out, h.toc_off, h.toc_bytes);
    assert(crc32c(0, toc.data(), toc.size()) == h.toc_crc);
    static uint64_t expert_off[N_LAYER][N_EXPERT];
    memcpy(expert_off, toc.data(), sizeof expert_off);

    // every record is gate | up | down of that expert, as in the GGUF
    gguf_file * g = gguf_open(shard1.c_str(), err);
    assert(g);
    for (int il = 0; il < 2; il++) for (int e = 0; e < 4; e++) {
        assert(expert_off[il][e] % 4096 == 0);
        uint64_t at = expert_off[il][e];
        for (const char * part : {"gate", "up", "down"}) {
            const gguf_tensor * t = gguf_find(g, ("blk." + std::to_string(il) + ".ffn_" + part + "_exps.weight").c_str());
            const size_t n = t->bytes / 4;
            assert(slice(out, at, n) == slice(shard1, t->file_off + e * n, n));
            at += n;
        }
    }
    assert(expert_off[1][3] > expert_off[1][2] && expert_off[1][0] > expert_off[0][3]);
    gguf_close(g);

    assert(q4o_verify(out.c_str(), err));
    // one flipped byte in a record
    const int fd = open(out.c_str(), O_RDWR);
    uint8_t b = slice(out, expert_off[1][2] + 77, 1)[0] ^ 1;
    assert(pwrite(fd, &b, 1, expert_off[1][2] + 77) == 1);
    close(fd);
    assert(!q4o_verify(out.c_str(), err) && err.find("SEC_EXPERT") != std::string::npos);

    // a failed run leaves neither a file nor a .tmp
    const std::string bad = dir + "/bad.q4o";
    assert(pack_run((dir + "/truncated.gguf").c_str(), bad.c_str(), PACK_EXPERTS, err) != 0 && !err.empty());
    assert(!std::filesystem::exists(bad) && !std::filesystem::exists(bad + ".tmp"));

    // dio_read: a read that cannot be whole is an error
    const int d = open(out.c_str(), O_RDONLY | O_DIRECT);
    void * buf = dio_alloc(8192);
    const uint64_t size = std::filesystem::file_size(out);
    assert(dio_read(d, buf, 4096, size - 4096) && !dio_read(d, buf, 8192, size - 4096));
    free(buf);
    close(d);
    puts("test_pack_experts OK");
}
