// board_load [PACK]: the dense section in the arena is what the file has.
#include "board_util.h"
#include "arena.h"
#include <chrono>

int main(int argc, char ** argv) {
    q4o_file f;
    arena a;
    std::string err;
    if (!q4o_open(argc > 1 ? argv[1] : q4o_data("qwen4.q4o").c_str(), f, err)) { printf("%s\n", err.c_str()); return 1; }
    dense_layout d;
    REQUIRE(plan_dense(f, {}, d, err));
    const arena_plan p = plan_arena(d.bytes, {}, 4096, 0, N_USED * (size_t) 1703936);
    arena big;
    arena_plan huge = p;
    huge.total = (size_t) 64 << 30;
    REQUIRE(!arena_open(big, huge, 300, err) && err.find("margin") != std::string::npos);
    if (!arena_open(a, p, 300, err)) { printf("%s\n", err.c_str()); return 1; }
    const auto t0 = std::chrono::steady_clock::now();
    if (!load_dense(f, d, a, err)) { printf("%s\n", err.c_str()); return 1; }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    srand(1);
    for (int i = 0; i < 8; i++) {
        const auto & [tp, to] = d.at[rand() % d.at.size()];
        const q4o_tensor & t = *tp;
        std::vector<uint8_t> w(t.bytes);
        REQUIRE(dio_read_range(f.dense_fd, w.data(), w.size(), f.dense_off + t.off));
        REQUIRE(to_host(a.dev + to, w.size()) == w);
    }
    printf("board_load OK: %zu MiB dense in %.2f s, arena %zu MiB, lowest MemAvailable %d MiB\n", p.dense >> 20, s, p.total >> 20, watchdog_low_mib());
    arena_close(a);
}
