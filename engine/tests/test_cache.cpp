// The eviction policy on the fork's recorded routing: it must miss what the fork's own simulation (scripts/moe-cache-tune.py) misses.
#undef NDEBUG
#include "cache.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>

int main() {
    std::ifstream f("tests/N1024.trace", std::ios::binary);
    const std::vector<char> d((std::istreambuf_iterator<char>(f)), {});
    assert(d.size() > 16 && !memcmp(d.data(), "MCT1", 4));
    size_t at = 4;
    const auto u32 = [&] { uint32_t v; memcpy(&v, &d[at], 4); at += 4; return v; };
    at += 8;
    for (uint32_t g = u32(); g--;) { at += 8; at += 4 * u32(); at += 16 + 24; at += 8 * u32(); }
    const size_t records = at;

    const struct { int slots[3], miss[3]; } want[] = {{{614, 204, 204}, {16216, 4222, 5569}}, {{1105, 368, 368}, {10917, 2664, 3685}}, {{1658, 552, 552}, {7624, 1824, 2634}}};
    for (const auto & w : want) {
        expert_cache c;
        c.init(w.slots);
        int miss[3] = {};
        for (at = records; at < d.size();) {
            const uint32_t il = u32(); u32();
            const uint32_t n = u32();
            int32_t ids[N_USED], slot[N_USED];
            if (n == N_USED && il < N_LAYER) {
                memcpy(ids, &d[at], sizeof ids);
                const int m = c.use(il, ids, slot), x = xclass_of(il);
                miss[x] += __builtin_popcount(m);
                std::sort(slot, slot + N_USED);
                assert(slot[0] >= 0 && slot[7] < w.slots[x] && std::unique(slot, slot + N_USED) == slot + N_USED);
                for (const int32_t e : ids) assert(c.pools[x].key[c.find(il, e)] == (int) il * N_EXPERT + e);
            }
            at += 4 * n;
        }
        printf("slots %d %d %d: missed %d %d %d, the fork's simulation %d %d %d\n", w.slots[0], w.slots[1], w.slots[2], miss[0], miss[1], miss[2], w.miss[0], w.miss[1], w.miss[2]);
        // not exact: the order of the fills within a layer differs, and so do ties
        for (int x = 0; x < 3; x++) assert(abs(miss[x] - w.miss[x]) * 100 < w.miss[x]);
        c.drop(3, 5);
        assert(c.find(3, 5) == -1);
    }
    // batches: an expert is admitted only over one that scores less
    expert_cache c;
    const int n[3] = {16, 16, 16};
    c.init(n);
    std::vector<int32_t> ids;
    for (int t = 0; t < 4; t++) for (int k = 0; k < N_USED; k++) ids.push_back(k < 4 ? k : 4 + t * 4 + k);  // 0-3 in every token, the others once
    c.use_batch(0, ids.data(), 4);
    assert(c.clock[0] == 4 && c.find(0, 0) == -1 && c.score_now(0) > 3.8f && c.score_now(ids[4]) < 1);
    for (int e = 8; e < 24; e++) assert(c.admit(0, e) >= 0);          // room for all
    assert(c.admit(0, 0) >= 0 && c.find(0, 8) == -1 && c.find(0, 0) >= 0);
    assert(c.admit(1, 9) == -1);                                      // never used
    puts("test_cache OK");
}
