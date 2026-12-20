#undef NDEBUG
#include "arena.h"
#include <cassert>
#include <cstdio>

int main() {
    const size_t MiB = 1 << 20, SLOT = 1703936;
    const arena_plan p = plan_arena(2254 * MiB + 1, {}, 4096, 0, 8 * SLOT);
    assert(p.dense == 2254 * MiB + 4096);
    assert(p.kv == 10ull * 4096 * KV_ROW);                              // 10 layers
    assert(p.indexer == 10 * (1024 * IX_ROW + 4 * 128 * 4));          // pooled keys + 4 raw ones per layer
    assert(p.states >= 30 * (2 * MiB + 96 * 1024) + 9 * 8192 * 4);
    assert(p.slots == 8 * SLOT);
    for (const size_t s : {p.dense, p.kv, p.indexer, p.states, p.scratch, p.slots}) assert(s % 4096 == 0 && s > 0);
    assert(p.total == p.dense + p.kv + p.indexer + p.states + p.scratch + p.slots);
    assert(plan_arena(0, {}, 8192, 0, 8 * SLOT).kv == 2 * p.kv);
    // two ranges need together what the whole needs; PLE's history goes with layer 1
    const arena_plan a = plan_arena(0, {0, 18}, 4096, 0, 8 * SLOT), b = plan_arena(0, {19, 39}, 4096, 0, 8 * SLOT);
    assert(a.kv == p.kv / 10 * 4 && b.kv == p.kv / 10 * 6 && a.states + b.states == p.states);
    assert(a.states > 15 * (2 * MiB + 96 * 1024) && b.states == 15 * (2 * MiB + 96 * 1024));
    // test_arena_refuses_below_need
    assert(arena_budget(2500 * MiB, 300 * MiB, 2400 * MiB) == 0);
    assert(arena_budget(2700 * MiB, 300 * MiB, 2400 * MiB) == 2400 * MiB);
    assert(arena_budget(100 * MiB, 300 * MiB, 1) == 0);               // no wrap-around
    int n[3];
    split_slots(2560 * MiB, {}, n);
    size_t used = 0;
    for (int c = 0; c < 3; c++) used += (size_t) n[c] * EXPERT_REC[c].size;
    assert(used <= 2560 * MiB && used > 2550 * MiB && n[1] == n[2] && n[0] / 3 == n[1]);
    split_slots((size_t) 100 << 30, {24, 39}, n);
    assert(n[0] == 0 && n[1] == 8 * 256 && n[2] == 8 * 256);             // never more than there are
    puts("test_arena OK");
}
