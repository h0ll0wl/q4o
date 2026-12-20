#include "arena.h"
#include "directio.h"
#include <algorithm>

arena_plan plan_arena(size_t dense_bytes, layer_range r, int n_ctx, size_t batch_bytes, size_t slot_bytes, bool draft) {
    size_t full = 0, gdn = 0;
    for (int il = r.first; il <= r.last; il++) (is_full_attn(il) ? full : gdn)++;
    const size_t ctx = n_ctx;
    const auto pages = [](size_t n) { return (size_t) align_up(n, 4096); };
    arena_plan p{};
    p.dense   = pages(dense_bytes);
    p.kv      = pages(full * ctx * KV_ROW);
    p.indexer = pages(full * (ctx / QSA_BLOCK * IX_ROW + QSA_BLOCK * 128 * 4));
    p.states  = pages(gdn * (32 * 128 * 128 + 3 * 8192) * 4 * (draft ? 2 : 1) + (r.has(PLE_LAYER) ? 9 * 8192 * 4 : 0));
    p.scratch = (4 << 20) + (draft ? (size_t) MTP_WINDOW * KV_ROW + (1 << 20) : 0);
    p.batch   = pages(batch_bytes);
    p.slots   = pages(slot_bytes);
    p.total   = p.dense + p.kv + p.indexer + p.states + p.scratch + p.batch + p.slots;
    return p;
}

void split_slots(size_t slot_bytes, layer_range r, int n_slots[3]) {
    int layers[3] = {};
    double all = 0;
    for (int il = r.first; il <= r.last; il++) layers[xclass_of(il)]++, all += (double) N_EXPERT * EXPERT_REC[xclass_of(il)].size;
    const double share = std::min(1.0, (double) slot_bytes / all);
    for (int c = 0; c < 3; c++) n_slots[c] = (int) (share * N_EXPERT * layers[c]);
}

size_t arena_budget(size_t mem_available, size_t margin, size_t need) {
    return mem_available >= margin && mem_available - margin >= need ? need : 0;
}
