// The policy is the fork's (llama.cpp's moe_cache_lru, MIT, see THIRD_PARTY.md), without its CPU share and device tables.
#include "cache.h"
#include <algorithm>
#include <cmath>

constexpr float HALF_LIFE = 128;

void expert_cache::init(const int n_slots[3]) {
    for (int c = 0; c < 3; c++) {
        pool & p = pools[c];
        const int n = n_slots[c];
        p.key.assign(n, -1), p.list.assign(n, 0), p.prev.resize(n), p.next.resize(n);
        for (int s = 0; s < n; s++) p.prev[s] = s - 1, p.next[s] = s + 1 < n ? s + 1 : -1;
        std::fill_n(p.head, N_LIST, -1), std::fill_n(p.tail, N_LIST, -1);
        p.head[0] = n ? 0 : -1, p.tail[0] = n - 1;
    }
    slot_of.assign(N_LAYER * N_EXPERT, -1);
    score.assign(N_LAYER * N_EXPERT, 0);
    last_use.assign(N_LAYER * N_EXPERT, 0);
    std::fill_n(clock, N_LAYER, 0);
}

void expert_cache::move(pool & p, int s, int to) {  // to the recently used end
    const int from = p.list[s];
    (p.prev[s] >= 0 ? p.next[p.prev[s]] : p.head[from]) = p.next[s];
    (p.next[s] >= 0 ? p.prev[p.next[s]] : p.tail[from]) = p.prev[s];
    p.prev[s] = p.tail[to], p.next[s] = -1;
    (p.tail[to] >= 0 ? p.next[p.tail[to]] : p.head[to]) = s;
    p.tail[to] = s;
    p.list[s] = (int8_t) to;
}

int expert_cache::list_for(int key) const { return std::clamp((int) std::log2(score[key]), 0, N_LIST - 1); }

void expert_cache::touch(int il, int key) {
    score[key] = std::fma(score[key], std::exp2(-(float) (clock[il] - last_use[key]) / HALF_LIFE), 1.0f);
    last_use[key] = clock[il];
}

int expert_cache::victim(const pool & p, int il, const int32_t * ids) const {
    int best = -1;
    double best_age = -1;
    for (int l = 0; l < N_LIST; l++) {
        int s = p.head[l];
        while (ids && s >= 0 && p.key[s] >= 0 && p.key[s] / N_EXPERT == il && std::find(ids, ids + N_USED, p.key[s] % N_EXPERT) != ids + N_USED) s = p.next[s];
        if (s < 0) continue;
        if (p.key[s] < 0) return s;
        const double age = std::ldexp((double) (clock[p.key[s] / N_EXPERT] - last_use[p.key[s]]), -l);
        if (age > best_age) best = s, best_age = age;
    }
    return best;  // a pool has more than N_USED slots
}

void expert_cache::place(pool & p, int s, int key) {
    if (p.key[s] >= 0) slot_of[p.key[s]] = -1;
    p.key[s] = key, slot_of[key] = s;
    move(p, s, list_for(key));
}

float expert_cache::score_now(int key) const { return score[key] * std::exp2(-(float) (clock[key / N_EXPERT] - last_use[key]) / HALF_LIFE); }

void expert_cache::use_batch(int il, const int32_t * ids, int n_tok) {
    pool & p = pools[xclass_of(il)];
    for (int t = 0; t < n_tok; t++, clock[il]++) for (int k = 0; k < N_USED; k++) touch(il, il * N_EXPERT + ids[t * N_USED + k]);
    for (int e = 0; e < N_EXPERT; e++) {
        const int key = il * N_EXPERT + e;
        if (slot_of[key] >= 0 && last_use[key] >= clock[il] - n_tok && score[key] > 0) move(p, slot_of[key], list_for(key));
    }
}

int expert_cache::admit(int il, int e) {
    pool & p = pools[xclass_of(il)];
    const int key = il * N_EXPERT + e, s = victim(p, il, nullptr);
    if (s < 0 || (p.key[s] >= 0 && score_now(p.key[s]) >= score_now(key))) return -1;
    place(p, s, key);
    return s;
}

int expert_cache::use(int il, const int32_t ids[N_USED], int32_t slot[N_USED]) {
    pool & p = pools[xclass_of(il)];
    int miss = 0;
    for (int k = 0; k < N_USED; k++) {
        const int key = il * N_EXPERT + ids[k];
        touch(il, key);
        slot[k] = slot_of[key];
        if (slot[k] >= 0) move(p, slot[k], list_for(key));
        else miss |= 1 << k;
    }
    for (int k = 0; k < N_USED; k++) {
        if (!(miss >> k & 1)) continue;
        const int s = victim(p, il, ids), key = il * N_EXPERT + ids[k];
        place(p, slot[k] = s, key);
    }
    clock[il]++;
    return miss;
}

void expert_cache::drop(int il, int e) {
    const int key = il * N_EXPERT + e, s = slot_of[key];
    if (s < 0) return;
    pools[xclass_of(il)].key[s] = -1, slot_of[key] = -1;
}
