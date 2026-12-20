// Which expert is in which slot. One pool of slots per expert class (their records differ in size), shared by the class's layers.
// Policy: every use adds 1 to an expert's score, which halves every 128 tokens; a slot sits in the LRU list of floor(log2(score));
// the victim is the oldest head of the lists, where an age counts half as much per list up.
#pragma once
#include "qwen4.h"
#include <cstdint>
#include <vector>

struct expert_cache {
    static constexpr int N_LIST = 8;
    struct pool { std::vector<int32_t> key, prev, next; std::vector<int8_t> list; int32_t head[N_LIST], tail[N_LIST]; } pools[3];
    std::vector<int32_t> slot_of;  // by key = layer * 256 + expert, -1 = not cached
    std::vector<float> score;      // at the last use
    std::vector<int64_t> last_use;
    int64_t clock[N_LAYER];        // tokens each layer has seen

    void init(const int n_slots[3]);
    int find(int il, int e) const { return slot_of[il * N_EXPERT + e]; }
    // One token's experts: slot[k] is where expert k is or must be put. Returns the misses as a bit mask; their slots are theirs
    // from now on, so whoever cannot fill one must drop() it.
    int use(int il, const int32_t ids[N_USED], int32_t slot[N_USED]);
    void drop(int il, int e);
    // Many tokens at once: counts their uses, gives no slots away.
    void use_batch(int il, const int32_t * ids, int n_tok);
    // A slot for an expert that is in memory anyway, -1 if what would have to go scores higher.
    int admit(int il, int e);
    float score_now(int key) const;
private:
    void move(pool &, int s, int list);
    int victim(const pool &, int il, const int32_t * ids) const;  // ids: N_USED experts of layer il that must stay, or null
    void place(pool &, int slot, int key);
    void touch(int il, int key);
    int list_for(int key) const;
};
