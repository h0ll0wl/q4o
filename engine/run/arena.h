// One device allocation for everything, made once at startup. Running out of memory freezes the board, so the size is checked
// against MemAvailable before and after.
#pragma once
#include "weights.h"
#include <cstddef>

struct arena_plan { size_t dense, kv, indexer, states, scratch, batch, slots, total; };  // sizes, each a multiple of 4096, in this order
arena_plan plan_arena(size_t dense_bytes, layer_range, int n_ctx, size_t batch_bytes, size_t slot_bytes, bool draft = false);  // draft: the MTP layer is here: its state, and a second place for the others'
void       split_slots(size_t slot_bytes, layer_range, int n_slots[3]);           // the same share of every class's experts
size_t     arena_budget(size_t mem_available, size_t margin, size_t need);        // need, or 0 = refuse

// board only
struct arena { uint8_t * dev = nullptr; arena_plan p{}; };
size_t arena_avail(int margin_mib, std::string & err);                            // bytes that can be allocated now, 0 + err; starts the watchdog first
bool arena_open(arena &, const arena_plan &, int margin_mib, std::string & err);  // starts the watchdog first
void arena_close(arena &);
bool load_dense(const q4o_file &, const dense_layout &, arena &, std::string & err);  // checks every tensor's checksum on the way
