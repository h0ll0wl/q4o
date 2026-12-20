// What outlives a request: the state after a prefix of tokens, as files found by the tokens' hash, and which experts were in use.
// Keys and values never change once written, so every SEGMENT tokens of them are a file of their own, which all the prefixes that begin
// with these tokens share: at 120k tokens a prefix is 1.2 GB, but the next turn adds only what is new.
#pragma once
#include "forward.h"
#include <map>

struct prefix_store {
    static constexpr int SEGMENT = 4096;
    struct entry { uint64_t hash; int n; uint64_t bytes; int64_t used; std::vector<uint64_t> segments; };
    std::string dir;
    uint64_t cap = 0;             // bytes; the files unused for longest go first
    uint64_t seed = 0;            // another model file or range of layers: other hashes
    std::vector<entry> all;
    std::map<uint64_t, uint64_t> segments;  // the files that are there: hash of the tokens up to their end, bytes

    bool open(const q4o_ctx *, const std::string & dir, uint64_t cap, std::string & err);  // makes the directory
    std::vector<uint64_t> hashes(const std::vector<int32_t> & tok) const;                   // [n]: of the first n tokens
    const entry * longest(const std::vector<uint64_t> & hashes, int n_max) const;           // null: none
    bool save(q4o_ctx *, std::string & err);                                                // the state as it is now, unless it is there already
    bool load(q4o_ctx *, entry, const std::vector<int32_t> & tok, std::string & err);       // false: gone or damaged, here or on the other board; the context is empty
    void forget(entry e) { remove(e); trim(); }                                             // on the worker, when the head says M_DROP
private:
    std::string path(const entry &) const;
    std::string segment_path(uint64_t hash) const;
    void remove(const entry &);
    void trim(q4o_ctx * = nullptr);  // down to cap, and no segments that nobody needs. With c: what goes, goes on the other board too
};

// The experts' scores as a file, and the cache filled with the best of them. A missing file is not an error: false with err empty.
bool hot_save(const q4o_ctx *, const std::string & path, std::string & err);
bool hot_load(q4o_ctx *, const std::string & path, std::string & err);
