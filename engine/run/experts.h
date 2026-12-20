// Expert records from the file, past the page cache.
#pragma once
#include "q4o_file.h"
#include "uring.h"
#include <chrono>

constexpr size_t SLOT_BYTES = 1703936;  // the largest record

// The 8 records of one layer into staging, record k at k * EXPERT_REC[class].size, synchronously: for the checks. A failed or short
// read is retried once, then named: nothing is computed on it.
bool experts_load(const q4o_file &, int il, const int32_t ids[N_USED], uint8_t * staging, std::string & err);

// Asynchronous reads through io_uring into a fixed set of buffers. One thread. key = layer * 256 + expert.
struct expert_reader {
    static constexpr int N_BUF = 24;
    enum state : uint8_t { FREE, READING, LANDED, HELD };   // HELD: landed and handed to the GPU, which may still copy from it
    struct buffer { state st = FREE; bool stale = false; int key = -1; } b[N_BUF];
    void * mem[N_BUF];
    const q4o_file * f = nullptr;
    uring ring;
    int in_flight = 0;
    double bytes = 0, busy_ms = 0;                          // since opened; busy: at least one read outstanding
    std::chrono::steady_clock::time_point since;

    ~expert_reader();
    bool open(const q4o_file &, uint8_t * staging, std::string & err);  // staging: N_BUF * SLOT_BYTES, aligned to 4096
    int  find(int key) const;       // the buffer that has or will have it, -1
    int  start(int key);            // a free buffer, now reading it; -1 if none is free. Goes out with the next submit()
    void submit() { uring_submit(&ring); }
    bool ready() { return in_flight && uring_ready(&ring); }
    int  wait(std::string & err);   // blocks for one read. Its buffer; -1: nobody wants it any more; -2 + err: it failed
    void forget(int il, const int32_t * ids, int n);  // reads of this layer that are not among ids were wrong guesses
    void release();                 // the GPU is done with all HELD buffers
    bool drain(std::string & err);  // wait for everything and free all buffers
};
