// Rows of the two tables that stay on the drive: the token embeddings and the n-gram table (PLE), many reads at a time. Both give
// 1152 bytes per token, 2048 values in IQ4_NL; PLE's are 16 rows of 72 bytes.
#pragma once
#include "q4o_file.h"
#include "uring.h"

constexpr size_t ROW_BYTES = N_EMBD / 32 * 18;

struct table_reader {
    static constexpr int DEPTH = 32;
    const q4o_file * f = nullptr;
    uring ring;
    uint8_t * mem = nullptr;
    void * bufs[DEPTH];
    ~table_reader();
    bool open(const q4o_file &, std::string & err);
    bool embeddings(const int32_t * tok, int n, uint8_t * raw);           // false: a token that does not exist, or a failed read
    bool ple(const int32_t * hist, int len, int n, uint8_t * raw);        // for the last n of the len tokens so far
private:
    bool rows(uint32_t section, const std::vector<uint64_t> & row, size_t bytes, uint8_t * out);
};
