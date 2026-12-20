// The 16 PLE table rows of a token: hashes of its last 2 and last 3 tokens, 8 rows each (qwen4exp.cpp, set_input).
// hist[n-1] is the current token. A missing token, and everything at or before an EOS, reads as EOS; an EOS that is the
// current token does not cut its own context.
#pragma once
#include "q4o_file.h"

inline void ple_rows(const q4o_ple & p, const int32_t * hist, int n, uint32_t rows[16]) {
    uint64_t t[3] = {(uint64_t) hist[n - 1], p.eos, p.eos};
    for (int s = 1; s < 3 && s < n && hist[n - 1 - s] != (int32_t) p.eos; s++) t[s] = (uint64_t) hist[n - 1 - s];
    uint64_t mixed = t[0] * p.mult[0] ^ t[1] * p.mult[1];
    for (int h = 0; h < 16; h++) {
        if (h == 8) mixed ^= t[2] * p.mult[2];
        rows[h] = (uint32_t) (mixed % p.head_vocab[h]) + p.head_off[h];
    }
}
