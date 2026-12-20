// The end-to-end oracle: log-probabilities saved by llama-perplexity --kl-divergence-base, and the KLD against them.
// File: "_logits_" | u32 n_ctx | i32 n_vocab, n_chunk | i32 tokens[n_chunk * n_ctx] | rows, for the second half of each chunk.
// Row: f32 scale, min | u16 q[n_vocab, padded to even]; log p = scale * q + min.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct kld_base {
    int fd = -1;
    uint32_t n_ctx = 0;
    int32_t n_vocab = 0, n_chunk = 0;
    std::vector<int32_t> tokens;
    int first() const { return (int) n_ctx / 2; }                // row i of a chunk is the output of position first() + i
    int n_rows() const { return (int) n_ctx - 1 - first(); }
    size_t row_u16() const { return 2 * (((size_t) n_vocab + 1) / 2) + 4; }
    kld_base() = default;
    kld_base(const kld_base &) = delete;
    ~kld_base();
};
bool kld_open(const char * path, kld_base &, std::string & err);
bool kld_row(const kld_base &, int chunk, int i, std::vector<uint16_t> & row, std::string & err);

struct kld_sum { std::vector<double> v; int same_top = 0; double mean() const; };
void kld_add(kld_sum &, int n_vocab, const uint16_t * base_row, const float * logits);  // the fork's formula; NaN counts as infinite
