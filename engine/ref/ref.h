// The CPU reference: each block of the model in plain, slow C++, written from the fork's qwen4exp.cpp. The GPU blocks are checked
// against it. Inputs of a quantized matrix go through q8_1 first, as on the GPU, so both sides do the same arithmetic.
#pragma once
#include "weights.h"
#include <vector>

struct ref_state {                                  // of one sequence; a fresh one is position 0
    std::vector<float> conv[N_LAYER], s[N_LAYER];   // gated DeltaNet: 3 x 8192 raw qkv, oldest first | 32 heads x 128 columns x 128
    std::vector<float> k[N_LAYER], v[N_LAYER];      // full attention: 2 x 256 per position, rounded as the engine keeps them
    std::vector<float> raw[N_LAYER], pooled[N_LAYER];  // indexer keys: 128 per position | 128 per complete block
    std::vector<float> ple;                         // 9 x 8192, oldest first
};

void ref_quant(const float * x, float * xq, int n);                     // what is left of x after q8_1
void ref_matvec(const mat &, const float * x, float * y);               // quantizes x itself if the matrix is quantized
void ref_rope(float * x, int dims, int pos);                            // the first 64 of dims rotate, pairs (i, i + 32)
void ref_hc_mix(const hc_w &, const float * res, float * mixed, float * inject);  // inject null: the head
void ref_hc_combine(const float * res, const float * out, const float * inject, float * res_out);
void ref_ple(const ple_w &, ref_state &, const float * emb, const float * res, float * res_out);
void ref_gdn(const gdn_w &, ref_state &, int il, const float * x, float * out);
void ref_attn(const attn_w &, ref_state &, int il, int pos, const float * x, float * out, std::vector<int> * blocks = nullptr, std::vector<float> * before = nullptr);  // before: what goes into the output matrix
void ref_router(const float * logits, int32_t ids[N_USED], float w[N_USED]);
// The MTP layer at position pos, from the last residual of pos - 1 and the embedding of the token at pos; st.k[0] and st.v[0] are its keys and
// values, of positions pos0 on. logits: N_DRAFT. With logits null only the keys and values are made.
void ref_mtp(const mtp_w &, ref_state &, int pos0, int pos, const float * emb, const float * h, float * logits, int32_t ids[N_USED] = nullptr);
// rec[k]: the packed record of routed expert k
void ref_moe(const moe_w &, int xclass, const uint8_t * const rec[N_USED], const float w[N_USED], const float * x, float * out);
