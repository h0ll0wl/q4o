// The GPU kernels' host interface. All launches are asynchronous on the given stream.
// Where a function takes n (1 unless given), it does n tokens, each array packed token after token.
#pragma once
#include "weights.h"
#include <cstdint>
#include <cuda_runtime.h>

struct q8_1 { uint16_t d, s; int8_t qs[32]; };  // ggml's block_q8_1: scale and scale*sum(qs) as halves, 32 values
static_assert(sizeof(q8_1) == 36);

// The positions *pos + add, n of them. The kernels read *pos when they run: it must not change while launches are pending.
struct span { const int * pos; int add = 0, n = 1; };

void k_quant_q8_1(const float * x, q8_1 * out, int n, cudaStream_t);

// The 8 routed experts of one layer. slots: packed records (EXPERT_REC[xclass]) back to back; slot[k] = -1 skips expert k.
// x holds 2048 values, act 8 x 512.
void k_expert_gate_up(int xclass, const q8_1 * x, const uint8_t * slots, const int32_t * slot, q8_1 * act, cudaStream_t);
// acc[2048] = (add ? acc : 0) + sum over k of w[k] * down_k(act_k), in FP32
void k_expert_down_sum(int xclass, const q8_1 * act, const uint8_t * slots, const int32_t * slot, const float * w,
                       float * acc, bool add, cudaStream_t);

// y = W x. Quantized types take x as q8_1, float types (F32, BF16) as it is.
void k_gemv_q(const mat &, const q8_1 * x, float * y, cudaStream_t);
void k_gemv_f(const mat &, const float * x, float * y, cudaStream_t);

// The same for n tokens. Inputs as n x n_in 8-bit values with a scale, and scale * sum, per 32. y: n x n_out
struct batch_q { int8_t * q; float * d, * s; };
void k_batch_quant(const float * x, int stride, int n_in, int n, const batch_q &, cudaStream_t);  // token t starts at x + t * stride
void k_gemm_q(const mat &, const batch_q & x, const int32_t * list, int n, float * y, cudaStream_t);  // list: which tokens, as entries (below); null: 0 .. n-1
void k_gemm_f(const mat &, const float * x, int n, float * y, cudaStream_t);
// An entry is token * 8 + k, one of the token's 8 experts. out[token] += weight[entry] * y[i]; no token twice in one list
void k_scatter_add(const float * y, const int32_t * list, int n, const float * weight, float * out, cudaStream_t);

// hyper-connections: 4 residual streams of 2048
void k_stream_norm(const float * x, const float * w, float * y, cudaStream_t, int n = 1);      // RMS norm per stream, times 8192 weights
void k_hc_low(float * lo, int n_inject, float * inject, cudaStream_t, int n = 1);              // lo = silu(lo / 4); the inject rows behind it only / 4
void k_hc_mix(const float * xn, const float * gate, float * mixed, cudaStream_t, int n = 1);   // mean over the streams of xn * sigmoid(gate)
void k_hc_combine(const float * res, const float * out, const float * inject, float * res_out, cudaStream_t, int n = 1);

void k_spread(const float * x, float * res, cudaStream_t, int n = 1);                // 2048 values into all 4 streams

// PLE. hist: 9 x 8192 normed inputs, slot = position % 9
void k_ple_gate(const float * key, const float * query, const float * value, float * gated, cudaStream_t, int n = 1);
void k_ple_conv(const float * xn, float * hist, const int * pos, const uint16_t * conv, const float * gated, const float * res, float * res_out, cudaStream_t);
void k_ple_conv_n(const float * xn, float * hist, const span &, const uint16_t * conv, const float * gated, const float * res, float * res_out, cudaStream_t);

// gated DeltaNet. hist: 3 x 8192, oldest first; S: 32 heads x 128 columns x 128
// One token: the new state goes to hist_out and S_out, which may be the old one's place
void k_gdn_conv(const float * qkv, const float * hist, float * hist_out, const float * conv, float * c, cudaStream_t);
void k_gdn_delta(const float * c, const float * beta_alpha, const float * dt, const float * a, const float * S, float * S_out, float * o, cudaStream_t);
void k_gdn_gate(const float * o, const float * norm, const float * z, float * y, cudaStream_t, int n = 1);
// the whole layer but its matrices and its gate, for n tokens. qkvz: n x 12288, ba: n x 64, c: scratch n x 8192, o: n x 4096
void k_gdn_n(const float * qkvz, float * hist, const float * conv, const float * ba, const float * dt, const float * a, float * S, float * c, float * o, int n, cudaStream_t);

// full attention, for a span of positions. Per token: q 16 x 256, k and v 2 x 256, keys of the index 128, cells QSA_CELLS.
// kv: rows of KV_ROW bytes, see qwen4.h
void k_norm_rope(const float * x, int stride, const float * w, int dims, int heads, const span &, bool pooled, void * y, cudaStream_t);  // y: heads x dims, packed;
                                                                                    // pooled: rows of IX_ROW bytes, the key of a block of positions, nothing unless pos ends one
void k_kv_store(const float * k, const float * v, uint8_t * kv, const span &, cudaStream_t, int ring = 1 << 30);  // position p goes to row p % ring
void k_index_pool(const float * key, float * raw4, const span &, float * mean, cudaStream_t);  // keeps the last 4 raw keys; their mean, right when pos ends a block
// cells: the positions attention looks at, at most QSA_CELLS: all of them, or past 512 complete blocks the best 512 and the incomplete one
void k_qsa_pick(const span &, int n_ctx, const float * score, int32_t * cells, cudaStream_t);  // the second half of k_qsa_select
void k_qsa_select(const float * q, const uint8_t * pooled, const span &, int n_ctx, float * score, int32_t * cells, cudaStream_t);
// gate: 16 heads, 512 apart. gate: 8192 per token. tmp: 16 x QSA_CELLS floats per token
void k_attention(const float * q, const uint8_t * kv, const int32_t * cells, const span &, const float * gate, float * tmp, float * o, cudaStream_t);

// the MTP layer's input: per token and stream, the normed embedding and the stream of the normed residual h (halves), 4 x 4096
void k_mtp_join(const float * emb, const uint16_t * h, const float * enorm, const float * hnorm, float * in, cudaStream_t, int n = 1);
void k_halves(const float * x, uint16_t * y, size_t n, cudaStream_t);                // n: a multiple of 256

// MoE
void k_router_top8(const float * logits, int32_t * ids, float * w, cudaStream_t, int n = 1);   // softmax over 256, best 8, ties to the lower id
// those of the best 8 whose logit is at least `margin` above the 8th's, best first, then -1
void k_top_ids(const float * logits, float margin, int32_t * ids, cudaStream_t);
void k_glu(const float * gate, const float * up, float * act, cudaStream_t, int n = 1);        // silu(gate) * up, 512
void k_add_gated(float * y, const float * x, const float * logit, cudaStream_t, int n = 1);    // y += x * sigmoid(logit), 2048
