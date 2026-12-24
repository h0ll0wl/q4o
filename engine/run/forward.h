// The model on the GPU, one token at a time. Every pointer is device memory unless it says host.
#pragma once
#include "arena.h"
#include "cache.h"
#include "experts.h"
#include "kernels.h"
#include "link.h"
#include "request.h"
#include "tables.h"
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct q4o_opts {
    int n_ctx = 4096;
    layer_range layers;     // all 40: what the file has, if that is fewer
    int cache_mib = 0;      // memory for cached experts; 0: all that is free but free_mib
    int free_mib = 600;     // left to the system
    int n_ahead = -1;       // experts of the next layer to read before it asks for them, at most; the guess costs GPU time. -1: 4, or with a part of
                            // the layers 0: there nearly all experts are in memory
    float margin = 0.05f;   // only those this far above the 8th in the guessed router logits: 0.1 is right half the time, 0.4 95%, below 0 13%
    bool graphs = true;     // launch what lies between two expert reads as one captured graph
    int chunk = 0;          // tokens that go through a layer together in a prefill; 0: MAX_CHUNK, or PART_CHUNK for a part of the layers
    const char * draft = nullptr;  // the MTP layer's file (q4o-pack --mtp): this context can guess tokens, and take back its last one
};
struct mtp_ctx;  // mtp.cpp
struct q4o_stats {          // since the context was made
    int64_t tokens = 0, used = 0, missed = 0, ahead = 0, ahead_hit = 0;  // experts; ahead: read on a guess, and of those needed
    double wait_ms = 0, sync_ms = 0, far_ms = 0, head_ms = 0;            // host blocked on the drive, on the GPU, on the other board, on the last layer and the logits
    double bytes = 0, busy_ms = 0;                                       // read; time with a read outstanding
    int64_t guessed = 0, guessed_right = 0;                              // tokens
    double draft_ms = 0;                                                 // for the guesses
    double draft_part_ms[4] = {};                                         // in mtp_guess: waiting for c->s, the embedding read and dequant, the graph and the logits copy, the sampling
    double book_ms = 0, out_ms = 0;                                      // between two layers, for the experts, not waiting; outside q4o_step
};
std::string stats_line(const q4o_stats & from, const q4o_stats & to, double seconds);

constexpr int MAX_CHUNK = 2048;  // in a prefill every expert is read once per chunk, so it should be big
constexpr int PART_CHUNK = 1024;  // but two boards work at once on two chunks, so there should be many
constexpr int SHORT_CHUNK = 512, SHORT_PROMPT = 4096;  // and more of them in a prefill of fewer tokens than this: measured, docs/performance.md
struct batch_mem {               // scratch of a prefill: the first line for a whole chunk, the rest for a group of 128 tokens
    int chunk;
    float * res, * out, * inject, * weight; batch_q x_ffn;
    batch_q xq;
    float * x, * xn, * gate, * big, * low, * t0, * t1, * t2, * o, * score;
    int32_t * cells;
};
size_t batch_layout(batch_mem &, uint8_t * base, int chunk, int n_ctx);  // returns the bytes it takes

struct q4o_ctx {
    q4o_file f;
    arena a;
    model_w w;
    cudaStream_t s = nullptr;
    layer_range layers;
    int n_ctx = 0, n_past = 0;
    int reach = 0;                                 // positions the single-token attention launches cover: a power of 2 past n_past, or a check's n_ctx
    std::vector<int32_t> hist;                     // host: the tokens so far, for PLE
    std::vector<int32_t> rows;                     // host: the tokens whose keys and values are in memory; a reset leaves them, they are not read past n_past
    std::string err;                               // host: why the last call returned false
    q4o_stats st;
    struct miss_count { std::vector<uint32_t> uses, misses; int64_t steps = 0; double wait_ms = 0; };  // per expert, single tokens only
    std::unique_ptr<miss_count> counted;                    // for a study: null, nothing counted
    std::function<void(int, const float *)> on_layer;       // for checks: called with each layer's residual streams
    std::function<void(int, const float *, int)> on_batch;  // the same in a prefill, with the number of tokens
    std::function<bool()> on_chunk;                         // called after each chunk of a prefill but the last; false: stop there

    // two boards: the one with the layers before these (not owned), and host memory, pinned, for the residual of two chunks
    far_board * far = nullptr;
    float * h_res[2] = {};
    // for a far board that guesses: the last residuals as halves, pinned: h_past[0] of the token before a prefill, then up to MTP_WINDOW of its last
    uint16_t * h_past = nullptr, * h_last = nullptr;
    float * h_logits = nullptr;                    // pinned: a copy to pageable memory waits for the GPU and goes slower
    int past_n = 0;                                // and how many the prefill has put there
    int last_at = -1, last_sent = -1;              // the position h_last is of, and the last one the other board got
    sample_cfg how;                                // set by the caller before a step: how the token after it will be picked

    // state of the sequence
    // the recurrent part is there twice with twin = 1: a token reads side and writes side ^ twin, so it can be taken back
    float * conv[2][N_LAYER], * gdn_s[2][N_LAYER];
    int side = 0, twin = 0;
    float * raw[N_LAYER], * ple_hist;
    uint8_t * pooled[N_LAYER];     // rows of IX_ROW bytes
    uint8_t * kv[N_LAYER];
    // experts
    expert_cache cache;
    expert_reader reader;
    int n_slots[3], n_ahead = 0;
    float margin = 0;
    uint8_t * pool[3];                             // the slots of each class
    cudaEvent_t ev_ids = nullptr, ev_guess = nullptr;
    // graphs: from a layer's down projections to the next layer's router (link[side][il + 1]; link[side][first]: up to the first router); what runs beside the reads; the output head
    cudaGraphExec_t link[2][N_LAYER + 1] = {}, beside[N_LAYER] = {}, head = nullptr;
    batch_mem b{};
    std::unique_ptr<mtp_ctx> mtp;
    float * ple_kept = nullptr;                    // what the last token overwrote in ple_hist
    std::function<bool()> on_layer_start;          // asked before every layer of a single token but the first; false: give the token up
    std::deque<int> held;                          // prefill: read buffers the GPU still uses, oldest first, each with its event
    cudaEvent_t ev_buf[expert_reader::N_BUF] = {};
    table_reader tables;
    // scratch. What the experts of a layer still need while other work runs has buffers of its own: xq_ffn, act, weight, t0, t1
    q8_1 * xq, * xq_ffn, * act;
    float * xn, * big, * low, * gate, * t0, * t1, * t2, * o, * score;
    float * emb, * ple_emb, * res, * mixed, * inject, * out, * logits, * weight, * guess_x, * guess_inject;
    int32_t * cells;
    // host, pinned; the GPU reads and writes it too
    uint8_t * staging;
    float * h_emb, * h_rows;                       // h_rows: 128 rows of a table
    int32_t * h_route, * h_list;                   // prefill: 8 experts per token; the tokens of each expert, as entries
    int * h_pos;                                   // n_past for the kernels
    int32_t * h_ids, * h_guess, (* h_slot)[N_USED];  // h_slot: the slot lists of one layer's launches
    ~q4o_ctx();
};

q4o_ctx * q4o_new(const char * pack, const q4o_opts &, std::string & err);  // null + err
void q4o_reset(q4o_ctx *);  // forgets the sequence, keeps the cached experts. Also needed after a failed step

// The blocks. Those with state must see the positions in order; *h_pos is the current one, set it only while the stream is idle. x and out: 2048, res: 4 x 2048.
void hc_mix(q4o_ctx *, const hc_w &, const float * res, float * mixed, float * inject);  // inject null: the head
void blk_hc_mix(q4o_ctx *, int il, int which, const float * res, float * mixed, float * inject);  // which: 0 attention, 1 ffn, 2 head
void blk_ple(q4o_ctx *, const float * emb, const float * res, float * res_out);
void blk_gdn(q4o_ctx *, int il, const float * x, float * out);
void blk_attn(q4o_ctx *, int il, const float * x, float * out);      // leaves the selection in c->cells
// Guesses the next layer's experts from c->res and starts reading them. The result does not depend on what was cached or guessed.
bool blk_moe(q4o_ctx *, int il, const float * x, float * out, int32_t ids_out[N_USED]);

// One token through this context's layers. The residual (host, 4 x 2048 floats) is all that passes between two ranges:
// res_in is what the range before gave, needed unless the range starts at layer 0; res_out may be null. Every range gets the token.
// With c->far set the other board is asked for res_in, and reset, kept and restored along with this one.
// logits (host, N_VOCAB) may be null and need layer 39. False + c->err: a failed read, a bad token, a full context, a wrong buffer.
bool q4o_step(q4o_ctx *, int32_t token, float * logits, const float * res_in = nullptr, float * res_out = nullptr);
// Many tokens, the same way: res_in and res_out have 4 x 2048 floats for each, logits are the last token's.
bool q4o_prefill(q4o_ctx *, const int32_t * tok, int n, float * logits, const float * res_in = nullptr, float * res_out = nullptr);
// Takes back the last token; only with opts.draft, and only if that was a q4o_step after which nothing else ran.
void q4o_undo(q4o_ctx *);
void q4o_head(q4o_ctx *, float * logits);                         // of c->res
void q4o_batch_logits(q4o_ctx *, int t, float * logits);          // of token t of the last chunk of the last prefill
struct far_health { q4o_stats st; int32_t n_past, mem_mib, low_mib, n_slots[3]; };  // the answer to M_HEALTH
int q4o_work(q4o_ctx *, int port, const char * prefixes, int prefix_gib, const char * hot, const char * miss_trace = nullptr);
// Appends what c->counted holds to the file and starts it again: int32 first and last layer, slots of the three classes; int64 layer-steps;
// double ms waited for the drive; uint32 uses and misses of every expert of every layer (N_LAYER * N_EXPERT each)
bool miss_trace_write(q4o_ctx *, const char * path);  // the worker's side, until it is killed
bool ple_embedding(const q4o_file &, const int32_t * hist, int n, float out[N_EMBD]);  // host: 16 rows of the PLE table

// The MTP layer (mtp.cpp). h: the last residual of a position as halves, 4 x 2048 each, host.
struct mtp_ctx {
    q4o_file f;
    mtp_w w;
    uint8_t * kv;                 // rows of the last MTP_WINDOW positions, position p in p % MTP_WINDOW
    int32_t * cells, * ids;
    float * res, * logits;
    int from = 0, to = 0;         // the positions with rows, at most the last MTP_WINDOW of them count
    // host, pinned
    float * h_emb = nullptr, * h_logits = nullptr;
    uint16_t * h_h = nullptr;
    int * h_pos = nullptr;        // the position, and how many rows there are, less one
    cudaGraphExec_t graph = nullptr;
    ~mtp_ctx();
};
constexpr int MTP_GROUP = 32;     // positions per launch
void q4o_meet(q4o_ctx *, far_board *);         // sets c->far, whose hello has been read
size_t mtp_place(mtp_ctx &, uint8_t * base);   // device memory, returns the bytes
void mtp_ready(q4o_ctx *, bool graphs);        // after the weights are bound
void mtp_rows(q4o_ctx *, int from, int to);    // the positions whose rows are in mtp->kv
// Positions from + 1 .. from + n, whose tokens are in c->hist, get their rows. h: of positions from .. from + n - 1
bool mtp_past(q4o_ctx *, int from, int n, const uint16_t * h);
// The token at position pos is known, h is of pos - 1: guesses the one at pos + 1, picked as `how` will pick it. -1 + err
int32_t mtp_guess(q4o_ctx *, int pos, int32_t token, const uint16_t * h, sample_cfg how);
void batch_hc_mix(q4o_ctx *, const hc_w &, const float * res, float * mixed, float * inject, int n);  // prefill.cpp
void batch_gemm(q4o_ctx *, const mat &, const float * x, int stride, int n, float * y);
