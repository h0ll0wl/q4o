#include "forward.h"
#include "experts.h"
#include "ple_hash.h"
#include "quant_ref.h"
#include "watchdog.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

#define CU(x) do { if (const cudaError_t e_ = (x); e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(1); } } while (0)
constexpr int HC = N_HC * N_EMBD;
constexpr int N_PASS = N_USED + 2;  // launches of one layer that take a slot list, at most
using clk = std::chrono::steady_clock;
static void drop_graphs(q4o_ctx *);
static double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

q4o_ctx::~q4o_ctx() {
    if (s) cudaStreamSynchronize(s), cudaStreamDestroy(s);
    if (std::string e; reader.f) reader.drain(e);  // before its buffers go
    drop_graphs(this);
    if (ev_ids) cudaEventDestroy(ev_ids);
    if (ev_guess) cudaEventDestroy(ev_guess);
    if (staging) cudaFreeHost(staging);
    for (cudaEvent_t e : ev_buf) if (e) cudaEventDestroy(e);
    if (h_emb) cudaFreeHost(h_emb);
    if (h_res[0]) cudaFreeHost(h_res[0]);
    if (h_past) cudaFreeHost(h_past);
    if (h_logits) cudaFreeHost(h_logits);
    if (h_ids) cudaFreeHost(h_ids);
    arena_close(a);
}

struct bump {  // hands out one region of the arena
    uint8_t * p, * end;
    template <class T> void take(T *& out, size_t n) {
        out = (T *) p;
        p += (n * sizeof(T) + 255) / 256 * 256;
        if (p > end) { fprintf(stderr, "q4o: an arena region is too small\n"); exit(1); }  // a mistake in plan_arena
    }
};

static void capture_all(q4o_ctx *);

q4o_ctx * q4o_new(const char * pack, const q4o_opts & o, std::string & err) {
    const int n_ctx = o.n_ctx;
    if (n_ctx < 1 || n_ctx > MAX_CTX) { err = "the context must be 1 to " + std::to_string(MAX_CTX) + " tokens"; return nullptr; }
    q4o_ctx * c = new q4o_ctx{};
    const auto fail = [&] { delete c; return (q4o_ctx *) nullptr; };
    dense_layout d;
    if (!q4o_open(pack, c->f, err)) return fail();
    const bool all = o.layers.first == 0 && o.layers.last == N_LAYER - 1;
    const layer_range layers = all ? q4o_layers(c->f) : o.layers;
    const bool part = layers.first > 0 || layers.last < N_LAYER - 1;
    if (!plan_dense(c->f, layers, d, err)) return fail();
    dense_layout dm;  // the MTP layer's, behind the others
    if (o.draft) {
        c->mtp = std::make_unique<mtp_ctx>();
        if (!q4o_open_mtp(o.draft, c->mtp->f, err) || !plan_mtp(c->mtp->f, d.bytes, dm, err)) { err = std::string(o.draft) + ": " + err; return fail(); }
        c->twin = 1;
    }
    const size_t dense_bytes = o.draft ? dm.bytes : d.bytes;
    if (!arena_avail(300, err)) return fail();
    c->layers = layers;
    c->n_ctx = c->reach = n_ctx;
    c->n_ahead = (o.n_ahead >= 0 ? o.n_ahead : all ? 4 : 0);
    c->margin = o.margin;
    CU(cudaStreamCreate(&c->s));
    CU(cudaEventCreateWithFlags(&c->ev_ids, cudaEventDisableTiming));
    CU(cudaEventCreateWithFlags(&c->ev_guess, cudaEventDisableTiming));
    CU(cudaHostAlloc(&c->staging, expert_reader::N_BUF * SLOT_BYTES, 0));
    for (cudaEvent_t & e : c->ev_buf) CU(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    const int chunk = std::min(o.chunk ? o.chunk : part ? PART_CHUNK : MAX_CHUNK, n_ctx);
    const size_t fl = sizeof(float), route = (size_t) chunk * N_USED;
    CU(cudaHostAlloc(&c->h_emb, (HC + N_EMBD + 128 * N_EMBD + 2 * route) * fl, 0));  // one allocation, four uses
    c->h_rows = c->h_emb + HC + N_EMBD;
    if (part) {
        CU(cudaHostAlloc(&c->h_res[0], 2 * (size_t) chunk * HC * fl, 0));
        c->h_res[1] = c->h_res[0] + (size_t) chunk * HC;
    }
    c->h_route = (int32_t *) c->h_rows + 128 * N_EMBD;
    c->h_list = c->h_route + route;
    const size_t batch_bytes = batch_layout(c->b, nullptr, chunk, n_ctx);
    CU(cudaHostAlloc(&c->h_ids, 4096, 0));
    c->h_pos = c->h_ids + 1023;
    c->h_guess = c->h_ids + N_USED;
    c->h_slot = (int32_t (*)[N_USED]) (c->h_guess + N_USED);
    static_assert((N_USED + N_USED + N_PASS * N_USED) * 4 < 4096);
    if (!c->reader.open(c->f, c->staging, err) || !c->tables.open(c->f, err)) return fail();

    size_t slot_bytes = (size_t) o.cache_mib << 20;
    if (!slot_bytes) {
        // a process that has just ended gives its memory back over a second or two
        for (int last = 0, now, i = 0; i < 20 && (now = mem_available_mib()) > last + 8; i++) last = now, usleep(500'000);
        const size_t avail = arena_avail(300, err), rest = plan_arena(dense_bytes, layers, n_ctx, batch_bytes, 0, o.draft).total + ((size_t) o.free_mib << 20);
        slot_bytes = avail > rest ? avail - rest : 0;
    }
    split_slots(slot_bytes, layers, c->n_slots);
    slot_bytes = 0;
    for (int x = 0; x < 3; x++) slot_bytes += (size_t) c->n_slots[x] * EXPERT_REC[x].size;
    for (int il = layers.first; il <= layers.last; il++) {
        if (c->n_slots[xclass_of(il)] < 2 * N_USED) { err = "not enough memory for an expert cache: " + std::to_string(slot_bytes >> 20) + " MiB"; return fail(); }
    }
    c->cache.init(c->n_slots);
    if (!arena_open(c->a, plan_arena(dense_bytes, layers, n_ctx, batch_bytes, slot_bytes, o.draft), 300, err)) return fail();
    if (!load_dense(c->f, d, c->a, err) || !bind_weights(d, c->a.dev, c->w, err)) return fail();
    if (c->mtp && (!load_dense(c->mtp->f, dm, c->a, err) || !bind_mtp(dm, c->a.dev, c->mtp->w, err))) return fail();

    const arena_plan & p = c->a.p;
    uint8_t * at = c->a.dev + p.dense;
    const auto region = [&](size_t bytes) { bump b{at, at + bytes}; at += bytes; return b; };
    bump kv = region(p.kv), ix = region(p.indexer), st = region(p.states), sc = region(p.scratch), bt = region(p.batch), sl = region(p.slots);
    batch_layout(c->b, bt.p, chunk, n_ctx);
    for (int il = layers.first; il <= layers.last; il++) {
        if (is_full_attn(il)) {
            kv.take(c->kv[il], (size_t) n_ctx * KV_ROW);
            ix.take(c->raw[il], QSA_BLOCK * 128), ix.take(c->pooled[il], (size_t) (n_ctx / QSA_BLOCK) * IX_ROW);
        } else {
            for (int i = 0; i <= c->twin; i++) st.take(c->gdn_s[i][il], 32 * 128 * 128), st.take(c->conv[i][il], 3 * 8192);
            if (!c->twin) c->gdn_s[1][il] = c->gdn_s[0][il], c->conv[1][il] = c->conv[0][il];
        }
    }
    if (layers.has(PLE_LAYER)) st.take(c->ple_hist, 9 * HC);
    sc.take(c->xq, HC / 32), sc.take(c->xq_ffn, N_EMBD / 32), sc.take(c->act, N_USED * N_FF / 32);
    sc.take(c->xn, HC), sc.take(c->big, 12288), sc.take(c->low, 512), sc.take(c->gate, HC);
    sc.take(c->t0, HC), sc.take(c->t1, HC), sc.take(c->t2, HC), sc.take(c->o, 4096), sc.take(c->score, std::max(16 * QSA_CELLS, n_ctx / QSA_BLOCK));
    sc.take(c->emb, N_EMBD), sc.take(c->ple_emb, N_EMBD), sc.take(c->res, HC), sc.take(c->mixed, N_EMBD), sc.take(c->inject, N_HC), sc.take(c->out, N_EMBD);
    sc.take(c->logits, N_VOCAB), sc.take(c->weight, N_USED), sc.take(c->cells, QSA_CELLS + 256);
    sc.take(c->guess_x, N_EMBD), sc.take(c->guess_inject, N_HC), sc.take(c->ple_kept, HC);
    if (c->mtp) sc.take(sc.p, mtp_place(*c->mtp, sc.p));
    for (int x = 0; x < 3; x++) c->pool[x] = sl.p, sl.p += (size_t) c->n_slots[x] * EXPERT_REC[x].size;  // exactly p.slots
    q4o_reset(c);
    if (o.graphs) capture_all(c);
    if (c->mtp) mtp_ready(c, o.graphs);
    return c;
}

void q4o_meet(q4o_ctx * c, far_board * far) {
    c->far = far;
    if (!far->guesses() || c->h_past) return;
    CU(cudaHostAlloc(&c->h_past, (size_t) (MTP_WINDOW + 2) * HC * 2, 0));
    c->h_last = c->h_past + (size_t) (MTP_WINDOW + 1) * HC;
}

void q4o_reset(q4o_ctx * c) {
    if (std::string e; !c->reader.drain(e)) fprintf(stderr, "q4o: %s\n", e.c_str());  // a guess: nobody needs it now
    CU(cudaMemsetAsync(c->a.dev + c->a.p.dense + c->a.p.kv + c->a.p.indexer, 0, c->a.p.states, c->s));  // keys and values are read up to n_past only
    CU(cudaStreamSynchronize(c->s));
    c->n_past = 0, c->side = 0, c->last_at = c->last_sent = -1;
    if (c->mtp) c->mtp->from = c->mtp->to = 0;
    c->hist.clear();
    if (c->far && !c->far->reset()) fprintf(stderr, "q4o: %s\n", c->far->err.c_str());  // the next step fails
}

static void quant_gemv(q4o_ctx * c, const mat & m, const float * x, float * y) {
    k_quant_q8_1(x, c->xq, m.n_in, c->s);
    k_gemv_q(m, c->xq, y, c->s);
}

void blk_hc_mix(q4o_ctx * c, int il, int which, const float * res, float * mixed, float * inject) {
    hc_mix(c, which == 2 ? c->w.head : c->w.l[il].hc[which], res, mixed, which == 2 ? nullptr : inject);
}

void hc_mix(q4o_ctx * c, const hc_w & w, const float * res, float * mixed, float * inject) {
    k_stream_norm(res, w.norm, c->xn, c->s);
    quant_gemv(c, w.down, c->xn, c->low);
    k_hc_low(c->low, inject ? N_HC : 0, inject, c->s);
    quant_gemv(c, w.up, c->low, c->gate);
    k_hc_mix(c->xn, c->gate, mixed, c->s);
}

void blk_ple(q4o_ctx * c, const float * emb, const float * res, float * res_out) {
    const ple_w & w = c->w.ple;
    float * kn = c->t0, * qn = c->t1, * gated = c->t2;
    k_gemv_f(w.key, emb, c->gate, c->s);
    k_stream_norm(c->gate, w.norm_key, kn, c->s);
    k_stream_norm(res, w.norm_query, qn, c->s);
    k_gemv_f(w.value, emb, c->gate, c->s);
    k_ple_gate(kn, qn, c->gate, gated, c->s);
    k_stream_norm(gated, w.norm_conv, c->xn, c->s);
    k_ple_conv(c->xn, c->ple_hist, c->h_pos, w.conv, gated, res, res_out, c->s);
}

void blk_gdn(q4o_ctx * c, int il, const float * x, float * out) {
    const gdn_w & w = c->w.l[il].gdn;
    k_quant_q8_1(x, c->xq, N_EMBD, c->s);
    k_gemv_q(w.qkvz, c->xq, c->big, c->s);
    k_gemv_q(w.ba, c->xq, c->low, c->s);
    const int from = c->side, to = c->side ^ c->twin;
    k_gdn_conv(c->big, c->conv[from][il], c->conv[to][il], w.conv, c->t0, c->s);
    k_gdn_delta(c->t0, c->low, w.dt, w.a, c->gdn_s[from][il], c->gdn_s[to][il], c->o, c->s);
    k_gdn_gate(c->o, w.norm, c->big + 8192, c->t1, c->s);
    quant_gemv(c, w.out, c->t1, out);
}

void blk_attn(q4o_ctx * c, int il, const float * x, float * out) {
    const attn_w & w = c->w.l[il].attn;
    const span pos{c->h_pos};
    float * qg = c->big, * q = c->t0, * k = c->t1, * v = c->t2;
    k_quant_q8_1(x, c->xq, N_EMBD, c->s);
    k_gemv_q(w.q, c->xq, qg, c->s);
    k_gemv_q(w.k, c->xq, c->low, c->s);
    k_norm_rope(c->low, 256, w.k_norm, 256, 2, pos, false, k, c->s);
    k_gemv_q(w.v, c->xq, v, c->s);
    k_kv_store(k, v, c->kv[il], pos, c->s);

    k_gemv_f(w.ix_k, x, c->low, c->s);
    k_index_pool(c->low, c->raw[il], pos, c->gate, c->s);
    k_norm_rope(c->gate, 128, w.ix_k_norm, 128, 1, pos, true, c->pooled[il], c->s);
    if (c->reach / QSA_BLOCK > QSA_TOP) {
        k_gemv_f(w.ix_q, x, c->gate, c->s);
        k_norm_rope(c->gate, 128, w.ix_q_norm, 128, 4, pos, false, c->t1, c->s);
    }
    k_qsa_select(c->t1, c->pooled[il], pos, c->reach, c->score, c->cells, c->s);
    k_norm_rope(qg, 512, w.q_norm, 256, 16, pos, false, q, c->s);
    k_attention(q, c->kv[il], c->cells, pos, qg + 256, c->score, c->o, c->s);
    quant_gemv(c, w.out, c->o, out);
}

static bool experts_up(q4o_ctx * c, int il) {  // gate and up of the 8 experts in c->h_ids; leaves their slots in h_slot[0]
    const int xc = xclass_of(il);
    const size_t size = EXPERT_REC[xc].size;
    const int32_t * ids = c->h_ids;
    int32_t * slot = c->h_slot[0];
    expert_reader & r = c->reader;
    r.release();  // whatever the GPU copied before this layer's router is done
    for (int k = 0; k < N_USED; k++) if (ids[k] < 0 || ids[k] >= N_EXPERT) { c->err = "the router gave no expert, layer " + std::to_string(il); return false; }  // NaN
    r.forget(il, ids, N_USED);
    int todo = c->cache.use(il, ids, slot), from[N_USED], pass = 1;  // todo: the misses the GPU has not got yet
    c->st.used += N_USED, c->st.missed += __builtin_popcount(todo);
    if (c->counted) for (int k = 0; k < N_USED; k++) c->counted->uses[il * N_EXPERT + ids[k]]++, c->counted->misses[il * N_EXPERT + ids[k]] += todo >> k & 1;
    for (int k = 0; k < N_USED; k++) {
        if (!(todo >> k & 1)) continue;
        from[k] = r.find(il * N_EXPERT + ids[k]);
        if (from[k] >= 0) c->st.ahead_hit++;
        else if ((from[k] = r.start(il * N_EXPERT + ids[k])) < 0) {
            c->err = "no free read buffer:";
            for (const auto & b : r.b) c->err += " " + std::to_string(b.key / N_EXPERT) + "." + std::to_string(b.key % N_EXPERT) + "/" + std::to_string(b.st) + (b.stale ? "s" : "");
            return false;
        }
    }
    r.submit();

    const auto launch = [&](int go) {  // the hits, or misses that are in memory
        int32_t * list = c->h_slot[pass++];
        for (int k = 0; k < N_USED; k++) {
            list[k] = go >> k & 1 ? slot[k] : -1;
            if (!((go & todo) >> k & 1)) continue;
            CU(cudaMemcpyAsync(c->pool[xc] + slot[k] * size, r.mem[from[k]], size, cudaMemcpyHostToDevice, c->s));
            r.b[from[k]].st = r.HELD;
        }
        todo &= ~go;
        k_expert_gate_up(xc, c->xq_ffn, c->pool[xc], list, c->act, c->s);
    };
    const auto landed = [&] {
        while (r.ready()) if (r.wait(c->err) == -2) return -1;
        int go = 0;
        for (int k = 0; k < N_USED; k++) if (todo >> k & 1 && r.b[from[k]].st == r.LANDED) go |= 1 << k;
        return go;
    };
    int go = landed();
    if (go < 0) return false;
    if (go |= 255 & ~todo; go) launch(go);

    if (c->n_ahead && il < c->layers.last) {
        const auto t = clk::now();
        CU(cudaEventSynchronize(c->ev_guess));
        c->st.sync_ms += ms_since(t);
        for (int i = 0, n = 0; i < N_USED && n < c->n_ahead; i++) {
            const int key = (il + 1) * N_EXPERT + c->h_guess[i];
            if (c->h_guess[i] < 0 || c->cache.slot_of[key] >= 0) continue;
            if (r.find(key) >= 0 || r.start(key) < 0) break;
            n++, c->st.ahead++;
        }
        r.submit();
    }
    while (todo) {
        if ((go = landed()) < 0) return false;
        if (go) { launch(go); continue; }
        const auto t = clk::now();
        if (r.wait(c->err) == -2) return false;
        c->st.wait_ms += ms_since(t);
    }
    return true;
}

// A layer in three parts, cut where the host must act: up to the routed ids; what runs while the experts are read; from the last read on.
static void part_route(q4o_ctx * c, int il, const float * x) {
    const moe_w & w = c->w.l[il].moe;
    k_quant_q8_1(x, c->xq_ffn, N_EMBD, c->s);
    k_gemv_f(w.router, x, c->gate, c->s);
    k_router_top8(c->gate, c->h_ids, c->weight, c->s);
}

static void part_beside(q4o_ctx * c, int il, const float * x) {
    const moe_w & w = c->w.l[il].moe;
    if (c->n_ahead && il < c->layers.last) {  // the next router on this layer's residual, which lacks this layer's experts and the next attention
        blk_hc_mix(c, il + 1, 1, c->res, c->guess_x, c->guess_inject);
        k_gemv_f(c->w.l[il + 1].moe.router, c->guess_x, c->gate, c->s);
        k_top_ids(c->gate, c->margin, c->h_guess, c->s);
    }
    k_gemv_q(w.gate, c->xq_ffn, c->t0, c->s);  // the shared expert
    k_gemv_q(w.up, c->xq_ffn, c->t1, c->s);
    k_glu(c->t0, c->t1, c->t2, c->s);
    quant_gemv(c, w.down, c->t2, c->t0);
    k_gemv_f(w.shexp_gate, x, c->t1, c->s);
}

static void part_sum(q4o_ctx * c, int il, float * out) {
    // One sum over all 8, in their order: the same bits whatever was cached and whichever read came first
    const int xc = xclass_of(il);
    k_expert_down_sum(xc, c->act, c->pool[xc], c->h_slot[0], c->weight, out, false, c->s);
    k_add_gated(out, c->t0, c->t1, c->s);
}

static void mixer(q4o_ctx * c, int il) {  // a layer up to its experts' input
    if (il == PLE_LAYER) blk_ple(c, c->ple_emb, c->res, c->res);
    blk_hc_mix(c, il, 0, c->res, c->mixed, c->inject);
    if (is_full_attn(il)) blk_attn(c, il, c->mixed, c->out);
    else blk_gdn(c, il, c->mixed, c->out);
    k_hc_combine(c->res, c->out, c->inject, c->res, c->s);
    blk_hc_mix(c, il, 1, c->res, c->mixed, c->inject);
}

static void output_head(q4o_ctx * c) {
    blk_hc_mix(c, 0, 2, c->res, c->mixed, nullptr);
    quant_gemv(c, c->w.output, c->mixed, c->logits);
}

// The host's side of a layer, between the launch of its router and its sum.
static bool moe_reads(q4o_ctx * c, int il) {
    const auto t = clk::now();
    CU(cudaEventSynchronize(c->ev_ids));
    c->st.sync_ms += ms_since(t);
    const double waited = c->st.wait_ms;
    const auto t1 = clk::now();
    const bool ok = experts_up(c, il);
    c->st.book_ms += ms_since(t1) - (c->st.wait_ms - waited);
    if (c->counted) c->counted->steps++, c->counted->wait_ms += c->st.wait_ms - waited;
    if (!ok) c->cache.init(c->n_slots);  // some slots were given away but not filled
    c->st.bytes = c->reader.bytes, c->st.busy_ms = c->reader.busy_ms;
    return ok;
}

bool blk_moe(q4o_ctx * c, int il, const float * x, float * out, int32_t ids_out[N_USED]) {
    part_route(c, il, x);
    CU(cudaEventRecord(c->ev_ids, c->s));
    part_beside(c, il, x);
    CU(cudaEventRecord(c->ev_guess, c->s));
    if (!moe_reads(c, il)) return false;
    std::copy_n(c->h_ids, N_USED, ids_out);
    part_sum(c, il, out);
    return true;
}

template <class F> static cudaGraphExec_t capture(q4o_ctx * c, F && launches) {
    cudaGraph_t g;
    cudaGraphExec_t x;
    CU(cudaStreamBeginCapture(c->s, cudaStreamCaptureModeThreadLocal));
    launches();
    CU(cudaStreamEndCapture(c->s, &g));
    CU(cudaGraphInstantiate(&x, g, 0));
    CU(cudaGraphDestroy(g));
    return x;
}

static void drop_graphs(q4o_ctx * c) {
    for (auto & side : c->link) for (cudaGraphExec_t & g : side) if (g) cudaGraphExecDestroy(g), g = nullptr;
    for (cudaGraphExec_t & g : c->beside) if (g) cudaGraphExecDestroy(g), g = nullptr;
    if (c->head) cudaGraphExecDestroy(c->head), c->head = nullptr;
}

// The launches that look for blocks of positions have a fixed size in a graph. One for 131072 positions would start thousands of empty
// blocks per layer at a short context, so the graphs are made again whenever the context outgrows them, or is much shorter.
static void set_reach(q4o_ctx * c) {
    int want = QSA_TOP * QSA_BLOCK;
    while (want <= c->n_past) want *= 2;
    want = std::min(want, c->n_ctx);
    if (want == c->reach) return;
    c->reach = want;
    if (!c->link[0][c->layers.first]) return;
    drop_graphs(c);
    capture_all(c);
}

static void capture_all(q4o_ctx * c) {
    const layer_range r = c->layers;
    for (int il = r.first; il <= r.last + 1; il++) {
        const int now = c->side;
        for (c->side = 0; c->side <= c->twin; c->side++) c->link[c->side][il] = capture(c, [&] {
            if (il > r.first) part_sum(c, il - 1, c->out), k_hc_combine(c->res, c->out, c->inject, c->res, c->s);
            if (il <= r.last) mixer(c, il), part_route(c, il, c->mixed);
        });
        c->side = now;
        if (il <= r.last) c->beside[il] = capture(c, [&] { part_beside(c, il, c->mixed); });
    }
    if (r.has(N_LAYER - 1)) c->head = capture(c, [&] { output_head(c); });
}

std::string stats_line(const q4o_stats & a, const q4o_stats & b, double seconds) {
    const double n = std::max<double>(1, (double) (b.tokens - a.tokens)), used = std::max<double>(1, (double) (b.used - a.used)), ahead = std::max<double>(1, (double) (b.ahead - a.ahead));
    char s[512];
    snprintf(s, sizeof s, "%.0f tokens, %.2f tok/s: %.1f ms each, %.1f waiting for the drive, %.1f for the GPU, %.1f for the last layer and the logits | %.1f MB read at %.2f GB/s | hits %.1f%% | guesses %.1f, right %.0f%%",
             n, n / seconds, 1000 * seconds / n, (b.wait_ms - a.wait_ms) / n, (b.sync_ms - a.sync_ms) / n, (b.head_ms - a.head_ms) / n, (b.bytes - a.bytes) / n / 1e6, (b.bytes - a.bytes) / std::max(1e-9, b.busy_ms - a.busy_ms) / 1e6,
             100 - 100 * (double) (b.missed - a.missed) / used, ahead / n, 100 * (double) (b.ahead_hit - a.ahead_hit) / ahead);
    if (b.guessed > a.guessed) snprintf(s + strlen(s), sizeof s - strlen(s), " | next tokens guessed right %.1f%%", 100.0 * (double) (b.guessed_right - a.guessed_right) / (double) (b.guessed - a.guessed));
    if (b.draft_ms > a.draft_ms) snprintf(s + strlen(s), sizeof s - strlen(s), ", %.1f ms each", (b.draft_ms - a.draft_ms) / std::max<double>(1, (double) (b.guessed - a.guessed)));
    if (b.far_ms > a.far_ms) snprintf(s + strlen(s), sizeof s - strlen(s), " | %.1f ms for the other board", (b.far_ms - a.far_ms) / n);
    snprintf(s + strlen(s), sizeof s - strlen(s), " | host %.1f between layers, %.1f outside the step", (b.book_ms - a.book_ms) / n, (b.out_ms - a.out_ms) / n);
    return s;
}

bool ple_embedding(const q4o_file & f, const int32_t * hist, int n, float out[N_EMBD]) {
    uint32_t rows[16];
    ple_rows(f.ple, hist, n, rows);
    for (int h = 0; h < 16; h++) if (!q4o_ple_row(f, rows[h], out + h * 128)) return false;
    return true;
}

// Keys, values and index keys of the position are written again by the next token there; nothing reads them before.
void q4o_undo(q4o_ctx * c) {
    const bool whole = (int) c->hist.size() == c->n_past;  // else the token was given up on the way
    c->hist.pop_back();
    if (whole) c->n_past--, c->side ^= c->twin;
    c->rows.resize(std::min(c->rows.size(), (size_t) c->n_past));
    if (c->layers.has(PLE_LAYER)) CU(cudaMemcpyAsync(c->ple_hist + c->n_past % 9 * HC, c->ple_kept, HC * sizeof(float), cudaMemcpyDeviceToDevice, c->s));
}

static bool send_last(q4o_ctx * c) {  // h_last is complete
    last_residual r;
    r.how = next_pick(c->how);
    memcpy(r.h, c->h_last, sizeof r.h);
    if (!c->far->tell(M_LAST, c->last_at, &r, sizeof r)) { c->err = c->far->err; return false; }
    c->last_sent = c->last_at;
    return true;
}

void q4o_head(q4o_ctx * c, float * logits) {
    CU(cudaStreamSynchronize(c->s));
    const auto t = clk::now();
    if (c->head) CU(cudaGraphLaunch(c->head, c->s));
    else output_head(c);
    if (c->h_past && c->last_at >= 0 && c->last_sent != c->last_at) send_last(c);  // if it fails the next step does too
    if (!c->h_logits) CU(cudaHostAlloc(&c->h_logits, N_VOCAB * sizeof(float), 0));
    CU(cudaMemcpyAsync(c->h_logits, c->logits, N_VOCAB * sizeof(float), cudaMemcpyDeviceToHost, c->s));
    CU(cudaStreamSynchronize(c->s));
    std::copy_n(c->h_logits, N_VOCAB, logits);
    c->st.head_ms += ms_since(t);
}

bool q4o_step(q4o_ctx * c, int32_t token, float * logits, const float * res_in, float * res_out) {
    const layer_range r = c->layers;
    const bool ask = c->far && !res_in;
    if (ask) res_in = c->h_emb;
    if (c->n_past >= c->n_ctx) { c->err = "the context of " + std::to_string(c->n_ctx) + " tokens is full"; return false; }
    if ((res_in != nullptr) == r.has(0)) { c->err = r.has(0) ? "layer 0 takes no residual" : "a range after layer 0 needs a residual"; return false; }
    if (logits && !r.has(N_LAYER - 1)) { c->err = "logits need layer 39"; return false; }
    if (token < 0 || token >= N_VOCAB) { c->err = "no token " + std::to_string(token); return false; }
    const bool guessed = ask && c->h_past;
    if (guessed && c->last_at != c->n_past - 1) { c->err = "the last residual is of position " + std::to_string(c->last_at); return false; }
    if (ask && !guessed && !c->far->ask(M_STEP, c->n_past, &token, 4)) { c->err = c->far->err; return false; }
    CU(cudaStreamSynchronize(c->s));  // h_emb may still be on its way
    c->hist.push_back(token);
    c->rows.resize(std::min(c->rows.size(), (size_t) c->n_past));
    set_reach(c);
    *c->h_pos = c->n_past;
    uint8_t raw[ROW_BYTES];
    if (ask) {
        const auto t = clk::now();
        if (guessed) {
            const step_ask a{token, 0, c->how};
            int right;
            if (c->last_sent != c->last_at && !send_last(c)) return false;
            if (!c->far->step(c->n_past, a, c->h_emb, &right)) { c->err = c->far->err; return false; }
            c->st.guessed += right >= 0, c->st.guessed_right += right == 1;
        } else if (!c->far->answer(M_RESIDUAL, c->h_emb, HC * sizeof(float))) { c->err = c->far->err; return false; }
        c->st.far_ms += ms_since(t);
    } else if (res_in) {
        std::copy_n(res_in, HC, c->h_emb);
    } else {
        if (!c->tables.embeddings(&token, 1, raw)) { c->err = "cannot read the embedding of token " + std::to_string(token); return false; }
        for (int s = 0; s < N_HC; s++) q_dequant_row(Q_IQ4_NL, raw, c->h_emb + s * N_EMBD, N_EMBD);
    }
    CU(cudaMemcpyAsync(c->res, c->h_emb, HC * sizeof(float), cudaMemcpyHostToDevice, c->s));
    if (r.has(PLE_LAYER)) {
        if (!c->tables.ple(c->hist.data(), (int) c->hist.size(), 1, raw)) { c->err = "cannot read the PLE table"; return false; }
        q_dequant_row(Q_IQ4_NL, raw, c->h_emb + HC, N_EMBD);
        if (c->twin) CU(cudaMemcpyAsync(c->ple_kept, c->ple_hist + c->n_past % 9 * HC, HC * sizeof(float), cudaMemcpyDeviceToDevice, c->s));
        CU(cudaMemcpyAsync(c->ple_emb, c->h_emb + HC, N_EMBD * sizeof(float), cudaMemcpyHostToDevice, c->s));
    }

    cudaGraphExec_t * const link = c->link[c->side];
    const auto given_up = [&](int il) { return il > r.first && c->on_layer_start && !c->on_layer_start(); };
    if (link[r.first] && !c->on_layer) {
        CU(cudaGraphLaunch(link[r.first], c->s));
        for (int il = r.first; il <= r.last; il++) {
            if (given_up(il)) { c->err.clear(); return false; }
            CU(cudaEventRecord(c->ev_ids, c->s));
            CU(cudaGraphLaunch(c->beside[il], c->s));
            CU(cudaEventRecord(c->ev_guess, c->s));
            if (!moe_reads(c, il)) return false;
            CU(cudaGraphLaunch(link[il + 1], c->s));
        }
    } else {
        for (int il = r.first; il <= r.last; il++) {
            int32_t ids[N_USED];
            if (given_up(il)) { c->err.clear(); return false; }
            mixer(c, il);
            if (!blk_moe(c, il, c->mixed, c->out, ids)) return false;
            k_hc_combine(c->res, c->out, c->inject, c->res, c->s);
            if (c->on_layer) c->on_layer(il, c->res);
        }
    }
    if (c->h_past) k_halves(c->res, c->h_last, HC, c->s), c->last_at = c->n_past;  // there after the next sync, which the next step begins with
    if (res_out) {
        CU(cudaMemcpyAsync(res_out, c->res, HC * sizeof(float), cudaMemcpyDeviceToHost, c->s));
        const auto t = clk::now();
        CU(cudaStreamSynchronize(c->s));
        c->st.head_ms += ms_since(t);
    }
    if (logits) q4o_head(c, logits);
    c->rows.push_back(token);
    c->side ^= c->twin;
    c->n_past++;
    c->st.tokens++;
    return true;
}

bool miss_trace_write(q4o_ctx * c, const char * path) {
    if (!c->counted) return true;
    q4o_ctx::miss_count & m = *c->counted;
    FILE * f = fopen(path, "ab");
    const int32_t head[5] = {c->layers.first, c->layers.last, c->n_slots[0], c->n_slots[1], c->n_slots[2]};
    bool ok = f && fwrite(head, sizeof head, 1, f) == 1 && fwrite(&m.steps, 8, 1, f) == 1 && fwrite(&m.wait_ms, 8, 1, f) == 1;
    ok = ok && fwrite(m.uses.data(), 4, m.uses.size(), f) == m.uses.size() && fwrite(m.misses.data(), 4, m.misses.size(), f) == m.misses.size();
    if (f && fclose(f)) ok = false;
    m = {std::vector<uint32_t>(N_LAYER * N_EXPERT), std::vector<uint32_t>(N_LAYER * N_EXPERT), 0, 0};
    return ok;
}
