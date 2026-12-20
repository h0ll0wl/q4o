// q4o-check PACK MODE [TOKENS [-n N]]
//   blocks  the CPU reference runs the model; every GPU block gets the reference's input and must give its output
//   qsa     one full attention layer far past 2048 positions, on token embeddings as input
//   long    one full attention layer filled with N (131072) positions by the batch path: at some of them keys, values, the selected blocks and
//           the output against the reference, which starts from the GPU's rows; and the last 64 tokens as a batch against one by one
//   chain   the GPU runs the whole model from tokens alone, compared with the reference after every layer. A report, not a gate:
//           small differences build up over 40 layers, so it says where the drift starts. Fails only on values that are not finite
//   split   layers 0-K and K+1-39 in two contexts, the residual handed over in host memory: bit for bit the whole model
//   time    GPU microseconds of every kind of block, each launched 50 times in a row at position 3000
//   few     the worker's layers with 1 to 4 tokens at a time after the prompt but 240 tokens, in a context of N: milliseconds, all experts in memory.
//           The residuals must not depend on how many go together
//   prefill the tokens as one batch against one by one: the residual after every layer, the state and the last logits. A report: rounding
//           builds up as in chain, so look at the first layers; fails on values that are not finite or another top token
//   state   saves the state after the prompt but 4 tokens, spoils it, loads it: the last logits must be the same bits
//   undo    (with -d) N tokens, before each a wrong one that is taken back, whole or given up on the way: the logits must be the same bits
//   mtp     (with -d) the MTP layer against the reference after 200 tokens; then how often it guesses the next token but one right, for N
//           tokens after the prompt, greedy and as the server samples, with different numbers of earlier positions in its window
//   kld     TOKENS = a file of llama-perplexity --kl-divergence-base: KLD and top-1 against the fork.
//   kld-prefill  the same through the batch path
//   kld-save     writes this pack's logits over the same tokens in the same format: a reference for kld
#include "experts.h"
#include "directio.h"
#include "forward.h"
#include "state.h"
#include <filesystem>
#include "logits.h"
#include "quant_ref.h"
#include "ref.h"
#include "watchdog.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <tuple>

#define CU(x) do { if (const cudaError_t e_ = (x); e_ != cudaSuccess) { printf("%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(1); } } while (0)
constexpr int HC = N_HC * N_EMBD;
constexpr double TOL = 1e-3;
constexpr int CACHE_MIB = 512;  // small: the reference needs memory too, and slots must change hands
using vec = std::vector<float>;

static void fail(const std::string & why) { printf("q4o-check: %s\nCHECK FAILED\n", why.c_str()); exit(1); }

static double rel(const float * a, const float * ref, size_t n) {
    double d = 0, r = 0;
    for (size_t i = 0; i < n; i++) d += ((double) a[i] - ref[i]) * ((double) a[i] - ref[i]), r += (double) ref[i] * ref[i];
    if (d == 0) return 0;
    return std::isfinite(d / r) ? std::sqrt(d / r) : INFINITY;
}
static vec host(q4o_ctx * c, const float * dev, size_t n) {
    vec v(n);
    CU(cudaStreamSynchronize(c->s));
    CU(cudaMemcpy(v.data(), dev, n * 4, cudaMemcpyDeviceToHost));
    return v;
}
static void put(q4o_ctx * c, float * dev, const vec & v) {
    CU(cudaStreamSynchronize(c->s));
    CU(cudaMemcpy(dev, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
}

struct results {
    std::map<std::pair<std::string, int>, std::vector<double>> r;
    void add(const char * block, int il, double v) { r[{block, il}].push_back(v); }
    bool report(bool judge = true) {  // not judged: only infinite errors are failures
        bool ok = !r.empty();
        for (auto & [k, v] : r) {
            std::sort(v.begin(), v.end());
            const double p95 = v[(size_t) (0.95 * (double) (v.size() - 1) + 0.5)];
            const bool good = judge ? p95 <= TOL : std::isfinite(v.back());
            ok &= good;
            printf("%-8s %2d  p50 %.2e  p95 %.2e  max %.2e  %s\n", k.first.c_str(), k.second, v[v.size() / 2], p95, v.back(), !good ? "FAIL" : judge ? "OK" : p95 <= TOL ? "" : "drift");
        }
        return ok;
    }
};

struct reference {  // the CPU side: its own copy of the dense weights, read past the page cache
    const q4o_file & f;
    uint8_t * dense, * rec;
    model_w w;
    ref_state st;
    explicit reference(const q4o_file & file) : f(file) {
        dense_layout d;
        std::string err;
        if (!plan_dense(f, {}, d, err)) fail(err);
        dense = (uint8_t *) dio_alloc(align_up(d.bytes, DIO_ALIGN));
        rec = (uint8_t *) dio_alloc(N_USED * SLOT_BYTES);
        for (const auto & [t, to] : d.at) if (!dio_read_range(f.dense_fd, dense + to, t->bytes, f.dense_off + t->off)) fail(std::string("cannot read ") + t->name);
        if (!bind_weights(d, dense, w, err)) fail(err);
    }
    void route(int il, const vec & x, int32_t ids[N_USED], float weight[N_USED]) {
        float lg[N_EXPERT];
        ref_matvec(w.l[il].moe.router, x.data(), lg);
        ref_router(lg, ids, weight);
    }
    void moe(int il, const vec & x, const int32_t ids[N_USED], const float weight[N_USED], vec & out) {
        std::string err;
        if (!experts_load(f, il, ids, rec, err)) fail(err);
        const uint8_t * p[N_USED];
        for (int k = 0; k < N_USED; k++) p[k] = rec + (size_t) k * EXPERT_REC[xclass_of(il)].size;
        ref_moe(w.l[il].moe, xclass_of(il), p, weight, x.data(), out.data());
    }
};

// Runs the tokens through the reference. With blocks, each GPU block is compared on the way; else only layers() is called, with
// the residual after each layer and its routed experts, at last with the logits.
template <class F> static void run_reference(q4o_ctx * c, reference & r, const std::vector<int32_t> & tok, bool blocks, results & res, int & same_set, int & sets, F && layers) {
    vec emb(N_EMBD), ple(N_EMBD), x(HC), x2(HC), mixed(N_EMBD), inj(N_HC), out(N_EMBD), lg(N_VOCAB);
    for (int pos = 0; pos < (int) tok.size(); pos++) {
        if (!q4o_embd_row(c->f, tok[pos], emb.data()) || !ple_embedding(c->f, tok.data(), pos + 1, ple.data())) fail("cannot read the embeddings");
        for (int s = 0; s < N_HC; s++) std::copy(emb.begin(), emb.end(), x.begin() + s * N_EMBD);
        if (blocks) { CU(cudaStreamSynchronize(c->s)); *c->h_pos = pos; }
        for (int il = 0; il < N_LAYER; il++) {
            const layer_w & w = r.w.l[il];
            int32_t ids[N_USED];
            if (il == PLE_LAYER) {
                ref_ple(r.w.ple, r.st, ple.data(), x.data(), x2.data());
                if (blocks) {
                    put(c, c->ple_emb, ple), put(c, c->res, x);
                    blk_ple(c, c->ple_emb, c->res, c->res);
                    vec got = host(c, c->res, HC), want = x2;   // what the block adds, or the residual would hide an error
                    for (int i = 0; i < HC; i++) got[i] -= x[i], want[i] -= x[i];
                    res.add("ple", il, rel(got.data(), want.data(), HC));
                }
                x = x2;
            }
            for (int half = 0; half < 2; half++) {
                ref_hc_mix(w.hc[half], x.data(), mixed.data(), inj.data());
                if (blocks) {
                    put(c, c->res, x);
                    blk_hc_mix(c, il, half, c->res, c->mixed, c->inject);
                    res.add("hc", il, std::max(rel(host(c, c->mixed, N_EMBD).data(), mixed.data(), N_EMBD), rel(host(c, c->inject, N_HC).data(), inj.data(), N_HC)));
                    put(c, c->mixed, mixed);
                }
                if (half == 0 && is_full_attn(il)) {
                    vec before;
                    ref_attn(w.attn, r.st, il, pos, mixed.data(), out.data(), nullptr, &before);
                    if (blocks) {
                        // In two parts. The output matrix takes 8-bit inputs: one value on the edge of rounding makes 1e-3 of a difference of 1e-7
                        blk_attn(c, il, c->mixed, c->out);
                        const vec got = host(c, c->o, before.size());
                        vec want(N_EMBD);
                        ref_matvec(w.attn.out, got.data(), want.data());
                        res.add("attn", il, rel(got.data(), before.data(), got.size()));
                        res.add("attn-out", il, rel(host(c, c->out, N_EMBD).data(), want.data(), N_EMBD));
                    }
                } else if (half == 0) {
                    ref_gdn(w.gdn, r.st, il, mixed.data(), out.data());
                    if (blocks) blk_gdn(c, il, c->mixed, c->out), res.add("gdn", il, rel(host(c, c->out, N_EMBD).data(), out.data(), N_EMBD));
                } else {
                    int32_t got[N_USED];
                    float weight[N_USED];
                    r.route(il, mixed, ids, weight);
                    r.moe(il, mixed, ids, weight, out);
                    std::sort(ids, ids + N_USED);
                    if (blocks) {
                        if (!blk_moe(c, il, c->mixed, c->out, got)) fail(c->err);
                        std::sort(got, got + N_USED);
                        const bool same = std::equal(got, got + N_USED, ids);
                        sets++, same_set += same;
                        if (same) res.add("moe", il, rel(host(c, c->out, N_EMBD).data(), out.data(), N_EMBD));
                    }
                }
                ref_hc_combine(x.data(), out.data(), inj.data(), x2.data());
                if (blocks) {
                    put(c, c->out, out), put(c, c->inject, inj);
                    k_hc_combine(c->res, c->out, c->inject, c->res, c->s);
                    res.add("combine", il, rel(host(c, c->res, HC).data(), x2.data(), HC));
                }
                x = x2;
            }
            layers(pos, il, x, ids);
        }
        ref_hc_mix(r.w.head, x.data(), mixed.data(), nullptr);
        ref_matvec(r.w.output, mixed.data(), lg.data());
        if (blocks) {
            put(c, c->res, x);
            blk_hc_mix(c, 0, 2, c->res, c->mixed, nullptr);
            res.add("hc-head", 0, rel(host(c, c->mixed, N_EMBD).data(), mixed.data(), N_EMBD));
            put(c, c->mixed, mixed);
            k_quant_q8_1(c->mixed, c->xq, N_EMBD, c->s);
            k_gemv_q(c->w.output, c->xq, c->logits, c->s);
            res.add("output", 0, rel(host(c, c->logits, N_VOCAB).data(), lg.data(), N_VOCAB));
        }
        layers(pos, N_LAYER, lg, nullptr);
        printf("\rposition %d", pos), fflush(stdout);
    }
    printf("\n");
}

static void kv_rows(q4o_ctx * c, const uint8_t * rows, size_t n, vec & k, vec & v) {  // as floats
    const vec raw = host(c, (const float *) rows, n * KV_ROW / 4);
    k.resize(n * 512), v.resize(n * 512);
    for (size_t p = 0; p < n; p++) {
        const int8_t * q = (const int8_t *) raw.data() + p * KV_ROW;
        const _Float16 * d = (const _Float16 *) (q + 1024);
        for (int i = 0; i < 512; i++) k[p * 512 + i] = (float) d[i / 32] * q[i], v[p * 512 + i] = (float) d[16 + i / 32] * q[512 + i];
    }
}

static vec ix_rows(q4o_ctx * c, const uint8_t * rows, size_t n) {
    const vec raw = host(c, (const float *) rows, n * IX_ROW / 4);
    vec k(n * 128);
    for (size_t b = 0; b < n; b++) {
        const int8_t * q = (const int8_t *) raw.data() + b * IX_ROW;
        for (int i = 0; i < 128; i++) k[b * 128 + i] = (float) ((const _Float16 *) (q + 128))[i / 32] * q[i];
    }
    return k;
}

static void compare_state(q4o_ctx * c, const reference & r, results & res) {  // what the next token would start from
    for (int il = 0; il < N_LAYER; il++) {
        if (is_full_attn(il)) {
            const size_t n = r.st.k[il].size() / 512;
            vec k, v;
            kv_rows(c, c->kv[il], n, k, v);
            res.add("key", il, rel(k.data(), r.st.k[il].data(), k.size())), res.add("value", il, rel(v.data(), r.st.v[il].data(), v.size()));
            if (!r.st.pooled[il].empty()) res.add("pooled", il, rel(ix_rows(c, c->pooled[il], r.st.pooled[il].size() / 128).data(), r.st.pooled[il].data(), r.st.pooled[il].size()));
        } else {
            res.add("state", il, rel(host(c, c->gdn_s[c->side][il], r.st.s[il].size()).data(), r.st.s[il].data(), r.st.s[il].size()));
            res.add("conv", il, rel(host(c, c->conv[c->side][il], 3 * 8192).data(), r.st.conv[il].data(), 3 * 8192));
        }
    }
}

static bool check_qsa(q4o_ctx * c, const std::vector<int32_t> & tok) {
    reference r(c->f);
    results res;
    const int il = 3, n = 2400;
    double overlap = 0;
    int selected = 0;
    vec x(N_EMBD), out(N_EMBD);
    std::vector<int> want;
    for (int pos = 0; pos < n; pos++) {
        // a layer's input has about this size; the mix of two rows keeps positions with the same token apart
        vec y(N_EMBD);
        if (!q4o_embd_row(c->f, tok[pos % tok.size()], x.data()) || !q4o_embd_row(c->f, tok[(pos * 7 + 3) % tok.size()], y.data())) fail("cannot read the embeddings");
        for (int i = 0; i < N_EMBD; i++) x[i] += 0.5f * y[i];
        ref_attn(r.w.l[il].attn, r.st, il, pos, x.data(), out.data(), &want);
        CU(cudaStreamSynchronize(c->s));
        *c->h_pos = pos;
        put(c, c->mixed, x);
        blk_attn(c, il, c->mixed, c->out);
        res.add(pos < QSA_TOP * QSA_BLOCK ? "dense" : "qsa", il, rel(host(c, c->out, N_EMBD).data(), out.data(), N_EMBD));
        if ((pos + 1) / QSA_BLOCK > QSA_TOP) {
            const vec cells = host(c, (const float *) c->cells, QSA_TOP * QSA_BLOCK);
            std::vector<int> got, both;
            for (int b = 0; b < QSA_TOP; b++) { int32_t v; memcpy(&v, &cells[b * QSA_BLOCK], 4); got.push_back(v / QSA_BLOCK); }
            std::sort(got.begin(), got.end()), std::sort(want.begin(), want.end());
            std::set_intersection(got.begin(), got.end(), want.begin(), want.end(), std::back_inserter(both));
            overlap += (double) both.size() / QSA_TOP, selected++;
        }
    }
    const double mean = 100 * overlap / selected;
    printf("selected blocks: %.3f%% the same over %d positions\n", mean, selected);
    return res.report() && mean >= 99;
}

static bool check_long(const char * pack, const std::vector<int32_t> & tok, int n) {
    constexpr int il = 3, TAIL = 64;
    std::string err;
    q4o_opts o{n, {il, il}, 256};
    q4o_ctx * c = q4o_new(pack, o, err);
    if (!c) fail(err);
    dense_layout d;
    model_w w;
    if (!plan_dense(c->f, {il, il}, d, err)) fail(err);
    uint8_t * dense = (uint8_t *) dio_alloc(align_up(d.bytes, DIO_ALIGN));
    for (const auto & [t, to] : d.at) if (!dio_read_range(c->f.dense_fd, dense + to, t->bytes, c->f.dense_off + t->off)) fail(std::string("cannot read ") + t->name);
    if (!bind_weights(d, dense, w, err)) fail(err);
    // inputs of about the size a layer sees, different at every position: a sum of two embeddings that do not repeat together
    const int T = (int) tok.size(), step = T - 1;
    const auto at = [&](int pos) { return std::pair(tok[pos % T], tok[(size_t) pos % step * 7 % step]); };
    const auto inputs = [&](int from, int m, vec & res) {
        std::vector<int32_t> a(m), b(m);
        for (int i = 0; i < m; i++) std::tie(a[i], b[i]) = at(from + i);
        std::vector<uint8_t> ra(m * ROW_BYTES), rb(m * ROW_BYTES);
        if (!c->tables.embeddings(a.data(), m, ra.data()) || !c->tables.embeddings(b.data(), m, rb.data())) fail("cannot read the embeddings");
        res.resize((size_t) m * HC);
#pragma omp parallel for
        for (int i = 0; i < m; i++) {
            float x[N_EMBD], y[N_EMBD];
            q_dequant_row(Q_IQ4_NL, &ra[i * ROW_BYTES], x, N_EMBD), q_dequant_row(Q_IQ4_NL, &rb[i * ROW_BYTES], y, N_EMBD);
            for (int s = 0; s < N_HC; s++) for (int k = 0; k < N_EMBD; k++) res[((size_t) i * N_HC + s) * N_EMBD + k] = x[k] + 0.5f * y[k];
        }
        return a;
    };
    vec res, one(HC), batch((size_t) TAIL * HC);
    for (int pos = 0; pos < n;) {
        const int m = pos < n - TAIL ? std::min(c->b.chunk, n - TAIL - pos) : TAIL;
        const auto ids = inputs(pos, m, res);
        if (!q4o_prefill(c, ids.data(), m, nullptr, res.data(), pos == n - TAIL ? batch.data() : nullptr)) fail(c->err);
        pos += m;
        printf("\rposition %d", pos), fflush(stdout);
    }
    printf("\n");
    results r;
    c->n_past -= TAIL, c->hist.resize(c->n_past);  // nothing else to take back: the tail starts with a block, and this layer has no other state
    const auto ids = inputs(n - TAIL, TAIL, res);
    for (int i = 0; i < TAIL; i++) {
        if (!q4o_step(c, ids[i], nullptr, &res[(size_t) i * HC], one.data())) fail(c->err);
        r.add("batch", il, rel(&batch[(size_t) i * HC], one.data(), HC));
    }
    CU(cudaStreamSynchronize(c->s));
    c->reach = n;
    double overlap = 0;
    int selected = 0;
    for (const int64_t sixteenth : {1, 3, 4, 8, 11, 16}) {
        const int p0 = (int) (n * sixteenth / 16) / QSA_BLOCK * QSA_BLOCK - QSA_BLOCK;
        ref_state st;
        kv_rows(c, c->kv[il], p0, st.k[il], st.v[il]);
        st.pooled[il] = ix_rows(c, c->pooled[il], p0 / QSA_BLOCK);
        st.raw[il].resize((size_t) p0 * 128);
        inputs(p0, QSA_BLOCK, res);
        for (int i = 0; i < QSA_BLOCK; i++) {
            const int pos = p0 + i;
            const vec x(res.begin() + (size_t) i * HC, res.begin() + (size_t) i * HC + N_EMBD);
            vec out(N_EMBD), before;
            std::vector<int> want, got, both;
            ref_attn(w.l[il].attn, st, il, pos, x.data(), out.data(), &want, &before);
            CU(cudaStreamSynchronize(c->s));
            *c->h_pos = pos;
            put(c, c->mixed, x);
            blk_attn(c, il, c->mixed, c->out);
            r.add("attn", il, rel(host(c, c->o, before.size()).data(), before.data(), before.size()));
            vec k, v;
            kv_rows(c, c->kv[il] + (size_t) pos * KV_ROW, 1, k, v);
            const vec rk(st.k[il].end() - 512, st.k[il].end()), rv(st.v[il].end() - 512, st.v[il].end());
            r.add("key", il, rel(k.data(), rk.data(), 512)), r.add("value", il, rel(v.data(), rv.data(), 512));
            if ((pos + 1) % QSA_BLOCK == 0) r.add("index", il, rel(ix_rows(c, c->pooled[il] + (size_t) (pos / QSA_BLOCK) * IX_ROW, 1).data(), &st.pooled[il][(size_t) (pos / QSA_BLOCK) * 128], 128));
            if ((pos + 1) / QSA_BLOCK <= QSA_TOP) continue;
            const vec cells = host(c, (const float *) c->cells, QSA_TOP * QSA_BLOCK);
            for (int b = 0; b < QSA_TOP; b++) { int32_t f; memcpy(&f, &cells[b * QSA_BLOCK], 4); got.push_back(f / QSA_BLOCK); }
            std::sort(want.begin(), want.end());
            std::set_intersection(got.begin(), got.end(), want.begin(), want.end(), std::back_inserter(both));
            overlap += (double) both.size() / QSA_TOP, selected++;
        }
        printf("around position %d: done\n", p0);
    }
    const double mean = 100 * overlap / std::max(1, selected);
    printf("selected blocks: %.3f%% the same over %d positions\n", mean, selected);
    const bool ok = r.report() && mean >= 99;
    free(dense);
    delete c;
    return ok;
}

static std::vector<uint16_t> halves(const vec & x) {
    std::vector<uint16_t> y(x.size());
    for (size_t i = 0; i < x.size(); i++) { const _Float16 h = (_Float16) x[i]; memcpy(&y[i], &h, 2); }
    return y;
}

static bool check_undo(q4o_ctx * c, const std::vector<int32_t> & tok, int n) {
    const int n0 = (int) tok.size() - n;
    if (n0 < 1) fail("more tokens wanted than there are");
    std::vector<vec> want(n, vec(N_VOCAB));
    vec lg(N_VOCAB);
    int same = 0, layers = 0, stop = 0;
    for (int pass = 0; pass < 2; pass++) {
        q4o_reset(c);
        if (!q4o_prefill(c, tok.data(), n0, nullptr)) fail(c->err);
        for (int i = 0; i < n; i++) {
            if (pass && i % 3 != 2) {  // a whole wrong token, or one given up after i layers; at times none
                stop = i % 3 ? 1 + i % (N_LAYER - 1) : 0, layers = 0;
                c->on_layer_start = [&] { return ++layers != stop; };
                if (q4o_step(c, tok[(size_t) (i * 37 + 11) % tok.size()], nullptr) == (stop > 0)) fail("a token was not given up as asked: " + c->err);
                c->on_layer_start = nullptr;
                q4o_undo(c);
            }
            if (!q4o_step(c, tok[n0 + i], lg.data())) fail(c->err);
            if (!pass) want[i] = lg;
            else same += !memcmp(want[i].data(), lg.data(), N_VOCAB * 4);
        }
    }
    printf("%d of %d positions bit-identical\n", same, n);
    return same == n;
}

static bool check_mtp(q4o_ctx * c, const char * file, const std::vector<int32_t> & tok, int n) {
    std::string err;
    vec lg(N_VOCAB);
    results res;
    {   // against the reference, which has weights of its own
        q4o_file f;
        dense_layout d;
        mtp_w w;
        if (!q4o_open_mtp(file, f, err) || !plan_mtp(f, 0, d, err)) fail(err);
        uint8_t * dense = (uint8_t *) dio_alloc(align_up(d.bytes, DIO_ALIGN));
        for (const auto & [t, to] : d.at) if (!dio_read_range(f.dense_fd, dense + to, t->bytes, f.dense_off + t->off)) fail(std::string("cannot read ") + t->name);
        if (!bind_mtp(d, dense, w, err)) fail(err);
        const int n0 = std::min<int>(200, (int) tok.size() - 4);
        if (!q4o_prefill(c, tok.data(), n0, nullptr)) fail(c->err);
        std::vector<uint16_t> h = halves(host(c, c->b.res, (size_t) n0 * HC));
        if (!mtp_past(c, 0, n0, h.data())) fail(c->err);
        ref_state st;
        vec emb(N_EMBD), x(HC), want(N_DRAFT);
        const auto feed = [&](int pos, const uint16_t * row, float * logits, int32_t * ids) {
            if (!q4o_embd_row(c->f, tok[pos], emb.data())) fail("cannot read the embeddings");
            for (int i = 0; i < HC; i++) { _Float16 v; memcpy(&v, row + i, 2); x[i] = v; }
            ref_mtp(w, st, 1, pos, emb.data(), x.data(), logits, ids);
        };
        for (int pos = 1; pos < n0; pos++) feed(pos, &h[(size_t) (pos - 1) * HC], nullptr, nullptr);
        std::vector<uint16_t> last(h.end() - HC, h.end());
        int same = 0;
        for (int pos = n0; pos < n0 + 4; pos++) {
            int32_t ids[N_USED], got[N_USED];
            const int32_t g = mtp_guess(c, pos, tok[pos], last.data(), {});
            if (g < 0) fail(c->err);
            CU(cudaMemcpy(got, c->mtp->ids, sizeof got, cudaMemcpyDeviceToHost));
            feed(pos, last.data(), want.data(), ids);
            std::sort(ids, ids + N_USED), std::sort(got, got + N_USED);
            same += std::equal(ids, ids + N_USED, got);
            res.add("mtp", pos, rel(c->mtp->h_logits, want.data(), N_DRAFT));
            printf("position %d: guess %d, the reference's %d\n", pos, g, draft_token((int) (std::max_element(want.begin(), want.end()) - want.begin())));
            if (!q4o_step(c, tok[pos], nullptr)) fail(c->err);
            last = halves(host(c, c->res, HC));
        }
        const int m = std::min(c->mtp->to, MTP_WINDOW);
        vec k, v;  // row 0 is empty: no position comes before the first
        kv_rows(c, c->mtp->kv, m, k, v);
        res.add("mtp-k", 0, rel(k.data() + 512, st.k[0].data(), (size_t) (m - 1) * 512)), res.add("mtp-v", 0, rel(v.data() + 512, st.v[0].data(), (size_t) (m - 1) * 512));
        printf("experts the same at %d of 4 positions\n", same);
        free(dense);
    }
    res.report(false);  // rounding through five 8-bit inputs: for a person
    for (const sample_cfg how : {sample_cfg{}, sample_cfg{0.3f, 20, 0.95f, 1}, sample_cfg{1.0f, 20, 0.95f, 1}}) {
        q4o_reset(c);
        const int n0 = (int) tok.size();
        if (n0 > c->b.chunk) fail("the prompt must fit one chunk");
        if (!q4o_prefill(c, tok.data(), n0, lg.data())) fail(c->err);
        std::vector<uint16_t> h = halves(host(c, c->b.res, (size_t) n0 * HC));
        std::vector<sample_cfg> at;
        sample_cfg s = how;
        for (int i = 0; i < n; i++) {
            const int32_t t = sample(lg.data(), N_VOCAB, s, err);
            if (t < 0) fail(err);
            at.push_back(s);
            if (!q4o_step(c, t, lg.data())) fail(c->err);
            const auto row = halves(host(c, c->res, HC));
            h.insert(h.end(), row.begin(), row.end());
        }
        for (const int window : {1, 128, 512, 1024, 2048}) {
            const int past = std::min(window, n0);
            const double ms = c->st.draft_ms;
            int right = 0, firsts = 0, seconds = 0, thirds = 0, third_n = 0;  // seconds: t+2 guessed from the guess for t+1 and the MTP layer's own residual; thirds: t+3 so, when t+2 was right
            c->mtp->from = c->mtp->to = 0;
            const std::vector<int32_t> all = c->hist;
            c->hist.resize(n0);
            if (!mtp_past(c, n0 - past, past, &h[(size_t) (n0 - past) * HC])) fail(c->err);
            c->hist = all;
            double first_ms = 0;
            for (int i = 0; i + 1 < n; i++) {
                const int32_t g = mtp_guess(c, n0 + i, all[n0 + i], &h[(size_t) (n0 + i - 1) * HC], at[i]);
                first_ms = c->st.draft_ms;
                right += g == all[n0 + i + 1];
                if (window != 2048 || g != all[n0 + i + 1] || i + 2 >= n) continue;
                std::vector<uint16_t> own = halves(host(c, c->mtp->res, HC));
                const int32_t g2 = mtp_guess(c, n0 + i + 1, g, own.data(), at[i + 1]);
                firsts++, seconds += g2 == all[n0 + i + 2];
                if (g2 == all[n0 + i + 2] && i + 3 < n) {
                    own = halves(host(c, c->mtp->res, HC));
                    third_n++, thirds += mtp_guess(c, n0 + i + 2, g2, own.data(), at[i + 2]) == all[n0 + i + 3];
                }
                c->mtp->to = n0 + i + 1;  // its rows from position n0 + i + 1 on are guesses': the next guess writes them again
                c->st.draft_ms = first_ms;
            }
            printf("temperature %.1f, %4d earlier positions: %d of %d guesses right, %.1f%%, %.2f ms each\n", how.temp, past, right, n - 1, 100.0 * right / (n - 1), (c->st.draft_ms - ms) / (n - 1));
            if (firsts) printf("  a second guess from the first, when it was right: %d of %d right, %.1f%%\n", seconds, firsts, 100.0 * seconds / firsts);
            if (third_n) printf("  a third from the second, when that was right: %d of %d right, %.1f%%\n", thirds, third_n, 100.0 * thirds / third_n);
        }
    }
    return true;
}

static bool check_split(const char * pack, const std::vector<int32_t> & tok, const std::vector<int32_t> & prompt) {
    std::string err;
    std::vector<vec> want(tok.size(), vec(N_VOCAB));
    const auto open = [&](layer_range r, int chunk = 128) { q4o_opts o{512, r, CACHE_MIB}; o.chunk = chunk; q4o_ctx * c = q4o_new(pack, o, err); if (!c) fail(err); return c; };
    q4o_ctx * whole = open({});
    for (size_t i = 0; i < tok.size(); i++) if (!q4o_step(whole, tok[i], want[i].data())) fail(whole->err);
    delete whole;
    bool ok = true;
    for (const int k : {0, 19, 22}) {  // after layer 0: PLE in the second part; 19 and 22: after a full attention layer and before one
        q4o_ctx * a = open({0, k}), * b = open({k + 1, N_LAYER - 1});
        if (q4o_step(b, tok[0], nullptr) || q4o_step(a, tok[0], want[0].data())) fail("a wrong use of a range was accepted");
        size_t same = 0;
        vec res(HC), lg(N_VOCAB);
        for (size_t i = 0; i < tok.size(); i++) {
            if (!q4o_step(a, tok[i], nullptr, nullptr, res.data())) fail(a->err);
            if (!q4o_step(b, tok[i], lg.data(), res.data())) fail(b->err);
            same += memcmp(lg.data(), want[i].data(), N_VOCAB * 4) == 0;
        }
        printf("split 0-%d | %d-39: %zu of %zu positions bit-identical; arenas %zu and %zu MiB\n", k, k + 1, same, tok.size(), a->a.p.total >> 20, b->a.p.total >> 20);
        ok &= same == tok.size();
        delete a;
        delete b;
    }
    // a prompt: the whole model in one chunk, and two halves in chunks of 128
    vec lg(N_VOCAB), lg2(N_VOCAB), res(prompt.size() * HC);
    whole = open({}, 0);
    if (!q4o_prefill(whole, prompt.data(), (int) prompt.size(), lg.data())) fail(whole->err);
    delete whole;
    q4o_ctx * a = open({0, 19}, 128);
    if (!q4o_prefill(a, prompt.data(), (int) prompt.size(), nullptr, nullptr, res.data())) fail(a->err);
    delete a;
    q4o_ctx * b = open({20, N_LAYER - 1}, 128);
    if (!q4o_prefill(b, prompt.data(), (int) prompt.size(), lg2.data(), res.data())) fail(b->err);
    delete b;
    const bool same = lg == lg2;
    printf("a prompt of %zu tokens in halves and chunks of 128: logits %s\n", prompt.size(), same ? "bit-identical" : "DIFFERENT");
    return ok && same;
}

static bool block_times(q4o_ctx * c) {
    CU(cudaStreamSynchronize(c->s));
    *c->h_pos = std::min(3000, c->n_ctx - 1);
    double token = 0;
    const auto time = [&](const char * what, int per_token, auto && f) {
        for (int i = 0; i < 5; i++) f();
        CU(cudaStreamSynchronize(c->s));
        const auto t = std::chrono::steady_clock::now();
        for (int i = 0; i < 50; i++) f();
        CU(cudaStreamSynchronize(c->s));
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / 50;
        token += us * per_token / 1000;
        printf("%-28s %7.1f us x %2d = %6.2f ms\n", what, us, per_token, us * per_token / 1000);
    };
    const layer_w & g = c->w.l[0], & a = c->w.l[3];
    const auto gemv = [&](const mat & m) { return [&, m] { k_gemv_q(m, c->xq, c->logits, c->s); }; };
    time("hc mix", 120, [&] { blk_hc_mix(c, 0, 0, c->res, c->mixed, c->inject); });
    time("  stream norm", 0, [&] { k_stream_norm(c->res, g.hc[0].norm, c->xn, c->s); });
    time("  quantize 8192", 0, [&] { k_quant_q8_1(c->xn, c->xq, HC, c->s); });
    time("  down", 0, gemv(g.hc[0].down));
    time("  up", 0, gemv(g.hc[0].up));
    time("  mix", 0, [&] { k_hc_mix(c->xn, c->gate, c->mixed, c->s); });
    time("combine", 80, [&] { k_hc_combine(c->res, c->out, c->inject, c->res, c->s); });
    time("gated delta net", 30, [&] { blk_gdn(c, 0, c->mixed, c->out); });
    time("  qkvz", 0, gemv(g.gdn.qkvz));
    time("  beta, alpha", 0, gemv(g.gdn.ba));
    time("  conv", 0, [&] { k_gdn_conv(c->big, c->conv[0][0], c->conv[0][0], g.gdn.conv, c->t0, c->s); });
    time("  delta", 0, [&] { k_gdn_delta(c->t0, c->low, g.gdn.dt, g.gdn.a, c->gdn_s[0][0], c->gdn_s[0][0], c->o, c->s); });
    time("  gate", 0, [&] { k_gdn_gate(c->o, g.gdn.norm, c->big + 8192, c->t1, c->s); });
    time("  out", 0, gemv(g.gdn.out));
    time("attention", 10, [&] { blk_attn(c, 3, c->mixed, c->out); });
    time("  q", 0, gemv(a.attn.q));
    time("  select", 0, [&] { k_qsa_select(c->t1, c->pooled[3], {c->h_pos}, c->n_ctx, c->score, c->cells, c->s); });
    time("  q norm and turn", 0, [&] { k_norm_rope(c->big, 512, a.attn.q_norm, 256, 16, {c->h_pos}, false, c->t0, c->s); });
    if (c->n_ctx > 8192) {
        *c->h_pos = c->n_ctx - 1;
        time("  bar only, context full", 0, [&] { k_qsa_pick({c->h_pos}, c->n_ctx, c->score, c->cells, c->s); });
        time("  select, context full", 0, [&] { k_qsa_select(c->t1, c->pooled[3], {c->h_pos}, c->n_ctx, c->score, c->cells, c->s); });
        *c->h_pos = 3000;
    }
    time("  score and sum", 0, [&] { k_attention(c->t0, c->kv[3], c->cells, {c->h_pos}, c->big, c->score, c->o, c->s); });
    time("PLE", 1, [&] { blk_ple(c, c->ple_emb, c->res, c->t2); });
    time("router", 80, [&] { k_gemv_f(g.moe.router, c->mixed, c->gate, c->s); });
    time("top 8", 40, [&] { k_router_top8(c->gate, c->h_ids, c->weight, c->s); });
    time("shared gate or up", 80, gemv(g.moe.gate));
    time("shared down", 40, gemv(g.moe.down));
    time("shared weight", 40, [&] { k_gemv_f(g.moe.shexp_gate, c->mixed, c->t1, c->s); });
    for (int k = 0; k < N_USED; k++) c->h_slot[0][k] = k;
    for (int x = 0; x < 3; x++) {
        char name[32];
        snprintf(name, sizeof name, "experts %d, gate and up", x);
        time(name, x ? 8 : 24, [&] { k_expert_gate_up(x, c->xq_ffn, c->pool[x], c->h_slot[0], c->act, c->s); });
        snprintf(name, sizeof name, "experts %d, down", x);
        time(name, x ? 8 : 24, [&] { k_expert_down_sum(x, c->act, c->pool[x], c->h_slot[0], c->weight, c->out, false, c->s); });
    }
    time("output", 1, gemv(c->w.output));
    printf("together %.1f ms per token\n", token);
    token = 0;
    const int n = std::min(128, c->b.chunk);
    const batch_mem & b = c->b;
    *c->h_pos = std::min(2100, c->n_ctx - n);
    const span at{c->h_pos, 0, n};
    printf("--- a batch of %d, per token\n", n);
    const auto batch = [&](const char * what, int per_token, auto && f) {
        for (int i = 0; i < 2; i++) f();
        CU(cudaStreamSynchronize(c->s));
        const auto t = std::chrono::steady_clock::now();
        for (int i = 0; i < 8; i++) f();
        CU(cudaStreamSynchronize(c->s));
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / 8 / n;
        token += us * per_token / 1000;
        printf("%-28s %7.2f us x %2d = %6.3f ms\n", what, us, per_token, us * per_token / 1000);
    };
    const auto gemm = [&](const mat & m) { return [&, m] { k_gemm_q(m, b.xq, nullptr, n, b.big, c->s); }; };
    batch("stream norm", 80, [&] { k_stream_norm(b.xn, g.hc[0].norm, b.gate, c->s, n); });
    batch("quantize 8192", 80, [&] { k_batch_quant(b.xn, HC, HC, n, b.xq, c->s); });
    batch("hc down", 80, gemm(g.hc[0].down));
    batch("hc up", 80, gemm(g.hc[0].up));
    batch("hc mix", 80, [&] { k_hc_mix(b.xn, b.gate, b.x, c->s, n); });
    batch("combine", 80, [&] { k_hc_combine(b.res, b.out, b.inject, b.res, c->s, n); });
    batch("qkvz", 30, gemm(g.gdn.qkvz));
    batch("beta, alpha", 30, gemm(g.gdn.ba));
    batch("conv and delta", 30, [&] { k_gdn_n(b.big, c->conv[0][0], g.gdn.conv, b.low, g.gdn.dt, g.gdn.a, c->gdn_s[0][0], b.t0, b.o, n, c->s); });
    batch("gdn gate", 30, [&] { k_gdn_gate(b.o, g.gdn.norm, b.big, b.t1, c->s, n); });
    batch("mixer out", 40, gemm(g.gdn.out));
    batch("attention q", 10, gemm(a.attn.q));
    batch("attention k and v", 10, [&] { gemm(a.attn.k)(), gemm(a.attn.v)(); });
    batch("index keys", 10, [&] { k_gemm_f(a.attn.ix_k, b.x, n, b.low, c->s), k_gemm_f(a.attn.ix_q, b.x, n, b.low, c->s); });
    batch("select", 10, [&] { k_qsa_select(b.t1, c->pooled[3], at, c->n_ctx, b.score, b.cells, c->s); });
    batch("attention", 10, [&] { for (int t = 0; t < n; t += 24) k_attention(b.t0, c->kv[3], b.cells, {at.pos, t, std::min(24, n - t)}, b.big, b.xn, b.o, c->s); });
    batch("router", 40, [&] { k_gemm_f(g.moe.router, b.x, n, b.low, c->s); });
    batch("shared gate, up, down", 40, [&] { gemm(g.moe.gate)(), gemm(g.moe.up)(), gemm(g.moe.down)(); });
    for (int i = 0; i < n; i++) c->h_list[i] = i * N_USED;
    for (int x = 0; x < 3; x++) {
        char name[32];
        const mat gate{EXPERT_TYPE[x][0], c->pool[x], N_EMBD, N_FF}, down{EXPERT_TYPE[x][1], c->pool[x] + EXPERT_REC[x].down_off, N_FF, N_EMBD};
        for (const int m : {32, 128}) {
            snprintf(name, sizeof name, "expert %d, %d tokens", x, m);
            batch(name, 0, [&] { for (int i = 0; i < n; i += m) k_gemm_q(gate, b.x_ffn, c->h_list, m, b.t0, c->s), k_gemm_q(gate, b.x_ffn, c->h_list, m, b.t0, c->s), k_gemm_q(down, b.xq, nullptr, m, b.xn, c->s); });
        }
    }
    printf("dense together %.2f ms per token\n", token);
    return true;
}

static bool check_prefill(q4o_ctx * c, const std::vector<int32_t> & tok) {
    const int n = (int) tok.size();
    std::vector<vec> want(N_LAYER, vec((size_t) n * HC));
    vec lg(N_VOCAB), lg2(N_VOCAB);
    int pos = 0;
    c->on_layer = [&](int il, const float * x) { const vec v = host(c, x, HC); std::copy(v.begin(), v.end(), want[il].begin() + (size_t) pos * HC); };
    for (; pos < n; pos++) if (!q4o_step(c, tok[pos], lg.data())) fail(c->err);
    c->on_layer = nullptr;
    std::vector<std::pair<const float *, size_t>> state;
    std::vector<std::string> name;
    const auto add = [&](const char * what, int il, const void * p, size_t floats) { state.emplace_back((const float *) p, floats), name.push_back(std::string(what) + " " + std::to_string(il)); };
    for (int il = 0; il < N_LAYER; il++) {
        if (is_full_attn(il)) add("index", il, (const float *) c->pooled[il], (size_t) (n / QSA_BLOCK) * IX_ROW / 4), add("raw", il, c->raw[il], QSA_BLOCK * 128);
        else add("state", il, c->gdn_s[c->side][il], 32 * 128 * 128), add("conv", il, c->conv[c->side][il], 3 * 8192);
    }
    add("ple", 1, c->ple_hist, 9 * HC);
    std::vector<vec> before;
    for (const auto & [p, m] : state) before.push_back(host(c, p, m));
    q4o_reset(c);
    results res;
    c->on_batch = [&](int il, const float * x, int m) {
        const vec v = host(c, x, (size_t) m * HC);
        for (int t = 0; t < m; t++) res.add("layer", il, rel(&v[(size_t) t * HC], &want[il][(size_t) t * HC], HC));
    };
    if (!q4o_prefill(c, tok.data(), n, lg2.data())) fail(c->err);
    c->on_batch = nullptr;
    const bool ok = res.report(false);
    for (size_t i = 0; i < state.size(); i++) printf("%s: %.2e\n", name[i].c_str(), rel(host(c, state[i].first, state[i].second).data(), before[i].data(), state[i].second));
    const auto top = [](const vec & v) { return std::max_element(v.begin(), v.end()) - v.begin(); };
    printf("logits: %.2e, top token %ld and %ld\n", rel(lg2.data(), lg.data(), N_VOCAB), (long) top(lg2), (long) top(lg));
    return ok && top(lg) == top(lg2);
}

static bool check_state(q4o_ctx * c, const std::vector<int32_t> & tok) {
    const int n = (int) tok.size() - 4;
    const std::string dir = q4o_data("check-state");
    std::vector<float> a(N_VOCAB), b(N_VOCAB);
    std::string err;
    prefix_store p;
    const auto rest = [&](vec & lg) { for (int i = 0; i < 4; i++) if (!q4o_step(c, tok[n + i], lg.data())) fail(c->err); };
    if (n < 1 || !p.open(c, dir, 1ull << 30, err) || !q4o_prefill(c, tok.data(), n, nullptr) || !p.save(c, err)) fail(err + c->err);
    rest(a);
    q4o_reset(c);
    if (!q4o_prefill(c, tok.data() + 1, n, nullptr)) fail(c->err);  // something else
    const auto * e = p.longest(p.hashes(tok), (int) tok.size() - 1);
    const auto t = std::chrono::steady_clock::now();
    if (!e || e->n != n || !p.load(c, *e, tok, err)) fail("not found again: " + err);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    printf("%d tokens, %.0f MB, loaded in %.0f ms\n", n, e->bytes / 1e6, ms);
    rest(b);
    std::vector<int32_t> other = tok;
    other[0]++;
    const bool ok = a == b && !p.longest(p.hashes(other), n);
    std::filesystem::remove_all(dir);
    return ok;
}

static bool check_kld(q4o_ctx * c, const char * path, int chunks, bool batch, const char * save = nullptr) {
    kld_base b;
    std::string err;
    if (!kld_open(path, b, err)) fail(err);
    if (b.n_vocab != N_VOCAB || (int) b.n_ctx > c->n_ctx) fail("the saved logits are of another model or a longer context");
    kld_sum s;
    std::vector<uint16_t> row;
    vec lg(N_VOCAB);
    FILE * out = nullptr;  // save: this pack's log-probabilities in the same format, over the same tokens, as a reference
    if (save) {
        std::vector<char> head(20 + 4 * b.tokens.size());
        if (pread(b.fd, head.data(), head.size(), 0) != (ssize_t) head.size()) fail("cannot read the header");
        const int32_t n_chunk = std::min(chunks, b.n_chunk);
        memcpy(&head[16], &n_chunk, 4);
        if (!(out = fopen(save, "wb")) || fwrite(head.data(), 1, head.size(), out) != head.size()) fail(std::string("cannot write ") + save);
    }
    for (int ch = 0; ch < std::min(chunks, b.n_chunk); ch++) {
        q4o_reset(c);
        if (batch && !q4o_prefill(c, &b.tokens[(size_t) ch * b.n_ctx], b.first() + b.n_rows(), nullptr)) fail(c->err);
        for (int pos = 0; pos < b.first() + b.n_rows(); pos++) {
            const bool want = pos >= b.first();
            if (batch && want) q4o_batch_logits(c, pos, lg.data());
            else if (!batch && !q4o_step(c, b.tokens[(size_t) ch * b.n_ctx + pos], want ? lg.data() : nullptr)) fail(c->err);
            if (!want) continue;
            if (out) {  // log p = scale * q + min, as llama-perplexity writes it
                double mx = lg[0], sum = 0;
                for (float v : lg) mx = std::max(mx, (double) v);
                for (float v : lg) sum += std::exp(v - mx);
                const double lse = mx + std::log(sum);
                float lo = 0, hi = -INFINITY;
                for (float v : lg) lo = std::min(lo, (float) (v - lse)), hi = std::max(hi, (float) (v - lse));
                const float scale = (hi - lo) / 65535.0f;
                row.assign(b.row_u16(), 0);
                memcpy(&row[0], &scale, 4), memcpy(&row[2], &lo, 4);
                for (int i = 0; i < N_VOCAB; i++) row[4 + i] = (uint16_t) std::lround(std::clamp((lg[i] - lse - lo) / scale, 0.0, 65535.0));
                if (fwrite(row.data(), 2, row.size(), out) != row.size()) fail(std::string("cannot write ") + save);
                s.v.push_back(0);
                continue;
            }
            if (!kld_row(b, ch, pos - b.first(), row, err)) fail(err);
            kld_add(s, N_VOCAB, row.data(), lg.data());
        }
        std::vector<double> v = s.v;
        std::sort(v.begin(), v.end());
        printf("chunk %d: KLD mean %.6f median %.6f max %.4f | top-1 %.2f%% | %zu positions\n", ch + 1, s.mean(), v[v.size() / 2], v.back(), 100.0 * s.same_top / (double) v.size(), v.size());
        fflush(stdout);
    }
    return std::isfinite(s.mean());
}

static bool check_few(const char * pack, const std::vector<int32_t> & tok, int n_ctx) {
    constexpr int TAIL = 240;  // of 1, 2, 3 and 4
    std::string err;
    const int n0 = (int) tok.size() - TAIL;
    if (n0 < 1) fail("the prompt is too short");
    q4o_ctx * c = q4o_new(pack, {std::max(n_ctx, 4096), {0, 20}}, err);
    if (!c) fail(err);
    vec first, res((size_t) TAIL * HC), start(tok.size() * HC);
    bool same = true;
    for (const int m : {0, 1, 2, 3, 4}) {  // 0: the step of a single token, the others the batch path
        double ms = 0;
        q4o_stats a, b;
        for (int round = 0; round < 2; round++) {  // the first brings the experts in
            q4o_reset(c);
            if (!q4o_prefill(c, tok.data(), n0, nullptr, nullptr, start.data())) fail(c->err);
            a = c->st;
            const auto t = std::chrono::steady_clock::now();
            for (int i = 0; i < TAIL; i += std::max(m, 1)) {
                float * to = &res[(size_t) i * HC];
                if (!(m ? q4o_prefill(c, &tok[n0 + i], m, nullptr, nullptr, to) : q4o_step(c, tok[n0 + i], nullptr, nullptr, to))) fail(c->err);
            }
            ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
            b = c->st;
        }
        const double calls = (double) TAIL / std::max(m, 1);
        printf("%d at a time: %.2f ms per pass, %.2f of them for the drive, %.1f experts missing\n", m, ms / calls, (b.wait_ms - a.wait_ms) / calls, (double) (b.missed - a.missed) / calls);
        if (m == 1) first = res;
        if (m > 1 && memcmp(first.data(), res.data(), res.size() * 4)) same = false, printf("the residuals differ from 1 at a time: %.2e\n", rel(res.data(), first.data(), res.size()));
    }
    delete c;
    return same;
}

int main(int argc, char ** argv) {
    const std::string mode = argc > 2 ? argv[2] : "";
    if (argc < 4 || (mode != "blocks" && mode != "qsa" && mode != "long" && mode != "chain" && mode != "split" && mode != "kld" && mode != "kld-prefill" && mode != "kld-save" && mode != "prefill" && mode != "state" && mode != "time" && mode != "undo" && mode != "mtp" && mode != "few")) {
        fprintf(stderr, "usage: q4o-check PACK blocks|qsa|long|chain|split|few|prefill|state|time TOKENS [-n N] | PACK undo|mtp TOKENS -n N -d MTP_FILE | PACK kld|kld-prefill SAVED_LOGITS [-n CHUNKS] | PACK kld-save SAVED_LOGITS OUT [-n CHUNKS]\n");
        return 2;
    }
    const int n = argc > 5 && !strcmp(argv[4], "-n") ? atoi(argv[5]) : mode.starts_with("kld") ? 1 << 20 : mode == "long" ? MAX_CTX : 16;
    std::string err;
    const bool own = mode == "split" || mode == "long" || mode == "few";
    const char * draft = argc > 7 && !strcmp(argv[6], "-d") ? argv[7] : nullptr;
    if (!draft && (mode == "undo" || mode == "mtp")) fail("-d FILE is needed");
    if (mode == "kld-save" && argc < 5) fail("kld-save needs the file to write");
    q4o_opts opts{mode == "time" && n > 4096 ? n : 4096, {}, mode == "time" ? 900 : draft ? 1500 : CACHE_MIB};  // time -n N: a context of N
    opts.draft = draft;
    q4o_ctx * c = own ? nullptr : q4o_new(argv[1], opts, err);
    if (!c && !own) fail(err);
    bool ok;
    if (mode == "time") {
        ok = block_times(c);
    } else if (mode.starts_with("kld")) {
        ok = check_kld(c, argv[3], n, mode == "kld-prefill", mode == "kld-save" ? argv[4] : nullptr);
    } else {
        std::vector<int32_t> tok;
        std::ifstream f(argv[3]);
        for (int32_t t; f >> t;) tok.push_back(t);
        if (tok.empty()) fail("no tokens");
        if (mode == "undo") {
            ok = check_undo(c, tok, n);
        } else if (mode == "mtp") {
            ok = check_mtp(c, draft, tok, n);
        } else if (mode == "long") {
            ok = check_long(argv[1], tok, n);
        } else if (mode == "few") {
            ok = check_few(argv[1], tok, n);
        } else if (mode == "qsa") {
            ok = check_qsa(c, tok);
        } else if (mode == "prefill") {
            if ((int) tok.size() > n) tok.resize(n);
            ok = check_prefill(c, tok);
        } else if (mode == "state") {
            ok = check_state(c, tok);
        } else if (mode == "split") {
            const std::vector<int32_t> prompt(tok.begin(), tok.begin() + std::min<size_t>(tok.size(), 500));
            if ((int) tok.size() > n) tok.resize(n);
            ok = check_split(argv[1], tok, prompt);
        } else {
            if ((int) tok.size() > n) tok.resize(n);
            results res;
            int same = 0, sets = 0;
            reference r(c->f);
            if (mode == "blocks") {
                run_reference(c, r, tok, true, res, same, sets, [](int, int, const vec &, const int32_t *) {});
                compare_state(c, r, res);
                ok = res.report() && 100.0 * same / sets >= 99;
                printf("routed sets: %d of %d the same\n", same, sets);
            } else {
                std::vector<vec> got(N_LAYER + 1);
                vec lg(N_VOCAB);
                int32_t ids[N_LAYER][N_USED];
                c->on_layer = [&](int il, const float * x) { got[il] = host(c, x, HC), std::copy_n(c->h_ids, N_USED, ids[il]), std::sort(ids[il], ids[il] + N_USED); };
                int top = 0, first_pos = -1, first_il = -1, first_route_pos = -1, first_route_il = -1;
                run_reference(c, r, tok, false, res, same, sets, [&](int pos, int il, const vec & x, const int32_t * want) {
                    if (il == 0 && !q4o_step(c, tok[pos], lg.data())) fail(c->err);
                    if (il < N_LAYER) {
                        const double e = rel(got[il].data(), x.data(), HC);
                        const bool route = std::equal(want, want + N_USED, ids[il]);
                        res.add("chain", il, e);
                        sets++, same += route;
                        if (!route && first_route_pos < 0) first_route_pos = pos, first_route_il = il;
                        if (e > TOL && first_pos < 0) first_pos = pos, first_il = il;
                        return;
                    }
                    res.add("logits", 0, rel(lg.data(), x.data(), N_VOCAB));
                    top += std::max_element(lg.begin(), lg.end()) - lg.begin() == std::max_element(x.begin(), x.end()) - x.begin();
                });
                compare_state(c, r, res);
                ok = res.report(false);
                if (first_pos < 0) printf("no layer ever drifts past %.0e\n", TOL);
                else printf("first past %.0e: position %d, layer %d\n", TOL, first_pos, first_il);
                if (first_route_pos >= 0) printf("first different experts: position %d, layer %d\n", first_route_pos, first_route_il);
                printf("routed sets: %d of %d the same\n", same, sets);
                printf("same top token at %d of %zu positions\n", top, tok.size());
            }
        }
    }
    printf("lowest MemAvailable %d MiB\n%s\n", watchdog_low_mib(), ok ? "CHECK OK" : "CHECK FAILED");
    delete c;
    return !ok;
}
