// Many tokens at once, one layer after the other: each layer's dense part in groups of 128 tokens, then each expert once for all
// the tokens that picked it. An expert that is not cached is computed from its read buffer. Experts go in the order of their ids,
// so the result does not depend on what was cached.
#include "forward.h"
#include "quant_ref.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <future>

#define CU(x) do { if (const cudaError_t e_ = (x); e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(1); } } while (0)
constexpr int HC = N_HC * N_EMBD;
constexpr int GROUP = 128, SLICE = 256;      // tokens per dense launch, per expert launch
constexpr int ATT = 24;                      // tokens per attention launch: their scores fit xn
static_assert((size_t) ATT * 16 * QSA_CELLS <= (size_t) GROUP * HC);
static_assert(SLICE * N_EMBD <= GROUP * HC);

size_t batch_layout(batch_mem & b, uint8_t * base, int chunk, int n_ctx) {
    size_t at = 0;
    const auto take = [&](auto *& p, size_t n) {
        p = (std::remove_reference_t<decltype(p)>) (base + at);
        at += (n * sizeof *p + 255) / 256 * 256;
    };
    const auto quant = [&](batch_q & q, size_t values) { take(q.q, values), take(q.d, values / 32), take(q.s, values / 32); };
    const size_t n = chunk, g = GROUP;
    b.chunk = chunk;
    take(b.res, n * HC), take(b.out, n * N_EMBD), take(b.inject, n * N_HC), take(b.weight, n * N_USED);
    quant(b.x_ffn, n * N_EMBD), quant(b.xq, g * HC);
    take(b.x, g * N_EMBD), take(b.xn, g * HC), take(b.gate, g * HC), take(b.big, g * 12288), take(b.low, g * 512);
    take(b.t0, g * HC), take(b.t1, g * HC), take(b.t2, g * HC), take(b.o, g * 4096);
    take(b.cells, g * QSA_CELLS), take(b.score, g * (n_ctx / QSA_BLOCK));
    return at;
}

void batch_gemm(q4o_ctx * c, const mat & m, const float * x, int stride, int n, float * y) {
    k_batch_quant(x, stride, m.n_in, n, c->b.xq, c->s);
    k_gemm_q(m, c->b.xq, nullptr, n, y, c->s);
}

void batch_hc_mix(q4o_ctx * c, const hc_w & w, const float * res, float * mixed, float * inject, int n) {
    const batch_mem & b = c->b;
    k_stream_norm(res, w.norm, b.xn, c->s, n);
    batch_gemm(c, w.down, b.xn, HC, n, b.low);
    k_hc_low(b.low, N_HC, inject, c->s, n);
    batch_gemm(c, w.up, b.low, HC_RANK + N_HC, n, b.gate);
    k_hc_mix(b.xn, b.gate, mixed, c->s, n);
}

static void ple(q4o_ctx * c, const span & at, const float * emb, float * res) {
    const batch_mem & b = c->b;
    const ple_w & w = c->w.ple;
    float * kn = b.t0, * qn = b.t1, * gated = b.t2;
    k_gemm_f(w.key, emb, at.n, b.gate, c->s);
    k_stream_norm(b.gate, w.norm_key, kn, c->s, at.n);
    k_stream_norm(res, w.norm_query, qn, c->s, at.n);
    k_gemm_f(w.value, emb, at.n, b.gate, c->s);
    k_ple_gate(kn, qn, b.gate, gated, c->s, at.n);
    k_stream_norm(gated, w.norm_conv, b.xn, c->s, at.n);
    k_ple_conv_n(b.xn, c->ple_hist, at, w.conv, gated, res, res, c->s);
}

static void gdn(q4o_ctx * c, int il, int n, const float * x, float * out) {
    const batch_mem & b = c->b;
    const gdn_w & w = c->w.l[il].gdn;
    k_batch_quant(x, N_EMBD, N_EMBD, n, b.xq, c->s);
    k_gemm_q(w.qkvz, b.xq, nullptr, n, b.big, c->s);
    k_gemm_q(w.ba, b.xq, nullptr, n, b.low, c->s);
    k_gdn_n(b.big, c->conv[c->side][il], w.conv, b.low, w.dt, w.a, c->gdn_s[c->side][il], b.t0, b.o, n, c->s);
    k_gdn_gate(b.o, w.norm, b.big + 8192, b.t1, c->s, n);
    batch_gemm(c, w.out, b.t1, 4096, n, out);
}

static void attention(q4o_ctx * c, int il, const span & at, const float * x, float * out) {
    const batch_mem & b = c->b;
    const attn_w & w = c->w.l[il].attn;
    float * q = b.t0, * k = b.t1, * v = b.t2;
    k_batch_quant(x, N_EMBD, N_EMBD, at.n, b.xq, c->s);
    k_gemm_q(w.q, b.xq, nullptr, at.n, b.big, c->s);
    k_gemm_q(w.k, b.xq, nullptr, at.n, b.low, c->s);
    k_norm_rope(b.low, 256, w.k_norm, 256, 2, at, false, k, c->s);
    k_gemm_q(w.v, b.xq, nullptr, at.n, v, c->s);
    k_kv_store(k, v, c->kv[il], at, c->s);

    k_gemm_f(w.ix_k, x, at.n, b.low, c->s);
    k_index_pool(b.low, c->raw[il], at, b.gate, c->s);
    k_norm_rope(b.gate, 128, w.ix_k_norm, 128, 1, at, true, c->pooled[il], c->s);
    const int reach = c->n_past + at.add + at.n;
    if (reach / QSA_BLOCK > QSA_TOP) {
        k_gemm_f(w.ix_q, x, at.n, b.gate, c->s);
        k_norm_rope(b.gate, 128, w.ix_q_norm, 128, 4, at, false, b.t1, c->s);
    }
    k_qsa_select(b.t1, c->pooled[il], at, reach, b.score, b.cells, c->s);
    k_norm_rope(b.big, 512, w.q_norm, 256, 16, at, false, q, c->s);
    for (int t = 0; t < at.n; t += ATT) {
        const span part{at.pos, at.add + t, std::min(ATT, at.n - t)};
        k_attention(q + t * 4096, c->kv[il], b.cells + t * QSA_CELLS, part, b.big + t * 8192 + 256, b.xn, b.o + t * 4096, c->s);
    }
    batch_gemm(c, w.out, b.o, 4096, at.n, out);
}

// The layer up to its routed ids (host, after a sync) and the shared experts' share of out.
static void dense_part(q4o_ctx * c, int il, const span & at, const float * ple_emb) {
    const batch_mem & b = c->b;
    const layer_w & w = c->w.l[il];
    const size_t t = at.add;
    float * res = b.res + t * HC, * out = b.out + t * N_EMBD, * inject = b.inject + t * N_HC;
    if (ple_emb) ple(c, at, ple_emb, res);
    batch_hc_mix(c, w.hc[0], res, b.x, inject, at.n);
    if (is_full_attn(il)) attention(c, il, at, b.x, out);
    else gdn(c, il, at.n, b.x, out);
    k_hc_combine(res, out, inject, res, c->s, at.n);
    batch_hc_mix(c, w.hc[1], res, b.x, inject, at.n);

    const batch_q xf{b.x_ffn.q + t * N_EMBD, b.x_ffn.d + t * (N_EMBD / 32), b.x_ffn.s + t * (N_EMBD / 32)};
    k_batch_quant(b.x, N_EMBD, N_EMBD, at.n, xf, c->s);
    k_gemm_f(w.moe.router, b.x, at.n, b.gate, c->s);
    k_router_top8(b.gate, c->h_route + t * N_USED, b.weight + t * N_USED, c->s, at.n);
    k_gemm_q(w.moe.gate, xf, nullptr, at.n, b.t0, c->s);
    k_gemm_q(w.moe.up, xf, nullptr, at.n, b.t1, c->s);
    k_glu(b.t0, b.t1, b.t2, c->s, at.n);
    batch_gemm(c, w.moe.down, b.t2, N_FF, at.n, b.t0);
    k_gemm_f(w.moe.shexp_gate, b.x, at.n, b.t1, c->s);
    CU(cudaMemsetAsync(out, 0, (size_t) at.n * N_EMBD * sizeof(float), c->s));
    k_add_gated(out, b.t0, b.t1, c->s, at.n);
}

static void expert_part(q4o_ctx * c, int il, const uint8_t * rec, const int32_t * list, int n) {
    const batch_mem & b = c->b;
    const int xc = xclass_of(il);
    const expert_rec & r = EXPERT_REC[xc];
    const mat gate{EXPERT_TYPE[xc][0], rec, N_EMBD, N_FF}, up{EXPERT_TYPE[xc][0], rec + r.up_off, N_EMBD, N_FF}, down{EXPERT_TYPE[xc][1], rec + r.down_off, N_FF, N_EMBD};
    for (int i = 0; i < n; i += SLICE) {
        const int m = std::min(SLICE, n - i);
        k_gemm_q(gate, b.x_ffn, list + i, m, b.t0, c->s);
        k_gemm_q(up, b.x_ffn, list + i, m, b.t1, c->s);
        k_glu(b.t0, b.t1, b.t2, c->s, m);
        k_batch_quant(b.t2, N_FF, N_FF, m, b.xq, c->s);
        k_gemm_q(down, b.xq, nullptr, m, b.xn, c->s);
        k_scatter_add(b.xn, list + i, m, b.weight, b.out, c->s);
    }
}

static bool experts(q4o_ctx * c, int il, int n) {
    expert_reader & r = c->reader;
    const int xc = xclass_of(il);
    const size_t size = EXPERT_REC[xc].size;
    const int32_t * ids = c->h_route;
    int from[N_EXPERT + 1] = {}, fill[N_EXPERT];
    for (int i = 0; i < n * N_USED; i++) {
        if (ids[i] < 0 || ids[i] >= N_EXPERT) { c->err = "the router gave no expert, layer " + std::to_string(il); return false; }  // NaN
        from[ids[i] + 1]++;
    }
    std::vector<int32_t> order;
    for (int e = 0; e < N_EXPERT; e++) {
        if (from[e + 1]) order.push_back(e);
        from[e + 1] += from[e], fill[e] = from[e];
    }
    for (int i = 0; i < n * N_USED; i++) c->h_list[fill[ids[i]]++] = i;  // the previous layer's lists are done with: its experts ran before this router
    r.forget(il, order.data(), (int) order.size());
    c->cache.use_batch(il, ids, n);

    const auto key = [&](int e) { return il * N_EXPERT + e; };
    const auto free_oldest = [&] {
        CU(cudaEventSynchronize(c->ev_buf[c->held.front()]));
        r.b[c->held.front()].st = r.FREE;
        c->held.pop_front();
    };
    size_t next = 0;
    const auto read_on = [&] {  // keep the drive busy with the experts to come
        while (!c->held.empty() && cudaEventQuery(c->ev_buf[c->held.front()]) == cudaSuccess) free_oldest();
        for (; next < order.size(); next++) {
            if (c->cache.find(il, order[next]) >= 0 || r.find(key(order[next])) >= 0) continue;
            if (r.start(key(order[next])) < 0) break;
            c->st.missed++;
        }
        r.submit();
    };
    c->st.used += (int64_t) order.size();
    for (size_t i = 0; i < order.size(); i++) {
        const int e = order[i];
        next = std::max(next, i);  // it falls behind when the buffers run out; a read for an expert that is done would never be collected
        const int32_t * list = c->h_list + from[e];
        const int uses = from[e + 1] - from[e];
        read_on();
        if (const int s = c->cache.find(il, e); s >= 0) {
            expert_part(c, il, c->pool[xc] + s * size, list, uses);
            continue;
        }
        int b;
        while ((b = r.find(key(e))) < 0) {  // not started: all buffers were taken, or it lost its slot a moment ago
            if (r.start(key(e)) >= 0) { c->st.missed++, r.submit(); continue; }
            if (!c->held.empty()) { free_oldest(); continue; }
            if (r.in_flight) { if (r.wait(c->err) == -2) return false; continue; }
            int last = -1;                  // only reads for later: give the last one up
            for (int i = 0; i < r.N_BUF; i++) if (r.b[i].st == r.LANDED && (last < 0 || r.b[i].key > r.b[last].key)) last = i;
            if (last < 0) { c->err = "no read buffer left"; return false; }
            r.b[last].st = r.FREE;
        }
        while (r.b[b].st == r.READING) {
            const auto t = std::chrono::steady_clock::now();
            if (r.wait(c->err) == -2) return false;
            c->st.wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        }
        expert_part(c, il, (const uint8_t *) r.mem[b], list, uses);
        if (const int s = c->cache.admit(il, e); s >= 0) CU(cudaMemcpyAsync(c->pool[xc] + s * size, r.mem[b], size, cudaMemcpyHostToDevice, c->s));
        r.b[b].st = r.HELD;
        CU(cudaEventRecord(c->ev_buf[b], c->s));
        c->held.push_back(b);
    }
    return true;
}

// Reads for the next layer while this one's dense part runs: a big batch needs nearly every expert, the often used first.
static void read_ahead(q4o_ctx * c, int il) {
    expert_reader & r = c->reader;
    std::vector<std::pair<float, int>> want;
    for (int e = 0; e < N_EXPERT; e++) if (c->cache.find(il, e) < 0) want.push_back({-c->cache.score_now(il * N_EXPERT + e), e});
    std::sort(want.begin(), want.end());
    for (size_t i = 0; i < want.size() && i < 16; i++) if (r.start(il * N_EXPERT + want[i].second) < 0) break;
    r.submit();
}

static bool chunk(q4o_ctx * c, const int32_t * tok, int n, const float * res_in, float * res_out, int left) {  // left: tokens after this chunk
    const layer_range r = c->layers;
    const batch_mem & b = c->b;
    CU(cudaStreamSynchronize(c->s));
    c->reader.release();
    c->held.clear();
    *c->h_pos = c->n_past;
    c->hist.insert(c->hist.end(), tok, tok + n);
    c->rows.resize(std::min(c->rows.size(), (size_t) c->n_past));
    std::vector<uint8_t> emb, grams;
    if (!res_in) {
        emb.resize(n * ROW_BYTES);
        if (!c->tables.embeddings(tok, n, emb.data())) { c->err = "cannot read the token embeddings"; return false; }
    }
    std::future<bool> ple_read;
    if (r.has(PLE_LAYER)) {
        grams.resize(n * ROW_BYTES);
        ple_read = std::async(std::launch::async, [&] { return c->tables.ple(c->hist.data(), (int) c->hist.size(), n, grams.data()); });
    }
    const auto upload = [&](const std::vector<uint8_t> & raw, int t, int m) {
        CU(cudaStreamSynchronize(c->s));  // h_rows is free again
        for (int i = 0; i < m; i++) q_dequant_row(Q_IQ4_NL, raw.data() + (t + i) * ROW_BYTES, c->h_rows + i * N_EMBD, N_EMBD);
        CU(cudaMemcpyAsync(b.x, c->h_rows, (size_t) m * N_EMBD * sizeof(float), cudaMemcpyHostToDevice, c->s));
    };
    if (res_in) CU(cudaMemcpy(b.res, res_in, (size_t) n * HC * sizeof(float), cudaMemcpyHostToDevice));

    for (int il = r.first; il <= r.last; il++) {
        if (il == PLE_LAYER && !ple_read.get()) { c->err = "cannot read the PLE table"; return false; }
        for (int t = 0; t < n; t += GROUP) {
            const span at{c->h_pos, t, std::min(GROUP, n - t)};
            if (il == r.first && !res_in) upload(emb, t, at.n), k_spread(b.x, b.res + (size_t) t * HC, c->s, at.n);
            if (il == PLE_LAYER) upload(grams, t, at.n);
            dense_part(c, il, at, il == PLE_LAYER ? b.x : nullptr);
        }
        const auto t = std::chrono::steady_clock::now();
        CU(cudaStreamSynchronize(c->s));
        c->st.sync_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        if (!experts(c, il, n)) return false;
        k_hc_combine(b.res, b.out, b.inject, b.res, c->s, n);
        if (il < r.last && n >= SLICE) read_ahead(c, il + 1);
        if (c->on_batch) c->on_batch(il, b.res, n);
    }
    if (c->h_past) {  // the last MTP_WINDOW residuals of the whole prefill go to the board that guesses
        const int total = n + left, first = std::max(0, total - MTP_WINDOW);  // counted from this chunk's first token
        if (first < n) {
            uint16_t * to = c->h_past + (size_t) (1 + c->past_n) * HC;
            k_halves(b.res + (size_t) first * HC, to, (size_t) (n - first) * HC, c->s);
            c->past_n += n - first;
        }
        if (!left) k_halves(b.res + (size_t) (n - 1) * HC, c->h_last, HC, c->s);
        CU(cudaStreamSynchronize(c->s));
    }
    if (res_out) CU(cudaMemcpy(res_out, b.res, (size_t) n * HC * sizeof(float), cudaMemcpyDeviceToHost));
    c->rows.insert(c->rows.end(), tok, tok + n);
    c->n_past += n;
    c->st.tokens += n;
    c->st.bytes = c->reader.bytes, c->st.busy_ms = c->reader.busy_ms;
    return true;
}

bool q4o_prefill(q4o_ctx * c, const int32_t * tok, int n, float * logits, const float * res_in, float * res_out) {
    const layer_range r = c->layers;
    const bool ask = c->far && !res_in;
    if (n < 1 || n > c->n_ctx - c->n_past) { c->err = std::to_string(n) + " more tokens do not fit the context of " + std::to_string(c->n_ctx); return false; }
    if ((res_in || ask) == r.has(0)) { c->err = r.has(0) ? "layer 0 takes no residual" : "a range after layer 0 needs a residual"; return false; }
    if (logits && !r.has(N_LAYER - 1)) { c->err = "logits need layer 39"; return false; }
    for (int i = 0; i < n; i++) if (tok[i] < 0 || tok[i] >= N_VOCAB) { c->err = "no token " + std::to_string(tok[i]); return false; }
    const int most = ask && n < SHORT_PROMPT ? std::min(SHORT_CHUNK, c->b.chunk) : c->b.chunk;
    const auto size = [&](int at) { return std::min(most, n - at); };
    // Two boards: the other one gets every chunk now and is always one ahead; its residual arrives while this board computes
    for (int at = 0; ask && at < n; at += size(at)) if (!c->far->ask(M_BATCH, c->n_past + at, tok + at, (size_t) size(at) * 4)) { c->err = c->far->err; return false; }
    const int start = c->n_past;
    c->past_n = 0;
    if (ask && c->h_past && c->last_at == start - 1) std::copy_n(c->h_last, HC, c->h_past);
    std::future<bool> coming;
    const auto receive = [&](int at, float * to) { coming = std::async(std::launch::async, [=, f = c->far, bytes = (size_t) size(at) * HC * sizeof(float)] { return f->answer(M_RESIDUAL, to, bytes); }); };
    if (ask) receive(0, c->h_res[0]);
    for (int at = 0, k = 0; at < n; k ^= 1) {
        const int m = size(at);
        const float * in = res_in ? res_in + (size_t) at * HC : nullptr;
        if (ask) {
            const auto t = std::chrono::steady_clock::now();
            if (!coming.get()) { c->err = c->far->err; return false; }
            c->st.far_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
            in = c->h_res[k];
            if (at + m < n) receive(at + m, c->h_res[k ^ 1]);
        }
        if (!chunk(c, tok + at, m, in, res_out ? res_out + (size_t) at * HC : nullptr, n - at - m)) {
            c->cache.init(c->n_slots);  // some slots may have been promised and not filled
            if (coming.valid()) coming.get();
            return false;
        }
        at += m;
        if (at == n && logits) q4o_batch_logits(c, m - 1, logits);
        if (at < n && c->on_chunk && !c->on_chunk()) {
            if (ask) coming.get(), q4o_reset(c);  // the other board is ahead
            return true;
        }
    }
    if (ask && c->h_past) {
        const bool joined = start > 0 && c->last_at == start - 1 && c->past_n == n;  // the one before makes the rows go on from those that are there
        c->last_at = c->n_past - 1, c->last_sent = -1;
        if (!c->far->tell(M_PAST, c->n_past - c->past_n - joined, c->h_past + (joined ? 0 : HC), (size_t) (c->past_n + joined) * HC * 2)) { c->err = c->far->err; return false; }
    }
    return true;
}

void q4o_batch_logits(q4o_ctx * c, int t, float * logits) {
    CU(cudaMemcpyAsync(c->res, c->b.res + (size_t) t * HC, HC * sizeof(float), cudaMemcpyDeviceToDevice, c->s));
    q4o_head(c, logits);
}
