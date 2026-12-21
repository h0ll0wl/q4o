// The MTP layer on the GPU: guesses the token after the one just picked, so that the board with the first layers can start on it.
// One full attention layer over a window, with all its experts in memory: a guess is a single graph and needs nothing from the host.
#include "forward.h"
#include "quant_ref.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CU(x) do { if (const cudaError_t e_ = (x); e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(1); } } while (0)
constexpr int HC = N_HC * N_EMBD;

mtp_ctx::~mtp_ctx() {
    if (graph) cudaGraphExecDestroy(graph);
    if (h_emb) cudaFreeHost(h_emb);
}

size_t mtp_place(mtp_ctx & m, uint8_t * base) {
    size_t at = 0;
    const auto take = [&](auto *& p, size_t n) { p = (std::remove_reference_t<decltype(p)>) (base + at), at += (n * sizeof *p + 255) / 256 * 256; };
    take(m.kv, (size_t) MTP_WINDOW * KV_ROW), take(m.cells, QSA_CELLS + 256), take(m.ids, N_USED), take(m.res, HC), take(m.logits, N_DRAFT);
    return at;
}

static void quant_gemv(q4o_ctx * c, const mat & m, const float * x, float * y) {
    k_quant_q8_1(x, c->xq, m.n_in, c->s);
    k_gemv_q(m, c->xq, y, c->s);
}

static void launch(q4o_ctx * c) {  // all scratch is the single token path's, which is idle now
    mtp_ctx & m = *c->mtp;
    const layer_w & w = m.w.l;
    const attn_w & a = w.attn;
    const span pos{m.h_pos}, seen{m.h_pos + 1};
    k_mtp_join(m.h_emb, m.h_h, m.w.enorm, m.w.hnorm, c->b.xn, c->s);
    batch_gemm(c, m.w.eh_proj, c->b.xn, 2 * N_EMBD, N_HC, m.res);

    hc_mix(c, w.hc[0], m.res, c->mixed, c->inject);
    k_quant_q8_1(c->mixed, c->xq, N_EMBD, c->s);
    k_gemv_q(a.q, c->xq, c->big, c->s);
    k_gemv_q(a.k, c->xq, c->low, c->s);
    k_norm_rope(c->low, 256, a.k_norm, 256, 2, pos, false, c->t1, c->s);
    k_gemv_q(a.v, c->xq, c->t2, c->s);
    k_kv_store(c->t1, c->t2, m.kv, pos, c->s, MTP_WINDOW);
    k_norm_rope(c->big, 512, a.q_norm, 256, 16, pos, false, c->t0, c->s);
    k_attention(c->t0, m.kv, m.cells, seen, c->big + 256, c->score, c->o, c->s);
    quant_gemv(c, a.out, c->o, c->out);
    k_hc_combine(m.res, c->out, c->inject, m.res, c->s);

    hc_mix(c, w.hc[1], m.res, c->mixed, c->inject);
    k_quant_q8_1(c->mixed, c->xq_ffn, N_EMBD, c->s);
    k_gemv_f(w.moe.router, c->mixed, c->gate, c->s);
    k_router_top8(c->gate, m.ids, c->weight, c->s);
    k_expert_gate_up(MTP_XCLASS, c->xq_ffn, m.w.experts, m.ids, c->act, c->s);  // expert e is in slot e
    k_gemv_q(w.moe.gate, c->xq_ffn, c->t0, c->s);
    k_gemv_q(w.moe.up, c->xq_ffn, c->t1, c->s);
    k_glu(c->t0, c->t1, c->t2, c->s);
    quant_gemv(c, w.moe.down, c->t2, c->t0);
    k_gemv_f(w.moe.shexp_gate, c->mixed, c->t1, c->s);
    k_expert_down_sum(MTP_XCLASS, c->act, m.w.experts, m.ids, c->weight, c->out, false, c->s);
    k_add_gated(c->out, c->t0, c->t1, c->s);
    k_hc_combine(m.res, c->out, c->inject, m.res, c->s);

    hc_mix(c, m.w.head, m.res, c->mixed, nullptr);
    quant_gemv(c, m.w.output, c->mixed, m.logits);
}

void mtp_ready(q4o_ctx * c, bool graphs) {
    mtp_ctx & m = *c->mtp;
    CU(cudaHostAlloc(&m.h_emb, ((size_t) MTP_GROUP * (N_EMBD + HC / 2) + N_DRAFT + 64) * 4, 0));  // one allocation, four uses
    m.h_h = (uint16_t *) (m.h_emb + MTP_GROUP * N_EMBD);
    m.h_logits = m.h_emb + (size_t) MTP_GROUP * (N_EMBD + HC / 2);
    m.h_pos = (int *) (m.h_logits + N_DRAFT);
    if (!graphs) return;
    cudaGraph_t g;
    CU(cudaStreamBeginCapture(c->s, cudaStreamCaptureModeThreadLocal));
    launch(c);
    CU(cudaStreamEndCapture(c->s, &g));
    CU(cudaGraphInstantiate(&m.graph, g, 0));
    CU(cudaGraphDestroy(g));
}

static bool embeddings(q4o_ctx * c, const int32_t * tok, int n) {
    uint8_t raw[MTP_GROUP * ROW_BYTES];
    if (!c->tables.embeddings(tok, n, raw)) { c->err = "cannot read the token embeddings"; return false; }
    for (int i = 0; i < n; i++) q_dequant_row(Q_IQ4_NL, raw + i * ROW_BYTES, c->mtp->h_emb + i * N_EMBD, N_EMBD);
    return true;
}

void mtp_rows(q4o_ctx * c, int from, int to) {
    mtp_ctx & m = *c->mtp;
    m.from = from, m.to = to;
    int32_t cells[MTP_WINDOW];  // with fewer rows than the window the first so many count
    for (int i = 0; i < MTP_WINDOW; i++) cells[i] = (from + i) % MTP_WINDOW;
    CU(cudaStreamSynchronize(c->s));
    CU(cudaMemcpy(m.cells, cells, sizeof cells, cudaMemcpyHostToDevice));
}

static void start_at(q4o_ctx * c, int pos) {  // rows up to pos are there, or they begin here
    if (c->mtp->to != pos || c->mtp->to == c->mtp->from) mtp_rows(c, pos, pos);
}

bool mtp_past(q4o_ctx * c, int from, int n, const uint16_t * h) {
    mtp_ctx & m = *c->mtp;
    if (from < 0 || n < 0 || (size_t) from + n >= c->hist.size() + 1) { c->err = "residuals of positions that are not there"; return false; }
    if (n > MTP_WINDOW) h += (size_t) (n - MTP_WINDOW) * HC, from += n - MTP_WINDOW, n = MTP_WINDOW;
    if ((size_t) from + n == c->hist.size()) n--;  // the last one belongs to the token to come
    const batch_mem & b = c->b;
    const layer_w & w = m.w.l;
    if (n > 0) start_at(c, from + 1);
    for (int i = 0; i < n; i += MTP_GROUP) {
        const int k = std::min(MTP_GROUP, n - i);
        CU(cudaStreamSynchronize(c->s));  // the buffers are free again
        if (!embeddings(c, c->hist.data() + from + 1 + i, k)) return false;
        memcpy(m.h_h, h + (size_t) i * HC, (size_t) k * HC * 2);
        *m.h_pos = from + 1 + i;
        const span at{m.h_pos, 0, k};
        k_mtp_join(m.h_emb, m.h_h, m.w.enorm, m.w.hnorm, b.xn, c->s, k);
        batch_gemm(c, m.w.eh_proj, b.xn, 2 * N_EMBD, N_HC * k, b.t0);
        batch_hc_mix(c, w.hc[0], b.t0, b.x, b.inject, k);
        k_batch_quant(b.x, N_EMBD, N_EMBD, k, b.xq, c->s);
        k_gemm_q(w.attn.k, b.xq, nullptr, k, b.low, c->s);
        k_norm_rope(b.low, 256, w.attn.k_norm, 256, 2, at, false, b.t1, c->s);
        k_gemm_q(w.attn.v, b.xq, nullptr, k, b.t2, c->s);
        k_kv_store(b.t1, b.t2, m.kv, at, c->s, MTP_WINDOW);
        m.to = from + 1 + i + k;
    }
    CU(cudaStreamSynchronize(c->s));
    return true;
}

int32_t mtp_guess(q4o_ctx * c, int pos, int32_t token, const uint16_t * h, sample_cfg how) {
    mtp_ctx & m = *c->mtp;
    const auto t = std::chrono::steady_clock::now();
    const auto ms = [](const auto & a, const auto & b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    CU(cudaStreamSynchronize(c->s));
    const auto t1 = std::chrono::steady_clock::now();
    if (!embeddings(c, &token, 1)) return -1;
    const auto t2 = std::chrono::steady_clock::now();
    memcpy(m.h_h, h, HC * 2);
    if (m.to == pos + 1) m.to = pos;  // again, with the right token
    start_at(c, pos);
    m.to = pos + 1;
    m.h_pos[0] = pos, m.h_pos[1] = std::min(m.to - m.from, MTP_WINDOW) - 1;
    if (m.graph) CU(cudaGraphLaunch(m.graph, c->s));
    else launch(c);
    CU(cudaMemcpyAsync(m.h_logits, m.logits, N_DRAFT * sizeof(float), cudaMemcpyDeviceToHost, c->s));
    CU(cudaStreamSynchronize(c->s));
    const auto t3 = std::chrono::steady_clock::now();
    const int32_t row = sample(m.h_logits, N_DRAFT, how, c->err);
    const auto t4 = std::chrono::steady_clock::now();
    c->st.draft_part_ms[0] += ms(t, t1), c->st.draft_part_ms[1] += ms(t1, t2), c->st.draft_part_ms[2] += ms(t2, t3), c->st.draft_part_ms[3] += ms(t3, t4);
    c->st.guessed++, c->st.draft_ms += ms(t, t4);
    return row < 0 ? -1 : draft_token(row);
}
