#include "ref.h"
#include "quant_ref.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

static float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static float silu(float x) { return x * sigmoid(x); }

void ref_quant(const float * x, float * xq, int n) {
    for (int b = 0; b < n; b += 32) {
        float amax = 0;
        for (int i = b; i < b + 32; i++) amax = std::max(amax, std::fabs(x[i]));
        const float scale = amax / 127.0f, kept = (float) (_Float16) scale;  // the block stores the scale as a half
        for (int i = b; i < b + 32; i++) xq[i] = amax == 0 ? 0 : kept * (float) (int8_t) std::round(x[i] / scale);
    }
}

void ref_matvec(const mat & m, const float * x, float * y) {
    const size_t row_bytes = q_row_bytes(m.type, m.n_in);
    const bool quant = m.type != Q_F32 && m.type != Q_BF16;
    std::vector<float> xq(x, x + m.n_in);
    if (quant) ref_quant(x, xq.data(), m.n_in);
    std::vector<int> nz;  // most inputs of the unit tests are zeros
    for (int i = 0; i < m.n_in; i++) if (xq[i] != 0) nz.push_back(i);
#pragma omp parallel
    {
        std::vector<float> row(m.n_in);
#pragma omp for
        for (int r = 0; r < m.n_out; r++) {
            const float * w = (const float *) (m.p + r * row_bytes);
            if (m.type != Q_F32) q_dequant_row(m.type, w, row.data(), m.n_in), w = row.data();
            double s = 0;
            if ((int) nz.size() < m.n_in / 8) {
                for (const int i : nz) s += (double) w[i] * xq[i];
            } else {
#pragma omp simd reduction(+ : s)
                for (int i = 0; i < m.n_in; i++) s += (double) w[i] * xq[i];
            }
            y[r] = (float) s;
        }
    }
}

// y = x / sqrt(mean(x^2) + eps)
static void rms_norm(const float * x, float * y, int n, float eps = RMS_EPS) {
    double s = 0;
    for (int i = 0; i < n; i++) s += (double) x[i] * x[i];
    const float r = (float) (1 / std::sqrt(s / n + eps));
    for (int i = 0; i < n; i++) y[i] = x[i] * r;
}

// one norm per residual stream, then the 8192 weights
static std::vector<float> stream_norm(const float * x, const float * w) {
    std::vector<float> y(N_HC * N_EMBD);
    for (int s = 0; s < N_HC; s++) rms_norm(x + s * N_EMBD, &y[s * N_EMBD], N_EMBD);
    for (int i = 0; i < N_HC * N_EMBD; i++) y[i] *= w[i];
    return y;
}

void ref_rope(float * x, int, int pos) {
    for (int i = 0; i < 32; i++) {
        const double th = pos * std::pow((double) ROPE_BASE, -i / 32.0);
        const float c = (float) std::cos(th), s = (float) std::sin(th), a = x[i], b = x[i + 32];
        x[i] = a * c - b * s;
        x[i + 32] = a * s + b * c;
    }
}

void ref_hc_mix(const hc_w & w, const float * res, float * mixed, float * inject) {
    const std::vector<float> xn = stream_norm(res, w.norm);
    std::vector<float> lo(w.down.n_out), gate(N_HC * N_EMBD);
    ref_matvec(w.down, xn.data(), lo.data());
    for (float & v : lo) v /= N_HC;
    if (inject) std::copy_n(&lo[HC_RANK], N_HC, inject);
    for (int i = 0; i < HC_RANK; i++) lo[i] = silu(lo[i]);
    ref_matvec(w.up, lo.data(), gate.data());
    for (int i = 0; i < N_EMBD; i++) {
        float m = 0;
        for (int s = 0; s < N_HC; s++) m += xn[s * N_EMBD + i] * sigmoid(gate[s * N_EMBD + i]);
        mixed[i] = m / N_HC;
    }
}

void ref_hc_combine(const float * res, const float * out, const float * inject, float * res_out) {
    for (int s = 0; s < N_HC; s++) {
        const float w = 2 * sigmoid(inject[s]);  // no injection is a plain residual add
        for (int i = 0; i < N_EMBD; i++) res_out[s * N_EMBD + i] = res[s * N_EMBD + i] + out[i] * w;
    }
}

void ref_ple(const ple_w & w, ref_state & st, const float * emb, const float * res, float * res_out) {
    constexpr int HC = N_HC * N_EMBD;
    st.ple.resize(9 * HC);
    std::vector<float> key(HC), value(N_EMBD), gated(HC);
    ref_matvec(w.key, emb, key.data());
    ref_matvec(w.value, emb, value.data());
    const std::vector<float> kn = stream_norm(key.data(), w.norm_key), qn = stream_norm(res, w.norm_query);
    for (int s = 0; s < N_HC; s++) {
        double dot = 0;
        for (int i = s * N_EMBD; i < (s + 1) * N_EMBD; i++) dot += (double) kn[i] * qn[i];
        const float v = (float) (dot / std::sqrt((double) N_EMBD));
        const float gate = sigmoid((float) ((v > 0) - (v < 0)) * std::sqrt(std::max(std::fabs(v), 1e-6f)));
        for (int i = 0; i < N_EMBD; i++) gated[s * N_EMBD + i] = value[i] * gate;
    }
    const std::vector<float> xn = stream_norm(gated.data(), w.norm_conv);
    for (int c = 0; c < HC; c++) {
        const auto tap = [&](int k) { float f; q_dequant_row(Q_F16, &w.conv[4 * c + k], &f, 1); return f; };
        const float y = tap(0) * st.ple[c] + tap(1) * st.ple[3 * HC + c] + tap(2) * st.ple[6 * HC + c] + tap(3) * xn[c];
        res_out[c] = res[c] + gated[c] + silu(y);
    }
    st.ple.erase(st.ple.begin(), st.ple.begin() + HC);
    st.ple.insert(st.ple.end(), xn.begin(), xn.end());
}

void ref_gdn(const gdn_w & w, ref_state & st, int il, const float * x, float * out) {
    constexpr int QKV = 8192, HEADS = 32, D = 128;
    std::vector<float> & hist = st.conv[il], & S = st.s[il];
    hist.resize(3 * QKV), S.resize(HEADS * D * D);
    std::vector<float> qkvz(w.qkvz.n_out), ba(2 * HEADS), c(QKV), o(HEADS * D);
    ref_matvec(w.qkvz, x, qkvz.data());
    ref_matvec(w.ba, x, ba.data());
    for (int i = 0; i < QKV; i++) {
        const float * t = w.conv + 4 * i;
        c[i] = silu(t[0] * hist[i] + t[1] * hist[QKV + i] + t[2] * hist[2 * QKV + i] + t[3] * qkvz[i]);
    }
    hist.erase(hist.begin(), hist.begin() + QKV);
    hist.insert(hist.end(), qkvz.begin(), qkvz.begin() + QKV);

    const float * z = &qkvz[QKV];
    for (int h = 0; h < HEADS; h++) {
        float q[D], k[D], y[D];
        rms_norm(&c[(h % 16) * D], q, D, RMS_EPS / D), rms_norm(&c[2048 + (h % 16) * D], k, D, RMS_EPS / D);
        for (int i = 0; i < D; i++) q[i] /= std::sqrt((float) D), k[i] /= std::sqrt((float) D);
        const float * v = &c[4096 + h * D];
        const float beta = sigmoid(ba[h]), g = std::exp(std::log1p(std::exp(ba[HEADS + h] + w.dt[h])) * w.a[h]);
        for (int col = 0; col < D; col++) {
            float * s = &S[(h * D + col) * D];  // one column, contiguous
            double kv = 0, a = 0;
            for (int i = 0; i < D; i++) kv += (double) s[i] * k[i];
            const float d = (v[col] - g * (float) kv) * beta;
            for (int i = 0; i < D; i++) s[i] = g * s[i] + k[i] * d, a += (double) s[i] * q[i];
            y[col] = (float) a / std::sqrt((float) D);
        }
        rms_norm(y, y, D);
        for (int i = 0; i < D; i++) o[h * D + i] = y[i] * w.norm[i] * sigmoid(z[h * D + i]);
    }
    ref_matvec(w.out, o.data(), out);
}

void ref_attn(const attn_w & w, ref_state & st, int il, int pos, const float * x, float * out, std::vector<int> * blocks, std::vector<float> * before) {
    constexpr int D = 256, IX = 128;
    std::vector<float> qg(w.q.n_out), k(2 * D), v(2 * D), o(16 * D), iq(4 * IX);
    ref_matvec(w.q, x, qg.data()), ref_matvec(w.k, x, k.data()), ref_matvec(w.v, x, v.data());

    // indexer: the mean of a block's 4 raw keys, normed, turned to the block's first position
    std::vector<float> & raw = st.raw[il], & pooled = st.pooled[il];
    raw.resize((pos + 1) * IX);
    ref_matvec(w.ix_k, x, &raw[pos * IX]);
    const int n_blocks = (pos + 1) / QSA_BLOCK;
    if ((pos + 1) % QSA_BLOCK == 0) {
        float m[IX] = {};
        for (int c = pos + 1 - QSA_BLOCK; c <= pos; c++) for (int i = 0; i < IX; i++) m[i] += raw[c * IX + i] / QSA_BLOCK;
        rms_norm(m, m, IX);
        for (int i = 0; i < IX; i++) m[i] *= w.ix_k_norm[i];
        ref_rope(m, IX, pos + 1 - QSA_BLOCK);
        ref_quant(m, m, IX);                    // as the engine keeps it
        pooled.insert(pooled.end(), m, m + IX);
    }
    std::vector<int> pick(n_blocks);
    std::iota(pick.begin(), pick.end(), 0);
    if (n_blocks > QSA_TOP) {
        ref_matvec(w.ix_q, x, iq.data());
        std::vector<float> score(n_blocks);
        for (int h = 0; h < 4; h++) {
            float * q = &iq[h * IX];
            rms_norm(q, q, IX);
            for (int i = 0; i < IX; i++) q[i] *= w.ix_q_norm[i];
            ref_rope(q, IX, pos);
            for (int b = 0; b < n_blocks; b++) {
                double s = 0;
                for (int i = 0; i < IX; i++) s += (double) q[i] * pooled[b * IX + i];
                score[b] += (float) (std::max(s, 0.0) / std::sqrt((double) IX));
            }
        }
        std::stable_sort(pick.begin(), pick.end(), [&](int a, int b) { return score[a] > score[b]; });
        pick.resize(QSA_TOP);
    }
    std::vector<int> cells;
    for (const int b : pick) for (int i = 0; i < QSA_BLOCK; i++) cells.push_back(b * QSA_BLOCK + i);
    for (int c = n_blocks * QSA_BLOCK; c <= pos; c++) cells.push_back(c);
    if (blocks) *blocks = pick;

    std::vector<float> & K = st.k[il], & V = st.v[il];
    for (int h = 0; h < 2; h++) {
        float * kh = &k[h * D];
        rms_norm(kh, kh, D);
        for (int i = 0; i < D; i++) kh[i] *= w.k_norm[i];
        ref_rope(kh, D, pos);
    }
    ref_quant(k.data(), k.data(), 2 * D), ref_quant(v.data(), v.data(), 2 * D);
    K.insert(K.end(), k.begin(), k.end()), V.insert(V.end(), v.begin(), v.end());
#pragma omp parallel for
    for (int h = 0; h < 16; h++) {
        float q[D];
        const float * gate = &qg[h * 2 * D + D];
        rms_norm(&qg[h * 2 * D], q, D);
        for (int i = 0; i < D; i++) q[i] *= w.q_norm[i];
        ref_rope(q, D, pos);
        const size_t kv = h / 8 * D;
        std::vector<double> s(cells.size()), y(D);
        for (size_t c = 0; c < cells.size(); c++) for (int i = 0; i < D; i++) s[c] += (double) q[i] * (float) K[cells[c] * 2 * D + kv + i] / 16;
        const double top = *std::max_element(s.begin(), s.end());
        double z = 0;
        for (double & a : s) z += a = std::exp(a - top);
        for (size_t c = 0; c < cells.size(); c++) for (int i = 0; i < D; i++) y[i] += s[c] / z * (float) V[cells[c] * 2 * D + kv + i];
        for (int i = 0; i < D; i++) o[h * D + i] = (float) y[i] * sigmoid(gate[i]);
    }
    ref_matvec(w.out, o.data(), out);
    if (before) *before = o;
}

void ref_router(const float * logits, int32_t ids[N_USED], float w[N_USED]) {
    const float top = *std::max_element(logits, logits + N_EXPERT);
    double z = 0, sum = 0;
    for (int i = 0; i < N_EXPERT; i++) z += std::exp((double) logits[i] - top);
    std::vector<int32_t> o(N_EXPERT);
    std::iota(o.begin(), o.end(), 0);
    std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    for (int k = 0; k < N_USED; k++) ids[k] = o[k], w[k] = (float) (std::exp((double) logits[o[k]] - top) / z), sum += w[k];
    for (int k = 0; k < N_USED; k++) w[k] /= (float) std::max(sum, 6.103515625e-5);
}

// down(silu(gate x) * up x)
static std::vector<float> ffn(const mat & gate, const mat & up, const mat & down, const float * x) {
    std::vector<float> g(N_FF), u(N_FF), y(N_EMBD);
    ref_matvec(gate, x, g.data()), ref_matvec(up, x, u.data());
    for (int i = 0; i < N_FF; i++) g[i] = silu(g[i]) * u[i];
    ref_matvec(down, g.data(), y.data());
    return y;
}

void ref_moe(const moe_w & w, int xclass, const uint8_t * const rec[N_USED], const float weight[N_USED], const float * x, float * out) {
    const expert_rec & r = EXPERT_REC[xclass];
    const uint32_t tg = EXPERT_TYPE[xclass][0], td = EXPERT_TYPE[xclass][1];
    const std::vector<float> sh = ffn(w.gate, w.up, w.down, x);
    float g;
    ref_matvec(w.shexp_gate, x, &g);
    for (int i = 0; i < N_EMBD; i++) out[i] = sh[i] * sigmoid(g);
    for (int k = 0; k < N_USED; k++) {
        const std::vector<float> y = ffn({tg, rec[k], N_EMBD, N_FF}, {tg, rec[k] + r.up_off, N_EMBD, N_FF}, {td, rec[k] + r.down_off, N_FF, N_EMBD}, x);
        for (int i = 0; i < N_EMBD; i++) out[i] += weight[k] * y[i];
    }
}

void ref_mtp(const mtp_w & w, ref_state & st, int pos0, int pos, const float * emb, const float * h, float * logits, int32_t * ids_out) {
    constexpr int HC = N_HC * N_EMBD, D = 256;
    std::vector<float> e(N_EMBD), hn(HC), in(2 * N_EMBD), res(HC), mixed(N_EMBD), out(N_EMBD), inj(N_HC);
    rms_norm(emb, e.data(), N_EMBD), rms_norm(h, hn.data(), HC);  // one norm over all four streams
    for (int i = 0; i < N_EMBD; i++) e[i] *= w.enorm[i];
    for (int i = 0; i < HC; i++) hn[i] *= w.hnorm[i];
    for (int s = 0; s < N_HC; s++) {
        std::copy(e.begin(), e.end(), in.begin()), std::copy_n(&hn[s * N_EMBD], N_EMBD, &in[N_EMBD]);
        ref_matvec(w.eh_proj, in.data(), &res[s * N_EMBD]);
    }
    ref_hc_mix(w.l.hc[0], res.data(), mixed.data(), inj.data());

    // attention over the window, all of it: no selection
    const attn_w & a = w.l.attn;
    std::vector<float> qg(a.q.n_out), k(2 * D), v(2 * D), o(16 * D);
    ref_matvec(a.k, mixed.data(), k.data()), ref_matvec(a.v, mixed.data(), v.data());
    for (int j = 0; j < 2; j++) {
        rms_norm(&k[j * D], &k[j * D], D);
        for (int i = 0; i < D; i++) k[j * D + i] *= a.k_norm[i];
        ref_rope(&k[j * D], D, pos);
    }
    ref_quant(k.data(), k.data(), 2 * D), ref_quant(v.data(), v.data(), 2 * D);
    st.k[0].insert(st.k[0].end(), k.begin(), k.end()), st.v[0].insert(st.v[0].end(), v.begin(), v.end());
    if (!logits) return;
    ref_matvec(a.q, mixed.data(), qg.data());
    const int from = std::max(0, pos + 1 - pos0 - MTP_WINDOW), n = pos + 1 - pos0;
#pragma omp parallel for
    for (int j = 0; j < 16; j++) {
        float q[D];
        rms_norm(&qg[j * 2 * D], q, D);
        for (int i = 0; i < D; i++) q[i] *= a.q_norm[i];
        ref_rope(q, D, pos);
        const size_t kv = j / 8 * D;
        std::vector<double> s(n), y(D);
        double top = -INFINITY, z = 0;
        for (int c = from; c < n; c++) {
            for (int i = 0; i < D; i++) s[c] += (double) q[i] * (float) st.k[0][c * 2 * D + kv + i] / 16;
            top = std::max(top, s[c]);
        }
        for (int c = from; c < n; c++) z += s[c] = std::exp(s[c] - top);
        for (int c = from; c < n; c++) for (int i = 0; i < D; i++) y[i] += s[c] / z * (float) st.v[0][c * 2 * D + kv + i];
        for (int i = 0; i < D; i++) o[j * D + i] = (float) y[i] * sigmoid(qg[j * 2 * D + D + i]);
    }
    ref_matvec(a.out, o.data(), out.data());
    ref_hc_combine(res.data(), out.data(), inj.data(), res.data());

    ref_hc_mix(w.l.hc[1], res.data(), mixed.data(), inj.data());
    float lg[N_EXPERT], weight[N_USED];
    int32_t ids[N_USED];
    const uint8_t * rec[N_USED];
    ref_matvec(w.l.moe.router, mixed.data(), lg);
    ref_router(lg, ids, weight);
    for (int i = 0; i < N_USED; i++) rec[i] = w.experts + (size_t) ids[i] * EXPERT_REC[MTP_XCLASS].size;
    if (ids_out) std::copy_n(ids, N_USED, ids_out);
    ref_moe(w.l.moe, MTP_XCLASS, rec, weight, mixed.data(), out.data());
    ref_hc_combine(res.data(), out.data(), inj.data(), res.data());
    ref_hc_mix(w.head, res.data(), mixed.data(), nullptr);
    ref_matvec(w.output, mixed.data(), logits);
}
