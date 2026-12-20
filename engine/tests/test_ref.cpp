// The reference on inputs whose answer is known without it.
#undef NDEBUG
#include "ple_hash.h"
#include "quant_ref.h"
#include "ref.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>

struct fmat {  // an F32 matrix to fill in
    std::vector<float> d;
    mat m;
    fmat(int n_in, int n_out) : d((size_t) n_in * n_out), m{Q_F32, (const uint8_t *) d.data(), n_in, n_out} {}
    float & at(int out, int in) { return d[(size_t) out * m.n_in + in]; }
};
static bool near(double a, double b, double tol = 1e-5) { return std::fabs(a - b) <= tol * (1 + std::fabs(b)); }
using vec = std::vector<float>;
constexpr int HC = N_HC * N_EMBD;

static void quant() {
    float x[32], y[32];
    for (int i = 0; i < 32; i++) x[i] = (float) (i - 4);   // largest is 27, scale 27/127
    ref_quant(x, y, 32);
    assert(near(y[31], 27, 1e-3) && std::fabs(y[5] - 1) <= 0.5 * 27 / 127 + 1e-3 && y[4] == 0 && y[5] != 1);
    memset(x, 0, sizeof x);
    ref_quant(x, y, 32);
    assert(y[0] == 0);
}

static void rope() {  // dot products depend on the distance only; dims from 64 on do not turn
    vec q(128), k(128);
    for (int i = 0; i < 128; i++) q[i] = std::sin(i), k[i] = std::cos(3 * i);
    const auto dot = [&](int p, int r) {
        vec a = q, b = k;
        ref_rope(a.data(), 128, p), ref_rope(b.data(), 128, r);
        assert(a[64] == q[64] && a[127] == q[127]);
        double s = 0;
        for (int i = 0; i < 128; i++) s += (double) a[i] * b[i];
        return s;
    };
    assert(near(dot(7, 2), dot(1005, 1000), 1e-3) && !near(dot(7, 2), dot(7, 3), 1e-3));
    vec a = q;
    ref_rope(a.data(), 128, 1);  // the first pair turns by 1 radian, the last by 1e7^(-31/32)
    assert(near(a[0], q[0] * std::cos(1.f) - q[32] * std::sin(1.f)) && near(a[32], q[0] * std::sin(1.f) + q[32] * std::cos(1.f)));
    const double th = std::pow(1e7, -31.0 / 32);
    assert(near(a[31], q[31] * std::cos(th) - q[63] * std::sin(th), 1e-6));
}

static void hc() {
    vec norm(HC, 1.f), res(HC), mixed(N_EMBD), inj(4), out(N_EMBD, 1.f), r2(HC);
    for (int s = 0; s < 4; s++) for (int i = 0; i < N_EMBD; i++) res[s * N_EMBD + i] = (float) (s + 1) * (i % 2 ? 1 : -1);
    fmat down(HC, 260), up(256, HC);
    down.at(256 + 2, 1) = 8;      // inject[2] = 8 * xn[1] / 4
    down.at(0, 1) = 4;            // lo[0] = xn[1] = 1
    up.at(N_EMBD + 5, 0) = 10;    // opens stream 1, channel 5
    ref_hc_mix({norm.data(), down.m, up.m}, res.data(), mixed.data(), inj.data());
    // each stream has RMS s+1, so xn = -1, 1, -1, ...; a closed gate is sigmoid(0) = 1/2
    assert(near(mixed[4], -0.5) && near(inj[2], 2) && inj[0] == 0);
    const double g = 1 / (1 + std::exp(-10 / (1 + std::exp(-1.0))));
    assert(near(mixed[5], (3 * 0.5 + g) / 4));
    ref_hc_combine(res.data(), out.data(), inj.data(), r2.data());
    assert(near(r2[0], res[0] + 1) && near(r2[2 * N_EMBD + 3], res[2 * N_EMBD + 3] + 2 / (1 + std::exp(-2.0))));
}

static void gdn() {
    fmat qkvz(N_EMBD, 12288), ba(N_EMBD, 64), out(4096, N_EMBD);
    vec conv(4 * 8192), a(32, -1.f), dt(32, -50.f), norm(128, 1.f), x(N_EMBD), y(N_EMBD);
    for (int c = 0; c < 8192; c++) conv[4 * c + 3] = 1;    // no delay
    qkvz.at(17 * 128 % 2048 + 3, 0) = 50;                  // q of head 1 (and 17): dim 3
    qkvz.at(2048 + 128 + 3, 0) = 50;                       // k of head 1: dim 3
    qkvz.at(4096 + 17 * 128 + 9, 0) = 30;                  // v of head 17: dim 9
    for (int i = 0; i < 128; i++) qkvz.at(8192 + 17 * 128 + i, 1) = 100;  // z of head 17 open
    ba.at(17, 1) = 100;                                    // beta = 1; alpha + dt = -50: nothing is forgotten
    out.at(5, 17 * 128 + 9) = 2, out.at(6, 17 * 128 + 8) = 2, out.at(7, 1 * 128 + 9) = 2;
    const gdn_w w{qkvz.m, ba.m, out.m, conv.data(), a.data(), dt.data(), norm.data()};
    ref_state st;
    x[0] = x[1] = 1;
    ref_gdn(w, st, 0, x.data(), y.data());
    // q and k are unit vectors e3, so S = e3 v^T and o = v / sqrt(128); the RMS norm makes the one value sqrt(128)
    assert(near(y[5], 2 * std::sqrt(128.0), 1e-3) && y[6] == 0 && y[7] == 0);
    assert(near(st.s[0][17 * 128 * 128 + 9 * 128 + 3], 30, 1e-3));   // column 9, row 3
    ref_gdn(w, st, 0, x.data(), y.data());                // the same key again: delta = v - kv = 0
    assert(near(st.s[0][17 * 128 * 128 + 9 * 128 + 3], 30, 1e-3));
    dt[17] = 1.f, a[17] = -0.5f;                           // forget, with beta = 0: S decays by exp(-softplus(1) / 2)
    x[1] = -1;
    ref_gdn(w, st, 0, x.data(), y.data());
    assert(near(st.s[0][17 * 128 * 128 + 9 * 128 + 3], 30 * std::exp(-0.5 * std::log1p(std::exp(1.0))), 1e-3));
    // the convolution's first tap sees the input of 3 steps ago, before the activation
    for (int c = 0; c < 8192; c++) conv[4 * c + 3] = 0, conv[4 * c] = 1;
    ref_state d;
    x[1] = 1;
    dt[17] = -50.f;
    for (int t = 0; t < 4; t++) {
        ref_gdn(w, d, 0, x.data(), y.data());
        x[0] = 0;
        assert(near(d.s[0][17 * 128 * 128 + 9 * 128 + 3], t == 3 ? 30 : 0, 1e-3));
    }
}

static void attn() {
    fmat q(N_EMBD, 8192), k(N_EMBD, 512), v(N_EMBD, 512), out(4096, N_EMBD), ik(N_EMBD, 128), iq(N_EMBD, 512);
    vec one(256, 1.f), x(N_EMBD), y(N_EMBD);
    // query head 9 (KV head 1) looks for dim 100 in the key; x[1] marks a key, x[2] is the value, x[0] asks
    q.at(9 * 512 + 100, 0) = 1, k.at(256 + 100, 1) = 1, v.at(256 + 7, 2) = 1;
    for (int i = 0; i < 256; i++) q.at(9 * 512 + 256 + i, 3) = 100;   // its gate
    iq.at(128 + 80, 0) = 1, ik.at(80, 1) = 1;                         // indexer head 1 finds the same keys
    out.at(0, 9 * 256 + 7) = 1, out.at(1, 2 * 256 + 7) = 1;
    const attn_w w{q.m, k.m, v.m, out.m, ik.m, iq.m, one.data(), one.data(), one.data(), one.data()};
    ref_state st;
    std::vector<int> blocks;
    const int N = 2100, AT = 41;
    for (int pos = 0; pos < N; pos++) {
        if (pos == 48) {  // nothing happens for a while: zeros in every cache
            pos = N - 1;
            st.k[3].resize(pos * 512), st.v[3].resize(pos * 512), st.raw[3].resize(pos * 128), st.pooled[3].resize(pos / 4 * 128);
        }
        std::fill(x.begin(), x.end(), 0.f);
        x[3] = 1;
        if (pos == AT) x[1] = 1, x[2] = 5;
        if (pos == N - 1) x[0] = 1;
        ref_attn(w, st, 3, pos, x.data(), y.data(), &blocks);
        if (pos == 0 || pos == 2 || pos == 3) assert((int) blocks.size() == (pos + 1) / 4);
    }
    // normed key and query have 16 in one dim: score 256/16 = 16 against 0 for the other 2047 selected cells
    assert((int) blocks.size() == 512 && blocks[0] == AT / 4);
    const double p = std::exp(16.0) / (std::exp(16.0) + 2047);
    assert(near(y[0], 5 * p, 1e-3) && near(y[1], 0));
}

static void router_and_moe() {
    vec lg(256);
    int32_t ids[8];
    float w[8];
    for (int i = 0; i < 7; i++) lg[10 * i] = (float) (20 - i);
    lg[200] = lg[100] = lg[150] = 5;       // a tie at places 8 to 10
    ref_router(lg.data(), ids, w);
    assert(ids[0] == 0 && ids[6] == 60 && ids[7] == 100);
    double s = 0;
    for (const float f : w) s += f;
    assert(near(s, 1) && near(w[0] / w[1], std::exp(1.0), 1e-4));

    // experts that are all zero (d = 0) leave the shared expert: down(silu(gate) * up) * sigmoid(g)
    fmat r(N_EMBD, 256), g(N_EMBD, 512), u(N_EMBD, 512), d(512, N_EMBD), sg(N_EMBD, 1);
    g.at(3, 0) = 2, u.at(3, 1) = 3, d.at(9, 3) = 1, sg.at(0, 0) = 1;
    const std::vector<uint8_t> zero(EXPERT_REC[0].size);
    const uint8_t * rec[8];
    for (auto & p : rec) p = zero.data();
    vec x(N_EMBD), y(N_EMBD);
    x[0] = 1, x[1] = 1;
    ref_moe({r.m, g.m, u.m, d.m, sg.m}, 0, rec, w, x.data(), y.data());
    assert(near(y[9], 2 / (1 + std::exp(-2.0)) * 3 / (1 + std::exp(-1.0))) && y[8] == 0);
}

static void ple(const std::string & dir) {
    // rows against make_fixture.py: "eos m0 m1 m2 | vocab.. | off.." then "n t.. | rows.."
    std::ifstream f(dir + "/ple_rows.txt");
    q4o_ple p{};
    f >> p.eos >> p.mult[0] >> p.mult[1] >> p.mult[2];
    for (auto & v : p.head_vocab) f >> v;
    for (auto & v : p.head_off) f >> v;
    int cases = 0;
    for (int n; f >> n; cases++) {
        std::vector<int32_t> h(n);
        uint32_t want[16], got[16];
        for (auto & t : h) f >> t;
        for (auto & r : want) f >> r;
        ple_rows(p, h.data(), n, got);
        assert(memcmp(want, got, sizeof got) == 0);
    }
    assert(cases == 10);

    fmat key(N_EMBD, HC), value(N_EMBD, N_EMBD);
    vec one(HC, 1.f), emb(N_EMBD), res(HC), out(HC);
    std::vector<uint16_t> conv(4 * HC);
    for (int c = 0; c < HC; c++) conv[4 * c + 2] = 0x3c00;   // 1.0 at t-3
    for (int i = 0; i < N_EMBD; i++) value.at(i, 0) = i % 2 ? 1 : -1;
    for (int i = 0; i < HC; i++) key.at(i, 0) = i % 2 ? 1 : -1, res[i] = i % 2 ? 2 : -2;
    const ple_w w{key.m, value.m, one.data(), one.data(), one.data(), conv.data()};
    ref_state st;
    // key and query agree: s = 2048 / sqrt(2048); gate = sigmoid(sqrt(s)); conv sees nothing before t = 3
    const double gate = 1 / (1 + std::exp(-std::sqrt(std::sqrt(2048.0))));
    for (int t = 0; t < 5; t++) {
        emb[0] = t == 0 ? 1 : 1e-3f;
        ref_ple(w, st, emb.data(), res.data(), out.data());
        const double x1 = t == 3 ? 1 : 0;   // the normed +-1 of step 0
        if (t == 0) assert(near(out[1], 2 + gate) && near(out[0], -2 - gate));
        if (t == 3) assert(near(out[1], 2 + 1e-3 * gate + x1 / (1 + std::exp(-x1)), 1e-3) && near(out[0], -2 - 1e-3 * gate - 1 / (1 + std::exp(1.0)), 1e-3));
    }
}

int main(int, char ** argv) {
    quant(), rope(), hc(), gdn(), attn(), router_and_moe(), ple(argv[1]);
    puts("test_ref OK");
}
