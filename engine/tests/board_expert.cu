// board_expert [PACK]: the fused expert kernels on real experts, against double-precision sums of the CPU dequantizers.
#include "board_util.h"
#include "kernels.h"
#include "quant_ref.h"
#include <algorithm>
#include <numeric>
#include <random>

static float scale_of(const q8_1 & b) { float f; q_dequant_row(Q_F16, &b.d, &f, 1); return f; }
static std::vector<double> values(const std::vector<q8_1> & q) {
    std::vector<double> v;
    for (const q8_1 & b : q) for (int8_t i : b.qs) v.push_back((double) scale_of(b) * i);
    return v;
}
// y = W x for one matrix of a record
static std::vector<double> matvec(uint32_t type, const uint8_t * w, int n_in, int n_out, const double * x) {
    std::vector<double> y(n_out);
    std::vector<float> row(n_in);
    for (int r = 0; r < n_out; r++) {
        q_dequant_row(type, w + r * q_row_bytes(type, n_in), row.data(), n_in);
        y[r] = std::inner_product(row.begin(), row.end(), x, 0.0);
    }
    return y;
}

int main(int argc, char ** argv) {
    REQUIRE(watchdog_start(300));
    expert_source src(argc > 1 ? argv[1] : q4o_data("qwen4.q4o").c_str());
    std::mt19937 rng(1);
    std::normal_distribution<float> normal;
    const uint32_t TYPES[3][2] = {{Q_IQ3_XXS, Q_IQ3_S}, {Q_IQ4_XS, Q_Q4_K}, {Q_IQ3_S, Q_IQ4_XS}};  // gate and up, down
    const int SLOTS = 20;
    for (int c = 0; c < 3; c++) {
        const int il = c == 0 ? 0 : c == 1 ? 24 : 32;
        const expert_rec rec = EXPERT_REC[c];
        REQUIRE(rec.up_off == N_FF * q_row_bytes(TYPES[c][0], N_EMBD));
        REQUIRE(rec.size - rec.down_off == N_EMBD * q_row_bytes(TYPES[c][1], N_FF));

        // 8 experts in scattered slots
        uint8_t * pool = dev_alloc<uint8_t>((size_t) SLOTS * rec.size), * host = (uint8_t *) dio_alloc((size_t) 8 * rec.size);
        std::vector<int32_t> slot = {3, 0, 19, 7, 11, 2, 16, 5};
        for (int k = 0; k < 8; k++) {
            src.read(il, rng() % N_EXPERT, host + (size_t) k * rec.size);
            CK(cudaMemcpy(pool + (size_t) slot[k] * rec.size, host + (size_t) k * rec.size, rec.size, cudaMemcpyHostToDevice));
        }
        std::vector<float> x(N_EMBD), w(8);
        for (float & v : x) v = normal(rng);
        for (float & v : w) v = std::exp(normal(rng));
        const float sum = std::accumulate(w.begin(), w.end(), 0.f);
        for (float & v : w) v /= sum;

        float * dx = dev_alloc<float>(N_EMBD), * dw = dev_alloc<float>(8), * acc = dev_alloc<float>(N_EMBD);
        q8_1 * dxq = dev_alloc<q8_1>(N_EMBD / 32), * act = dev_alloc<q8_1>(8 * N_FF / 32);
        int32_t * ds = dev_alloc<int32_t>(8);
        to_dev(dx, x); to_dev(dw, w); to_dev(ds, slot);
        k_quant_q8_1(dx, dxq, N_EMBD, 0);
        const auto xq = values(to_host(dxq, N_EMBD / 32));
        REQUIRE(rel_l2(xq.data(), x.data(), N_EMBD) < 1e-2);

        auto run = [&](const std::vector<int32_t> & s, bool add) {
            to_dev(ds, s);
            k_expert_gate_up(c, dxq, pool, ds, act, 0);
            k_expert_down_sum(c, act, pool, ds, dw, acc, add, 0);
            return to_host(acc, N_EMBD);
        };
        const auto got = run(slot, false);
        const auto got_act = to_host(act, 8 * N_FF / 32);
        const auto aq = values(got_act);

        std::vector<double> ref(N_EMBD);
        double worst = 0;
        for (int k = 0; k < 8; k++) {
            const uint8_t * e = host + (size_t) k * rec.size;
            const auto g = matvec(TYPES[c][0], e, N_EMBD, N_FF, xq.data());
            const auto u = matvec(TYPES[c][0], e + rec.up_off, N_EMBD, N_FF, xq.data());
            for (int i = 0; i < N_FF; i++) {  // within half a quantization step, plus the decoders' truncation
                const double a = g[i] / (1 + std::exp(-g[i])) * u[i], step = scale_of(got_act[(k * N_FF + i) / 32]);
                worst = std::max(worst, (std::fabs(aq[k * N_FF + i] - a) - 0.5 * step) / (127 * step));
            }
            const auto d = matvec(TYPES[c][1], e + rec.down_off, N_FF, N_EMBD, &aq[k * N_FF]);
            for (int i = 0; i < N_EMBD; i++) ref[i] += w[k] * d[i];
        }
        const double err = rel_l2(got.data(), ref.data(), N_EMBD);
        printf("  class %d: rel_l2 %.2e, activations off by at most %.2e of their block's largest\n", c, err, worst);
        REQUIRE(worst < 2e-3);
        REQUIRE(err <= 1e-3);

        // all skipped
        for (float v : run(std::vector<int32_t>(8, -1), false)) REQUIRE(v == 0);
        // a hits pass, then the misses added
        auto hits = slot, misses = slot;
        for (int k = 0; k < 8; k++) (k % 3 == 1 ? hits : misses)[k] = -1;
        run(hits, false);
        const auto two = run(misses, true);
        REQUIRE(rel_l2(two.data(), got.data(), N_EMBD) <= 1e-6);
        for (void * p : {(void *) pool, (void *) dx, (void *) dw, (void *) acc, (void *) dxq, (void *) act, (void *) ds}) CK(cudaFree(p));
        free(host);
    }
    printf("board_expert: 3 classes OK, lowest MemAvailable %d MiB\n", watchdog_low_mib());
}
