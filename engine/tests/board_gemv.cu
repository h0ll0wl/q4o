// board_gemv [PACK]: the matrix-vector kernels on real tensors, against the CPU reference.
#include "board_util.h"
#include "kernels.h"
#include "quant_ref.h"
#include "ref.h"
#include <chrono>
#include <random>

int main(int argc, char ** argv) {
    REQUIRE(watchdog_start(300));
    q4o_file f;
    std::string err;
    if (!q4o_open(argc > 1 ? argv[1] : q4o_data("qwen4.q4o").c_str(), f, err)) { printf("%s\n", err.c_str()); return 1; }
    std::mt19937 rng(1);
    std::normal_distribution<float> normal;
    const struct { int il; const char * name; } T[] = {{0, "hc_attn_up.weight"}, {0, "hc_attn_down_inject.weight"}, {0, "attn_qkv_gate.weight"}, {0, "ssm_out.weight"},
        {0, "ffn_up_shexp.weight"}, {0, "ffn_down_shexp.weight"}, {3, "attn_q.weight"}, {3, "indexer.q_proj.weight"}, {0, "ffn_gate_inp.weight"}, {-1, "output.weight"}};
    for (const auto & t : T) {
        const q4o_tensor * d = q4o_dense(f, t.il, t.name);
        REQUIRE(d);
        std::vector<uint8_t> w(d->bytes);
        REQUIRE(dio_read_range(f.dense_fd, w.data(), w.size(), f.dense_off + d->off));
        std::vector<float> x(d->ne0), want(d->ne1);
        for (float & v : x) v = normal(rng);
        ref_matvec({d->type, w.data(), (int) d->ne0, (int) d->ne1}, x.data(), want.data());
        uint8_t * dw = dev_alloc<uint8_t>(w.size());
        float * dx = dev_alloc<float>(x.size()), * dy = dev_alloc<float>(want.size());
        q8_1 * dq = dev_alloc<q8_1>(x.size() / 32);
        to_dev(dw, w), to_dev(dx, x);
        const mat m{d->type, dw, (int) d->ne0, (int) d->ne1};
        const bool quant = d->type != Q_F32 && (d->type != Q_BF16 || getenv("BF16_Q8"));  // BF16_Q8=1: BF16 dense weights against 8-bit activations
        const auto run = [&] { if (quant) k_quant_q8_1(dx, dq, m.n_in, 0), k_gemv_q(m, dq, dy, 0); else k_gemv_f(m, dx, dy, 0); };
        run();
        CK(cudaDeviceSynchronize());
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; i++) run();
        CK(cudaDeviceSynchronize());
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 20;
        const double e = rel_l2(to_host(dy, want.size()).data(), want.data(), want.size());
        printf("%-28s type %2u %5d x %6d  rel_l2 %.1e  %.1f GB/s\n", d->name, d->type, m.n_in, m.n_out, e, (double) w.size() / s / 1e9);
        REQUIRE(e <= (d->type == Q_BF16 && quant ? 2e-2 : quant ? 1e-3 : 1e-5));  // BF16_Q8: the activations rounded, the reference not
        for (void * p : {(void *) dw, (void *) dx, (void *) dy, (void *) dq}) CK(cudaFree(p));
    }
    printf("board_gemv: %zu tensors OK\n", std::size(T));
}
