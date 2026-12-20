// bench_expert [PACK]: time per layer of the expert kernels, 8 random slots out of a full 2560 MiB pool.
#include "board_util.h"
#include "kernels.h"
#include <random>

int main(int argc, char ** argv) {
    REQUIRE(watchdog_start(300));
    expert_source src(argc > 1 ? argv[1] : q4o_data("qwen4.q4o").c_str());
    const int REPS = 500, LAYERS[3] = {24, 8, 8}, FIRST[3] = {0, 24, 32};
    const size_t POOL = (size_t) 2560 << 20;
    std::mt19937 rng(1);
    for (int mapped = 0; mapped < 2; mapped++) {
        uint8_t * pool, * bounce;
        if (mapped) CK(cudaHostAlloc(&pool, POOL, cudaHostAllocMapped)); else CK(cudaMalloc(&pool, POOL));
        CK(cudaHostAlloc(&bounce, 4 << 20, 0));
        std::vector<float> x(N_EMBD), w(8, 0.125f);
        for (float & v : x) v = std::normal_distribution<float>()(rng);
        float * dx = dev_alloc<float>(N_EMBD), * dw = dev_alloc<float>(8), * acc = dev_alloc<float>(N_EMBD);
        q8_1 * dxq = dev_alloc<q8_1>(N_EMBD / 32), * act = dev_alloc<q8_1>(8 * N_FF / 32);
        int32_t * ds = dev_alloc<int32_t>(8 * REPS);
        to_dev(dx, x); to_dev(dw, w);
        double token = 0;
        for (int c = 0; c < 3; c++) {
            const int size = EXPERT_REC[c].size, n_slots = POOL / size;
            for (int s = 0; s < n_slots; s++) {
                src.read(FIRST[c] + s / N_EXPERT % LAYERS[c], s % N_EXPERT, bounce);
                CK(cudaMemcpy(pool + (size_t) s * size, bounce, size, cudaMemcpyDefault));
            }
            std::vector<int32_t> slot(8 * REPS);
            for (int32_t & s : slot) s = rng() % n_slots;
            to_dev(ds, slot);
            cudaEvent_t t[2];
            CK(cudaEventCreate(&t[0])); CK(cudaEventCreate(&t[1]));
            float us[4];
            for (int part = 0; part < 4; part++) {  // quantize x, gate+up, down, all three
                for (int i = -20; i < REPS; i++) {
                    const int32_t * s = ds + 8 * std::max(i, 0);
                    if (i == 0) CK(cudaEventRecord(t[0]));
                    if (part == 0 || part == 3) k_quant_q8_1(dx, dxq, N_EMBD, 0);
                    if (part == 1 || part == 3) k_expert_gate_up(c, dxq, pool, s, act, 0);
                    if (part == 2 || part == 3) k_expert_down_sum(c, act, pool, s, dw, acc, false, 0);
                }
                CK(cudaEventRecord(t[1])); CK(cudaEventSynchronize(t[1]));
                CK(cudaEventElapsedTime(&us[part], t[0], t[1]));
                us[part] *= 1000.f / REPS;
            }
            printf("%s class %d: quant %5.1f  gate_up %6.1f  down_sum %6.1f  layer %6.1f us  %5.1f GB/s\n", mapped ? "mapped" : "device",
                   c, us[0], us[1], us[2], us[3], 8.0 * size / us[3] / 1000);
            token += us[3] * LAYERS[c] / 1000;
        }
        printf("%s: %.2f ms/token\n", mapped ? "mapped" : "device", token);
        if (mapped) CK(cudaFreeHost(pool)); else CK(cudaFree(pool));
    }
    printf("lowest MemAvailable %d MiB\n", watchdog_low_mib());
}
