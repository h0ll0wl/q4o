// The routed experts of one layer in two launches: gate+up+GLU+quantize, then down+weighted sum.
// The loop structure (expert blocks, 4 rows per warp sharing one input load, FP32 sum over passes) follows warpgrid's
// qwen4_moe_q3_resident_* kernels (Apache-2.0, see THIRD_PARTY.md), changed to GGUF blocks and q8_1 inputs.
#include "qwen4.h"
#include "quant.cuh"

template <uint32_t T> constexpr int block_bytes = T == Q_IQ3_XXS ? 98 : T == Q_IQ3_S ? 110 : T == Q_IQ4_XS ? 136 : 144;

static __global__ void quant_kernel(const float * x, q8_1 * out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    quantize_warp(x[i], out + i / 32);
}

void k_quant_q8_1(const float * x, q8_1 * out, int n, cudaStream_t s) {
    const int threads = n % 256 == 0 ? 256 : 32;
    quant_kernel<<<n / threads, threads, 0, s>>>(x, out);
}

// blockIdx.x = expert, blockIdx.y = 32 rows; 8 warps x 4 rows, so a block makes exactly one q8_1 group
template <uint32_t T>
static __global__ void gate_up_kernel(const q8_1 * __restrict__ x, const uint8_t * __restrict__ slots, const int32_t * __restrict__ slot,
                                      uint32_t rec_bytes, uint32_t up_off, q8_1 * __restrict__ act) {
    const int s = slot[blockIdx.x];
    if (s < 0) return;
    __shared__ float vals[32];
    __shared__ uint32_t sgrid[GRID_N<T> ? GRID_N<T> : 1];
    load_grid<T>(sgrid);
    constexpr int ROW = N_EMBD / 256 * block_bytes<T>;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint8_t * gate = slots + (size_t) s * rec_bytes + (blockIdx.y * 32 + warp * 4) * ROW;
    const uint8_t * up = gate + up_off;

    float a[8] = {};  // gate rows 0-3, up rows 0-3
#pragma unroll
    for (int g = lane; g < N_EMBD / 32; g += 32) {
        const x32 xg = load_x<T>(x, g);
#pragma unroll
        for (int r = 0; r < 4; r++) {
            a[r]     += dot32<T>(gate + r * ROW, g, xg, sgrid);
            a[r + 4] += dot32<T>(up   + r * ROW, g, xg, sgrid);
        }
    }
    const float v = warp_sums(a);                                // lanes 0-15 gate, 16-31 up; row = (lane >> 2) & 3
    const float u = __shfl_xor_sync(~0u, v, 16);
    if (lane < 16 && (lane & 3) == 0) vals[warp * 4 + (lane >> 2)] = v / (1.0f + expf(-v)) * u;
    __syncthreads();
    if (warp == 0) quantize_warp(vals[lane], act + blockIdx.x * (N_FF / 32) + blockIdx.y);
}

// blockIdx.x = 16 rows, 4 warps x 4 rows. A row is 16 groups wide, so half a warp does expert k and the other half k+1.
template <uint32_t T>
static __global__ void down_sum_kernel(const q8_1 * __restrict__ act, const uint8_t * __restrict__ slots, const int32_t * __restrict__ slot,
                                       const float * __restrict__ w, uint32_t rec_bytes, uint32_t down_off, float * __restrict__ acc, bool add) {
    __shared__ uint32_t sgrid[GRID_N<T> ? GRID_N<T> : 1];
    load_grid<T>(sgrid);
    constexpr int ROW = N_FF / 256 * block_bytes<T>;
    const int lane = threadIdx.x & 31, g = lane & 15, row = blockIdx.x * 16 + (threadIdx.x >> 5) * 4;

    float a[4] = {};
    for (int k = lane >> 4; k < N_USED; k += 2) {
        const int s = slot[k];
        if (s < 0) continue;
        const uint8_t * down = slots + (size_t) s * rec_bytes + down_off + row * ROW;
        const x32 xg = load_x<T>(act + k * (N_FF / 32), g);
        const float wk = w[k];
#pragma unroll
        for (int r = 0; r < 4; r++) a[r] += wk * dot32<T>(down + r * ROW, g, xg, sgrid);
    }
    const float v = warp_sums(a);                                // row = lane >> 3
    if ((lane & 7) == 0) {
        float * out = acc + row + (lane >> 3);
        *out = add ? *out + v : v;
    }
}

template <uint32_t T> static void gate_up(const q8_1 * x, const uint8_t * slots, const int32_t * slot, const expert_rec & r, q8_1 * act, cudaStream_t s) {
    const dim3 grid(N_USED, N_FF / 32);
    gate_up_kernel<T><<<grid, 256, 0, s>>>(x, slots, slot, r.size, r.up_off, act);
}

void k_expert_gate_up(int c, const q8_1 * x, const uint8_t * slots, const int32_t * slot, q8_1 * act, cudaStream_t s) {
    const expert_rec & r = EXPERT_REC[c];
    if (c == 0) gate_up<Q_IQ3_XXS>(x, slots, slot, r, act, s);
    else if (c == 1) gate_up<Q_IQ4_XS>(x, slots, slot, r, act, s);
    else if (c == 2) gate_up<Q_IQ3_S>(x, slots, slot, r, act, s);
    else gate_up<Q_Q4_K>(x, slots, slot, r, act, s);
}

template <uint32_t T> static void down_sum(const q8_1 * act, const uint8_t * slots, const int32_t * slot, const float * w, const expert_rec & r, float * acc, bool add, cudaStream_t s) {
    down_sum_kernel<T><<<N_EMBD / 16, 128, 0, s>>>(act, slots, slot, w, r.size, r.down_off, acc, add);
}

void k_expert_down_sum(int c, const q8_1 * act, const uint8_t * slots, const int32_t * slot, const float * w, float * acc, bool add, cudaStream_t s) {
    const expert_rec & r = EXPERT_REC[c];
    if (c == 0) down_sum<Q_IQ3_S>(act, slots, slot, w, r, acc, add, s);
    else if (c == 1 || c == 3) down_sum<Q_Q4_K>(act, slots, slot, w, r, acc, add, s);
    else down_sum<Q_IQ4_XS>(act, slots, slot, w, r, acc, add, s);
}
