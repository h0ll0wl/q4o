// Small pieces the block kernels share.
#pragma once
#include "quant.cuh"

DEV float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
DEV float silu(float x) { return x * sigmoid(x); }

// the sum of v over a block of 256 threads, on every thread
DEV float block_sum(float v, float * shared8) {
    float a[1] = {v};
    v = warp_sums(a);
    if ((threadIdx.x & 31) == 0) shared8[threadIdx.x >> 5] = v;
    __syncthreads();
    v = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) v += shared8[i];
    __syncthreads();
    return v;
}
