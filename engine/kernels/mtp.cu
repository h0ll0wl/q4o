// What only the MTP layer needs: its input, and residuals as halves for the trip to the board that has it.
#include "math.cuh"

static __global__ void mtp_join_kernel(const float * __restrict__ emb, const __half * __restrict__ h, const float * __restrict__ enorm, const float * __restrict__ hnorm, float * __restrict__ in) {
    constexpr int HC = N_HC * N_EMBD;
    __shared__ float sh[8];
    const int i0 = threadIdx.x;
    const size_t t = blockIdx.x;  // a block per token
    emb += t * N_EMBD, h += t * HC, in += t * 2 * HC;
    float e = 0, r = 0;
    for (int i = i0; i < N_EMBD; i += 256) e += emb[i] * emb[i];
    for (int i = i0; i < HC; i += 256) { const float v = __half2float(h[i]); r += v * v; }
    e = rsqrtf(block_sum(e, sh) / N_EMBD + RMS_EPS);
    r = rsqrtf(block_sum(r, sh) / HC + RMS_EPS);  // one norm over all four streams
    for (int s = 0; s < N_HC; s++) {
        for (int i = i0; i < N_EMBD; i += 256) {
            in[s * 2 * N_EMBD + i] = emb[i] * e * enorm[i];
            in[(s * 2 + 1) * N_EMBD + i] = __half2float(h[s * N_EMBD + i]) * r * hnorm[s * N_EMBD + i];
        }
    }
}
void k_mtp_join(const float * emb, const uint16_t * h, const float * enorm, const float * hnorm, float * in, cudaStream_t s, int n) {
    mtp_join_kernel<<<n, 256, 0, s>>>(emb, (const __half *) h, enorm, hnorm, in);
}

static __global__ void halves_kernel(const float * x, __half * y) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    y[i] = __float2half(x[i]);
}
void k_halves(const float * x, uint16_t * y, size_t n, cudaStream_t s) { halves_kernel<<<(int) (n / 256), 256, 0, s>>>(x, (__half *) y); }
