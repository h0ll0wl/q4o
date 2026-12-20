// Hyper-connections: 4 residual streams in place of one, mixed down to one block input and fed by one block output.
#include "math.cuh"

static __global__ void stream_norm_kernel(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ y) {  // a block per token and stream
    __shared__ float sh[8];
    const int at = blockIdx.x * N_EMBD + threadIdx.x;
    float s = 0;
    for (int i = 0; i < N_EMBD; i += 256) s += x[at + i] * x[at + i];
    const float r = rsqrtf(block_sum(s, sh) / N_EMBD + RMS_EPS);
    for (int i = 0; i < N_EMBD; i += 256) y[at + i] = x[at + i] * r * w[at % (N_HC * N_EMBD) + i];
}
void k_stream_norm(const float * x, const float * w, float * y, cudaStream_t s, int n) { stream_norm_kernel<<<N_HC * n, 256, 0, s>>>(x, w, y); }

static __global__ void hc_low_kernel(float * lo, int n_inject, float * inject) {
    const int i = threadIdx.x;
    lo += (size_t) blockIdx.x * (HC_RANK + n_inject), inject += blockIdx.x * n_inject;
    if (i < n_inject) inject[i] = lo[HC_RANK + i] / N_HC;
    lo[i] = silu(lo[i] / N_HC);
}
void k_hc_low(float * lo, int n_inject, float * inject, cudaStream_t s, int n) { hc_low_kernel<<<n, HC_RANK, 0, s>>>(lo, n_inject, inject); }

static __global__ void hc_mix_kernel(const float * __restrict__ xn, const float * __restrict__ gate, float * __restrict__ mixed) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    xn += (size_t) blockIdx.y * N_HC * N_EMBD, gate += (size_t) blockIdx.y * N_HC * N_EMBD, mixed += (size_t) blockIdx.y * N_EMBD;
    float m = 0;
#pragma unroll
    for (int s = 0; s < N_HC; s++) m += xn[s * N_EMBD + i] * sigmoid(gate[s * N_EMBD + i]);
    mixed[i] = m / N_HC;
}
void k_hc_mix(const float * xn, const float * gate, float * mixed, cudaStream_t s, int n) { hc_mix_kernel<<<dim3(N_EMBD / 256, n), 256, 0, s>>>(xn, gate, mixed); }

static __global__ void hc_combine_kernel(const float * res, const float * out, const float * inject, float * res_out) {
    const int i = blockIdx.x * 256 + threadIdx.x, st = blockIdx.y;
    const size_t t = blockIdx.z, at = (t * N_HC + st) * N_EMBD + i;
    res_out[at] = res[at] + out[t * N_EMBD + i] * (2 * sigmoid(inject[t * N_HC + st]));
}
void k_hc_combine(const float * res, const float * out, const float * inject, float * res_out, cudaStream_t s, int n) {
    hc_combine_kernel<<<dim3(N_EMBD / 256, N_HC, n), 256, 0, s>>>(res, out, inject, res_out);
}

static __global__ void spread_kernel(const float * x, float * res) {  // a token's embedding starts all its streams
    const int i = threadIdx.x + blockIdx.x * 256, t = blockIdx.y;
    for (int s = 0; s < N_HC; s++) res[((size_t) t * N_HC + s) * N_EMBD + i] = x[(size_t) t * N_EMBD + i];
}
void k_spread(const float * x, float * res, cudaStream_t s, int n) { spread_kernel<<<dim3(N_EMBD / 256, n), 256, 0, s>>>(x, res); }
