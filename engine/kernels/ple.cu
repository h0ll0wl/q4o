// PLE: the n-gram embedding that enters the residual streams before layer 1.
#include "math.cuh"

static __global__ void ple_gate_kernel(const float * __restrict__ key, const float * __restrict__ query, const float * __restrict__ value, float * __restrict__ gated) {
    __shared__ float sh[8];
    const int t = threadIdx.x, at = blockIdx.x * N_EMBD + t;
    float s = 0;
    for (int i = 0; i < N_EMBD; i += 256) s += key[at + i] * query[at + i];
    s = block_sum(s, sh) / sqrtf((float) N_EMBD);
    const float gate = sigmoid((float) ((s > 0) - (s < 0)) * sqrtf(fmaxf(fabsf(s), 1e-6f)));
    for (int i = 0; i < N_EMBD; i += 256) gated[at + i] = value[blockIdx.x / N_HC * N_EMBD + t + i] * gate;
}
void k_ple_gate(const float * key, const float * query, const float * value, float * gated, cudaStream_t s, int n) { ple_gate_kernel<<<N_HC * n, 256, 0, s>>>(key, query, value, gated); }

// taps at t-9, t-6, t-3 and t; the slot of t-9 is the one that t takes over
static __global__ void ple_conv_kernel(const float * xn, float * hist, const int * at, const uint16_t * conv, const float * gated, const float * res, float * res_out) {
    const int pos = *at;
    constexpr int HC = N_HC * N_EMBD;
    const int c = blockIdx.x * 256 + threadIdx.x;
    float y = half_bits(conv[4 * c + 3]) * xn[c];
#pragma unroll
    for (int k = 0; k < 3; k++) y += half_bits(conv[4 * c + k]) * hist[(pos + 3 * k) % 9 * HC + c];
    hist[pos % 9 * HC + c] = xn[c];
    res_out[c] = res[c] + gated[c] + silu(y);
}
void k_ple_conv(const float * xn, float * hist, const int * pos, const uint16_t * conv, const float * gated, const float * res, float * res_out, cudaStream_t s) {
    ple_conv_kernel<<<N_HC * N_EMBD / 256, 256, 0, s>>>(xn, hist, pos, conv, gated, res, res_out);
}

// n tokens, the first at *pos + add: earlier ones come from the batch itself, or from hist for the first 9
static __global__ void ple_conv_n_kernel(const float * __restrict__ xn, const float * __restrict__ hist, int pos, const int * at, const uint16_t * __restrict__ conv, const float * __restrict__ gated,
                                         const float * res, float * res_out) {
    constexpr int HC = N_HC * N_EMBD;
    const int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    pos += *at + t;
    float y = half_bits(conv[4 * c + 3]) * xn[(size_t) t * HC + c];
#pragma unroll
    for (int k = 0; k < 3; k++) {
        const int back = 9 - 3 * k;
        y += half_bits(conv[4 * c + k]) * (t >= back ? xn[(size_t) (t - back) * HC + c] : hist[(pos + 3 * k) % 9 * HC + c]);
    }
    res_out[(size_t) t * HC + c] = res[(size_t) t * HC + c] + gated[(size_t) t * HC + c] + silu(y);
}
static __global__ void ple_keep_kernel(const float * __restrict__ xn, float * __restrict__ hist, int pos, const int * at, int n) {  // the last 9 of them
    constexpr int HC = N_HC * N_EMBD;
    const int c = blockIdx.x * 256 + threadIdx.x;
    for (int t = max(0, n - 9); t < n; t++) hist[(*at + pos + t) % 9 * HC + c] = xn[(size_t) t * HC + c];
}
void k_ple_conv_n(const float * xn, float * hist, const span & at, const uint16_t * conv, const float * gated, const float * res, float * res_out, cudaStream_t s) {
    ple_conv_n_kernel<<<dim3(N_HC * N_EMBD / 256, at.n), 256, 0, s>>>(xn, hist, at.add, at.pos, conv, gated, res, res_out);
    ple_keep_kernel<<<N_HC * N_EMBD / 256, 256, 0, s>>>(xn, hist, at.add, at.pos, at.n);
}
