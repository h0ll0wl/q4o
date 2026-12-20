// The router's top 8 and the small steps around the experts.
#include "math.cuh"
#include <cfloat>

static __global__ void router_kernel(const float * __restrict__ logits, int32_t * __restrict__ ids, float * __restrict__ w) {
    __shared__ float p[N_EXPERT], top[N_USED], sh[8];
    const int t = threadIdx.x;
    logits += (size_t) blockIdx.x * N_EXPERT, ids += blockIdx.x * N_USED, w += blockIdx.x * N_USED;  // a block per token
    p[t] = logits[t];
    __syncthreads();
    float m = -INFINITY;
    for (int i = 0; i < N_EXPERT; i++) m = fmaxf(m, p[i]);
    __syncthreads();
    const float e = expf(logits[t] - m), z = block_sum(e, sh);
    const float v = isnan(e / z) ? -FLT_MAX : e / z;  // a NaN must not be picked twice
    p[t] = v;
    __syncthreads();
    int rank = 0;
    for (int i = 0; i < N_EXPERT; i++) rank += p[i] > v || (p[i] == v && i < t);
    if (rank < N_USED) ids[rank] = t, top[rank] = v;
    __syncthreads();
    if (t < N_USED) {
        float sum = 0;
        for (int k = 0; k < N_USED; k++) sum += top[k];
        w[t] = top[t] / fmaxf(sum, 6.103515625e-5f);
    }
}
void k_router_top8(const float * logits, int32_t * ids, float * w, cudaStream_t s, int n) { router_kernel<<<n, N_EXPERT, 0, s>>>(logits, ids, w); }

static __global__ void top_ids_kernel(const float * __restrict__ logits, float margin, int32_t * __restrict__ ids) {
    __shared__ float top[N_USED];
    const int t = threadIdx.x;
    const float v = logits[t];
    int rank = isnan(v) ? N_EXPERT : 0;
    for (int i = 0; i < N_EXPERT; i++) rank += logits[i] > v || (logits[i] == v && i < t);
    if (t < N_USED) ids[t] = -1, top[t] = INFINITY;
    __syncthreads();
    if (rank < N_USED) top[rank] = v;
    __syncthreads();
    if (rank < N_USED && v >= top[N_USED - 1] + margin) ids[rank] = t;
}
void k_top_ids(const float * logits, float margin, int32_t * ids, cudaStream_t s) { top_ids_kernel<<<1, N_EXPERT, 0, s>>>(logits, margin, ids); }

static __global__ void glu_kernel(const float * gate, const float * up, float * act) { const size_t i = (size_t) blockIdx.x * N_FF + threadIdx.x; act[i] = silu(gate[i]) * up[i]; }
void k_glu(const float * gate, const float * up, float * act, cudaStream_t s, int n) { glu_kernel<<<n, N_FF, 0, s>>>(gate, up, act); }

static __global__ void add_gated_kernel(float * y, const float * x, const float * logit) {
    const size_t i = (size_t) blockIdx.y * N_EMBD + blockIdx.x * 256 + threadIdx.x;
    y[i] += x[i] * sigmoid(logit[blockIdx.y]);
}
void k_add_gated(float * y, const float * x, const float * logit, cudaStream_t s, int n) { add_gated_kernel<<<dim3(N_EMBD / 256, n), 256, 0, s>>>(y, x, logit); }
