// Gated DeltaNet: a short convolution, then one step of the delta rule per head. The lane layout of the delta kernel (4 state
// columns per warp, 8 lanes each) is ggml's gated_delta_net.cu (MIT, see THIRD_PARTY.md).
#include "math.cuh"

static __global__ void gdn_conv_kernel(const float * __restrict__ qkv, const float * hist, float * hist_out, const float * __restrict__ conv, float * __restrict__ c) {
    constexpr int N = 8192;
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float4 t = ((const float4 *) conv)[i];
    const float h0 = hist[i], h1 = hist[N + i], h2 = hist[2 * N + i], x = qkv[i];
    c[i] = silu(t.x * h0 + t.y * h1 + t.z * h2 + t.w * x);
    hist_out[i] = h1, hist_out[N + i] = h2, hist_out[2 * N + i] = x;  // raw, not activated
}
void k_gdn_conv(const float * qkv, const float * hist, float * hist_out, const float * conv, float * c, cudaStream_t s) { gdn_conv_kernel<<<8192 / 256, 256, 0, s>>>(qkv, hist, hist_out, conv, c); }

DEV float rms_scale128(const float * row) {
    const float4 x = ((const float4 *) row)[threadIdx.x & 31];
    float a[1] = {x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w};
    return rsqrtf(warp_sums(a) / 128 + RMS_EPS / 128) / sqrtf(128.0f);
}

// c: q (16 heads x 128) | k (16 x 128) | v (32 x 128). blockIdx.x = head, blockIdx.y = 16 of its columns
static __global__ void gdn_delta_kernel(const float * __restrict__ c, const float * __restrict__ ba, const float * __restrict__ dt, const float * __restrict__ a,
                                        const float * S, float * S_out, float * __restrict__ o) {
    const int h = blockIdx.x, lane = threadIdx.x & 31, l = lane & 7;
    const int col = blockIdx.y * 16 + (threadIdx.x >> 5) * 4 + (lane >> 3);
    const float * q = c + (h & 15) * 128, * k = c + 2048 + (h & 15) * 128;  // 32 value heads share 16 query and key heads
    const float qs = rms_scale128(q), ks = rms_scale128(k), v = c[4096 + h * 128 + col];
    const float beta = sigmoid(ba[h]), alpha = ba[32 + h] + dt[h];
    const float g = expf((alpha > 20.0f ? alpha : log1pf(expf(alpha))) * a[h]);
    const float * s = S + (h * 128 + col) * 128;
    float * to = S_out + (h * 128 + col) * 128;
    float sr[16], kr[16], acc[1] = {0};
#pragma unroll
    for (int r = 0; r < 16; r++) {
        sr[r] = s[r * 8 + l], kr[r] = k[r * 8 + l] * ks;
        acc[0] += sr[r] * kr[r];
    }
    const float d = (v - g * warp_sums<8>(acc)) * beta;
    acc[0] = 0;
#pragma unroll
    for (int r = 0; r < 16; r++) {
        to[r * 8 + l] = sr[r] = g * sr[r] + kr[r] * d;
        acc[0] += sr[r] * (q[r * 8 + l] * qs);  // the output reads the updated state
    }
    const float y = warp_sums<8>(acc) / sqrtf(128.0f);
    if (l == 0) o[h * 128 + col] = y;
}
void k_gdn_delta(const float * c, const float * ba, const float * dt, const float * a, const float * S, float * S_out, float * o, cudaStream_t s) {
    gdn_delta_kernel<<<dim3(32, 8), 128, 0, s>>>(c, ba, dt, a, S, S_out, o);
}

static __global__ void gdn_gate_kernel(const float * __restrict__ o, const float * __restrict__ norm, const float * __restrict__ z, float * __restrict__ y) {  // a warp per head
    const int lane = threadIdx.x & 31, at = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 128;
    o += (size_t) blockIdx.y * 4096, y += (size_t) blockIdx.y * 4096, z += (size_t) blockIdx.y * 12288;
    const float4 x = ((const float4 *) (o + at))[lane];
    float a[1] = {x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w};
    const float r = rsqrtf(warp_sums(a) / 128 + RMS_EPS);
#pragma unroll
    for (int i = lane; i < 128; i += 32) y[at + i] = o[at + i] * r * norm[i] * sigmoid(z[at + i]);
}
void k_gdn_gate(const float * o, const float * norm, const float * z, float * y, cudaStream_t s, int n) { gdn_gate_kernel<<<dim3(8, n), 128, 0, s>>>(o, norm, z, y); }

// --- n tokens at once. qkvz: n x 12288
static __global__ void gdn_conv_n_kernel(const float * __restrict__ qkvz, const float * __restrict__ hist, const float * __restrict__ conv, float * __restrict__ c) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    const float4 w = ((const float4 *) conv)[i];
    float x[4];  // oldest first
#pragma unroll
    for (int k = 0; k < 4; k++) x[k] = t + k >= 3 ? qkvz[(size_t) (t + k - 3) * 12288 + i] : hist[(t + k) * 8192 + i];
    c[(size_t) t * 8192 + i] = silu(w.x * x[0] + w.y * x[1] + w.z * x[2] + w.w * x[3]);
}
static __global__ void gdn_keep_kernel(const float * __restrict__ qkvz, float * __restrict__ hist, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    for (int k = 0; k < 3; k++) hist[k * 8192 + i] = n + k >= 3 ? qkvz[(size_t) (n + k - 3) * 12288 + i] : hist[(n + k) * 8192 + i];
}
static __global__ void gdn_unit_kernel(float * c) {  // q and k to unit length, a warp per head
    const int lane = threadIdx.x & 31;
    float4 * row = (float4 *) (c + (size_t) blockIdx.y * 8192 + (blockIdx.x * 8 + (threadIdx.x >> 5)) * 128);
    const float s = rms_scale128((const float *) row);
    const float4 x = row[lane];
    row[lane] = make_float4(x.x * s, x.y * s, x.z * s, x.w * s);
}
// The columns of the state do not depend on each other: each stays in registers for all n tokens.
static __global__ void gdn_delta_n_kernel(const float * __restrict__ c, const float * __restrict__ ba, const float * __restrict__ dt, const float * __restrict__ a, int n,
                                          float * __restrict__ S, float * __restrict__ o) {
    const int h = blockIdx.x, lane = threadIdx.x & 31, l = lane & 7;
    const int col = blockIdx.y * 16 + (threadIdx.x >> 5) * 4 + (lane >> 3);
    float4 * s = (float4 *) (S + (h * 128 + col) * 128) + l;
    float4 sr[4];
#pragma unroll
    for (int r = 0; r < 4; r++) sr[r] = s[r * 8];
    for (int t = 0; t < n; t++) {
        const float4 * q = (const float4 *) (c + (size_t) t * 8192 + (h & 15) * 128) + l, * k = q + 512;
        const float v = c[(size_t) t * 8192 + 4096 + h * 128 + col], beta = sigmoid(ba[t * 64 + h]), alpha = ba[t * 64 + 32 + h] + dt[h];
        const float g = expf((alpha > 20.0f ? alpha : log1pf(expf(alpha))) * a[h]);
        float4 kr[4];
        float acc[1] = {0};
#pragma unroll
        for (int r = 0; r < 4; r++) {
            kr[r] = k[r * 8];
            acc[0] += sr[r].x * kr[r].x + sr[r].y * kr[r].y + sr[r].z * kr[r].z + sr[r].w * kr[r].w;
        }
        const float d = (v - g * warp_sums<8>(acc)) * beta;
        acc[0] = 0;
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const float4 qr = q[r * 8];
            sr[r].x = g * sr[r].x + kr[r].x * d, sr[r].y = g * sr[r].y + kr[r].y * d, sr[r].z = g * sr[r].z + kr[r].z * d, sr[r].w = g * sr[r].w + kr[r].w * d;
            acc[0] += sr[r].x * qr.x + sr[r].y * qr.y + sr[r].z * qr.z + sr[r].w * qr.w;
        }
        const float y = warp_sums<8>(acc) / sqrtf(128.0f);
        if (l == 0) o[(size_t) t * 4096 + h * 128 + col] = y;
    }
#pragma unroll
    for (int r = 0; r < 4; r++) s[r * 8] = sr[r];
}
void k_gdn_n(const float * qkvz, float * hist, const float * conv, const float * ba, const float * dt, const float * a, float * S, float * c, float * o, int n, cudaStream_t s) {
    gdn_conv_n_kernel<<<dim3(8192 / 256, n), 256, 0, s>>>(qkvz, hist, conv, c);
    gdn_keep_kernel<<<8192 / 256, 256, 0, s>>>(qkvz, hist, n);
    gdn_unit_kernel<<<dim3(4, n), 256, 0, s>>>(c);
    gdn_delta_n_kernel<<<dim3(32, 8), 128, 0, s>>>(c, ba, dt, a, n, S, o);
}
