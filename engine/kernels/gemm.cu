// Matrix products for many tokens at once. A block takes 4 rows of the matrix, unpacks them once into shared memory, whatever their
// format, and then goes over all tokens: the weights are read from memory once per launch, the inputs stay in the cache.
#include "quant.cuh"
#include <cstdio>
#include <cstdlib>

// 32 weights in their natural order: the value is f * (i[0] for the first 16, i[1] for the rest) * w - m
struct w32 { int w[8]; int i[2]; float f, m; };
template <uint32_t T> constexpr bool SPLIT = T == Q_Q6_K;
template <uint32_t T> constexpr bool MINS = T == Q_Q4_K;

template <uint32_t T> DEV w32 unpack32(const uint8_t * row, int g, const uint32_t * grid) {
    const int ib = g & 7;
    w32 o = {};
    if constexpr (T == Q_IQ3_XXS) {
        const uint8_t * b = row + (g >> 3) * 98;
        const uint32_t q[2] = {(uint32_t) load_b2(b + 2 + 8 * ib), (uint32_t) load_b2(b + 6 + 8 * ib)}, aux = load_b2(b + 66 + 4 * ib);
        for (int l = 0; l < 4; l++) {
            uint32_t s = (aux >> (7 * l)) & 127;
            s = (s ^ (__popc(s) & 1) << 7) * 0x01010101;
            const uint32_t i2 = q[l >> 1] >> (16 * (l & 1));
            o.w[2 * l] = apply_signs(grid[i2 & 255], s, 0x08040201);
            o.w[2 * l + 1] = apply_signs(grid[(i2 >> 8) & 255], s, 0x80402010);
        }
        o.f = half_at(b) * 0.25f * (2 * (int) (aux >> 28) + 1);  // exact: no rounding of half steps as in dot32
    } else if constexpr (T == Q_IQ3_S) {
        const uint8_t * b = row + (g >> 3) * 110;
        const uint32_t q[2] = {(uint32_t) load_b2(b + 2 + 8 * ib), (uint32_t) load_b2(b + 6 + 8 * ib)}, qh = b[66 + ib], signs = load_b2(b + 74 + 4 * ib);
        for (int l = 0; l < 4; l++) {
            const uint32_t s = ((signs >> (8 * l)) & 255) * 0x01010101, i2 = q[l >> 1] >> (16 * (l & 1));
            o.w[2 * l] = apply_signs(grid[(i2 & 255) | ((qh << (8 - 2 * l)) & 256)], s, 0x08040201);
            o.w[2 * l + 1] = apply_signs(grid[((i2 >> 8) & 255) | ((qh << (7 - 2 * l)) & 256)], s, 0x80402010);
        }
        o.f = half_at(b) * (1 + 2 * ((b[106 + ib / 2] >> (4 * (ib & 1))) & 15));
    } else if constexpr (T == Q_IQ4_XS) {
        const uint8_t * b = row + (g >> 3) * 136;
        const int2 head = *(const int2 *) b;
        for (int j = 0; j < 4; j++) {
            const int2 v = iq4nl_values(((const int *) (b + 8 + 16 * ib))[j]);
            o.w[j] = v.x, o.w[j + 4] = v.y;
        }
        o.f = half_bits(head.x & 0xffff) * ((int) ((((uint32_t) head.y >> (4 * ib)) & 15) | ((((uint32_t) head.x >> 16 >> (2 * ib)) & 3) << 4)) - 32);
    } else if constexpr (T == Q_Q8_0) {
        const uint8_t * b = row + g * 34;
        for (int j = 0; j < 8; j++) o.w[j] = load_b2(b + 2 + 4 * j);
        o.f = half_at(b);
    } else if constexpr (T == Q_Q6_K) {
        const uint8_t * b = row + (g >> 3) * 210;
        const int m = ib & 3, half = ib >> 2;
        const uint8_t * ql = b + 64 * half + 32 * (m & 1), * qh = b + 128 + 32 * half;
        for (int j = 0; j < 8; j++) {
            const uint32_t v = (((uint32_t) load_b2(ql + 4 * j) >> (4 * (m >> 1))) & 0x0f0f0f0f) | ((((uint32_t) load_b2(qh + 4 * j) >> (2 * m)) & 0x03030303) << 4);
            o.w[j] = __vsub4(v, 0x20202020);
        }
        const int8_t * sc = (const int8_t *) b + 192 + 2 * ib;
        o.i[0] = sc[0], o.i[1] = sc[1];
        o.f = half_at(b + 208);
    } else {
        static_assert(T == Q_Q4_K);
        const uint8_t * b = row + (g >> 3) * 144;
        const int p = ib >> 1, hi = ib & 1, sh = 16 * (p & 1);
        const uint4 head = *(const uint4 *) b;
        for (int j = 0; j < 8; j++) o.w[j] = (((const uint32_t *) (b + 16 + 32 * p))[j] >> (4 * hi)) & 0x0f0f0f0f;
        const uint32_t s0 = (head.y >> sh) & 0xffff, s2 = (head.z >> sh) & 0xffff, s4 = (head.w >> sh) & 0xffff;
        const uint32_t sc = p >= 2 ? (s4 & 0x0f0f)        | ((s0 & 0xc0c0) >> 2) : s0 & 0x3f3f;
        const uint32_t mn = p >= 2 ? ((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2) : s2 & 0x3f3f;
        o.f = half_bits(head.x & 0xffff) * ((sc >> (8 * hi)) & 255);
        o.m = half_bits(head.x >> 16) * ((mn >> (8 * hi)) & 255);
    }
    return o;
}

template <uint32_t T, int N_IN>
static __global__ void gemm_q_kernel(const uint8_t * __restrict__ W, int row_bytes, const int8_t * __restrict__ xq, const float * __restrict__ xd, const float * __restrict__ xs,
                                     const int32_t * __restrict__ list, int n_tok, int n_out, float * __restrict__ y) {
    constexpr int NG = N_IN / 32, PART = NG < 32 ? NG : 32, TOKS = PART / 4;  // a part of a warp does 4 rows x TOKS tokens
    __shared__ int4 w[4][NG][2];
    __shared__ float f[4][NG], m[MINS<T> ? 4 : 1][MINS<T> ? NG : 1];
    __shared__ int i2[SPLIT<T> ? 4 : 1][SPLIT<T> ? NG : 1][2];
    __shared__ uint32_t grid[GRID_N<T> ? GRID_N<T> : 1];
    const int row0 = blockIdx.x * 4;
    load_grid<T>(grid);
    for (int i = threadIdx.x; i < 4 * NG; i += blockDim.x) {
        const int r = i / NG, g = i % NG;
        const w32 o = unpack32<T>(W + (size_t) (row0 + r) * row_bytes, g, grid);
        w[r][g][0] = make_int4(o.w[0], o.w[1], o.w[2], o.w[3]), w[r][g][1] = make_int4(o.w[4], o.w[5], o.w[6], o.w[7]);
        f[r][g] = o.f;
        if constexpr (MINS<T>) m[r][g] = o.m;
        if constexpr (SPLIT<T>) i2[r][g][0] = o.i[0], i2[r][g][1] = o.i[1];
    }
    __syncthreads();
    const int lane = threadIdx.x % PART, step = blockDim.x / PART * TOKS;
    for (int t0 = threadIdx.x / PART * TOKS; t0 < n_tok; t0 += step) {
        float a[4 * TOKS] = {};
        int tok[TOKS];
        for (int t = 0; t < TOKS; t++) {
            const int k = min(t0 + t, n_tok - 1);
            tok[t] = list ? list[k] / N_USED : k;
        }
        for (int g = lane; g < NG; g += PART) {
            int4 w0[4], w1[4];
            float fr[4], mr[4];
            int ir[4][2];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                w0[r] = w[r][g][0], w1[r] = w[r][g][1], fr[r] = f[r][g];
                if constexpr (MINS<T>) mr[r] = m[r][g];
                if constexpr (SPLIT<T>) ir[r][0] = i2[r][g][0], ir[r][1] = i2[r][g][1];
            }
#pragma unroll
            for (int t = 0; t < TOKS; t++) {
                const int4 * x = (const int4 *) (xq + (size_t) tok[t] * N_IN) + 2 * g;
                const int4 x0 = x[0], x1 = x[1];
                const float d = xd[(size_t) tok[t] * NG + g];
                float s = 0;
                if constexpr (MINS<T>) s = xs[(size_t) tok[t] * NG + g];
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    int p = dp4a(w0[r].w, x0.w, dp4a(w0[r].z, x0.z, dp4a(w0[r].y, x0.y, dp4a(w0[r].x, x0.x, 0))));
                    if constexpr (SPLIT<T>) p = p * ir[r][0] + ir[r][1] * dp4a(w1[r].w, x1.w, dp4a(w1[r].z, x1.z, dp4a(w1[r].y, x1.y, dp4a(w1[r].x, x1.x, 0))));
                    else p = dp4a(w1[r].w, x1.w, dp4a(w1[r].z, x1.z, dp4a(w1[r].y, x1.y, dp4a(w1[r].x, x1.x, p))));
                    a[4 * t + r] += (float) p * (fr[r] * d);
                    if constexpr (MINS<T>) a[4 * t + r] -= mr[r] * s;
                }
            }
        }
        const float v = warp_sums<PART>(a);  // token = lane / 4, row = lane % 4
        const int t = t0 + (lane >> 2);
        if (t < n_tok) y[(size_t) t * n_out + row0 + (lane & 3)] = v;
    }
}

template <uint32_t T, int N_IN> static void gemm_q(const mat & w, const batch_q & x, const int32_t * list, int n, float * y, cudaStream_t s) {
    gemm_q_kernel<T, N_IN><<<w.n_out / 4, 256, 0, s>>>(w.p, (int) q_row_bytes(T, N_IN), x.q, x.d, x.s, list, n, w.n_out, y);
}

void k_gemm_q(const mat & w, const batch_q & x, const int32_t * list, int n, float * y, cudaStream_t s) {
    switch (w.type * 10000 + w.n_in) {
#define CASE(T, N) case T * 10000 + N: return gemm_q<T, N>(w, x, list, n, y, s)
#define WIDTHS(T) CASE(T, 256); CASE(T, 512); CASE(T, 2048); CASE(T, 4096); CASE(T, 8192)
        WIDTHS(Q_Q8_0); WIDTHS(Q_Q6_K); WIDTHS(Q_Q4_K); WIDTHS(Q_IQ4_XS); WIDTHS(Q_IQ3_S); WIDTHS(Q_IQ3_XXS);
#undef WIDTHS
#undef CASE
    }
    fprintf(stderr, "k_gemm_q: no kernel for type %u with %d inputs\n", w.type, w.n_in);
    exit(1);
}

// a warp per 32 values. x: n rows, `stride` floats apart, of which the first n_in count
static __global__ void batch_quant_kernel(const float * __restrict__ x, int stride, int n_in, int n, int8_t * __restrict__ q, float * __restrict__ d, float * __restrict__ sum) {
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, ng = n_in / 32, t = g / ng;
    if (t >= n) return;
    const float v = x[(size_t) t * stride + g % ng * 32 + lane];
    float top = fabsf(v);
#pragma unroll
    for (int k = 16; k > 0; k /= 2) top = fmaxf(top, __shfl_xor_sync(~0u, top, k));
    const float scale = top / 127.0f;
    const int i = top == 0.0f ? 0 : (int) roundf(v / scale);
    int s = i;
#pragma unroll
    for (int k = 16; k > 0; k /= 2) s += __shfl_xor_sync(~0u, s, k);
    q[(size_t) g * 32 + lane] = (int8_t) i;
    const float h = __half2float(__float2half(scale));  // as q8_1 stores it
    if (lane == 0) d[g] = h, sum[g] = h * s;
}
void k_batch_quant(const float * x, int stride, int n_in, int n, const batch_q & o, cudaStream_t s) {
    batch_quant_kernel<<<(int) (((size_t) n * n_in / 32 + 7) / 8), 256, 0, s>>>(x, stride, n_in, n, o.q, o.d, o.s);
}

template <bool BF16>  // a block takes 4 rows, a warp 4 tokens at a time
static __global__ void gemm_f_kernel(const void * __restrict__ w, const float * __restrict__ x, int n_in, int n_out, int n, float * __restrict__ y) {
    const int lane = threadIdx.x & 31, row0 = blockIdx.x * 4;
    for (int t0 = (threadIdx.x >> 5) * 4; t0 < n; t0 += blockDim.x / 8) {
        float a[16] = {};
        for (int i = lane; i < n_in / 4; i += 32) {
            float4 v[4];
#pragma unroll
            for (int t = 0; t < 4; t++) v[t] = ((const float4 *) (x + (size_t) min(t0 + t, n - 1) * n_in))[i];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                const size_t at = (size_t) min(row0 + r, n_out - 1) * n_in / 4 + i;
                float4 u;
                if (BF16) {
                    const uint2 h = ((const uint2 *) w)[at];
                    u = make_float4(__uint_as_float(h.x << 16), __uint_as_float(h.x & 0xffff0000), __uint_as_float(h.y << 16), __uint_as_float(h.y & 0xffff0000));
                } else {
                    u = ((const float4 *) w)[at];
                }
#pragma unroll
                for (int t = 0; t < 4; t++) a[4 * t + r] += u.x * v[t].x + u.y * v[t].y + u.z * v[t].z + u.w * v[t].w;
            }
        }
        const float s = warp_sums(a);  // lane / 2 = 4 * token + row
        const int t = t0 + (lane >> 3), r = row0 + ((lane >> 1) & 3);
        if ((lane & 1) == 0 && t < n && r < n_out) y[(size_t) t * n_out + r] = s;
    }
}
void k_gemm_f(const mat & w, const float * x, int n, float * y, cudaStream_t s) {
    const int blocks = (w.n_out + 3) / 4;
    if (w.type == Q_BF16) gemm_f_kernel<true><<<blocks, 256, 0, s>>>(w.p, x, w.n_in, w.n_out, n, y);
    else if (w.type == Q_F32) gemm_f_kernel<false><<<blocks, 256, 0, s>>>(w.p, x, w.n_in, w.n_out, n, y);
    else { fprintf(stderr, "k_gemm_f: no decoder for type %u\n", w.type); exit(1); }
}

// out[token of entry i] += weight of entry i * y[i]. An entry is token * 8 + which of its 8 experts; no token twice in a list
static __global__ void scatter_kernel(const float * __restrict__ y, const int32_t * __restrict__ list, const float * __restrict__ weight, float * __restrict__ out) {
    const int e = list[blockIdx.y], i = blockIdx.x * 256 + threadIdx.x;
    out[(size_t) (e / N_USED) * N_EMBD + i] += weight[e] * y[(size_t) blockIdx.y * N_EMBD + i];
}
void k_scatter_add(const float * y, const int32_t * list, int n, const float * weight, float * out, cudaStream_t s) {
    scatter_kernel<<<dim3(N_EMBD / 256, n), 256, 0, s>>>(y, list, weight, out);
}
