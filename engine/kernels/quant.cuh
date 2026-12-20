// Device decoders for GGUF blocks: the dot product of 32 weights with a q8_1 input, in integers.
// The math and its truncations are ggml's vec_dot_*_q8_1 (MIT, see THIRD_PARTY.md), vecdotq.cuh at 8ea3a8cca, regrouped so
// that the input is loaded once and reused over several rows.
#pragma once
#include <cuda_fp16.h>
#include "ggml_tables.h"
#include "kernels.h"
#include "quant_ref.h"

#define DEV static __device__ __forceinline__

DEV float half_at(const uint8_t * p) { return __half2float(*(const __half *) p); }
DEV float half_bits(uint16_t u) { return half_at((const uint8_t *) &u); }
DEV int load_b2(const uint8_t * p) { return ((const uint16_t *) p)[0] | ((const uint16_t *) p)[1] << 16; }  // IQ3 blocks are 2-byte aligned
// 8 bytes from a 2-byte aligned address with 3 loads of aligned words
DEV uint2 load8_b2(const uint8_t * p) {
    const uint32_t * a = (const uint32_t *) ((uintptr_t) p & ~(uintptr_t) 3);
    const uint32_t s = ((uintptr_t) p & 2) * 8, mid = a[1];
    return make_uint2(__funnelshift_r(a[0], mid, s), __funnelshift_r(mid, a[2], s));
}
DEV int dp4a(int a, int b, int c) { return __dp4a(a, b, c); }

// 32 input values as a lane needs them. For Q4_K the 32 belong to two q8_1 blocks, 16 each: that type packs the weights i and
// i + 32 into one byte, so a lane that stayed in one block would load every byte of the row twice. For Q6_K, where 4 blocks share
// the bytes of their high bits, 8 of each.
struct x32 { int u[8]; float d[4]; int sum[4]; };

template <uint32_t T> DEV x32 load_x(const q8_1 * x, int g) {
    x32 r;
    if constexpr (T == Q_Q4_K) {
        for (int b = 0; b < 2; b++) {
            const q8_1 & q = x[(g & ~1) + b];
            const int * w = (const int *) q.qs + 4 * (g & 1);
            r.sum[b] = 0;
            for (int j = 0; j < 4; j++) { r.u[4 * b + j] = w[j]; r.sum[b] = dp4a(0x01010101, w[j], r.sum[b]); }
            r.d[b] = half_bits(q.d);
        }
    } else if constexpr (T == Q_Q6_K) {
        for (int m = 0; m < 4; m++) {
            const q8_1 & q = x[(g & ~3) + m];
            const int * w = (const int *) q.qs + 2 * (g & 3);
            r.u[2 * m] = w[0], r.u[2 * m + 1] = w[1];
            r.sum[m] = 32 * dp4a(0x01010101, w[0], dp4a(0x01010101, w[1], 0));
            r.d[m] = half_bits(q.d);
        }
    } else {
        for (int j = 0; j < 8; j++) r.u[j] = ((const int *) x[g].qs)[j];
        r.d[0] = half_bits(x[g].d);
    }
    return r;
}

// grid value of 4 weights with their signs (bit set = negative) from a byte replicated over the word
DEV int apply_signs(uint32_t grid, uint32_t signs, uint32_t select) {
    const int s = __vcmpne4(signs & select, 0);
    return __vsub4(grid ^ s, s);
}

// 4 grid values (below 128) with signs, times 4 inputs. signs: a nibble, bit set = negative. -g = ~g + 1, and the 1 goes to the input
DEV int dot_signed(uint32_t grid, uint32_t signs, int x, int sum) {
    const uint32_t ones = (signs * 0x00204081) & 0x01010101, mask = ones * 255;  // bit i of the nibble to byte i
    return dp4a(ones, x, dp4a(grid ^ mask, x, sum));
}

template <uint32_t T> constexpr int GRID_N = T == Q_IQ3_XXS ? 256 : T == Q_IQ3_S ? 512 : 0;
// The IQ3 grid in shared memory, copied once per block: 8.05 ms/token against 8.59 when read from global memory.
template <uint32_t T> DEV void load_grid(uint32_t * sgrid) {
    if constexpr (GRID_N<T> > 0) {
        const uint32_t * grid = T == Q_IQ3_XXS ? iq3xxs_grid : iq3s_grid;
        for (int i = threadIdx.x; i < GRID_N<T>; i += blockDim.x) sgrid[i] = grid[i];
        __syncthreads();
    }
}

// 8 nibbles -> kvalues_iq4nl, even nibbles in x, odd ones in y
DEV int2 iq4nl_values(int q4) {
    constexpr uint32_t T0 = 0xBFAD9881, T1 = 0xF6EADDCF, T2 = 0x26190D01, T3 = 0x71594535;
    const uint32_t hi = 0x32103210 | ((q4 & 0x88888888) >> 1);
    uint32_t t[2];
    for (int i = 0; i < 2; i++) {
        const int s = 16 * i;
        t[i] = __byte_perm(__byte_perm(T0, T1, q4 >> s), __byte_perm(T2, T3, q4 >> s), hi >> s);
    }
    return make_int2(__byte_perm(t[0], t[1], 0x6420), __byte_perm(t[0], t[1], 0x7531));
}

// Weights 32*g .. 32*g+31 of a row (for Q4_K: the 32 that load_x picked) times x. grid: the type's IQ3 grid, else unused.
template <uint32_t T> DEV float dot32(const uint8_t * row, int g, const x32 & x, const uint32_t * grid) {
    const int ib = g & 7;
    if constexpr (T == Q_IQ3_XXS) {
        const uint8_t * b = row + (g >> 3) * 98;
        const uint2 q8 = load8_b2(b + 2 + 8 * ib);
        const uint32_t q[2] = {q8.x, q8.y};
        const uint32_t aux = load_b2(b + 66 + 4 * ib);
        int sum = 0;
        for (int l = 0; l < 4; l++) {
            uint32_t s = (aux >> (7 * l)) & 127;
            s ^= (__popc(s) & 1) << 7;  // the 8th sign makes the parity even
            const uint32_t i2 = q[l >> 1] >> (16 * (l & 1));
            sum = dot_signed(grid[i2 & 255], s & 15, x.u[2 * l], sum);
            sum = dot_signed(grid[(i2 >> 8) & 255], s >> 4, x.u[2 * l + 1], sum);
        }
        sum = ((int) (aux >> 28) * sum + sum / 2) / 2;
        return half_at(b) * x.d[0] * sum;
    } else if constexpr (T == Q_IQ3_S) {
        const uint8_t * b = row + (g >> 3) * 110;
        const uint2 q8 = load8_b2(b + 2 + 8 * ib);
        const uint32_t q[2] = {q8.x, q8.y};
        const uint32_t qh = b[66 + ib], signs = load_b2(b + 74 + 4 * ib);
        int sum = 0;
        for (int l = 0; l < 4; l++) {
            const uint32_t s = (signs >> (8 * l)) & 255;
            const uint32_t i2 = q[l >> 1] >> (16 * (l & 1));
            sum = dot_signed(grid[(i2 & 255) | ((qh << (8 - 2 * l)) & 256)], s & 15, x.u[2 * l], sum);
            sum = dot_signed(grid[((i2 >> 8) & 255) | ((qh << (7 - 2 * l)) & 256)], s >> 4, x.u[2 * l + 1], sum);
        }
        sum *= 1 + 2 * ((b[106 + ib / 2] >> (4 * (ib & 1))) & 15);
        return half_at(b) * x.d[0] * sum;
    } else if constexpr (T == Q_IQ4_XS) {
        const uint8_t * b = row + (g >> 3) * 136;  // 8-byte aligned
        const int2 head = *(const int2 *) b, q01 = ((const int2 *) (b + 8 + 16 * ib))[0], q23 = ((const int2 *) (b + 8 + 16 * ib))[1];
        const int q[4] = {q01.x, q01.y, q23.x, q23.y};
        int sum = 0;
        for (int j = 0; j < 4; j++) {
            const int2 v = iq4nl_values(q[j]);
            sum = dp4a(v.y, x.u[j + 4], dp4a(v.x, x.u[j], sum));
        }
        const int ls = (((uint32_t) head.y >> (4 * ib)) & 15) | ((((uint32_t) head.x >> 16 >> (2 * ib)) & 3) << 4);
        return half_bits(head.x & 0xffff) * x.d[0] * (sum * (ls - 32));
    } else if constexpr (T == Q_Q8_0) {
        // 2-byte aligned: the scale and the 32 weights are in 9 aligned words, the weights 2 or 4 bytes into them
        const uint8_t * b = row + g * 34;
        const uint32_t * w = (const uint32_t *) ((uintptr_t) b & ~(uintptr_t) 3);
        const uint32_t odd = (uintptr_t) b & 2, first = w[0];
        uint32_t lo = first;
        int sum = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const uint32_t hi = w[j + 1];
            sum = dp4a(__funnelshift_rc(lo, hi, 16 + 8 * odd), x.u[j], sum);
            lo = hi;
        }
        return half_bits((first >> (8 * odd)) & 0xffff) * x.d[0] * sum;
    } else if constexpr (T == Q_Q3_K) {
        // hmask[32] | qs[64] | scales[12] | d; 4 groups share the bytes of their low 2 bits, all 8 those of the high bit
        const uint8_t * b = row + (g >> 3) * 110;  // 2-byte aligned
        const uint8_t * q = b + 32 + 32 * (ib >> 2), * s = b + 96;
        int sum[2] = {0, 0}, sc[2];
        for (int j = 0; j < 8; j++) {
            const uint32_t v = (((uint32_t) load_b2(q + 4 * j) >> (2 * (ib & 3))) & 0x03030303) | ((((uint32_t) load_b2(b + 4 * j) >> ib) & 0x01010101) << 2);
            sum[j >> 2] = dp4a(__vsub4(v, 0x04040404), x.u[j], sum[j >> 2]);
        }
        for (int i = 0; i < 2; i++) {
            const int k = 2 * ib + i;
            sc[i] = (((s[k & 7] >> (4 * (k >> 3))) & 15) | (((s[8 + (k & 3)] >> (2 * (k >> 2))) & 3) << 4)) - 32;
        }
        return half_at(b + 108) * x.d[0] * (sum[0] * sc[0] + sum[1] * sc[1]);
    } else if constexpr (T == Q_Q6_K) {
        // ql[128] | qh[64] | int8 scales[16] | d; the low 4 bits of 2 groups share their bytes, the high 2 bits of 4 groups
        const uint8_t * b = row + (g >> 3) * 210;  // 2-byte aligned
        // this lane: weights 8k .. 8k+7 of the 4 groups of one half, so each byte is loaded once
        const int k = ib & 3, half = ib >> 2;
        const uint2 hi = load8_b2(b + 128 + 32 * half + 8 * k), sc = load8_b2(b + 192 + 8 * half);
        const uint2 lo[2] = {load8_b2(b + 64 * half + 8 * k), load8_b2(b + 64 * half + 32 + 8 * k)};
        float f = 0;
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const uint2 l = lo[m & 1];
            const int sh = 4 * (m >> 1);
            const uint32_t v0 = ((l.x >> sh) & 0x0f0f0f0f) | (((hi.x >> (2 * m)) & 0x03030303) << 4);
            const uint32_t v1 = ((l.y >> sh) & 0x0f0f0f0f) | (((hi.y >> (2 * m)) & 0x03030303) << 4);
            const int sum = dp4a(v1, x.u[2 * m + 1], dp4a(v0, x.u[2 * m], -x.sum[m]));  // the weights are 32 lower
            const int scale = (int8_t) ((m & 2 ? sc.y : sc.x) >> (16 * (m & 1) + 8 * (k >> 1)));
            f += x.d[m] * (sum * scale);
        }
        return half_at(b + 208) * f;
    } else {
        static_assert(T == Q_Q4_K);
        const uint8_t * b = row + (g >> 3) * 144;  // 16-byte aligned
        const int p = ib >> 1;                     // pair of 32-weight groups, one per nibble
        const uint4 head = *(const uint4 *) b;     // d, dmin | scales[12]
        const int4 q4 = *(const int4 *) (b + 16 + 32 * p + 16 * (ib & 1));
        const int q[4] = {q4.x, q4.y, q4.z, q4.w};
        // 6-bit scales and mins of the groups 2p, 2p+1; words: 0-3 scales (and high bits), 4-7 mins, 8-11 low nibbles of 4-7
        const int sh = 16 * (p & 1);
        const uint32_t s0 = (head.y >> sh) & 0xffff, s2 = (head.z >> sh) & 0xffff, s4 = (head.w >> sh) & 0xffff;
        const uint32_t sc = p >= 2 ? (s4 & 0x0f0f)        | ((s0 & 0xc0c0) >> 2) : s0 & 0x3f3f;
        const uint32_t mn = p >= 2 ? ((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2) : s2 & 0x3f3f;
        float fd = 0, fm = 0;
        for (int i = 0; i < 2; i++) {
            int sum = 0;
            for (int j = 0; j < 4; j++) sum = dp4a((q[j] >> (4 * i)) & 0x0f0f0f0f, x.u[4 * i + j], sum);
            fd += x.d[i] * (sum * (int) ((sc >> (8 * i)) & 255));
            fm += x.d[i] * (x.sum[i] * (int) ((mn >> (8 * i)) & 255));
        }
        return half_bits(head.x & 0xffff) * fd - half_bits(head.x >> 16) * fm;
    }
}

// Sums N (a power of two, up to W) values over each group of W lanes in N-1 + log2(W/N) shuffles instead of N log2(W).
// Returns the total of a[i], where i = the top log2(N) bits of the lane's number in its group.
template <int W = 32, int N> DEV float warp_sums(float (&a)[N]) {
    const int lane = threadIdx.x & 31;
    int dist = W / 2;
#pragma unroll
    for (int n = N / 2; n > 0; n /= 2, dist /= 2) {
        const bool hi = lane & dist;
#pragma unroll
        for (int i = 0; i < n; i++) {
            const float give = hi ? a[i] : a[i + n], keep = hi ? a[i + n] : a[i];
            a[i] = keep + __shfl_xor_sync(~0u, give, dist);
        }
    }
    float s = a[0];
#pragma unroll
    for (int d = W / 2 / N; d > 0; d /= 2) s += __shfl_xor_sync(~0u, s, d);
    return s;
}

// One q8_1 block from 32 values, one per lane (ggml's quantize_q8_1).
DEV void quantize_warp(float v, q8_1 * out) {
    float amax = fabsf(v);
#pragma unroll
    for (int d = 16; d > 0; d /= 2) amax = fmaxf(amax, __shfl_xor_sync(~0u, amax, d));
    const float scale = amax / 127.0f;
    const int q = amax == 0.0f ? 0 : (int) roundf(v / scale);
    int sum = q;
#pragma unroll
    for (int d = 16; d > 0; d /= 2) sum += __shfl_xor_sync(~0u, sum, d);
    const int lane = threadIdx.x & 31;
    out->qs[lane] = (int8_t) q;
    if (lane == 0) *(half2 *) out = make_half2(__float2half(scale), __float2half(scale * sum));
}
