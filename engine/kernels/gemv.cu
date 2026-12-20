// Dense matrix-vector products. A warp does 4 rows with one load of x; rows of 8 or 16 groups would leave most of it idle, so
// there it splits into 4 or 2 parts with 4 rows each.
#include "quant.cuh"
#include <cstdio>
#include <cstdlib>

static void wrong_type(const char * kernel, uint32_t type) {  // bind_weights lets none through: a mistake in the caller
    fprintf(stderr, "%s: no decoder for type %u\n", kernel, type);
    exit(1);
}

template <uint32_t T, int W>  // W lanes per part; a row has n_group >= W groups of 32
static __global__ void gemv_q_kernel(const uint8_t * __restrict__ w, const q8_1 * __restrict__ x, int n_group, int n_out, int row_bytes, float * __restrict__ y) {
    constexpr int PARTS = 32 / W;
    __shared__ uint32_t grid[GRID_N<T> ? GRID_N<T> : 1];
    load_grid<T>(grid);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g0 = lane % W;
    const int row = ((blockIdx.x * (blockDim.x >> 5) + warp) * PARTS + lane / W) * 4;
    float a[4] = {};
    if (row < n_out) {
        const uint8_t * p = w + (size_t) row * row_bytes;
        for (int g = g0; g < n_group; g += W) {
            const x32 xg = load_x<T>(x, g);
#pragma unroll
            for (int r = 0; r < 4; r++) a[r] += dot32<T>(p + r * row_bytes, g, xg, grid);
        }
    }
    const float v = warp_sums<W>(a);
    if (row < n_out && g0 % (W / 4) == 0) y[row + g0 / (W / 4)] = v;
}

// Few long rows: the 4 warps of a block take the same 4 rows, a quarter of the columns each, or most of the GPU would have nothing to do
template <uint32_t T>
static __global__ void gemv_q_wide_kernel(const uint8_t * __restrict__ w, const q8_1 * __restrict__ x, int n_group, int row_bytes, float * __restrict__ y) {
    __shared__ float part[4][4];
    __shared__ uint32_t grid[GRID_N<T> ? GRID_N<T> : 1];
    load_grid<T>(grid);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, row = blockIdx.x * 4, n = n_group / 4;
    float a[4] = {};
    const uint8_t * p = w + (size_t) row * row_bytes;
    for (int g = warp * n + lane; g < (warp + 1) * n; g += 32) {
        const x32 xg = load_x<T>(x, g);
#pragma unroll
        for (int r = 0; r < 4; r++) a[r] += dot32<T>(p + r * row_bytes, g, xg, grid);
    }
    const float v = warp_sums(a);
    if ((lane & 7) == 0) part[warp][lane >> 3] = v;
    __syncthreads();
    if (threadIdx.x < 4) y[row + threadIdx.x] = part[0][threadIdx.x] + part[1][threadIdx.x] + part[2][threadIdx.x] + part[3][threadIdx.x];
}

template <uint32_t T> static void gemv_q(const mat & m, const q8_1 * x, float * y, cudaStream_t s) {
    constexpr int THREADS = GRID_N<T> ? 256 : 128;  // more rows per copy of the grid
    const int n_group = m.n_in / 32, row_bytes = (int) q_row_bytes(m.type, m.n_in);
    const auto blocks = [&](int lanes) { const int rows = THREADS / lanes * 4; return (m.n_out + rows - 1) / rows; };
    if (n_group % 128 == 0 && m.n_out < 1024) gemv_q_wide_kernel<T><<<m.n_out / 4, 128, 0, s>>>(m.p, x, n_group, row_bytes, y);
    else if (n_group == 8)  gemv_q_kernel<T, 8><<<blocks(8), THREADS, 0, s>>>(m.p, x, n_group, m.n_out, row_bytes, y);
    else if (n_group == 16) gemv_q_kernel<T, 16><<<blocks(16), THREADS, 0, s>>>(m.p, x, n_group, m.n_out, row_bytes, y);
    else                    gemv_q_kernel<T, 32><<<blocks(32), THREADS, 0, s>>>(m.p, x, n_group, m.n_out, row_bytes, y);
}

// BF16 weights against 8-bit activations: as slow as it is simple, for a reference pack of the unquantized dense weights
static __global__ void gemv_bf16_q8_kernel(const uint16_t * __restrict__ w, const q8_1 * __restrict__ x, int n_in, int n_out, float * __restrict__ y) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    float a[1] = {};
    for (int i = lane; i < n_in; i += 32) {
        const q8_1 & b = x[i / 32];
        a[0] += __half2float(__ushort_as_half(b.d)) * b.qs[i % 32] * __uint_as_float((uint32_t) w[(size_t) row * n_in + i] << 16);
    }
    const float v = warp_sums(a);
    if (lane == 0) y[row] = v;
}

void k_gemv_q(const mat & m, const q8_1 * x, float * y, cudaStream_t s) {  // every quantized matrix has a multiple of 4 rows
    if (m.type == Q_BF16) { gemv_bf16_q8_kernel<<<(m.n_out + 3) / 4, 128, 0, s>>>((const uint16_t *) m.p, x, m.n_in, m.n_out, y); return; }
    switch (m.type) {
#define CASE(T) case T: return gemv_q<T>(m, x, y, s)
        CASE(Q_Q8_0); CASE(Q_Q6_K); CASE(Q_Q4_K); CASE(Q_IQ4_XS); CASE(Q_Q3_K); CASE(Q_IQ3_S); CASE(Q_IQ3_XXS);
#undef CASE
    }
    wrong_type("k_gemv_q", m.type);
}

template <bool BF16>  // one row per warp
static __global__ void gemv_f_kernel(const void * __restrict__ w, const float * __restrict__ x, int n_in, int n_out, float * __restrict__ y) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    float a[1] = {};
    for (int i = lane; i < n_in; i += 32) {
        const size_t at = (size_t) row * n_in + i;
        a[0] += x[i] * (BF16 ? __uint_as_float((uint32_t) ((const uint16_t *) w)[at] << 16) : ((const float *) w)[at]);
    }
    const float v = warp_sums(a);
    if (lane == 0) y[row] = v;
}

void k_gemv_f(const mat & m, const float * x, float * y, cudaStream_t s) {
    const int blocks = (m.n_out + 3) / 4;
    if (m.type == Q_BF16) gemv_f_kernel<true><<<blocks, 128, 0, s>>>(m.p, x, m.n_in, m.n_out, y);
    else if (m.type != Q_F32) wrong_type("k_gemv_f", m.type);
    else gemv_f_kernel<false><<<blocks, 128, 0, s>>>(m.p, x, m.n_in, m.n_out, y);
}
