// Full attention for a span of query positions (decode: one), over all earlier positions or the QSA selection. The position is read from memory and the
// launches have the size of the longest context, so that they can sit in a captured graph; blocks with nothing to do return at once.
#include "math.cuh"

// value i of a row of n, a warp per 32 neighbours: int8, and behind the n of them a half per 32, their scale
DEV void store8(float x, uint8_t * row, int i, int n) {
    float top = fabsf(x);
#pragma unroll
    for (int d = 16; d > 0; d /= 2) top = fmaxf(top, __shfl_xor_sync(~0u, top, d));
    const float scale = top / 127.0f;
    row[i] = (uint8_t) (int8_t) (top == 0.0f ? 0 : (int) roundf(x / scale));
    if ((i & 31) == 0) ((__half *) (row + n))[i / 32] = __float2half(scale);
}

// one head per block: RMS norm, weights, and RoPE on the first 64 dims, pairs (i, i + 32)
static __global__ void norm_rope_kernel(const float * __restrict__ x, int stride, const float * __restrict__ w, int dims, int tok_stride, const int * at, int add, bool pooled, void * __restrict__ to) {
    const int lane = threadIdx.x, t = blockIdx.y;
    int pos = *at + add + t;
    x += (size_t) t * tok_stride;
    float * y = (float *) to + ((size_t) t * gridDim.x + blockIdx.x) * dims;
    uint8_t * row = (uint8_t *) to + (size_t) (pos / QSA_BLOCK) * IX_ROW;
    if (pooled) {  // one key per block of positions; it is written with the block's last position and turned by its first
        if (pos % QSA_BLOCK != QSA_BLOCK - 1) return;
        pos -= QSA_BLOCK - 1;
    }
    x += blockIdx.x * stride;
    float a[1] = {0};
    for (int i = lane; i < dims; i += 32) a[0] += x[i] * x[i];
    const float r = rsqrtf(warp_sums(a) / dims + RMS_EPS);
    const double th = pos * pow((double) ROPE_BASE, -lane / 32.0);  // double: a float angle is off by 2e-4 at position 4096
    const float c = (float) cos(th), s = (float) sin(th), p = x[lane] * r * w[lane], q = x[lane + 32] * r * w[lane + 32];
    const auto put = [&](int i, float v) {
        if (pooled) store8(v, row, i, 128);
        else y[i] = v;
    };
    put(lane, p * c - q * s);
    put(lane + 32, p * s + q * c);
    for (int i = lane + 64; i < dims; i += 32) put(i, x[i] * r * w[i]);
}
void k_norm_rope(const float * x, int stride, const float * w, int dims, int heads, const span & at, bool pooled, void * y, cudaStream_t s) {
    norm_rope_kernel<<<dim3(heads, at.n), 32, 0, s>>>(x, stride, w, dims, heads * stride, at.pos, at.add, pooled, y);
}

static __global__ void kv_store_kernel(const float * k, const float * v, uint8_t * kv, const int * pos, int add, int ring) {  // a warp per 32 values
    const int i = threadIdx.x, t = blockIdx.x;
    kv += (size_t) ((*pos + add + t) % ring) * KV_ROW, k += (size_t) t * 512, v += (size_t) t * 512;
    const float x = i < 512 ? k[i] : v[i - 512];
    store8(x, kv, i, 1024);
}
void k_kv_store(const float * k, const float * v, uint8_t * kv, const span & at, cudaStream_t s, int ring) { kv_store_kernel<<<at.n, 1024, 0, s>>>(k, v, kv, at.pos, at.add, ring); }

// the mean raw key of the 4 positions up to each one; those before the batch come from raw4
static __global__ void index_pool_kernel(const float * __restrict__ key, const float * __restrict__ raw4, const int * at, int add, float * __restrict__ mean) {
    const int i = threadIdx.x, t = blockIdx.x, pos = *at + add + t;
    float sum = 0;
#pragma unroll
    for (int slot = 0; slot < QSA_BLOCK; slot++) {                 // in the order of the positions of a complete block
        const int back = (pos - slot) & (QSA_BLOCK - 1);
        sum += t >= back ? key[(size_t) (t - back) * 128 + i] : raw4[slot * 128 + i];
    }
    mean[(size_t) t * 128 + i] = sum / QSA_BLOCK;
}
static __global__ void index_keep_kernel(const float * __restrict__ key, float * __restrict__ raw4, const int * at, int add, int n) {
    const int i = threadIdx.x;
    for (int t = max(0, n - QSA_BLOCK); t < n; t++) raw4[(*at + add + t) % QSA_BLOCK * 128 + i] = key[(size_t) t * 128 + i];
}
void k_index_pool(const float * key, float * raw4, const span & at, float * mean, cudaStream_t s) {
    index_pool_kernel<<<at.n, 128, 0, s>>>(key, raw4, at.pos, at.add, mean);
    index_keep_kernel<<<1, 128, 0, s>>>(key, raw4, at.pos, at.add, at.n);
}

// A thread per block of 4 positions, for SCORE_TOKS tokens (blockIdx.y counts them), whose index queries wait in shared memory: at a long
// context the index is 4 MB, so a batch must not read it once per token. With a warp per block the shuffles of its sums took 200 us.
constexpr int SCORE_TOKS = 16;
static __global__ void qsa_score_kernel(const float * __restrict__ q, const uint8_t * __restrict__ pooled, const int * at, int add, int n_tok, int max_blocks, float * __restrict__ score) {
    __shared__ float qs[SCORE_TOKS][512];
    const int t0 = blockIdx.y * SCORE_TOKS, t1 = min(t0 + SCORE_TOKS, n_tok), b = blockIdx.x * blockDim.x + threadIdx.x;
    const auto blocks = [&](int t) { return (*at + add + t + 1) / QSA_BLOCK; };
    if (blocks(t1 - 1) <= QSA_TOP) return;
    for (int i = threadIdx.x; i < (t1 - t0) * 512; i += blockDim.x) qs[i / 512][i % 512] = q[(size_t) t0 * 512 + i];
    __syncthreads();
    if (b >= blocks(t1 - 1)) return;
    const uint8_t * row = pooled + (size_t) b * IX_ROW;
    float k[128];
#pragma unroll
    for (int g = 0; g < 4; g++) {                                  // a scale per 32
        const float d = half_at(row + 128 + 2 * g);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint2 w = ((const uint2 *) row)[g * 4 + j];
#pragma unroll
            for (int x = 0; x < 8; x++) k[g * 32 + j * 8 + x] = d * (float) (int8_t) ((x < 4 ? w.x : w.y) >> (8 * (x & 3)));
        }
    }
    for (int t = t0; t < t1; t++) {
        if (b >= blocks(t)) continue;
        float sum = 0;
#pragma unroll
        for (int h = 0; h < 4; h++) {
            float a = 0;
#pragma unroll
            for (int i = 0; i < 128; i++) a += qs[t - t0][h * 128 + i] * k[i];
            sum += fmaxf(a, 0.0f);
        }
        score[(size_t) t * max_blocks + b] = sum / sqrtf(128.0f);
    }
}
// A block per token. The bar for the best 512 is found 8 bits of the scores at a time (they are not negative, so bits order like values),
// from a count of each digit among those that still share the bar's first bits; of those equal to it the first ones get in.
// Written in the order of the positions. A warp has a stretch of the scores and its lanes read neighbours.
constexpr int PICKERS = 512;
static __global__ void qsa_pick_kernel(const float * __restrict__ score, const int * at, int add, int max_blocks, int32_t * __restrict__ cells) {
    __shared__ int above[PICKERS / 32], equal[PICKERS / 32], count[256];
    const int t = blockIdx.x, i = threadIdx.x, pos = *at + add + t, n = (pos + 1) / QSA_BLOCK;
    cells += (size_t) t * QSA_CELLS;
    if (n <= QSA_TOP) {                                            // everything fits
        for (int c = i; c <= pos; c += PICKERS) cells[c] = c;
        return;
    }
    const uint32_t * bits = (const uint32_t *) score + (size_t) t * max_blocks;
    const int warp = i >> 5, lane = i & 31, part = (n + PICKERS - 1) / PICKERS, from = warp * part * 32 + lane, to = min(n, (warp + 1) * part * 32);
    constexpr int MOST = MAX_CTX / QSA_BLOCK / PICKERS;
    static_assert(MOST * PICKERS * QSA_BLOCK == MAX_CTX);
    uint32_t v[MOST];                                              // read once, all together: one after the other each pass waited for memory
#pragma unroll
    for (int k = 0; k < MOST; k++) v[k] = k < part && from + k * 32 < to ? bits[from + k * 32] : 0;
    uint32_t lo = 0;                                               // the bar's bits so far
    int over = 0;                                                  // how many are above all that begin with them
    for (int sh = 24; sh >= 0; sh -= 8) {
        if (i < 256) count[i] = 0;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < MOST; k++)
            if (k < part && from + k * 32 < to && ((uint64_t) v[k] >> (sh + 8)) == ((uint64_t) lo >> (sh + 8))) atomicAdd(&count[(v[k] >> sh) & 255], 1);
        __syncthreads();
        if (warp == 0) {                                           // the digit: from the top, the first whose count reaches QSA_TOP
            int d = 255, seen = over;
            for (; d > 0; d -= 32) {                               // 32 digits at a time, a lane each, largest at lane 0
                const int c = d - lane >= 0 ? count[d - lane] : 0;
                int run = c;                                       // the sum of this lane's and those before it
#pragma unroll
                for (int k = 1; k < 32; k *= 2) { const int u = __shfl_up_sync(~0u, run, k); if (lane >= k) run += u; }
                const uint32_t hit = __ballot_sync(~0u, seen + run >= QSA_TOP);
                if (hit) { const int l = __ffs(hit) - 1; d -= l, seen += __shfl_sync(~0u, run - c, l); break; }
                seen += __shfl_sync(~0u, run, 31);
            }
            if (d < 0) d = 0;
            if (lane == 0) above[0] = d, equal[0] = seen;
        }
        __syncthreads();
        lo |= (uint32_t) above[0] << sh, over = equal[0];
        __syncthreads();
    }
    int a = 0, e = 0;
#pragma unroll
    for (int k = 0; k < MOST; k++) {
        if (k >= part) break;
        const int b = from + k * 32;
        a += __popc(__ballot_sync(~0u, b < to && v[k] > lo)), e += __popc(__ballot_sync(~0u, b < to && v[k] == lo));
    }
    if (lane == 0) above[warp] = a, equal[warp] = e;
    __syncthreads();
    int a0 = 0, e0 = 0;                                            // of the warps before this one, then of all before this row
    for (int w = 0; w < warp; w++) a0 += above[w], e0 += equal[w];
    const int room = QSA_TOP - over;                               // for equal ones
    const uint32_t before = (1u << lane) - 1;
#pragma unroll
    for (int k = 0; k < MOST; k++) {
        if (k >= part) break;
        const int b = from + k * 32;
        const uint32_t ma = __ballot_sync(~0u, b < to && v[k] > lo), me = __ballot_sync(~0u, b < to && v[k] == lo);
        const int ab = a0 + __popc(ma & before), eb = e0 + __popc(me & before);
        if ((ma >> lane & 1) || ((me >> lane & 1) && eb < room)) for (int c = 0; c < QSA_BLOCK; c++) cells[(ab + min(eb, room)) * QSA_BLOCK + c] = b * QSA_BLOCK + c;
        a0 += __popc(ma), e0 += __popc(me);
    }
    if (i == 0) for (int c = n * QSA_BLOCK; c <= pos; c++) cells[(QSA_TOP - n) * QSA_BLOCK + c] = c;  // the incomplete block
}
void k_qsa_pick(const span & at, int n_ctx, const float * score, int32_t * cells, cudaStream_t s) {
    qsa_pick_kernel<<<at.n, PICKERS, 0, s>>>(score, at.pos, at.add, n_ctx / QSA_BLOCK, cells);
}
void k_qsa_select(const float * q, const uint8_t * pooled, const span & at, int n_ctx, float * score, int32_t * cells, cudaStream_t s) {
    const int n = n_ctx / QSA_BLOCK;
    if (n > QSA_TOP) qsa_score_kernel<<<dim3((n + 127) / 128, (at.n + SCORE_TOKS - 1) / SCORE_TOKS), 128, 0, s>>>(q, pooled, at.pos, at.add, at.n, n, score);
    k_qsa_pick(at, n_ctx, score, cells, s);
}

DEV int cells_at(int pos) { return (pos + 1) / QSA_BLOCK > QSA_TOP ? QSA_TOP * QSA_BLOCK + (pos + 1) % QSA_BLOCK : pos + 1; }

// The 8 query heads that share a KV head are done together, so that every key and value is read once.
// blockIdx.x = KV head, blockIdx.y = 8 cells, a warp each; blockIdx.z = token
static __global__ void attn_score_kernel(const float * __restrict__ q, const uint8_t * __restrict__ kv, const int32_t * __restrict__ cells, const int * pos, int add, float * __restrict__ score) {
    const int t = blockIdx.z, n = cells_at(*pos + add + t), kh = blockIdx.x, c = blockIdx.y * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (c >= n) return;
    cells += (size_t) t * QSA_CELLS, q += (size_t) t * 4096, score += (size_t) t * 16 * QSA_CELLS;
    const uint8_t * row = kv + (size_t) cells[c] * KV_ROW;
    const char2 * k = (const char2 *) (row + kh * 256);
    const __half * d = (const __half *) (row + 1024) + kh * 8;
    q += kh * 8 * 256;
    float a[8] = {};
#pragma unroll
    for (int i = lane; i < 128; i += 32) {
        const char2 b = k[i];
        const float di = __half2float(d[i / 16]);
        const float2 ki = make_float2(di * b.x, di * b.y);
#pragma unroll
        for (int h = 0; h < 8; h++) {
            const float2 qi = ((const float2 *) q)[h * 128 + i];
            a[h] += qi.x * ki.x + qi.y * ki.y;
        }
    }
    const float v = warp_sums(a) / 16;                            // head = lane >> 2
    if ((lane & 3) == 0) score[(kh * 8 + (lane >> 2)) * QSA_CELLS + c] = v;
}
// a block per query head: softmax in place
static __global__ void attn_softmax_kernel(float * __restrict__ score, const int * pos, int add) {
    __shared__ float sh[256];
    const int n = cells_at(*pos + add + blockIdx.y), t = threadIdx.x;
    score += ((size_t) blockIdx.y * 16 + blockIdx.x) * QSA_CELLS;
    float top = -INFINITY, z = 0;
    for (int c = t; c < n; c += 256) top = fmaxf(top, score[c]);
    sh[t] = top;
    __syncthreads();
    for (int i = 0; i < 256; i++) top = fmaxf(top, sh[i]);
    __syncthreads();
    for (int c = t; c < n; c += 256) z += score[c] = expf(score[c] - top);
    z = block_sum(z, sh);
    for (int c = t; c < n; c += 256) score[c] /= z;
}
// blockIdx.x = KV head, blockIdx.y = 128 of its 256 dims, 4 to a lane; the 32 warps split the cells
static __global__ void attn_sum_kernel(const float * __restrict__ score, const uint8_t * __restrict__ kv, const int32_t * __restrict__ cells, const int * pos, int add, const float * __restrict__ gate, float * __restrict__ o) {
    __shared__ float sh[8][8][128];  // part, query head, dim
    const int t = blockIdx.z, n = cells_at(*pos + add + t), kh = blockIdx.x, i = threadIdx.x, warp = i >> 5, lane = i & 31;
    const int at = 512 + kh * 256 + blockIdx.y * 128 + lane * 4, scale = 1024 + at / 32 * 2;
    cells += (size_t) t * QSA_CELLS, score += ((size_t) t * 16 + kh * 8) * QSA_CELLS, gate += (size_t) t * 8192, o += (size_t) t * 4096;
    float4 y[8] = {};
    for (int c = warp; c < n; c += 32) {
        const uint8_t * row = kv + (size_t) cells[c] * KV_ROW;
        const char4 b = *(const char4 *) (row + at);
        const float d = half_at(row + scale);
        const float4 v = make_float4(d * b.x, d * b.y, d * b.z, d * b.w);
#pragma unroll
        for (int h = 0; h < 8; h++) {
            const float w = score[h * QSA_CELLS + c];
            y[h].x += w * v.x, y[h].y += w * v.y, y[h].z += w * v.z, y[h].w += w * v.w;
        }
    }
#pragma unroll
    for (int round = 0; round < 4; round++) {  // one after the other, so that the sum is the same every time
        if (warp >> 3 == round) {
#pragma unroll
            for (int h = 0; h < 8; h++) {
                float4 * to = (float4 *) sh[warp & 7][h] + lane;
                if (round == 0) *to = y[h];
                else to->x += y[h].x, to->y += y[h].y, to->z += y[h].z, to->w += y[h].w;
            }
        }
        __syncthreads();
    }
    const int h = i >> 7, dim = i & 127;                          // now a thread per query head and dim
    float sum = 0;
#pragma unroll
    for (int p = 0; p < 8; p++) sum += sh[p][h][dim];
    const int head = kh * 8 + h, d = blockIdx.y * 128 + dim;
    o[head * 256 + d] = sum * sigmoid(gate[head * 512 + d]);
}
void k_attention(const float * q, const uint8_t * kv, const int32_t * cells, const span & at, const float * gate, float * tmp, float * o, cudaStream_t s) {
    attn_score_kernel<<<dim3(2, (QSA_CELLS + 7) / 8, at.n), 256, 0, s>>>(q, kv, cells, at.pos, at.add, tmp);
    attn_softmax_kernel<<<dim3(16, at.n), 256, 0, s>>>(tmp, at.pos, at.add);
    attn_sum_kernel<<<dim3(2, 2, at.n), 1024, 0, s>>>(tmp, kv, cells, at.pos, at.add, gate, o);
}
