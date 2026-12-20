// The quantized formats are ggml's dequantize_row_* (MIT, see THIRD_PARTY.md), ggml-quants.c at 8ea3a8cca.
#include "quant_ref.h"
#include "ggml_tables.h"
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static float half(const uint8_t * p) {
    uint16_t u;
    memcpy(&u, p, 2);
    return (float) std::bit_cast<_Float16>(u);
}

static float sign(uint8_t bits, int j) { return bits & kmask_iq2xs[j] ? -1.f : 1.f; }

static void iq3_xxs(const uint8_t * b, float * y) {  // d | qs[64] | scales+signs[32]
    const float d = half(b);
    const uint8_t * qs = b + 2, * ss = qs + 64;
    for (int ib = 0; ib < 8; ib++, qs += 8) {
        uint32_t aux;
        memcpy(&aux, ss + 4 * ib, 4);
        const float db = d * (0.5f + (aux >> 28)) * 0.5f;
        for (int l = 0; l < 4; l++, y += 8) {
            const uint8_t signs = ksigns_iq2xs[(aux >> 7 * l) & 127];
            const uint8_t * g1 = (const uint8_t *) (iq3xxs_grid + qs[2 * l]);
            const uint8_t * g2 = (const uint8_t *) (iq3xxs_grid + qs[2 * l + 1]);
            for (int j = 0; j < 4; j++) {
                y[j]     = db * g1[j] * sign(signs, j);
                y[j + 4] = db * g2[j] * sign(signs, j + 4);
            }
        }
    }
}

static void iq3_s(const uint8_t * b, float * y) {  // d | qs[64] | qh[8] | signs[32] | scales[4]
    const float d = half(b);
    const uint8_t * qs = b + 2, * qh = qs + 64, * signs = qh + 8, * scales = signs + 32;
    for (int ib = 0; ib < 8; ib++, qs += 8, signs += 4) {
        const float db = d * (1 + 2 * ((scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
        for (int l = 0; l < 4; l++, y += 8) {
            const uint8_t * g1 = (const uint8_t *) (iq3s_grid + (qs[2 * l]     | ((qh[ib] << (8 - 2 * l)) & 256)));
            const uint8_t * g2 = (const uint8_t *) (iq3s_grid + (qs[2 * l + 1] | ((qh[ib] << (7 - 2 * l)) & 256)));
            for (int j = 0; j < 4; j++) {
                y[j]     = db * g1[j] * sign(signs[l], j);
                y[j + 4] = db * g2[j] * sign(signs[l], j + 4);
            }
        }
    }
}

static void iq4_xs(const uint8_t * b, float * y) {  // d | scales_h | scales_l[4] | qs[128]
    const float d = half(b);
    uint16_t sh;
    memcpy(&sh, b + 2, 2);
    const uint8_t * sl = b + 4, * qs = b + 8;
    for (int ib = 0; ib < 8; ib++, qs += 16, y += 32) {
        const int ls = ((sl[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((sh >> 2 * ib) & 3) << 4);
        const float dl = d * (ls - 32);
        for (int j = 0; j < 16; j++) {
            y[j]      = dl * kvalues_iq4nl[qs[j] & 0xf];
            y[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
        }
    }
}

static void q3_K(const uint8_t * b, float * y) {  // hmask[32] | qs[64] | scales[12] | d
    const uint8_t * hm = b, * q = b + 32, * s = b + 96;
    const float d = half(b + 108);
    for (int i = 0; i < 256; i++) {
        const int g = i / 16, l = i % 32;
        const int sc = (((s[g % 8] >> (g / 8 * 4)) & 0xF) | (((s[8 + g % 4] >> (g / 4 * 2)) & 3) << 4)) - 32;
        const int v = ((q[i / 128 * 32 + l] >> (i % 128 / 32 * 2)) & 3) | (((hm[l] >> (i / 32)) & 1) << 2);
        y[i] = d * sc * (v - 4);
    }
}

static void q4_K(const uint8_t * b, float * y) {  // d | dmin | scales[12] | qs[128]
    const float d = half(b), dmin = half(b + 2);
    const uint8_t * s = b + 4, * q = b + 16;
    for (int is = 0; is < 8; is++) {
        int sc, m;
        if (is < 4) {
            sc = s[is] & 63;
            m  = s[is + 4] & 63;
        } else {
            sc = (s[is + 4] & 0xF) | ((s[is - 4] >> 6) << 4);
            m  = (s[is + 4] >> 4)  | ((s[is] >> 6) << 4);
        }
        const float d1 = d * sc, m1 = dmin * m;
        const int shift = is % 2 * 4;
        for (int l = 0; l < 32; l++) *y++ = d1 * ((q[is / 2 * 32 + l] >> shift) & 0xF) - m1;
    }
}

static void q6_K(const uint8_t * b, float * y) {  // ql[128] | qh[64] | scales[16] | d
    const uint8_t * ql = b, * qh = b + 128;
    const int8_t * sc = (const int8_t *) (b + 192);
    const float d = half(b + 208);
    for (int i = 0; i < 256; i++) {
        const int part = i / 128, quarter = i % 128 / 32, l = i % 32;
        const int lo = (ql[part * 64 + quarter % 2 * 32 + l] >> (quarter / 2 * 4)) & 0xF;
        const int hi = (qh[part * 32 + l] >> (2 * quarter)) & 3;
        y[i] = d * sc[i / 16] * ((lo | hi << 4) - 32);
    }
}

static void q8_0(const uint8_t * b, float * y) {  // d | qs[32]
    const float d = half(b);
    for (int j = 0; j < 32; j++) y[j] = (int8_t) b[2 + j] * d;
}

static void iq4_nl(const uint8_t * b, float * y) {  // d | qs[16]
    const float d = half(b);
    for (int j = 0; j < 16; j++) {
        y[j]      = d * kvalues_iq4nl[b[2 + j] & 0xf];
        y[j + 16] = d * kvalues_iq4nl[b[2 + j] >> 4];
    }
}

static void f32(const uint8_t * b, float * y) { memcpy(y, b, 4); }
static void f16(const uint8_t * b, float * y) { *y = half(b); }
static void bf16(const uint8_t * b, float * y) {
    uint16_t u;
    memcpy(&u, b, 2);
    *y = std::bit_cast<float>((uint32_t) u << 16);
}

struct format { uint32_t type, values, bytes; void (*block)(const uint8_t *, float *); };
static const format FORMATS[] = {
    {Q_F32, 1, 4, f32},          {Q_F16, 1, 2, f16},        {Q_BF16, 1, 2, bf16},       {Q_Q8_0, 32, 34, q8_0},
    {Q_Q3_K, 256, 110, q3_K},    {Q_Q4_K, 256, 144, q4_K},    {Q_Q6_K, 256, 210, q6_K},  {Q_IQ3_XXS, 256, 98, iq3_xxs},
    {Q_IQ3_S, 256, 110, iq3_s},  {Q_IQ4_XS, 256, 136, iq4_xs}, {Q_IQ4_NL, 32, 18, iq4_nl},
};

static const format * find(uint32_t type) {
    for (const format & f : FORMATS) if (f.type == type) return &f;
    return nullptr;
}

size_t q_row_bytes(uint32_t type, uint64_t n) {
    const format * f = find(type);
    return f && n % f->values == 0 ? n / f->values * f->bytes : 0;
}

void q_dequant_row(uint32_t type, const void * src, float * dst, int n) {
    const format * f = find(type);
    if (!f || n % f->values) { fprintf(stderr, "q_dequant_row: type %u, n %d\n", type, n); abort(); }
    for (int i = 0; i < n / (int) f->values; i++) f->block((const uint8_t *) src + i * f->bytes, dst + i * f->values);
}
