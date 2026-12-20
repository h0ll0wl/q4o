// CPU dequantizers: the reference the GPU kernels are tested against.
#pragma once
#include <cstddef>
#include <cstdint>

// ggml's numeric type ids
enum : uint32_t {
    Q_F32 = 0, Q_F16 = 1, Q_Q8_0 = 8, Q_Q3_K = 11, Q_Q4_K = 12, Q_Q6_K = 14, Q_IQ3_XXS = 18, Q_IQ4_NL = 20, Q_IQ3_S = 21,
    Q_IQ4_XS = 23, Q_BF16 = 30,
};

size_t q_row_bytes(uint32_t type, uint64_t n);  // 0 = type not in this model, or n not a whole number of blocks
void   q_dequant_row(uint32_t type, const void * src, float * dst, int n);
