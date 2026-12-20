// Qwen4-35B-A3B, unsloth UD-IQ3_XXS: the constants everything is written for.
#pragma once
#include <cstdint>

constexpr int N_LAYER = 40, N_EMBD = 2048, N_HC = 4, HC_RANK = 256, N_VOCAB = 248320;
constexpr int N_EXPERT = 256, N_USED = 8, N_FF = 512;
constexpr int TOKEN_END_OF_TEXT = 248044, TOKEN_IM_END = 248046;
constexpr float RMS_EPS = 1e-6f, ROPE_BASE = 1e7f;

struct layer_range {  // first to last, both included: a board may hold only a part of the model
    int first = 0, last = N_LAYER - 1;
    constexpr bool has(int il) const { return il >= first && il <= last; }
    constexpr bool valid() const { return first >= 0 && first <= last && last < N_LAYER; }
};
constexpr int PLE_LAYER = 1;

constexpr bool is_full_attn(int il) { return il % 4 == 3; }

// experts come in three precisions by layer: 0-23, 24-31, 32-39
constexpr int xclass_of(int il) { return il < 24 ? 0 : il < 32 ? 1 : 2; }

struct expert_rec { uint32_t size, up_off, down_off; };  // gate at 0
constexpr expert_rec EXPERT_REC[4] = {
    {1253376, 401408,  802816},  // gate, up IQ3_XXS; down IQ3_S
    {1703936, 557056, 1114112},  // gate, up IQ4_XS;  down Q4_K
    {1458176, 450560,  901120},  // gate, up IQ3_S;   down IQ4_XS
    {1769472, 589824, 1179648},  // the MTP layer: all Q4_K
};

constexpr uint32_t EXPERT_TYPE[4][2] = {{18, 21}, {23, 12}, {21, 23}, {12, 12}};  // ggml type ids: gate and up, down

// The MTP layer, block 40: from the last residual of position p - 1 and the token at p it guesses the token at p + 1. It only guesses, so it
// may see less than the model does: the last MTP_WINDOW positions instead of a selection of all, and of the vocabulary the first
// DRAFT_ROWS tokens (the ids are in the order of the merges, so these are the frequent ones: all of two samples) and the control tokens.
constexpr int MTP_LAYER = N_LAYER, MTP_XCLASS = 3, MTP_WINDOW = 2048;
constexpr int DRAFT_ROWS = 98304, DRAFT_CONTROL = TOKEN_END_OF_TEXT, N_DRAFT = DRAFT_ROWS + N_VOCAB - DRAFT_CONTROL;
constexpr int draft_token(int row) { return row < DRAFT_ROWS ? row : row - DRAFT_ROWS + DRAFT_CONTROL; }

constexpr int MAX_CTX = 131072;  // what the model was made for
// Keys and values in memory: per position int8 K (2 heads x 256) | int8 V | a half per 32 of them, their scale: what Q8_0 does
constexpr int KV_ROW = 1024 + 1024 / 32 * 2;
constexpr int IX_ROW = 128 + 128 / 32 * 2;  // the index key of a block of positions, the same way
constexpr int QSA_BLOCK = 4, QSA_TOP = 512;  // full attention sees the 512 best blocks of 4 positions, and the incomplete last one
constexpr int QSA_CELLS = QSA_TOP * QSA_BLOCK + QSA_BLOCK - 1;  // so never more positions than this
