// The dense tensors of a range of layers: where each goes in memory, and which role it has in the model.
#pragma once
#include "q4o_file.h"

struct mat { uint32_t type; const uint8_t * p; int n_in, n_out; };
struct hc_w { const float * norm; mat down, up; };                      // down: 256 rows, then 4 inject rows (not in the head)
struct gdn_w { mat qkvz, ba, out; const float * conv, * a, * dt, * norm; };
struct attn_w { mat q, k, v, out, ix_k, ix_q; const float * q_norm, * k_norm, * ix_k_norm, * ix_q_norm; };
struct ple_w { mat key, value; const float * norm_key, * norm_query, * norm_conv; const uint16_t * conv; };  // conv: halves
struct moe_w { mat router, gate, up, down, shexp_gate; };
struct layer_w { hc_w hc[2]; gdn_w gdn; attn_w attn; moe_w moe; };      // gdn or attn, by is_full_attn
struct model_w { layer_w l[N_LAYER]; ple_w ple; hc_w head; mat output; };

struct mtp_w { layer_w l; const float * enorm, * hnorm; mat eh_proj; hc_w head; mat output; const uint8_t * experts; };  // output: N_DRAFT rows; experts: all 256 records

struct dense_layout { layer_range layers; std::vector<std::pair<const q4o_tensor *, size_t>> at; size_t bytes = 0; };  // offsets in memory, on 256
bool plan_dense(const q4o_file &, layer_range, dense_layout &, std::string & err);       // false: the file does not hold these layers
bool plan_mtp(const q4o_file &, size_t from, dense_layout &, std::string & err);          // the whole file, at offsets from `from`
bool bind_mtp(const dense_layout &, const uint8_t * base, mtp_w &, std::string & err);
// base: where the layout was loaded, host memory for the reference, the arena for the GPU. Roles outside the range stay null.
bool bind_weights(const dense_layout &, const uint8_t * base, model_w &, std::string & err);  // false: a tensor is missing or of another shape
