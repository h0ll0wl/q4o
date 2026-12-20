#include "weights.h"
#include "directio.h"
#include "quant_ref.h"
#include <cstdlib>
#include <cstring>

static int layer_of(const q4o_tensor & t) { return strncmp(t.name, "blk.", 4) ? -1 : atoi(t.name + 4); }

bool plan_dense(const q4o_file & f, layer_range r, dense_layout & d, std::string & err) {
    const layer_range have = q4o_layers(f);
    if (!r.valid() || !have.has(r.first) || !have.has(r.last)) {
        err = "layers " + std::to_string(r.first) + "-" + std::to_string(r.last) + " are not in this file, it has " + std::to_string(have.first) + "-" + std::to_string(have.last);
        return false;
    }
    d = {r, {}, 0};
    for (const q4o_tensor & t : f.dense) {
        const int il = layer_of(t);
        if (il < 0 ? !r.has(N_LAYER - 1) : !r.has(il)) continue;  // the global tensors are the output head
        d.at.emplace_back(&t, d.bytes);
        d.bytes = align_up(d.bytes + t.bytes, 256);
    }
    return true;
}

bool plan_mtp(const q4o_file & f, size_t from, dense_layout & d, std::string & err) {
    d = {{MTP_LAYER, MTP_LAYER}, {}, align_up(from, 256)};
    for (const q4o_tensor & t : f.dense) d.at.emplace_back(&t, d.bytes), d.bytes = align_up(d.bytes + t.bytes, 256);
    if (f.dense.empty()) err = "no dense tensors";
    return !f.dense.empty();
}

struct binder {
    const dense_layout & d;
    const uint8_t * base;
    std::string & err;
    mat get(int il, const char * name, int ne0, int ne1, std::initializer_list<uint32_t> types) const {
        const std::string full = (il < 0 ? "" : "blk." + std::to_string(il) + ".") + name;
        const q4o_tensor * t = nullptr;
        size_t off = 0;
        for (const auto & [p, o] : d.at) if (full == p->name) t = p, off = o;
        bool ok = t && (int) t->ne0 == ne0 && (int) t->ne1 == ne1;
        if (ok) { ok = false; for (const uint32_t ty : types) ok |= t->type == ty; }
        if (!ok) {
            if (err.empty()) err = full + ": missing, or of an unexpected shape or type";
            return {};
        }
        return {t->type, base + off, ne0, ne1};
    }
    mat quant(int il, const char * n, int a, int b) const { return get(il, n, a, b, {Q_Q8_0, Q_Q6_K, Q_Q4_K, Q_IQ4_XS, Q_IQ3_S, Q_IQ3_XXS, Q_BF16}); }  // BF16: a reference, single token only
    mat real(int il, const char * n, int a, int b) const { return get(il, n, a, b, {Q_F32, Q_BF16}); }
    const float * f32(int il, const char * n, int a, int b = 1) const { return (const float *) get(il, n, a, b, {Q_F32}).p; }
    void layer(int il, layer_w & l) const {
        constexpr int HC = N_HC * N_EMBD;
        l.hc[0] = {f32(il, "hc_attn_norm.weight", HC), quant(il, "hc_attn_down_inject.weight", HC, HC_RANK + N_HC), quant(il, "hc_attn_up.weight", HC_RANK, HC)};
        l.hc[1] = {f32(il, "hc_ffn_norm.weight", HC), quant(il, "hc_ffn_down_inject.weight", HC, HC_RANK + N_HC), quant(il, "hc_ffn_up.weight", HC_RANK, HC)};
        if (is_full_attn(il) || il == MTP_LAYER) {
            l.attn = {quant(il, "attn_q.weight", N_EMBD, 8192), quant(il, "attn_k.weight", N_EMBD, 512), quant(il, "attn_v.weight", N_EMBD, 512),
                      quant(il, "attn_output.weight", 4096, N_EMBD), real(il, "indexer.k_proj.weight", N_EMBD, 128), real(il, "indexer.q_proj.weight", N_EMBD, 512),
                      f32(il, "attn_q_norm.weight", 256), f32(il, "attn_k_norm.weight", 256), f32(il, "indexer.k_norm.weight", 128), f32(il, "indexer.q_norm.weight", 128)};
        } else {
            l.gdn = {quant(il, "attn_qkv_gate.weight", N_EMBD, 12288), quant(il, "ssm_beta_alpha.weight", N_EMBD, 64), quant(il, "ssm_out.weight", 4096, N_EMBD),
                     f32(il, "ssm_conv1d.weight", 4, 8192), f32(il, "ssm_a", 32), f32(il, "ssm_dt.bias", 32), f32(il, "ssm_norm.weight", 128)};
        }
        l.moe = {real(il, "ffn_gate_inp.weight", N_EMBD, N_EXPERT), quant(il, "ffn_gate_shexp.weight", N_EMBD, N_FF), quant(il, "ffn_up_shexp.weight", N_EMBD, N_FF),
                 quant(il, "ffn_down_shexp.weight", N_FF, N_EMBD), real(il, "ffn_gate_inp_shexp.weight", N_EMBD, 1)};
    }
};

bool bind_mtp(const dense_layout & d, const uint8_t * base, mtp_w & m, std::string & err) {
    constexpr int HC = N_HC * N_EMBD, il = MTP_LAYER;
    err.clear();
    m = {};
    const binder b{d, base, err};
    b.layer(il, m.l);
    m.enorm = b.f32(il, "nextn.enorm.weight", N_EMBD), m.hnorm = b.f32(il, "nextn.hnorm.weight", HC);
    m.eh_proj = b.quant(il, "nextn.eh_proj.weight", 2 * N_EMBD, N_EMBD);
    m.head = {b.f32(il, "nextn.hc_head_norm.weight", HC), b.quant(il, "nextn.hc_head_down.weight", HC, HC_RANK), b.quant(il, "nextn.hc_head_up.weight", HC_RANK, HC)};
    m.output = b.quant(-1, "mtp.output", N_EMBD, N_DRAFT);
    m.experts = b.get(-1, "mtp.experts", 3 * N_EMBD * N_FF, N_EXPERT, {Q_Q4_K}).p;
    return err.empty();
}

bool bind_weights(const dense_layout & d, const uint8_t * base, model_w & m, std::string & err) {
    constexpr int HC = N_HC * N_EMBD;
    err.clear();
    m = {};
    const binder b{d, base, err};
    for (int il = d.layers.first; il <= d.layers.last; il++) b.layer(il, m.l[il]);
    if (d.layers.has(PLE_LAYER)) m.ple = {b.real(PLE_LAYER, "ple_key.weight", N_EMBD, HC), b.real(PLE_LAYER, "ple_value.weight", N_EMBD, N_EMBD), b.f32(PLE_LAYER, "ple_norm_key.weight", HC),
             b.f32(PLE_LAYER, "ple_norm_query.weight", HC), b.f32(PLE_LAYER, "ple_norm_conv.weight", HC), (const uint16_t *) b.get(PLE_LAYER, "ple_conv1d.weight", 4, HC, {Q_F16}).p};
    if (!d.layers.has(N_LAYER - 1)) return err.empty();
    m.head = {b.f32(-1, "output_hc_norm.weight", HC), b.quant(-1, "output_hc_down.weight", HC, HC_RANK), b.quant(-1, "output_hc_up.weight", HC_RANK, HC)};
    m.output = b.get(-1, "output.weight", N_EMBD, N_VOCAB, {Q_Q8_0, Q_Q6_K, Q_Q4_K, Q_IQ4_XS, Q_Q3_K, Q_IQ3_S, Q_BF16});  // the only one that may be Q3_K: k_gemm_q does not have it
    return err.empty();
}
