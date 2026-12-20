#include "pack.h"
#include "directio.h"
#include "gguf.h"
#include "q4o_file.h"
#include "quant_ref.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <fstream>
#include <json.hpp>
#include <map>
#include <memory>
#include <vector>

// Appends to a file through one O_DIRECT buffer. Sequential 64 MiB direct writes are what gave the fastest files.
struct writer {
    static constexpr size_t CAP = 64 << 20;
    int fd;
    uint64_t at;          // file offset of buf[0], 4096-aligned
    size_t fill = 0;
    bool ok = true, parts = false;
    uint32_t crc = 0, part = 0;  // of everything appended since the last reset of each
    uint8_t * buf = (uint8_t *) dio_alloc(CAP);
    ~writer() { free(buf); }

    uint64_t pos() const { return at + fill; }
    void flush() {        // only a last, padded flush may be partial
        ok = ok && dio_write(fd, buf, fill, at);
        at += fill;
        fill = 0;
    }
    // n bytes from memory, or of the source file, or zeros if src < 0
    bool append(int src, uint64_t off, uint64_t n, const void * mem = nullptr) {
        while (n && ok) {
            const size_t take = std::min<uint64_t>(n, CAP - fill);
            if (mem) memcpy(buf + fill, (const uint8_t *) mem + off, take);
            else if (src < 0) memset(buf + fill, 0, take);
            else if (!dio_read_range(src, buf + fill, take, off)) return false;
            crc = crc32c(crc, buf + fill, take);
            if (parts) part = crc32c(part, buf + fill, take);
            fill += take; off += take; n -= take;
            if (fill == CAP) flush();
        }
        return ok;
    }
    bool pad(uint64_t to = DIO_ALIGN) { return append(-1, 0, align_up(pos(), to) - pos()); }
};

// The order in which a decode step uses them. Each layer has the ones its type needs.
static const char * const LAYER_DENSE[] = {
    "ple_key.weight", "ple_value.weight", "ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight", "ple_conv1d.weight",
    "hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight",
    "attn_qkv_gate.weight", "ssm_beta_alpha.weight", "ssm_conv1d.weight", "ssm_a", "ssm_dt.bias", "ssm_norm.weight", "ssm_out.weight",
    "indexer.k_proj.weight", "indexer.k_norm.weight", "indexer.q_proj.weight", "indexer.q_norm.weight",
    "attn_q.weight", "attn_q_norm.weight", "attn_k.weight", "attn_k_norm.weight", "attn_v.weight", "attn_output.weight",
    "hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight",
    "ffn_gate_inp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_gate_inp_shexp.weight",
};
static const char * const HEAD_DENSE[] = {"output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", "output.weight"};

// The engine has these numbers built in, so a model with others must not be packed.
static std::string check_model(const gguf_file * g) {
    static const struct { const char * key; std::vector<uint64_t> want; } INTS[] = {
        {"embedding_length", {N_EMBD}}, {"expert_count", {N_EXPERT}}, {"expert_used_count", {N_USED}},
        {"expert_feed_forward_length", {N_FF}}, {"expert_shared_feed_forward_length", {N_FF}},
        {"attention.head_count", {16}}, {"attention.head_count_kv", {2}}, {"attention.key_length", {256}}, {"attention.value_length", {256}},
        {"rope.dimension_count", {64}}, {"rope.dimension_sections", {11, 11, 10, 0}}, {"full_attention_interval", {4}},
        {"ssm.conv_kernel", {4}}, {"ssm.state_size", {128}}, {"ssm.group_count", {16}}, {"ssm.time_step_rank", {32}}, {"ssm.inner_size", {4096}},
        {"hyper_connection.count", {N_HC}}, {"hyper_connection.low_rank", {HC_RANK}},
        {"attention.indexer.head_count", {4}}, {"attention.indexer.key_length", {128}}, {"attention.indexer.top_k", {2048}},
        {"ple.layers", {1}}, {"ple.ngram_size", {3}}, {"ple.heads_per_ngram", {8}}, {"ple.conv_kernel", {4}}, {"embedding_length_per_layer_input", {128}},
    };
    const std::string A = "qwen4exp.";
    std::vector<uint64_t> v;
    for (const auto & k : INTS) if (!gguf_u64s(g, (A + k.key).c_str(), v) || v != k.want) return A + k.key + " is not what qwen4.h has";
    if (!gguf_u64s(g, (A + "attention.compress_ratios").c_str(), v) || v.size() < N_LAYER) return A + "attention.compress_ratios is missing";
    for (int il = 0; il < N_LAYER; il++) if (v[il] != (is_full_attn(il) ? 4 : 0)) return A + "attention.compress_ratios is not 4 on full attention layers only";
    float eps, base;
    if (!gguf_f32(g, (A + "attention.layer_norm_rms_epsilon").c_str(), eps) || eps != RMS_EPS) return A + "attention.layer_norm_rms_epsilon is not what qwen4.h has";
    if (!gguf_f32(g, (A + "rope.freq_base").c_str(), base) || base != ROPE_BASE) return A + "rope.freq_base is not what qwen4.h has";
    return "";
}

static const struct { const char * group; std::vector<const char *> names; } PLAN_GROUPS[] = {  // requant.py has the same tensors
    {"qkvgate", {"attn_qkv_gate.weight"}}, {"output", {"output.weight"}}, {"ssmout", {"ssm_out.weight", "attn_output.weight"}}, {"attnq", {"attn_q.weight"}},
    {"hc", {"hc_attn_up.weight", "hc_attn_down_inject.weight", "hc_ffn_up.weight", "hc_ffn_down_inject.weight"}},
    {"shexp", {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}},
};

struct requant {
    std::map<std::string, uint32_t> type;  // by name without "blk.N."
    std::vector<std::unique_ptr<gguf_file, void (*)(gguf_file *)>> files;

    std::string open(const dense_plan & p) {
        if (p.plan.empty()) return p.files.empty() ? "" : "--requant needs a --plan";
        static const std::map<std::string, uint32_t> TYPES = {{"Q8_0", Q_Q8_0}, {"Q6_K", Q_Q6_K}, {"Q4_K", Q_Q4_K}, {"IQ4_XS", Q_IQ4_XS}, {"Q3_K", Q_Q3_K}, {"IQ3_S", Q_IQ3_S}, {"IQ3_XXS", Q_IQ3_XXS}, {"BF16", Q_BF16}};  // BF16: the reference pack, not for use  // nothing below 3 bits
        std::ifstream in(p.plan);
        const nlohmann::json j = nlohmann::json::parse(in, nullptr, false), types = j.is_object() ? j.value("types", nlohmann::json()) : nlohmann::json();
        if (!types.is_object() || types.empty()) return p.plan + ": not a plan, {\"types\": {GROUP: TYPE}}";
        for (const auto & [group, t] : types.items()) {
            const auto g = std::find_if(std::begin(PLAN_GROUPS), std::end(PLAN_GROUPS), [&](const auto & x) { return group == x.group; });
            const auto ty = t.is_string() ? TYPES.find(t.get<std::string>()) : TYPES.end();
            if (g == std::end(PLAN_GROUPS) || ty == TYPES.end()) return p.plan + ": unknown group or type, " + group + ": " + t.dump();
            for (const char * name : g->names) type[name] = ty->second;
        }
        for (const std::string & f : p.files) {
            std::string err;
            files.emplace_back(gguf_open(f.c_str(), err), gguf_close);
            if (!files.back()) return err;
        }
        return "";
    }
    // the tensor to pack in place of t of g, and its file; null: nobody has it in the planned type
    std::pair<const gguf_file *, const gguf_tensor *> find(const gguf_file * g, const gguf_tensor * t) const {
        const auto want = type.find(t->name.rfind("blk.", 0) == 0 ? t->name.substr(t->name.find('.', 4) + 1) : t->name);
        if (want == type.end() || want->second == t->type) return {g, t};
        for (const auto & f : files) {
            const gguf_tensor * v = gguf_find(f.get(), t->name.c_str());
            if (v && v->type == want->second && std::equal(v->ne, v->ne + 4, t->ne)) return {f.get(), v};
        }
        return {nullptr, nullptr};
    }
};

static std::string write_toc(int out, q4o_header & h, std::vector<uint8_t> & toc, const std::vector<q4o_tensor> & dense) {
    // The header goes last, so a killed run leaves no valid file.
    if (!dense.empty()) memcpy(toc.data() + sizeof(uint64_t) * N_LAYER * N_EXPERT + sizeof(q4o_ple), dense.data(), dense.size() * sizeof(q4o_tensor));
    h.toc_crc = crc32c(0, toc.data(), toc.size());
    const size_t head = align_up(h.toc_off + h.toc_bytes, DIO_ALIGN);
    uint8_t * buf = (uint8_t *) dio_alloc(head);
    memset(buf, 0, head);
    memcpy(buf + h.toc_off, toc.data(), toc.size());
    bool ok = dio_write(out, buf + Q4O_HEADER_BYTES, head - Q4O_HEADER_BYTES, Q4O_HEADER_BYTES) && fsync(out) == 0;
    memcpy(buf, &h, sizeof h);
    ok = ok && dio_write(out, buf, Q4O_HEADER_BYTES, 0) && fsync(out) == 0;
    free(buf);
    return ok ? "" : std::string("write: ") + strerror(errno);
}

static std::string pack(const gguf_file * g, int out, pack_what what, layer_range r, const requant & rq) {
    const bool experts_only = what == PACK_EXPERTS;
    std::vector<uint64_t> blocks;
    std::vector<std::string> arch;
    if (!gguf_strs(g, "general.architecture", arch) || arch[0] != "qwen4exp") return "not a qwen4exp model";
    if (!gguf_u64s(g, "qwen4exp.block_count", blocks)) return "no qwen4exp.block_count";
    const bool real = blocks[0] == N_LAYER + 1;             // block 40 is the MTP layer; anything smaller is a test file
    const int n_layer = real ? N_LAYER : (int) blocks[0];
    if (n_layer < 1 || n_layer > N_LAYER) return "unexpected block count " + std::to_string(blocks[0]);
    r.last = std::min(r.last, n_layer - 1);                  // a test file has fewer
    if (!r.valid()) return "no such layers";

    // dense tensors, in decode order
    std::vector<q4o_tensor> dense;
    std::vector<std::pair<const gguf_file *, const gguf_tensor *>> dense_src;
    q4o_ple ple{};
    const gguf_tensor * embd = nullptr, * ple_tab = nullptr;
    std::vector<uint8_t> vocab;
    if (!experts_only) {
        if (real) if (const std::string e = check_model(g); !e.empty()) return e;
        uint64_t at = 0;
        std::string err;
        const auto add = [&](const gguf_tensor * base) {
            const auto [file, t] = rq.find(g, base);
            if (!t) { err = base->name + ": no --requant file has it in the planned type"; return false; }
            q4o_tensor d{};
            err = t->name + ": unexpected name or shape";
            if (t->name.size() >= sizeof d.name || t->ne[2] != 1 || t->ne[3] != 1) return false;
            strcpy(d.name, t->name.c_str());
            d.type = t->type, d.ne0 = (uint32_t) t->ne[0], d.ne1 = (uint32_t) t->ne[1], d.off = align_up(at, 256), d.bytes = t->bytes;
            at = d.off + d.bytes;
            dense.push_back(d), dense_src.emplace_back(file, t);
            return true;
        };
        size_t known = 0;
        for (int il = r.first; il <= r.last; il++) {
            for (const char * suffix : LAYER_DENSE) {
                const gguf_tensor * t = gguf_find(g, ("blk." + std::to_string(il) + "." + suffix).c_str());
                if (t && !add(t)) return err;
            }
        }
        if (r.last == n_layer - 1) for (const char * name : HEAD_DENSE) {
            const gguf_tensor * t = gguf_find(g, name);
            if (!t) return std::string(name) + ": missing";
            if (!add(t)) return err;
        }
        embd = gguf_find(g, "token_embd.weight"), ple_tab = gguf_find(g, "per_layer_token_embd.weight");
        if (!embd || embd->type != Q_IQ4_NL || embd->ne[0] != N_EMBD) return "token_embd.weight: missing, or not 2048 wide IQ4_NL";
        if (!ple_tab || ple_tab->type != Q_IQ4_NL || ple_tab->ne[0] != 128) return "per_layer_token_embd.weight: missing, or not 128 wide IQ4_NL";
        for (const gguf_tensor & t : gguf_tensors(g)) {     // nothing may be left behind unnoticed
            const int il = t.name.rfind("blk.", 0) == 0 ? atoi(t.name.c_str() + 4) : -1;
            if (il < 0 ? r.last == n_layer - 1 || &t == embd || &t == ple_tab : r.has(il)) known++;  // leaves out other layers and the MTP one, 40
        }
        if (known != dense.size() + 3 * (size_t) (r.last - r.first + 1) + 2) return "the model has tensors this packer does not know";

        std::vector<uint64_t> m, o, v, eos;
        if (!gguf_u64s(g, "qwen4exp.ple.layer_multipliers", m) || !gguf_u64s(g, "qwen4exp.ple.head_offsets", o) || m.size() != 3 || o.size() != 16 ||
            !gguf_u64s(g, "qwen4exp.ple.head_vocab_sizes", v) || !gguf_u64s(g, "qwen4exp.ple.eos_token_id", eos) || v.size() != 16) return "incomplete qwen4exp.ple.* metadata";
        for (int i = 0; i < 3; i++) ple.mult[i] = m[i];
        for (int i = 0; i < 16; i++) {
            if (v[i] == 0 || o[i] + v[i] > ple_tab->ne[1]) return "qwen4exp.ple: head " + std::to_string(i) + " reaches past the table";
            ple.head_off[i] = (uint32_t) o[i], ple.head_vocab[i] = (uint32_t) v[i];
        }
        ple.eos = (uint32_t) eos[0];

        std::vector<std::string> words;
        if (!gguf_strs(g, "tokenizer.ggml.tokens", words) || words.size() != embd->ne[1]) return "the vocabulary does not match token_embd";
        std::vector<uint32_t> head{(uint32_t) words.size()};
        std::string text;
        for (const std::string & t : words) text += t, head.push_back((uint32_t) text.size());
        vocab.resize(4 * head.size() + text.size());
        memcpy(vocab.data(), head.data(), 4 * head.size());
        memcpy(vocab.data() + 4 * head.size(), text.data(), text.size());
    }

    std::vector<uint8_t> toc(sizeof(uint64_t) * N_LAYER * N_EXPERT + sizeof(q4o_ple) + dense.size() * sizeof(q4o_tensor));
    uint64_t (*expert_off)[N_EXPERT] = (uint64_t (*)[N_EXPERT]) toc.data();
    memcpy(toc.data() + sizeof(uint64_t) * N_LAYER * N_EXPERT, &ple, sizeof ple);

    q4o_header h{};
    memcpy(h.magic, Q4O_MAGIC, 8);
    h.version = Q4O_VERSION;
    h.layer_first = r.first;
    h.layer_count = r.last - r.first + 1;
    h.toc_off = Q4O_HEADER_BYTES;
    h.toc_bytes = toc.size();
    h.n_dense = (uint32_t) dense.size();

    writer w{out, align_up(h.toc_off + h.toc_bytes, DIO_ALIGN)};
    const auto begin = [&](uint32_t id) { w.pad(); w.crc = 0; h.sec[h.n_sections++] = {id, 0, w.pos(), 0}; };
    const auto end = [&] { q4o_section & s = h.sec[h.n_sections - 1]; s.bytes = w.pos() - s.off, s.crc32c = w.crc; };
    const auto copy = [&](const gguf_file * f, const gguf_tensor * t) { return w.append(gguf_shard_fd(f, t->shard), t->file_off, t->bytes); };
    const auto io_error = [&](const std::string & what) { return std::string(w.ok ? "read " : "write ") + what + ": " + strerror(errno); };

    if (!experts_only) {
        begin(SEC_DENSE);
        const uint64_t base = w.pos();
        for (size_t i = 0; i < dense.size(); i++) {
            w.append(-1, 0, base + dense[i].off - w.pos());
            w.parts = true, w.part = 0;
            if (!copy(dense_src[i].first, dense_src[i].second)) return io_error(dense_src[i].second->name);
            dense[i].crc32c = w.part, w.parts = false;       // a board that loads some layers can still check them
        }
        end();
    }
    if (what != PACK_DENSE) begin(SEC_EXPERT);
    for (int il = r.first; il <= r.last && what != PACK_DENSE; il++) {
        const gguf_tensor * part[3];
        uint64_t bytes[3], size = 0;
        for (int p = 0; p < 3; p++) {
            static const char * const PART[] = {"gate", "up", "down"};
            const std::string name = "blk." + std::to_string(il) + ".ffn_" + PART[p] + "_exps.weight";
            part[p] = gguf_find(g, name.c_str());
            if (!part[p] || part[p]->ne[2] > N_EXPERT) return name + ": missing or too many experts";
            if (part[p]->ne[2] != part[0]->ne[2]) return name + ": expert count differs from gate";
            bytes[p] = part[p]->bytes / part[p]->ne[2];
            size += bytes[p];
        }
        const expert_rec & want = EXPERT_REC[xclass_of(il)];
        if (real && (size != want.size || bytes[0] != want.up_off || bytes[0] + bytes[1] != want.down_off || part[0]->ne[2] != N_EXPERT)) {
            return "layer " + std::to_string(il) + ": expert sizes differ from qwen4.h";
        }
        for (uint64_t e = 0; e < part[0]->ne[2]; e++) {
            expert_off[il][e] = w.pos();
            for (int p = 0; p < 3; p++) {
                if (!w.append(gguf_shard_fd(g, part[p]->shard), part[p]->file_off + e * bytes[p], bytes[p])) {
                    return std::string(w.ok ? "read " : "write ") + part[p]->name + ": " + strerror(errno);
                }
            }
            w.pad();                                        // nothing to pad in the real model
        }
    }
    if (what != PACK_DENSE) end();
    if (what == PACK_ALL) {
        if (r.has(0)) {
            begin(SEC_EMBD);
            if (!copy(g, embd)) return io_error(embd->name);
            end();
        }
        if (r.has(PLE_LAYER)) {
            begin(SEC_PLE);
            if (!copy(g, ple_tab)) return io_error(ple_tab->name);
            end();
        }
        begin(SEC_VOCAB);
        w.append(-1, 0, vocab.size(), vocab.data());
        end();
    }
    w.pad();
    w.flush();
    if (!w.ok) return std::string("write: ") + strerror(errno);

    return write_toc(out, h, toc, dense);
}

// Block 40: its dense tensors, the rows of the output matrix it guesses from, its experts as one tensor with a record gate | up | down per row.
static std::string pack_mtp(const gguf_file * g, int out, const requant & rq) {
    struct piece { const gguf_file * f; const gguf_tensor * t; uint64_t off, bytes; };
    struct item { q4o_tensor d; std::vector<piece> from; };
    std::vector<item> items;
    uint64_t at = 0;
    const auto add = [&](const std::string & name, uint32_t type, uint32_t ne0, uint32_t ne1, std::vector<piece> from) {
        item x{{}, std::move(from)};
        snprintf(x.d.name, sizeof x.d.name, "%s", name.c_str());
        x.d.type = type, x.d.ne0 = ne0, x.d.ne1 = ne1, x.d.off = align_up(at, 256);
        for (const piece & p : x.from) x.d.bytes += p.bytes;
        at = x.d.off + x.d.bytes;
        items.push_back(std::move(x));
    };
    const std::string B = "blk." + std::to_string(MTP_LAYER) + ".";
    std::vector<std::string> names(std::begin(LAYER_DENSE), std::end(LAYER_DENSE));
    for (const char * n : {"eh_proj", "enorm", "hnorm", "hc_head_norm", "hc_head_down", "hc_head_up"}) names.push_back(std::string("nextn.") + n + ".weight");
    for (const std::string & n : names) {
        const gguf_tensor * t = gguf_find(g, (B + n).c_str());
        if (!t) continue;  // a layer of the other kind has it; what is really missing shows when the file is loaded
        if (t->name.size() >= sizeof(q4o_tensor::name) || t->ne[2] != 1 || t->ne[3] != 1) return t->name + ": unexpected name or shape";
        // a norm per stream may be stored as 2048 x 4
        const bool flat = n.find("norm") != std::string::npos;
        add(t->name, t->type, (uint32_t) (flat ? t->ne[0] * t->ne[1] : t->ne[0]), flat ? 1 : (uint32_t) t->ne[1], {{g, t, 0, t->bytes}});
    }
    if (items.empty()) return "the model has no block " + std::to_string(MTP_LAYER);
    const gguf_tensor * o = gguf_find(g, "output.weight");
    if (!o || o->ne[0] != N_EMBD || o->ne[1] != N_VOCAB) return "output.weight: missing or of another shape";
    const auto [of, ot] = rq.find(g, o);
    if (!ot) return "output.weight: no --requant file has it in the planned type";
    const uint64_t row = ot->bytes / N_VOCAB;
    add("mtp.output", ot->type, N_EMBD, N_DRAFT, {{of, ot, 0, row * DRAFT_ROWS}, {of, ot, row * DRAFT_CONTROL, row * (N_VOCAB - DRAFT_CONTROL)}});
    std::vector<piece> records;
    const gguf_tensor * part[3];
    for (int p = 0; p < 3; p++) {
        const std::string name = B + (const char * []) {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}[p];
        part[p] = gguf_find(g, name.c_str());
        if (!part[p] || part[p]->type != Q_Q4_K || part[p]->ne[2] != N_EXPERT || part[p]->bytes != (uint64_t) N_EXPERT * EXPERT_REC[MTP_XCLASS].up_off) return name + ": missing, or not Q4_K";
    }
    for (uint64_t e = 0; e < N_EXPERT; e++) for (const gguf_tensor * t : part) records.push_back({g, t, e * (t->bytes / N_EXPERT), t->bytes / N_EXPERT});
    add("mtp.experts", Q_Q4_K, 3 * N_EMBD * N_FF, N_EXPERT, std::move(records));

    q4o_header h{};
    memcpy(h.magic, Q4O_MAGIC, 8);
    h.version = Q4O_VERSION, h.layer_first = MTP_LAYER, h.layer_count = 1, h.toc_off = Q4O_HEADER_BYTES, h.n_dense = (uint32_t) items.size(), h.n_sections = 1;
    std::vector<uint8_t> toc(sizeof(uint64_t) * N_LAYER * N_EXPERT + sizeof(q4o_ple) + items.size() * sizeof(q4o_tensor));
    h.toc_bytes = toc.size();
    writer w{out, align_up(h.toc_off + h.toc_bytes, DIO_ALIGN)};
    const uint64_t base = w.pos();
    std::vector<q4o_tensor> dense;
    for (item & x : items) {
        w.append(-1, 0, base + x.d.off - w.pos());
        w.parts = true, w.part = 0;
        for (const piece & p : x.from) if (!w.append(gguf_shard_fd(p.f, p.t->shard), p.t->file_off + p.off, p.bytes)) return std::string(w.ok ? "read " : "write ") + p.t->name + ": " + strerror(errno);
        x.d.crc32c = w.part, w.parts = false;
        dense.push_back(x.d);
    }
    h.sec[0] = {SEC_DENSE, w.crc, base, w.pos() - base};
    w.pad();
    w.flush();
    if (!w.ok) return std::string("write: ") + strerror(errno);
    return write_toc(out, h, toc, dense);
}

int pack_run(const char * gguf, const char * out, pack_what what, std::string & err, layer_range layers, const dense_plan & plan) {
    requant rq;
    if (err = rq.open(plan); !err.empty()) return 1;
    gguf_file * g = gguf_open(gguf, err);
    if (!g) return 1;
    const std::string tmp = std::string(out) + ".tmp";
    const int fd = open(tmp.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_DIRECT | O_CLOEXEC, 0644);
    if (fd < 0) {
        err = tmp + ": " + strerror(errno);
    } else {
        err = what == PACK_MTP ? pack_mtp(g, fd, rq) : pack(g, fd, what, layers, rq);
        close(fd);
        if (err.empty() && rename(tmp.c_str(), out)) err = std::string(out) + ": " + strerror(errno);
        if (!err.empty()) unlink(tmp.c_str());
    }
    gguf_close(g);
    return !err.empty();
}
