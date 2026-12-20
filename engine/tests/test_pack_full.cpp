// usage: test_pack_full FIXTURE_DIR
#undef NDEBUG
#include "directio.h"
#include "gguf.h"
#include "pack.h"
#include "q4o_file.h"
#include "quant_ref.h"
#include "weights.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <unistd.h>

static std::vector<uint8_t> bytes_at(int fd, uint64_t off, size_t n) {
    std::vector<uint8_t> v(n);
    assert(dio_read_range(fd, v.data(), n, off));
    return v;
}

static void poke(const std::string & path, uint64_t off, const void * p, size_t n) {
    const int fd = open(path.c_str(), O_RDWR);
    assert(fd >= 0 && pwrite(fd, p, n, (off_t) off) == (ssize_t) n);
    close(fd);
}

int main(int, char ** argv) {
    const std::string dir = argv[1], shard1 = dir + "/tiny-00001-of-00002.gguf", out = dir + "/full.q4o";
    std::string err;
    if (pack_run(shard1.c_str(), out.c_str(), PACK_ALL, err) != 0) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    assert(q4o_verify(out.c_str(), err) && q4o_info(out.c_str(), err) && !q4o_info(shard1.c_str(), err) && err.find("magic") != std::string::npos);

    q4o_file f;
    if (!q4o_open(out.c_str(), f, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    gguf_file * g = gguf_open(shard1.c_str(), err);
    assert(g);

    // every tensor that is not an expert or a table is in the dense section, byte for byte, on 256
    const q4o_section * dense = q4o_sec(f, SEC_DENSE);
    size_t n = 0;
    for (const gguf_tensor & t : gguf_tensors(g)) {
        if (t.name.find("_exps") != std::string::npos || t.name == "token_embd.weight" || t.name == "per_layer_token_embd.weight") continue;
        const bool blk = t.name.rfind("blk.", 0) == 0;
        const int il = blk ? atoi(t.name.c_str() + 4) : -1;
        const q4o_tensor * d = q4o_dense(f, il, blk ? strchr(t.name.c_str() + 4, '.') + 1 : t.name.c_str());
        if (!d) { fprintf(stderr, "%s is not packed\n", t.name.c_str()); return 1; }
        assert(d->type == t.type && d->ne0 == t.ne[0] && d->ne1 == t.ne[1] && d->bytes == t.bytes && d->off % 256 == 0);
        assert(bytes_at(f.fd, dense->off + d->off, d->bytes) == bytes_at(gguf_shard_fd(g, t.shard), t.file_off, t.bytes));
        n++;
    }
    assert(n == f.dense.size() && !q4o_dense(f, 0, "nope") && !q4o_dense(f, 5, "hc_attn_up.weight"));

    // PLE constants and table rows; row 56 crosses a page
    assert(f.ple.mult[0] == (1ull << 40) + 1 && f.ple.mult[2] == 5 && f.ple.head_off[15] == 90 && f.ple.head_vocab[3] == 6 && f.ple.eos == 7);
    const gguf_tensor * ple = gguf_find(g, "per_layer_token_embd.weight"), * embd = gguf_find(g, "token_embd.weight");
    for (const uint32_t row : {0u, 56u, 99u}) {
        float got[128], want[128];
        q_dequant_row(Q_IQ4_NL, bytes_at(gguf_shard_fd(g, ple->shard), ple->file_off + 72ull * row, 72).data(), want, 128);
        assert(q4o_ple_row(f, row, got) && memcmp(got, want, sizeof got) == 0);
    }
    float e[2048], we[2048];
    assert(!q4o_ple_row(f, 100, e));
    for (const int32_t tok : {0, 63}) {
        q_dequant_row(Q_IQ4_NL, bytes_at(gguf_shard_fd(g, embd->shard), embd->file_off + 1152ull * tok, 1152).data(), we, 2048);
        assert(q4o_embd_row(f, tok, e) && memcmp(e, we, sizeof e) == 0);
    }
    assert(!q4o_embd_row(f, -1, e) && !q4o_embd_row(f, 64, e));
    std::vector<std::string> vocab;
    assert(q4o_vocab(f, vocab) && vocab.size() == 64 && vocab[0] == "tok0" && vocab[63] == "tok63");

    // a range: layer 1 brings the PLE table, the last layer the head, layer 0 would bring the embedding
    const std::string part = dir + "/part.q4o";
    assert(pack_run(shard1.c_str(), part.c_str(), PACK_ALL, err, {1, 1}) == 0 && q4o_verify(part.c_str(), err));
    q4o_file h;
    if (!q4o_open(part.c_str(), h, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    assert(q4o_layers(h).first == 1 && q4o_layers(h).last == 1 && q4o_sec(h, SEC_PLE) && !q4o_sec(h, SEC_EMBD) && !q4o_embd_row(h, 0, e));
    assert(!q4o_dense(h, 0, "hc_attn_up.weight") && q4o_dense(h, 1, "hc_attn_up.weight") && q4o_dense(h, -1, "output.weight"));
    assert(h.expert_off[0][0] == 0 && bytes_at(h.fd, h.expert_off[1][2], 4096) == bytes_at(f.fd, f.expert_off[1][2], 4096));
    for (const q4o_tensor & t : f.dense) {
        const auto w = bytes_at(f.fd, dense->off + t.off, t.bytes);
        assert(crc32c(0, w.data(), w.size()) == t.crc32c);
    }
    dense_layout d;
    assert(plan_dense(h, {1, 1}, d, err) && d.at.size() + 4 == h.dense.size() /* the head belongs to layer 39 */ && !plan_dense(h, {0, 1}, d, err) && err.find("0-1") != std::string::npos);
    assert(pack_run(shard1.c_str(), part.c_str(), PACK_ALL, err, {0, 0}) == 0);
    q4o_file h0;
    assert(q4o_open(part.c_str(), h0, err) && q4o_sec(h0, SEC_EMBD) && !q4o_sec(h0, SEC_PLE) && !q4o_dense(h0, -1, "output.weight"));
    std::filesystem::remove(part);
    layer_range lr;
    assert(parse_layers("3-17", lr) && lr.first == 3 && lr.last == 17);
    for (const char * bad : {"", "3", "5-4", "0-40", "-1-3", "1-2x"}) assert(!parse_layers(bad, lr));

    // test_open_rejects_bad_files
    const auto refused = [&](const char * what, auto && damage) {
        const std::string bad = dir + "/bad.q4o";
        std::filesystem::copy_file(out, bad, std::filesystem::copy_options::overwrite_existing);
        damage(bad);
        q4o_file b;
        const bool ok = !q4o_open(bad.c_str(), b, err) && err.find(what) != std::string::npos;
        if (!ok) fprintf(stderr, "damage '%s' gave: %s\n", what, err.c_str());
        std::filesystem::remove(bad);
        return ok;
    };
    assert(refused("size", [&](const std::string & p) { std::filesystem::resize_file(p, std::filesystem::file_size(p) - 4096); }));
    assert(refused("toc", [&](const std::string & p) { const uint8_t x = (uint8_t) (bytes_at(f.fd, f.h.toc_off + 9, 1)[0] ^ 1); poke(p, f.h.toc_off + 9, &x, 1); }));
    assert(refused("version", [&](const std::string & p) { const uint32_t v = 2; poke(p, 8, &v, 4); }));
    const std::string eo = dir + "/eo.q4o";  // an experts-only file has no dense section
    assert(pack_run(shard1.c_str(), eo.c_str(), PACK_EXPERTS, err) == 0);
    q4o_file b;
    assert(!q4o_open(eo.c_str(), b, err) && err.find("SEC_DENSE") != std::string::npos);
    std::filesystem::remove(eo);
    // --mtp on a real block 40 is checked on the board (q4o-check mtp): it has only one size, 740 MB
    assert(pack_run(shard1.c_str(), eo.c_str(), PACK_MTP, err) != 0 && err.find("no block 40") != std::string::npos && !std::filesystem::exists(eo));
    assert(!q4o_open_mtp(out.c_str(), b, err) && err.find("--mtp") != std::string::npos);

    // test_plan: planned tensors come from the requantized file, the others from the model; as a file of its own it goes over the pack
    const std::string plan = dir + "/plan.json", dense_only = dir + "/dense.q4o", rq = dir + "/requant.gguf";
    const auto with_plan = [&](const char * text, pack_what what) { std::ofstream(plan) << text; return pack_run(shard1.c_str(), dense_only.c_str(), what, err, {}, {plan, {rq}}) == 0; };
    assert(!with_plan(R"({"types": {"outptu": "Q4_K"}})", PACK_DENSE) && !with_plan(R"({"types": {"output": "Q2_K"}})", PACK_DENSE) && !with_plan("{", PACK_DENSE));
    assert(!with_plan(R"({"types": {"output": "IQ3_S"}})", PACK_DENSE) && err.find("output.weight") != std::string::npos);
    assert(with_plan(R"({"types": {"output": "Q4_K", "ssmout": "Q4_K"}})", PACK_DENSE));
    gguf_file * q = gguf_open(rq.c_str(), err);
    assert(q && !q4o_open(dense_only.c_str(), b, err));
    for (const pack_what what : {PACK_DENSE, PACK_ALL}) {
        if (what == PACK_ALL) assert(with_plan(R"({"types": {"output": "Q4_K", "ssmout": "Q4_K"}})", what));
        q4o_file o;
        if (!q4o_open((what == PACK_ALL ? dense_only : out + "," + dense_only).c_str(), o, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
        assert(o.dense.size() == f.dense.size() && o.id != f.id && bytes_at(o.fd, o.expert_off[1][2], 4096) == bytes_at(f.fd, f.expert_off[1][2], 4096));
        size_t changed = 0;
        for (size_t i = 0; i < f.dense.size(); i++) {
            const q4o_tensor & a = f.dense[i], & c = o.dense[i];
            const gguf_tensor * v = gguf_find(q, c.name);
            assert(!strcmp(a.name, c.name) && c.type == (v ? Q_Q4_K : a.type) && c.ne1 == a.ne1);
            assert(bytes_at(o.dense_fd, o.dense_off + c.off, c.bytes) == (v ? bytes_at(gguf_shard_fd(q, 0), v->file_off, v->bytes) : bytes_at(f.fd, f.dense_off + a.off, a.bytes)));
            changed += v != nullptr;
        }
        assert(changed == 3);
    }
    gguf_close(q);
    std::filesystem::remove(dense_only);
    std::filesystem::remove(out);
    gguf_close(g);
    puts("test_pack_full OK");
}
