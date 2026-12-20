// usage: test_gguf FIXTURE_DIR
#undef NDEBUG
#include "gguf.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <unistd.h>

int main(int, char ** argv) {
    const std::string dir = argv[1];
    std::string err;
    gguf_file * f = gguf_open((dir + "/tiny-00001-of-00002.gguf").c_str(), err);
    if (!f) { fprintf(stderr, "open: %s\n", err.c_str()); return 1; }

    const gguf_tensor * down = gguf_find(f, "blk.1.ffn_down_exps.weight");
    assert(down && down->ne[0] == 256 && down->ne[1] == 256 && down->ne[2] == 4 && down->ne[3] == 1);
    assert(down->type == 12 && down->bytes == 4 * 256 * 144 && down->shard == 0);
    assert(gguf_find(f, "per_layer_token_embd.weight")->shard == 1);
    assert(!gguf_find(f, "blk.2.ffn_down_exps.weight"));

    std::vector<uint64_t> u;
    assert(gguf_u64s(f, "qwen4exp.block_count", u) && u.size() == 1 && u[0] == 2);
    assert(gguf_u64s(f, "qwen4exp.ple.layer_multipliers", u) && u.size() == 3 && u[0] == (1ull << 40) + 1);
    assert(!gguf_u64s(f, "no.such.key", u) && !gguf_u64s(f, "tokenizer.ggml.tokens", u));
    float eps;
    assert(gguf_f32(f, "qwen4exp.attention.layer_norm_rms_epsilon", eps) && eps == 1e-6f);
    std::vector<std::string> s;
    assert(gguf_strs(f, "tokenizer.ggml.tokens", s) && s.size() == 64 && s[63] == "tok63");
    assert(gguf_strs(f, "general.architecture", s) && s.size() == 1 && s[0] == "qwen4exp");

    // the last tensor of shard 1 ends inside the file, and the shard fds bypass the page cache
    assert(fcntl(gguf_shard_fd(f, 0), F_GETFL) & O_DIRECT);
    gguf_close(f);

    assert(!gguf_open((dir + "/truncated.gguf").c_str(), err) && err.find("truncated") != std::string::npos);
    // a file that lost its tail: the header is whole, the last tensor is not
    namespace fs = std::filesystem;
    const std::string cut = dir + "/cut-0000", tail = "-of-00002.gguf";
    for (const char * i : {"1", "2"}) {
        fs::copy_file(dir + "/tiny-0000" + i + tail, cut + i + tail, fs::copy_options::overwrite_existing);
    }
    fs::resize_file(cut + "1" + tail, fs::file_size(cut + "1" + tail) - 4096);
    assert(!gguf_open((cut + "1" + tail).c_str(), err) && err.find("truncated") != std::string::npos);
    fs::remove(cut + "2" + tail);
    assert(!gguf_open((dir + "/tiny-00002-of-00002.gguf").c_str(), err));   // not the first shard
    assert(!gguf_open((dir + "/absent.gguf").c_str(), err) && err.find("absent.gguf") != std::string::npos);
    puts("test_gguf OK");
}
