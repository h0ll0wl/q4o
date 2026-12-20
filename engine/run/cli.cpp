// The commands (q4o serve, worker, run, ...) and their help are in commands.cpp. Without a command, as the units have it:
// q4o PACK --tokens FILE [-n 128] [--temp 0] [--top-k 0] [--top-p 1] [--seed 1] [options]
//   Text on stdout; token ids, speed and the lowest MemAvailable on stderr. The prompt is token ids, one per line (oracle/tok.py).
//   --text FILE instead: plain text, or --prompt TEXT. --first N: only so many tokens of it. With --prefixes DIR the state after the prompt is kept there, and
//   a second run starts from it: decoding after a long prompt without reading it again
// q4o PACK --serve PORT [--prefixes DIR] [--prefix-gib 8] [options]
//   The HTTP server (server.cpp). DIR keeps the states after prompts and answers.
// q4o PACK --layers 0-19 --worker PORT [--prefixes DIR] [options]     two boards: this one runs the first layers (worker.cpp) for
// q4o PACK --layers 20-39 --peer HOST:PORT --tokens ...|--serve ...      this one, which has the rest and the output
// options: [-c 4096] context, [--hot FILE] fill the expert cache from this profile and keep it up to date,
//   [--draft FILE] (a worker) the MTP layer, q4o-pack --mtp: guess the next token and start on it before the head has it,
//   [--cache MIB] [--free 600] [--ahead N] [--margin 0.05] [--graphs 1] [--chunk 0]   see q4o_opts in forward.h
#include "commands.h"
#include "directio.h"
#include "forward.h"
#include "request.h"
#include "server.h"
#include "state.h"
#include "tokenizer.h"
#include "watchdog.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <future>

int main(int argc, char ** argv) {
    request r;
    std::string err;
    const auto stop = [&](int rc) { fprintf(stderr, "q4o: %s\n", err.c_str()); return rc; };
    if (const int rc = start(argc, argv, r); rc >= 0) return rc;
    std::vector<int32_t> prompt;
    if (r.tokens) {
        std::ifstream f(r.tokens);
        for (int32_t t; f >> t;) prompt.push_back(t);
        if (!f.eof()) { err = std::string(r.tokens) + ": not a list of token ids"; return stop(1); }
        if (r.first && r.first < (int) prompt.size()) prompt.resize(r.first);
        if (!check_request((int) prompt.size(), r.n_predict, r.n_ctx, err)) return stop(1);
    }

    q4o_ctx * c = q4o_new(r.pack, {r.n_ctx, r.layers, r.cache_mib, r.free_mib, r.n_ahead, r.margin, r.graphs, r.chunk, r.draft}, err);
    if (!c) return stop(1);
    far_board far;
    if (!r.worker && c->layers.has(0) == (r.peer != nullptr)) { err = r.peer ? "a --peer runs the first layers, so layer 0 must not be here" : "the first layers are not here: a --peer must have them"; return stop(2); }
    if (r.worker ? !c->layers.has(0) || c->layers.has(N_LAYER - 1) : !c->layers.has(N_LAYER - 1)) { err = r.worker ? "a worker has the first layers and not the last" : "the last layers are not here"; return stop(2); }
    if (r.peer) {
        if (!far.parse(r.peer)) { err = std::string("--peer: not HOST:PORT: ") + r.peer; return stop(2); }
        far.mine = {LINK_VERSION, c->layers.first, c->layers.last, c->n_ctx, c->b.chunk, 0};
        if (!far.meet(300, 10)) { err = far.err; return stop(1); }  // it may still be starting, or a bench's worker may have the port
        q4o_meet(c, &far);
    }
    if (r.hot && !hot_load(c, r.hot, err) && !err.empty()) fprintf(stderr, "q4o: %s\n", err.c_str());  // it only starts cold
    if (r.miss_trace) c->counted.reset(new q4o_ctx::miss_count{std::vector<uint32_t>(N_LAYER * N_EXPERT), std::vector<uint32_t>(N_LAYER * N_EXPERT), 0, 0});
    if (r.worker) return q4o_work(c, r.worker, r.prefixes, r.prefix_gib, r.hot, r.miss_trace);
    if (r.port) { const int rc = serve(c, r); delete c; return rc; }
    std::vector<std::string> vocab;
    if (!q4o_vocab(c->f, vocab)) { err = "cannot read the vocabulary"; return stop(1); }
    if (r.text || r.prompt) {
        std::string text = r.prompt ? r.prompt : "";
        if (r.text) {
            std::ifstream f(r.text);
            text.assign(std::istreambuf_iterator<char>(f), {});
            if (!f) { err = std::string("cannot read ") + r.text; return stop(1); }
        }
        tokenizer tk;
        tk.init(vocab);
        tk.encode(text, prompt);
        fprintf(stderr, "%s: %zu tokens\n", r.text ? r.text : "the prompt", prompt.size());
        if (r.first && r.first < (int) prompt.size()) prompt.resize(r.first);
        if (!check_request((int) prompt.size(), r.n_predict, r.n_ctx, err)) return stop(1);
    }
    prefix_store kept;
    if (r.prefixes) {
        if (!kept.open(c, r.prefixes, (uint64_t) r.prefix_gib << 30, err)) return stop(1);
        if (const auto * e = kept.longest(kept.hashes(prompt), (int) prompt.size() - 1); e && !kept.load(c, *e, prompt, err)) fprintf(stderr, "q4o: %s\n", err.c_str());
        fprintf(stderr, "%d of %zu prompt tokens from a kept state\n", c->n_past, prompt.size());
    }
    std::vector<float> logits(N_VOCAB);
    using clk = std::chrono::steady_clock;
    const auto seconds = [](clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); };
    const auto there = [&] { far_health h{}; if (c->far && !far.call(M_HEALTH, 0, nullptr, 0, M_HEALTH, &h, sizeof h)) fprintf(stderr, "q4o: %s\n", far.err.c_str()); return h; };
    const far_health far_before = there();
    auto t0 = clk::now();
    double t_prompt = 0;
    if (const int n = (int) prompt.size() - 1; r.prefixes && c->n_past < n) {  // all but the last token, which has to run for the logits
        if (!q4o_prefill(c, prompt.data() + c->n_past, n - c->n_past, nullptr)) { err = c->err; return stop(1); }
        t_prompt = seconds(t0);
        if (!kept.save(c, err)) fprintf(stderr, "q4o: %s\n", err.c_str());
        t0 = clk::now();
    }
    if (!q4o_prefill(c, prompt.data() + c->n_past, (int) prompt.size() - c->n_past, logits.data())) { err = c->err; return stop(1); }
    t_prompt += seconds(t0);
    // For a study only, and slower: each generated token, each full-attention layer: position, layer, the QSA_TOP blocks it picked
    FILE * trace = r.trace_blocks ? fopen(r.trace_blocks, "wb") : nullptr;
    if (r.trace_blocks && !trace) { err = std::string("cannot write ") + r.trace_blocks; return stop(1); }
    const auto close_trace = std::shared_ptr<FILE>(trace, [](FILE * f) { if (f) fclose(f); });
    std::vector<int32_t> picked(QSA_TOP * QSA_BLOCK);
    if (trace) c->on_layer = [&](int il, const float *) {
        if (!is_full_attn(il) || (c->n_past + 1) / QSA_BLOCK <= QSA_TOP) return;
        if (cudaMemcpyAsync(picked.data(), c->cells, picked.size() * 4, cudaMemcpyDeviceToHost, c->s) || cudaStreamSynchronize(c->s)) return;
        int32_t row[2 + QSA_TOP] = {c->n_past, il};
        for (int b = 0; b < QSA_TOP; b++) row[2 + b] = picked[b * QSA_BLOCK] / QSA_BLOCK;
        fwrite(row, sizeof row, 1, trace);
    };
    const q4o_stats at_gen = c->st;
    const far_health far_gen = there();
    t0 = clk::now();
    std::vector<int32_t> out;
    auto t_out = clk::now();  // since the last step
    std::vector<int64_t> misses{c->st.missed};  // after every 32 tokens
    std::vector<char> hit;  // printed as a *: the token was guessed right
    std::vector<float> noted(logits.size());
    uint32_t crc = 0;    // of all logits: two runs that should be the same to the bit
    std::string second;  // the best other token and how far behind it was: tells a near-tie from a real difference
    std::future<void> notes;  // both beside the next step: a server does not have them
    while ((int) out.size() < r.n_predict) {
        const int32_t t = sample(logits.data(), N_VOCAB, r.sampling, err);
        if (t < 0) return stop(1);
        out.push_back(t);
        if (notes.valid()) notes.get();
        noted.swap(logits);
        notes = std::async(std::launch::async, [&, t] {
            crc = crc32c(crc, noted.data(), noted.size() * sizeof(float));
            int b = t == 0;
            for (int i = 0; i < N_VOCAB; i++) if (i != t && noted[i] > noted[b]) b = i;
            char buf[48];
            snprintf(buf, sizeof buf, " %d:%.2f", b, noted[t] - noted[b]);
            second += buf;
        });
        if (t == TOKEN_END_OF_TEXT || t == TOKEN_IM_END) break;
        const std::string s = token_text(vocab[t]);
        fwrite(s.data(), 1, s.size(), stdout), fflush(stdout);
        c->how = r.sampling;
        const int before = (int) c->st.guessed_right;
        c->st.out_ms += seconds(t_out) * 1000;
        if ((int) out.size() < r.n_predict && !q4o_step(c, t, logits.data())) { err = c->err; return stop(1); }
        t_out = clk::now();
        hit.push_back((int) c->st.guessed_right > before);
        if (out.size() % 32 == 0) misses.push_back(c->st.missed);
    }
    const double t_gen = seconds(t0);
    if (notes.valid()) notes.get();
    fprintf(stderr, "\ntokens:");
    for (size_t i = 0; i < out.size(); i++) fprintf(stderr, " %d%s", out[i], i < hit.size() && hit[i] ? "*" : "");
    fprintf(stderr, "\nrunners-up:%s", second.c_str());
    fprintf(stderr, "\nexperts read per 32 tokens:");
    for (size_t i = 1; i < misses.size(); i++) fprintf(stderr, " %lld", (long long) (misses[i] - misses[i - 1]));
    fprintf(stderr, "\nslots %d %d %d\n", c->n_slots[0], c->n_slots[1], c->n_slots[2]);
    fprintf(stderr, "prompt: %s\n", stats_line({}, at_gen, t_prompt).c_str());
    fprintf(stderr, "generated: %s\n", stats_line(at_gen, c->st, t_gen).c_str());
    if (c->far) {
        const far_health h = there();
        fprintf(stderr, "other board, slots %d %d %d, lowest MemAvailable %d MiB\n", h.n_slots[0], h.n_slots[1], h.n_slots[2], h.low_mib);
        fprintf(stderr, "other board, prompt: %s\n", stats_line(far_before.st, far_gen.st, t_prompt).c_str());
        fprintf(stderr, "other board, generated: %s\n", stats_line(far_gen.st, h.st, t_gen).c_str());
    }
    fprintf(stderr, "logits crc32c %08x\nlowest MemAvailable %d MiB\n", crc, watchdog_low_mib());
    if (r.miss_trace && !miss_trace_write(c, r.miss_trace)) fprintf(stderr, "q4o: cannot write %s\n", r.miss_trace);
    if (r.hot && !hot_save(c, r.hot, err)) fprintf(stderr, "q4o: %s\n", err.c_str());
    delete c;
}
