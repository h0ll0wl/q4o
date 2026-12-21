// The worker's side of two boards: runs its layers for the head, which asks over the line (link.h). One head at a time.
#include "forward.h"
#include "state.h"
#include "watchdog.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <future>
#include <sys/socket.h>

constexpr size_t TOKEN_FLOATS = N_HC * N_EMBD;

struct worker {
    q4o_ctx * c;
    prefix_store kept;
    bool keep = false;
    std::string hot;
    std::future<bool> sending;  // a chunk's residual goes out while the next chunk is computed
    int buf = 0;
    bool ahead = false;         // the context's last token is a guess, sent as M_AHEAD and not confirmed
    last_residual last{};       // of position last_at
    int last_at = -1;
    int early_at = -1;          // the guess for this position is made already, for the case that the one before is right
    int32_t early = -1;
    int64_t early_made = 0, early_used = 0, late_right = 0, late_wrong = 0;  // guesses of this head's: made early, used from early, made late after a right guess, made late after a wrong/no guess
    double late_right_ms = 0, late_wrong_ms = 0;  // time spent in the late guesses, which sit on the critical path

    bool still_good(wire & w, int pos, int32_t guess, bool & confirmed);
    bool guess_early(wire & w);
    bool step(wire & w, const msg_head & h, const step_ask & a);
    bool answer(wire & w, const msg_head & h, std::vector<int32_t> & in);  // false: the line is of no use any more
};

// False if the head has sent something that makes the guess at position pos useless. Takes only the residual before it from the line.
bool worker::still_good(wire & w, int pos, int32_t guess, bool & confirmed) {
    if (confirmed) return true;
    struct { msg_head h; int32_t token; } m;
    const ssize_t n = recv(w.fd, &m, sizeof m, MSG_PEEK | MSG_DONTWAIT);
    if (n < 0) return true;                                                    // nothing yet
    if (n < (ssize_t) sizeof m.h) return n > 0;                                // 0: closed
    if (m.h.type == M_LAST && m.h.n_past == pos - 1 && m.h.bytes == sizeof last) {
        if (!w.recv(m.h) || !w.body(&last, sizeof last)) return false;
        last_at = pos - 1;
        return true;
    }
    if (m.h.type != M_STEP || m.h.n_past != pos) return false;
    if (n < (ssize_t) sizeof m) return true;
    return confirmed = m.token == guess;
}

// The context ends with a guess, and the residual before it is here: guess what comes after it. False + c->err
bool worker::guess_early(wire & w) {
    const int pos = c->n_past - 1;
    char next;
    if (recv(w.fd, &next, 1, MSG_PEEK | MSG_DONTWAIT) > 0) return true;  // the token is here: no need to guess on a guess
    if (!ahead || last_at != pos - 1 || early_at == pos + 1 || c->n_past >= c->n_ctx) return true;
    early = mtp_guess(c, pos, c->hist.back(), last.h, last.how);
    early_at = pos + 1;
    if (early >= 0) early_made++;
    return early >= 0;
}

bool worker::step(wire & w, const msg_head & h, const step_ask & a) {  // with guesses. False + c->err: failed; + no err: the line is gone
    const auto send = [&](uint16_t type, int n_past, const void * body, size_t bytes) { c->err.clear(); return w.send(type, h.seq, n_past, body, bytes); };
    float * res = c->h_res[buf];
    const bool right = ahead && a.token == c->hist.back();
    if (ahead && !right) q4o_undo(c);
    ahead = false;
    if (!right && (!q4o_step(c, a.token, nullptr, nullptr, res) || !send(M_RESIDUAL, h.n_past, res, TOKEN_FLOATS * 4))) return false;
    c->st.guessed_right += right;
    int32_t g = -1;
    if (c->n_past < c->n_ctx) {
        if (right && early_at == h.n_past + 1 && a.how == last.how) {
            g = early;
            early_used++;
        } else {
            const auto t = std::chrono::steady_clock::now();
            g = mtp_guess(c, h.n_past, a.token, last.h, a.how);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
            if (right) { late_right_ms += ms; if (g >= 0) late_right++; }
            else { late_wrong_ms += ms; if (g >= 0) late_wrong++; }
        }
        if (g < 0) return false;
    }
    early_at = -1;
    if (!send(M_GUESS, h.n_past + 1, &g, 4)) return false;
    if (g < 0) return true;
    bool confirmed = false;
    c->on_layer_start = [&] { return still_good(w, h.n_past + 1, g, confirmed); };
    const bool whole = q4o_step(c, g, nullptr, nullptr, res);
    c->on_layer_start = nullptr;
    if (!whole) {
        if (!c->err.empty()) return false;
        q4o_undo(c);
        return true;
    }
    ahead = true;
    return send(M_AHEAD, h.n_past + 1, res, TOKEN_FLOATS * 4) && guess_early(w);
}

bool worker::answer(wire & w, const msg_head & h, std::vector<int32_t> & in) {
    const auto flush = [&] { return !sending.valid() || sending.get(); };
    const auto refuse = [&](const std::string & why) {
        fprintf(stderr, "q4o: %s\n", why.c_str());
        if (flush()) w.send(M_ERROR, h.seq, c->n_past, why.data(), why.size());
        return false;
    };
    const auto ok = [&] { return flush() && w.send(M_OK, h.seq, c->n_past, nullptr, 0); };
    const size_t most = h.type == M_HELLO ? sizeof(hello) : h.type == M_STEP ? (c->mtp ? sizeof(step_ask) : 4) : h.type == M_LAST ? sizeof(last_residual) : h.type == M_PAST ? (size_t) (MTP_WINDOW + 1) * TOKEN_FLOATS * 2 : h.type == M_BATCH ? (size_t) c->b.chunk * 4 : h.type == M_LOAD || h.type == M_DROP ? (size_t) c->n_ctx * 4 : 0;
    if (h.bytes > most || h.bytes % 4) return refuse("a message of type " + std::to_string(h.type) + " with " + std::to_string(h.bytes) + " bytes");
    in.resize(h.bytes / 4);
    if (!w.body(in.data(), h.bytes)) return false;
    std::string err;
    if (ahead && h.type != M_STEP && h.type != M_LAST) q4o_undo(c), ahead = false;
    switch (h.type) {
    case M_HELLO: {
        const hello me{LINK_VERSION, c->layers.first, c->layers.last, c->n_ctx, c->b.chunk, c->mtp != nullptr};
        return flush() && w.send(M_HELLO, h.seq, 0, &me, sizeof me);
    }
    case M_LAST:
        if (!c->mtp || h.bytes != sizeof last) return refuse("a residual nobody asked for");
        memcpy((void *) &last, in.data(), sizeof last);
        last_at = h.n_past, early_at = -1;
        return guess_early(w) || refuse(c->err);
    case M_PAST:
        if (!c->mtp || h.bytes % (TOKEN_FLOATS * 2)) return refuse("residuals nobody asked for");
        return mtp_past(c, h.n_past, (int) (h.bytes / (TOKEN_FLOATS * 2)), (const uint16_t *) in.data()) || refuse(c->err);
    case M_STEP: case M_BATCH: {
        if (h.type == M_STEP && c->mtp) {
            if (h.bytes != sizeof(step_ask) || h.n_past != c->n_past - ahead || last_at != h.n_past - 1) return refuse("asked for position " + std::to_string(h.n_past) + ", this board is at " + std::to_string(c->n_past - ahead));
            if (!flush()) return false;
            step_ask a;
            memcpy((void *) &a, in.data(), sizeof a);
            return step(w, h, a) || (c->err.empty() ? false : refuse(c->err));
        }
        if (in.empty() || h.n_past != c->n_past) return refuse("asked for position " + std::to_string(h.n_past) + ", this board is at " + std::to_string(c->n_past));
        const bool one = h.type == M_STEP;
        float * res = c->h_res[buf];
        if (!(one ? q4o_step(c, in[0], nullptr, nullptr, res) : q4o_prefill(c, in.data(), (int) in.size(), nullptr, nullptr, res))) return refuse(c->err);
        if (!flush()) return false;
        const size_t bytes = in.size() * TOKEN_FLOATS * sizeof(float);
        if (one) return w.send(M_RESIDUAL, h.seq, c->n_past, res, bytes);
        sending = std::async(std::launch::async, [&w, seq = h.seq, n = c->n_past, res, bytes] { return w.send(M_RESIDUAL, seq, n, res, bytes); });
        buf ^= 1;  // free: the send before this one has ended
        return true;
    }
    case M_RESET:
        q4o_reset(c);
        return ok();
    case M_SAVE:  // the state is only a shortcut: without it the head reads the prompt again
        if (keep && !kept.save(c, err)) fprintf(stderr, "q4o: %s\n", err.c_str());
        if (!hot.empty() && !hot_save(c, hot, err)) fprintf(stderr, "q4o: %s\n", err.c_str());
        return ok();
    case M_LOAD: case M_DROP: {
        if (in.empty()) return refuse("a kept state of no tokens");
        const auto hash = kept.hashes(in);
        const auto e = std::find_if(kept.all.begin(), kept.all.end(), [&](const auto & x) { return x.n == (int) in.size() && x.hash == hash.back(); });
        if (h.type == M_DROP) {
            if (e != kept.all.end()) kept.forget(*e);
            return ok();
        }
        q4o_reset(c);
        if (e != kept.all.end() && !kept.load(c, *e, in, err)) fprintf(stderr, "q4o: %s\n", err.c_str());
        return ok();
    }
    case M_HEALTH: {
        const far_health s{c->st, c->n_past, mem_available_mib(), watchdog_low_mib(), {c->n_slots[0], c->n_slots[1], c->n_slots[2]}};
        return flush() && w.send(M_HEALTH, h.seq, c->n_past, &s, sizeof s);
    }
    }
    return refuse("no message of type " + std::to_string(h.type));
}

int q4o_work(q4o_ctx * c, int port, const char * prefixes, int prefix_gib, const char * hot, const char * miss_trace) {
    worker k{c, {}, false, hot ? hot : "", {}, 0};
    std::string err;
    // Twice the cap: the head says what goes (M_DROP), and this board's part of a state is the larger one. The cap only catches
    // states the head no longer knows: of other weights or layers, or ones it could not keep
    if (prefixes && !(k.keep = k.kept.open(c, prefixes, (uint64_t) prefix_gib << 31, err))) { fprintf(stderr, "q4o: %s\n", err.c_str()); return 1; }
    const int ls = listen_on(port, err);
    if (ls < 0) { fprintf(stderr, "q4o: %s\n", err.c_str()); return 1; }
    fprintf(stderr, "q4o: layers %d-%d for another board on port %d, context %d, chunks of %d, slots %d %d %d\n", c->layers.first, c->layers.last, port, c->n_ctx, c->b.chunk, c->n_slots[0], c->n_slots[1], c->n_slots[2]);
    std::vector<int32_t> in;
    for (;;) {
        const int fd = accept(ls, nullptr, nullptr);
        if (fd < 0) { if (errno == EINTR || errno == ECONNABORTED) continue; perror("q4o: accept"); return 1; }
        wire w;
        w.set_up(fd, 10);  // the first message must arrive within 10 s, or the connection is dropped
        msg_head h;
        if (!w.recv(h) || h.type != M_HELLO) { fprintf(stderr, "q4o: no hello within 10 s, dropping the connection\n"); continue; }
        w.set_timeout(0);  // after the hello, reads wait for ever again
        fprintf(stderr, "q4o: a head is here\n");
        while (k.answer(w, h, in) && w.recv(h)) {}
        if (k.sending.valid()) k.sending.get();  // before the line goes
        k.ahead = false, k.last_at = k.early_at = -1;
        q4o_reset(c);
        fprintf(stderr, "q4o: the head is gone, lowest MemAvailable %d MiB, guesses: %lld early made, %lld early used, %lld late right, %lld late wrong, %.1f ms late right, %.1f ms late wrong, parts %.1f %.1f %.1f %.1f ms\n", watchdog_low_mib(), (long long) k.early_made, (long long) k.early_used, (long long) k.late_right, (long long) k.late_wrong, k.late_right_ms, k.late_wrong_ms, c->st.draft_part_ms[0], c->st.draft_part_ms[1], c->st.draft_part_ms[2], c->st.draft_part_ms[3]);
        k.early_made = k.early_used = k.late_right = k.late_wrong = 0, k.late_right_ms = k.late_wrong_ms = 0, c->st.draft_part_ms[0] = c->st.draft_part_ms[1] = c->st.draft_part_ms[2] = c->st.draft_part_ms[3] = 0;  // after the print: these are this head's
        if (miss_trace && !miss_trace_write(c, miss_trace)) fprintf(stderr, "q4o: cannot write %s\n", miss_trace);
    }
}
