// The line between two boards, over loopback: answers in order, an error, a half that does not fit, a closed line that opens again,
// and meet() getting past another program on the port.
#undef NDEBUG
#include "link.h"
#include "qwen4.h"
#include <cassert>
#include <atomic>
#include <arpa/inet.h>
#include <cstdio>
#include <netinet/in.h>
#include <sys/socket.h>
#include <thread>

namespace {
int peer_to(int port) {  // a socket connected to 127.0.0.1:port, as a LAN peer would
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET, a.sin_port = htons((uint16_t) port), inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    assert(fd >= 0 && connect(fd, (const sockaddr *) &a, sizeof a) == 0);
    return fd;
}
}  // namespace

int main() {
    std::string err;
    const int ls = listen_on(0, err);
    assert(ls >= 0);
    sockaddr_in a{};
    socklen_t len = sizeof a;
    getsockname(ls, (sockaddr *) &a, &len);
    int last = 19;  // the fake worker's
    int32_t guesses = 0, guess = -1, guess_at = -1;  // it guesses 10 * position, at every third one 7, which is wrong
    std::thread worker([&] {
        for (int conn = 0; conn < 4; conn++) {
            wire w;
            w.set_up(accept(ls, nullptr, nullptr), 0);
            msg_head h;
            while (w.recv(h)) {
                std::vector<char> in(h.bytes);
                assert(w.body(in.data(), in.size()));
                if (h.type == M_HELLO) { const hello me{LINK_VERSION, 0, last, 4096, 512, guesses}; w.send(M_HELLO, h.seq, 0, &me, sizeof me); }
                else if (h.type == M_BATCH) { std::vector<float> r(in.size() / 4 * 8192, (float) h.n_past); w.send(M_RESIDUAL, h.seq, h.n_past, r.data(), r.size() * 4); }
                else if (h.type == M_STEP) {
                    const step_ask & s = *(const step_ask *) in.data();
                    std::vector<float> r(8192, (float) (h.n_past * 1000 + s.token));
                    if (guess_at != h.n_past || guess != s.token) w.send(M_RESIDUAL, h.seq, h.n_past, r.data(), r.size() * 4);
                    guess_at = h.n_past + 1, guess = guess_at % 3 ? guess_at * 10 : 7;
                    w.send(M_GUESS, h.seq, guess_at, &guess, 4);
                    std::fill(r.begin(), r.end(), (float) (guess_at * 1000 + guess));
                    if (guess_at % 2 || guess != 7) w.send(M_AHEAD, h.seq, guess_at, r.data(), r.size() * 4);  // at times it gave up
                }
                else if (h.type == M_LAST) assert(h.bytes == sizeof(last_residual));  // no answer, and the guess stays good
                else if (h.type == M_SAVE) w.send(M_ERROR, h.seq, 0, "disk full", 9);
                else guess_at = -1, w.send(M_OK, h.seq, 7, nullptr, 0);
            }
        }
    });
    far_board b;
    assert(!b.parse("worker") && !b.parse(":1") && !b.parse("x:0") && b.parse(("127.0.0.1:" + std::to_string(ntohs(a.sin_port))).c_str()));
    b.mine = {LINK_VERSION, 20, N_LAYER - 1, 4096, 512, 0};
    assert(b.open(1));
    std::vector<int32_t> tok(512);
    for (const int at : {0, 512, 1024}) assert(b.ask(M_BATCH, at, tok.data(), tok.size() * 4));  // all asked before the first answer is read
    std::vector<float> r(512 * 8192);
    for (const int at : {0, 512, 1024}) assert(b.answer(M_RESIDUAL, r.data(), r.size() * 4) && r.front() == (float) at && r.back() == (float) at);
    int32_t n = 0;
    assert(b.call(M_LOAD, 0, tok.data(), 8, M_OK, nullptr, 0, &n) && n == 7);
    assert(!b.call(M_SAVE, 0, nullptr, 0, M_OK, nullptr, 0) && b.err.find("disk full") != std::string::npos);
    assert(!b.ask(M_STEP, 0, tok.data(), 4));  // closed, until a reset
    assert(b.reset() && b.w.fd >= 0);
    b.w.drop();
    last = 21;
    assert(!b.reset() && b.err.find("0-21") != std::string::npos);
    last = 19, guesses = 1;
    assert(b.reset() && b.guesses());
    int hits = 0, misses = 0, none = 0;
    for (const int from : {5, 40, 8}) {
        for (int p = from; p < from + 12; p++) {
            const step_ask s{p * 10, 0, {}};
            int right;
            static last_residual h;
            assert(b.tell(M_LAST, p - 1, &h, sizeof h));
            assert(b.step(p, s, r.data(), &right) && r[0] == (float) (p * 1010) && r[8191] == r[0]);
            hits += right == 1, misses += right == 0, none += right == -1;
        }
        assert(b.reset());  // a guess is on its way: the answer comes after it
    }
    assert(hits == 21 && misses == 12 && none == 3);  // no guess only for the first of each run
    b.w.drop();
    worker.join();
    {   // meet: another program on the port first (a bench's worker with a smaller context), twice, then the real one
        const int ls2 = listen_on(0, err);
        assert(ls2 >= 0);
        getsockname(ls2, (sockaddr *) &a, &len);
        std::thread fake([&] {
            for (int conn = 0; conn < 3; conn++) {
                wire w;
                w.set_up(accept(ls2, nullptr, nullptr), 0);
                msg_head h;
                while (w.recv(h)) {
                    std::vector<char> in(h.bytes);
                    assert(w.body(in.data(), in.size()));
                    if (h.type == M_HELLO) { const hello me{LINK_VERSION, 0, 19, conn < 2 ? 1024 : 4096, 512, 0}; w.send(M_HELLO, h.seq, 0, &me, sizeof me); }
                    else w.send(M_OK, h.seq, 0, nullptr, 0);
                }
            }
        });
        far_board m;
        assert(m.parse(("127.0.0.1:" + std::to_string(ntohs(a.sin_port))).c_str()));
        m.mine = b.mine;
        assert(m.meet(30, 0) && m.theirs.n_ctx == 4096 && m.err.empty());
        m.w.drop();
        fake.join();
    }
    {   // the worker's first-message deadline: a peer that connects and sends nothing is given up on after the deadline, one that sends a proper hello is served
        const int ls2 = listen_on(0, err);
        assert(ls2 >= 0);
        getsockname(ls2, (sockaddr *) &a, &len);
        std::atomic<int> served = 0;
        std::thread worker([&] {
            for (int conn = 0; conn < 2; conn++) {
                wire w;
                w.set_up(accept(ls2, nullptr, nullptr), 1);  // 1 s here, not the worker's 10
                msg_head h;
                if (!w.recv(h) || h.type != M_HELLO) continue;  // given up on
                w.set_timeout(0);  // after the hello, reads wait for ever again
                const hello me{LINK_VERSION, 0, 19, 4096, 512, 0};
                w.send(M_HELLO, h.seq, 0, &me, sizeof me);
                served++;
            }
        });
        const int quiet = peer_to(ntohs(a.sin_port));  // connects and sends nothing; the deadline ends it
        {
            wire w;
            w.set_up(peer_to(ntohs(a.sin_port)), 5);  // more than the 1 s the worker spends on the quiet peer first
            const hello hi{LINK_VERSION, 0, 19, 4096, 512, 0};
            assert(w.send(M_HELLO, 0, 0, &hi, sizeof hi));
            msg_head h;
            assert(w.recv(h) && h.type == M_HELLO);
        }
        worker.join();
        assert(served == 1);
        close(quiet);  // the quiet peer is still connected: the worker gave it up on by the deadline, not by a close
    }
    puts("test_link OK");
}
