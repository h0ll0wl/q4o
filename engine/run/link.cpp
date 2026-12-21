#include "link.h"
#include "qwen4.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <thread>
#include <unistd.h>

void wire::drop() {
    if (fd >= 0) close(fd);
    fd = -1;
}

void wire::set_up(int f, int timeout_s) {
    drop();
    fd = f;
    const auto set = [&](int level, int what, int v) { setsockopt(fd, level, what, &v, sizeof v); };
    set(IPPROTO_TCP, TCP_NODELAY, 1);
    set(SOL_SOCKET, SO_KEEPALIVE, 1), set(IPPROTO_TCP, TCP_KEEPIDLE, 10), set(IPPROTO_TCP, TCP_KEEPINTVL, 5), set(IPPROTO_TCP, TCP_KEEPCNT, 3);
    set_timeout(timeout_s);
    const timeval t{60, 0};
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &t, sizeof t);
}

void wire::set_timeout(int seconds) {
    const timeval t{seconds, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &t, sizeof t);
}

bool wire::send(uint16_t type, uint32_t seq, int32_t n_past, const void * body, size_t bytes) {
    if (bytes > LINK_MAX_BYTES) return false;
    msg_head h{LINK_MAGIC, type, 0, seq, (uint32_t) bytes, n_past};
    iovec v[2] = {{&h, sizeof h}, {const_cast<void *>(body), bytes}};  // one packet for a small message
    msghdr m{};
    m.msg_iov = v, m.msg_iovlen = 2;
    while (m.msg_iovlen) {
        ssize_t n = sendmsg(fd, &m, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        for (; m.msg_iovlen && (size_t) n >= m.msg_iov->iov_len; m.msg_iov++, m.msg_iovlen--) n -= (ssize_t) m.msg_iov->iov_len;
        if (m.msg_iovlen) m.msg_iov->iov_base = (char *) m.msg_iov->iov_base + n, m.msg_iov->iov_len -= (size_t) n;
    }
    return true;
}

bool wire::body(void * to, size_t bytes) {
    for (size_t at = 0; at < bytes;) {
        const ssize_t n = ::recv(fd, (char *) to + at, bytes - at, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n == 0) errno = ECONNRESET;
        if (n <= 0) return false;
        at += (size_t) n;
    }
    return true;
}

bool wire::recv(msg_head & h) {
    if (!body(&h, sizeof h)) return false;
    if (h.magic == LINK_MAGIC && h.bytes <= LINK_MAX_BYTES) return true;
    errno = EPROTO;
    return false;
}

int listen_on(int port, std::string & err) {
    const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0), on = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
    sockaddr_in a{};
    a.sin_family = AF_INET, a.sin_port = htons((uint16_t) port), a.sin_addr.s_addr = htonl(INADDR_ANY);
    if (fd >= 0 && !bind(fd, (const sockaddr *) &a, sizeof a) && !listen(fd, 4)) return fd;
    err = "cannot listen on port " + std::to_string(port) + ": " + strerror(errno);
    if (fd >= 0) close(fd);
    return -1;
}

bool far_board::lost(const std::string & why) {
    err = "the other board (" + host + ":" + std::to_string(port) + "): " + why;
    w.drop();
    return false;
}

bool far_board::parse(const char * text) {
    const std::string s = text;
    const size_t colon = s.rfind(':');
    if (colon == std::string::npos || colon == 0) return false;
    host = s.substr(0, colon), port = atoi(s.c_str() + colon + 1);
    return port > 0 && port < 65536;
}

bool far_board::open(int seconds) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    for (;; std::this_thread::sleep_for(std::chrono::seconds(1))) {
        addrinfo hint{}, * a = nullptr;
        hint.ai_family = AF_INET, hint.ai_socktype = SOCK_STREAM;
        std::string why = "no such host";
        if (!getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hint, &a)) {
            const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
            const timeval t{5, 0};
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &t, sizeof t);  // also the limit of connect
            const bool ok = fd >= 0 && !connect(fd, a->ai_addr, a->ai_addrlen);
            why = strerror(errno);
            freeaddrinfo(a);
            if (ok) { w.set_up(fd, 60); break; }  // 60 s: a chunk takes a few, a lost NVMe completion 30
            if (fd >= 0) close(fd);
        }
        if (std::chrono::steady_clock::now() >= until) return lost(why);
    }
    asked = answered = 0, guess_at = -1;
    if (!call(M_HELLO, 0, &mine, sizeof mine, M_HELLO, &theirs, sizeof theirs)) return false;
    if (theirs.version != LINK_VERSION) return lost("speaks version " + std::to_string(theirs.version) + " of the protocol, not " + std::to_string(LINK_VERSION));
    if (theirs.layer_first != 0 || theirs.layer_last + 1 != mine.layer_first || mine.layer_last != N_LAYER - 1) {
        return lost("has layers " + std::to_string(theirs.layer_first) + "-" + std::to_string(theirs.layer_last) + ", here are " + std::to_string(mine.layer_first) + "-" + std::to_string(mine.layer_last));
    }
    if (theirs.n_ctx < mine.n_ctx || theirs.chunk < mine.chunk) return lost("has a smaller context or chunk: " + std::to_string(theirs.n_ctx) + ", " + std::to_string(theirs.chunk));
    return true;
}

bool far_board::ask(uint16_t type, int32_t n_past, const void * body, size_t bytes) {
    if (w.fd < 0) return lost("not connected");
    if (type != M_STEP && type != M_LAST) guess_at = -1;  // the worker takes its last guess back
    return w.send(type, ++asked, n_past, body, bytes) || lost(std::string("cannot send: ") + strerror(errno));
}

bool far_board::next(msg_head & h) {
    if (w.fd < 0) return lost("not connected");
    if (!w.recv(h)) return lost(std::string("no answer: ") + strerror(errno));
    if (h.type != M_ERROR) return true;
    std::string text(std::min<size_t>(h.bytes, 1000), 0);
    return lost(w.body(text.data(), text.size()) ? text : "failed");
}

bool far_board::skip(const msg_head & h) {
    char sink[4096];
    for (size_t left = h.bytes; left;) {
        const size_t n = std::min(left, sizeof sink);
        if (!w.body(sink, n)) return lost(std::string("the answer broke off: ") + strerror(errno));
        left -= n;
    }
    return true;
}

bool far_board::answer(uint16_t type, void * to, size_t bytes, int32_t * n_past) {
    msg_head h;
    do {
        if (!next(h)) return false;
        if ((h.type == M_GUESS || h.type == M_AHEAD) && !skip(h)) return false;  // too late
    } while (h.type == M_GUESS || h.type == M_AHEAD);
    if (h.type != type || h.seq != ++answered || h.bytes != bytes) return lost("answered something else");
    if (!w.body(to, bytes)) return lost(std::string("the answer broke off: ") + strerror(errno));
    if (n_past) *n_past = h.n_past;
    return true;
}

bool far_board::tell(uint16_t type, int32_t n_past, const void * body, size_t bytes) { return ask(type, n_past, body, bytes) && ++answered; }

bool far_board::step(int32_t n_past, const step_ask & a, void * to, int * right) {
    constexpr size_t RES = N_HC * N_EMBD * sizeof(float);
    msg_head h;
    const bool waiting = guess_at == n_past;
    while (waiting && !guess_read) {
        if (!next(h)) return false;
        if (h.type != M_GUESS) { if (h.type != M_AHEAD) return lost("sent something else than a guess"); if (!skip(h)) return false; continue; }
        if (h.n_past != n_past || h.bytes != 4) return lost("guessed another position");
        if (!w.body(&guess, 4)) return lost(std::string("the guess broke off: ") + strerror(errno));
        guess_read = true;
    }
    const bool hit = waiting && guess == a.token;
    *right = waiting && guess >= 0 ? hit : -1;
    if (!ask(M_STEP, n_past, &a, sizeof a)) return false;
    guess_at = n_past + 1, guess_read = false;
    for (;;) {
        if (!next(h)) return false;
        if (h.type == (hit ? M_AHEAD : M_RESIDUAL) && h.n_past == n_past) break;
        if (h.type != M_AHEAD) return lost("answered something else");
        if (!skip(h)) return false;  // of a wrong guess
    }
    if (h.bytes != RES || (!hit && h.seq != asked)) return lost("answered something else");
    answered++;
    return w.body(to, RES) || lost(std::string("the answer broke off: ") + strerror(errno));
}

bool far_board::meet(int seconds, int pause) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (!open(pause) || !reset()) {
        if (std::chrono::steady_clock::now() >= until) return false;
        fprintf(stderr, "q4o: %s; trying again in %d s\n", err.c_str(), pause);
        w.drop();
        std::this_thread::sleep_for(std::chrono::seconds(pause));
    }
    err.clear();
    return true;
}
