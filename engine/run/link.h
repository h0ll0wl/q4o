// The line between two boards: plain TCP, every message a header and its bytes. One board is the head (tokenizer, sampler, server, the
// upper layers), the other the worker (the lower layers). The head asks; the worker answers in order, with the same seq. Both sides are
// the same build on the same kind of machine, so structs travel as they are. For a LAN: no authentication, but every size is checked.
#pragma once
#include "request.h"
#include <cstdint>
#include <string>
#include <vector>

enum msg_type : uint16_t {
    M_HELLO = 1,   // hello -> hello, the worker's
    M_STEP,        // 1 token -> M_RESIDUAL; n_past: how many the head has had
                   // To a worker that guesses: a step_ask. It answers, unless this token is the one it guessed, and then always sends a
                   // M_GUESS and, if it gets that far before it hears that the guess was wrong, the guess's residual as M_AHEAD
    M_BATCH,       // up to a chunk of tokens, the same
    M_RESIDUAL,    // 4 x 2048 floats per token
    M_RESET,       // forget the sequence
    M_SAVE,        // keep the state as it is now
    M_LOAD,        // tokens: go back to the state after exactly these; n_past of the answer is 0 if it is not there
    M_HEALTH,      // -> whatever the worker says about itself
    M_PAST,        // last residuals, as halves, of the positions from n_past on, for the guesses: no answer
    M_LAST,        // a last_residual, of position n_past: no answer. Comes before the M_STEP of the position after it; as soon as it is there, so
                   // that a worker that has guessed that token can guess the next one while the head is still at the logits
    M_GUESS,       // a token, -1: none; n_past: its position
    M_AHEAD,       // the residual of the guess at n_past
    M_DROP,        // tokens: the head let its kept state after exactly these go, so this board lets its part go too
    M_OK, M_ERROR  // ERROR: text. After one the line is closed
};
constexpr uint32_t LINK_MAGIC = 0x4c4f3451, LINK_VERSION = 4, LINK_MAX_BYTES = 256u << 20;
struct msg_head { uint32_t magic; uint16_t type, pad; uint32_t seq, bytes; int32_t n_past; };
static_assert(sizeof(msg_head) == 20);
struct hello { uint32_t version; int32_t layer_first, layer_last, n_ctx, chunk, guesses; };  // guesses: the worker has the MTP layer
struct step_ask { int32_t token; uint32_t pad; sample_cfg how; };                  // how the next token will be picked
struct last_residual { sample_cfg how; uint16_t h[N_HC * N_EMBD]; };                 // how the token two positions on will be picked; halves
static_assert(sizeof(step_ask) == 32 && sizeof(last_residual) == 24 + 2 * N_HC * N_EMBD);

struct wire {
    int fd = -1;
    wire() = default;
    wire(const wire &) = delete;
    ~wire() { drop(); }
    void drop();
    void set_up(int fd, int timeout_s);  // takes the socket; timeout 0: a read waits for ever (a dead peer still ends it, by keepalive)
    void set_timeout(int seconds);       // the read limit of this socket, without dropping it; 0: a read waits for ever
    bool send(uint16_t type, uint32_t seq, int32_t n_past, const void * body, size_t bytes);
    bool recv(msg_head &);               // false: closed, timed out, or not our protocol
    bool body(void * to, size_t bytes);
};
int listen_on(int port, std::string & err);  // -1 + err

// The head's side. A failed call closes the line; the next reset() opens it again.
struct far_board {
    std::string host;
    int port = 0;
    hello mine{}, theirs{};
    wire w;
    uint32_t asked = 0, answered = 0;    // seq
    std::string err;                     // why the last call returned false
    int guess_at = -1;                   // the position of the guess that is on its way or here
    bool guess_read = false;
    int32_t guess = -1;

    bool guesses() const { return theirs.guesses != 0; }
    // A token to a worker that guesses and has the M_LAST before it, and its residual (4 x 2048 floats). right: 1 if it was the guess, 0 if not, -1: there was none
    bool step(int32_t n_past, const step_ask &, void * to, int * right);
    bool parse(const char * host_port);
    bool open(int seconds);              // connects, trying again for so long, and compares the two halves
    bool meet(int seconds, int pause);  // open and reset, again every pause seconds for so long whatever goes wrong (not ready, another program on the port)
    bool ask(uint16_t type, int32_t n_past, const void * body, size_t bytes);             // sends
    bool answer(uint16_t type, void * to, size_t bytes, int32_t * n_past = nullptr);      // waits for the oldest question's answer, which must be this
    bool tell(uint16_t type, int32_t n_past, const void * body, size_t bytes);            // a message without an answer
    bool call(uint16_t type, int32_t n_past, const void * body, size_t bytes, uint16_t want, void * to, size_t to_bytes, int32_t * back = nullptr) { return ask(type, n_past, body, bytes) && answer(want, to, to_bytes, back); }
    bool reset() { return (w.fd >= 0 || open(5)) && call(M_RESET, 0, nullptr, 0, M_OK, nullptr, 0); }
private:
    bool lost(const std::string & why);
    bool next(msg_head &);               // the next message; errors are dealt with
    bool skip(const msg_head &);
};
