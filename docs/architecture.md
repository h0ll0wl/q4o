# Architecture: how a token is made

This page follows one token from the HTTP request to the sampled id, across the two boards. The words in **bold** on first use are in the
[glossary](glossary.md). The design document, with the reasoning behind each choice, is
the engine design. This page describes the code as it is now.

## The model and the problem

Qwen4-35B-A3B is a **mixture-of-experts** model: 35 billion parameters, of which about 3 billion are used per token. We run unsloth's
UD-IQ3_XXS quantization of it. The constants are in `engine/common/qwen4.h`:

- **40 layers.** Every fourth layer (3, 7, ..., 39) is full attention, which uses **sparse attention**. The other 30 are **GDN** layers, a
  form of linear attention whose state has a fixed size, however long the context.
- **256 experts per layer**, of which the router picks 8 per token, plus one shared expert that always runs. An expert is about 1.25 to
  1.7 MB, depending on the layer: in all, 10240 experts and about 14.2 GB.
- The residual is four streams of 2048 values (**hyper-connections**). A small "hc mix" step before each sublayer combines them.
- A **PLE** table, indexed by hashes of the last 2 and 3 tokens (the code calls it the n-gram table), is added at layer 1. Its rows and the token embeddings are read from the drive,
  row by row.
- A vocabulary of 248320 tokens, and block 40, the **MTP layer**, which predicts the token after next.

A board has 8 GB of memory shared by CPU and GPU (7421 MiB visible), and a 256 GB NVMe drive. The **dense weights** (everything but the
experts) stay in GPU memory. The experts mostly stay on the drive: whatever memory is left caches as many of them as fit, and the others
are read as each layer picks them.

## The parts

```mermaid
flowchart LR
    client[HTTP client] -->|POST /v1/chat/completions| api
    subgraph head["head, HEAD_HOST"]
        api["server.cpp: queue, kept states, streaming"] --> chat["chat.cpp: messages to prompt"]
        chat --> tok["tokenizer.cpp"]
        tok --> headrun["layers 21-39 and the output head"]
        headrun --> sampler["sample in request.cpp"]
        sampler -->|next token| headrun
        headrun <--> ocache["expert cache, about 4.7 GB"]
        ocache <-->|io_uring, O_DIRECT| odrive[("NVMe: qwen4.q4o, P4F.dense")]
        api <--> okept[("kept states on the drive")]
    end
    subgraph worker["worker, WORKER_HOST"]
        worker["worker.cpp"] --> low["embeddings and layers 0-20"]
        worker --> mtp["MTP layer: guesses the next token"]
        mtp --> low
        low <--> bcache["expert cache, about 4.2 GB"]
        bcache <-->|io_uring, O_DIRECT| bdrive[("NVMe: low22.q4o, P4F.dense, mtp.q4o")]
        worker <--> bkept[("kept states, the worker's half")]
    end
    headrun <-->|"link.h over TCP: a token one way, 32 KB of residual back"| worker
```

| part | code | what it does |
|---|---|---|
| server | `engine/run/server.cpp` | HTTP routes, the queue (one generation, 4 waiting), parsing a request, streaming, metrics, saving kept states. |
| chat format | `engine/run/chat.cpp` | Messages and tools into the model's prompt, with the same text its own template gives. Parses tool calls back out. |
| tokenizer | `engine/run/tokenizer.cpp` | Byte-level BPE from the vocabulary in the pack. |
| forward pass | `engine/run/forward.cpp`, `engine/kernels/*.cu` | One token through a range of layers, and the output head. |
| prefill | `engine/run/prefill.cpp` | Many tokens through a layer at a time. |
| expert cache | `engine/run/cache.cpp` | Which expert is in which slot, and which one to evict. |
| expert reads | `engine/run/experts.cpp`, `engine/run/uring.h` | Asynchronous O_DIRECT reads into 24 pinned buffers. |
| sampler | `engine/run/request.cpp` | Greedy, or temperature, top-k and top-p with noise per token. |
| link | `engine/run/link.h`, `link.cpp` | The two-board protocol: plain TCP, a 20-byte header per message. |
| worker | `engine/run/worker.cpp` | The worker's side: runs its layers when asked, and guesses ahead. |
| MTP | `engine/run/mtp.cpp` | The guess: from the last residual and a token, the token after. |
| kept states | `engine/run/state.cpp` | Saves and loads the model's state after a prefix of tokens. |
| arena | `engine/run/arena.cpp` | One GPU allocation for everything, sized at startup. |
| watchdog | `engine/common/watchdog.cpp` | Ends the program below 300 MiB of free memory. |

## One token on one board

For each layer it holds, a board runs these steps (`engine/run/forward.cpp`):

```mermaid
flowchart TD
    res["residual: 4 x 2048"] --> mixA["hc mix for the mixer"]
    mixA --> kind{full attention layer?}
    kind -- "every 4th" --> attn["sparse attention over the 512 best blocks"]
    kind -- "the other 30" --> gdn["GDN: update the fixed-size state"]
    attn --> addA[back into the residual]
    gdn --> addA
    addA --> mixF["hc mix for the experts"]
    mixF --> router["router: pick 8 of 256 experts"]
    router --> look{each expert in the cache?}
    look -- yes --> run[run it from its slot]
    look -- "no: a miss" --> read["read its record from the drive"] --> run
    router --> shared[shared expert]
    run --> sum[weighted sum]
    shared --> sum
    sum --> next[residual for the next layer]
    next -.->|"while this layer runs, guess and start reading the next layer's experts"| router
```

- **Expert reads.** Each expert is one record in the pack, aligned to 4096 bytes. A miss is read with O_DIRECT through io_uring, past the
  page cache, into one of 24 pinned buffers, and the GPU copies it from there into a cache slot. While reads are in flight only the gate and up
  parts run; the 8 experts are added up once, in a fixed order, after the last has landed, so the text does not depend on what was cached.
- **Read-ahead** (`--ahead`) guesses the next layer's experts from the current residual and starts their reads early. A wrong guess costs
  only drive time, never a different result. For a board that holds only part of the layers, as both do in the service, the default is 0.
- **The cache.** Every use adds 1 to an expert's score, and the score halves every 128 tokens. A slot sits in the LRU list for the log2 of
  its score, and the victim is the oldest head across the lists, where age counts half as much per list up (`engine/run/cache.h`). There is one
  pool of slots per expert class (layers 0-23, 24-31, 32-39), each holding the same share of its class.
- **Graphs.** The GPU work between two expert reads is captured once as CUDA graphs and replayed (`--graphs 1`).
- **Sparse attention (QSA).** The full-attention layers keep an index key per block of 4 positions, choose the 512 best blocks, add the
  last incomplete block, and attend to those: at most 2051 positions, whatever the context. Keys and values are stored at 8 bits, with a
  half-precision scale per 32 values (1088 bytes per position and layer).
- **The output head** (layer 39's board only) multiplies by the 248320-row output matrix. The host copies the logits back and samples.

## One decoded token across the two boards

The worker runs layers 0-20; the head runs 21-39 and the output head. Only the residual crosses: 4 x 2048 floats, 32 KB, per token. If the two simply
took turns, each would sit idle half the time. So the worker **guesses**: while the head works on token p, the worker guesses token p+1 with the MTP layer
and runs its layers on the guess. When the head's sampled token matches the guess, its residual is ready at once. When it does not, the worker takes
the guess back (**undo**) and runs the real token. The token always comes from the head's logits, so the text is the same as without
guessing, bit for bit.

```mermaid
sequenceDiagram
    participant O as head: layers 21-39 and output head
    participant B as worker: layers 0-20 and MTP
    Note over B: already ran its layers on guess g for position p
    B->>O: M_AHEAD p: residual of guess g
    O->>O: layers 21-39 for position p-1
    O->>B: M_LAST p-1: last residual, and how p+1 will be sampled
    Note over B: guess_early: MTP guesses p+1 from that residual and g
    O->>O: output head, logits, sample token t at p
    O->>B: M_STEP p: token t
    alt t equals g: a right guess
        Note over O: uses the M_AHEAD residual it already has
    else a wrong guess
        B->>B: undo g, run layers 0-20 on t
        B->>O: M_RESIDUAL p
    end
    B->>O: M_GUESS p+1: the next guess
    B->>B: layers 0-20 on the guess, checking between layers for news from the head
    B->>O: M_AHEAD p+1
    O->>O: layers 21-39 for position p, and so on
```

Details from `engine/run/forward.cpp`, `link.cpp` and `worker.cpp`:

- `M_LAST` goes out before the head computes the output head. The worker can then guess the token after the one it already guessed, while the head is still
  busy with the logits.
- Between its layers, the worker peeks at the line. If the head's next message shows that the guess is useless, the worker gives up on it halfway and
  undoes it.
- An undo is cheap. Keys and values at a position are simply written again by the next token there. GDN states are kept twice on the worker, and
  the side in use flips back.
- Both boards draw the same sampling noise. Each token's noise comes from the seed and the token id, and the seed moves on with every pick.
  So the worker's guess, from the MTP's logits, lands on the head's sampled token about as often as a greedy guess would. At temperature 0.3, 84%
  of the guesses were right at 130000 tokens ([performance.md](performance.md)).
- The profile of a cold token at 130000 tokens of context, original weights (levers.md): the head takes
  33.3 ms (drive 6.4, GPU 16.9, output head 5.5, waiting for the worker 2.7, host 1.8). The worker is busy for about 26.5 ms of that and is idle the rest.

## A request

```mermaid
sequenceDiagram
    participant C as client
    participant S as head, the server
    participant K as kept states
    participant W as worker
    C->>S: POST /v1/chat/completions
    S->>S: parse and check fields, render the prompt, tokenize
    Note over S: wait for the turnstile: one at a time, up to 4 waiting, else 503
    S->>W: M_HEALTH: where is the worker?
    S->>K: longest kept state that is a prefix of the prompt
    K-->>S: found: load the head's half
    S->>W: M_LOAD: load the worker's half of the same state
    loop prefill in chunks of 1024 (512 if short), up to each boundary
        S->>W: M_BATCH: chunk of tokens
        W-->>S: M_RESIDUAL for the chunk
        S->>S: layers 21-39 for the chunk
        S-->>C: ": working" every 5 s while streaming
    end
    S->>K: save the state at each boundary, the head's half
    S->>W: M_SAVE: the worker saves its half
    S->>W: M_PAST: recent residuals for the MTP's window
    loop decode, one token at a time
        S->>S: sample, then a step as in the diagram above
        S-->>C: delta: reasoning_content, content or tool_calls
    end
    S-->>C: finish_reason, usage, [DONE]
    S->>K: save the state after the answer, write the hot profile
```

- **Boundaries.** The prompt is cut at three places where a later request will probably start: after the system part (shared by a
  client's conversations), after the last message, and after the answer. A state is kept only past 64 tokens (`MIN_SNAPSHOT`).
- **Prefill.** Chunks of up to 1024 tokens go through each layer together, so every expert a chunk needs is read once per chunk. The worker works on
  chunk n+1 while the head works on chunk n, so fewer than 4096 new tokens go in chunks of 512: with one or two big ones the boards would take
  turns. This reads 130000 tokens at about 154 tokens a second, in about 14 minutes.
- **Kept states** (`engine/run/state.cpp`). A state holds what the tokens left behind: keys, values and index keys for the full-attention
  layers, the GDN states, the PLE history, and on the worker the MTP's window. Keys and values never change once written, so they are stored in
  4096-token segments that every state with the same start shares. The rest is a small file per state (computed from the code: about 31 MB
  on the head and 38 MB on the worker, for the GDN states, the MTP window and the PLE history, plus keys and values of 5.6 KB per token per board). The hash that finds a state includes the
  pack and the layer range, so another pack never loads the wrong state. The head decides which states to drop and tells the worker (`M_DROP`).
- **The hot profile.** After each request the experts' scores are written to `hot.bin`, and at the next start the cache is filled with the
  best of them. A restarted service begins warm.
- If the client hangs up, the generation stops at the next token or chunk. If a step fails, the context is reset, and `/health` reports the
  error until a later request succeeds.

## The link

`engine/run/link.h`. Plain TCP, no authentication. Every message is a 20-byte header (magic, type, sequence number, size, position) and its
body. The head asks; the worker answers in order. Both sides are the same build on the same kind of machine, so structs travel as they
are, and every size is checked. `LINK_VERSION` is 4; at `M_HELLO` both sides compare their version, layers, context and chunk size.

| message | from | what |
|---|---|---|
| `M_HELLO` | head | Versions and layer ranges, compared. |
| `M_STEP` | head | One token; with guessing, also how the next token will be sampled. |
| `M_BATCH` | head | Up to a chunk of tokens (prefill). |
| `M_RESIDUAL` | worker | 4 x 2048 floats per token. |
| `M_RESET`, `M_SAVE`, `M_LOAD`, `M_DROP` | head | Forget the sequence; keep the state; load the state after these tokens; drop that state. |
| `M_HEALTH` | head | The worker's position, statistics and free memory. |
| `M_PAST`, `M_LAST` | head | Residuals for the MTP: the recent ones after a prefill, and the last one of each step. No answer. |
| `M_GUESS`, `M_AHEAD` | worker | The guessed token for the next position, and its residual. |
| `M_OK`, `M_ERROR` | worker | Done; or an error text, after which the line closes. |

## The pack file

`q4o-pack`, or `q4o convert` around it ([convert.md](convert.md)), turns the GGUF into one `.q4o` file that the engine reads with O_DIRECT (`engine/common/q4o_file.h`):

```mermaid
flowchart LR
    hdr["header, 4096 B: magic Q4OPACK, version 1, layer range, section table with CRC32C"] --> toc["table of contents: offset of each expert, 40 x 256, PLE parameters, one entry per dense tensor"]
    toc --> secs["sections, each on a 4096-byte boundary"]
    secs --> dense["DENSE: the dense tensors"]
    secs --> exp["EXPERT: one record per expert, 4096-aligned: gate, up, down"]
    secs --> embd["EMBD: token embeddings, IQ4_NL rows"]
    secs --> ple["PLE: the n-gram table, IQ4_NL rows"]
    secs --> vocab["VOCAB: the token strings"]
```

- Every section starts on a 4096-byte boundary and has its own CRC32C. `q4o info` and `q4o-pack --verify` check them all, and `load_dense` checks each
  dense tensor's checksum as it loads.
- An expert record has gate, up and down back to back. Sizes by class: layers 0-23 1,253,376 B (IQ3_XXS gate and up, IQ3_S down); 24-31
  1,703,936 B (IQ4_XS and Q4_K); 32-39 1,458,176 B (IQ3_S and IQ4_XS); the MTP layer 1,769,472 B (all Q4_K).
- A pack can hold a range of layers (`--layers`). The embedding comes with layer 0, the PLE table with layer 1, and the output head with
  layer 39.
- **`PACK,DENSE`**: a second file made with `--dense-only` replaces the dense section. This is how P4F and the other weights are swapped
  without repacking 28 GB. The file id that seeds the kept-state hashes includes the dense file's header, so states from other weights are
  never used.

## Memory on each board

Everything on the GPU is one allocation, the **arena** (`engine/run/arena.cpp`), sized at startup. Its regions, in order: dense weights,
keys and values, index keys, GDN states, scratch, prefill buffers, expert slots. The expert slots get whatever is free once the rest and
`--free 600` MiB are set aside. Figures for the service at a context of 131072, **computed** from the code's sizes and the slot counts in
the start-up lines of 2026-12-18:

| region | head (layers 21-39, output head) | worker (layers 0-20, MTP) |
|---|---|---|
| expert slots | 482 + 1285 + 1285 slots: **4667 MB** | 3383 slots: **4240 MB** |
| share of the board's experts that fit | 63% of 4864 | 63% of 5376 |
| keys and values, 5 full-attention layers x 131072 x 1088 B | 713 MB | 713 MB |
| index keys | 22 MB | 22 MB |
| GDN states | 31 MB (14 layers) | 70 MB (16 layers, twice, for the undo) |
| dense weights, scratch, prefill buffers, CUDA, the OS | the rest, about 1.8 GB | the rest, about 2.2 GB |
| left free (MemAvailable, `/metrics` and `free`) | about 540 MiB | about 540 MiB |
| total | 7421 MiB | 7421 MiB |

The whole dense set of P4F is 1445 MB, split between the boards by layer. The original weights' dense set is 2312 MB, which leaves room
for fewer experts. Keys and values grow with the context the server is started with (`-c`), not with the prompt: the arena is sized for
131072 at startup.

## Where to read the code

| folder | what |
|---|---|
| `engine/common/` | File formats (`gguf`, `q4o_file`), direct I/O, the model constants, the watchdog. |
| `engine/pack/` | `q4o-pack` and the requantization helpers. |
| `engine/kernels/` | The CUDA kernels, one file per kind of block: attention, GDN, experts, router, GEMV and GEMM, hc, PLE, MTP. |
| `engine/run/` | Everything above, plus `q4o` (`cli.cpp`; its commands and help: `commands.cpp`) and `q4o-check` (`check.cpp`). |
| `engine/ref/` | The same blocks in plain, slow C++, which the kernels are checked against. |
| `engine/oracle/` | Token ids, saved texts, the reference tokenizer and chat-template cases. |
| `engine/tests/` | Host tests (`test_*.cpp`) and board tests (`board_*.cu`). |
