# q4o: Qwen4-35B-A3B on one or two Jetson Orin Nanos

**q4o** ("Qwen for Orin") is an inference engine for one model, [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), on one or two Jetson
Orin Nano 8 GB boards. The model file is 28.7 GB even at 3 bits, far more than a board's 8 GB. q4o keeps the dense weights in GPU memory, caches
as many experts as fit in the rest, and reads the others from the NVMe drive as each layer picks them. With two boards, one runs the first 21
layers and guesses the next token; the other runs the last 19, the output and an OpenAI-compatible HTTP server on the LAN.

It is a personal project, not affiliated with Qwen or NVIDIA. No weights are in this repository.

## What it does

Measured on two boards with the settings we run every day: experts at 3 bits as in the GGUF, dense weights at 4 bits ("P4F",
[quality.md](docs/quality.md)), temperature 0.3. Each run starts from a fresh boot with an empty cache and writes 255 tokens
([performance.md](docs/performance.md)):

| | |
|---|---|
| Decode with 130000 tokens of context | **32-35 tok/s** (five runs on three days) |
| Decode on a 2021-token prompt | **42.7 tok/s** |
| Reading a new prompt | **about 150 tok/s** from 6000 tokens up (130000 tokens in about 14 minutes), 90-125 tok/s for 700-2000 tokens |
| The next message of a chat | starts from its kept state in 1-2 s |
| Context | 131072 tokens |
| Our own agent test (tool calls, 33 scenario runs) | 29 passed, against 25 for the GGUF's own weights; it never made a change before the user agreed ([quality.md](docs/quality.md)) |

For comparison, on one board: llama.cpp with our patches for this board did 8.35-9.9 tok/s (December 2026), and q4o does 12.3 with the same weights.

```mermaid
flowchart LR
    client[clients on the LAN] -->|"HTTP :8080, OpenAI chat format"| head
    subgraph head["head HEAD_HOST"]
        srv[server, tokenizer, sampler] --> up["layers 21-39 and the output head"]
    end
    subgraph worker["worker WORKER_HOST"]
        low["embeddings, layers 0-20"]
        mtp["MTP layer guesses the next token"]
    end
    up <-->|"TCP :8090: a token one way, 32 KB of residual back"| low
    mtp --> low
    head --- od[("NVMe: experts, kept states")]
    worker --- bd[("NVMe: experts, kept states")]
```

## Quick start

You need one or two Orin Nano 8 GB boards with JetPack 7, an NVMe drive in each, and the model's GGUF (28.7 GB). From this repository, on the
machine that drives the boards:

```
cp q4o.env.example q4o.env                                          # hosts, user, directories
tools/install-q4o.sh prepare head                                   # once per board
tools/engine-run.sh head pack -- pack/convert.sh MODEL.gguf Q4O_DATA  # the GGUF into q4o's file
tools/install-q4o.sh one orig                                       # build, install, start, wait for /health
tools/q4o-smoke.sh                                                  # 12 checks through the API
```

[docs/convert.md](docs/convert.md) has the same with the downloads, checksums and the second board. Then any OpenAI client works with the base URL
`http://HEAD_HOST:8080/v1` (`HEAD_HOST` is the board with the server, from `q4o.env`). There is no API key: keep it inside your network.

```
curl -s http://HEAD_HOST:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"What is the capital of Portugal? One word."}],"reasoning_effort":"none","max_tokens":16}'
```

Fields, tool calls, streaming and errors: [docs/api.md](docs/api.md). The program by itself, on a board:

```
q4o serve  PACK --port 8080                  # alone, or with --layers 21-39 --peer WORKER_HOST:8090
q4o worker PACK --layers 0-20 --draft MTP    # the first layers, on the other board
q4o run    PACK --prompt "Once upon a time"  # one generation to stdout
q4o info   PACK                              # what a pack holds, and whether it is whole
q4o --help
```

And from this repository, on the machine that drives the boards (`make -C engine build/q4o` once; it needs no CUDA):

```
engine/build/q4o model                       # which packs the services run
engine/build/q4o model NAME                  # change them, for good: docs/operations.md, "Another model"
```

Watch it: `ssh SSH_USER@HEAD_HOST journalctl -fu q4o` (one line per request), `curl http://HEAD_HOST:8080/metrics`. More in
[docs/operations.md](docs/operations.md).

## Features in short

Every option, route, field and tool, with where it lives and its state, is in [docs/features.md](docs/features.md).

- **HTTP API**: `POST /v1/chat/completions` (streaming, tool calls typed by their schema, reasoning effort and thinking budget, server
  defaults reported in `usage.q4o_sampling`), `GET /v1/models`, `GET /health`, `GET /metrics` in Prometheus format.
- **No web dashboard.** There is no web page. Instead there are `/health`, `/metrics`, the journal, the bench output and the eval reports.
- **Kept states**: a chat's earlier turns are not read again, and they survive restarts.
- **Two boards, bit-identical** to one board, with the worker guessing the next token to keep both busy.
- **Experts from the drive** through io_uring with O_DIRECT, an expert cache with a usage profile, and a memory watchdog.
- **Tools**: conversion (`q4o convert`), build and install (`install-q4o.sh`), benches (`bench-two.sh`), correctness checks (`q4o-check`, `run/check.sh`), the smoke
  test. The agent test itself is not published: its scenarios describe a real network.

## The documentation

| page | for |
|---|---|
| [docs/architecture.md](docs/architecture.md) | How a token is made, end to end: the parts, the two boards, a request, the pack file, memory. |
| [docs/features.md](docs/features.md) | Every feature, as tables. |
| [docs/api.md](docs/api.md) | The HTTP API reference, with checked examples. |
| [docs/convert.md](docs/convert.md) | From the original model to a running server: downloads, conversion, checks. |
| [docs/operations.md](docs/operations.md) | The site file, services, install, restart, logs, metrics, known faults. |
| [docs/performance.md](docs/performance.md) | Every measured number with its condition, the history and the levers tried. |
| [docs/quality.md](docs/quality.md) | The weights against full precision, and the agent eval. |
| [docs/glossary.md](docs/glossary.md) | Pack, dense weights, P4F, kept state, guess, head, worker, lever, and the rest. |
| [engine/README.md](engine/README.md) | Building and testing the engine. |

## The repository

| folder | what |
|---|---|
| `engine/` | q4o: `common/` file formats and I/O, `pack/` the packer, `kernels/` CUDA, `run/` the engine, server and worker, `ref/` the CPU reference, `oracle/` reference data, `tests/`, `plans/`, and the templates of the two systemd units. |
| `tools/` | Install, bench and board scripts, the NVMe heartbeat, and their tests. |
| `q4o.env.example` | Everything that differs between two installations. |
| `docs/` | This documentation. |

The public repository, <https://github.com/h0ll0wl/q4o>, is exported from a private one, so its history has one commit per update. The raw run logs,
the research notes and the agent test stay private; where a page names a file in `docs/runs/`, that is where it is.

## Licence

Apache License 2.0: [LICENSE](LICENSE). Copyright 2026 h0ll0wl: [NOTICE](NOTICE). Borrowed code and data, with their own licences: [engine/THIRD_PARTY.md](engine/THIRD_PARTY.md).

## Status (2026-12-24)

q4o works and runs every day on the two boards it was written for. It has not been tried on other boards, and it runs no other model.

- **Speed:** every idea that was tried, with its number, is in [performance.md](docs/performance.md#levers-tried).
- **The MTP file that `q4o convert` makes** has been run on both boards: the same output, 1-4% slower than the smaller one our service uses
  ([convert.md](docs/convert.md#the-mtp-file-our-service-runs)).
- **Not run in one go:** the full conversion of the original model for two boards. Its parts have been.
