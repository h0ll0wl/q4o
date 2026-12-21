# q4o: Qwen4-35B-A3B on one or two Jetson Orin Nanos

**q4o** ("Qwen for Orin") is an inference engine written only for one model, Qwen4-35B-A3B, on two Jetson Orin Nano 8 GB boards. The model file is 28.7 GB even at
3 bits, far more than a board's 8 GB. q4o keeps the dense weights in GPU memory, caches as many experts as fit in the rest,
and reads the others from the NVMe drive as each layer picks them. One board runs the first 21 layers and guesses the next token; the
other runs the last 19, the output and an OpenAI-compatible HTTP server on the LAN.

## What it does

Measured on the service as it runs (P4F dense weights, temperature 0.3, two boards, cold after a fresh boot, 255 tokens out;
[performance.md](docs/performance.md)):

| | |
|---|---|
| Decode with 130000 tokens of context | **35.1 tok/s** |
| Decode on a 2021-token prompt | **42.7 tok/s** |
| Reading a new prompt | **152 tok/s** (130000 tokens in about 14 minutes) |
| The next message of a chat | starts from its kept state in 1-2 s |
| Context | 131072 tokens |
| Agent eval, full run | passed: 29/33 scenarios against 25/33 for the original weights, no change made before a yes ([quality.md](docs/quality.md)) |

For comparison: the patched llama.cpp did 8.35-9.9 tok/s on one board, and q4o on one board does 12.3 with the original weights.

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
  test. The agent eval (`eval/`) is in the development repository only.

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
| `docs/` | This documentation. In the development repository also the designs, the research and the runs. |

q4o's public home is <https://github.com/h0ll0wl/q4o>. The project's first name was `orin-moe-engine`; older documents and some local directories
still have it. A release is an
export of it (`tools/export-release.sh`) without the runs, the research, the designs, the llama.cpp patches and the eval.

## Licence

Apache License 2.0: [LICENSE](LICENSE). Copyright 2026 h0ll0wl: [NOTICE](NOTICE). Borrowed code and data, with their own licences: [engine/THIRD_PARTY.md](engine/THIRD_PARTY.md).

## Status (2026-12-20)

- **Done:** Phase 3. The service runs P4F at temperature 0.3 and effort medium on both boards. Every speed lever on the list has been
  tried, and the ones that pay are kept ([performance.md](docs/performance.md#levers-tried)).
- **Parked:** a third device to hold the experts neither board caches. Estimated 35 → 37-38 tok/s cold, and the output would no longer be
  bit-identical.
- **Not built:** tensor parallelism (estimated no faster). Bigger prefill chunks (`--chunk 1024`) have not been measured.
- **Needs time on the boards:** the service with the MTP file that `q4o convert` makes. Ours has its output matrix in Q4_K, that one in Q6_K:
  52 MB more on the worker, speed and hit rate unmeasured ([convert.md](docs/convert.md#the-mtp-file-our-service-runs)).
- **Not built in the agent eval:** tracks beyond its two, operations and home automation with security ([quality.md](docs/quality.md#tracks-not-built)).
- **Waiting:** the next work, the booster join, has a design in the development repository and waits for the owner's approval.
