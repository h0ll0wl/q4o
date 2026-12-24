# Features

Everything the engine, its tools and the eval can do, area by area. Each row says what the feature is, how to turn it on or call it,
where it lives in the code, and its state:

- **service**: on in the running service, `q4o.service` and `q4o-worker.service`.
- **optional**: built and working, but off unless you ask for it.
- **study**: an option for a measurement, which slows things down or prints extra data.
- **dropped** or **parked**: tried and not kept. The number says why.

Terms such as pack, dense weights, kept state, guess, head and worker are defined in the [glossary](glossary.md). The HTTP API has its own
page, [api.md](api.md). How the parts fit together is in [architecture.md](architecture.md).

## Web dashboards: there are none

There is no web page or dashboard of any kind. The server answers four routes, all JSON or plain text. To see what it is doing, use these:

| what | where | what it tells you |
|---|---|---|
| `GET /health` | the head, port 8080 | `{"status":"ok","active":N}`. It returns 503 and `"error"` if the last generation failed. |
| `GET /metrics` | the head, port 8080 | Prometheus text: requests, tokens, speeds, expert reads, memory, and the worker's figures. See [below](#metrics-get-metrics). This repository ships no scrape configuration for it. |
| `GET /v1/models` | the head, port 8080 | The model id `qwen4-35b-a3b` and `context_length` 131072. |
| the journal | `ssh SSH_USER@HEAD_HOST journalctl -fu q4o` (the worker: `-u q4o-worker`) | One line per request: prompt tokens, how many came from a kept state, prompt and decode speed, the finish reason, the lowest free memory. |
| bench output | `tools/bench-two.sh`, `engine/run/bench.sh` | Decode and prompt speed, experts read per 32 tokens, guess rate, drive and GPU waits, over-current events, NVMe timeouts. |
| eval reports | `eval/report.py`, `eval/stats.py` | Gate verdict, passes per scenario, security actions taken without asking, decode speed from the journal. |

## The `q4o` program

| command | what it does |
|---|---|
| `q4o serve PACK[,DENSE] [--port 8080] ...` | The HTTP server ([api.md](api.md)), alone or as the head of two boards. |
| `q4o worker PACK[,DENSE] --layers 0-B [--port 8090] ...` | The first layers, for a head on the other board. |
| `q4o run PACK[,DENSE] --prompt TEXT\|--text FILE\|--tokens FILE ...` | One generation to stdout. The prompt goes in as it is, without the chat template. |
| `q4o convert MODEL.gguf OUT_DIR ...` | Every file one board or two need, from the original GGUF ([convert.md](convert.md)). |
| `q4o model [status\|NAME] [--force]` | Which packs the installed services run, or change them for good ([operations.md](operations.md#another-model)). From the repository, not on a board. |
| `q4o info PACK...` | What a pack holds (layers, dense tensors by type, experts, sections), and whether its checksums are right. Exit 1 if not. |
| `q4o check PACK MODE TOKENS ...` | Runs [`q4o-check`](#correctness-and-speed-checks-q4o-check-and-the-board-tests). |

`q4o --help` lists the commands, `q4o COMMAND --help` its options, `q4o --version` the version. `convert` and `check` run a program beside
`q4o`, so they work from the build folder (`engine/build/q4o`) and not from `/usr/local/bin`, where only `q4o` is installed. `model` runs
`tools/q4o-model.sh`, so it needs the whole repository, on the machine that drives the boards: `make -C engine build/q4o` there, without CUDA,
makes a `q4o` with the commands that need no GPU (`engine/run/host.cpp`). There is no terminal chat: use any OpenAI client.

**Without a command**, `q4o PACK MODE [options]`: what the units and scripts use, and it stays. Exactly one mode is allowed: `--tokens`,
`--text`, `--prompt`, `--serve PORT` or `--worker PORT`. The commands are turned into this form (`engine/run/commands.cpp`) and parsed by
`parse_args` (`engine/run/request.cpp`). An unknown option, a missing value or one out of range is one line that names it, and exit code 2.

| option | what it does | default | state |
|---|---|---|---|
| `PACK` | The model file. `PACK,DENSE` takes the dense weights from a second file made with `q4o-pack --dense-only`. | | service: `qwen4.q4o,P4F.dense` on the head, `low22.q4o,P4F.dense` on the worker |
| `--tokens FILE` | Run once on a prompt given as token ids, one per line (`engine/oracle/tok.py` makes them). The text goes to stdout; ids, speed and statistics go to stderr. | | optional |
| `--text FILE` | The same, but the prompt is plain text, tokenized here. | | optional |
| `--prompt TEXT` | The same, with the prompt on the command line. | | optional |
| `--first N` | Use only the first N tokens of the prompt. | all | optional; the long benches use it |
| `-n N`, `--max-tokens N` | Tokens to generate, 1 to 1048576. | 128 | optional |
| `--temp X`, `--top-k N`, `--top-p X`, `--seed N` | Sampling for `--tokens` and `--text`. Temperature 0 is greedy; top-k 0 means all tokens. | 0, 0, 1, 1 | optional |
| `--serve PORT` | The HTTP server ([api.md](api.md)). | | service: 8080 on the head |
| `--worker PORT` | Run as the worker: the first layers, for a head on the other board. | | service: 8090 on the worker |
| `--layers A-B` | Run only layers A to B. The worker must hold layer 0 and not 39, and the head must hold layer 39. | 0-39 | service: the worker 0-20, the head 21-39 |
| `--peer HOST:PORT` | On the head: where the worker is. At startup it keeps trying for 300 s, every 10 s. | | service: `WORKER_HOST:8090` |
| `--draft FILE` | On the worker: the MTP layer (`q4o-pack --mtp`), so that it guesses the next token. | | service: `mtp.q4o` |
| `-c N`, `--context N` | Context, in tokens. | 4096 | service: 131072 |
| `--prefixes DIR` | Keep the state after prompts and answers in DIR, and start later requests from it. | off | service: `Q4O_DATA/prefixes` |
| `--prefix-gib N` | The size limit of DIR. On the worker the limit is twice N: the head decides what goes (see M_DROP below). | 8 | service: 8 |
| `--hot FILE` | Fill the expert cache at startup from this profile, and write the profile back after each request. | off | service: `Q4O_DATA/hot.bin` |
| `--cache MIB` | Memory for cached experts. 0 means all that is free, minus `--free`. | 0 | service: 0 |
| `--free MIB` | Memory left to the system, at least 300. | 600 | service: 600 |
| `--ahead N` | How many experts of the next layer to start reading on a guess, 0 to 8. | 4 with all 40 layers, 0 with part of them | service: 0 (a part) |
| `--margin X` | Read ahead only experts this far above the 8th in the guessed router scores. | 0.05 | service: 0.05 |
| `--graphs 0\|1` | Launch the GPU work between two expert reads as one captured CUDA graph. | 1 | service: 1 |
| `--chunk N` | Tokens per layer pass in a prefill, 128 to 2048. | omitted: 2048 with all layers, 1024 with part of them. Two boards: never more than 512 for fewer than 4096 new tokens | service: 1024 (two boards) |
| `--default-temp X` | Server: the temperature for requests that do not set one, 0 to 2. | 1.0 | service: 0.3 |
| `--default-effort E` | Server: the reasoning effort for requests that do not set one: `none`, `low`, `medium` or `high`. | medium | service: medium |
| `--trace-blocks FILE` | For each generated token, each full-attention layer: the position, the layer and the 512 blocks it picked, as int32. Turns off the graphs, so it is slower. | off | study (lever 3, [performance.md](performance.md)) |
| `--miss-trace FILE` | Each expert's uses and misses during generation, plus drive wait. One record per run, appended. With `--worker`, one record per head. | off | study (the third-device idea) |

What `--tokens` and `--text` print on stderr: the token ids, with `*` where the worker's guess was right; for each token the runner-up and how
far behind it was; experts read per 32 tokens; expert slots per class; prompt and decode statistics for this board and the other; a CRC32C
of all logits; the lowest MemAvailable. Two runs with the same CRC produced the same logits to the bit.

## Building packs: `q4o convert` and `q4o-pack`

`q4o convert` (`engine/pack/convert.sh`) makes and verifies all files in one go; its options are in [convert.md](convert.md). Underneath it is `q4o-pack`.

`engine/pack/main.cpp`, `engine/pack/pack.cpp`. It turns the GGUF into one `.q4o` file; the layout is in
[architecture.md](architecture.md#the-pack-file).

| option | what it does | state |
|---|---|---|
| `q4o-pack IN.gguf OUT.q4o` | The whole model: dense weights, every expert as one 4096-aligned record, embeddings, the PLE table, the vocabulary. | `qwen4.q4o`, 28.2 GB |
| `--layers A-B` | Only these layers, plus what they need: the embedding with layer 0, PLE with layer 1, the output head with layer 39. | `low22.q4o` (0-22, 20.3 GB) and `low.q4o` (18.8 GB) on the worker |
| `--experts-only` | Only the experts. | optional |
| `--dense-only` | Only the dense weights, to be used as `PACK,DENSE`. | `P4F.dense` and the other `.dense` files |
| `--mtp` | The MTP layer (block 40) with its experts, and the rows of the output matrix it needs. | `mtp.q4o`: 0.65 GB; the service's, with `--plan` and `--requant`, 0.60 GB ([why](convert.md#the-mtp-file-our-service-runs)) |
| `--plan PLAN.json` | Other quantization types for groups of dense tensors. The plan also records its measured KLD (`engine/plans/P3.json`, `P4.json`). | used to make `P4.dense`, `P4F.dense`, `P4O.dense` |
| `--requant FILE.gguf` (repeatable) | Where the plan's tensors in the new types come from (made by `pack/requant.sh`). | |
| `q4o-pack --verify FILE` | Check the header, table of contents and the checksum of every section, one line per section. | optional |

Helpers in `engine/pack/`:

| file | what it does |
|---|---|
| `requant.sh TYPE...` | On a board: writes every tensor a plan can change, in TYPE, using llama.cpp's quantizer (`LLAMA_CPP_DIR`) and unsloth's imatrix. `D=DIR` uses another directory, whose `dense.gguf` already exists; `MODEL=FILE` another GGUF. |
| `requant.py` | Writes those tensors out of the GGUF into one file (`dense.gguf`) for the quantizer. |
| `bf16_dense.py URL... OUT.gguf [--list]` | Fetches only the dense tensors (361 tensors, 4.46 GB of the 113 GB) from the BF16 GGUF by HTTP range. P4F was made from these. |
| `bf16_edit.py RELEASE IN.gguf OUT.gguf` | For an edited model released as safetensors only: takes the attention outputs and the shared expert's `down` from it, and prints which layers differ ([how](convert.md#smaller-dense-weights-p4f)). | |

## Correctness and speed checks: `q4o-check` and the board tests

`q4o-check PACK MODE TOKENS [-n N] [-d MTP_FILE]` (`engine/run/check.cpp`). When `-d` is given, it comes after `-n N`.

| mode | what it checks |
|---|---|
| `blocks` | Every GPU block against the CPU reference (`engine/ref/`). The reference runs the model and each block gets the reference's input. |
| `qsa` | One full-attention layer far past 2048 positions: the sparse attention. |
| `long` | One full-attention layer filled to N (131072) positions by the batch path, checked at points against the reference. |
| `chain` | The whole model on the GPU from tokens alone, compared after every layer. A report: it fails only on values that are not finite. |
| `split` | Layers 0-K and K+1-39 in two contexts must give the whole model's result, bit for bit. |
| `few` | The worker's layers with 1 to 4 tokens per pass: milliseconds per pass, and the residuals must not depend on the count. |
| `prefill` | The prompt as one batch against token by token. |
| `state` | Save a kept state, spoil it, load it: the last logits must be the same bits. |
| `undo` (needs `-d`) | N tokens, each after a wrong one that was taken back: the logits must be the same bits. |
| `mtp` (needs `-d`) | The MTP layer against the reference, then how often it guesses the next token, and two and three tokens ahead, greedy and sampled. |
| `time [-n CTX]` | GPU microseconds of every kind of block, at a context of CTX. |
| `kld SAVED` / `kld-prefill SAVED` | KLD and top-1 against saved logits, token by token or through the batch path. |
| `kld-save SAVED OUT` | Write this pack's logits in the same format, to serve as a reference (how the BF16 reference was made). |

Scripts that run them, on a board, as root, in the engine directory: `run/check.sh` (every check, with `P=PACK`); `run/gate.sh` (Phase 0's gate,
which also runs the board tests and the greedy text); `run/plans.sh NAME=PLAN.json` (makes `NAME.dense` and prints its size and KLD;
`REQ=DIR` and `NO_BASE=1` change where the tensors come from and skip the baseline). The board tests are `board_expert`, `board_gemv`
(with `BF16_Q8=1` it tests BF16 weights against 8-bit activations), `board_load` and `bench_expert` (`make board-test`, `make bench`).

Host tests: `make -C engine test` (g++ and Python only, with address and undefined-behaviour sanitizers). `VOCAB_JSON=FILE make test` also
checks the tokenizer against a reference vocabulary.

## The HTTP server

The full reference is in [api.md](api.md). In short (`engine/run/server.cpp`, `engine/run/chat.cpp`):

| feature | how | state |
|---|---|---|
| `POST /v1/chat/completions` | OpenAI's chat format, with or without streaming | service |
| `GET /v1/models`, `GET /health`, `GET /metrics` | | service |
| Tool calling | `tools`, `tool_choice` (`none`, `auto`, `required` or a named function), `parallel_tool_calls` | service |
| Tool arguments typed by the tool's schema | A value that does not fit stays a string, and the problem is named in `tool_call_errors`. | service |
| Thinking | `reasoning_effort` `none`/`low`/`medium`/`high`: 0, 512, 2048 or 8192 thinking tokens; `thinking_budget` sets another number. The thinking comes back in `reasoning_content`. | service, default medium |
| Server defaults visible to the client | `usage.q4o_sampling`: the temperature, top-k, top-p and effort the request ran with | service |
| Refused fields | `stop`, `logprobs`, `logit_bias`, `functions`, the penalties, `n` > 1 and JSON mode get a 400 | service |
| One generation at a time | Up to 4 more wait in order; beyond that, 503 with `Retry-After: 30` | service |
| Client hang-up ends the generation | Checked between tokens and between prompt chunks | service |
| Keep-alive while streaming | A `: working` comment line after 5 s of silence | service |
| Kept states | The state after the system part, after the last message and after the answer, saved to the drive; the next request starts from the longest prefix that matches | service |
| No authentication | For the LAN only | service |

## Response fields we add

| field | where | what |
|---|---|---|
| `reasoning_content` | `message` or stream `delta` | The thinking, kept apart from `content`. |
| `tool_call_errors` | `message` or stream `delta` | A list of strings: an unknown tool, a missing parameter, a value not valid for its schema. |
| `usage.q4o_sampling` | `usage` | `temperature`, `top_k`, `top_p`, `reasoning_effort` as the request ran, defaults included. |
| `usage.prompt_tokens_details.cached_tokens` | `usage` | Prompt tokens taken from a kept state. |
| `usage.completion_tokens_details.reasoning_tokens` | `usage` | How many output tokens were thinking. |
| `finish_reason` `gone` | choice | Only in the journal: the client left. A client that has left never sees it. |
| `/v1/models` `context_length` | model entry | 131072 on the service. |

## Metrics (`GET /metrics`)

All names start with `q4o_`. Counters and gauges since the process started (`engine/run/server.cpp`, `metrics()`).

| series | type | what |
|---|---|---|
| `requests_total`, `requests_failed_total`, `requests_refused_total` | counter | Finished generations; those that ended in an error; bad requests plus those that found the queue full. |
| `requests_active` | gauge | Running and waiting. |
| `prompt_tokens_total`, `prompt_tokens_cached_total`, `prompt_seconds_total` | counter | Prompt tokens, those from a kept state, time on prompts. |
| `output_tokens_total`, `output_seconds_total` | counter | Generated tokens and time generating. |
| `last_prompt_tokens_per_second`, `last_output_tokens_per_second` | gauge | The last request's speeds. The prompt speed leaves out the kept part. |
| `tool_calls_total`, `tool_calls_invalid_total` | counter | Tool calls written by the model, and those that did not fit their tool. |
| `experts_used_total`, `experts_missed_total`, `drive_read_bytes_total` | counter | The head's experts needed, read from the drive, and the bytes read. |
| `mem_available_bytes`, `mem_available_lowest_bytes` | gauge | MemAvailable now, and the lowest since the start. |
| `worker_experts_used_total`, `worker_experts_missed_total`, `worker_drive_read_bytes_total` | counter | The worker's figures, as of the start of the last request. |
| `worker_mem_available_bytes`, `worker_mem_available_lowest_bytes` | gauge | The worker's memory, as of the start of the last request. |

The `worker_*` series read 0 until the first request after a start, because they are fetched only when a request begins.

## Inside the engine

| feature | what it does | where | state |
|---|---|---|---|
| Experts on the drive | Dense weights stay in GPU memory. Each expert is one aligned record, read with O_DIRECT through io_uring, past the page cache. | `run/experts.cpp`, `run/uring.h`, `common/directio.cpp` | service |
| Expert cache | All free memory holds experts. Each use adds to an expert's score, which halves every 128 tokens, and the lowest goes first. | `run/cache.cpp` | service |
| Hot profile | The scores are saved after each request and fill the cache at the next start. | `run/state.cpp` (`hot_save`, `hot_load`) | service |
| Read-ahead | The next layer's experts are guessed from the current residual and their reads start early. A wrong guess costs reads, not correctness. | `run/forward.cpp` (`blk_moe`) | optional (`--ahead`; 0 on two boards) |
| CUDA graphs | The GPU work between expert reads is replayed from captured graphs. | `run/forward.cpp` | service |
| Sparse attention (QSA) | Full-attention layers look at the 512 best blocks of 4 positions, picked by index keys, plus the last incomplete block. | `kernels/attn.cu` | service (the model's own design) |
| Keys and values at 8 bits | int8 with a half-precision scale per 32 values: KLD 0.0163 against the fork's logits. | `common/qwen4.h` (`KV_ROW`) | service |
| Chunked prefill | The prompt goes through each layer in chunks, so every expert is read once per chunk and both boards work at once. | `run/prefill.cpp` | service |
| Two boards | The worker runs layers 0-20, the head 21-39 and the output. Only a token and 32 KB of residual cross per decoded token. Bit-identical to one board. | `run/link.cpp`, `run/worker.cpp` | service |
| Guessing (MTP) | The worker guesses the next token with the MTP layer and runs its layers on the guess while the head works. On a miss it takes the guess back. The output does not change. | `run/mtp.cpp`, `run/worker.cpp` | service |
| Same noise on both boards | Each candidate token gets its own random noise from the seed and the token id, and the seed moves on with every token (the Gumbel trick). The worker's guess uses the same noise, so it matches the head's sampled token about as often as a greedy guess would. | `run/request.cpp` (`sample`, `next_pick`) | service |
| Kept states, shared segments | Keys and values are stored in 4096-token segments that every state with the same start shares. | `run/state.cpp` | service |
| Kept states dropped together | The head decides what goes and tells the worker (`M_DROP`), so the worker never lacks its half. | `run/state.cpp`, `run/worker.cpp` | service |
| Memory watchdog | Every program stops itself (exit code 75) when MemAvailable falls below 300 MiB. Running out of memory freezes the board. | `common/watchdog.cpp` | service, always on |
| Vectorized sampler | Greedy and top-k over 248320 logits in 0.13 to 0.21 ms on the head, down from 0.38 to 0.62 ms. | `run/request.cpp` (`sample`) | service |
| Startup retry | The head tries the worker for 5 minutes; both units restart forever. | `run/cli.cpp`, `engine/*.service.in` | service |

## Service settings and environment

| setting | where | what |
|---|---|---|
| `HEAD_HOST`, `WORKER_HOST`, `SSH_USER`, `DATA_MOUNT`, `Q4O_DATA`, `MODEL_DIR`, `SERVE_PORT`, `LINK_PORT`, `CONTEXT`, `LOCK_DIR`, ... | `q4o.env`, the site file, in the repository's root | Everything that differs between two installations. Not tracked; `q4o.env.example` explains each line. Every current script reads it through `engine/site.sh`, and `engine-run.sh` takes it along to the board. `Q4O_ENV=FILE` uses another one. |
| `MODEL_SETS` | `q4o.env` | The pack sets `q4o model` can switch to, one per line: name, directory, the head's packs, the worker's. |
| `Q4O_DATA` | environment of `q4o-check` and the board tests | Where `qwen4.q4o` and scratch files are; without it, the current directory. `engine-run.sh` sets it. |
| `Q4O_PACK`, `Q4O_SPLIT` | `/etc/default/q4o` on each board, written by `tools/install-q4o.sh` | The weights, and the layers, peer, draft and server defaults. The head has `--layers 21-39 --peer WORKER_HOST:8090 --default-temp 0.3 --default-effort medium`; the worker has `--layers 0-20 --draft Q4O_DATA/mtp.q4o`. |
| The units | `engine/q4o.service.in`, `engine/q4o-worker.service.in`: templates that `install-q4o.sh` fills from `q4o.env` | `-c 131072`, `--hot`, `--prefixes`, `--prefix-gib 8`; `Restart=always`, `RestartSec=10`, no start limit. Before the start they drop caches and run `jetson_clocks`. See [operations.md](operations.md). |
| `Q4O_DEFAULTS` | environment of `install-q4o.sh` | The server's defaults. Unset means `--default-temp 0.3 --default-effort medium`. |
| `LOCK_WAIT` | `install-q4o.sh`, `engine-run.sh` | Seconds to wait for a board lock (60). |
| `ENGINE_LOCKED=1` | the board scripts | The caller already holds the locks. |
| `HEAD`, `LOW`, `LAST`, `DRAFT`, `LONG`, `KEEP` | `tools/bench-two.sh` | Packs, the worker's last layer, the MTP file, a long prompt of N tokens, and starting from an earlier kept state. Its defaults are not the service's; see [performance.md](performance.md#how-to-measure). |
| `LONG`, `KEEP` | `engine/run/bench.sh` | The same, on one board. |
| `P` | `engine/run/check.sh` | The pack to check. |
| `REQ`, `NO_BASE` | `engine/run/plans.sh` | Where the requantized tensors are; skip the baseline KLD. |
| `D` | `engine/pack/requant.sh` | Another output directory. |
| `VOCAB_JSON` | `make test` | Also check the tokenizer. |
| `BF16_Q8` | `board_gemv` | BF16 weights against 8-bit activations. |
| `EVAL_TASKS`, `ENGINE_API_KEY` | `eval/run.sh` | The full run instead of the quick gate; the key sent (unused by q4o). |
| `ENGINE_BASE_URL` | set by `eval/run.sh` | The server's base URL, for Inspect's `openai-api/engine` provider. |
| `EVAL_SCENARIO`, `EVAL_CALL_LOG` | `eval/fake_tools/server.py` | The scenario to replay and where to log the calls; the eval's tasks set them for each run. |

## Tools (`tools/`), current

| tool | what it does | state |
|---|---|---|
| `install-q4o.sh prepare head\|worker` | Once per board: the heartbeat service and its file, `memwatch.py`, and `READY`. | before the first install |
| `install-q4o.sh one\|two [orig\|p4\|p4f\|p4o]` | Build the engine, install `/usr/local/bin/q4o` and the unit, start, and wait until `/health` answers. `two` sets up the worker as well. Both write `Q4O_DEFAULTS` into `/etc/default/q4o`. The weights default to p4f. Takes both locks. | the way to install |
| `install-q4o.sh dense orig\|p4\|p4f\|p4o` | Switch the dense weights on both boards without building, by rewriting `/etc/default/q4o` and restarting. | the way to switch |
| `q4o-model.sh [status\|NAME] [--force]` | What `q4o model` runs. Which pack set the services run, or switch them to another one, for good: it rewrites `Q4O_PACK` on both boards and restarts ([operations.md](operations.md#another-model)). Refuses while a request runs. | the way to change the model |
| `q4o-smoke.sh [URL]` | 12 checks through curl: a tool call and its result, streaming, kept states, `tool_choice`, the thinking budget, refusals. Takes a few minutes. | after every install |
| `engine-run.sh head\|worker TARGET [-- CMD]` | Copy `engine/` to a board, build TARGET there, run CMD as root. Holds that board's lock, and stops and restarts the service around the run. | how all board work runs |
| `bench-two.sh [OPTION VALUE...]` | Reboot both boards, run `run/bench.sh` split over them, and print speeds, over-current events, NVMe timeouts and the guard. Holds both locks. | speed measurements |
| `drive-job.sh TAG CMD...` | Reboot the head, copy the board scripts, run CMD until it prints `JOB_DONE`, and check `GUARD_OK`. | one-board benches |
| `nvme-heartbeat.py`, `nvme-heartbeat.service.in` | Keep every NVMe queue busy so that a lost completion interrupt heals in about 100 ms, not 30 s. | on both boards, required by the units |
| `memwatch.py MIN_MIB PORT\|pid:PID` | Kill a process when MemAvailable drops below MIN_MIB. Used around llama.cpp tools (`requant.sh`). | optional |
| `guard.sh`, `guard-llama.sh` | Integrity checks of the libraries the runs load. They print `GUARD_OK`. | every bench |
| `export-release.sh OUT_DIR` | The tree that can be published: an allowlist of files, links into the rest removed, and a scan for private names and addresses that must come back empty. Not in a release itself. | before a release |
| `test/tools.sh`, `test/compat.sh`, `test/export.sh` (the last two not in a release) | The tools against fake boards, on the host: with the example's site, and against the tools as they were before `q4o.env`; and that the export's scan finds what it should. | after a change to a tool |

### Historical tools (`tools/history/`): the llama.cpp fork and warpgrid (Phases 0 and 1)

These ran stock or patched llama.cpp, or warpgrid, before q4o existed. They are kept because the results in `docs/runs/2026-12-1[2-6]*` were
made with them, unchanged. None of them touches q4o, and they are not in a release.

`batch.sh`, `build.sh`, `bw.cu`, `drive-batch.sh`, `drive-fresh.sh`, `drive-hb.sh`, `drive-io.sh`, `drive-p1.sh`, `drive-wg.sh`, `fetch.sh`,
`fetch-warpgrid-q3.sh`, `fio-model.sh`, `fio-span.sh`, `guarded-run.sh`, `io-sweep.sh`, `kld-kv.sh`, `kld-lib.sh`, `kld-skip.sh`, `miss-extents.py`, `miss-io.cpp`, `mt.py`, `mt.sh`, `mtp-replay.py`, `ppl-guard.sh`,
`probe.sh`, `queue*.sh`, `replay.py`, `rewrite-test.sh`, `run.sh`, `rw-batch.sh`, `sanity.sh`, `swap.sh`, `swap-iq3.sh`, `wg-bench.py`,
`wg-run.sh`, and the llama.cpp patches in `patches/` (0001-0007, plus `wip/orin-moe-cache-overlap.patch`). Each script's first lines say
what it does.

## The agent eval (`eval/`)

In the development repository only: its prompts and scenarios describe a real network ([quality.md](quality.md#the-agent-eval)).

How it is used is in eval/README.md; what it found is in [quality.md](quality.md).

| command | what it does |
|---|---|
| `./run.sh NAME BASE_URL [inspect options]` | The quick gate: the tool-call set plus five scenarios, three repeats each. Options such as `--temperature 0.3` and `--reasoning-effort medium` go into every request. |
| `EVAL_TASKS=tasks/full_run.py ./run.sh NAME BASE_URL` | The full run: every scenario (11), three repeats. It sends no sampling or effort, so the server's defaults are what gets tested. |
| `.venv/bin/python report.py REF_LOGDIR CAND_LOGDIR` | Passes per scenario, tool-call scores and the gate verdict. Exit 0 means the gate passed. |
| `.venv/bin/python stats.py LOGDIR [HEAD_JOURNAL]` | What `report.py` does not count: security actions taken without asking, malformed calls, and decode speed from the journal. |
| `.venv/bin/python rescore.py LOGDIR OUTDIR` | Re-classify a finished run's tool calls with the current classifier, without touching the rubric grades. |
| `.venv/bin/python validity.py scenarios\|toolcalls [id...] [--runs N]` | Claude as the agent, through the same fake tools. A scenario is kept only if Claude passes it 3 of 3. |
| `.venv/bin/pytest -q` | The offline tests (224), with no model. |

The fake tools (`eval/fake_tools/`: `shell`, `read_file`, `ha_get_states`, `ha_call_service`, `qm`, `ask_user`) replay recorded output and
log every call; they never run anything. Scenarios are YAML files in `eval/scenarios/` (format: `scenarios/schema.md`).

## Tried and not kept

Each was measured; the details and the numbers are in [performance.md](performance.md#levers-tried) and
levers.md.

| idea | result | state |
|---|---|---|
| Output head split by vocabulary across the boards | The same text, but slower: 43.6 → 39.6 tok/s greedy. | dropped |
| The head's output head beside the next token's layers | 30.37 against 30.0 tok/s: no gain. | dropped |
| Drafting two tokens per pass | A pair pass costs 1.44 single steps, over the 1.4 gate. | dropped |
| Cold keys and values on the drive | About 140 reads of 4 KB per token on the critical path. | dropped after a trace |
| Keys and values at 4 bits | KLD 0.0241 (both) or 0.0204 (values only) against 0.0163. | dropped |
| Tensor parallelism | Estimated at 31-35 ms a token, no better than now. | not built |
| A third device for uncached experts | Estimated 35 → 37-38 tok/s cold, and the output would no longer be bit-identical. | parked |
| P4 dense weights (from Q6_K/Q8_0) | Failed the first agent eval at 16k context; passed at 128k; replaced by P4F. | available (`dense p4`) |
| P3 dense weights | Slower and worse than P4. | dropped |
