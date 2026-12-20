# Building and testing q4o

q4o runs Qwen4-35B-A3B (unsloth's UD-IQ3_XXS) on Jetson Orin Nano boards, with the experts on the NVMe. This page is about building and
testing it. What it does and how it runs are in the repository's [README](../README.md) and in `docs/`:
[architecture](../docs/architecture.md), [features](../docs/features.md), [API](../docs/api.md),
[operations](../docs/operations.md) (install, switch, the services), [performance](../docs/performance.md),
[quality](../docs/quality.md), [conversion](../docs/convert.md), [glossary](../docs/glossary.md). The development repository
also has the design.

## The code

| folder | what |
|---|---|
| `pack/` | `q4o-pack`: GGUF to one `.q4o` file, each expert one aligned record; `convert.sh` (`q4o convert`) around it; requantization helpers |
| `common/` | File formats, direct I/O, the model constants, the memory watchdog |
| `kernels/` | The CUDA kernels, one file per kind of block |
| `run/` | Arena, expert cache and reads, forward pass, prefill, kept states, chat format, server, worker, `q4o` and its commands (`commands.cpp`), `q4o-check` |
| `ref/` | The same blocks in plain, slow C++: what the kernels are checked against |
| `oracle/` | Token ids, the fork's saved greedy text, the reference tokenizer and chat-template cases |
| `tests/` | Host tests (`test_*.cpp`) and board tests (`board_*.cu`) |
| `plans/` | Dense-weight plans for `q4o-pack --plan`, each with its measured KLD |
| `third_party/` | cpp-httplib and nlohmann/json; what is borrowed is listed in `THIRD_PARTY.md` |

## Build and test

Host tests need only g++, Python with numpy, and llama.cpp's source for its `gguf-py` (`LLAMA_CPP=DIR`, default `~/src/llama.cpp-upstream`);
everything else needs a board's `/usr/local/cuda`. Paths and hosts below are the names in the site file, `q4o.env`. `tools/engine-run.sh` takes the board's lock, copies
this folder to `Q4O_DATA/engine`, builds a target there and runs a command as root (the watchdog locks its memory). It stops the
service first and starts it again after.

```
make -C engine test                                                   # host, with sanitizers
tools/test/tools.sh                                                   # host: the tools against fake boards
tools/engine-run.sh head pack -- pack/convert.sh MODEL-00001-of-00002.gguf Q4O_DATA --layers-split 22
tools/engine-run.sh head pack -- pack/requant.sh q4_k                # dense weights in other types, then pack and measure a plan:
tools/engine-run.sh head "engine pack" -- run/plans.sh P4=plans/P4.json
tools/engine-run.sh head engine -- build/q4o run Q4O_DATA/qwen4.q4o --tokens oracle/prompts/chat.tok -n 16
tools/engine-run.sh head engine -- build/q4o check Q4O_DATA/qwen4.q4o blocks oracle/prompts/long.tok -n 24
```

Make targets: `test` and `pack` on any machine; `engine` (`q4o`, `q4o-check`), `board-test` and `bench` on a board.

A prompt is token ids, one per line (`oracle/tok.py` makes them). `run/check.sh` runs every correctness check: each GPU block against `ref/`,
sparse attention, layers split over two contexts, prefill, kept states, and the KLD against the fork's saved logits. With `-d mtp.q4o`
after `-n N`: `undo` (a token taken back gives the same bits), `mtp` (the MTP layer against the reference, and how often it guesses right).
`few` times 1-4 tokens per pass; `time -n 131072` times every block at a full context. Every mode is listed in
[features.md](../docs/features.md#correctness-and-speed-checks-q4o-check-and-the-board-tests).

`run/bench.sh` measures speed on a fresh boot; `tools/bench-two.sh` does it on both boards. The commands the service's numbers came from
are in [performance.md](../docs/performance.md#how-to-measure). `oracle/chat_cases.py` makes `tests/chat_cases.json` from the model's own
template; `VOCAB_JSON=... make test` also checks the tokenizer.

## Rules the code keeps

- **Memory.** Running out of memory freezes the board, so every program stops itself below 300 MiB available (exit code 75).
- **Model data only through O_DIRECT.** Expert records, embeddings and tables are read past the page cache.
- **Same bits.** The expert sum does not depend on what was cached, and two boards, guessing and kept states give the same logits as one
  board. A change that alters the output (precision of keys and values, of the dense weights) reports its KLD with our own check.
- **Borrowed code** gets its `THIRD_PARTY.md` entry in the same commit.
