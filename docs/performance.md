# Performance

All measured numbers in one place, each with its condition. The runs themselves, with raw logs, are in `docs/runs/` of the development
repository; this page links them and does not copy them. A release leaves them out and only names them. **Cold** means the first run after a fresh boot of both boards: the prompt is read from nothing, then the answer is
generated. **Repeat** is a second run that starts from the kept state the first one left, with a warm expert cache. A real chat's next
message lies between the two, so read the cold column.

## The service today (2026-12-18)

Two boards. The worker runs layers 0-20 and guesses with the MTP layer; the head runs layers 21-39 and the output head. P4F dense weights, `-c 131072`,
255 tokens out. Sampled runs use top-k 20, top-p 0.95 and seed 7. Source: Phase 3 RESULTS, the full
matrix of 2026-12-18 (build 39aa013), with 0 NVMe timeouts and `GUARD_OK` on every run.

| weights, sampling | prompt | decode, cold | repeat | guesses right | prompt read, cold |
|---|---|---|---|---|---|
| **P4F, temperature 0.3 (the service's default)** | **130000 tokens** | **35.1 tok/s** | 38.4 | 84% | 152 tok/s |
| **P4F, temperature 0.3** | **120000 (a harder text)** | **32.0** | 37.4 | 71% | 152 |
| **P4F, temperature 0.3** | **2021** | **42.7** | 42.9 | | 121 |
| P4F, greedy | 130000 | 35.9 | 40.1 | 85% | 152 |
| P4F, greedy | 120000 | 35.6 | 37.8 | 69% | 152 |
| P4F, greedy | 2021 | 43.8 | 43.7 | | 121 |
| original, temperature 1.0 (the default until 2026-12-18) | 130000 | 28.4 | 30.7 | 80% | 153 |
| original, temperature 1.0 | 2021 | 31.5 | 31.5 | 74% | 121 |
| original, greedy | 130000 | 29.7 | 32.6 | 92% | 153 |
| original, temperature 0.3 | 130000 | 28.6 | 30.9 | 79% | 153 |
| original, greedy | 2021 | 35.3 | 35.4 | 88% | 123 |
| original, temperature 0.3 | 2021 | 34.1 | 34.2 | 84% | 122 |

- **One run per row, and runs differ.** The default at 130000 tokens, cold, on the same two boards: 35.1 tok/s on 2026-12-18, 34.1 and 32.3 on
  12-21, 33.0 and 31.9 on 12-23, with the prompt read at 152, 147, 126, 134 and 134 tok/s. The output was the same; the time spent waiting for the drives
  changed, and why is not known. Compare two settings only within one session.
- Reading 130000 tokens from nothing takes about 14 minutes 10 seconds. After that, each next message of the chat starts from its kept
  state in 1-2 seconds.
- Through the HTTP server (the original weights, temperature 1.0), a chat request of 116729 tokens was read at 145.6 tok/s and decoded at
  27.4; the next message started 1.5 s after the request and decoded at 29.0.
- The agent eval measured, over whole runs of agent turns (the largest prompt 16000-25000 tokens), P4F at 0.3 and medium effort decoding
  at 38.5 tok/s, against the original weights at 1.0 and medium at 30.1 (eval-full).
- With the faster sampler (lever 2, below), P4F at 0.3 with 130000 tokens did 35.2 cold, with the same text.

### Where a token's time goes

Cold, 130000 tokens of context, the original weights, from `q4o-check time` and the run's statistics
(levers.md):

| board | per token |
|---|---|
| head (sets the pace) | 33.3 ms: drive 6.4, GPU 16.9, output head 5.5, waiting for the worker 2.7, host 1.8 |
| worker | about 26.5 ms of work: drive 3.7, GPU 19.3, the guess 2.8, host 0.5. Idle the rest of the time. |

With P4F, the output head takes 3.3 ms instead of 5.5, and the head waits longer for the worker (4.8 ms against 2.7): on P4F, the worker is nearly the period.

The miss trace of P4F at 0.3, 130000 tokens, cold (levers.md), per token:

| board | experts used | read from the drive, cold / repeat | waiting for the drive, cold / repeat |
|---|---|---|---|
| head | 152 | 4.09 / 2.32 | 5.26 / 3.00 ms |
| worker | 194 (guesses included) | 3.97 / 2.39 | 4.09 / 2.68 ms |

## One board, and the other engines

One board (the head), all 40 layers, the 2021-token prompt, 256 tokens out, greedy, fresh boot, the same way Phase 1 measured:

| engine | weights | decode |
|---|---|---|
| q4o, 2026-12-18 | original (UD-IQ3_XXS) | 12.3 tok/s, repeat 12.4 (the same text as on two boards) |
| q4o, 2026-12-18 | P4F | 15.1, repeat 15.6 |
| q4o, Phase 1 (2026-12-17) | original | 12.73 |
| the llama.cpp fork, patched | original | 8.35-9.9 |

**Warpgrid, plainly.** Warpgrid ran on the worker with **its own checkpoint**, cglab's Q3 (Q3 experts with NVFP4 dense weights), not the
UD-IQ3_XXS file (`tools/history/wg-run.sh` loads `MODEL_DIR/qwen4-q3-warpgrid`). So no warpgrid run used the same weights as q4o. Its
numbers on the worker (jp7, JetPack 7.2.2):

| warpgrid configuration | decode |
|---|---|
| its 6-gate eval, its published settings (expert skipping 0.14, the largest pool), warm expert profile, builds ae0d416 / 0631050 | 13.6-14.0 tok/s |
| the same, cold profile | 12.4-12.8 |
| our 2K prompt, skipping 0.14, the largest pool, profile off (build cda3d06) | 8.9-9.4 |
| our 2K prompt, exact top-8 (no skipping, so the model as trained), the largest pool, profile off (build cda3d06) | 5.9 |

Expert skipping leaves out uncached experts with low router weight, which changes the output; q4o always runs all 8. On its own eval, with
its own weights and skipping, warpgrid's best is ahead of q4o's one-board 12.3-12.4 by about 10%. With exact experts on our prompt, its
older build was far behind. Phase 3's RESULTS called this a comparison "with identical weights"; the run files do not support that. Two
boards are where q4o is clearly ahead: 35.3 tok/s greedy on the 2021-token prompt with the original weights, 2.9 times its own one board.

## Power

No power run with a log exists. The boards run at MAXN_SUPER, as the 2026-12-16 run files record, and the units and benches run
`jetson_clocks`; Phase 3 changed no power setting.
What was watched is the head's over-current alarm, `/sys/class/hwmon/*/oc3_event_cnt`. It counts about 95 events a second during decode
(768-771 per bench run) and none while reading the prompt; the worker shows 0, or rarely 5-11. The head's GPU times stay within 0.6% of the worker's
for the same blocks, so no throttling shows (Phase 3 RESULTS).

**One reading, not a run with a log:** during an eval run on 2026-12-18, `tegrastats` VDD_IN read about 15.4 W on one board and 16.2 W on
the other while generating, 31.6 W together at about 39 tok/s: about 0.8 J per token. No log was kept.

## History: from 0.7 to 35 tokens a second

Decode speed at each step. The condition changes between rows, so each row says what it is. The early rows used stock or patched llama.cpp
on the board then called orin (now the worker).

| date | what changed | engine | decode | condition | source |
|---|---|---|---|---|---|
| 2026-12-14 | the SD card, a 2 GB expert cache | llama.cpp + patches 0001-0002 | 0.714 tok/s | ~2K-token prompt, greedy | sd |
| 2026-12-15 | the NVMe drive | the same, 1 GB cache | 1.0-2.7 (median ~1.8) | the same; 30 s stalls from lost NVMe interrupts | phase0-results |
| 2026-12-16 | `nvme-heartbeat` | the same | 4.89-4.92 | the 2021-token prompt | heartbeat |
| 2026-12-16 | expert prefetch and a 2.5 GB cache (patches 0004, 0005) | llama.cpp, the fork | 8.03; 8.64 with a 3 GB cache | the same | phase1 |
| 2026-12-16 | a faster IQ3_S expert kernel (patch 0007) | the fork | 8.35 | the same, 2.5 GB cache | iq3s |
| 2026-12-17 | first q4o: correct, nothing cached | q4o, the head | 2.6 | correctness gate, experts read layer by layer | phase0 |
| 2026-12-17 | q4o's own cache, reads and kernels | q4o, the head | 12.73 | 2021 tokens, greedy, original weights | phase1 |
| 2026-12-17 | dense weights at 4 bits (P4) | q4o, the head | 16.0 | the same, P4 | phase2 |
| 2026-12-17 | two boards, taking turns | q4o, the worker + the head | 23.6 | the same, P4 | phase2 |
| 2026-12-17/18 | the worker guesses with the MTP layer; context 131072 | q4o, the worker + the head | 31.9 (2021 tokens); 29.6-30.0 (130000) | greedy, original weights | phase3 |
| 2026-12-18 | P4F weights, temperature 0.3 (the service) | q4o, the worker + the head | 42.7 (2021); 35.1 (130000) | cold, temperature 0.3 | phase3 |

```mermaid
flowchart LR
    a["SD card, llama.cpp: 0.7"] --> b["NVMe: 1.0-2.7"]
    b --> c["heartbeat: 4.9"]
    c --> d["fork patches: 8.0-8.4"]
    d --> e["q4o, one board: 12.7"]
    e --> f["P4 dense: 16.0"]
    f --> g["two boards: 23.6"]
    g --> h["MTP guess: 31.9"]
    h --> i["P4F at 0.3: 42.7, or 35.1 at 130k"]
```

Prefill, for the record: the fork read 2021 tokens at 68 tok/s, q4o's Phase 1 at 109.75, two boards with P4 at 120, and Phase 3 at 121-123
for 2021 tokens and 152-154 for 130000.

## Levers tried

Every idea that was built or measured for speed, with its number. **Kept** is in the service.

| lever | result | kept |
|---|---|---|
| Own engine: expert cache, io_uring reads, fused kernels (Phase 1) | 12.73 against the fork's 8.35-9.9 tok/s, one board, the same weights | kept |
| Batch prefill (2048 tokens per layer pass) | 109.75 against the fork's 68 tok/s | kept |
| CUDA graphs | 55.7 → 53.5 ms GPU per token, mostly from the attention change that came with them; kept for less host work | kept |
| Read-ahead of the next layer's experts | 59% of the reads ahead are right at a margin of 0.05 | kept, one board only |
| Hot expert profile at start | 13.75 instead of 13.10 tok/s from a cold start (64 tokens, not a fresh boot) | kept |
| Dense weights at 4 bits, P4 (Phase 2) | 16.0 against 12.7 tok/s on one board | replaced by P4F |
| Dense weights at 3 bits, P3 | slower than P4 (15.4-15.6) and worse (KLD 0.17) | dropped |
| Two boards, layers split, taking turns | 23.6 against 16.0 tok/s (P4) | kept |
| The worker guesses with the MTP layer | 67.1 → 46.4 ms a token at 120000 (original weights) | kept |
| P4F dense weights | 35.5 against about 30 tok/s cold at 130000 | kept |
| Temperature 0.3 instead of 1.0 | right guesses 87% against 75% (long.tok) and 81% against 62% (chat.tok), estimated at 3-5 ms a token; measured on the original weights: 28.4 → 28.6 tok/s at 130000, 31.5 → 34.1 at 2021 | kept |
| Vectorized sampler (lever 2) | 0.38 → 0.13 ms greedy, 0.62 → 0.21 sampled; 35.07 → 35.17 tok/s cold at 130000 | kept |
| The head's output head beside the next token's layers | 30.37 against 30.0 tok/s: the output head slows the GPU by what it takes | dropped |
| Output head split by vocabulary across the boards | slower: 43.6 → 39.6 greedy, 38.6 → 35.4 sampled | dropped |
| Drafting two tokens per pass | a pair pass costs 1.44 steps (gate: 1.4); estimated worse at temperature 1.0 | dropped |
| Guessing from repeated text (n-gram) | breaks more right guesses than it repairs: n=2 repairs 4, breaks 87 | dropped |
| Keys and values at 4 bits | more room for about 100 experts, but KLD 0.0204-0.0241 against 0.0163 | dropped |
| Cold keys and values on the drive (lever 3) | half the 512 picked blocks change every token; about 140 reads of 4 KB a token on the critical path | dropped |
| Host work between layers (rest of lever 2) | about 0.6 ms a token, in 30 µs pieces | not worth it |
| Tensor parallelism across the boards | estimated 31-35 ms a token with 80 exchanges, no better than now | not built |
| A third device for the uncached experts | estimated 35 → 37-38 tok/s cold (upper bound about 41); the output would no longer be bit-identical | parked |
| Prefill chunks of 1024 instead of 512 on two boards (2026-12-23) | the prompt of 130000 at 154.3 against 134.3 and 133.9 tok/s in the same session; decode 32.5 against 33.0 and 31.9, about 90 fewer experts cached; the same output. Shorter prompts lose: 81 against 92 tok/s at 700 tokens, 97 against 106 at 1000 | kept from 4096 new tokens up; below that, 512. That build against the one before: 146 against 133 tok/s at 6000 tokens, 154 against 139 at 12000, no difference to see at 700-4200 |
| The next guess beside the step, after a wrong guess (2026-12-21) | 33.5 tok/s between two runs of the old code at 34.1 and 32.3: no gain to see | dropped |

The reasoning behind each, and the profiles, are in levers.md.

## How to measure

Benches hold both board locks, reboot the boards, and print speed, the guard result and NVMe timeouts. The matrix above ran these
(`tools/bench-two.sh`'s own defaults are not the service's: say every pack):

```
Q=Q4O_DATA   # the directory on the boards, from q4o.env
# two boards, P4F, cold 130000 tokens, temperature 0.3, as the service
HEAD=$Q/qwen4.q4o,$Q/P4F.dense LOW=$Q/low22.q4o,$Q/P4F.dense LAST=20 DRAFT=$Q/mtp.q4o LONG=130000 \
  tools/bench-two.sh -c 131072 --temp 0.3 --top-k 20 --top-p 0.95 --seed 7
# the same on the 2021-token prompt: leave out LONG and -c
# one board, head, all 40 layers
flock LOCK_DIR/.WORKER_NAME.lock flock LOCK_DIR/.HEAD_NAME.lock \
  tools/drive-job.sh one bash Q4O_DATA/engine/run/bench.sh Q4O_DATA/qwen4.q4o,Q4O_DATA/P4F.dense
```

`LONG=N` uses the first N tokens of the repository's own text at commit 62f3dde (the same text every time), so it needs the repository's
history, which a release does not have. `KEEP=1` starts from the state an
earlier run kept. Each run prints decode and prompt speed, the experts read per 32 tokens, the guess rate, the drive and GPU waits, the
other board's figures, a CRC32C of the logits (two runs that should be the same must match), over-current events, NVMe timeouts and
`GUARD_OK`. One 130000-token run per change, and the full matrix only at the end of a phase.
