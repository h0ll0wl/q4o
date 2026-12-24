# Operations

Names in capitals (`HEAD_HOST`, `Q4O_DATA`, ...) are the settings of the site file, `q4o.env`: copy `q4o.env.example` and fill it in. Every tool
reads it, and stops with one line without it.

How the service is installed, started, watched and repaired. The two boards are Jetson Orin Nano 8 GB modules, each with a KLEVV CRAS C715
NVMe drive mounted at `DATA_MOUNT`. Both run JetPack 7.2.2 at MAXN_SUPER (as the 2026-12-16 run files record), and the units run `jetson_clocks` before the start.

| board | address | runs | unit | port |
|---|---|---|---|---|
| **head** | `SSH_USER@HEAD_HOST` | layers 21-39, the output head, the tokenizer, the sampler and the HTTP server | `q4o.service` | 8080 |
| **worker** | `SSH_USER@WORKER_HOST` | the embeddings, layers 0-20 and the MTP layer, which guesses the next token | `q4o-worker.service` | 8090 |

Neither port has authentication; both are for the LAN only.

## The rule for touching the boards

The workstation that drives the boards holds two lock files, `LOCK_DIR/.HEAD_NAME.lock` and `.WORKER_NAME.lock`. Anything that touches
the service or a board takes both: installs, benches, checks, reboots. `install-q4o.sh`, `bench-two.sh` and `engine-run.sh` take them
themselves (`flock`, waiting up to `LOCK_WAIT`, default 60 seconds). A caller that already holds them sets `ENGINE_LOCKED=1`. Leave the
service running when you are done: people use it.

## Files on each board

| path | what |
|---|---|
| `/usr/local/bin/q4o` | The engine binary, installed by `install-q4o.sh one\|two`. |
| `/etc/systemd/system/q4o.service` (the head), `q4o-worker.service` (the worker) | The units, made by `install-q4o.sh` from `engine/*.service.in` and `q4o.env`. |
| `/etc/default/q4o` | `Q4O_PACK` and `Q4O_SPLIT`, written by `install-q4o.sh`. This is what to read to see what runs. |
| `Q4O_DATA/qwen4.q4o` | The head's pack: the whole model, 28.2 GB. |
| `Q4O_DATA/low22.q4o` | The worker's pack: layers 0-22, 20.3 GB. `low.q4o` (0-19) is the one P4 uses. |
| `Q4O_DATA/*.dense` | Dense weights to go with a pack: `P4F.dense` (the service's), `P4O.dense`, `P4.dense`, and on the head the study files. |
| `Q4O_DATA/mtp.q4o` | The MTP layer, 0.60 GB with its output matrix in Q4_K, on both boards. The worker uses it. |
| `Q4O_DATA/prefixes/` | Kept states. Each board holds its own half. |
| `Q4O_DATA/hot.bin` | The expert-cache profile, written after each request and read at the start. |
| `Q4O_DATA/engine/` | The engine source and build that `engine-run.sh` copies there. |
| `DATA_MOUNT/heartbeat.bin` | The file `nvme-heartbeat` reads. |
| `DATA_MOUNT/READY` | Must exist, or `engine-run.sh` refuses to run. |

What runs right now, read on 2026-12-18:

```
head   Q4O_PACK=Q4O_DATA/qwen4.q4o,Q4O_DATA/P4F.dense
       Q4O_SPLIT=--layers 21-39 --peer WORKER_HOST:8090 --default-temp 0.3 --default-effort medium
worker Q4O_PACK=Q4O_DATA/low22.q4o,Q4O_DATA/P4F.dense
       Q4O_SPLIT=--layers 0-20 --draft Q4O_DATA/mtp.q4o
```

Both units add `-c 131072 --hot Q4O_DATA/hot.bin --prefixes Q4O_DATA/prefixes --prefix-gib 8`, then `--serve 8080` on the head and
`--worker 8090` on the worker.

## Install and switch

Run these from the repository on the workstation:

```
tools/install-q4o.sh prepare head # once per board (also: prepare worker): the heartbeat service, memwatch.py, READY
tools/install-q4o.sh two          # build on both boards, install both units, start worker then head, wait for /health
tools/install-q4o.sh two orig     # the same with the original weights, which need no P4F.dense
tools/install-q4o.sh dense p4f    # switch the dense weights on both boards, without building (p4f is the default)
tools/install-q4o.sh one          # the head alone, all 40 layers; turns the worker's service off
tools/q4o-smoke.sh                # 12 checks through the API, a few minutes; exit code 0 if all pass
```

`install` stops the service, builds on the board (through `engine-run.sh`), installs the binary and the unit, writes
`/etc/default/q4o`, and starts the service again. It then waits up to 120 s for `/health`; if that fails it prints the last 20 journal
lines. Drop-in files of the units are renamed to `.conf.bak`, because they would override what was installed.

The dense weights `install-q4o.sh dense` can switch to:

| name | head | worker | what |
|---|---|---|---|
| `p4f` (the default) | `qwen4.q4o,P4F.dense`, layers 21-39 | `low22.q4o,P4F.dense`, layers 0-20 | All dense tensors at Q4_K, quantized from the full-precision (BF16) weights. |
| `p4o` | `qwen4.q4o,P4O.dense` | `low22.q4o,P4O.dense` | The same as P4F, but the output matrix stays as in the original. |
| `p4` | `qwen4.q4o,P4.dense`, layers 20-39 | `low.q4o`, layers 0-19 | All at Q4_K, quantized again from the original Q6_K/Q8_0. |
| `orig` | `qwen4.q4o`, layers 21-39 | `low22.q4o`, layers 0-20 | The dense weights as unsloth's UD-IQ3_XXS file has them (Q6_K and Q8_0). |

The server's defaults for requests that set no temperature or effort come from `Q4O_DEFAULTS`. Unset, it is
`--default-temp 0.3 --default-effort medium`, which the agent eval passed ([quality.md](quality.md)).

**Going back to the original weights**, with the defaults they had:

```
Q4O_DEFAULTS="--default-temp 1.0 --default-effort medium" tools/install-q4o.sh dense orig
```

**One board.** `install-q4o.sh one` passes `Q4O_DEFAULTS` the same way, so the head alone also runs P4F at 0.3 and effort medium.

## Another model

`q4o model` changes the packs the installed services run. The sets are the lines of `MODEL_SETS` in `q4o.env`. It runs on the machine that drives
the boards, in the repository:

```
make -C engine build/q4o      # once: without CUDA this makes a q4o with only the commands that need no GPU
engine/build/q4o model            # the packs on each board now, by name
engine/build/q4o model NAME       # run the set NAME
engine/build/q4o model default    # and back
```

It runs `tools/q4o-model.sh`, which does the same without a build. `/usr/local/bin/q4o` on a board cannot do it: the script, the board locks and
the ssh access to both boards are on the machine with the repository.

It looks for the set's packs on both boards first, and changes nothing if one is missing or a request is running (`--force` cuts that request
off). Then it stops the head, writes `Q4O_PACK` into `/etc/default/q4o` and restarts, the worker first, and waits up to 120 s for `/health`.
If that fails, it prints the last 20 journal lines and puts the packs from before back.

- **It stays after a reboot**, until the next switch. `install-q4o.sh one` and `two` keep the packs each board is on; only `install-q4o.sh dense` writes
  `Q4O_PACK` again, with the packs in `Q4O_DATA`.
- `Q4O_SPLIT` stays as it is: the layers, the draft and the server's defaults. `/v1/models` gives the same name for every set.
- The sets share `Q4O_DATA/prefixes` and `hot.bin`. A kept state's name is a hash that begins with the checksums of the pack and its dense
  file, so a set never loads another's states. They share the size limit, and the oldest go first. `hot.bin` only says which experts to
  cache first: after a switch the cache may miss a little more often until it has adapted.
- The boards do not compare their weights when they connect. Change `Q4O_PACK` by hand on both or on neither.

## Startup order and restart policy

```mermaid
flowchart TD
    boot[Board boots] --> mount["DATA_MOUNT mounted"]
    mount --> hb["nvme-heartbeat.service"]
    hb --> pre["ExecStartPre: drop caches, jetson_clocks"]
    pre --> worker["worker: q4o-worker listens on 8090"]
    pre --> head["head: q4o loads its layers"]
    head --> meet{worker answers?}
    meet -- yes --> serve[the head serves on 8080]
    meet -- no, try every 10 s --> meet
    meet -- not within 5 min --> exitfail[the head exits]
    exitfail -- systemd, after 10 s --> pre
```

- Both units `Requires=nvme-heartbeat.service` and wait for `DATA_MOUNT` and the network.
- Before the start, as root: `echo 3 > /proc/sys/vm/drop_caches`, because the driver holds on to memory of ended processes until then, and
  the engine sizes its expert cache by what is free. Then `jetson_clocks`.
- The head tries the worker for 300 seconds, every 10. Then it exits, and systemd starts it again.
- `Restart=always`, `RestartSec=10` and `StartLimitIntervalSec=0`: neither unit ever stays down.
- The processes run as `SSH_USER`, with `LimitMEMLOCK=infinity` and `LimitRTPRIO=20` for the watchdog, `ProtectSystem=strict`, and write access
  only to `Q4O_DATA`.
- **If the worker goes away during a request**, that request fails with a 500. The next request connects again. If the worker has lost its state,
  the prompt is read again from the start, or from a kept state.
- **Without the worker, the head does not answer.** To run without the worker, use `install-q4o.sh one`.

At start, each board logs one line:

```
q4o: qwen4-35b-a3b on port 8080, context 131072, slots 482 1285 1285, 224 kept states
q4o: layers 0-20 for another board on port 8090, context 131072, chunks of 1024, slots 3310 0 0
```

The slots are the expert cache, per expert class (layers 0-23, 24-31, 32-39). How much memory they take is in
[architecture.md](architecture.md#memory-on-each-board).

## Making way for other GPU work

The service takes nearly all of a board's memory. `engine-run.sh` and `drive-job.sh` stop it and start it again themselves. Before
anything else that needs the GPU, such as llama.cpp or warpgrid, run `sudo systemctl stop q4o` (or `q4o-worker`), and also `disable` it if
the job reboots the board. `engine-run.sh` refuses to start if `llama-server` or `warpgrid` is running.

## Watchdogs and helper services

| what | where | what it does |
|---|---|---|
| Memory watchdog | inside every q4o program (`engine/common/watchdog.cpp`) | A real-time thread, with its memory locked, watches MemAvailable. Below 300 MiB the program exits with code 75. The board has no swap, and running out of memory freezes it until a power cycle. The engine also leaves `--free 600` MiB alone when it sizes its cache. |
| `nvme-heartbeat.service` | `tools/nvme-heartbeat.py`, `tools/nvme-heartbeat.service.in`, on both boards | The Orin's NVMe sometimes loses a completion interrupt, and the read then hangs for the 30 s timeout. Two threads per CPU each read 4 KiB from `DATA_MOUNT/heartbeat.bin` every 100 ms. The next completion on a queue also collects the lost one, so a stall heals within about a period. It logs one line a minute. Since it runs, the benches show 0 NVMe timeouts. |
| `nvme-irq-pin.service` | on both boards; **not in this repository** (`/usr/local/bin/nvme-irq-pin.sh`) | A oneshot unit, enabled, run at boot. It pins the NVMe queue interrupt threads to cores 1-5. It shows as `inactive` after it has run, which is normal. Leave it alone. |
| `memwatch.py` | `tools/`, copied to `DATA_MOUNT` | Kills a llama.cpp tool when memory runs low. Used by `requant.sh`; q4o does not need it. |

Leave power settings and `nvpmodel` as they are: everything here was measured at MAXN_SUPER.

## Logs

```
ssh SSH_USER@HEAD_HOST journalctl -fu q4o          # head: one line per request
ssh SSH_USER@WORKER_HOST journalctl -fu q4o-worker   # worker: start, stop, errors
```

A request line on the head, from 2026-12-18:

```
chatcmpl-28d302824c739dcc: 28 prompt tokens, 0 from a kept state, 1.04 s (26.9 tok/s) | 206 out, 56 thinking, 5.18 s (39.80 tok/s) | stop | lowest MemAvailable 494 MiB
```

That is the request id, then the prompt (tokens, how many came from a kept state, the time, and the speed of the part that was read). Then
the answer: tokens out, of which thinking, its time and speed. Then the finish reason (`stop`, `length`, `tool_calls`, `gone` when the client
left, or `FAILED: why`), and the lowest free memory since the start. Other lines begin with `q4o:` and name a problem, for example a
kept state that could not be written. Such a problem only makes the next request slower.

## Reading `/metrics`

```
curl -s http://HEAD_HOST:8080/metrics | grep -v '^#'
```

The series are listed in [features.md](features.md#metrics-get-metrics). Useful sums:

- decode speed over all requests: `output_tokens_total / output_seconds_total`
- share of prompt tokens served from kept states: `prompt_tokens_cached_total / prompt_tokens_total`
- the head's expert cache hit rate: `1 - experts_missed_total / experts_used_total` (the worker's: the `worker_` series)
- memory headroom: `mem_available_lowest_bytes`, which must stay well above 300 MiB (it was about 490 MiB on the head on 2026-12-18)

All counters start at 0 when the process starts. The `worker_*` series are fetched when a request begins, so they read 0 until the first
request.

## Known faults and their fixes

| symptom | cause | fix |
|---|---|---|
| Reads stall for 30 s; `nvme ... timeout` in `dmesg` | The Orin loses NVMe completion interrupts | `nvme-heartbeat.service` (required by both units). Since then: 0 timeouts in every bench. |
| The board freezes and needs a power cycle | Out of memory; there is no swap | The memory watchdog (exit 75 below 300 MiB) in every program; `--free 600`. |
| `the other board does not have its part` in the head's log, and a prompt read again | The boards dropped kept states on their own, and the worker's half is larger | Fixed: the head decides and tells the worker (`M_DROP`); the worker's own limit is twice the head's. |
| The head stays down after the worker was late at boot | The head gave up on the worker; the old unit had a start limit | Fixed: the head tries for 5 minutes, and `Restart=always` with no start limit. |
| `/health` returns 503 | The last generation failed (a read, or a NaN) | Read the journal. The next generation that succeeds clears it. |
| Over-current events on the head | `/sys/class/hwmon/*/oc3_event_cnt` counts about 95 a second during decode, about 770 per bench run | No throttling shows in the GPU times (the head within 0.6% of the worker). Watched by `bench.sh`, otherwise left alone. |
| A freshly copied model file reads slowly | Files written by a slow network copy read about 1.9 times slower than freshly written ones | Rewrite the file on the board with `dd ... iflag=direct oflag=direct` (`docs/runs/2026-12-16-rewrite`). |
| `GUARD_FAIL` from `guard.sh` | A library the runs load has changed | Stop everything and report. Do not drop caches. |
| `engine-run: board not READY` | `DATA_MOUNT/READY` is missing | The drive is not mounted, or not set up. |

## Adding or rebuilding a pack

`q4o convert` makes everything from the GGUF: [convert.md](convert.md). This is the same by hand.

Packs are built on a board, because the GGUF lives there. Every step goes through `engine-run.sh`, which takes the lock, copies the engine,
builds and runs as root:

```
# the whole model, from unsloth's UD-IQ3_XXS GGUF
tools/engine-run.sh head pack -- build/q4o-pack MODEL_DIR/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf Q4O_DATA/qwen4.q4o
tools/engine-run.sh head pack -- build/q4o-pack --verify Q4O_DATA/qwen4.q4o

# the worker's part (layers 0-22) and the MTP layer
build/q4o-pack --layers 0-22 MODEL.gguf low22.q4o
build/q4o-pack --mtp MODEL.gguf mtp.q4o   # what q4o convert makes: output matrix in Q6_K, 0.65 GB, not yet run in the service
# the one the service runs: output matrix in Q4_K, 0.60 GB; first pack/requant.sh q4_k, as below
build/q4o-pack --mtp --plan plans/P4.json --requant Q4O_DATA/requant/q4_k.gguf MODEL.gguf mtp.q4o

# new dense weights from a plan: requantize, then pack the plan and measure its KLD
tools/engine-run.sh head pack -- pack/requant.sh q4_k
tools/engine-run.sh head "engine pack" -- run/plans.sh P4=plans/P4.json
```

`--mtp` reads block 40, the MTP layer, from the GGUF it is given; its experts must be Q4_K. For weights from full precision, `pack/bf16_dense.py` first fetches the BF16 dense tensors by HTTP
range, and `requant.sh` runs with `D=` pointing at them. A `.dense` file must hold the dense tensors of the layers it is used with: `q4o_open` checks that. Copy a finished pack or dense file to the worker if the worker needs it, then `install-q4o.sh dense NAME`, or add a case to the script.
Run `run/check.sh` (with `P=PACK,DENSE`) and the smoke test before making it the default. A new default also needs the agent eval
([quality.md](quality.md)).

## Measuring

Benches reboot the boards and hold both locks. The commands and their conditions are in [performance.md](performance.md#how-to-measure).
