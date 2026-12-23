# From the original model to a running server

What to download, how to turn it into q4o's files, and how to check them. Names in capitals are settings of the site file, `q4o.env`
([operations.md](operations.md)). How a pack is laid out inside is in [architecture.md](architecture.md#the-pack-file).

```mermaid
flowchart LR
    gguf["UD-IQ3_XXS GGUF, 2 files, 28.7 GB"] --> conv["q4o convert"]
    conv --> full["qwen4.q4o, the whole model"]
    conv -->|"--layers-split 22"| low["low22.q4o, layers 0-22"]
    conv -->|"--layers-split 22"| mtp["mtp.q4o, guesses tokens"]
    bf16["BF16 dense tensors, 4.5 GB"] -.-> req["requant.sh: llama.cpp and an imatrix"]
    req -.->|"--dense P4F=plans/P4.json"| dense["P4F.dense, 4-bit dense weights"]
    full --> head["head board, or the only one"]
    low --> worker[worker board]
    mtp --> worker
    dense -.-> head
    dense -.-> worker
```

Dotted: optional, and needs things q4o does not ship. **The default conversion needs only the GGUF.**

## The model

q4o runs one model in one quantization: Qwen4-35B-A3B as `UD-IQ3_XXS` from
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). The kernels are written for its types, and
`q4o-pack` refuses another one. Both files are needed, in the same directory:

| file, in `UD-IQ3_XXS/` | bytes | sha256 |
|---|---|---|
| `Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` | 17214963808 | `baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30` |
| `Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf` | 11520258240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

The MTP layer is inside them. These are the sums of the files our packs were made from, and what the site listed on 2026-12-19.

## What it makes

| file | size | who needs it |
|---|---|---|
| `qwen4.q4o` | 28.2 GB | the head; with one board, all there is |
| `low22.q4o` | 20.3 GB | the worker: layers 0-22, of which it runs 0-20 |
| `mtp.q4o` | 0.65 GB | the worker, to guess the next token. [Not the same file as our service's](#the-mtp-file-our-service-runs) |
| `P4F.dense` | 1.4 GB | both boards, if you make it |

Converting on the head needs room for the GGUF and the packs together: 57 GB for one board, 78 GB for two. How long it takes was never
written down; it reads and writes each file once and reads it again to verify, so the drive sets the time, and each file's is printed.

## One board

On the machine that drives the board (it may be the board itself, over ssh), in the repository. You need: an Orin Nano 8 GB with JetPack 7.2.2
(what q4o was built and measured with), an NVMe drive, ssh with a key, and `sudo` without a password.

```
cp q4o.env.example q4o.env        # fill in HEAD_HOST, SSH_USER and the directories; leave WORKER_HOST empty
. ./q4o.env
tools/install-q4o.sh prepare head # the NVMe heartbeat, the memory guard, READY

# the model, on the board
ssh $SSH_USER@$HEAD_HOST "sudo mkdir -p $MODEL_DIR && sudo chown $SSH_USER $MODEL_DIR && cd $MODEL_DIR && \
  for i in 1 2; do curl -fL -C - --retry 20 -O https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-0000\$i-of-00002.gguf; done; sha256sum *.gguf"

M=$MODEL_DIR/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
tools/engine-run.sh head pack -- pack/convert.sh $M $Q4O_DATA
tools/install-q4o.sh one orig     # build, install, start, wait for /health
tools/q4o-smoke.sh
```

`pack/convert.sh` is what `q4o convert` runs; by its own name it needs only `q4o-pack`, which builds without CUDA. `orig` means the weights as
they are in the GGUF: without it the installer expects `P4F.dense`.

## Two boards

Fill in `WORKER_HOST` too, then:

```
tools/install-q4o.sh prepare head && tools/install-q4o.sh prepare worker
tools/engine-run.sh head pack -- pack/convert.sh $M $Q4O_DATA --layers-split 22
for f in low22.q4o mtp.q4o; do scp -3 $SSH_USER@$HEAD_HOST:$Q4O_DATA/$f $SSH_USER@$WORKER_HOST:$Q4O_DATA/$f; done
tools/install-q4o.sh two orig
```

A file that came over a slow network reads about 1.9 times slower than one written at full speed. Rewrite it on the worker, then check it:

```
ssh $SSH_USER@$WORKER_HOST "cd $Q4O_DATA && dd if=low22.q4o of=new.q4o bs=64M iflag=direct oflag=direct && mv new.q4o low22.q4o"
```

## All options

`q4o convert MODEL.gguf OUT_DIR [options]`. It never overwrites: if a file is there already, it stops before doing anything.

| option | what it does |
|---|---|
| `--layers-split N` | Two boards: also `lowN.q4o` (layers 0-N) and `mtp.q4o`. `install-q4o.sh` expects 22; with another N, write the worker's `/etc/default/q4o` yourself. |
| `--mtp MTP.gguf` | Take block 40 from another GGUF. Its experts must be Q4_K. |
| `--dense orig` | The default: the dense weights as they are in the GGUF. |
| `--dense [NAME=]PLAN.json` | Also `NAME.dense`, in the plan's types. See below. |
| `--imatrix FILE`, `--bf16 DENSE.gguf`, `--requant DIR` | Where the parts for `--dense` come from. |

## Smaller dense weights (P4F)

Optional. The dense weights at 4 bits leave room for more cached experts: 35.1 against 28.6 tok/s on two boards at 130000 tokens and temperature
0.3, at a small cost in fidelity ([quality.md](quality.md#the-weights)). It needs three things that are **not part of q4o**:

1. **llama.cpp, built on the board** with shared libraries, in `LLAMA_CPP_DIR`, with its source: `requant.sh` links llama.cpp's quantizer against
   them. Ours was at commit 8ea3a8cca. Its `gguf-py` needs numpy.
2. **An importance matrix**: `imatrix_unsloth.gguf_file` (389 MB), from the same Hugging Face repository.
3. **The dense tensors at full precision**: 361 tensors, 4.5 GB, taken by HTTP range out of the 113 GB of `BF16/`, without downloading the rest.

On the board, in `$Q4O_DATA/engine`, as root (the memory guard asks for it), with the service stopped. The downloads go
beside that folder, because `engine-run.sh` empties it:

```
. ./q4o.env                       # engine-run.sh put it there
M=$MODEL_DIR/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
U=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main
S=$Q4O_DATA/p4f-source; mkdir -p $S
curl -fL -o $S/imatrix.gguf $U/imatrix_unsloth.gguf_file
PYTHONPATH=$LLAMA_CPP_DIR/gguf-py python3 pack/bf16_dense.py $U/BF16/Qwen4-35B-A3B-BF16-0000{1,2,3}-of-00003.gguf $S/bf16.gguf
pack/convert.sh $M $Q4O_DATA/p4f --dense P4F=plans/P4.json --imatrix $S/imatrix.gguf --bf16 $S/bf16.gguf
```

For an edited model whose own full-precision release is safetensors only, `bf16_dense.py` has nothing to read. Start from the original's `bf16.gguf`
and take over what the edit changed, then give `convert.sh` the result as `--bf16`:

```
PYTHONPATH=$LLAMA_CPP_DIR/gguf-py python3 pack/bf16_edit.py https://huggingface.co/OWNER/MODEL/resolve/REVISION $S/bf16.gguf $S/edited.gguf
```

It replaces the attention outputs and the shared expert's `down` (80 tensors) and prints which layers differ. Compare that with what the release says
it edited: edits of other dense tensors are not seen.

That also makes the full pack again, beside it (28 GB more). To make only the dense file, use [`q4o-pack` by hand](operations.md#adding-or-rebuilding-a-pack).
Put `P4F.dense` into `Q4O_DATA` on every board and run `tools/install-q4o.sh one` or `two`.

## Is it right?

- `q4o info FILE` on the board: which layers, which types, how many experts (10240 in the whole model), and every section's checksum.
- The engine against the CPU reference, block by block: `tools/engine-run.sh head engine -- build/q4o check $Q4O_DATA/qwen4.q4o blocks oracle/prompts/long.tok -n 24`.
- `tools/q4o-smoke.sh`: tool calls, streaming, kept states and refusals, through the API.

**What was run, and when.** `qwen4.q4o` and `low22.q4o` of our two boards were made with exactly the `q4o-pack` calls that `q4o convert` makes;
the runs that used them are of 2026-12-17 and 12-18. `mtp.q4o` was not: see below. The command itself runs on a small synthetic model in the
host tests (`engine/tests/test_convert.sh`). On the real model, on 2026-12-20, it made and verified `mtp.q4o`; for the two big packs only its
calls were recorded and compared, so the full conversion has not been run in one go.

### The MTP file our service runs

The two files differ in one tensor of 29, the rows of the output matrix that the MTP layer guesses from:

| | output matrix | size | needs | run in the service |
|---|---|---|---|---|
| from `q4o convert` | Q6_K, as in the GGUF | 0.65 GB | only the GGUF | in the two-board bench, 2026-12-23 |
| on our boards | Q4_K | 0.60 GB | also llama.cpp and an imatrix, for `requant.sh` | yes |

With the file from `q4o convert` the worker holds 52 MB more. Measured in one session (130000 tokens, cold, temperature 0.3): 31.7 against 33.0 and 31.9 tok/s,
83.1% against 83.9% of the guesses right, and 3.6 against 2.8 ms for a guess. The output is the same. `--dense` does
not change `mtp.q4o`. Ours was made on the board, in `$Q4O_DATA/engine`, after `pack/requant.sh q4_k`:

```
build/q4o-pack --mtp --plan plans/P4.json --requant $Q4O_DATA/requant/q4_k.gguf $MODEL_DIR/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf $Q4O_DATA/mtp.q4o
```

Repeated on 2026-12-20, that command gave the installed file byte for byte.
