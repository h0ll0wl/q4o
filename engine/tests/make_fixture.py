"""make_fixture.py OUT_DIR: small test inputs, made with the fork's gguf-py (LLAMA_CPP, default ~/src/llama.cpp-upstream).

tiny-0000{1,2}-of-00002.gguf  2 layers with the real tensor names, 4 experts, widths of 256; the PLE table alone in
                              shard 2, like the real file
truncated.gguf                the first 100 bytes of shard 1
requant.gguf                  three of the dense tensors in another type
quant.bin                     per type: u32 type, n_values, n_bytes | bytes | gguf-py's dequantized f32 values
"""
import os, pathlib, struct, sys
import numpy as np

sys.path.insert(0, os.environ.get("LLAMA_CPP", os.path.expanduser("~/src/llama.cpp-upstream")) + "/gguf-py")
import gguf
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType as T

out = pathlib.Path(sys.argv[1])
rng = np.random.default_rng(1)
HALF = np.frombuffer(np.float16(0.01).tobytes(), dtype=np.uint8)
HALF_AT = {T.IQ3_XXS: [0], T.IQ3_S: [0], T.IQ4_XS: [0], T.Q3_K: [108], T.Q4_K: [0, 2], T.Q6_K: [208], T.Q8_0: [0], T.IQ4_NL: [0]}


def blocks(t, n_values):
    """n_values values of type t as uint8 [blocks, type_size]: random bytes, scale fields 0.01; normal values for floats."""
    if t in (T.F32, T.F16, T.BF16):
        f = rng.standard_normal(n_values).astype(np.float32)
        if t == T.F16:
            f = f.astype(np.float16)
        elif t == T.BF16:
            f = (f.view(np.uint32) >> 16).astype(np.uint16)
        return np.frombuffer(f.tobytes(), dtype=np.uint8).reshape(n_values, -1).copy()
    blck, size = GGML_QUANT_SIZES[t]
    b = rng.integers(0, 256, (n_values // blck, size), dtype=np.uint8)
    for at in HALF_AT[t]:
        b[:, at:at + 2] = HALF
    return b


with open(out / "quant.bin", "wb") as f:
    for t in (T.IQ3_XXS, T.IQ3_S, T.IQ4_XS, T.Q3_K, T.Q4_K, T.Q6_K, T.Q8_0, T.IQ4_NL, T.BF16, T.F16, T.F32):
        n = 64 * max(GGML_QUANT_SIZES[t][0], 4)
        raw = blocks(t, n).reshape(1, -1).copy()
        val = gguf.quants.dequantize(raw, t).astype(np.float32).ravel()
        assert val.size == n and np.isfinite(val).all()
        f.write(struct.pack("<3I", int(t), n, raw.size) + raw.tobytes() + val.tobytes())

N, N_EXP, VOCAB, PLE_ROWS = 256, 4, 64, 100
A = "qwen4exp"


def add(name, ne, t):
    shape = list(reversed(ne))  # numpy order
    blck, size = GGML_QUANT_SIZES[t]
    raw = blocks(t, int(np.prod(ne))).reshape(shape[:-1] + [shape[-1] // blck * size])
    w.add_tensor(name, raw, raw_dtype=t)


def add_all(w):
    add("token_embd.weight", [2048, VOCAB], T.IQ4_NL)  # the real width: the reader knows no other
    add("output_hc_norm.weight", [N], T.F32)
    add("output_hc_down.weight", [N, N], T.Q8_0)
    add("output_hc_up.weight", [N, N], T.Q8_0)
    add("output.weight", [N, VOCAB], T.Q6_K)
    for il, (tg, td) in enumerate([(T.IQ3_XXS, T.IQ3_S), (T.IQ4_XS, T.Q4_K)]):
        p = f"blk.{il}."
        for e, t in (("gate", tg), ("down", td), ("up", tg)):
            add(f"{p}ffn_{e}_exps.weight", [N, N, N_EXP], t)
        for e in ("gate", "up", "down"):
            add(f"{p}ffn_{e}_shexp.weight", [N, N], T.Q8_0)
        add(p + "ffn_gate_inp.weight", [N, N_EXP], T.F32)
        add(p + "ffn_gate_inp_shexp.weight", [N], T.F32)
        for b in ("attn", "ffn"):
            add(f"{p}hc_{b}_norm.weight", [N], T.F32)
            add(f"{p}hc_{b}_down_inject.weight", [N, N + 4], T.Q8_0)
            add(f"{p}hc_{b}_up.weight", [N, N], T.Q8_0)
    p = "blk.0."  # Gated DeltaNet
    add(p + "attn_qkv_gate.weight", [N, 6 * N], T.Q6_K)
    add(p + "ssm_out.weight", [N, N], T.Q8_0)
    add(p + "ssm_beta_alpha.weight", [N, 64], T.Q8_0)
    add(p + "ssm_conv1d.weight", [4, N], T.F32)
    add(p + "ssm_a", [32], T.F32)
    add(p + "ssm_dt.bias", [32], T.F32)
    add(p + "ssm_norm.weight", [128], T.F32)
    p = "blk.1."  # full attention, plus PLE
    add(p + "attn_q.weight", [N, 2 * N], T.Q8_0)
    for t in ("attn_k", "attn_v", "attn_output"):
        add(f"{p}{t}.weight", [N, N], T.Q8_0)
    for t in ("q", "k"):
        add(f"{p}attn_{t}_norm.weight", [N], T.F32)
        add(f"{p}indexer.{t}_proj.weight", [N, 128], T.BF16)
        add(f"{p}indexer.{t}_norm.weight", [128], T.F32)
    for t in ("key", "value"):
        add(f"{p}ple_{t}.weight", [N, N], T.BF16)
    add(p + "ple_conv1d.weight", [4, N], T.F16)
    for t in ("conv", "key", "query"):
        add(f"{p}ple_norm_{t}.weight", [N], T.F32)
    add("per_layer_token_embd.weight", [128, PLE_ROWS], T.IQ4_NL)  # must stay last: alone in shard 2


class Counter:  # the writer splits by tensor count, so count first
    n = 0

    def add_tensor(self, *a, **k):
        self.n += 1


w = Counter()
add_all(w)
w = gguf.GGUFWriter(out / "tiny.gguf", A, split_max_tensors=w.n - 1)
w.add_uint32(f"{A}.block_count", 2)
w.add_uint32(f"{A}.embedding_length", N)
w.add_uint32(f"{A}.expert_count", N_EXP)
w.add_float32(f"{A}.attention.layer_norm_rms_epsilon", 1e-6)
w.add_uint32(f"{A}.ple.eos_token_id", 7)
w.add_ple_layer_multipliers([2**40 + 1, 3, 5])
w.add_ple_head_offsets([i * 6 for i in range(16)])
w.add_ple_head_vocab_sizes([6] * 16)
w.add_array("tokenizer.ggml.tokens", [f"tok{i}" for i in range(VOCAB)])
add_all(w)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
(out / "truncated.gguf").write_bytes((out / "tiny-00001-of-00002.gguf").read_bytes()[:100])

w = gguf.GGUFWriter(out / "requant.gguf", A)  # what llama-quantize makes of requant.py's file
add("output.weight", [N, VOCAB], T.Q4_K)
add("blk.0.ssm_out.weight", [N, N], T.Q4_K)
add("blk.1.attn_output.weight", [N, N], T.Q4_K)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()

# PLE rows, written apart from common/ple_hash.h: pad with EOS, then replace everything up to the last EOS before the current token
EOS, MULT, SIZES = 248044, [23703573157769, 20109073645365, 8052911324071], [10000019 + 2 * i for i in range(16)]
OFFS = [sum(SIZES[:i]) for i in range(16)]
with open(out / "ple_rows.txt", "w") as f:
    print(EOS, *MULT, *SIZES, *OFFS, file=f)
    E = EOS
    for h in ([5], [5, 6], [5, 6, 7], [1, 2, 3, 4], [5, 6, E], [5, E, 7], [E, 6, 7], [5, E, E], [E, E, 7], [E]):
        win = ([E, E] + h)[-3:]
        past = win[:2]
        for i in (1, 0):
            if past[i] == E:
                past[: i + 1] = [E] * (i + 1)
                break
        ids = []
        for n in (2, 3):
            x = 0
            for back, t in enumerate(reversed((past + win[2:])[-n:])):
                x ^= t * MULT[back] % 2**64
            ids += [x % SIZES[(n - 2) * 8 + g] + OFFS[(n - 2) * 8 + g] for g in range(8)]
        print(len(h), *h, *ids, file=f)
