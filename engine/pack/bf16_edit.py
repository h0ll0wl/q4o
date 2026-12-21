"""bf16_edit.py RELEASE IN.gguf OUT.gguf: the full-precision dense tensors (bf16_dense.py) of an edited model whose own release has only
safetensors. RELEASE is its address, https://huggingface.co/OWNER/MODEL/resolve/REVISION, or a directory. OUT is IN with what writes to the
residual streams taken from RELEASE: attention outputs and the shared expert's down, in every layer. It prints which of them differ from IN:
compare that with what the release says it edited. An edit of other dense tensors is NOT seen."""
import json, os, re, shutil, struct, sys, urllib.request
import numpy as np
from bf16_dense import Header, get

BF16 = 30
NAMES = {"ssm_out": "linear_attn.out_proj", "attn_output": "self_attn.o_proj", "ffn_down_shexp": "mlp.shared_expert.down_proj"}

def tiled(data, rows, kv):
    """ssm_out's columns as llama.cpp's converter orders them (_reorder_v_heads): the release has the value heads of a group side by side,
    the GGUF has the first one of every group, then the second ones."""
    inner, state, groups = (next(v for k, (_, v) in kv.items() if k.endswith(".ssm." + x)) for x in ("inner_size", "state_size", "group_count"))
    return np.frombuffer(data, "<u2").reshape(rows, groups, inner // state // groups, state).transpose(0, 2, 1, 3).tobytes()

def main(release, src, out):
    index = release + "/model.safetensors.index.json"
    with (urllib.request.urlopen(index, timeout=300) if index.startswith("http") else open(index, "rb")) as f:
        shard_of = json.load(f)["weight_map"]
    shards, same, edited = {}, 0, {}
    h = Header(src)
    shutil.copyfile(src, out + ".tmp")
    with open(out + ".tmp", "r+b") as f:
        for name, dims, typ, off in h.tensors:
            m = re.fullmatch(r"blk\.(\d+)\.(\w+)\.weight", name)
            if not m or m[2] not in NAMES: continue
            theirs = f"model.language_model.layers.{m[1]}.{NAMES[m[2]]}.weight"
            url = f"{release}/{shard_of[theirs]}"
            if url not in shards:
                n, = struct.unpack("<Q", get(url, 0, 8))
                shards[url] = (8 + n, json.loads(get(url, 8, n)))
            base, infos = shards[url]
            t = infos[theirs]; start, end = t["data_offsets"]
            if typ != BF16 or t["dtype"] != "BF16" or tuple(t["shape"]) != tuple(reversed(dims)) or end - start != 2 * dims[0] * dims[1]:
                sys.exit(f"bf16_edit: {name} is {dims} of type {typ}, {theirs} is {t}")
            new = get(url, base + start, end - start)
            if m[2] == "ssm_out": new = tiled(new, dims[1], h.kv)
            f.seek(h.data + off)
            if f.read(len(new)) == new: same += 1; continue
            f.seek(h.data + off); f.write(new)
            edited.setdefault(m[2], []).append(int(m[1]))
        f.flush(); os.fsync(f.fileno())
    if not same and not edited: sys.exit("bf16_edit: nothing to compare in " + src)
    os.rename(out + ".tmp", out)
    print(f"{same + sum(map(len, edited.values()))} tensors compared, {same} equal")
    for k, v in sorted(edited.items()): print(f"edited: {k}, {len(v)} layers: {' '.join(map(str, sorted(v)))}")

if __name__ == "__main__":
    if len(sys.argv) != 4: sys.exit(__doc__)
    main(sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3])
