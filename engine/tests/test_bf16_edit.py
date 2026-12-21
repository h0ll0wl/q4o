"""bf16_edit.py on a made-up model: takes over the edited tensors, reports them, leaves the rest alone, refuses another shape."""
import json, os, struct, subprocess, sys, tempfile
here = os.path.dirname(os.path.abspath(__file__))
names = ["blk.0.ssm_out.weight", "output.weight", "blk.1.attn_output.weight", "blk.1.ffn_down_shexp.weight"]
row = lambda cols: struct.pack("<8H", *cols)               # 8 x 4 BF16: 2 groups of 2 value heads, each 2 wide
grouped, as_gguf = row([0, 1, 2, 3, 4, 5, 6, 7]) * 4, row([0, 1, 4, 5, 2, 3, 6, 7]) * 4
ours = [as_gguf] + [bytes([i + 1]) * 64 for i in range(3)]
s = lambda x: struct.pack("<Q", len(x)) + x.encode()
kv = {"a.ssm.inner_size": 8, "a.ssm.state_size": 2, "a.ssm.group_count": 2}
with tempfile.TemporaryDirectory() as d:
    head = b"GGUF" + struct.pack("<IQQ", 3, 4, len(kv)) + b"".join(s(k) + struct.pack("<II", 4, v) for k, v in kv.items())
    head += b"".join(s(n) + struct.pack("<IQQIQ", 2, 8, 4, 30, 64 * i) for i, n in enumerate(names))
    head += bytes(-len(head) % 32)
    with open(f"{d}/in.gguf", "wb") as f:
        f.write(head + b"".join(ours))
        f.truncate(5 << 20)                                # Header reads 4 MiB at a time
    def release(shape):
        theirs = {"linear_attn.out_proj": (0, grouped), "self_attn.o_proj": (1, b"\x77" * 64), "mlp.shared_expert.down_proj": (1, ours[3])}
        infos = {f"model.language_model.layers.{l}.{n}.weight": {"dtype": "BF16", "shape": shape, "data_offsets": [64 * i, 64 * i + 64]} for i, (n, (l, _)) in enumerate(theirs.items())}
        j = json.dumps(infos).encode()
        with open(f"{d}/m.safetensors", "wb") as f: f.write(struct.pack("<Q", len(j)) + j + b"".join(t for _, t in theirs.values()))
        with open(f"{d}/model.safetensors.index.json", "w") as f: json.dump({"weight_map": dict.fromkeys(infos, "m.safetensors")}, f)
    run = lambda out: subprocess.run([sys.executable, "-B", f"{here}/../pack/bf16_edit.py", d, f"{d}/in.gguf", f"{d}/{out}"], capture_output=True, text=True)
    release([4, 8]); r = run("out.gguf")
    assert r.returncode == 0 and r.stdout == "3 tensors compared, 2 equal\nedited: attn_output, 1 layers: 1\n", (r.stdout, r.stderr)
    a, b = (open(f"{d}/{n}", "rb").read() for n in ("in.gguf", "out.gguf"))
    at = len(head) + 2 * 64
    assert b == a[:at] + b"\x77" * 64 + a[at + 64:]
    release([8, 4]); r = run("bad.gguf")
    assert r.returncode and "blk.0.ssm_out.weight" in r.stderr and not os.path.exists(f"{d}/bad.gguf"), r.stderr
print("test_bf16_edit OK")
