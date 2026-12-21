"""bf16_dense.py URL... OUT.gguf [--list]: the tensors a plan can change (requant.py's GROUPS), fetched by HTTP range from the shards of a
GGUF, without the rest of the model. Writes OUT.gguf with the first shard's metadata, as requant.py does. Needs llama.cpp/gguf-py on PYTHONPATH."""
import re, struct, sys, urllib.request
import numpy as np

GROUPS = r"output\.weight|blk\.\d+\.(attn_qkv_gate|ssm_out|attn_output|attn_q|hc_(attn|ffn)_(up|down_inject)|ffn_(gate|up|down)_shexp)\.weight"
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}  # u8 i8 u16 i16 u32 i32 f32 bool u64 i64 f64

def get(url, start, n):  # or of a local file
    if not url.startswith("http"):
        with open(url, "rb") as f:
            f.seek(start); return f.read(n)
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + n - 1}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        data = r.read()
    assert len(data) == n, (url, start, n, len(data))
    return data

class Header:
    """The header of one shard, read in pieces: key-value pairs and tensor infos."""
    def __init__(self, url):
        self.url, self.buf, self.pos = url, b"", 0
        assert self.take(4) == b"GGUF"
        self.version, = self.u("<I"); n_t, = self.u("<Q"); n_kv, = self.u("<Q")
        self.kv = {}
        for _ in range(n_kv):
            k = self.str(); t, = self.u("<I"); self.kv[k] = (t, self.value(t))
        self.tensors = []
        for _ in range(n_t):
            name = self.str(); nd, = self.u("<I"); dims = self.u("<" + "Q" * nd); typ, = self.u("<I"); off, = self.u("<Q")
            self.tensors.append((name, dims, typ, off))
        align = self.kv.get("general.alignment", (4, 32))[1]
        self.data = (self.pos + align - 1) // align * align
    def take(self, n):
        while self.pos + n > len(self.buf):
            self.buf += get(self.url, len(self.buf), 1 << 22)
        b = self.buf[self.pos:self.pos + n]; self.pos += n; return b
    def u(self, f): return struct.unpack(f, self.take(struct.calcsize(f)))
    def str(self): n, = self.u("<Q"); return self.take(n).decode()
    def value(self, t):
        if t == 8: return self.str()
        if t == 9:
            et, = self.u("<I"); n, = self.u("<Q")
            return (et, [self.value(et) for _ in range(n)])
        return struct.unpack("<" + "BbHhIif?" [t] if t < 8 else "<" + {10: "Q", 11: "q", 12: "d"}[t], self.take(SIZES[t]))[0]

def nbytes(dims, typ):
    import gguf
    bs, ts = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(typ)]
    return int(np.prod(dims)) // bs * ts

if __name__ == "__main__":
    import gguf
    urls = [a for a in sys.argv[1:] if a.startswith("http")]
    out = next((a for a in sys.argv[1:] if a.endswith(".gguf") and not a.startswith("http")), None)
    hs = [Header(u) for u in urls]
    keep = [(h, t) for h in hs for t in h.tensors if re.fullmatch(GROUPS, t[0]) and not t[0].startswith("blk.40.")]
    total = sum(nbytes(t[1], t[2]) for _, t in keep)
    print(f"{len(keep)} tensors, {total / 1e9:.2f} GB, types {sorted({gguf.GGMLQuantizationType(t[2]).name for _, t in keep})}")
    if "--list" in sys.argv or not out: sys.exit(0)
    h0 = hs[0]
    w = gguf.GGUFWriter(out, h0.kv["general.architecture"][1])
    for k, (t, v) in h0.kv.items():
        if k.startswith(("GGUF.", "tokenizer.", "split.")) or k == "general.architecture": continue
        if t == 9: w.add_key_value(k, v[1], t, sub_type=v[0])
        else: w.add_key_value(k, v, t)
    for h, (name, dims, typ, off) in keep:
        bs, ts = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(typ)]
        shape = tuple(reversed(dims[1:])) + (dims[0] // bs * ts,)  # in bytes, as uint8 wants it
        w.add_tensor_info(name, shape, np.uint8, nbytes(dims, typ), gguf.GGMLQuantizationType(typ))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
    for i, (h, (name, dims, typ, off)) in enumerate(keep):
        n = nbytes(dims, typ)
        data = np.empty(n, np.uint8)  # one copy in memory: output.weight is the largest, ~1 GB
        for s in range(0, n, 64 << 20): data[s:s + min(64 << 20, n - s)] = np.frombuffer(get(h.url, h.data + off + s, min(64 << 20, n - s)), np.uint8)
        w.write_tensor_data(data)
        print(f"{i + 1}/{len(keep)} {name}", flush=True)
    w.close()
