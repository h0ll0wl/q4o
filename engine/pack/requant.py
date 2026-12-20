"""requant.py MODEL-00001-of-N.gguf OUT.gguf: only the tensors a plan can change (PLAN_GROUPS in pack.cpp), so that llama-quantize
reads and writes 2 GB instead of 28. Needs llama.cpp/gguf-py on PYTHONPATH."""
import re, sys
import gguf

GROUPS = r"output\.weight|blk\.\d+\.(attn_qkv_gate|ssm_out|attn_output|attn_q|hc_(attn|ffn)_(up|down_inject)|ffn_(gate|up|down)_shexp)\.weight"
r = gguf.GGUFReader(sys.argv[1])
w = gguf.GGUFWriter(sys.argv[2], r.fields["general.architecture"].contents())
for f in r.fields.values():
    if f.name.startswith(("GGUF.", "tokenizer.", "split.")) or f.name == "general.architecture":
        continue
    w.add_key_value(f.name, f.contents(), f.types[0], sub_type=f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None)
# block 40 is the MTP layer, which the engine does not have
keep = [t for t in r.tensors if re.fullmatch(GROUPS, t.name) and not t.name.startswith("blk.40.")]
for t in keep:
    w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_ti_data_to_file()
for t in keep:
    w.write_tensor_data(t.data)
w.close()
print(f"{len(keep)} tensors, {sum(t.n_bytes for t in keep) / 1e6:.0f} MB")
