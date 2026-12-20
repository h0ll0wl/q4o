#!/bin/bash
# requant.sh TYPE...   (on the board, as root, in the engine directory) Q4O_DATA/requant/TYPE.gguf: every tensor a plan can change,
# in that type, for q4o-pack --requant. The quantizer is llama.cpp's, linked to the libraries that are there; the imatrix is unsloth's:
#   https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF  imatrix_unsloth.gguf_file
# D=DIR: another place, whose dense.gguf is made already (pack/bf16_dense.py: from the full-precision weights); imatrix and quantizer from requant/.
# MODEL=FILE: another GGUF. LLAMA_CPP_DIR in q4o.env: a built llama.cpp.
set -euo pipefail
. "$(dirname "$0")/../site.sh"
L=$LLAMA_CPP_DIR; D=${D:-$Q4O_DATA/requant}; M=${MODEL:-$MODEL_DIR/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
mkdir -p $D
for f in imatrix.gguf llama-quantize; do [ -e $D/$f ] || [ ! -e $Q4O_DATA/requant/$f ] || ln -s $Q4O_DATA/requant/$f $D/$f; done
[ -e $D/imatrix.gguf ] || { echo "requant: no $D/imatrix.gguf" >&2; exit 1; }
[ -f $DATA_MOUNT/memwatch.py ] || { echo "requant: no $DATA_MOUNT/memwatch.py, and without it running out of memory freezes the board: install-q4o.sh prepare puts it there" >&2; exit 1; }
[ -x $D/llama-quantize ] || g++ -O2 -std=c++17 -I$L/include -I$L/common -I$L/ggml/include -I$L/vendor -I$L/tools/quantize $L/tools/quantize/{main,quantize}.cpp \
  -o $D/llama-quantize -L$L/build/bin -lllama-common -lllama -lggml -lggml-cpu -lggml-base -Wl,-rpath,$L/build/bin -pthread
[ -s $D/dense.gguf ] || { PYTHONPATH=$L/gguf-py python3 pack/requant.py $M $D/dense.tmp && mv $D/dense.tmp $D/dense.gguf; }
for t in "$@"; do
  echo "weight=$t" > $D/types.txt
  nice $D/llama-quantize --allow-requantize --imatrix $D/imatrix.gguf --tensor-type-file $D/types.txt $D/dense.gguf $D/$t.tmp q8_0 6 > $D/$t.log 2>&1 & p=$!
  python3 -I $DATA_MOUNT/memwatch.py 150 pid:$p > $D/memwatch.log 2>&1 & w=$!
  wait $p || { echo "$t FAILED"; tail -5 $D/$t.log; exit 1; }
  wait $w || true
  mv $D/$t.tmp $D/$t.gguf; echo "$t: $(stat -c %s $D/$t.gguf) bytes, $(grep -c 'did not find imatrix' $D/$t.log || true) without imatrix data; $(grep lowest $D/memwatch.log || true)"
done
