#!/bin/bash
# plans.sh NAME=PLAN.json|NAME={JSON}...   (on the board, as root, in the engine directory) makes Q4O_DATA/NAME.dense for each plan
# and prints its size and its KLD through the batch path, next to that of the pack as it is. REQ=DIR: the requantized tensors from there. MODEL=FILE: another GGUF
set -uo pipefail
. "$(dirname "$0")/../site.sh"
D=$Q4O_DATA; M=${MODEL:-$MODEL_DIR/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}; K=$D/oracle/kld-base-dense.bin; REQ=${REQ:-$D/requant}
kld() { build/q4o-check $1 kld-prefill $K 2>&1 | grep -E "^chunk 4|FAILED|^q4o-check" | sed "s/^/$2: /"; }
[ -n "${NO_BASE:-}" ] || kld $D/qwen4.q4o "as it is"
for a in "$@"; do
  n=${a%%=*}; p=${a#*=}; [ "${p:0:1}" != "{" ] || { echo "$p" > $D/$n.json; p=$D/$n.json; }
  build/q4o-pack --plan $p $(for f in $REQ/{q4_k,iq4_xs,iq3_s,iq3_xxs,q3_k}.gguf; do [ -e $f ] && printf -- '--requant %s ' $f; done) --dense-only $M $D/$n.dense || exit 1
  echo "$n: $(stat -c %s $D/$n.dense) bytes"; kld $D/qwen4.q4o,$D/$n.dense $n
done
