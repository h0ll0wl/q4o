#!/bin/bash
# convert.sh MODEL.gguf OUT_DIR [options]   (q4o convert) the original model into the files one board or two need, each verified.
# Underneath it is q4o-pack; for dense weights in other types also requant.sh, which needs a board, llama.cpp and an imatrix.
set -euo pipefail
help() { cat <<'H'
usage: q4o convert MODEL.gguf OUT_DIR [options]
Makes q4o's files from unsloth's UD-IQ3_XXS GGUF of Qwen4-35B-A3B (the first shard; the second one beside it) and verifies each.
Without options, for one board: OUT_DIR/qwen4.q4o, with the original weights. That needs nothing but the GGUF.

options:
  --layers-split N          two boards: also lowN.q4o, the layers 0-N for the worker, and mtp.q4o, which guesses tokens.
                            22 is what install-q4o.sh expects: the worker runs 0-20 of them
  --mtp MTP.gguf            take the MTP layer (block 40) from this GGUF (from MODEL.gguf)
  --dense orig              the dense weights as they are in MODEL.gguf (this is the default)
  --dense [NAME=]PLAN.json  also NAME.dense: the dense weights in the plan's types, to use as PACK,NAME.dense (name: the plan's).
                            Not shipped with q4o: a built llama.cpp (LLAMA_CPP_DIR in q4o.env) and an imatrix
  --imatrix FILE            for --dense: the importance matrix (Q4O_DATA/requant/imatrix.gguf)
  --bf16 DENSE.gguf         for --dense: start from these full-precision tensors, 4.5 GB fetched by pack/bf16_dense.py, and not from
                            the rounded ones of MODEL.gguf
  --requant DIR             for --dense: DIR has the tensors already, as TYPE.gguf, made by requant.sh
H
}
die() { echo "q4o convert: $*" >&2; exit 2; }
case "${1:-}" in -h|--help) help; exit 0;; -*|"") die "no model file; --help lists the options";; esac
M=$1 O=${2:-}; case "$O" in -h|--help) help; exit 0;; -*|"") die "no output directory";; esac
shift 2
SPLIT='' MTP=$M DENSE=orig IMATRIX='' BF16='' REQ='' MTP_SET=''
while [ $# -gt 0 ]; do
  case $1 in -h|--help) help; exit 0;; --layers-split|--mtp|--dense|--imatrix|--bf16|--requant) ;; *) die "unknown option $1";; esac
  [ $# -gt 1 ] || die "$1 needs a value"
  case $1 in --layers-split) SPLIT=$2;; --mtp) MTP=$2 MTP_SET=1;; --dense) DENSE=$2;; --imatrix) IMATRIX=$2;; --bf16) BF16=$2;; --requant) REQ=$2;; esac
  shift 2
done
[ -z "$SPLIT" ] || { [[ $SPLIT =~ ^[0-9]+$ ]] && [ "$SPLIT" -le 38 ]; } || die "--layers-split: the worker's last layer, 0 to 38, not $SPLIT"
[ -z "$MTP_SET" ] || [ -n "$SPLIT" ] || die "--mtp is for two boards: --layers-split is needed"
[ "$DENSE" != orig ] || [ -z "$IMATRIX$BF16$REQ" ] || die "--imatrix, --bf16 and --requant are for --dense PLAN.json"
E=$(cd "$(dirname "$0")/.." && pwd); PACK=${Q4O_PACKER:-$E/build/q4o-pack}
[ -x "$PACK" ] || die "$PACK is not there: make -C $E pack"
for f in "$M" "$MTP" ${IMATRIX:+"$IMATRIX"} ${BF16:+"$BF16"}; do [ -f "$f" ] || die "no file $f"; done
NAME='' PLAN=''
if [ "$DENSE" != orig ]; then
  PLAN=${DENSE#*=}; NAME=${DENSE%%=*}; [ "$NAME" != "$DENSE" ] || { NAME=${PLAN##*/}; NAME=${NAME%.json}; }
  [[ $NAME =~ ^[A-Za-z0-9_-]+$ ]] || die "--dense: not a name for a file: $NAME"
  [ -f "$PLAN" ] || die "--dense: orig or a plan, and there is no file $PLAN"
  TYPES=$(python3 -Ic 'import json, sys; print(*sorted({t.lower() for t in json.load(open(sys.argv[1]))["types"].values()}))' "$PLAN" 2>/dev/null) || die "--dense: $PLAN is not a plan"
  [ -n "$TYPES" ] || die "--dense: $PLAN changes nothing"
fi
mkdir -p "$O"
for f in qwen4.q4o ${SPLIT:+low$SPLIT.q4o mtp.q4o} ${NAME:+$NAME.dense}; do [ ! -e "$O/$f" ] || die "$O/$f is there already: remove it, or use another directory"; done

made=''
make_one() {  # FILE WHAT q4o-pack's arguments...
  local f=$1 what=$2 t0=$SECONDS; shift 2
  echo "== $f: $what"
  "$PACK" "$@" "$O/$f"; "$PACK" --verify "$O/$f"
  made+=$(printf '  %-12s %6.2f GB  %s' "$f" "$(stat -c %s "$O/$f" | awk '{print $1 / 1e9}')" "$what")$'\n'
  echo "== $f: verified, $((SECONDS - t0)) s"
}
# the small one first: a GGUF without the MTP layer shows at once
[ -z "$SPLIT" ] || make_one mtp.q4o "the MTP layer, for the worker" --mtp "$MTP"
make_one qwen4.q4o "the whole model, for the head" "$M"
[ -z "$SPLIT" ] || make_one low$SPLIT.q4o "layers 0-$SPLIT, for the worker" --layers 0-$SPLIT "$M"
if [ -n "$NAME" ]; then
  if [ -z "$REQ" ]; then
    REQ=$(cd "$O" && pwd)/requant-$NAME; mkdir -p "$REQ"
    [ -z "$IMATRIX" ] || ln -sfn "$(realpath "$IMATRIX")" "$REQ/imatrix.gguf"
    [ -z "$BF16" ] || ln -sfn "$(realpath "$BF16")" "$REQ/dense.gguf"
    (cd "$E" && D=$REQ MODEL=$(cd "$OLDPWD" && realpath "$M") pack/requant.sh $TYPES)
  fi
  files=(); for t in $TYPES; do [ -f "$REQ/$t.gguf" ] || { echo "q4o convert: no $REQ/$t.gguf" >&2; exit 1; }; files+=(--requant "$REQ/$t.gguf"); done
  make_one $NAME.dense "dense weights of $PLAN, for every board" --plan "$PLAN" "${files[@]}" --dense-only "$M"
fi
echo; echo "Made in $O:"; printf %s "$made"
echo "The head needs qwen4.q4o${NAME:+ and $NAME.dense}${SPLIT:+; the worker needs low$SPLIT.q4o, mtp.q4o${NAME:+ and $NAME.dense}}. Put them into Q4O_DATA there."
