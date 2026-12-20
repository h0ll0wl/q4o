#!/bin/bash
# test_convert.sh FIXTURE_DIR   pack/convert.sh: a tiny model through the real q4o-pack, and what it asks of q4o-pack for two boards and a plan
# (the tiny model has no MTP layer, and requantizing needs llama.cpp on a board)
set -euo pipefail
cd "$(dirname "$0")/.."; F=$(cd "$1" && pwd); T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
G=$F/tiny-00001-of-00002.gguf
fail() { echo "test_convert: $*" >&2; cat "$T/out" >&2; exit 1; }
pack/convert.sh "$G" "$T/one" > "$T/out" 2>&1 || fail "one board"
[ "$(ls "$T/one")" = qwen4.q4o ] && [ "$(grep -c ' OK$' "$T/out")" = 5 ] && grep -q "The head needs qwen4.q4o\." "$T/out" || fail "one board"
build/q4o-pack "$G" "$T/same.q4o" && cmp "$T/same.q4o" "$T/one/qwen4.q4o" || fail "not what q4o-pack writes"
# a plan, with the requantized tensors there already
echo '{"types": {"output": "Q4_K", "ssmout": "Q4_K"}}' > "$T/T4.json"; mkdir "$T/req"; cp "$F/requant.gguf" "$T/req/q4_k.gguf"
pack/convert.sh "$G" "$T/plan" --dense X1="$T/T4.json" --requant "$T/req" > "$T/out" 2>&1 || fail "a plan"
build/q4o-pack --plan "$T/T4.json" --requant "$F/requant.gguf" --dense-only "$G" "$T/same.dense" && cmp "$T/same.dense" "$T/plan/X1.dense" || fail "not the plan's dense file"
# a model without block 40 stops before the large files
! pack/convert.sh "$G" "$T/two" --layers-split 0 > "$T/out" 2>&1 && grep -q "no block 40" "$T/out" && [ -z "$(ls "$T/two")" ] || fail "no MTP layer"
printf '#!/bin/bash\necho "$@" >> %s\n[ "$1" = --verify ] || echo x > "${@: -1}"\n' "$T/log" > "$T/pack"; chmod +x "$T/pack"; touch "$T/m.gguf" "$T/mtp.gguf"
(cd "$T" && Q4O_PACKER=$T/pack "$OLDPWD/pack/convert.sh" m.gguf two --layers-split 22 --mtp mtp.gguf --dense T4.json --requant req) > "$T/out" 2>&1 || fail "two boards"
diff - "$T/log" <<'W' || fail "two boards: other calls"
--mtp mtp.gguf two/mtp.q4o
--verify two/mtp.q4o
m.gguf two/qwen4.q4o
--verify two/qwen4.q4o
--layers 0-22 m.gguf two/low22.q4o
--verify two/low22.q4o
--plan T4.json --requant req/q4_k.gguf --dense-only m.gguf two/T4.dense
--verify two/T4.dense
W
bad() { local want=$1 rc=0; shift; pack/convert.sh "$@" > "$T/out" 2>&1 || rc=$?; [ $rc = 2 ] && [ "$(wc -l < "$T/out")" = 1 ] && grep -qF -- "$want" "$T/out" || fail "$* gave $rc, not: $want"; }
bad "no model file"; bad "no output directory" "$G"; bad "unknown option --nope" "$G" "$T/x" --nope 1; bad "--mtp needs a value" "$G" "$T/x" --mtp; bad "0 to 38, not 39" "$G" "$T/x" --layers-split 39
bad "no file /nope" /nope "$T/x"; bad "there is no file /nope.json" "$G" "$T/x" --dense /nope.json; bad "there already" "$G" "$T/one"; bad "--layers-split is needed" "$G" "$T/x" --mtp "$G"; bad "are for --dense" "$G" "$T/x" --imatrix "$G"
pack/convert.sh --help | grep -q -- --layers-split
echo "test_convert OK"
