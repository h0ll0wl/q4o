#!/bin/bash
# tools.sh   the tools with a site of their own (q4o.env.example), against fake boards (shims.sh): nothing is contacted.
set -uo pipefail
cd "$(dirname "$0")/../.."; repo=$PWD; . tools/test/shims.sh
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
make_shims "$T/bin"; export PATH="$T/bin:$PATH" SHIM_LOG=$T/log SHIM_ROOT=$T/root; assert_shims "$T/bin"
unset ENGINE_LOCKED Q4O_DEFAULTS LOCK_WAIT HEAD LOW LAST DRAFT LONG KEEP
site() { sed "s|^LOCK_DIR=.*|LOCK_DIR=$T/locks|" q4o.env.example > "$T/q4o.env"; for a in "$@"; do sed -i "s|^${a%%=*}=.*|$a|" "$T/q4o.env"; done; export Q4O_ENV=$T/q4o.env; }
bad=0; ok() { if eval "$2"; then echo "OK   $1"; else echo "BAD  $1"; bad=1; fi; }
t() { : > "$SHIM_LOG"; "$@" > "$T/out" 2>&1 < /dev/null; rc=$?; rm -rf "$SHIM_ROOT"; }

site
t tools/install-q4o.sh two orig
ok "two boards: both units are installed" '[ $rc = 0 ] && grep -q "file /etc/systemd/system/q4o.service 644" "$SHIM_LOG" && grep -q "file /etc/systemd/system/q4o-worker.service 644" "$SHIM_LOG"'
ok "every placeholder is filled in" '! grep -E "@[A-Z_]+@" "$SHIM_LOG"'
ok "the site is the file's" 'grep -q "ExecStart=.*--serve 8080 -c 131072 --hot /var/lib/q4o/hot.bin" "$SHIM_LOG" && grep -q -- "--peer worker.local:8090" "$SHIM_LOG" && grep -q "User=q4o" "$SHIM_LOG"'
# the installed command lines and the new commands give the same options
P=engine/build/test_commands
if [ -x $P ]; then
  line() { awk -v u="$1" '$1 == "file" { f = $2 } $1 == "|" && f == "/etc/default/q4o" { sub(/^ *\| /, ""); split($0, kv, "="); v[kv[1]] = substr($0, length(kv[1]) + 2) } f == u && sub(/^ *\| ExecStart=[^ ]* /, "") { sub(/\$Q4O_PACK/, v["Q4O_PACK"]); sub(/\$Q4O_SPLIT/, v["Q4O_SPLIT"]); print; exit }' "$SHIM_LOG"; }
  D=/var/lib/q4o; K="--context 131072 --hot $D/hot.bin --prefixes $D/prefixes --prefix-gib 8"
  ok "q4o serve is the head's unit" '[ -n "$(line /etc/systemd/system/q4o.service)" ] && diff <($P print $(line /etc/systemd/system/q4o.service)) <($P print serve $D/qwen4.q4o --port 8080 --layers 21-39 --peer worker.local:8090 --default-temp 0.3 --default-effort medium $K)'
  ok "q4o worker is the worker's unit" '[ -n "$(line /etc/systemd/system/q4o-worker.service)" ] && diff <($P print $(line /etc/systemd/system/q4o-worker.service)) <($P print worker $D/low22.q4o --port 8090 --layers 0-20 --draft $D/mtp.q4o $K)'
else echo "SKIP the command lines: make -C engine test builds $P"; fi
t tools/engine-run.sh worker pack; ok "engine-run knows head and worker" '[ $rc = 0 ] && grep -q "^ssh [^ ]*@worker.local" "$SHIM_LOG"'
t tools/install-q4o.sh prepare head; ok "prepare installs the heartbeat" '[ $rc = 0 ] && grep -q "nvme-heartbeat.py /var/lib/q4o/heartbeat.bin" "$SHIM_LOG"'
t tools/q4o-smoke.sh; ok "smoke asks the head" 'grep -q "^curl .*http://head.local:8080" "$SHIM_LOG"'

site WORKER_HOST=
t tools/install-q4o.sh one orig; ok "one board: only the head is touched" '[ $rc = 0 ] && grep -q "^ssh [^ ]*@head.local" "$SHIM_LOG" && ! grep "^ssh q4o@ " "$SHIM_LOG"'
for c in "install-q4o.sh two" "install-q4o.sh dense orig" "engine-run.sh worker pack" bench-two.sh; do t tools/$c; ok "$c without a worker stops" '[ $rc = 2 ] && grep -q WORKER_HOST "$T/out" && ! grep -q ^ssh "$SHIM_LOG"'; done
site HEAD_HOST=; t tools/engine-run.sh head pack; ok "an empty setting is named" '[ $rc = 2 ] && grep -q "HEAD_HOST is not set" "$T/out"'
export Q4O_ENV=$T/none
for c in tools/install-q4o.sh tools/engine-run.sh tools/bench-two.sh tools/drive-job.sh tools/q4o-smoke.sh engine/run/{bench,check,gate,plans}.sh engine/pack/requant.sh; do
  t bash $c; ok "$c without the site file: one line" '[ $rc = 2 ] && [ $(wc -l < "$T/out") = 1 ] && grep -q q4o.env.example "$T/out" && [ ! -s "$SHIM_LOG" ]'
done
[ $bad = 0 ] && echo "tools OK" || { echo "tools FAILED"; exit 1; }
