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

# install-q4o.sh one and two keep the packs the boards are on; a first install writes the computed ones
mkdir -p "$T/seed"
printf 'Q4O_PACK=/data/old/qwen4.q4o,/data/old/P4F.dense\nQ4O_SPLIT=--layers 21-39 --peer worker.local:8090 --default-temp 0.3\n' > "$T/seed/head.local"
printf 'Q4O_PACK=/data/old/low22.q4o,/data/old/P4F.dense\nQ4O_SPLIT=--layers 0-20 --draft /data/old/mtp.q4o\n' > "$T/seed/worker.local"
SHIM_SEED="$T/seed" t tools/install-q4o.sh two orig
ok "an install keeps the packs the boards are on, and says so" '[ $rc = 0 ] && grep -q "head keeps its packs (/data/old/qwen4.q4o,/data/old/P4F.dense)" "$T/out" && grep -q "worker keeps its packs (/data/old/low22.q4o,/data/old/P4F.dense)" "$T/out" && grep -q "Q4O_PACK=/data/old/qwen4.q4o,/data/old/P4F.dense" "$SHIM_LOG" && grep -q "Q4O_PACK=/data/old/low22.q4o,/data/old/P4F.dense" "$SHIM_LOG"'
unset SHIM_SEED
t tools/install-q4o.sh two orig
ok "a first install writes the computed packs" '[ $rc = 0 ] && ! grep -q "keeps its packs" "$T/out" && grep -q "Q4O_PACK=/var/lib/q4o/qwen4.q4o" "$SHIM_LOG" && grep -q "Q4O_PACK=/var/lib/q4o/low22.q4o" "$SHIM_LOG"'

# q4o-model.sh, against boards with a file each for /etc/default/q4o, on which its commands really run
export FAKE=$T/fake; mkdir -p "$FAKE/bin" "$FAKE/new"; REAL_PATH=$PATH
cat > "$FAKE/bin/ssh" <<'S'
#!/bin/bash
export CFG=$FAKE/${1#*@}; [ "$(cat "$FAKE/gone" 2>/dev/null)" != "${1#*@}" ] || { rm "$FAKE/gone"; exit 255; }; case $2 in journalctl*) echo journal >> "$SHIM_LOG";; *) bash -c "${2//\/etc\/default\/q4o/$CFG}";; esac
S
cat > "$FAKE/bin/systemctl" <<'S'
#!/bin/bash
echo "$1 $2 $(sed -n 's/^Q4O_PACK=.*\/\(.*\)\/.*,.*/\1/p' "$CFG")" >> "$SHIM_LOG"; [ "$1 $2" != "restart $(cat "$FAKE/broken" 2>/dev/null)" ] || { rm "$FAKE/broken"; exit 1; }
S
cat > "$FAKE/bin/curl" <<'S'
#!/bin/bash
[ ! -e "$FAKE/down" ] || ! grep -q /new/ "$FAKE/head.local" || exit 7
[[ " $* " == *" -o "* ]] || { echo health >> "$SHIM_LOG"; echo "{\"status\":\"ok\",\"active\":$(cat "$FAKE/active" 2>/dev/null || echo 0)}"; }
S
chmod +x "$FAKE"/bin/*; export PATH="$FAKE/bin:$PATH"
fresh() {  # the boards as installed, old packs; the new ones are there
  rm -f "$FAKE"/{active,broken,down,gone}; touch "$FAKE"/new/{qwen4.q4o,low22.q4o,P4F.dense}
  printf 'Q4O_PACK=/data/old/qwen4.q4o,/data/old/P4F.dense\nQ4O_SPLIT=--layers 21-39 --peer worker.local:8090 --default-temp 0.3\n' > "$FAKE/head.local"
  printf 'Q4O_PACK=/data/old/low22.q4o,/data/old/P4F.dense\nQ4O_SPLIT=--layers 0-20 --draft /data/old/mtp.q4o\n' > "$FAKE/worker.local"
  cat "$FAKE"/{head,worker}.local > "$FAKE/before"
}
plan() { grep -v '^flock\|^sudo' "$SHIM_LOG" | tr '\n' ','; }
same() { cat "$FAKE"/{head,worker}.local | cmp -s - "$FAKE/before" && ! grep -q '^stop\|^restart' "$SHIM_LOG"; }  # nothing written, nothing stopped
site; echo "MODEL_SETS='old /data/old qwen4.q4o,P4F.dense low22.q4o,P4F.dense
new $FAKE/new qwen4.q4o,P4F.dense low22.q4o,P4F.dense'" >> "$T/q4o.env"
THERE="stop q4o old,restart q4o-worker new,restart q4o new," BACK="stop q4o new,restart q4o-worker old,restart q4o old,"
fresh; t tools/q4o-model.sh; ok "status: the installed packs by name, no lock, nothing changes" '[ $rc = 0 ] && same && ! grep -q flock "$SHIM_LOG" && [ "$(grep -c ")  old: /data/old/" "$T/out")" = 2 ]'
t tools/q4o-model.sh new; ok "a switch: ask, stop the head, then the worker and the head with the new packs" '[ $rc = 0 ] && [ "$(plan)" = "health,${THERE}health," ] && grep -q "^flock" "$SHIM_LOG" && [ "$(grep -c ")  new: " "$T/out")" = 2 ]'
ok "only Q4O_PACK changes" 'diff <(sed "/^Q4O_PACK/s|/data/old/|$FAKE/new/|g" "$FAKE/before") <(cat "$FAKE"/{head,worker}.local)'
cat "$FAKE"/{head,worker}.local > "$FAKE/before"; t tools/q4o-model.sh new; ok "already there: nothing stops" '[ $rc = 0 ] && same'
fresh; echo 1 > "$FAKE/active"; t tools/q4o-model.sh new; ok "a running request: refused" '[ $rc = 1 ] && same && grep -q "1 request(s) running" "$T/out"'
t tools/q4o-model.sh new --force; ok "--force" '[ $rc = 0 ] && [ "$(plan)" = "health,${THERE}health," ]'
fresh; rm "$FAKE/new/low22.q4o"; t tools/q4o-model.sh new; ok "a missing pack is named, nothing changes" '[ $rc = 1 ] && same && grep -q "not on worker: $FAKE/new/low22.q4o" "$T/out"'
fresh; : > "$FAKE/down"; t tools/q4o-model.sh new; ok "no answer: the journal, and the old packs on both" '[ $rc = 1 ] && [ "$(plan)" = "health,${THERE}journal,${BACK}health," ] && cat "$FAKE"/{head,worker}.local | cmp - "$FAKE/before"'
fresh; echo q4o-worker > "$FAKE/broken"; t tools/q4o-model.sh new; ok "the worker fails: the head never starts with other weights" '[ $rc = 1 ] && [ "$(plan)" = "health,stop q4o old,restart q4o-worker new,journal,stop q4o old,restart q4o-worker old,restart q4o old,health," ] && cat "$FAKE"/{head,worker}.local | cmp - "$FAKE/before"'
fresh; sed -i "s/--layers.*8090 //" "$FAKE/head.local"; cp "$FAKE/worker.local" "$FAKE/w"; t tools/q4o-model.sh new; ok "installed on one board: the worker is left alone" '[ $rc = 0 ] && [ "$(plan)" = "health,stop q4o old,restart q4o new,health," ] && cmp "$FAKE/worker.local" "$FAKE/w"'
for h in head worker; do fresh; echo $h.local > "$FAKE/gone"; t tools/q4o-model.sh new; ok "the $h misses one call: nothing changes" '[ $rc != 0 ] && same'; done
fresh; t tools/q4o-model.sh nope; ok "an unknown set: the known ones" '[ $rc = 2 ] && same && grep -q "there is: old new" "$T/out"'
t tools/q4o-model.sh --help; ok "the help says what a reboot does" '[ $rc = 0 ] && grep -q "after a reboot" "$T/out" && ! grep -q "set -euo" "$T/out"'
Q=engine/build/q4o
if [ -x $Q ]; then
  ln -s "$repo/$Q" "$T/q4o"
  fresh; t "$T/q4o" model new; ok "q4o model NAME is the script, also through a link" '[ $rc = 0 ] && [ "$(plan)" = "health,${THERE}health," ] && grep -q "^flock" "$SHIM_LOG"'
  fresh; echo 1 > "$FAKE/active"; t $Q model new; ok "q4o model gives the script's exit code" '[ $rc = 1 ] && same'
  t $Q model new --force; ok "q4o model NAME --force" '[ $rc = 0 ] && [ "$(plan)" = "health,${THERE}health," ]'
  cp $Q "$T/alone"; t "$T/alone" model; ok "q4o model without the repository: one line" '[ $rc = 1 ] && [ $(wc -l < "$T/out") = 1 ] && grep -q "in the repository and not on a board" "$T/out"'
else echo "SKIP q4o model: make -C engine build/q4o"; fi
export PATH=$REAL_PATH

site WORKER_HOST=
t tools/install-q4o.sh one orig; ok "one board: only the head is touched" '[ $rc = 0 ] && grep -q "^ssh [^ ]*@head.local" "$SHIM_LOG" && ! grep "^ssh q4o@ " "$SHIM_LOG"'
for c in "install-q4o.sh two" "install-q4o.sh dense orig" "engine-run.sh worker pack" bench-two.sh; do t tools/$c; ok "$c without a worker stops" '[ $rc = 2 ] && grep -q WORKER_HOST "$T/out" && ! grep -q ^ssh "$SHIM_LOG"'; done
site HEAD_HOST=; t tools/engine-run.sh head pack; ok "an empty setting is named" '[ $rc = 2 ] && grep -q "HEAD_HOST is not set" "$T/out"'
export Q4O_ENV=$T/none
for c in tools/install-q4o.sh tools/engine-run.sh tools/bench-two.sh tools/drive-job.sh tools/q4o-smoke.sh tools/q4o-model.sh engine/run/{bench,check,gate,plans}.sh engine/pack/requant.sh; do
  t bash $c; ok "$c without the site file: one line" '[ $rc = 2 ] && [ $(wc -l < "$T/out") = 1 ] && grep -q q4o.env.example "$T/out" && [ ! -s "$SHIM_LOG" ]'
done
[ $bad = 0 ] && echo "tools OK" || { echo "tools FAILED"; exit 1; }
