#!/bin/bash
# q4o-model.sh [status|NAME] [--force]   (q4o model) which packs the installed services run
#   status   (or nothing) the packs in /etc/default/q4o on each board, and the server's health; changes nothing and takes no lock
#   NAME     a line of MODEL_SETS in q4o.env: writes its packs into /etc/default/q4o on both boards and restarts the services. It stays so, also
#            after a reboot, until the next switch or install-q4o.sh dense. The layers, the draft and the server's defaults stay as they are.
# It refuses while a request runs; --force cuts that request off. If a step fails or the server does not answer, the packs from before come back.
# The kept states and the expert profile may stay: a state carries the checksums of the weights that made it, and others never load it.
# Hosts come from q4o.env. Takes both board locks (waits up to LOCK_WAIT, 60 s); a caller that holds them sets ENGINE_LOCKED=1.
set -euo pipefail
case " $* " in *" --help "*|*" -h "*) sed -n '2,/^set /s/^# \{0,1\}//p' "$0"; exit 0;; esac
. "$(dirname "$0")/../engine/site.sh"
say() { echo "q4o-model: $*" >&2; }
NAME='' FORCE=''
for a in "$@"; do
  case $a in --force) FORCE=1;; -*) say "no option $a; --help"; exit 2;; *) [ -z "$NAME" ] || { say "one name only; --help"; exit 2; }; NAME=$a;; esac
done
NAME=${NAME:-status}; URL=http://$HEAD_HOST:$SERVE_PORT; CONFIG=/etc/default/q4o
O=$SSH_USER@$HEAD_HOST; B=${WORKER_HOST:+$SSH_USER@$WORKER_HOST}

sets() { awk 'NF { h = $2 "/" $3; w = $2 "/" $4; gsub(/,/, "," $2 "/", h); gsub(/,/, "," $2 "/", w); print $1, h, w }' <<< "${MODEL_SETS:-}"; }  # name, the head's packs, the worker's
installed() { ssh $1 "sed -n 's/^$2=//p' $CONFIG"; }  # board, setting
called() { sets | awk -v p="$1" -v c=$2 '$c == p { n = $1 } END { print (n ? n : "no set of MODEL_SETS") ": " p }'; }  # packs, column
status() {
  local p
  p=$(installed $O Q4O_PACK); echo "$HEAD_NAME (head)  $(called "$p" 2)"
  [ -z "$B" ] || { p=$(installed $B Q4O_PACK); echo "$WORKER_NAME (worker)  $(called "$p" 3)"; }
  echo "$URL/health  $(curl -s -m 5 $URL/health || echo no answer)"
}
SPLIT=$(installed $O Q4O_SPLIT)  # on its own line: without an answer this ends here, and does not look like one board
case $SPLIT in *--peer*) [ -n "$B" ] || { say "the head has a --peer, but WORKER_HOST is not set in $site_file"; exit 2; };; *) B='';; esac  # installed on one board
[ "$NAME" != status ] || { status; exit; }

read -r _ HEAD LOW < <(sets | awk -v n="$NAME" '$1 == n') || { say "no set $NAME in MODEL_SETS, $site_file; there is:" $(sets | awk '{ print $1 }'); exit 2; }
if [ -z "${ENGINE_LOCKED:-}" ]; then
  L=$LOCK_DIR; mkdir -p "$L"; export ENGINE_LOCKED=1; rc=0
  flock -E 99 -w "${LOCK_WAIT:-60}" $L/.$HEAD_NAME.lock flock -E 99 -w "${LOCK_WAIT:-60}" $L/.$WORKER_NAME.lock "$0" "$@" || rc=$?
  [ $rc != 99 ] || say "a board lock is busy"
  exit $rc
fi

# everything that can be wrong is looked at before anything changes
lacks() { ssh $1 "for f in ${3//,/ }; do [ -r \$f ] || echo \$f; done" | sed "s|^|q4o-model: not on $2: |"; }  # board, its name, packs
missing=$(lacks $O $HEAD_NAME "$HEAD" && { [ -z "$B" ] || lacks $B $WORKER_NAME "$LOW"; })
[ -z "$missing" ] || { echo "$missing" >&2; say "nothing was changed"; exit 1; }
OLD_HEAD=$(installed $O Q4O_PACK) OLD_LOW=''; [ -z "$B" ] || OLD_LOW=$(installed $B Q4O_PACK)
[ -n "$OLD_HEAD" ] && { [ -z "$B" ] || [ -n "$OLD_LOW" ]; } || { say "no Q4O_PACK in $CONFIG: install first"; exit 1; }
health=$(curl -s -m 5 $URL/health) || health=''
if [ "$OLD_HEAD" = "$HEAD" ] && { [ -z "$B" ] || [ "$OLD_LOW" = "$LOW" ]; } && [[ $health == *'"status":"ok"'* ]]; then echo "already there"; status; exit; fi
active=$(sed -n 's/.*"active":\([0-9]*\).*/\1/p' <<< "$health")
[ "${active:-0}" = 0 ] || [ -n "$FORCE" ] || { say "$active request(s) running: try again later, or --force. Nothing was changed"; exit 1; }

restart() { ssh $1 "sudo sed -i 's|^Q4O_PACK=.*|Q4O_PACK=$3|' $CONFIG && sudo systemctl restart $2"; }  # board, unit, packs
run() {  # the head's packs, the worker's: the head stops first, so that it never meets a worker with other weights, which it would not notice
  ssh $O "sudo systemctl stop q4o" && { [ -z "$B" ] || restart $B q4o-worker "$2"; } && restart $O q4o "$1" || return
  local i; for i in $(seq 120); do ! curl -sf -m 2 -o /dev/null $URL/health || return 0; sleep 1; done; return 1
}
if run "$HEAD" "$LOW"; then status; exit; fi
ssh $O 'journalctl -u q4o -n 20 --no-pager' || true
say "$NAME did not come up: going back to the packs from before"
run "$OLD_HEAD" "$OLD_LOW" || say "that did not work either"
status; exit 1
