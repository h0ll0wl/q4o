#!/bin/bash
# install-q4o.sh one|two [orig|p4|p4f|p4o]   build the engine, install it as /usr/local/bin/q4o with its systemd units, start and wait until
# it answers. one: the head alone. two: the worker runs the first layers (q4o-worker.service) and guesses tokens, the head the rest and the
# server. Both switch from the other. Drop-ins of the units are set aside as .conf.bak: they would override what is installed here.
# install-q4o.sh dense orig|p4|p4f|p4o   (after two) the dense weights, without building: writes /etc/default/q4o on both boards and restarts them.
#   orig: the original weights, worker layers 0-20 (low22.q4o). p4: all dense at 4 bits, worker layers 0-19: it has them for no more.
#   p4f: all dense at Q4_K from full precision (P4F.dense), p4o: the same but the output matrix (P4O.dense); worker layers 0-20 for both.
#   one and two without a name: p4f, which has to be made first (docs/convert.md). The server's defaults for requests that do not set them come from
#   Q4O_DEFAULTS, by default "--default-temp 0.3 --default-effort medium" (the full eval passed them, 2026-12-18); the original weights as
#   before are Q4O_DEFAULTS="--default-temp 1.0 --default-effort medium" install-q4o.sh dense orig.
# install-q4o.sh prepare head|worker   once per board: nvme-heartbeat.service and the file it reads, memwatch.py, and READY, which engine-run.sh asks for.
# Hosts and directories come from q4o.env. Takes both board locks (waits up to LOCK_WAIT, 60 s); a caller that holds them sets ENGINE_LOCKED=1.
set -euo pipefail
. "$(dirname "$0")/../engine/site.sh"
if [ -z "${ENGINE_LOCKED:-}" ]; then
  L=$LOCK_DIR; mkdir -p "$L"; export ENGINE_LOCKED=1; rc=0
  flock -E 99 -w "${LOCK_WAIT:-60}" $L/.$HEAD_NAME.lock flock -E 99 -w "${LOCK_WAIT:-60}" $L/.$WORKER_NAME.lock "$0" "$@" || rc=$?
  [ $rc != 99 ] || echo "install-q4o: a board lock is busy" >&2
  exit $rc
fi
cd "$(dirname "$0")/.."; O=$SSH_USER@$HEAD_HOST; B=$SSH_USER@$WORKER_HOST; Q=$Q4O_DATA
usage() { echo "usage: install-q4o.sh one|two|dense orig|p4|p4f|p4o | install-q4o.sh prepare head|worker" >&2; exit 2; }
needs_worker() { [ -n "$WORKER_HOST" ] || { echo "install-q4o: WORKER_HOST is not set in $site_file" >&2; exit 2; }; }
if [ "${1:-}" = prepare ]; then
  case "${2:-}" in head) H=$O;; worker) needs_worker; H=$B;; *) usage;; esac
  ssh $H "sudo tee /usr/local/bin/nvme-heartbeat.py > /dev/null" < tools/nvme-heartbeat.py
  ssh $H "sudo tee $DATA_MOUNT/memwatch.py > /dev/null" < tools/memwatch.py
  render tools/nvme-heartbeat.service.in | ssh $H "sudo tee /etc/systemd/system/nvme-heartbeat.service > /dev/null"
  ssh $H "sudo mkdir -p $Q && sudo chown $SSH_USER $Q && { [ -s $DATA_MOUNT/heartbeat.bin ] || sudo dd if=/dev/urandom of=$DATA_MOUNT/heartbeat.bin bs=4096 count=1 status=none; } && sudo chmod a+r $DATA_MOUNT/heartbeat.bin && sudo systemctl daemon-reload && sudo systemctl enable --now nvme-heartbeat && sudo touch $DATA_MOUNT/READY"
  exit
fi
DENSE=${2:-p4f}
[ "${1:-}" != dense ] || DENSE=${2:-}
DEFAULTS=${Q4O_DEFAULTS---default-temp 0.3 --default-effort medium}
case "$DENSE" in
  orig) LAST=20; HEAD=$Q/qwen4.q4o; LOW=$Q/low22.q4o;;
  p4) LAST=19; HEAD=$Q/qwen4.q4o,$Q/P4.dense; LOW=$Q/low.q4o;;
  p4f|p4o) P=$Q/${DENSE^^}.dense; LAST=20; HEAD=$Q/qwen4.q4o,$P; LOW=$Q/low22.q4o,$P;;
  *) usage;;
esac
files() { WORKER="Q4O_PACK=$LOW\nQ4O_SPLIT=--layers 0-$LAST --draft $Q/mtp.q4o" SERVER="Q4O_PACK=$HEAD\nQ4O_SPLIT=--layers $((LAST + 1))-39 --peer ${B#*@}:$LINK_PORT $DEFAULTS"; }; files  # what the two boards' /etc/default/q4o say
keep() {  # the packs a board is on, if any; an install does not switch them, q4o model NAME does
  p=$(ssh $1 "sed -n 's/^Q4O_PACK=//p' /etc/default/q4o" 2>/dev/null || true)
  [ -n "$p" ] && { [ "$p" = "$2" ] || echo "install-q4o: $3 keeps its packs ($p), not the computed ones; to switch, use: q4o model NAME" >&2; }
  printf '%s' "$p"
}
install() {  # board, unit, the contents of /etc/default/q4o
  tools/engine-run.sh $1 engine -- bash -c "install -m 755 build/q4o /usr/local/bin/q4o && printf '%s\n' \"\$1\" | install -m 644 /dev/stdin /etc/systemd/system/$2.service && printf '$3\n' > /etc/default/q4o && for f in /etc/systemd/system/$2.service.d/*.conf; do [ -e \$f ] && mv \$f \$f.bak; done; systemctl daemon-reload && systemctl enable $2" install "$(render engine/$2.service.in)"
}
case "${1:-}" in
  one) p=$(keep $O "$HEAD" head); [ -n "$p" ] && HEAD=$p; install head q4o "Q4O_PACK=$HEAD\nQ4O_SPLIT=$DEFAULTS"; [ -z "$WORKER_HOST" ] || ssh $B 'sudo systemctl disable --now q4o-worker 2>/dev/null' || true;;
  two) needs_worker; p=$(keep $O "$HEAD" head); [ -n "$p" ] && HEAD=$p; p=$(keep $B "$LOW" worker); [ -n "$p" ] && LOW=$p; files; install worker q4o-worker "$WORKER"; ssh $B 'sudo systemctl restart q4o-worker'; install head q4o "$SERVER";;
  dense) needs_worker
         ssh $O 'sudo systemctl stop q4o'
         printf "$WORKER\n" | ssh $B 'sudo tee /etc/default/q4o > /dev/null && sudo systemctl restart q4o-worker'
         printf "$SERVER\n" | ssh $O 'sudo tee /etc/default/q4o > /dev/null';;
  *) usage;;
esac
ssh $O 'sudo systemctl restart q4o'
for i in $(seq 120); do curl -sf -m 2 http://${O#*@}:$SERVE_PORT/health && echo && exit 0; sleep 1; done
ssh $O 'journalctl -u q4o -n 20 --no-pager'; exit 1
