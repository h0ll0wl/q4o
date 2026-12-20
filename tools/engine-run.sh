#!/bin/bash
# engine-run.sh head|worker TARGET [-- CMD...]   copy engine/ and q4o.env to a board, build TARGET there, run CMD (as root, in the engine
# directory, so the watchdog can lock its memory). Holds the board's lock; waits up to LOCK_WAIT (60) seconds for it.
# The names q4o.env gives the boards (HEAD_NAME, WORKER_NAME) work as well.
set -euo pipefail
. "$(dirname "$0")/../engine/site.sh"
repo=$(cd "$(dirname "$0")/.." && pwd)
case "${1:-}" in
  head|"$HEAD_NAME") N=$HEAD_NAME; H=$SSH_USER@$HEAD_HOST; U=q4o;;
  worker|"$WORKER_NAME") N=$WORKER_NAME; H=$SSH_USER@$WORKER_HOST; U=q4o-worker
    [ -n "$WORKER_HOST" ] || { echo "engine-run: WORKER_HOST is not set in $site_file" >&2; exit 2; };;
  *) echo "usage: engine-run.sh head|worker TARGET [-- CMD...]" >&2; exit 2;;
esac
if [ -z "${ENGINE_LOCKED:-}" ]; then
  mkdir -p "$LOCK_DIR"; lock=$LOCK_DIR/.$N.lock; export ENGINE_LOCKED=1; rc=0
  flock -E 99 -w "${LOCK_WAIT:-60}" "$lock" "$0" "$@" || rc=$?
  [ $rc != 99 ] || echo "engine-run: $lock is busy" >&2
  exit $rc
fi
target=$2; shift 2; [ "${1:-}" != "--" ] || shift
D=$Q4O_DATA/engine
ssh $H "test -f $DATA_MOUNT/READY" || { echo "engine-run: board not READY" >&2; exit 1; }
ssh $H "systemctl is-active --quiet nvme-heartbeat" || { echo "engine-run: nvme-heartbeat is not active" >&2; exit 1; }
! ssh $H "pgrep -x 'llama-server|warpgrid'" || { echo "engine-run: another engine is running" >&2; exit 1; }
# the server holds nearly all memory: it makes way and comes back
if ssh $H "systemctl is-active --quiet $U"; then ssh $H "sudo systemctl stop $U"; trap 'ssh $H "sudo systemctl reset-failed $U; sudo systemctl start $U"' EXIT; fi  # reset: many starts in a row are no fault
# a clean copy except build/: files deleted here must not linger, the Makefile uses wildcards
ssh $H "mkdir -p $D && find $D -mindepth 1 -maxdepth 1 ! -name build -exec rm -rf {} +"
tar --exclude=./build --transform="s|^\./${site_file##*/}\$|./q4o.env|" -C "$repo/engine" -cf - . -C "${site_file%/*}" "./${site_file##*/}" | ssh $H "tar -C $D -xf -"
ssh $H "Q4O_DATA=$Q4O_DATA make -C $D $target" | tail -n 30
[ $# -gt 0 ] || exit 0
timeouts() { ssh $H "sudo dmesg | grep -c 'nvme.*timeout'" || true; }
echo "nvme timeouts before: $(timeouts)"
rc=0; ssh $H "cd $D && sudo jetson_clocks && sudo env Q4O_DATA=$Q4O_DATA $(printf '%q ' "$@")" || rc=$?
echo "nvme timeouts after: $(timeouts)"
exit $rc
