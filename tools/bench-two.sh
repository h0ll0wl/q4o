#!/bin/bash
# bench-two.sh [OPTION VALUE...]   run/bench.sh with the layers split over the worker and the head, both freshly booted. Holds both locks. Extra options go to
# both halves. The services come back at the end if they are enabled. In the environment:
#   HEAD, LOW      the packs of the head and the worker, by default the original dense weights
#   LAST=19        the worker's last layer   DRAFT=.../mtp.q4o   the worker guesses tokens with this file
#   LONG=120000    so many tokens of the repository's own text as the prompt (from its history: not in a release); KEEP=1: from the state an earlier such run has kept
set -uo pipefail
. "$(dirname "$0")/../engine/site.sh"
if [ -z "${ENGINE_LOCKED:-}" ]; then L=$LOCK_DIR; mkdir -p "$L"; export ENGINE_LOCKED=1; exec flock -w 60 $L/.$WORKER_NAME.lock flock -w 60 $L/.$HEAD_NAME.lock "$0" "$@"; fi
cd "$(dirname "$0")/.."; [ -n "$WORKER_HOST" ] || { echo "bench-two: WORKER_HOST is not set in $site_file" >&2; exit 2; }
B=$SSH_USER@$WORKER_HOST; O=$SSH_USER@$HEAD_HOST; Q=$Q4O_DATA; LAST=${LAST:-19}; HEAD=${HEAD:-$Q/qwen4.q4o}; LOW=${LOW:-$Q/low.q4o,$Q/orig-low.dense}
if [ -n "${LONG:-}" ]; then  # every text of the commit, in the order of their hashes: mixed, and always the same
  git cat-file -e 62f3dde 2>/dev/null || { echo "bench-two: LONG needs the repository's history (commit 62f3dde)" >&2; exit 1; }
  git ls-tree -r 62f3dde docs engine patches tools | grep -v third_party | grep -E '\.(md|cpp|cu|cuh|h|py|sh|patch)$' | sort -k3 | awk '{print $3}' | while read -r h; do git cat-file blob "$h"; done | ssh $O "cat > $Q/long.txt"
fi
ssh $B 'sudo systemctl reboot'; sleep 20; until ssh -o ConnectTimeout=3 $B true 2>/dev/null; do sleep 5; done; sleep 10
ssh $B "sudo systemctl stop q4o-worker 2>/dev/null; systemctl is-active -q nvme-heartbeat" || { echo "$WORKER_NAME: the heartbeat is not active"; exit 1; }
trap 'ssh $B "sudo systemctl stop q4o-bench; systemctl is-enabled -q q4o-worker 2>/dev/null && sudo systemctl start q4o-worker"' EXIT
t=$(ssh $B 'sudo dmesg | grep -c "nvme.*timeout"'); OC='cat /sys/class/hwmon/*/oc3_event_cnt | head -1'; oc=$(ssh $B "$OC")
# a head resets the worker's sequence but not its cache: the repeat starts warm on the worker, like a server
if [ -n "${LONG:-}" ]; then KEPT="--prefixes $Q/bench-prefixes"; [ -n "${KEEP:-}" ] || ssh $B "sudo rm -rf $Q/bench-prefixes"; fi
ssh $B "sudo jetson_clocks; sudo systemd-run --quiet --unit q4o-bench $Q/engine/build/q4o $LOW --layers 0-$LAST --worker $LINK_PORT ${DRAFT:+--draft $DRAFT} ${KEPT:-} $*" || exit 1
tools/drive-job.sh two env LONG=${LONG:-} KEEP=${KEEP:-} bash $Q/engine/run/bench.sh $HEAD --layers $((LAST + 1))-39 --peer ${B#*@}:$LINK_PORT "$@"
echo "$WORKER_NAME: over-current events $(( $(ssh $B "$OC") - oc ))"
echo "$WORKER_NAME: $(ssh $B "journalctl -u q4o-bench -n 1 -o cat"), nvme timeouts $(( $(ssh $B 'sudo dmesg | grep -c "nvme.*timeout"') - t )), $(ssh $B "cd $DATA_MOUNT && sh guard.sh | tail -1")"
