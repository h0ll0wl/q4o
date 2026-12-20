#!/bin/bash
# bench.sh [PACK...] [-OPTION VALUE...]   (on the board) decode and prompt speed, 256 out: one run and a repeat. On a fresh boot, from the repo:
#   flock LOCK_DIR/.HEAD_NAME.lock tools/drive-job.sh bench bash Q4O_DATA/engine/run/bench.sh
# The 2021-token prompt; with LONG=N in the environment the first N tokens of Q4O_DATA/long.txt (tools/bench-two.sh puts it there), whose
# state is kept: the first run reads it, the repeat starts from the kept state. KEEP=1: so does the first run, if an earlier one left it.
# The repeat fills its expert cache from the profile of the run before, as a server that has been running has it
. "$(dirname "$0")/../site.sh"
D=$Q4O_DATA; cd $D/engine || exit 1
P=(); while [ $# -gt 0 ] && [ "${1:0:1}" != - ]; do P+=("$1"); shift; done; [ ${#P[@]} -gt 0 ] || P=($D/qwen4.q4o); t=$(sudo dmesg | grep -c "nvme.*timeout")
PROMPT=(--tokens oracle/prompts/long.tok)
if [ -n "${LONG:-}" ]; then PROMPT=(--text $D/long.txt --first "$LONG" --prefixes $D/bench-prefixes); [ -n "${KEEP:-}" ] || sudo rm -rf $D/bench-prefixes; fi
HOT=$D/bench-hot.bin; [ -n "${KEEP:-}" ] || sudo rm -f $HOT
OC() { cat /sys/class/hwmon/*/oc3_event_cnt 2>/dev/null | head -1; }  # the over-current alarm, which throttles CPU and GPU while it fires
echo "uptime $(cut -d' ' -f1 /proc/uptime)s"; sudo jetson_clocks
for i in 1 2; do for p in "${P[@]}"; do
  echo "--- $p"; o=$(OC); t0=$(cut -d' ' -f1 /proc/uptime)
  ( while sleep 1; do echo "$(cut -d' ' -f1 /proc/uptime) $(OC)"; done ) > $D/oc$i.trace & w=$!
  sudo build/q4o $p "${PROMPT[@]}" -n 256 --hot $HOT "$@" > $D/bench$i.txt 2> $D/bench$i.err || echo "RUN FAILED"
  grep -v -E "^(tokens|runners-up):|^$" $D/bench$i.err; md5sum < $D/bench$i.txt
  kill $w; echo "over-current events during the run: $(( $(OC) - o )), $(OC) since boot; seconds into the run:" $(awk -v t0=$t0 -v o=$o '$2 != p && NR > 1 {printf "%.0f(+%d) ", $1 - t0, $2 - p} {p = NR > 1 ? $2 : o}' $D/oc$i.trace)
done; done
echo "nvme timeouts: $(( $(sudo dmesg | grep -c "nvme.*timeout") - t ))"
(cd $DATA_MOUNT && sh guard.sh | tail -1)
echo JOB_DONE
