#!/bin/bash
# gate.sh   (on the board) Phase 0's gate, on a fresh boot. Run from the workstation, in the repo:
#   flock LOCK_DIR/.HEAD_NAME.lock tools/drive-job.sh gate bash Q4O_DATA/engine/run/gate.sh
. "$(dirname "$0")/../site.sh"
D=$Q4O_DATA; cd $D/engine || exit 1
P=$D/qwen4.q4o; T=oracle/prompts; bad=0
timeouts() { sudo dmesg | grep -c "nvme.*timeout"; }
step() { echo "##### $*"; sudo "$@" 2>&1 | tr '\r' '\n' | grep -v "^position"; [ "${PIPESTATUS[0]}" = 0 ] || { echo "STEP FAILED"; bad=1; }; }
echo "uptime $(cut -d' ' -f1 /proc/uptime)s"; uname -r; t=$(timeouts)
(cd $DATA_MOUNT && sh guard.sh | tail -1) | grep -q GUARD_OK || { echo "guard failed before"; echo JOB_DONE; exit 1; }
sudo jetson_clocks
step build/board_expert $P
step build/board_gemv $P
step build/board_load $P
step build/q4o-check $P blocks $T/long.tok -n 24
step build/q4o-check $P chain $T/long.tok -n 24
step build/q4o-check $P qsa $T/long.tok
step build/q4o-check $P split $T/long.tok -n 8
step build/q4o-check $P kld $D/oracle/kld-base-dense.bin
echo "##### greedy, the 2K prompt"
sudo build/q4o $P --tokens $T/long.tok -n 256 > $D/greedy.txt 2> $D/greedy.err || { echo "STEP FAILED"; bad=1; }
tail -4 $D/greedy.err; md5sum < $D/greedy.txt
# a report: one near-tie decided the other way changes everything after it, so judge the place where the texts part
cmp $D/greedy.txt $T/long.greedy.txt && echo "greedy text: identical to the saved one, $(wc -c < $T/long.greedy.txt) bytes"
echo "##### chat: 17*19"; sudo build/q4o $P --tokens $T/chat.tok -n 16 | tee $D/chat.txt; echo
grep -q 323 $D/chat.txt || { echo "STEP FAILED"; bad=1; }
echo "nvme timeouts: $(( $(timeouts) - t ))"; [ "$(timeouts)" = "$t" ] || bad=1
g=$(cd $DATA_MOUNT && sh guard.sh | tail -1); echo "$g"; [[ $g == *GUARD_OK* ]] || bad=1
# KLD, top-1 and the greedy text are read by a person
[ $bad = 0 ] && echo "ALL STEPS OK" || echo "SOME STEPS FAILED"
echo JOB_DONE
