#!/bin/sh
# drive-job.sh TAG CMD...   reboot the head, copy the board scripts, run CMD in DATA_MOUNT until it prints JOB_DONE.
# Run as: flock LOCK_DIR/.HEAD_NAME.lock tools/drive-job.sh ...   Output goes to stdout.
. "$(dirname "$0")/../engine/site.sh"
H=$SSH_USER@$HEAD_HOST; M=$DATA_MOUNT; d=$(dirname "$0"); tag=$1; shift
up() { until ssh -o ConnectTimeout=3 $H true 2>/dev/null; do sleep 5; done; }
ssh $H 'sudo systemctl reboot'; sleep 20; up; sleep 10
ssh $H 'sudo systemctl stop q4o 2>/dev/null'  # the server starts at boot and holds nearly all memory
trap 'ssh $H "systemctl is-enabled -q q4o 2>/dev/null && sudo systemctl start q4o"' EXIT
scp -q $d/memwatch.py $H:$M/ || exit 1
scp -q $d/guard-llama.sh $H:$M/guard.sh || exit 1
ssh $H "cd $M && rm -f runs-$tag.out && systemctl is-active nvme-heartbeat >/dev/null && (nohup $* > runs-$tag.out 2>&1 < /dev/null &)" || { echo "heartbeat not active"; exit 1; }
until ssh -o ConnectTimeout=5 $H "grep -q JOB_DONE $M/runs-$tag.out" 2>/dev/null; do sleep 15; done
ssh $H "cat $M/runs-$tag.out"
ssh $H "grep -q GUARD_OK $M/runs-$tag.out" || { echo "GUARD_FAIL or no guard result"; exit 1; }
