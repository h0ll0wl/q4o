#!/bin/sh
# guard-llama.sh (copied to the board as guard.sh): integrity check for the packages the tests load (fio, llama-server's and bw's libs).
# Verifies first against what is in RAM (page cache), then again from the SD card after a cache drop.
# Prints GUARD_OK or GUARD_FAIL; any mismatch is listed with where it was seen.
M=$(cd "$(dirname "$0")" && pwd)  # where drive-job.sh put this
P=$(for b in /usr/bin/fio $M/llama.cpp/build/bin/llama-server $M/tools/bw /opt/nvidia/l4t-gpu-libs/nvgpu/libcuda.so.1; do
      echo "$b"; ldd "$b" | awk '$3 ~ /^\// {print $3}'; done |
    xargs -n1 readlink -f | xargs dpkg -S 2>/dev/null | cut -d: -f1 | tr , '\n' | sed 's/ //g' | sort -u)
bad=0
for where in ram sd; do
  [ $where = sd ] && { sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null; }
  out=$(sudo dpkg --verify $P 2>/dev/null | grep -v '^missing' | grep -v ' c /etc/')
  [ -n "$out" ] && { echo "$where: $out"; bad=1; }
done
echo "packages checked: $(echo $P | wc -w)"
[ $bad = 0 ] && echo GUARD_OK || echo GUARD_FAIL
