#!/bin/sh
# guard.sh: integrity check for what the warpgrid runs load (binary's libs, the Tegra CUDA driver, python3, curl).
# Verifies first against what is in RAM (page cache), then again from the SD card after a cache drop.
# The warpgrid binary is not dpkg's: it is checked against warpgrid.sha256, written after each build.
# Prints GUARD_OK or GUARD_FAIL; any mismatch is listed with where it was seen.
M=$(cd "$(dirname "$0")" && pwd); W=$M/warpgrid/warpgrid
P=$(for b in $W /usr/bin/python3 /usr/bin/curl /opt/nvidia/l4t-gpu-libs/nvgpu/libcuda.so.1; do
      echo "$b"; ldd "$b" | awk '$3 ~ /^\// {print $3}'; done |
    xargs -n1 readlink -f | xargs dpkg -S 2>/dev/null | sed 's/: .*//' | tr , '\n' | sed 's/ //g; s/:arm64$//' | sort -u)
bad=0
[ $(echo $P | wc -w) -ge 8 ] || { echo "too few packages resolved"; bad=1; }
for where in ram sd; do
  [ $where = sd ] && { sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null; }
  out=$(sudo dpkg --verify $P 2>&1 | grep -v '^missing' | grep -v ' c /etc/')
  [ -n "$out" ] && { echo "$where: $out"; bad=1; }
  sha256sum --status -c $M/warpgrid.sha256 || { echo "$where: warpgrid binary differs from warpgrid.sha256"; bad=1; }
done
echo "packages checked: $(echo $P | wc -w)"
[ $bad = 0 ] && echo GUARD_OK || echo GUARD_FAIL
