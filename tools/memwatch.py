#!/usr/bin/env python3
"""memwatch.py MIN_MIB PORT|pid:PID: SIGKILL the llama-server on PORT (or process PID, any tool) when MemAvailable
drops below MIN_MIB.

JetPack 7 on the Orin Nano has no swap and no OOM daemon: at 3584 MiB of MoE cache the board thrashed until a power
cycle. Run as root (locked in RAM, real-time priority). Exits when the server does.
"""
import ctypes, glob, os, signal, sys, time

min_mib, port = int(sys.argv[1]), sys.argv[2].encode()
pid_arg = int(port[4:]) if port.startswith(b"pid:") else None


def find():
    if pid_arg:
        return pid_arg
    for p in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            a = open(p, "rb").read().split(b"\0")
        except OSError:
            continue
        if a[0].endswith(b"llama-server") and b"--port" in a and a[a.index(b"--port") + 1] == port:
            return int(p.split("/")[2])


if ctypes.CDLL(None, use_errno=True).mlockall(3):  # MCL_CURRENT | MCL_FUTURE
    sys.exit("memwatch: mlockall: " + os.strerror(ctypes.get_errno()))
os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(10))
for _ in range(600):
    pid = find()
    if pid:
        break
    time.sleep(0.1)
else:
    sys.exit("memwatch: no llama-server on port " + sys.argv[2])
server = os.pidfd_open(pid)
mem = os.open("/proc/meminfo", os.O_RDONLY)
print(f"memwatch: watching pid {pid}, limit {min_mib} MiB", flush=True)
low = None
while True:
    text = os.pread(mem, 4096, 0)
    avail = int(text[text.index(b"MemAvailable:") + 13:].split(None, 1)[0]) // 1024
    low = avail if low is None else min(low, avail)
    try:
        if avail < min_mib:
            signal.pidfd_send_signal(server, signal.SIGKILL)
            print(f"memwatch: KILLED pid {pid}, MemAvailable {avail} MiB", flush=True)
            break
        signal.pidfd_send_signal(server, 0)
    except ProcessLookupError:
        print(f"memwatch: server gone, lowest MemAvailable {low} MiB", flush=True)
        break
    time.sleep(0.1)
