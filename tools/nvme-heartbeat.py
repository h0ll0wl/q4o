#!/usr/bin/env python3
"""nvme-heartbeat.py FILE [PERIOD_MS]: heal Orin lost NVMe completion interrupts by keeping every queue busy.

Two threads per CPU, pinned, each an O_DIRECT 4 KiB pread of FILE every PERIOD_MS (default 100), the pair offset
by half a period. blk-mq maps CPU n to hw queue n; the next completion IRQ on a queue drains a CQE whose own IRQ
was lost, so a stall heals within ~one period instead of the 30 s io_timeout. Two per CPU so a thread blocked on
a lost IRQ never stops that queue's heartbeat. After socialtech-agv PR #15 and an Orin Nano RTS5765DL report.
Prints one line per minute: reads, reads over 20 ms, slowest. Stop with SIGTERM/SIGINT.
"""
import mmap, os, signal, sys, threading, time

def beat(fd, cpu, phase, period, stats, lock, stop):
    os.sched_setaffinity(0, {cpu})          # pid 0 = this thread
    buf = mmap.mmap(-1, 4096)               # page-aligned, as O_DIRECT needs
    nxt = time.monotonic() + phase
    while not stop.is_set():
        stop.wait(max(0.0, nxt - time.monotonic()))
        t = time.monotonic()
        os.preadv(fd, [buf], 0)
        dt = time.monotonic() - t
        with lock:
            stats[0] += 1; stats[1] += dt > 0.020; stats[2] = max(stats[2], dt)
        nxt += period

def main():
    path = sys.argv[1]; period = (int(sys.argv[2]) if len(sys.argv) > 2 else 100) / 1000
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    stop, lock, stats = threading.Event(), threading.Lock(), [0, 0, 0.0]
    signal.signal(signal.SIGTERM, lambda *_: stop.set()); signal.signal(signal.SIGINT, lambda *_: stop.set())
    ts = [threading.Thread(target=beat, args=(fd, c, k * period / 2, period, stats, lock, stop), daemon=True)
          for c in sorted(os.sched_getaffinity(0)) for k in (0, 1)]
    for t in ts: t.start()
    print(f"heartbeat: {len(ts)} threads, {period*1000:.0f} ms, {path}", flush=True)
    while not stop.wait(60):
        with lock: print(f"{time.strftime('%T')} reads {stats[0]} over20ms {stats[1]} max {stats[2]*1000:.1f} ms", flush=True)
    with lock: print(f"stop: reads {stats[0]} over20ms {stats[1]} max {stats[2]*1000:.1f} ms", flush=True)

if __name__ == "__main__":
    main()
