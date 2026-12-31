"""Find CPU use on the VM that does not come from the engine.

    python benchmark/host_noise.py --seconds 45

Run it while nothing else is busy. Decode is limited by the host, and a Colab T4
VM has one physical core, so any other busy process stretches the gaps between
tokens. Work outside this container shows up as "unknown": /proc/stat counts the
whole VM, but only the container's own processes are listed under /proc.
"""

from __future__ import annotations

import argparse
import glob
import os
import time

TICK_MS = 1000 / os.sysconf("SC_CLK_TCK")


def vm_ticks():
    v = open("/proc/stat").readline().split()
    return sum(int(v[i]) for i in (1, 2, 3, 6, 7))  # user, nice, system, irq, softirq


def process_ticks():
    out = {}
    for path in glob.glob("/proc/[0-9]*/stat"):
        try:
            s = open(path).read()
        except OSError:
            continue
        end = s.rindex(")")
        f = s[end + 2:].split()
        out[int(path.split("/")[2])] = (s[s.index("(") + 1 : end], int(f[11]) + int(f[12]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seconds", type=float, default=45.0)
    ap.add_argument("--interval", type=float, default=0.1)
    ap.add_argument("--threshold", type=float, default=0.5, help="busy share of one CPU that counts as a burst")
    args = ap.parse_args()

    t0 = prev_t = time.time()
    prev_vm, prev_procs = vm_ticks(), process_ticks()
    bursts = []
    while prev_t - t0 < args.seconds:
        time.sleep(args.interval)
        now, vm, procs = time.time(), vm_ticks(), process_ticks()
        used = {}
        for pid, (name, ticks) in procs.items():
            delta = ticks - prev_procs.get(pid, (name, 0))[1]
            if delta > 0:
                used[f"{name}:{pid}"] = delta
        used["unknown"] = max(0, vm - prev_vm - sum(used.values()))
        share = (vm - prev_vm) * TICK_MS / 1000 / (now - prev_t)
        if share >= args.threshold:
            top = max(used, key=used.get)
            if bursts and prev_t - bursts[-1]["end"] < 0.5:
                bursts[-1]["end"] = now
            else:
                bursts.append({"start": prev_t, "end": now, "top": top})
        prev_t, prev_vm, prev_procs = now, vm, procs
    for b in bursts:
        print(f"busy from {b['start'] - t0:5.1f}s for {b['end'] - b['start']:4.1f}s, mostly {b['top']}")
    print(f"{len(bursts)} bursts, {sum(b['end'] - b['start'] for b in bursts):.1f}s of {prev_t - t0:.1f}s")


if __name__ == "__main__":
    main()
