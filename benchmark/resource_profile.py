"""How the engine uses the GPU's cores, the CPU's cores and memory.

    python benchmark/resource_profile.py --public-inputs public-inputs.json

1. Memory: what each part takes, both in PyTorch's allocator and on the device.
2. Kernels: torch.profiler trace of single forwards, grouped by kind of kernel, with
   the share of the GPU's thread slots each kernel fills ("occupancy").
3. Replays: CPU time per thread and per core, and nvidia-smi samples.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics as st
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import submission
from benchmark.ab_sweep import run_once
from benchmark.practice import BaselineEngine, Context, build_inputs, load_model
from engine import config
from engine.cache import StaticKVCache
from engine.forward import Job, exact_logits
from engine.graphs import build_all

KINDS = (  # first match wins
    ("matrix multiply", r"gemm|gemv|trsm|bmm"),
    ("attention", r"fmha|attention|softmax"),
    ("mean (RMSNorm)", r"mean|reduce"),
    ("copy, index, concat", r"copy|index|cat|scatter|gather|memcpy|memset|fill|arange"),
    ("elementwise", r"."),
)
SMI = "utilization.gpu,utilization.memory,clocks.sm,clocks.mem,power.draw,memory.used"
MIB = 2**20


def smi(fields="memory.used"):
    out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return out.stdout.strip() or "0"


def kernel_table(name, fn, sync, cuda):
    from torch.profiler import ProfilerActivity, profile

    for _ in range(3):
        fn()
    sync()
    t = time.perf_counter()
    fn()
    sync()
    wall = (time.perf_counter() - t) * 1e3
    if not cuda:
        print(f"\n{name}: wall {wall:.1f} ms (no CUDA, no kernels)")
        return {"wall_ms": wall}
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        sync()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "trace.json")
        prof.export_chrome_trace(path)
        events = json.load(open(path))["traceEvents"]
    kernels = [e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    groups, names = defaultdict(lambda: [0, 0.0, 0.0, 0.0]), defaultdict(lambda: [0, 0.0])
    for e in kernels:
        kind = next(k for k, pattern in KINDS if re.search(pattern, e["name"], re.I))
        occ = float(e.get("args", {}).get("est. achieved occupancy %", 0) or 0)
        g = groups[kind]
        g[0] += 1
        g[1] += e["dur"] / 1e3
        g[2] += occ * e["dur"] / 1e3
        g[3] += (occ >= 50) * e["dur"] / 1e3
        names[e["name"][:90]][0] += 1
        names[e["name"][:90]][1] += e["dur"] / 1e3
    busy = sum(g[1] for g in groups.values())
    print(f"\n{name}: wall {wall:.1f} ms, kernels {busy:.1f} ms in {len(kernels)} launches")
    for kind, (n, ms, occ, half) in sorted(groups.items(), key=lambda x: -x[1][1]):
        print(f"  {kind:22s} {ms:6.1f} ms {100 * ms / busy:4.0f}%  {n:5d} launches  occupancy {occ / ms:3.0f}%  at least half full {100 * half / ms:3.0f}% of its time")
    occ = sum(g[2] for g in groups.values()) / busy
    print(f"  {'all':22s} {busy:6.1f} ms       {len(kernels):5d} launches  occupancy {occ:3.0f}%")
    top = sorted(names.items(), key=lambda x: -x[1][1])[:6]
    for n, (c, ms) in top:
        print(f"    {ms:6.1f} ms {c:5d}x {n}")
    sample = next((e["args"] for e in kernels if "gemm" in e["name"].lower()), {})
    print("  one matrix multiply:", {k: sample[k] for k in ("grid", "block", "warps per SM", "blocks per SM", "est. achieved occupancy %") if k in sample})
    return {"wall_ms": wall, "kernel_ms": busy, "launches": len(kernels), "occupancy": occ,
            "groups": {k: g[:3] for k, g in groups.items()}, "top": top}


def cpu_ticks():
    try:
        lines = [l.split() for l in open("/proc/stat") if re.match(r"cpu\d", l)]
    except OSError:
        return []
    return [(sum(map(int, l[1:])) - int(l[4]) - int(l[5]), sum(map(int, l[1:]))) for l in lines]


def watch_replay(name, context, factory, rows, cuda):
    log = tempfile.TemporaryFile("w+")
    proc = subprocess.Popen(["nvidia-smi", f"--query-gpu={SMI}", "--format=csv,noheader,nounits", "-lms", "200"], stdout=log) if cuda else None
    before, cpu0, thread0, t = cpu_ticks(), time.process_time(), time.thread_time(), time.perf_counter()
    try:
        _, metrics, _ = run_once(context, factory, rows)
        wall, cpu, thread = time.perf_counter() - t, time.process_time() - cpu0, time.thread_time() - thread0
        after = cpu_ticks()
    finally:
        if proc:
            proc.terminate()
            proc.wait()
    cores = [round(100 * (b[0] - a[0]) / max(1, b[1] - a[1])) for a, b in zip(before, after)]
    row = {"wall_s": wall, "process_cpu_s": cpu, "main_thread_cpu_s": thread, "core_busy_percent": cores}
    log.seek(0)
    samples = [[float(x) for x in l.split(",")] for l in log if l.count(",") == 5 and "N/A" not in l]
    samples = [s for s in samples if s[0] > 0] or [[0] * 6]
    row["gpu"] = {f: st.median(s[i] for s in samples) for i, f in enumerate(SMI.split(","))}
    row["gpu"]["clocks.sm_range"] = [min(s[2] for s in samples), max(s[2] for s in samples)]
    print(f"\n{name}: wall {wall:.1f} s, own CPU {cpu:.1f} s ({100 * thread / max(cpu, 1e-9):.0f}% in the main thread), each CPU core busy {cores}%")
    print(f"  median GPU sample: {row['gpu']}")
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--public-inputs", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    cuda = args.device == "cuda" and not args.tiny
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    memory = []

    def note(what):
        sync()
        a, r = (torch.cuda.memory_allocated() / MIB, torch.cuda.memory_reserved() / MIB) if cuda else (0.0, 0.0)
        used = float(smi()) if cuda else 0.0
        memory.append({"after": what, "allocated_mib": a, "reserved_mib": r, "device_mib": used})
        print(f"  {what:28s} allocated {a:7.0f}  reserved {r:7.0f}  device {used:7.0f} MiB")

    print("Memory after each step")
    context = Context(*load_model(args))
    model = context.target
    note("loading the model")
    weights = sum(p.numel() * p.element_size() for p in {id(p): p for p in model.parameters()}.values())
    build_all(model, context.max_active)
    note("recording the graphs")
    dtype = next(model.parameters()).dtype
    cache = StaticKVCache(model, context.max_active + config.PREFIX_SLOTS, config.MAX_SEQ, context.device, dtype)
    note("creating the KV pool")
    pool = cache.pool.numel() * cache.pool.element_size()
    print(f"  weights {weights / MIB:.0f} MiB, KV pool {pool / MIB:.0f} MiB = {cache.pool.shape[2]} slots of {pool / MIB / cache.pool.shape[2]:.1f} MiB")
    ids = [5 + i % 90 for i in range(128)]
    shapes = {
        "decode, 4 rows": lambda: exact_logits(model, cache, [Job(i, 300 + 7 * i, [5 + i], True) for i in range(4)]),
        "decode, 1 row": lambda: exact_logits(model, cache, [Job(0, 300, [5], True)]),
        "128-token chunk at 512": lambda: exact_logits(model, cache, [Job(0, 512, ids, True)]),
    }
    report = {"memory": memory, "weights_mib": weights / MIB, "pool_mib": pool / MIB,
              "forwards": {k: kernel_table(k, f, sync, cuda) for k, f in shapes.items()}, "replays": {}}
    del cache
    inputs = build_inputs(args)
    for work in ("burst", "pressure"):
        for name, factory in (("optimized", lambda c: submission.make_engine(c, "optimized")), ("baseline", BaselineEngine)):
            report["replays"][f"{work} {name}"] = watch_replay(f"{work} {name}", context, factory, inputs[work], cuda)
    print()
    note("all replays")
    if cuda:
        print(f"  peak allocated since the last replay began {torch.cuda.max_memory_allocated() / MIB:.0f} MiB; device total {smi('memory.total')} MiB; {os.cpu_count()} CPU threads")
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
