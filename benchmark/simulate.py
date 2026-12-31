"""Score scheduler settings on many random traces with a virtual clock (CPU only).

    python benchmark/simulate.py --seeds 10:40 --config "" --config DECODE_CAP=6

The real engine, scheduler, prefix cache, replay loop and scoring run unchanged.
Only the model forwards are replaced: each one advances the clock by its cost as
measured on the T4 (section 1d of TODO.md). Use it to rank settings, then
confirm the winner with trace_suite.py on the T4. It knows nothing about noise,
clock throttling or exactness.
"""

from __future__ import annotations

import argparse
import statistics as st
import sys
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import benchmark.practice as practice
import submission
from benchmark.ab_sweep import parse_config
from benchmark.trace_suite import make_traces, primary_key, score
from engine import config

# Wall time in ms on the T4 while it is hot, as it is during a replay. A cool GPU is
# about 10% faster (decode of four rows: 66.9 ms, chunk: 27.5 ms).
DECODE = {1: 20.5, 2: 38.6, 4: 74.0, 8: 148.0}
CHUNK, CHUNK_LOGITS, TAIL = 32.2, 38.0, 28.0
REF_DECODE, REF_CHUNK = 43.0, 37.0  # the reference engine, per request
STEP = 1.0
costs = {"tail": TAIL}


class VirtualTime:
    """Stands in for the `time` module inside the replay loop and the engine."""

    def __init__(self):
        self.ms = 0.0

    def perf_counter_ns(self):
        self.ms += 1e-3
        return int(self.ms * 1e6)

    def perf_counter(self):
        return self.ms / 1e3

    def sleep(self, seconds):
        self.ms += seconds * 1e3


clock = VirtualTime()


def decode_ms(b):
    if b in DECODE:
        return DECODE[b]
    lo, hi = max(k for k in DECODE if k < b), min(k for k in DECODE if k > b)
    return DECODE[lo] + (DECODE[hi] - DECODE[lo]) * (b - lo) / (hi - lo)


def fake_forward(model, cache, jobs):
    decode = [j for j in jobs if len(j.input_ids) == 1 and j.pos > 0]
    clock.ms += STEP / 2 + (decode_ms(len(decode)) if decode else 0.0)
    for j in jobs:
        n = len(j.input_ids)
        if j in decode:
            continue
        for start in range(0, n, 128):
            last = start + 128 >= n
            full = n - start >= 128
            clock.ms += costs["tail"] if not full else CHUNK_LOGITS if last and j.need_logits else CHUNK
    return [(i, 1) for i, j in enumerate(jobs) if j.need_logits]


class FakeBaseline(practice.BaselineEngine):
    def _forward(self, st, ids):
        clock.ms += REF_DECODE if len(ids) == 1 else REF_CHUNK
        return 1


def simulate(context, factory, rows):
    clock.ms = 0.0
    res = practice.replay(context, factory, rows)
    return practice.metrics_for(res["records"], res["steady_ids"], res["scheduled"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="10:40", help="first:last, last not included")
    ap.add_argument("--config", action="append", default=None)
    ap.add_argument("--tail-ms", type=float, default=TAIL, help="43 without tail graphs")
    ap.add_argument("--detail", action="store_true", help="print every trace")
    args = ap.parse_args()
    specs = args.config or [""]
    costs["tail"] = args.tail_ms
    parsed = {s: parse_config(s) for s in specs}
    defaults = {k: getattr(config, k) for c in parsed.values() for k in c}
    config.GC_FREEZE = False
    tiny = Namespace(tiny=True, device="cpu", public_inputs=None)
    model, device, eos_id, max_active = practice.load_model(tiny)
    context = practice.Context(model, device, eos_id, max_active)
    corpus = [t for r in practice.build_inputs(tiny)["pressure"] for t in r["prompt_ids"]]
    practice.time = submission.time = clock
    submission.batch_forward = fake_forward

    points = {s: {} for s in specs}
    speedups = {s: {} for s in specs}
    guards = {s: 0.0 for s in specs}
    for seed in range(*(int(x) for x in args.seeds.split(":"))):
        for name, rows in make_traces(seed, corpus).items():
            base = simulate(context, FakeBaseline, rows)
            for spec in specs:
                for k, v in {**defaults, **parsed[spec]}.items():
                    setattr(config, k, v)
                got = simulate(context, lambda c: submission.make_engine(c, "optimized"), rows)
                pts, ratio, guard = score(name, base, [{"metrics": got, "exact": 1.0}])
                points[spec].setdefault(name, []).append(pts)
                speedups[spec].setdefault(name, []).append(ratio)
                guards[spec] = max(guards[spec], guard)
                if args.detail:
                    key = primary_key(name)
                    print(f"{seed:3d} {name:16s} {spec:24s} base={base[key]:8.1f} opt={got[key]:8.1f} "
                          f"{ratio:5.2f}x guard={guard:4.2f} points={pts:5.2f}")
    names = list(points[specs[0]])
    print(f"{'config':34s} " + " ".join(f"{n.replace('pressure', 'p').replace('burst', 'b'):>9s}" for n in names) + "    burst  press  total/40")
    for spec in specs:
        mean = {n: st.mean(v) for n, v in points[spec].items()}
        b, p = (st.mean(v for n, v in mean.items() if n.startswith(f)) for f in ("burst", "pressure"))
        print(f"{spec or 'default':34s} " + " ".join(f"{mean[n]:9.2f}" for n in names) + f"   {b:6.2f} {p:6.2f}  {b + p:6.2f}")
        print(f"{'  median speedup, worst guard':34s} " + " ".join(f"{st.median(speedups[spec][n]):8.2f}x" for n in names) + f"   {guards[spec]:.2f}")


if __name__ == "__main__":
    main()
