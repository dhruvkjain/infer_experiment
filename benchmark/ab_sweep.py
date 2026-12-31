"""Interleaved A/B runs of engine.config settings in one process.

    python benchmark/ab_sweep.py --public-inputs public-inputs.json --rounds 5 \
        --config "" --config YIELD_LAYERS=14 --out results/sweep-ab.jsonl

sweep.py runs each configuration's trials back to back in its own process, so
slow drift on the VM is mixed up with the setting under test. This driver loads
the model once and visits every configuration once per round in shuffled order.
Keys are engine/config.py attribute names, without the IIPC_ prefix. Each trial
still uses fresh engine state and the same warmup and replay as practice.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics as st
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.practice import (
    BaselineEngine, Context, build_inputs, exact_fraction, load_model, metrics_for, replay, warmup,
)
from engine import config
import submission


def parse_config(spec):
    out = {}
    for item in filter(None, (s.strip() for s in spec.split(","))):
        key, _, raw = item.partition("=")
        if not hasattr(config, key):
            raise SystemExit(f"unknown engine.config attribute: {key}")
        default = getattr(config, key)
        out[key] = raw == "1" if isinstance(default, bool) else type(default)(raw)
    return out


def run_once(context, factory, rows):
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    warmup(context, factory)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    holder = []

    def keep(ctx):
        holder.append(factory(ctx))
        return holder[-1]

    res = replay(context, keep, rows)
    return res, metrics_for(res["records"], res["steady_ids"], res["scheduled"]), holder[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--public-inputs", type=Path, default=None)
    ap.add_argument("--config", action="append", default=[], help='"KEY=v,KEY=v"; "" is the default config')
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--workloads", nargs="+", default=["burst", "pressure"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "sweep-ab.jsonl")
    args = ap.parse_args()

    specs = args.config or [""]
    configs = [parse_config(s) for s in specs]
    defaults = {k: getattr(config, k) for c in configs for k in c}
    model, device, eos_id, max_active = load_model(args)
    context = Context(model, device, eos_id, max_active)
    inputs = build_inputs(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    base, reference = {}, {}
    for w in args.workloads:
        res, m, _ = run_once(context, BaselineEngine, inputs[w])
        base[w] = m
        reference[w] = {rid: r["token_ids"] for rid, r in res["records"].items()}
        print(f"baseline {w}: ttft={m['p95_ttft_ms']:.1f} gap={m.get('p95_worst_gap_ms', 0):.1f} "
              f"makespan={m['makespan_ms']:.1f}", flush=True)

    rng = random.Random(args.seed)
    rows = []
    for rnd in range(args.rounds):
        order = list(range(len(configs)))
        rng.shuffle(order)
        for i in order:
            for k, v in {**defaults, **configs[i]}.items():
                setattr(config, k, v)
            for w in args.workloads:
                res, m, engine = run_once(
                    context, lambda ctx: submission.make_engine(ctx, "optimized"), inputs[w])
                row = {
                    "round": rnd, "config": specs[i], "workload": w,
                    "primary_ms": m["p95_worst_gap_ms"] if w == "pressure" else m["p95_ttft_ms"],
                    "p95_ttft_ms": m["p95_ttft_ms"], "makespan_ms": m["makespan_ms"],
                    "exact": exact_fraction(res["records"], reference[w]),
                    "forwards": res["counters"]["forwards"],
                    "prefix_tokens_reused": res["counters"]["prefix_tokens_reused"],
                    "chunks": hashlib.sha1(repr(engine.scheduler.chunks).encode()).hexdigest()[:8],
                    "peak_mib": res["peak_allocated_mib"], "baseline": base[w],
                }
                rows.append(row)
                with args.out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                del engine
        print(f"round {rnd + 1}/{args.rounds} done", flush=True)

    for w in args.workloads:
        print(f"\n{w}: primary ms (median [min-max]), x over baseline, ttft, makespan, exact, forwards, reused, schedules")
        for s in specs:
            r = [x for x in rows if x["workload"] == w and x["config"] == s]
            p = [x["primary_ms"] for x in r]
            ref = base[w]["p95_worst_gap_ms" if w == "pressure" else "p95_ttft_ms"]
            print(f"  {s or 'default':32s} {st.median(p):7.1f} [{min(p):7.1f}-{max(p):7.1f}] "
                  f"{ref / st.median(p):5.2f}x ttft={st.median(x['p95_ttft_ms'] for x in r):7.1f} "
                  f"mk={st.median(x['makespan_ms'] for x in r):7.1f} exact={min(x['exact'] for x in r):.3f} "
                  f"fw={sorted({x['forwards'] for x in r})} reused={max(x['prefix_tokens_reused'] for x in r)} "
                  f"sched={len({x['chunks'] for x in r})}")
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
