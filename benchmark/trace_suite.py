"""Score the engine on random traces drawn from the official limits.

    python benchmark/trace_suite.py --public-inputs public-inputs.json --seed 1 \
        --config "" --config DECODE_CAP=8 --out results/suite-1.jsonl

The official score uses eight hidden traces that need not look like the public
pair. Each seed gives eight traces covering different corners: a lone request,
sparse arrivals, 24 requests at once, repeated prompts, steady streams with one
newcomer, and so on. Every configuration is checked against the baseline's
tokens and scored with the official formula, including the 125% guards.

--baseline FILE reuses baseline runs saved in the --out file of an earlier call
with the same seed.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.ab_sweep import parse_config, run_once
from benchmark.practice import BaselineEngine, Context, build_inputs, exact_fraction, load_model
from engine import config
import submission


def make_traces(seed: int, corpus: list[int]) -> dict[str, list[dict]]:
    rng = random.Random(seed)

    def text(n):
        """n tokens of shuffled real text, so that prompts differ from the first block on."""
        out = []
        while len(out) < n:
            i = rng.randrange(len(corpus) - 40)
            out += corpus[i : i + rng.randint(8, 40)]
        return out[:n]

    def req(i, at, prompt, out, steady=False):
        return dict(request_id=f"{'s' if steady else 'r'}{i}", arrival_ms=at, prompt_ids=prompt,
                    output_tokens=out, steady=steady)

    def steady(out_lo, out_hi, len_lo=16, len_hi=256):
        return [req(i, 0, text(rng.randint(len_lo, len_hi)), rng.randint(out_lo, out_hi), True) for i in range(4)]

    def later(prompts, span, out_lo=1, out_hi=64):
        times = sorted([0] + [rng.randint(0, span) for _ in prompts[1:]])
        return [req(i, t, p, rng.randint(out_lo, out_hi)) for i, (t, p) in enumerate(zip(times, prompts))]

    def mixed(n):
        return [text(rng.choice([rng.randint(1, 127), rng.randint(128, 400), rng.randint(400, 768)])) for _ in range(n)]

    def related(n):
        """Exact repeats, shared prefixes and near matches of a few base prompts."""
        base = [text(rng.randint(260, 768)) for _ in range(3)]
        out = []
        for _ in range(n):
            p = list(rng.choice(base))
            kind = rng.choice(["repeat", "prefix", "near"])
            if kind == "prefix":
                p = p[: rng.randint(130, len(p))]
                p = (p + text(rng.randint(1, 100)))[:768]
            elif kind == "near":
                p[rng.randrange(len(p))] = corpus[rng.randrange(len(corpus))]
            out.append(p)
        return out

    return {
        "burst-lone": later([text(rng.randint(300, 768))], 0),
        "burst-sparse": later(mixed(rng.randint(4, 7)), 3500, 4, 32),
        "burst-24": later(mixed(24), rng.choice([0, 300]), 4, 40),
        "burst-repeats": later(related(12), 1000, 8, 32),
        "pressure-one": steady(24, 48) + later([text(rng.randint(500, 768))], 0, 8, 16),
        "pressure-sparse": steady(40, 64) + later(mixed(6), 3000, 4, 40),
        "pressure-20": steady(12, 64) + later(mixed(20), 1500, 1, 40),
        "pressure-repeats": steady(32, 64, 128, 300) + later(related(10), 800, 8, 32),
    }


def primary_key(name):
    return "p95_worst_gap_ms" if name.startswith("pressure") else "p95_ttft_ms"


def score(name, base, runs):
    """Official points out of 20 for one trace, from the medians over its runs."""
    med = {k: st.median(r["metrics"][k] for r in runs) for k in base if k != "steady_worst_gaps_ms"}
    guards = ["makespan_ms"] + (["p95_ttft_ms"] if name.startswith("pressure") else [])
    ok = all(r["exact"] == 1.0 for r in runs) and all(med[g] <= 1.25 * base[g] for g in guards)
    ratio = base[primary_key(name)] / max(0.001, med[primary_key(name)])
    return (20 * min(1.0, ratio / 2) if ok else 0.0), ratio, max(med[g] / base[g] for g in guards)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--public-inputs", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--config", action="append", default=None, help="comma-separated engine.config overrides")
    ap.add_argument("--only", default="", help="comma-separated substrings of trace names")
    ap.add_argument("--baseline", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "suite.jsonl")
    args = ap.parse_args()
    specs = args.config or [""]
    parsed = {s: parse_config(s) for s in specs}
    defaults = {k: getattr(config, k) for c in parsed.values() for k in c}

    model, device, eos_id, max_active = load_model(args)
    context = Context(model, device, eos_id, max_active)
    corpus = [t for r in build_inputs(args)["pressure"] for t in r["prompt_ids"]]
    traces = make_traces(args.seed, corpus)
    if args.only:
        traces = {n: r for n, r in traces.items() if any(s in n for s in args.only.split(","))}
    saved = {}
    if args.baseline:
        for line in args.baseline.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["config"] == "baseline" and row["seed"] == args.seed:
                saved[row["trace"]] = row

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    with args.out.open("w", encoding="utf-8") as f:
        def measure(name, spec, factory, reference):
            res, metrics, engine = run_once(context, factory, traces[name])
            row = {
                "seed": args.seed, "trace": name, "config": spec, "metrics": metrics,
                "tokens": {rid: r["token_ids"] for rid, r in res["records"].items()},
                "exact": exact_fraction(res["records"], reference),
                "peak_mib": res["peak_allocated_mib"],
                "counters": dict(getattr(engine, "counters", {})),
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            return row

        base = {n: saved.get(n) or measure(n, "baseline", BaselineEngine, None) for n in traces}
        if saved:
            f.writelines(json.dumps(base[n]) + "\n" for n in base if n in saved)
        print("baselines ready", flush=True)
        runs = {}
        for _ in range(args.rounds):
            for name in traces:
                for spec in rng.sample(specs, len(specs)):
                    for k, v in {**defaults, **parsed[spec]}.items():
                        setattr(config, k, v)
                    row = measure(name, spec, lambda c: submission.make_engine(c, "optimized"), base[name]["tokens"])
                    runs.setdefault((spec, name), []).append(row)

    for spec in specs:
        print(f"config {spec or 'default'}")
        totals = {"burst": [], "pressure": []}
        for name in traces:
            rs = runs[spec, name]
            pts, ratio, guard = score(name, base[name]["metrics"], rs)
            totals[name.split("-")[0]].append(pts)
            key = primary_key(name)
            print(
                f"  {name:16s} n={len(traces[name]):2d} base={base[name]['metrics'][key]:8.1f} "
                f"opt={st.median(r['metrics'][key] for r in rs):8.1f} {ratio:5.2f}x guard={guard:4.2f} "
                f"exact={min(r['exact'] for r in rs):.3f} reused={rs[0]['counters']['prefix_tokens_reused']:5d} "
                f"peak={max(r['peak_mib'] for r in rs):6.0f} points={pts:5.2f}"
            )
        print("  " + "  ".join(f"{k} {st.mean(v):.2f}/20" for k, v in totals.items() if v), flush=True)
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
