"""Sweep IIPC_* environment knobs without overwriting results/practice.json.

    python benchmark/sweep.py --public-inputs public-inputs.json \
        --grid IIPC_JITTER_MS=20,40,60,80,120 --trials 3 \
        --out results/sweep.jsonl

Each configuration runs in a fresh subprocess of benchmark/practice.py so
import-time config reads and CUDA state are clean. A compact row is appended to
the JSONL file after every configuration, and a leaderboard is printed at the end.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics as st
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_grid(specs):
    keys, value_lists = [], []
    for spec in specs:
        key, _, values = spec.partition("=")
        key = key.strip()
        vals = [v.strip() for v in values.split(",") if v.strip()]
        if not key or not vals:
            raise ValueError(f"bad grid entry: {spec!r}")
        keys.append(key)
        value_lists.append(vals)
    for combo in itertools.product(*value_lists):
        yield dict(zip(keys, combo))


def primary(values, workload):
    return st.median(values["gap"] if workload == "pressure" else values["ttft"])


def tokens_of(trial):
    return {rid: rec["token_ids"] for rid, rec in trial.items() if isinstance(rec, dict) and "token_ids" in rec}


def exactness(data, workload, trials, ref_tokens):
    """Per-trial exact fractions, or [None] when there is no baseline to compare with.

    practice.py reports 1.0 when a run has no baseline variant, so its own
    exact_fraction is only meaningful if the baseline ran in the same process.
    """
    baseline = data["workloads"][workload].get("baseline")
    ref = tokens_of(baseline["trials"][0]) if baseline else (ref_tokens or {}).get(workload)
    if not ref:
        return [None]
    got = [tokens_of(t) for t in trials]
    return [sum(g.get(rid) == toks for rid, toks in ref.items()) / len(ref) for g in got]


def summarize(path: Path, workloads, ref_tokens=None):
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for w in workloads:
        trials = data["workloads"][w]["optimized"]["trials"]
        vals = {
            "ttft": [t["metrics"]["p95_ttft_ms"] for t in trials],
            "makespan": [t["metrics"]["makespan_ms"] for t in trials],
            "gap": [t["metrics"].get("p95_worst_gap_ms", 0.0) for t in trials],
            "exact": exactness(data, w, trials, ref_tokens),
            "peak": [t["peak_allocated_mib"] for t in trials],
            "forwards": [t["counters"]["forwards"] if t.get("counters") else None for t in trials],
        }
        out[w] = {
            "p95_ttft_ms": st.median(vals["ttft"]),
            "makespan_ms": st.median(vals["makespan"]),
            "p95_worst_gap_ms": st.median(vals["gap"]),
            "primary_ms": primary(vals, w),
            "exact_min": None if None in vals["exact"] else min(vals["exact"]),
            "peak_mib": st.median(vals["peak"]),
            "forwards": next((f for f in vals["forwards"] if f is not None), None),
        }
    return out


def baseline_ref(path: Path | None, workloads):
    if path is None or not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for w in workloads:
        trials = data["workloads"][w]["baseline"]["trials"]
        out[w] = {
            "p95_ttft_ms": st.median([t["metrics"]["p95_ttft_ms"] for t in trials]),
            "makespan_ms": st.median([t["metrics"]["makespan_ms"] for t in trials]),
            "p95_worst_gap_ms": st.median([t["metrics"].get("p95_worst_gap_ms", 0.0) for t in trials]),
            "primary_ms": st.median([
                t["metrics"]["p95_worst_gap_ms"] if w == "pressure" else t["metrics"]["p95_ttft_ms"]
                for t in trials
            ]),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--public-inputs", type=Path, default=None)
    ap.add_argument("--grid", action="append", default=[], help="KEY=v1,v2,... (repeatable)")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--variants", nargs="+", default=["optimized"])
    ap.add_argument("--workloads", nargs="+", default=["burst", "pressure"])
    ap.add_argument("--reference", type=Path, default=ROOT / "results" / "practice.json")
    ap.add_argument("--canary", action="store_true")
    ap.add_argument("--tiny", action="store_true", help="pass --tiny to practice.py for CPU harness checks")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-configs", type=int, default=40)
    ap.add_argument("--keep-runs", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "sweep.jsonl")
    args = ap.parse_args()
    if args.public_inputs is None and not args.tiny:
        args.public_inputs = ROOT / "public-inputs.json"

    configs = list(parse_grid(args.grid)) if args.grid else [{}]
    if len(configs) > args.max_configs:
        raise SystemExit(f"{len(configs)} configurations exceeds --max-configs={args.max_configs}")
    ref = baseline_ref(args.reference, args.workloads)
    ref_tokens = None
    if ref is not None and not args.tiny:  # the tiny model's weights are random, so stored tokens do not apply
        ref_data = json.loads(args.reference.read_text(encoding="utf-8"))
        ref_tokens = {w: tokens_of(ref_data["workloads"][w]["baseline"]["trials"][0]) for w in args.workloads}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for idx, cfg in enumerate(configs):
        env = os.environ.copy()
        env.update(cfg)
        run_dir = ROOT / "results" / "sweep-runs" if args.keep_runs else None
        if run_dir is not None:
            run_dir.mkdir(parents=True, exist_ok=True)
        slug = "_".join(f"{k}-{v}" for k, v in cfg.items()) or "default"
        with tempfile.TemporaryDirectory() as td:
            out_path = (run_dir / f"{slug}.json") if run_dir else Path(td) / "run.json"
            cmd = [
                sys.executable, str(ROOT / "benchmark" / "practice.py"),
                "--trials", str(args.trials),
                "--variants", *args.variants,
                "--workloads", *args.workloads,
                "--out", str(out_path),
            ]
            if args.public_inputs is not None and (args.tiny or args.public_inputs.exists()):
                cmd.extend(["--public-inputs", str(args.public_inputs)])
            if args.canary:
                cmd.append("--canary")
            if args.tiny:
                cmd.append("--tiny")
            if args.device != "cuda":
                cmd.extend(["--device", args.device])
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
            elapsed = time.perf_counter() - t0
            row = {
                "index": idx,
                "config": cfg,
                "elapsed_s": round(elapsed, 2),
                "returncode": proc.returncode,
            }
            if proc.returncode != 0:
                row["error"] = (proc.stderr or proc.stdout).strip().splitlines()[-5:]
                print(f"[{idx+1}/{len(configs)}] {cfg} FAILED: {row['error']}")
            else:
                summary = summarize(out_path, args.workloads, ref_tokens)
                row["metrics"] = summary
                guard_ok = True
                score = 0.0
                for w in args.workloads:
                    m = summary[w]
                    if m["exact_min"] != 1.0:
                        guard_ok = False
                    if ref is not None:
                        b = ref[w]
                        if m["makespan_ms"] > 1.25 * b["makespan_ms"]:
                            guard_ok = False
                        if w == "pressure" and m["p95_ttft_ms"] > 1.25 * b["p95_ttft_ms"]:
                            guard_ok = False
                        bprim = b["primary_ms"]
                        score += 20.0 * min(1.0, bprim / (2.0 * max(0.001, m["primary_ms"])))
                row["guard_ok"] = guard_ok
                row["score_proxy"] = round(score, 2)
                print(
                    f"[{idx+1}/{len(configs)}] {cfg} "
                    + " ".join(
                        f"{w}:prim={summary[w]['primary_ms']:.1f}ms,fw={summary[w]['forwards']},exact={'unchecked' if summary[w]['exact_min'] is None else format(summary[w]['exact_min'], '.3f')}"
                        for w in args.workloads
                    )
                    + f" score={score:.2f} guard={guard_ok}"
                )
        rows.append(row)
        with args.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    ok = [r for r in rows if r.get("guard_ok")]
    ok.sort(key=lambda r: r["score_proxy"], reverse=True)
    print(f"\nLeaderboard ({len(ok)}/{len(rows)} guard-passing), full JSONL in {args.out}:")
    for r in ok[:10]:
        print(f"  score={r['score_proxy']:5.2f} {r['config']} " +
              " ".join(f"{w}:{r['metrics'][w]['primary_ms']:.1f}ms" for w in args.workloads))


if __name__ == "__main__":
    main()
