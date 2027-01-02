"""Run the public-inputs benchmark (burst + pressure) and score it like the judge.

From the repository root on a Colab T4 (after benchmark/setup_t4.py):

    # baseline, optimized and ablation on both public traces, 3 timed trials each:
    python benchmark/run_public_inputs.py --public-inputs public-inputs.json --canary

    # bit-exactness sweep first, then practice, then interleaved cached_scaled A/B:
    python benchmark/run_public_inputs.py --public-inputs public-inputs.json \
        --canary --check --ab-cached --ab-rounds 5

    # ablate cached_scaled itself without overwriting the main run's files:
    python benchmark/run_public_inputs.py --tag -cached0 --env IIPC_DECODE_CACHED_SCALED=0

    # reuse baseline trials from an earlier run (saves ~2 min of T4 time per rerun):
    python benchmark/run_public_inputs.py --reuse-baseline results/public_inputs/practice.json \
        --tag -rerun1 --ab-cached

Outputs in --out-dir (default results/public_inputs), with optional --tag inserted:
    practice<TAG>.json         raw practice.py records (token IDs, commit_ms, metrics, counters)
    practice<TAG>.log          full console log of the practice.py subprocess
    check<TAG>.log             (with --check) log of benchmark/check_decode_cached.py
    sweep-ab<TAG>.jsonl/.log   (with --ab-cached) interleaved DECODE_CACHED_SCALED=1 vs =0 rows
    summary<TAG>.json          medians, official guards, speedups and public-trace points
    summary<TAG>.md            Markdown tables ready to paste into the report

Notes:
- `baseline` is always present in the summary so exact_fraction is compared with
  baseline tokens (practice.py reports exact=1.0 when baseline is omitted).
- Official formula per trace: 20 * min(1, B / (2 * T)) using median primary metric
  (Burst: p95 TTFT; Pressure: p95 worst gap of the steady streams), gated on
  exact=1.0 in every trial, median makespan <= 1.25x baseline, and for Pressure
  median p95 TTFT <= 1.25x baseline. Public traces are practice only; the official
  score averages four hidden Burst and four hidden Pressure traces.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def primary_key(workload: str, metrics: dict) -> str:
    if workload.startswith("pressure") and "p95_worst_gap_ms" in metrics:
        return "p95_worst_gap_ms"
    return "p95_ttft_ms"


def tokens_of_trial(trial: dict) -> dict:
    return {rid: rec["token_ids"] for rid, rec in trial.items() if isinstance(rec, dict) and "token_ids" in rec}


def exact_vs(reference: dict | None, trial: dict) -> float:
    if not reference:
        return float(trial.get("exact_fraction", 1.0))
    got = tokens_of_trial(trial)
    return sum(got.get(rid) == want for rid, want in reference.items()) / max(1, len(reference))


def run_logged(cmd: list[str], env: dict, log_path: Path, cwd: Path = ROOT) -> int:
    """Run a subprocess with live console output and a full copy in log_path."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [str(c) for c in cmd], cwd=str(cwd), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        return proc.wait()


def parse_env_specs(specs: list[str]) -> dict[str, str]:
    out = {}
    for spec in specs:
        key, sep, val = spec.partition("=")
        if not sep or not key.strip():
            raise SystemExit(f"--env expects KEY=VALUE, got {spec!r}")
        out[key.strip()] = val
    return out


def parse_args_with_dash_tag(ap: argparse.ArgumentParser, argv: list[str]) -> argparse.Namespace:
    """Allow `--tag -cached0` as well as `--tag=-cached0` (argparse rejects a leading '-')."""
    fixed = []
    i = 0
    while i < len(argv):
        if argv[i] == "--tag" and i + 1 < len(argv):
            fixed.append(f"--tag={argv[i + 1]}")
            i += 2
        else:
            fixed.append(argv[i])
            i += 1
    return ap.parse_args(fixed)


def git_head() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def summarize_practice(data: dict, workloads: list[str], variants: list[str]) -> dict:
    out = {}
    ordered_variants = list(dict.fromkeys(variants))
    if "baseline" not in ordered_variants:
        ordered_variants.insert(0, "baseline")

    for w in workloads:
        wdata = data["workloads"].get(w)
        if not wdata or "baseline" not in wdata:
            raise SystemExit(f"practice data is missing baseline for workload {w!r}")
        b_trials = wdata["baseline"]["trials"]
        ref_tokens = tokens_of_trial(b_trials[0])
        b_med = {
            k: st.median(t["metrics"][k] for t in b_trials)
            for k in ("p95_ttft_ms", "makespan_ms", "p95_worst_gap_ms")
            if k in b_trials[0]["metrics"]
        }
        pkey = primary_key(w, b_med)
        guard_keys = ["makespan_ms"] + (["p95_ttft_ms"] if pkey == "p95_worst_gap_ms" else [])

        vrows = {}
        for v in ordered_variants:
            if v not in wdata:
                continue
            trials = wdata[v]["trials"]
            exacts = [min(exact_vs(ref_tokens, t), float(t.get("exact_fraction", 1.0))) for t in trials]
            meds = {
                k: st.median(t["metrics"][k] for t in trials)
                for k in ("p95_ttft_ms", "makespan_ms", "p95_worst_gap_ms")
                if k in trials[0]["metrics"]
            }
            primary_vals = [t["metrics"][pkey] for t in trials]
            guards = {
                "exact": all(e >= 1.0 for e in exacts),
                **{g: meds[g] <= 1.25 * b_med[g] + 1e-9 for g in guard_keys},
            }
            guard_ok = all(guards.values())
            ratio = b_med[pkey] / max(0.001, meds[pkey])
            points = 20.0 * min(1.0, b_med[pkey] / (2.0 * max(0.001, meds[pkey]))) if guard_ok else 0.0
            counters = [t["counters"] for t in trials if t.get("counters")]
            counter_med = (
                {k: st.median(c[k] for c in counters) for k in counters[0] if isinstance(counters[0][k], (int, float))}
                if counters else {}
            )
            vrows[v] = {
                "primary_key": pkey,
                "primary_ms": meds[pkey],
                "primary_min_ms": min(primary_vals),
                "primary_max_ms": max(primary_vals),
                "p95_ttft_ms": meds.get("p95_ttft_ms"),
                "p95_worst_gap_ms": meds.get("p95_worst_gap_ms"),
                "makespan_ms": meds["makespan_ms"],
                "exact_min": min(exacts),
                "exact_per_trial": exacts,
                "guards": guards,
                "guard_ok": guard_ok,
                "speedup_primary": ratio,
                "speedup_ttft": b_med["p95_ttft_ms"] / max(0.001, meds["p95_ttft_ms"]),
                "speedup_makespan": b_med["makespan_ms"] / max(0.001, meds["makespan_ms"]),
                "points_out_of_20": round(points, 3),
                "peak_mib_median": st.median(t["peak_allocated_mib"] for t in trials),
                "peak_mib_max": max(t["peak_allocated_mib"] for t in trials),
                "counters_median": counter_med,
            }
        out[w] = {"primary_key": pkey, "baseline_median": b_med, "variants": vrows}
    return out


def summarize_ab_jsonl(path: Path, workloads: list[str]) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    out = {}
    for w in workloads:
        wrows = [r for r in rows if r["workload"] == w]
        if not wrows:
            continue
        pkey = primary_key(w, wrows[0]["baseline"])
        b_primary = wrows[0]["baseline"][pkey]
        specs = list(dict.fromkeys(r["config"] for r in wrows))
        entries = {}
        for s in specs:
            rs = [r for r in wrows if r["config"] == s]
            prim = [r["primary_ms"] for r in rs]
            med = st.median(prim)
            entries[s] = {
                "primary_ms": med,
                "primary_min_ms": min(prim),
                "primary_max_ms": max(prim),
                "speedup_vs_baseline": b_primary / max(0.001, med),
                "p95_ttft_ms": st.median(r["p95_ttft_ms"] for r in rs),
                "makespan_ms": st.median(r["makespan_ms"] for r in rs),
                "exact_min": min(r["exact"] for r in rs),
                "peak_mib": st.median(r["peak_mib"] for r in rs),
                "rounds": len(rs),
            }
        out[w] = {"primary_key": pkey, "baseline_primary_ms": b_primary, "configs": entries}
    return out


def render_markdown(summary: dict) -> str:
    lines = [
        f"# Public-inputs benchmark - {summary['created_at']}",
        "",
        f"- Git commit: `{summary.get('git_commit')}`",
        f"- Environment: `{json.dumps(summary['environment'])}`",
        f"- Args: trials={summary['args']['trials']}, variants={summary['args']['variants']}, "
        f"workloads={summary['args']['workloads']}, extra env=`{summary['args']['env']}`",
        "",
        "Medians over timed trials; exactness is every request's token IDs and count vs baseline. "
        "Official per-trace points: `20 * min(1, B / (2 * T))` if exact and within all 125% guards, else 0. "
        "Public traces are practice only (official score uses 4 hidden Burst + 4 hidden Pressure traces).",
        "",
    ]
    for w, wsum in summary["workloads"].items():
        pkey = wsum["primary_key"]
        label = "p95 TTFT ms" if pkey == "p95_ttft_ms" else "p95 worst gap ms"
        lines += [
            f"## {w} (primary: {label})",
            "",
            f"| Variant | {label} med | TTFT med | Makespan med | Primary speedup | Makespan speedup | "
            f"Exact min | Guards | Points /20 | Peak MiB med |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
        ]
        for v, r in wsum["variants"].items():
            lines.append(
                f"| {v} | {r['primary_ms']:.1f} | {r['p95_ttft_ms']:.1f} | {r['makespan_ms']:.1f} "
                f"| {r['speedup_primary']:.2f}x | {r['speedup_makespan']:.2f}x | {r['exact_min']:.3f} "
                f"| {'OK' if r['guard_ok'] else 'FAIL ' + ','.join(k for k, ok in r['guards'].items() if not ok)} "
                f"| {r['points_out_of_20']:.2f} | {r['peak_mib_median']:.0f} |"
            )
        lines.append("")
        lines.append("_All values are medians across trials._")
        lines.append("")
    if "ab_cached" in summary:
        lines += [
            "## Interleaved A/B: `DECODE_CACHED_SCALED` (`1` = cached FP32 K/V, `0` = SDPA branch)",
            "",
            "| Workload | Config | Primary med [min-max] ms | Speedup vs baseline | TTFT med ms | Makespan med ms | Exact min | Peak MiB med |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for w, wab in summary["ab_cached"].items():
            for s, r in wab["configs"].items():
                lines.append(
                    f"| {w} | `{s}` | {r['primary_ms']:.1f} [{r['primary_min_ms']:.1f}-{r['primary_max_ms']:.1f}] "
                    f"| {r['speedup_vs_baseline']:.2f}x | {r['p95_ttft_ms']:.1f} | {r['makespan_ms']:.1f} "
                    f"| {r['exact_min']:.3f} | {r['peak_mib']:.0f} |"
                )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--public-inputs", type=Path, default=ROOT / "public-inputs.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "public_inputs")
    ap.add_argument("--tag", default="", help="suffix for output filenames, e.g. -cached0")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--variants", nargs="+", default=["baseline", "optimized", "ablation"])
    ap.add_argument("--workloads", nargs="+", default=["burst", "pressure"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tiny", action="store_true", help="tiny random model on CPU (harness check only)")
    ap.add_argument("--canary", action="store_true", help="pass --canary to practice.py (real Qwen only)")
    ap.add_argument("--check", action="store_true", help="run check_decode_cached.py --sweep before timing")
    ap.add_argument("--check-seeds", type=int, default=5)
    ap.add_argument("--check-real", action="store_true", help="use Qwen2.5-1.5B in --check")
    ap.add_argument("--reuse-baseline", type=Path, default=None,
                    help="load baseline trials from an earlier practice JSON (real Qwen weights only, not --tiny)")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VAL", help="extra env for practice.py")
    ap.add_argument("--ab-cached", action="store_true", help="also run interleaved ab_sweep DECODE_CACHED_SCALED=1 vs 0")
    ap.add_argument("--ab-rounds", type=int, default=3)
    args = parse_args_with_dash_tag(ap, sys.argv[1:])

    tag = args.tag
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    extra_env = parse_env_specs(args.env)

    if args.check:
        check_device = "cpu" if args.tiny else args.device
        cmd = [sys.executable, str(ROOT / "benchmark" / "check_decode_cached.py"),
               "--device", check_device, "--sweep", "--seeds", str(args.check_seeds)]
        if args.check_real:
            cmd.append("--real")
        rc = run_logged(cmd, {**os.environ, "PYTHONUNBUFFERED": "1"}, out_dir / f"check{tag}.log")
        if rc != 0:
            raise SystemExit(f"bit-exactness check failed (exit {rc}); see {out_dir / f'check{tag}.log'}")

    if not args.tiny and not args.public_inputs.exists():
        cmd = [sys.executable, str(ROOT / "benchmark" / "prepare_inputs.py"), "--out", str(args.public_inputs)]
        if run_logged(cmd, os.environ.copy(), out_dir / f"prepare_inputs{tag}.log") != 0:
            raise SystemExit("prepare_inputs.py failed")

    practice_json = out_dir / f"practice{tag}.json"
    run_variants = list(dict.fromkeys(args.variants))
    reused_baseline = None
    if args.reuse_baseline is not None:
        if args.tiny:
            raise SystemExit("--reuse-baseline cannot be used with --tiny: tiny weights are re-seeded per process.")
        saved = json.loads(args.reuse_baseline.read_text(encoding="utf-8"))
        missing = [w for w in args.workloads if "baseline" not in saved.get("workloads", {}).get(w, {})]
        if missing:
            raise SystemExit(f"--reuse-baseline {args.reuse_baseline} has no baseline for {missing}")
        reused_baseline = {w: saved["workloads"][w]["baseline"]["trials"] for w in args.workloads}
        run_variants = [v for v in run_variants if v != "baseline"]
        print(f"Reusing baseline trials from {args.reuse_baseline}", flush=True)
    elif "baseline" not in run_variants:
        run_variants.insert(0, "baseline")
        print("Added 'baseline' to --variants so exact_fraction is measured against reference tokens.", flush=True)

    if run_variants:
        cmd = [sys.executable, str(ROOT / "benchmark" / "practice.py"),
               "--trials", str(args.trials), "--workloads", *args.workloads,
               "--out", str(practice_json), "--variants", *run_variants]
        if args.tiny:
            cmd.append("--tiny")
        else:
            cmd += ["--public-inputs", str(args.public_inputs), "--device", args.device]
            if args.canary:
                cmd.append("--canary")
        env = {**os.environ, **extra_env, "PYTHONUNBUFFERED": "1"}
        if run_logged(cmd, env, out_dir / f"practice{tag}.log") != 0:
            raise SystemExit(f"practice.py failed; see {out_dir / f'practice{tag}.log'}")

    data = json.loads(practice_json.read_text(encoding="utf-8"))
    if reused_baseline is not None:
        # Splice reused baseline into the raw JSON and recompute exact_fraction everywhere.
        ref_ids = {}
        for w, trials in reused_baseline.items():
            data["workloads"].setdefault(w, {})["baseline"] = {"trials": trials}
            ref_ids[w] = tokens_of_trial(trials[0])
        for w, vdict in data["workloads"].items():
            ref = ref_ids.get(w)
            if ref is None and "baseline" in vdict:
                ref = tokens_of_trial(vdict["baseline"]["trials"][0])
            for vobj in vdict.values():
                for t in vobj["trials"]:
                    t["exact_fraction"] = exact_vs(ref, t)
        practice_json.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print("Wrote merged practice JSON with baseline and recomputed exact_fraction:", practice_json, flush=True)

    workloads_summary = summarize_practice(data, args.workloads, args.variants)
    summary = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_commit": git_head(),
        "environment": data.get("environment", {}),
        "args": {
            "trials": args.trials, "variants": args.variants, "workloads": args.workloads,
            "tag": tag, "env": extra_env, "reuse_baseline": str(args.reuse_baseline) if args.reuse_baseline else None,
        },
        "workloads": workloads_summary,
    }

    if args.ab_cached:
        ab_out = out_dir / f"sweep-ab{tag}.jsonl"
        if ab_out.exists():
            ab_out.unlink()
        cmd = [sys.executable, str(ROOT / "benchmark" / "ab_sweep.py"),
               "--rounds", str(args.ab_rounds), "--workloads", *args.workloads,
               "--config", "DECODE_CACHED_SCALED=1", "--config", "DECODE_CACHED_SCALED=0",
               "--out", str(ab_out)]
        if args.tiny:
            cmd.append("--tiny")
        else:
            cmd += ["--public-inputs", str(args.public_inputs), "--device", args.device]
        env = {**os.environ, **extra_env, "PYTHONUNBUFFERED": "1"}
        env.pop("IIPC_DECODE_CACHED_SCALED", None)  # both values are set explicitly per round
        if run_logged(cmd, env, out_dir / f"sweep-ab{tag}.log") != 0:
            raise SystemExit(f"ab_sweep.py failed; see {out_dir / f'sweep-ab{tag}.log'}")
        summary["ab_cached"] = summarize_ab_jsonl(ab_out, args.workloads)

    summary_json = out_dir / f"summary{tag}.json"
    summary_md = out_dir / f"summary{tag}.md"
    summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(summary)
    summary_md.write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    print(f"Wrote {practice_json}, {summary_json}, {summary_md}", flush=True)


if __name__ == "__main__":
    main()
