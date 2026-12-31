"""Dump a per-step trace for one practice replay to attribute latency to steps.

    python benchmark/step_trace.py --public-inputs public-inputs.json \
        --workload pressure --variant optimized --out results/step-trace-pressure.json

The default loop mirrors benchmark.practice.replay exactly (unsynced host
timestamps, matching the judge's worker-receipt clock). --cuda-events adds a
synchronize after each step to report true GPU span, which perturbs timing, so
use it only for kernel attribution, not for latency comparison.
"""

from __future__ import annotations

import argparse
from argparse import Namespace
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.practice import Context, build_inputs, check_canary, load_model, metrics_for, warmup
import submission


class TracingEngine:
    def __init__(self, context, variant):
        self.inner = submission.make_engine(context, variant)
        self.steps = []
        self._step = None
        scheduler = self.inner.scheduler
        orig_observe = scheduler.observe
        # The scheduler only sees the planned decode batch, so count decode
        # forwards from the engine counter to expose layer-yield extra passes.
        seen_calls = [0]

        def observe(elapsed_ms, forward_ms, decode_ms, prefill_ms, prefill_tokens, n_decode, n_prefill):
            decode_calls = self.inner.counters["decode_calls"]
            decode_passes = decode_calls - seen_calls[0]
            seen_calls[0] = decode_calls
            orig_observe(elapsed_ms, forward_ms, decode_ms, prefill_ms, prefill_tokens, n_decode, n_prefill)
            rec = dict(self._step)
            rec.update(
                elapsed_ms=elapsed_ms,
                forward_ms=forward_ms,
                decode_ms=decode_ms,
                prefill_ms=prefill_ms,
                prefill_tokens=prefill_tokens,
                n_decode=n_decode,
                decode_passes=decode_passes,
                n_prefill=n_prefill,
                reserve_ms=scheduler.reserve_ms,
                bank_ms=scheduler.bank_ms,
                base_ms=scheduler.base_ms,
                per_token_ms=scheduler.per_token_ms,
                misses=scheduler.misses,
                cache_free=len(self.inner.cache.free),
                prefix_slots=len(self.inner.prefix.idle),
                peak_mib=torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0,
            )
            self.steps.append(rec)

        scheduler.observe = observe

    @property
    def active(self):
        return self.inner.active

    @property
    def queue(self):
        return self.inner.queue

    def step(self, arrivals, emit):
        rec = {
            "arrivals": len(arrivals),
            "active_before": len(self.inner.active),
            "queued_before": len(self.inner.queue),
        }
        self._step = rec

        def wrapped(rid, tok):
            rec.setdefault("commits", []).append(rid)
            emit(rid, tok)

        self.inner.step(arrivals, wrapped)
        rec["active_after"] = len(self.inner.active)
        rec["queued_after"] = len(self.inner.queue)
        self._step = None


def traced_replay(context, variant, rows, cuda_events=False):
    steady_ids = [r["request_id"] for r in rows if r.get("steady")]
    delayed = [dict(r) for r in rows if not r.get("steady")]
    arrivals = [dict(r) for r in rows if r.get("steady")]
    for r in arrivals + delayed:
        r.pop("steady", None)
    if not steady_ids:
        arrivals, delayed = delayed, []
    pending = sorted(arrivals, key=lambda r: (r["arrival_ms"], r["request_id"]))
    scheduled = {r["request_id"]: r["arrival_ms"] for r in pending}
    trigger_fired = not steady_ids
    trigger_ms = None
    steady_counter = {}
    records = {}
    expected_total = sum(r["output_tokens"] for r in rows)
    engine = TracingEngine(context, variant)
    t0 = time.perf_counter_ns()
    step_idx = 0

    def now_ms():
        return (time.perf_counter_ns() - t0) / 1e6

    def emit(rid, tok):
        ms = now_ms()
        rec = records.setdefault(rid, {"token_ids": [], "commit_ms": []})
        rec["token_ids"].append(int(tok))
        rec["commit_ms"].append(ms)
        if rid in steady_ids:
            n = steady_counter.get(rid, 0) + 1
            steady_counter[rid] = n
            nonlocal trigger_fired, trigger_ms
            if not trigger_fired and n == 4:
                trigger_ms = ms
                trigger_fired = True
                for r in delayed:
                    r["arrival_ms"] = trigger_ms + r["arrival_ms"]
                    scheduled[r["request_id"]] = r["arrival_ms"]
                pending.extend(delayed)
                pending.sort(key=lambda r: (r["arrival_ms"], r["request_id"]))

    while True:
        now = now_ms()
        due = []
        while pending and pending[0]["arrival_ms"] <= now:
            due.append(pending.pop(0))
        has_work = bool(engine.active) or bool(engine.queue)
        if not due and not has_work:
            if pending:
                wait = max(0.0, pending[0]["arrival_ms"] - now_ms() - 0.05)
                if wait > 0.0:
                    time.sleep(min(wait / 1000.0, 0.005))
                continue
            break
        t_start = now_ms()
        if cuda_events and torch.cuda.is_available():
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
        engine.step(due, emit)
        if cuda_events and torch.cuda.is_available():
            e.record()
            torch.cuda.synchronize()
        t_end = now_ms()
        if engine.steps:
            engine.steps[-1]["step_idx"] = step_idx
            engine.steps[-1]["start_ms"] = t_start
            engine.steps[-1]["end_ms"] = t_end
            if cuda_events and torch.cuda.is_available():
                engine.steps[-1]["cuda_span_ms"] = s.elapsed_time(e)
        step_idx += 1
        if sum(len(rec["token_ids"]) for rec in records.values()) >= expected_total:
            break

    return {
        "steps": engine.steps,
        "records": records,
        "scheduled": scheduled,
        "steady_ids": steady_ids,
        "metrics": metrics_for(records, steady_ids, scheduled),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--public-inputs", type=Path, default=None)
    ap.add_argument("--workloads", nargs="+", default=["burst", "pressure"])
    ap.add_argument("--variant", default="optimized", choices=["optimized", "ablation"])
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tiny", action="store_true", help="small random CPU model for harness checks")
    ap.add_argument("--cuda-events", action="store_true", help="sync after each step for GPU span (perturbs timing)")
    ap.add_argument("--canary", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "step-trace.json")
    args = ap.parse_args()

    model, device, eos_id, max_active = load_model(Namespace(tiny=args.tiny, device=args.device))
    context = Context(model, device, eos_id, max_active)
    if args.canary:
        check_canary(context)
    inputs = build_inputs(Namespace(tiny=args.tiny, public_inputs=args.public_inputs))
    out = {
        "environment": {
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "torch": torch.__version__,
            "variant": args.variant,
            "cuda_events": args.cuda_events,
        },
        "workloads": {},
    }
    for wname in args.workloads:
        warmup(context, lambda ctx: submission.make_engine(ctx, args.variant))
        trials = []
        for t in range(args.trials):
            if device == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            res = traced_replay(context, args.variant, inputs[wname], cuda_events=args.cuda_events)
            trials.append({
                "metrics": res["metrics"],
                "steps": res["steps"],
                "records": res["records"],
                "scheduled": res["scheduled"],
            })
            m = res["metrics"]
            print(
                f"{wname:8s} trial {t}: steps={len(res['steps'])} "
                f"p95_ttft={m['p95_ttft_ms']:.1f}ms makespan={m['makespan_ms']:.1f}ms "
                + (f"p95_worst_gap={m['p95_worst_gap_ms']:.1f}ms " if "p95_worst_gap_ms" in m else "")
            )
        out["workloads"][wname] = trials

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
