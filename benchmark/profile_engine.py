"""Profile every phase of the two-clock engine without editing any engine file.

Place in benchmark/ and run from the repository root (profile_engine.ipynb writes
this exact file):

  phases  clean replays for headline numbers, then one instrumented replay with
          host time and GPU stream time per phase (CSV, JSON and a Perfetto trace)
  decode  low-overhead decode/prefill phase microbenchmark: cached_scaled (kv32) vs
          the SDPA branch in one process, interleaved rounds, CUDA event timing and
          a bit-equality check per (context position, batch size)
  nsys    one replay with NVTX ranges only, to run under `nsys profile` (also emits
          NVTX ranges around cached_scaled QK matmul, softmax and AV matmul)
  ncu     one forward of one shape inside the NVTX range ncu_target, graphs off

"stream ms" is the time the GPU stream took to pass a phase. It includes any wait
for the host to launch work, so it is not GPU busy time. Use nsys for busy time.

Comparing DECODE_CACHED_SCALED=1 vs 0 in `phases` mode: decode attention is inside
the `fwd.decode b=N` span (child `attention (eager SDPA)` spans when set to 0, inline
matmul+softmax kernels when set to 1). Always compare the "whole forward" table
(whole call, including children), not `fwd.decode` self time alone. `phases` mode
does not wrap individual matmul/softmax calls by default so CUDA event overhead
does not distort decode; pass --trace-attn to opt in.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.getcwd())


@dataclass
class Span:
    name: str
    parent: int
    step: int
    host_start: int = 0
    host_end: int = 0
    gpu_start: object = None
    gpu_end: object = None


class Tracer:
    def __init__(self, torch, record, nvtx, gpu_events):
        self.torch, self.record, self.nvtx, self.gpu = torch, record, nvtx, gpu_events
        self.enabled = False
        self.spans: list[Span] = []
        self.stack: list[int] = []
        self.steps: list[dict] = []
        self.base = None

    @contextmanager
    def span(self, name):
        if not self.enabled:
            yield
            return
        if self.nvtx:
            self.torch.cuda.nvtx.range_push(name)
        item = None
        if self.record:
            item = Span(name, self.stack[-1] if self.stack else -1, len(self.steps) - 1)
            self.stack.append(len(self.spans))
            self.spans.append(item)
            if self.gpu:
                item.gpu_start = self.torch.cuda.Event(enable_timing=True)
                item.gpu_start.record()
            item.host_start = time.perf_counter_ns()
        try:
            yield
        finally:
            if item is not None:
                item.host_end = time.perf_counter_ns()
                if self.gpu:
                    item.gpu_end = self.torch.cuda.Event(enable_timing=True)
                    item.gpu_end.record()
                self.stack.pop()
            if self.nvtx:
                self.torch.cuda.nvtx.range_pop()


def traced(tracer, name, function):
    def wrapper(*args, **kwargs):
        with tracer.span(name):
            return function(*args, **kwargs)

    return wrapper


def install(tracer, trace_attn=False):
    """Wrap engine entry points in place. Call once, after the clean replays."""
    import submission
    from engine import cache, forward, graphs, scheduler

    engine_class = submission.TwoClockEngine
    for method in ("_admit", "_reuse_prefixes", "_execute", "_apply_result", "_emit_commits", "_extra_decode"):
        if hasattr(engine_class, method):
            setattr(engine_class, method, traced(tracer, method.lstrip("_"), getattr(engine_class, method)))
    for method in ("identify", "find", "take_slot", "copy", "record", "finish"):
        setattr(cache.PrefixCache, method, traced(tracer, f"prefix.{method}", getattr(cache.PrefixCache, method)))
    for method in ("write", "write_all", "copy_slots"):
        setattr(cache.StaticKVCache, method, traced(tracer, f"kv.{method}", getattr(cache.StaticKVCache, method)))
    scheduler.Scheduler.observe = traced(tracer, "observe", scheduler.Scheduler.observe)
    submission.batch_forward = traced(tracer, "batch_forward (self: argmax+sync)", submission.batch_forward)
    if hasattr(submission, "batch_forward_staged"):
        submission.batch_forward_staged = traced(
            tracer, "batch_forward_staged", submission.batch_forward_staged
        )
    forward.exact_logits = traced(tracer, "exact_logits (self: job split, clone)", forward.exact_logits)
    for name in ("_prepare", "_layer_step", "_finish"):  # padded mode, IIPC_EXACT=0
        setattr(forward, name, traced(tracer, f"padded{name}", getattr(forward, name)))
    graphs.F = SimpleNamespace(
        scaled_dot_product_attention=traced(tracer, "attention (eager SDPA)", graphs.F.scaled_dot_product_attention)
    )

    # Optional cached_scaled attention sub-ops (torch.matmul + Tensor.softmax).
    # Enabled automatically for NVTX in nsys mode (cheap, no CUDA events), or with
    # --trace-attn in phases mode (adds ~56*b CUDA-event spans per decode forward).
    state = {"depth": 0, "matmuls": 0}
    track_q1_attn = trace_attn or (not tracer.record and tracer.nvtx)
    import torch as _torch

    orig_matmul = _torch.matmul
    orig_softmax = _torch.Tensor.softmax

    def matmul_hook(*args, **kwargs):
        if state["depth"] and tracer.enabled:
            idx = state["matmuls"]
            state["matmuls"] = idx + 1
            name = "attn.qk_matmul" if idx % 2 == 0 else "attn.av_matmul"
            with tracer.span(name):
                return orig_matmul(*args, **kwargs)
        return orig_matmul(*args, **kwargs)

    def softmax_hook(self, dim, *args, **kwargs):
        if state["depth"] and tracer.enabled:
            with tracer.span("attn.softmax"):
                return orig_softmax(self, dim, *args, **kwargs)
        return orig_softmax(self, dim, *args, **kwargs)

    _torch.matmul = matmul_hook
    _torch.Tensor.softmax = softmax_hook

    original_run = graphs.ExactForward.run

    def run(self, kv_cache, jobs):
        if not getattr(self, "_traced", False):
            n_layers = len(self.layers)
            names = ["graph: embed + layer 0 attn prep"]
            names += [f"graph: layer {i} mlp + layer {i + 1} attn prep" for i in range(n_layers - 1)]
            names += ["graph: last layer mlp + lm_head"]
            assert len(names) == len(self.segments), (len(names), len(self.segments))
            self.segments = [traced(tracer, n, s) for n, s in zip(names, self.segments)]
            self._traced = True
        if self.q == 1 and jobs[0].pos > 0:
            label = f"fwd.decode b={self.b}"
        else:
            label = "fwd.prefill q=128" if self.q == 128 else "fwd.prefill tail"
        with tracer.span(label):
            if track_q1_attn and self.q == 1 and tracer.enabled:
                state["matmuls"] = 0
                state["depth"] += 1
                try:
                    return original_run(self, kv_cache, jobs)
                finally:
                    state["depth"] -= 1
            return original_run(self, kv_cache, jobs)

    graphs.ExactForward.run = run

    original_plan = scheduler.Scheduler.plan

    def plan(self, *args, **kwargs):
        with tracer.span("plan"):
            result = original_plan(self, *args, **kwargs)
        if tracer.enabled and tracer.steps:
            tracer.steps[-1].update(
                decode=len(result.decode_jobs),
                prefill_jobs=len(result.prefill_jobs),
                prefill_tokens=sum(len(j.input_ids) for j in result.prefill_jobs),
            )
        return result

    scheduler.Scheduler.plan = plan

    original_step = engine_class.step

    def step(self, arrivals, emit):
        if not tracer.enabled:
            return original_step(self, arrivals, emit)
        info = {"arrivals": len(arrivals), "decode": 0, "prefill_jobs": 0, "prefill_tokens": 0, "commits": 0}
        tracer.steps.append(info)

        def counted(rid, token):
            info["commits"] += 1
            with tracer.span("emit (driver callback)"):
                emit(rid, token)

        with tracer.span("step (self: bookkeeping)"):
            original_step(self, arrivals, counted)

    engine_class.step = step


def step_kind(info):
    if info["decode"] and info["prefill_jobs"]:
        return f"decode {info['decode']} + prefill"
    if info["decode"]:
        return f"decode {info['decode']} only"
    return "prefill only" if info["prefill_jobs"] else "no forward"


def summarize_forwards(spans, host, stream, p95):
    """Whole-forward stats (including child spans such as attention and graphs)."""
    groups = {
        "decode (all b)": lambda n: n.startswith("fwd.decode b="),
        "prefill (all q)": lambda n: n.startswith("fwd.prefill"),
    }
    specific = sorted({s.name for s in spans if s.name.startswith(("fwd.decode", "fwd.prefill"))})
    for name in specific:
        groups[name] = (lambda want: lambda n: n == want)(name)

    out = []
    for label, pred in groups.items():
        ids = [i for i, s in enumerate(spans) if pred(s.name)]
        if not ids:
            continue
        h = [host[i] for i in ids]
        st_vals = [stream[i] for i in ids]
        out.append({
            "forward": label,
            "calls": len(ids),
            "host_mean_ms": sum(h) / len(h),
            "host_total_ms": sum(h),
            "host_p50_ms": statistics.median(h),
            "host_p95_ms": p95(h),
            "stream_mean_ms": sum(st_vals) / len(st_vals),
            "stream_total_ms": sum(st_vals),
            "stream_p50_ms": statistics.median(st_vals),
        })
    order = {"decode (all b)": (0, 0), "prefill (all q)": (2, 0)}

    def sort_key(row):
        name = row["forward"]
        if name in order:
            return order[name]
        parts = name.split()
        if name.startswith("fwd.decode"):
            return (1, int(parts[1].split("=")[1]))
        return (2, 128 if "q=128" in name else 999)

    out.sort(key=sort_key)
    return out


def report(tracer, torch, p95, out, label):
    spans = tracer.spans
    host = [(s.host_end - s.host_start) / 1e6 for s in spans]
    if tracer.gpu:
        torch.cuda.synchronize()
        stream = [s.gpu_start.elapsed_time(s.gpu_end) for s in spans]
        stream_at = [tracer.base.elapsed_time(s.gpu_start) for s in spans]
    else:
        stream, stream_at = [0.0] * len(spans), [0.0] * len(spans)
    self_host, self_stream = list(host), list(stream)
    for i, s in enumerate(spans):
        if s.parent >= 0:
            self_host[s.parent] -= host[i]
            self_stream[s.parent] -= stream[i]

    by_name = defaultdict(list)
    for i, s in enumerate(spans):
        by_name[s.name].append(i)
    step_total = max(sum(host[i] for i in by_name["step (self: bookkeeping)"]), 1e-9)

    phases = []
    for name, ids in by_name.items():
        phases.append({
            "phase": name,
            "calls": len(ids),
            "host_total_ms": sum(host[i] for i in ids),
            "host_self_ms": sum(self_host[i] for i in ids),
            "stream_self_ms": sum(self_stream[i] for i in ids),
            "host_p50_ms": statistics.median(host[i] for i in ids),
            "host_p95_ms": p95([host[i] for i in ids]),
            "stream_p50_ms": statistics.median(stream[i] for i in ids),
        })
    phases.sort(key=lambda row: -row["host_self_ms"])

    print(f"\n== {label}: phases, by host self time (step time {step_total:.0f} ms)")
    print("self = time not spent in a phase nested inside it; fwd.* self = input fill, K/V store, "
          "kv32 mirror write, and (for DECODE_CACHED_SCALED=1) decode attention kernels")
    print(f"{'phase':38}{'calls':>7}{'self ms':>10}{'share':>7}{'stream self':>13}{'p50 ms':>8}{'p95 ms':>8}")
    for row in phases:
        print(f"{row['phase']:38}{row['calls']:7d}{row['host_self_ms']:10.1f}{row['host_self_ms'] / step_total:7.1%}"
              f"{row['stream_self_ms']:13.1f}{row['host_p50_ms']:8.2f}{row['host_p95_ms']:8.2f}")

    forward_groups = summarize_forwards(spans, host, stream, p95)
    print(f"\n== {label}: whole forward latency, including attention and graph children")
    print("Compare 'decode (all b)' mean stream ms and host p50 ms across DECODE_CACHED_SCALED=0/1")
    print(f"{'forward':24}{'calls':>7}{'host p50':>10}{'host mean':>11}{'host p95':>10}"
          f"{'stream p50':>12}{'stream mean':>13}{'stream tot':>12}")
    for row in forward_groups:
        print(f"{row['forward']:24}{row['calls']:7d}{row['host_p50_ms']:10.2f}{row['host_mean_ms']:11.2f}"
              f"{row['host_p95_ms']:10.2f}{row['stream_p50_ms']:12.2f}{row['stream_mean_ms']:13.2f}"
              f"{row['stream_total_ms']:12.1f}")

    step_ids = by_name["step (self: bookkeeping)"]
    kinds = defaultdict(list)
    for i in step_ids:
        kinds[step_kind(tracer.steps[spans[i].step])].append(host[i])
    print(f"\n== {label}: step latency by kind")
    print(f"{'step kind':26}{'count':>7}{'p50 ms':>9}{'p95 ms':>9}{'max ms':>9}{'total ms':>10}")
    for kind, values in sorted(kinds.items(), key=lambda item: -sum(item[1])):
        print(f"{kind:26}{len(values):7d}{statistics.median(values):9.1f}{p95(values):9.1f}{max(values):9.1f}{sum(values):10.0f}")

    per_step = defaultdict(lambda: defaultdict(float))
    for i, s in enumerate(spans):
        per_step[s.step][s.name] += self_host[i]
    names = [row["phase"] for row in phases]
    origin = spans[0].host_start if spans else 0
    with open(out / f"{label}-steps.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "start_ms", "duration_ms", "kind", "arrivals", "decode",
                         "prefill_jobs", "prefill_tokens", "commits", *[f"self_ms {n}" for n in names]])
        for i in step_ids:
            number, info = spans[i].step, tracer.steps[spans[i].step]
            writer.writerow([number, (spans[i].host_start - origin) / 1e6, host[i], step_kind(info),
                             info["arrivals"], info["decode"], info["prefill_jobs"], info["prefill_tokens"],
                             info["commits"], *[round(per_step[number].get(n, 0.0), 4) for n in names]])

    events = []
    for i, s in enumerate(spans):
        events.append({"name": s.name, "ph": "X", "pid": 1, "tid": "host",
                       "ts": (s.host_start - origin) / 1e3, "dur": host[i] * 1e3})
        if tracer.gpu:
            events.append({"name": s.name, "ph": "X", "pid": 1, "tid": "gpu stream",
                           "ts": stream_at[i] * 1e3, "dur": stream[i] * 1e3})
    (out / f"{label}-trace.json").write_text(json.dumps({"traceEvents": events}))
    return phases, forward_groups


def config_snapshot() -> dict:
    from engine import config

    keys = (
        "DECODE_CACHED_SCALED", "EXACT", "GRAPHS", "GRAPH_TAILS", "DECODE_CAP", "CAP_ALWAYS",
        "JITTER_MS", "MIN_CHUNK", "PREFILL_PACK", "PREFIX_REUSE", "EARLY_EMIT", "WIDE_QUEUE",
        "GQA_EXPAND", "VEC_WRITE",
    )
    return {k: getattr(config, k) for k in keys if hasattr(config, k)}


def load(args):
    import torch
    from benchmark import practice

    options = SimpleNamespace(tiny=args.tiny, device="cpu" if args.tiny else "cuda",
                              public_inputs=args.public_inputs)
    model, device, eos_id, max_active = practice.load_model(options)
    context = practice.Context(model, device, eos_id, max_active)
    return torch, practice, context, options


def run_ncu(args):
    os.environ["IIPC_GRAPHS"] = "0"  # kernels must be launched one by one
    torch, _, context, _ = load(args)
    from engine import cache, config, forward

    model = context.target
    kv_cache = cache.StaticKVCache(model, context.max_active + config.PREFIX_SLOTS, config.MAX_SEQ,
                                   context.device, next(model.parameters()).dtype)
    kind, size = args.shape.rstrip("0123456789"), int(args.shape.lstrip("decodechunk"))
    if kind == "decode":
        jobs = [forward.Job(slot, 256, [100 + slot], True) for slot in range(size)]
    else:
        jobs = [forward.Job(0, 0, [1 + i % 100 for i in range(size)], True)]
    for _ in range(3):
        forward.batch_forward(model, kv_cache, jobs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push("ncu_target")
    forward.batch_forward(model, kv_cache, jobs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()


def run_decode_bench(args):
    """Interleaved cached_scaled vs SDPA decode timing at fixed context lengths."""
    torch, practice, context, _ = load(args)
    from engine import config, forward
    from engine.cache import StaticKVCache
    from engine.graphs import build_all, exact_forward
    from benchmark.check_decode_cached import reference_ctx

    model = context.target
    dtype = next(model.parameters()).dtype
    cuda = context.device == "cuda" and torch.cuda.is_available()
    config.EXACT = True

    batch_sizes = sorted({int(x) for x in args.batch_sizes.split(",") if x.strip()})
    if any(b < 1 or b > context.max_active for b in batch_sizes):
        raise SystemExit(f"--batch-sizes must be within 1..{context.max_active}, got {batch_sizes}")
    positions = [int(x) for x in args.positions.split(",") if x.strip()]
    positions = [p for p in positions if 0 < p < config.MAX_SEQ - 1]
    if not positions:
        raise SystemExit(f"--positions must lie in 1..{config.MAX_SEQ - 2}")
    max_b = max(batch_sizes)
    max_slots = max(context.max_active + config.PREFIX_SLOTS, max_b)
    cache = StaticKVCache(model, max_slots, config.MAX_SEQ, context.device, dtype)
    build_all(model, max_b)
    has_kv32 = cache.kv32 is not None
    vocab = int(model.config.vocab_size)
    rng = random.Random(1234)
    pool_ids = [[rng.randint(1, vocab - 1) for _ in range(config.FIXED_CHUNK)] for _ in range(64)]
    decode_tok = {s: int(rng.randint(1, vocab - 1)) for s in range(max_slots)}

    print(f"decode-bench: device={context.device} dtype={dtype} kv32_allocated={has_kv32} "
          f"positions={positions} batch_sizes={batch_sizes} rounds={args.rounds} iters={args.iters}",
          flush=True)

    cur_pos = {"n": 0}

    def fill_to(target: int) -> None:
        """Fill slots 0..max_b-1 with `target` cached tokens via normal exact prefill."""
        while cur_pos["n"] < target:
            p = cur_pos["n"]
            n = min(config.FIXED_CHUNK, target - p)
            ids = [pool_ids[(p // config.FIXED_CHUNK + 7 * s + 11) % 64][:n] for s in range(max_b)]
            jobs = [forward.Job(s, p, ids[s], False) for s in range(max_b)]
            forward.exact_logits(model, cache, jobs)
            cur_pos["n"] += n
        if cuda:
            torch.cuda.synchronize()

    def bench_run(fwd, jobs, iters):
        for _ in range(3):
            fwd.run(cache, jobs)
        if cuda:
            torch.cuda.synchronize()
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            t0 = time.perf_counter()
            s_ev.record()
            for _ in range(iters):
                fwd.run(cache, jobs)
            e_ev.record()
            host_enq = (time.perf_counter() - t0) * 1e3 / iters
            torch.cuda.synchronize()
            wall = (time.perf_counter() - t0) * 1e3 / iters
            gpu = s_ev.elapsed_time(e_ev) / iters
        else:
            t0 = time.perf_counter()
            for _ in range(iters):
                fwd.run(cache, jobs)
            wall = (time.perf_counter() - t0) * 1e3 / iters
            gpu = host_enq = wall
        return {"run_gpu_ms": gpu, "run_host_enq_ms": host_enq, "run_wall_ms": wall}

    def bench_batch(jobs, iters):
        for _ in range(2):
            forward.batch_forward(model, cache, jobs)
        vals = []
        for _ in range(iters):
            t0 = time.perf_counter()
            forward.batch_forward(model, cache, jobs)
            vals.append((time.perf_counter() - t0) * 1e3)
        return statistics.median(vals)

    saved_kv32 = cache.kv32
    branches = [("cached_scaled", saved_kv32), ("sdpa", None)] if has_kv32 else [("default", saved_kv32)]
    decode_rows = []
    prefill_rows = []
    b_iters = max(5, args.iters // 2)

    def run_all():
        for pos in positions:
            fill_to(pos)
            for b in batch_sizes:
                jobs = [forward.Job(s, pos, [decode_tok[s]], True) for s in range(b)]
                bit_equal = None
                if len(branches) == 2:
                    logits = {}
                    for name, kv32 in branches:
                        cache.kv32 = kv32
                        logits[name] = [t.clone() for t in forward.exact_logits(model, cache, jobs)]
                    cache.kv32 = saved_kv32
                    bit_equal = all(torch.equal(a, b_t) for a, b_t in zip(logits["cached_scaled"], logits["sdpa"]))
                    if not bit_equal:
                        raise AssertionError(f"cached_scaled logits differ from SDPA at pos={pos}, b={b}")

                samples = {name: {"run_gpu_ms": [], "run_wall_ms": [], "batch_ms": []} for name, _ in branches}
                fwd = exact_forward(model, b, 1)
                for rnd in range(args.rounds):
                    ordered = branches if rnd % 2 == 0 else list(reversed(branches))
                    for name, kv32 in ordered:
                        cache.kv32 = kv32
                        r = bench_run(fwd, jobs, args.iters)
                        samples[name]["run_gpu_ms"].append(r["run_gpu_ms"])
                        samples[name]["run_wall_ms"].append(r["run_wall_ms"])
                        samples[name]["batch_ms"].append(bench_batch(jobs, b_iters))
                cache.kv32 = saved_kv32

                agg = {
                    name: {k: statistics.median(v) for k, v in samples[name].items()}
                    for name, _ in branches
                }
                row = {"pos": pos, "attend_len": pos + 1, "b": b, "bit_equal": bit_equal, "branches": agg}
                decode_rows.append(row)
                line = f"pos={pos:4d} (attend {pos + 1:3d}) b={b} "
                if has_kv32:
                    c, s = agg["cached_scaled"], agg["sdpa"]
                    line += (f"cached run {c['run_gpu_ms']:.2f} batch {c['batch_ms']:.2f} ms | "
                             f"sdpa run {s['run_gpu_ms']:.2f} batch {s['batch_ms']:.2f} ms | "
                             f"speedup run {s['run_gpu_ms'] / max(1e-9, c['run_gpu_ms']):.2f}x "
                             f"batch {s['batch_ms'] / max(1e-9, c['batch_ms']):.2f}x | bit_equal={bit_equal}")
                else:
                    name = branches[0][0]
                    line += f"{name}: run {agg[name]['run_gpu_ms']:.2f} ms, batch {agg[name]['batch_ms']:.2f} ms"
                print(line, flush=True)

        # Prefill phase reference (q=128 unaffected by cached_scaled, which is q == 1 only).
        for pos in (0, 256, 512):
            jobs = [forward.Job(0, pos, pool_ids[(pos // 128 + 11) % 64], True)]
            fwd = exact_forward(model, 1, config.FIXED_CHUNK)
            r = bench_run(fwd, jobs, max(5, args.iters // 3))
            prefill_rows.append({"pos": pos, "q": config.FIXED_CHUNK, **r})
            print(f"prefill q={config.FIXED_CHUNK} pos={pos:3d}: stream {r['run_gpu_ms']:.2f} ms, "
                  f"wall {r['run_wall_ms']:.2f} ms", flush=True)

    # On T4 reference_ctx is nullcontext (default SDPA dispatch, the math FP32 path for GQA q=1).
    # On CPU default SDPA is flash-CPU which is not bit-identical, so MATH is forced as in check_decode_cached.py.
    saved_kv32 = cache.kv32
    try:
        with reference_ctx(context.device):
            run_all()
    finally:
        cache.kv32 = saved_kv32

    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / f"decode-bench{args.tag}.json"
    out_path.write_text(json.dumps({
        "config": config_snapshot(), "kv32_allocated": has_kv32,
        "positions": positions, "batch_sizes": batch_sizes,
        "rounds": args.rounds, "iters": args.iters,
        "decode": decode_rows, "prefill": prefill_rows,
    }, indent=1), encoding="utf-8")
    print("Wrote", out_path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("phases", "decode", "nsys", "ncu"), default="phases")
    parser.add_argument("--public-inputs", type=Path)
    parser.add_argument("--workload", choices=("burst", "pressure"), default="burst")
    parser.add_argument("--variant", choices=("optimized", "ablation"), default="optimized")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--tag", default="", help="suffix added to output filenames and summary label")
    parser.add_argument("--trace-attn", action="store_true",
                        help="in phases mode, also span each QK matmul, softmax and AV matmul (high overhead)")
    parser.add_argument("--shape", default="decode4", help="decode1..decode8 or chunk1..chunk128 (ncu mode)")
    parser.add_argument("--positions", default="128,256,512,768", help="decode mode context positions (job.pos)")
    parser.add_argument("--batch-sizes", default="1,2,4,8", help="decode mode batch sizes")
    parser.add_argument("--rounds", type=int, default=5, help="decode mode interleaved rounds")
    parser.add_argument("--iters", type=int, default=30, help="decode mode calls per timing sample")
    parser.add_argument("--out", type=Path, default=Path("results/profile"))
    parser.add_argument("--tiny", action="store_true", help="tiny CPU model, checks the tool only")
    argv = []
    i = 0
    raw_argv = sys.argv[1:]
    while i < len(raw_argv):
        if raw_argv[i] == "--tag" and i + 1 < len(raw_argv):
            argv.append(f"--tag={raw_argv[i + 1]}")
            i += 2
        else:
            argv.append(raw_argv[i])
            i += 1
    args = parser.parse_args(argv)
    if args.mode == "ncu":
        run_ncu(args)
        return
    if not args.tiny and args.mode in ("phases", "nsys") and args.public_inputs is None:
        parser.error("--public-inputs is required for phases/nsys unless --tiny is given")
    if args.mode == "decode":
        run_decode_bench(args)
        return

    torch, practice, context, options = load(args)
    import submission

    rows = practice.build_inputs(options)[args.workload]
    cuda = torch.cuda.is_available()
    label = f"{args.workload}-{args.variant}{args.tag}"
    args.out.mkdir(parents=True, exist_ok=True)

    def make_variant(_variant):
        return lambda ctx: submission.make_engine(ctx, args.variant)

    def replay_once():
        practice.warmup(context, make_variant(args.variant))
        return practice.replay(context, make_variant(args.variant), rows)

    def metrics(result):
        values = practice.metrics_for(result["records"], result["steady_ids"], result["scheduled"])
        values.pop("steady_worst_gaps_ms", None)
        return values

    def tokens(result):
        return {rid: record["token_ids"] for rid, record in result["records"].items()}

    if args.mode == "nsys":
        tracer = Tracer(torch, record=False, nvtx=cuda, gpu_events=False)
        install(tracer, trace_attn=args.trace_attn)
        practice.warmup(context, make_variant(args.variant))
        tracer.enabled = True
        with tracer.span("replay"):
            result = practice.replay(context, make_variant(args.variant), rows)
        tracer.enabled = False
        print(label, json.dumps(metrics(result)))
        return

    clean = [replay_once() for _ in range(args.trials)]
    measured = [metrics(result) for result in clean]
    print(f"\n== {label}: {args.trials} uninstrumented replays (ms)  config={config_snapshot()}")
    for name in measured[0]:
        values = [m[name] for m in measured]
        print(f"{name:22} median {statistics.median(values):9.1f}   min {min(values):9.1f}   max {max(values):9.1f}")

    tracer = Tracer(torch, record=True, nvtx=cuda, gpu_events=cuda)
    install(tracer, trace_attn=args.trace_attn)
    practice.warmup(context, make_variant(args.variant))
    if cuda:
        torch.cuda.synchronize()
        tracer.base = torch.cuda.Event(enable_timing=True)
        tracer.base.record()
    tracer.enabled = True
    result = practice.replay(context, make_variant(args.variant), rows)
    tracer.enabled = False

    instrumented = metrics(result)
    overhead = instrumented["makespan_ms"] / statistics.median(m["makespan_ms"] for m in measured) - 1
    same = tokens(result) == tokens(clean[0])
    print(f"instrumented makespan {instrumented['makespan_ms']:.0f} ms, overhead {overhead:+.1%}, "
          f"tokens identical to clean run: {same}")

    phases, forward_groups = report(tracer, torch, practice.p95, args.out, label)
    summary = {"label": label, "config": config_snapshot(), "clean": measured,
               "instrumented": instrumented, "tokens_identical": same,
               "phases": phases, "forwards_summary": forward_groups}
    (args.out / f"{label}-summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
