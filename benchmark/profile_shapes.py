"""Microbenchmark batch_forward shapes, SDPA backends and GQA expansion on T4.

    python benchmark/profile_shapes.py --out results/profile-shapes.json

CUDA-event timings measure the GPU stream span (including host dispatch gaps),
while host timings measure enqueue cost only. The judge timestamps commits on
receipt from the worker, i.e. closer to host enqueue than GPU completion, so
both numbers matter when locating the ~50 ms step cost.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from argparse import Namespace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.practice import Context, load_model
from engine import config
from engine.cache import StaticKVCache
from engine.forward import Job, batch_forward

BACKENDS = {
    "auto": None,
    "efficient": "EFFICIENT_ATTENTION",
    "math": "MATH",
    "flash": "FLASH_ATTENTION",
    "cudnn": "CUDNN_ATTENTION",
}


def shapes(vocab: int):
    def jobs(spec):
        return [Job(slot=i, pos=pos, input_ids=[(17 + i * 13 + k) % vocab for k in range(q)])
                for i, (pos, q) in enumerate(spec)]

    out = {}
    for b in (1, 2, 4, 8):
        out[f"decode_b{b}"] = jobs([(64 + i * 97, 1) for i in range(b)])
    out["decode_b8_uniform"] = jobs([(128, 1)] * 8)
    out["prefill_1x128"] = jobs([(0, 128)])
    out["prefill_1x256"] = jobs([(0, 256)])
    out["prefill_1x512"] = jobs([(0, 512)])
    out["prefill_2x128"] = jobs([(0, 128)] * 2)
    out["prefill_4x128"] = jobs([(0, 128)] * 4)
    out["prefill_8x128"] = jobs([(0, 128)] * 8)
    out["prefill_ragged_3"] = jobs([(0, 128), (0, 64), (0, 128)])
    out["prefill_resume_3"] = jobs([(128, 128)] * 3)
    return out


def time_call(fn, warmup: int, iters: int, device: str):
    cuda = device == "cuda"
    for _ in range(warmup):
        fn()
    if cuda:
        torch.cuda.synchronize()
    hosts, gpus = [], []
    for _ in range(iters):
        if cuda:
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        if cuda:
            s.record()
        fn()
        if cuda:
            e.record()
            torch.cuda.synchronize()
        hosts.append((time.perf_counter() - t0) * 1000.0)
        if cuda:
            gpus.append(s.elapsed_time(e))
    return st.median(hosts), (st.median(gpus) if gpus else None)


def run_profiler(fn, device: str) -> str:
    from torch.profiler import ProfilerActivity, profile
    activities = [ProfilerActivity.CPU]
    if device == "cuda":
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities, record_shapes=False) as prof:
        for _ in range(3):
            fn()
    if device == "cuda":
        torch.cuda.synchronize()
    return prof.key_averages().table(sort_by="cuda_time_total" if device == "cuda" else "cpu_time_total", row_limit=18)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--public-inputs", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "profile-shapes.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tiny", action="store_true", help="small random CPU model for harness checks")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--shapes", default="", help="optional substring filter on shape names")
    ap.add_argument("--backends", default="auto,efficient,math")
    ap.add_argument("--gqa-expand", default="0,1")
    ap.add_argument("--profiler", action="store_true")
    args = ap.parse_args()

    model, device, eos_id, max_active = load_model(Namespace(tiny=args.tiny, device=args.device))
    dtype = next(model.parameters()).dtype
    max_seq = 1024 if args.tiny else config.MAX_SEQ
    vocab = model.config.vocab_size
    cache = StaticKVCache(model, max_active, max_seq, device, dtype)
    if device == "cuda":
        cache.pool.zero_()
    shape_map = shapes(vocab)
    if args.shapes:
        shape_map = {k: v for k, v in shape_map.items() if args.shapes in k}

    from torch.nn.attention import SDPBackend, sdpa_kernel

    backend_names = [b.strip() for b in args.backends.split(",") if b.strip()]
    gqa_opts = [g.strip() == "1" for g in args.gqa_expand.split(",") if g.strip()]

    results = []
    for sname, job_list in shape_map.items():
        for gqa in gqa_opts:
            config.GQA_EXPAND = gqa
            for bname in backend_names:
                name = BACKENDS.get(bname)

                def call(backend_name=name, jl=job_list):
                    if backend_name is None:
                        return batch_forward(model, cache, jl)
                    with sdpa_kernel([getattr(SDPBackend, backend_name)]):
                        return batch_forward(model, cache, jl)

                try:
                    host_ms, gpu_ms = time_call(call, args.warmup, args.iters, device)
                    err = None
                except Exception as exc:  # unsupported backend for a given shape
                    host_ms, gpu_ms, err = None, None, f"{type(exc).__name__}: {exc}"
                results.append({
                    "shape": sname,
                    "gqa_expand": gqa,
                    "backend": bname,
                    "host_ms": host_ms,
                    "cuda_ms": gpu_ms,
                    "error": err,
                })
                if host_ms is not None:
                    status = f"host={host_ms:6.2f} cuda={gpu_ms:6.2f}" if gpu_ms is not None else f"host={host_ms:6.2f}"
                else:
                    status = f"ERR {err}"
                print(f"{sname:20s} gqa={int(gqa)} {bname:10s} {status}")

    profiler_tables = {}
    if args.profiler:
        config.GQA_EXPAND = gqa_opts[0]
        for sname in ("decode_b8", "prefill_4x128"):
            if sname in shape_map:
                profiler_tables[sname] = run_profiler(
                    lambda sl=shape_map[sname]: batch_forward(model, cache, sl), device
                )
                print(f"\n--- torch.profiler {sname} ---\n{profiler_tables[sname]}")

    out = {
        "environment": {
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "dtype": str(dtype),
            "warmup": args.warmup,
            "iters": args.iters,
        },
        "results": results,
        "profiler": profiler_tables,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
