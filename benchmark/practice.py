"""Public practice driver: target-only baseline, optimized and ablation.

Implements the step/warmup/clock contract from problem-statement.md and writes
results/practice.json in the required raw schema. On a pinned Colab T4:

    python benchmark/practice.py --public-inputs public-inputs.json --out results/practice.json

CPU logic check without downloading weights:

    python benchmark/practice.py --tiny --trials 1 --out results/tiny-check.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import OrderedDict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


class BaselineEngine:
    """Reference target-only engine from the problem statement.

    FIFO admission up to max_active. Each step: decode one token for each
    already-decoding request in admission order, then one 128-token prefill
    chunk for the oldest request still in prefill. One request per forward.
    Commit first token only from the final prefill chunk's logits.
    """

    def __init__(self, context):
        self.model = context.target
        self.device = context.device
        self.max_active = int(context.max_active)
        self.active: OrderedDict[str, dict] = OrderedDict()
        self.queue: list[dict] = []

    @torch.inference_mode()
    def _forward(self, st, ids):
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = self.model(
            input_ids=inp,
            past_key_values=st["cache"],
            use_cache=True,
            return_dict=True,
        )
        st["cache"] = out.past_key_values
        return int(torch.argmax(out.logits[0, -1]).item())

    def step(self, arrivals, emit):
        self.queue.extend(arrivals)
        while self.queue and len(self.active) < self.max_active:
            req = self.queue.pop(0)
            self.active[req["request_id"]] = {
                "req": req,
                "cache": None,
                "pos": 0,
                "tokens": [],
                "phase": "prefill",
            }

        # Decode one token per already-decoding request, in admission order.
        for rid, st in list(self.active.items()):
            if st["phase"] != "decode" or len(st["tokens"]) >= st["req"]["output_tokens"]:
                continue
            tok = self._forward(st, [st["tokens"][-1]])
            st["pos"] += 1
            st["tokens"].append(tok)
            emit(rid, tok)

        # One 128-token prefill chunk for the oldest request still in prefill.
        prefill = next((st for st in self.active.values() if st["phase"] == "prefill"), None)
        if prefill is not None:
            req = prefill["req"]
            start = prefill["pos"]
            end = min(start + 128, len(req["prompt_ids"]))
            tok = self._forward(prefill, req["prompt_ids"][start:end])
            prefill["pos"] = end
            if prefill["pos"] >= len(req["prompt_ids"]):
                prefill["tokens"].append(tok)
                prefill["phase"] = "decode"
                emit(req["request_id"], tok)

        for rid in [r for r, st in self.active.items() if len(st["tokens"]) >= st["req"]["output_tokens"]]:
            del self.active[rid]


class Context:
    def __init__(self, target, device, eos_id, max_active):
        self.target = target
        self.device = device
        self.eos_id = eos_id
        self.max_active = max_active


def p95(values):
    if not values:
        return 0.0
    s = sorted(values)
    return s[math.ceil(0.95 * len(s)) - 1]


def metrics_for(records, steady_ids, arrival_map):
    ttfts = [rec["commit_ms"][0] - arrival_map[rid] for rid, rec in records.items()]
    out = {
        "p95_ttft_ms": p95(ttfts),
        "makespan_ms": max(rec["commit_ms"][-1] for rec in records.values()) - min(arrival_map.values()),
    }
    if steady_ids:
        maxima = []
        for rid in steady_ids:
            ms = records[rid]["commit_ms"]
            maxima.append(max(b - a for a, b in zip(ms, ms[1:])))
        out["p95_worst_gap_ms"] = p95(maxima)
        out["steady_worst_gaps_ms"] = dict(zip(steady_ids, maxima))
    return out


def exact_fraction(records, reference):
    if not records or reference is None:
        return 1.0
    return sum(1 for rid, rec in records.items() if rec["token_ids"] == reference.get(rid)) / len(records)


def build_inputs(args):
    if args.public_inputs:
        data = json.loads(Path(args.public_inputs).read_text(encoding="utf-8"))
        return {k: [dict(r) for r in v] for k, v in data.items()}
    manifest = json.loads((ROOT / "public-workloads.json").read_text(encoding="utf-8"))
    if args.tiny:
        vocab = 128
        encoded = [
            [((i * 37 + j * 11 + ord(c)) % (vocab - 1)) + 1 for j, c in enumerate(
                manifest["common"] + "\n".join(manifest["records"][i:] + manifest["records"][:i]) + "\nNext entry:"
            )]
            for i in range(len(manifest["records"]))
        ]
        result = {}
        for name in ("burst", "pressure"):
            result[name] = []
            for row in manifest[name]:
                ids = encoded[row["topic"]]
                length = row["prompt_tokens"]
                prompt = (ids * ((length + len(ids) - 1) // len(ids)))[:length]
                result[name].append(dict(
                    request_id=row["request_id"], arrival_ms=row["arrival_ms"],
                    prompt_ids=prompt, output_tokens=row["output_tokens"],
                    steady=row.get("steady", False),
                ))
        return result
    from benchmark.prepare_inputs import prepare
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    return prepare(manifest, tok)


def warmup(context, make_variant):
    warm = [
        dict(request_id="warm0", arrival_ms=0.0, prompt_ids=[17] * 32, output_tokens=3),
        dict(request_id="warm1", arrival_ms=0.0, prompt_ids=[21] * 160, output_tokens=3),
    ]
    engine = make_variant(context)
    got = {"warm0": 0, "warm1": 0}

    def emit(rid, tok):
        got[rid] += 1

    engine.step(warm, emit)
    for _ in range(64):
        if all(n >= 3 for n in got.values()):
            break
        engine.step([], emit)
    del engine


def replay(context, make_variant, rows):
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
    engine = make_variant(context)
    t0 = time.perf_counter_ns()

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
            nonlocal trigger_ms, trigger_fired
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
        has_work = bool(getattr(engine, "active", None)) or bool(getattr(engine, "queue", None))
        if not due and not has_work:
            if pending:
                wait = max(0.0, pending[0]["arrival_ms"] - now_ms() - 0.05)
                if wait > 0.0:
                    time.sleep(min(wait / 1000.0, 0.005))
                continue
            break
        engine.step(due, emit)
        if sum(len(rec["token_ids"]) for rec in records.values()) >= expected_total:
            break
    peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
    counters = None
    if hasattr(engine, "counters"):
        counters = {
            k: engine.counters[k]
            for k in ("forwards", "prefix_tokens_reused", "avg_chunk_tokens", "avg_step_ms", "jitter_misses")
        }
        counters.update(
            reserve_ms=engine.scheduler.reserve_ms,
            bank_ms=engine.scheduler.bank_ms,
            base_ms=engine.scheduler.base_ms,
            per_token_ms=engine.scheduler.per_token_ms,
        )
    return {
        "records": records,
        "scheduled": scheduled,
        "steady_ids": steady_ids,
        "peak_allocated_mib": peak,
        "counters": counters,
    }


def load_model(args):
    if args.tiny:
        torch.set_num_threads(2)
        from transformers import Qwen2Config, Qwen2ForCausalLM
        cfg = Qwen2Config(
            vocab_size=128, hidden_size=128, intermediate_size=256,
            num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2,
            head_dim=16, max_position_embeddings=1024,
        )
        return Qwen2ForCausalLM(cfg).eval(), "cpu", 0, 8
    from transformers import AutoModelForCausalLM
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        TARGET, revision=TARGET_REVISION, dtype=dtype, attn_implementation="sdpa"
    ).to(args.device).eval()
    return model, args.device, 151643, 8


def check_canary(context):
    canary = json.loads((ROOT / "public-oracle.json").read_text(encoding="utf-8"))
    req = canary["request"]
    import submission
    engine = submission.make_engine(context, "optimized")
    got = []
    sent = False
    for _ in range(16):
        engine.step([] if sent else [req], lambda rid, tok: got.append(tok))
        sent = True
        if len(got) >= len(canary["expected_token_ids"]):
            break
    assert got == canary["expected_token_ids"], (got, canary["expected_token_ids"])
    print("Qwen canary OK:", got)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--public-inputs", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "practice.json")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--variants", nargs="+", default=["baseline", "optimized", "ablation"])
    ap.add_argument("--workloads", nargs="+", default=["burst", "pressure"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tiny", action="store_true", help="small random model on CPU for logic checks")
    ap.add_argument("--canary", action="store_true", help="verify public-oracle.json canary first")
    args = ap.parse_args()

    model, device, eos_id, max_active = load_model(args)
    context = Context(model, device, eos_id, max_active)
    print(f"device={device} torch={torch.__version__} dtype={next(model.parameters()).dtype}")
    if torch.cuda.is_available():
        print("gpu=", torch.cuda.get_device_name(0))

    if args.canary:
        check_canary(context)
    import submission

    def make_variant(variant):
        if variant == "baseline":
            return lambda ctx: BaselineEngine(ctx)
        return lambda ctx: submission.make_engine(ctx, variant)

    inputs = build_inputs(args)
    results = {
        "environment": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "target_revision": TARGET_REVISION if not args.tiny else "tiny-cpu-check",
        },
        "workloads": {},
    }
    for wname in args.workloads:
        rows = inputs[wname]
        results["workloads"][wname] = {}
        reference = None
        for variant in args.variants:
            trial_records = []
            for t in range(args.trials):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                warmup(context, make_variant(variant))
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                res = replay(context, make_variant(variant), rows)
                trial = {
                    "peak_allocated_mib": res["peak_allocated_mib"],
                    **{
                        rid: {
                            "token_ids": rec["token_ids"],
                            "scheduled_arrival_ms": res["scheduled"][rid],
                            "commit_ms": rec["commit_ms"],
                        }
                        for rid, rec in res["records"].items()
                    },
                }
                m = metrics_for(res["records"], res["steady_ids"], res["scheduled"])
                trial["metrics"] = m
                trial["counters"] = res["counters"]
                if variant == "baseline" and reference is None:
                    reference = {rid: rec["token_ids"] for rid, rec in res["records"].items()}
                trial["exact_fraction"] = exact_fraction(res["records"], reference)
                trial_records.append(trial)
                print(
                    f"{wname:8s} {variant:9s} trial {t}: "
                    f"exact={trial['exact_fraction']:.3f} "
                    f"p95_ttft={m['p95_ttft_ms']:.1f}ms "
                    f"makespan={m['makespan_ms']:.1f}ms "
                    + (f"p95_worst_gap={m['p95_worst_gap_ms']:.1f}ms " if "p95_worst_gap_ms" in m else "")
                    + f"peak={trial['peak_allocated_mib']:.1f}MiB "
                    + (f"counters={res['counters']}" if res["counters"] else "")
                )
            results["workloads"][wname][variant] = {"trials": trial_records}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
