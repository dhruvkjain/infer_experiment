"""Compare baseline chunked reference vs full-prompt independent reference."""
from __future__ import annotations

import sys
from argparse import Namespace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.practice import BaselineEngine, Context, build_inputs, load_model

torch.set_num_threads(2)
model, device, eos_id, max_active = load_model(Namespace(tiny=True))
context = Context(model, device, eos_id, max_active)
rows = build_inputs(Namespace(tiny=True, public_inputs=None))["burst"]
ref = {}
for r in rows:
    out = model(input_ids=torch.tensor([r["prompt_ids"]]), use_cache=True)
    cache = out.past_key_values
    toks = [int(torch.argmax(out.logits[0, -1]))]
    for _ in range(r["output_tokens"] - 1):
        out = model(input_ids=torch.tensor([[toks[-1]]]), past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        toks.append(int(torch.argmax(out.logits[0, -1])))
    ref[r["request_id"]] = toks

baseline = BaselineEngine(context)
got = {r["request_id"]: [] for r in rows}
pending = sorted(rows, key=lambda r: r["arrival_ms"])
for step in range(400):
    arrivals = [r for r in pending if r["arrival_ms"] <= step * 10.0]
    pending = [r for r in pending if r["arrival_ms"] > step * 10.0]
    baseline.step(arrivals, lambda rid, tok: got[rid].append(tok))
    if sum(len(v) for v in got.values()) >= sum(r["output_tokens"] for r in rows):
        break
for r in rows:
    rid = r["request_id"]
    if got[rid] != ref[rid]:
        idx = next((i for i, (a, b) in enumerate(zip(got[rid], ref[rid])) if a != b), min(len(got[rid]), len(ref[rid])))
        print("BASELINE MISMATCH", rid, "at", idx, "got", got[rid][:idx+1], "ref", ref[rid][:idx+1])
print("done")
