"""Trace first token mismatch on tiny CPU model."""

from __future__ import annotations

import sys
from argparse import Namespace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.practice import Context, build_inputs, load_model, warmup
import submission

torch.set_num_threads(2)
model, device, eos_id, max_active = load_model(Namespace(tiny=True))
context = Context(model, device, eos_id, max_active)
rows = build_inputs(Namespace(tiny=True, public_inputs=None))["burst"]

# Independent per-request reference: full prompt then one token at a time.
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

warmup(context, lambda ctx: submission.make_engine(ctx, "optimized"))
eng = submission.make_engine(context, "optimized")
pending = sorted(rows, key=lambda r: r["arrival_ms"])
got = {r["request_id"]: [] for r in rows}
step = 0
first_bad = None
while sum(len(v) for v in got.values()) < sum(r["output_tokens"] for r in rows) and step < 400:
    arrivals = [r for r in pending if r["arrival_ms"] <= step * 10.0]
    pending = [r for r in pending if r["arrival_ms"] > step * 10.0]
    snapshot = {rid: (st.kv_len, len(st.tokens), st.slot) for rid, st in eng.active.items()}
    plan = None
    def emit(rid, tok):
        global first_bad
        pos = len(got[rid])
        got[rid].append(tok)
        if first_bad is None and tok != ref[rid][pos]:
            first_bad = (step, rid, pos, tok, ref[rid][pos], snapshot)
    eng.step(arrivals, emit)
    step += 1

print("steps", step, "first_bad", first_bad)
for r in rows:
    rid = r["request_id"]
    if got[rid] != ref[rid]:
        idx = next((i for i, (a, b) in enumerate(zip(got[rid], ref[rid])) if a != b), min(len(got[rid]), len(ref[rid])))
        print(rid, "first mismatch at", idx, "got", got[rid][:idx+1], "ref", ref[rid][:idx+1])
