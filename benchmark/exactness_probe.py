"""Find which batch shapes change logits relative to the one-request reference.

    python benchmark/exactness_probe.py --public-inputs public-inputs.json

Every variant is teacher-forced with the reference tokens, so one flipped token
does not hide later ones. "ulp" is one FP16 step at the size of the top logit.
A token can flip when a variant moves the top-2 margin by at least the margin.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.practice import build_inputs, load_model
from engine import config
from engine.cache import StaticKVCache
from engine.forward import Job, _layer_step, _prepare, exact_logits

CHUNK = 128


@torch.inference_mode()
def reference(model, device, prompt, n_out):
    """Reference shape: one request, 128-token chunks, one-token decodes."""
    cache, rows, toks = None, [], []
    for s in range(0, len(prompt), CHUNK):
        out = model(input_ids=torch.tensor([prompt[s:s + CHUNK]], device=device), past_key_values=cache, use_cache=True)
        cache = out.past_key_values
    for _ in range(n_out):
        rows.append(out.logits[0, -1].clone())
        toks.append(int(rows[-1].argmax()))
        if len(toks) < n_out:
            out = model(input_ids=torch.tensor([[toks[-1]]], device=device), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
    kv = [(l.keys[0, :, :len(prompt)].clone(), l.values[0, :, :len(prompt)].clone()) for l in cache.layers]
    return {"prompt": prompt, "logits": torch.stack(rows), "tokens": toks, "kv": kv}


@torch.inference_mode()
def logits_of(model, cache, jobs):
    if config.EXACT:
        return torch.stack(exact_logits(model, cache, jobs))
    state = _prepare(model, cache, jobs)
    state["jobs"] = jobs
    for i, layer in enumerate(model.model.layers):
        _layer_step(model, cache, i, layer, state)
    hidden = model.model.norm(state["hidden"])
    last = torch.tensor([len(j.input_ids) - 1 for j in jobs], device=hidden.device)
    return model.lm_head(hidden[torch.arange(len(jobs), device=hidden.device), last])


def run_variant(model, cache, refs, prefill, batch):
    """prefill: 'solo' (one row, 128 chunks), 'pack' (rows padded together), 'long' (one row, 512 chunks)."""
    kv_same, kv_n, got = 0, 0, []
    for g in range(0, len(refs), batch):
        group = refs[g:g + batch]
        first = [None] * len(group)
        step = 512 if prefill == "long" else CHUNK
        if prefill == "pack":
            for s in range(0, max(len(r["prompt"]) for r in group), step):
                rows = [(i, r) for i, r in enumerate(group) if s < len(r["prompt"])]
                out = logits_of(model, cache, [Job(i, s, r["prompt"][s:s + step]) for i, r in rows])
                for (i, r), row in zip(rows, out):
                    if s + step >= len(r["prompt"]):
                        first[i] = row
        else:
            for i, r in enumerate(group):
                for s in range(0, len(r["prompt"]), step):
                    first[i] = logits_of(model, cache, [Job(i, s, r["prompt"][s:s + step])])[0]
        for i, r in enumerate(group):
            for l, (k, v) in enumerate(r["kv"]):
                for a, b in ((cache.pool[l, 0, i, :, :k.shape[1]], k), (cache.pool[l, 1, i, :, :k.shape[1]], v)):
                    kv_same += int((a == b).sum())
                    kv_n += a.numel()
        rows = [[f] for f in first]
        for t in range(len(group[0]["tokens"]) - 1):
            out = logits_of(model, cache, [Job(i, len(r["prompt"]) + t, [r["tokens"][t]]) for i, r in enumerate(group)])
            for i in range(len(group)):
                rows[i].append(out[i])
        got += [torch.stack(r) for r in rows]
    return torch.stack(got), kv_same / kv_n


def ulp_of(top):
    return torch.pow(2.0, torch.floor(torch.log2(top.abs().clamp_min(1.0))) - 10)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--public-inputs", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--lengths", default="37,64,128,200,256,300", help="prompt lengths; each is run on 8 topics")
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--variants", default="solo:1,solo:2,solo:4,solo:8,pack:8,long:8")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    model, device, _, _ = load_model(args)
    longest = [r["prompt_ids"] for r in build_inputs(args)["pressure"] if not r.get("steady")][:8]
    lengths = [int(x) for x in args.lengths.split(",")]
    # Mix lengths inside each group of 8 so batched rows are ragged, as in a real replay.
    prompts = [longest[i][:lengths[(i + g) % len(lengths)]] for g in range(len(lengths)) for i in range(8)]
    refs = [reference(model, device, p, args.tokens) for p in prompts]
    base = torch.stack([r["logits"] for r in refs]).float()
    want = torch.tensor([r["tokens"] for r in refs], device=device)
    top2 = base.topk(2, dim=-1).values
    margin = ((top2[..., 0] - top2[..., 1]) / ulp_of(top2[..., 0]))
    n = margin.numel()
    ties = {str(k): int((margin <= k).sum()) for k in (0, 1, 2, 4, 8)}
    print(f"reference: {len(refs)} prompts, {n} tokens; tokens with top-2 margin <= k ulp: {ties}", flush=True)
    report = {"tokens": n, "margins": ties, "variants": {}}
    cache = StaticKVCache(model, 8, config.MAX_SEQ, device, next(model.parameters()).dtype)
    for spec in args.variants.split(","):
        prefill, b = spec.split(":")
        got, kv = run_variant(model, cache, refs, prefill, int(b))
        same = (got == base.to(got.dtype)).all(-1).float().mean().item()
        g = got.float()
        i2 = base.topk(2, dim=-1).indices
        g2 = g.gather(-1, i2)
        moved = ((g2[..., 0] - g2[..., 1]) / ulp_of(top2[..., 0]) - margin).abs()
        flip = got.argmax(-1) != want
        q = [round(moved.flatten().quantile(p).item(), 1) for p in (0.5, 0.9, 0.99)]
        row = {"logits_identical": round(same, 4), "prompt_kv_identical": round(kv, 4), "margin_shift_ulp_p50_p90_p99": q,
               "margin_shift_ulp_max": round(moved.max().item(), 1), "flips": int(flip.sum()),
               "prompts_with_flip": int(flip.any(-1).sum()), "flip_margins_ulp": sorted(margin[flip].tolist())[-6:]}
        report["variants"][spec] = row
        print(f"{spec:8s} {json.dumps(row)}", flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
