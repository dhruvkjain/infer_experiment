"""Find which single operations change bits when requests are batched.

    python benchmark/op_invariance.py --public-inputs public-inputs.json

Captures the real inputs of every linear layer and attention call from
one-request reference forwards (8 requests, a middle prefill chunk, a first
chunk and a decode step), reruns each op on batched inputs, and prints the
fraction of rows that stay bitwise identical to the one-request result.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers.integrations.sdpa_attention import repeat_kv

from benchmark.practice import build_inputs, load_model

real_sdpa = F.scaled_dot_product_attention


def capture(model, ids, cache, layers):
    """Run one reference forward and return {op: [inputs]} plus the cache."""
    got, hooks, calls = {}, [], []
    names = {}
    for l in layers:
        a, m = model.model.layers[l].self_attn, model.model.layers[l].mlp
        for n, mod in (("q_proj", a.q_proj), ("k_proj", a.k_proj), ("v_proj", a.v_proj), ("o_proj", a.o_proj),
                       ("gate_proj", m.gate_proj), ("up_proj", m.up_proj), ("down_proj", m.down_proj)):
            names[mod] = (n, l)
    names[model.lm_head] = ("lm_head", 0)
    for mod in names:
        hooks.append(mod.register_forward_hook(lambda m, i, o: got.__setitem__(names[m], (m, i[0].clone()))))

    def spy(q, k, v, **kw):
        calls.append((q.clone(), k.clone(), v.clone(), kw))
        return real_sdpa(q, k, v, **kw)

    F.scaled_dot_product_attention = torch.nn.functional.scaled_dot_product_attention = spy
    try:
        out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    finally:
        F.scaled_dot_product_attention = torch.nn.functional.scaled_dot_product_attention = real_sdpa
        for h in hooks:
            h.remove()
    return got, [calls[l] for l in layers], out.past_key_values


def same(a, b):
    return (a == b).flatten(1).all(1).float().mean().item()


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--public-inputs", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tiny", action="store_true")
    args = ap.parse_args()
    model, device, _, _ = load_model(args)
    n_layers = len(model.model.layers)
    layers = sorted({0, n_layers // 2, n_layers - 1})
    prompts = [r["prompt_ids"] for r in build_inputs(args)["pressure"] if not r.get("steady")][:8]
    caps = {"first": [], "chunk": [], "decode": []}
    for i, p in enumerate(prompts):
        c = None
        a, s, c = capture(model, torch.tensor([p[:128]], device=device), c, layers)
        caps["first"].append((a, s))
        a, s, c = capture(model, torch.tensor([p[128:256]], device=device), c, layers)
        caps["chunk"].append((a, s))
        # Different lengths per request, so decode batches are ragged.
        c = model(input_ids=torch.tensor([p[256:260 + 3 * i]], device=device), past_key_values=c, use_cache=True).past_key_values
        a, s, c = capture(model, torch.tensor([[p[260 + 3 * i]]], device=device), c, layers)
        caps["decode"].append((a, s))

    print("LINEAR rows identical to one-request result, by batch size")
    for phase, rows in caps.items():
        for op in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head"):
            keys = [k for k in rows[0][0] if k[0] == op]
            cells = []
            for b in (2, 3, 4, 8):
                r = []
                for k in keys:
                    mod = rows[0][0][k][0]
                    xs = [x[0][k][1] for x in rows]
                    for g in range(0, 8 - b + 1, b):
                        r.append(same(mod(torch.cat(xs[g:g + b])), torch.cat([mod(x) for x in xs[g:g + b]])))
                cells.append(f"b{b} {sum(r) / len(r):.2f}")
            extra = ""
            if op == "lm_head" and phase != "decode":
                mod = rows[0][0][keys[0]][0]
                xs = [x[0][keys[0]][1] for x in rows]
                extra = f" last-row-only {sum(same(mod(x[:, -1:]), mod(x)[:, -1:]) for x in xs) / 8:.2f}"
            print(f"  {phase:6s} {op:9s}", *cells, extra, flush=True)

    print("ATTENTION rows identical to the reference call")
    kinds = {"auto": None, "math": SDPBackend.MATH, "efficient": SDPBackend.EFFICIENT_ATTENTION}

    def run(kind, *a, **kw):
        try:
            if kinds[kind] is None:
                return real_sdpa(*a, **kw)
            with sdpa_kernel(kinds[kind]):
                return real_sdpa(*a, **kw)
        except RuntimeError:
            return None

    for phase, rows in caps.items():
        kw = rows[0][1][0][3]
        print(f"  {phase}: reference uses gqa={kw.get('enable_gqa', False)} mask={kw.get('attn_mask') is not None} causal={kw.get('is_causal')}")
        res = {}
        for li in range(len(layers)):
            calls = [r[1][li] for r in rows]
            ref = [real_sdpa(q, k, v, **c) for q, k, v, c in calls]
            scale = calls[0][3].get("scale")
            heads = calls[0][0].shape[1]
            smax = max(k.shape[2] for _, k, _, _ in calls)
            for b in (1, 2, 4, 8):
                for g in range(0, 8, b):
                    grp, want = calls[g:g + b], torch.cat(ref[g:g + b])
                    q = torch.cat([c[0] for c in grp])
                    ql = q.shape[2]
                    for pad in ("tight", "max"):
                        s = max(c[1].shape[2] for c in grp) if pad == "tight" else smax
                        k, v = (torch.cat([F.pad(c[j], (0, 0, 0, s - c[j].shape[2])) for c in grp]) for j in (1, 2))
                        lens = torch.tensor([c[1].shape[2] for c in grp], device=q.device)
                        qpos = lens[:, None] - ql + torch.arange(ql, device=q.device)[None]
                        mask = (torch.arange(s, device=q.device)[None, None] <= qpos[:, :, None])[:, None]
                        g_ = heads // k.shape[1]
                        ek, ev = repeat_kv(k, g_), repeat_kv(v, g_)
                        for kind in kinds:
                            out = {f"mask+expand {kind}": run(kind, q, ek, ev, attn_mask=mask, scale=scale),
                                   f"mask+gqa {kind}": run(kind, q, k, v, attn_mask=mask, scale=scale, enable_gqa=True) if g_ > 1 else None}
                            if bool((lens == s).all()) and (ql == 1 or ql == s):
                                out[f"nomask+gqa {kind}"] = run(kind, q, k, v, scale=scale, is_causal=ql > 1, enable_gqa=True) if g_ > 1 else None
                                out[f"nomask+expand {kind}"] = run(kind, q, ek, ev, scale=scale, is_causal=ql > 1)
                            for name, o in out.items():
                                if o is not None:
                                    res.setdefault((name, pad), {}).setdefault(b, []).append(same(o, want))
        for (name, pad), cells in sorted(res.items()):
            print(f"    {name:24s} pad {pad:5s}", *[f"b{b} {sum(r) / len(r):.2f}" for b, r in cells.items()], flush=True)
    print("OPSDONE")


if __name__ == "__main__":
    main()
