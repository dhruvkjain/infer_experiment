"""Batched exact forward over the target's own Qwen2 modules.

Every linear, RMSNorm, RoPE and SDPA call uses the same operations and weights
as Transformers' Qwen2ForCausalLM. The only differences are (1) K/V come from
our static slot cache instead of DynamicCache concatenation and (2) lm_head is
evaluated on the few positions that actually need logits.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers.integrations.sdpa_attention import repeat_kv
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from . import config
from .cache import StaticKVCache
from .graphs import exact_forward


@dataclass(slots=True)
class Job:
    slot: int
    pos: int
    input_ids: list[int]
    need_logits: bool = True


@torch.inference_mode()
def _prepare(model, cache: StaticKVCache, jobs: list[Job]) -> dict:
    device = cache.pool.device
    b = len(jobs)
    q_lens = [len(j.input_ids) for j in jobs]
    q_max = max(q_lens)
    s_max = max(j.pos + q_lens[i] for i, j in enumerate(jobs))

    use_causal_skip = (q_max == 1 and all(j.pos + 1 == s_max for j in jobs)) or (
        q_max > 1
        and all(j.pos == 0 and q_lens[i] == q_max for i, j in enumerate(jobs))
        and s_max == q_max
    )
    mask = None if use_causal_skip else torch.zeros((b, 1, q_max, s_max), dtype=torch.bool, device=device)
    write_b = write_q = write_slot = write_pos = None  # only used by the vectorized KV write
    if config.VEC_WRITE:
        flat_ids = [0] * (b * q_max)
        flat_pos = [0] * (b * q_max)
        wb: list[int] = []
        wq: list[int] = []
        ws: list[int] = []
        wp: list[int] = []
        for i, j in enumerate(jobs):
            n = q_lens[i]
            base = i * q_max
            flat_ids[base : base + n] = j.input_ids
            for q in range(n):
                p = j.pos + q
                flat_pos[base + q] = p
                wb.append(i)
                wq.append(q)
                ws.append(j.slot)
                wp.append(p)
        ids = torch.tensor(flat_ids, dtype=torch.long, device=device).view(b, q_max)
        pos_ids = torch.tensor(flat_pos, dtype=torch.long, device=device).view(b, q_max)
        slots = torch.tensor([j.slot for j in jobs], dtype=torch.long, device=device)
        write_b = torch.tensor(wb, dtype=torch.long, device=device)
        write_q = torch.tensor(wq, dtype=torch.long, device=device)
        write_slot = torch.tensor(ws, dtype=torch.long, device=device)
        write_pos = torch.tensor(wp, dtype=torch.long, device=device)
        if mask is not None:
            q_idx = torch.arange(q_max, device=device)
            kv_idx = torch.arange(s_max, device=device)
            qlens_t = torch.tensor(q_lens, dtype=torch.long, device=device)
            valid_q = q_idx[None, :] < qlens_t[:, None]
            mask = ((pos_ids[:, :, None] >= kv_idx[None, None, :]) & valid_q[:, :, None])[:, None, :, :]
    else:
        ids = torch.zeros((b, q_max), dtype=torch.long, device=device)
        pos_ids = torch.zeros((b, q_max), dtype=torch.long, device=device)
        slots = torch.empty(b, dtype=torch.long, device=device)
        key_positions = [torch.arange(j.pos, j.pos + q_lens[i], device=device) for i, j in enumerate(jobs)]
        kv_positions = [torch.arange(j.pos + q_lens[i], device=device) for i, j in enumerate(jobs)]
        for i, j in enumerate(jobs):
            n = q_lens[i]
            ids[i, :n] = torch.tensor(j.input_ids, dtype=torch.long, device=device)
            pos_ids[i, :n] = key_positions[i]
            slots[i] = j.slot
            if mask is not None:
                mask[i, 0, :n, : j.pos + n] = key_positions[i][:, None] >= kv_positions[i][None, :]

    hidden = model.model.embed_tokens(ids)
    cos, sin = model.model.rotary_emb(hidden, pos_ids)
    return {
        "b": b,
        "q_lens": q_lens,
        "q_max": q_max,
        "s_max": s_max,
        "mask": mask,
        "slots": slots,
        "write_b": write_b,
        "write_q": write_q,
        "write_slot": write_slot,
        "write_pos": write_pos,
        "hidden": hidden,
        "cos": cos,
        "sin": sin,
    }


@torch.inference_mode()
def _layer_step(model, cache: StaticKVCache, layer_idx: int, layer, state: dict) -> None:
    b = state["b"]
    q_max = state["q_max"]
    s_max = state["s_max"]
    mask = state["mask"]
    slots = state["slots"]
    hidden = state["hidden"]
    cos, sin = state["cos"], state["sin"]

    attn = layer.self_attn
    n_heads = int(model.config.num_attention_heads)
    n_groups = n_heads // cache.n_kv
    head_dim = cache.head_dim
    hidden_size = model.config.hidden_size

    normed = layer.input_layernorm(hidden)
    q = attn.q_proj(normed).view(b, q_max, n_heads, head_dim).transpose(1, 2)
    k = attn.k_proj(normed).view(b, q_max, cache.n_kv, head_dim).transpose(1, 2)
    v = attn.v_proj(normed).view(b, q_max, cache.n_kv, head_dim).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)

    if config.VEC_WRITE:
        cache.write_all(
            layer_idx, state["write_b"], state["write_q"], state["write_slot"], state["write_pos"], k, v
        )
    else:
        for i, job in enumerate(state["jobs"]):
            n = len(job.input_ids)
            cache.write(layer_idx, job.slot, job.pos, k[i, :, :n, :], v[i, :, :n, :])

    k_all, v_all = cache.gather(layer_idx, slots, s_max)
    # HF expands K/V explicitly whenever a mask is present; with no mask it
    # uses SDPA's enable_gqa. Both expand to the same [B, n_heads, S, D].
    if mask is not None or (config.GQA_EXPAND and not config.EXACT):
        k_all = repeat_kv(k_all, n_groups)
        v_all = repeat_kv(v_all, n_groups)
        gqa = False
    else:
        gqa = True
    attn_out = F.scaled_dot_product_attention(
        q,
        k_all,
        v_all,
        attn_mask=mask,
        dropout_p=0.0,
        scale=attn.scaling,
        is_causal=(mask is None and q_max > 1),
        enable_gqa=gqa,
    )
    attn_out = attn_out.transpose(1, 2).contiguous().view(b, q_max, hidden_size)
    hidden = hidden + attn.o_proj(attn_out)
    normed = layer.post_attention_layernorm(hidden)
    state["hidden"] = hidden + layer.mlp(normed)


@torch.inference_mode()
def _finish(model, jobs: list[Job], state: dict) -> list[tuple[int, int]]:
    hidden = model.model.norm(state["hidden"])
    device = hidden.device
    out_jobs = [i for i, j in enumerate(jobs) if j.need_logits]
    if not out_jobs:
        return []
    rows = torch.tensor(out_jobs, dtype=torch.long, device=device)
    cols = torch.tensor([state["q_lens"][i] - 1 for i in out_jobs], dtype=torch.long, device=device)
    logits = model.lm_head(hidden[rows, cols])
    picked = torch.argmax(logits, dim=-1).tolist()
    return [(i, int(tok)) for i, tok in zip(out_jobs, picked)]


@torch.inference_mode()
def exact_logits(model, cache: StaticKVCache, jobs: list[Job]) -> list[torch.Tensor | None]:
    """Next-token logits per job, bitwise equal to the one-request reference.

    Prompts run one request at a time in the reference's 128-token chunks, and
    lm_head sees the whole final chunk because its bits also depend on the row
    count. Prefill jobs must start on a 128-token boundary.
    """
    out: list[torch.Tensor | None] = [None] * len(jobs)
    decode = [i for i, j in enumerate(jobs) if len(j.input_ids) == 1 and j.pos > 0]
    if decode:
        logits = exact_forward(model, len(decode), 1).run(cache, [jobs[i] for i in decode])
        if logits is not None:
            for i, row in zip(decode, logits.clone()):
                out[i] = row
    for i, job in enumerate(jobs):
        if i in decode:
            continue
        n = len(job.input_ids)
        for start in range(0, n, config.FIXED_CHUNK):
            ids = job.input_ids[start : start + config.FIXED_CHUNK]
            wanted = job.need_logits and start + config.FIXED_CHUNK >= n
            chunk = Job(job.slot, job.pos + start, ids, wanted)
            if config.GRAPH_TAILS or len(ids) == config.FIXED_CHUNK or (len(ids) == 1 and chunk.pos > 0):
                logits = exact_forward(model, 1, len(ids)).run(cache, [chunk])
                if wanted:
                    out[i] = logits[0].clone()
                continue
            # Prompt tails without graphs.
            state = _prepare(model, cache, [chunk])
            state["jobs"] = [chunk]
            for layer_idx, layer in enumerate(model.model.layers):
                _layer_step(model, cache, layer_idx, layer, state)
            if wanted:
                out[i] = model.lm_head(model.model.norm(state["hidden"]))[0, -1]
    return out


@torch.inference_mode()
def batch_forward(
    model,
    cache: StaticKVCache,
    jobs: list[Job],
) -> list[tuple[int, int]]:
    """Run one batched forward for jobs and return (job_index, argmax_token_id).

    Each job's tokens are contiguous absolute positions starting at job.pos in
    its own KV slot. The returned logits are greedy argmax with lowest ID on
    ties (torch.argmax returns the first maximum).
    """
    if not jobs:
        return []
    if config.EXACT:
        logits = exact_logits(model, cache, jobs)
        rows = [i for i, j in enumerate(jobs) if j.need_logits]
        if not rows:
            return []
        picked = torch.argmax(torch.stack([logits[i] for i in rows]), dim=-1).tolist()
        return [(i, int(tok)) for i, tok in zip(rows, picked)]
    state = _prepare(model, cache, jobs)
    state["jobs"] = jobs
    for layer_idx, layer in enumerate(model.model.layers):
        _layer_step(model, cache, layer_idx, layer, state)
    return _finish(model, jobs, state)


def batch_forward_staged(model, cache: StaticKVCache, jobs: list[Job], split_layer: int):
    """Yield after `split_layer` layers, then finish and return argmax results.

    Used by layer-level yielding: a decode forward can execute between the two
    halves of a prefill forward. Decode and prefill jobs occupy disjoint KV
    slots, so the interleaved decode forward cannot perturb the prefill's
    hidden state or its cached K/V.
    """
    if config.EXACT and (len(jobs) != 1 or len(jobs[0].input_ids) > config.FIXED_CHUNK):
        yield  # several reference chunks: decode first, then run them whole
        return batch_forward(model, cache, jobs)
    with torch.inference_mode():
        state = _prepare(model, cache, jobs)
        state["jobs"] = jobs
        layers = model.model.layers
        split = max(1, min(len(layers) - 1, int(split_layer)))
        for layer_idx in range(split):
            _layer_step(model, cache, layer_idx, layers[layer_idx], state)
        yield
        for layer_idx in range(split, len(layers)):
            _layer_step(model, cache, layer_idx, layers[layer_idx], state)
        if config.EXACT:
            if not jobs[0].need_logits:
                return []
            return [(0, int(model.lm_head(model.model.norm(state["hidden"]))[0, -1].argmax()))]
        return _finish(model, jobs, state)
