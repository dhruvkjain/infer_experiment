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


@dataclass(slots=True)
class Job:
    slot: int
    pos: int
    input_ids: list[int]
    need_logits: bool = True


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

    device = cache.pool.device
    dtype = cache.pool.dtype
    b = len(jobs)
    q_lens = [len(j.input_ids) for j in jobs]
    q_max = max(q_lens)
    s_max = max(j.pos + q_lens[i] for i, j in enumerate(jobs))

    ids = torch.zeros((b, q_max), dtype=torch.long, device=device)
    pos_ids = torch.zeros((b, q_max), dtype=torch.long, device=device)
    use_causal_skip = (q_max == 1 and all(j.pos + 1 == s_max for j in jobs)) or (
        q_max > 1
        and all(j.pos == 0 and q_lens[i] == q_max for i, j in enumerate(jobs))
        and s_max == q_max
    )
    mask = None if use_causal_skip else torch.zeros((b, 1, q_max, s_max), dtype=torch.bool, device=device)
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

    layers = model.model.layers
    n_heads = int(model.config.num_attention_heads)
    n_groups = n_heads // cache.n_kv
    head_dim = cache.head_dim
    hidden_size = model.config.hidden_size
    hidden = model.model.embed_tokens(ids)
    cos, sin = model.model.rotary_emb(hidden, pos_ids)

    for layer_idx, layer in enumerate(layers):
        attn = layer.self_attn
        normed = layer.input_layernorm(hidden)
        q = attn.q_proj(normed).view(b, q_max, n_heads, head_dim).transpose(1, 2)
        k = attn.k_proj(normed).view(b, q_max, cache.n_kv, head_dim).transpose(1, 2)
        v = attn.v_proj(normed).view(b, q_max, cache.n_kv, head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        for i, j in enumerate(jobs):
            n = q_lens[i]
            cache.write(layer_idx, j.slot, j.pos, k[i, :, :n, :], v[i, :, :n, :])

        k_all, v_all = cache.gather(layer_idx, slots, s_max)
        # HF expands K/V explicitly whenever a mask is present; with no mask it
        # uses SDPA's enable_gqa. Both expand to the same [B, n_heads, S, D].
        if mask is not None or config.GQA_EXPAND:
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
        hidden = hidden + layer.mlp(normed)

    hidden = model.model.norm(hidden)
    out_jobs = [i for i, j in enumerate(jobs) if j.need_logits]
    if not out_jobs:
        return []
    rows = torch.tensor(out_jobs, dtype=torch.long, device=device)
    cols = torch.tensor([q_lens[i] - 1 for i in out_jobs], dtype=torch.long, device=device)
    logits = model.lm_head(hidden[rows, cols])
    picked = torch.argmax(logits, dim=-1).tolist()
    return [(i, int(tok)) for i, tok in zip(out_jobs, picked)]
