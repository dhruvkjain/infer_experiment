"""Exact forward with everything except attention recorded as CUDA graphs.

One exact decode forward launches a few thousand small kernels, and the host
needs longer to launch them than a T4 needs to run them. Norms, projections,
RoPE and MLP have fixed shapes, so they are recorded once per batch size and
replayed with one launch per layer. Attention stays eager because its length
changes with every token, and padding it would change the result.

A replay runs the same kernels with the same arguments, so the bits do not
change. Graphs hold no request state: they read and write fixed buffers that
every forward overwrites. They are built when the first engine is created, which
is before the clock starts, and are then shared by later engines.

The code between two attention calls is one segment: finish layer i, then
prepare layer i + 1. Without CUDA the segments simply run as normal code.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from transformers.integrations.sdpa_attention import repeat_kv
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from . import config

_built: dict[tuple[int, int, int, bool], "ExactForward"] = {}
_shared: dict[str, object] = {}  # capture stream and memory pool used by all graphs


def _per_row(mod, x):
    """One GEMM per request; always matches the reference, one launch per row."""
    return torch.cat([mod(row) for row in x.split(1)])


def _strided(mod, x):
    """One strided-batched GEMM whose [1, hidden] members keep the reference bits.

    A plain linear on the stacked [B, hidden] matrix makes cuBLAS pick another
    kernel, which rounds differently. Verified per layer type on the T4 with
    benchmark/op_invariance.py; k_proj, v_proj and lm_head do not match this way.
    """
    b = x.shape[0]
    weight = mod.weight.t().expand(b, -1, -1)
    if mod.bias is None:
        return torch.bmm(x, weight)
    return torch.baddbmm(mod.bias.expand(b, 1, -1), x, weight)


def _rms_norm(mod, x):
    """Qwen2RMSNorm with the mean reduced per request.

    CUDA changes the summation order of a reduction once it has four or more
    outputs, so a batched mean is not bit-identical to the one-request mean.
    """
    h = x.to(torch.float32)
    variance = torch.cat([row.mean(-1, keepdim=True) for row in h.pow(2).split(1)])
    h = h * torch.rsqrt(variance + mod.variance_epsilon)
    return mod.weight * h.to(x.dtype)


class ExactForward:
    """`b` requests with `q` new tokens each: b one-token decodes, or one full prompt chunk."""

    def __init__(self, model, b: int, q: int, capture: bool):
        assert b == 1 or q == 1
        self.model, self.b, self.q = model, b, q
        cfg = model.config
        self.layers = model.model.layers
        self.heads = int(cfg.num_attention_heads)
        self.n_kv = int(cfg.num_key_value_heads)
        weight = model.model.embed_tokens.weight
        dtype, device = weight.dtype, weight.device
        head_dim = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // self.heads)
        self.dtype = dtype
        self.head_dim = head_dim
        self.k_factor = math.sqrt(float(getattr(self.layers[0].self_attn, "scaling", head_dim**-0.5)))

        def buf(*shape, dtype=dtype):
            return torch.zeros(shape, dtype=dtype, device=device)

        self.inputs = buf(2, b, q, dtype=torch.long)  # token ids, positions
        self.hidden = buf(b, q, cfg.hidden_size)
        self.cos, self.sin = buf(b, q, head_dim), buf(b, q, head_dim)
        # Same memory layout as the reference's `view(...).transpose(1, 2)`.
        self.query = buf(b, q, self.heads, head_dim).transpose(1, 2)
        self.kv = buf(b, 2, self.n_kv, q, head_dim)
        self.attn = buf(b, q, self.heads * head_dim)
        self.attn_heads = self.attn.view(b, q, self.heads, head_dim).transpose(1, 2)
        self.logits = buf(b, model.lm_head.weight.shape[0])
        if b == 1:  # the reference's own modules
            self._norm = self._wide = self._row = lambda mod, x: mod(x)
        else:
            self._norm, self._wide, self._row = _rms_norm, _strided, _per_row

        n = len(self.layers)
        segments = [self._first] + [lambda i=i: self._between(i) for i in range(n - 1)] + [self._last]
        self.segments = [self._capture(s) for s in segments] if capture else segments

    @staticmethod
    def _capture(segment):
        if not _shared:
            _shared.update(stream=torch.cuda.Stream(), pool=torch.cuda.graph_pool_handle())
        torch.cuda.synchronize()
        with torch.cuda.stream(_shared["stream"]):
            segment()  # lets cuBLAS set itself up on this stream before recording
        graph = torch.cuda.CUDAGraph()
        # All results go to buffers allocated outside, so graphs can share one pool.
        with torch.cuda.graph(graph, pool=_shared["pool"], stream=_shared["stream"]):
            segment()
        return graph.replay

    def _prepare_layer(self, layer, hidden):
        attn, b, q = layer.self_attn, self.b, self.q
        x = self._norm(layer.input_layernorm, hidden)
        query = self._wide(attn.q_proj, x).view(b, q, self.heads, -1).transpose(1, 2)
        k = self._row(attn.k_proj, x).view(b, q, self.n_kv, -1).transpose(1, 2)
        v = self._row(attn.v_proj, x).view(b, q, self.n_kv, -1).transpose(1, 2)
        query, k = apply_rotary_pos_emb(query, k, self.cos, self.sin)
        self.query.copy_(query)
        self.kv[:, 0].copy_(k)
        self.kv[:, 1].copy_(v)

    def _finish_layer(self, layer):
        mlp = layer.mlp
        hidden = self.hidden + self._wide(layer.self_attn.o_proj, self.attn)
        x = self._norm(layer.post_attention_layernorm, hidden)
        x = mlp.act_fn(self._wide(mlp.gate_proj, x)) * self._wide(mlp.up_proj, x)
        return hidden + self._wide(mlp.down_proj, x)

    def _first(self):
        hidden = self.model.model.embed_tokens(self.inputs[0])
        cos, sin = self.model.model.rotary_emb(hidden, self.inputs[1])
        self.hidden.copy_(hidden)
        self.cos.copy_(cos)
        self.sin.copy_(sin)
        self._prepare_layer(self.layers[0], hidden)

    def _between(self, i):
        hidden = self._finish_layer(self.layers[i])
        self.hidden.copy_(hidden)
        self._prepare_layer(self.layers[i + 1], hidden)

    def _last(self):
        hidden = self._norm(self.model.model.norm, self._finish_layer(self.layers[-1]))
        # A chunk's lm_head sees all its rows, because its bits depend on the row count.
        self.logits.copy_(self._row(self.model.lm_head, hidden)[:, -1])

    @torch.inference_mode()
    def run(self, cache, jobs) -> torch.Tensor | None:
        """Advance `jobs` and return their next-token logits [b, vocab], or None if not needed."""
        q, pool = self.q, cache.pool
        kv32_pool, k_factor = cache.kv32, self.k_factor
        self.inputs.copy_(torch.tensor([[j.input_ids for j in jobs], [list(range(j.pos, j.pos + q)) for j in jobs]]))
        ends = [j.pos + q for j in jobs]
        # Single-token queries have no mask and run SDPA's FP32 math path on the
        # T4 (GQA). cached_scaled runs those same FP32 matmuls directly on kv32
        # (pre-scaled FP32 K, FP32 V, repeated per head), skipping SDPA's casts
        # and GQA copies; each row keeps its own unpadded length `end`.
        fast = kv32_pool is not None and q == 1
        src = kv32_pool if fast else pool
        # keys[r][layer] and values[r][layer] are request r's cached K/V, unpadded.
        keys = [src[:, 0, j.slot : j.slot + 1, :, :end].unbind(0) for j, end in zip(jobs, ends)]
        values = [src[:, 1, j.slot : j.slot + 1, :, :end].unbind(0) for j, end in zip(jobs, ends)]
        if self.b == 1:
            job, new_kv = jobs[0], self.kv[0]
            targets = pool[:, :, job.slot, :, job.pos : ends[0]].unbind(0)
        else:
            new_kv = self.kv[:, :, :, 0]
            slots = torch.tensor([j.slot for j in jobs], device=pool.device)
            pos = torch.tensor([j.pos for j in jobs], device=pool.device)
        # Attention arguments as Transformers chooses them: no mask for the first chunk
        # and for single tokens, otherwise a boolean mask with explicitly repeated K/V.
        mask, groups = None, self.heads // self.n_kv
        if q > 1 and jobs[0].pos > 0:
            mask = (self.inputs[1][0][:, None] >= torch.arange(ends[0], device=pool.device))[None, None]
        need_logits = any(j.need_logits for j in jobs)
        last = len(self.layers) - 1
        for i, layer in enumerate(self.layers):
            self.segments[i]()
            if self.b == 1:
                targets[i].copy_(new_kv)
            else:
                pool[i][:, slots, :, pos] = new_kv
            if kv32_pool is not None:
                if self.b == 1:
                    # Cast FP16 -> FP32 and repeat K/V per query head in one copy_,
                    # then scale K in place: 2 kernels, no temporary tensors.
                    hd = self.head_dim
                    dst32 = kv32_pool[i, :, job.slot, :, job.pos : ends[0], :]
                    dst32.view(2, self.n_kv, groups, q, hd).copy_(
                        new_kv.unsqueeze(2).expand(2, self.n_kv, groups, q, hd)
                    )
                    dst32[0].mul_(k_factor)
                else:
                    kv32 = self.kv.float()
                    kv32[:, 0].mul_(k_factor)
                    kv32_pool[i][:, slots, :, pos] = kv32.repeat_interleave(groups, dim=2)[:, :, :, 0]
            if i == last and not need_logits:
                return None  # the last layer's K/V are stored; nothing else is needed
            rows = []
            if fast:
                q32 = self.query.float() * k_factor  # one cast+scale for all rows
                for r in range(self.b):
                    w = torch.matmul(q32[r : r + 1], keys[r][i].transpose(-2, -1)).softmax(-1)
                    rows.append(torch.matmul(w, values[r][i]).to(self.dtype))
            else:
                for r in range(self.b):
                    k, v = keys[r][i], values[r][i]
                    if mask is not None:
                        k, v = repeat_kv(k, groups), repeat_kv(v, groups)
                    rows.append(
                        F.scaled_dot_product_attention(
                            self.query[r : r + 1], k, v, attn_mask=mask, scale=layer.self_attn.scaling,
                            is_causal=mask is None and q > 1, enable_gqa=mask is None and groups > 1,
                        )
                    )
            if self.b == 1:
                self.attn_heads.copy_(rows[0])
            else:
                torch.cat(rows, out=self.attn_heads)
        self.segments[-1]()
        return self.logits


@torch.inference_mode()
def exact_forward(model, b: int, q: int) -> ExactForward:
    capture = config.GRAPHS and next(model.parameters()).is_cuda
    key = (id(model), b, q, capture)
    if key not in _built:
        _built[key] = ExactForward(model, b, q, capture)
    return _built[key]


def build_all(model, max_active: int) -> None:
    """Record every shape an engine can need, so that nothing is recorded while serving."""
    for b in range(1, max_active + 1):
        exact_forward(model, b, 1)
    tails = range(2, config.FIXED_CHUNK) if config.GRAPH_TAILS else ()
    for q in (config.FIXED_CHUNK, *tails):
        exact_forward(model, 1, q)
