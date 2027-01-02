"""Static-slot KV cache and chained block-hash prefix reuse.

Layout: [layers, 2 (k/v), slots, kv_heads, max_seq, head_dim] FP16, allocated
once per engine. Slots are never compacted. A gathered [B, kv_heads, L, D]
slice has the same strides as a Transformers DynamicCache concatenation.

When DECODE_CACHED_SCALED is on for FP16 GQA, a second FP32 pool `kv32` keeps the
same layout with `n_heads` instead of `n_kv` slots on the head axis: V cast to
FP32 and repeated per query head, K likewise and pre-multiplied by sqrt(scale).
Every write to `pool` (and slot copy) updates `kv32` in the same step.
"""

from __future__ import annotations

import math
from collections import OrderedDict

import torch

from . import config


class StaticKVCache:
    def __init__(self, model, max_slots: int, max_seq: int, device, dtype):
        cfg = model.config
        self.n_layers = int(cfg.num_hidden_layers)
        self.n_heads = int(cfg.num_attention_heads)
        self.n_kv = int(cfg.num_key_value_heads)
        self.groups = self.n_heads // self.n_kv
        self.head_dim = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads)
        self.max_seq = max_seq
        self.max_slots = max_slots
        # Zeroed, not empty: ragged batches gather past a row's own length, and a
        # NaN/Inf left in reused memory survives the attention mask (0 * NaN).
        self.pool = torch.zeros(
            (self.n_layers, 2, max_slots, self.n_kv, max_seq, self.head_dim),
            dtype=dtype,
            device=device,
        )
        self.kv32 = None
        self.k_factor = 1.0
        if config.DECODE_CACHED_SCALED and dtype == torch.float16 and self.groups > 1:
            attn0 = model.model.layers[0].self_attn
            scaling = float(getattr(attn0, "scaling", self.head_dim**-0.5))
            self.k_factor = math.sqrt(scaling)
            self.kv32 = torch.zeros(
                (self.n_layers, 2, max_slots, self.n_heads, max_seq, self.head_dim),
                dtype=torch.float32,
                device=device,
            )
        self.free: list[int] = list(range(max_slots))

    def alloc(self) -> int:
        return self.free.pop()

    def release(self, slot: int) -> None:
        self.free.append(slot)

    def write(self, layer: int, slot: int, pos: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Write [n_kv, q_len, head_dim] k/v into [slot, pos:pos+q_len]."""
        c = self.pool[layer]
        end = pos + k.shape[1]
        c[0, slot, :, pos:end, :] = k
        c[1, slot, :, pos:end, :] = v
        if self.kv32 is not None:
            d = self.kv32[layer]
            q_len = k.shape[1]
            for part, kv in ((0, k), (1, v)):
                dst = d[part, slot, :, pos:end, :]
                dst.view(self.n_kv, self.groups, q_len, self.head_dim).copy_(
                    kv.unsqueeze(1).expand(self.n_kv, self.groups, q_len, self.head_dim)
                )
            d[0, slot, :, pos:end, :].mul_(self.k_factor)

    def write_all(
        self,
        layer: int,
        b_idx: torch.Tensor,
        q_idx: torch.Tensor,
        slot_idx: torch.Tensor,
        pos_idx: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        """Scatter all valid [b, n_kv, q_max, head_dim] k/v in one kernel per tensor."""
        c = self.pool[layer]
        kb = k[b_idx, :, q_idx, :]
        vb = v[b_idx, :, q_idx, :]
        c[0, slot_idx, :, pos_idx, :] = kb
        c[1, slot_idx, :, pos_idx, :] = vb
        if self.kv32 is not None:
            d = self.kv32[layer]
            d[0, slot_idx, :, pos_idx, :] = kb.float().repeat_interleave(self.groups, dim=1).mul_(self.k_factor)
            d[1, slot_idx, :, pos_idx, :] = vb.float().repeat_interleave(self.groups, dim=1)

    def gather(self, layer: int, slots: torch.Tensor, upto: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return contiguous (K, V) of shape [B, n_kv, upto, head_dim]."""
        kv = self.pool[layer, :, slots, :, :upto, :]
        return kv[0], kv[1]

    def copy_slots(self, dst: int, src: int, start: int, end: int) -> None:
        self.pool[:, :, dst, :, start:end].copy_(self.pool[:, :, src, :, start:end])
        if self.kv32 is not None:
            self.kv32[:, :, dst, :, start:end].copy_(self.kv32[:, :, src, :, start:end])


class PrefixCache:
    """Reuse prompt KV computed earlier in this replay, straight from the slot that holds it.

    Each full 128-token prompt block gets an id that stands for the block and all
    tokens before it, so equal ids mean equal KV at equal positions. `owners[id]`
    lists the slots holding that block. A block can be reused as soon as its chunk
    has run, also while its request is still active, because decoding only appends
    after the prompt. Slots of finished requests stay readable until they are needed.

    A finished prompt gets an id of its own together with its first token, so an
    exact repeat needs no forward at all.
    """

    def __init__(self, cache: StaticKVCache, enabled: bool = True):
        self.cache = cache
        self.enabled = enabled
        self.block = config.PREFIX_BLOCK
        self.ids: dict[tuple, int] = {}
        self.owners: dict[int, set[int]] = {}
        self.held: dict[int, set[int]] = {}  # slot -> ids it holds
        self.first_token: dict[int, int] = {}
        self.idle: OrderedDict[int, None] = OrderedDict()  # finished slots, oldest first
        self.block_hits = 0
        self.tokens_reused = 0

    def _id(self, parent: int, tokens: list[int], whole: bool) -> int:
        return self.ids.setdefault((parent, whole, tuple(tokens)), len(self.ids))

    def identify(self, prompt: list[int]) -> tuple[list[int], int]:
        """Return the ids of the prompt's full blocks and of the whole prompt."""
        if not self.enabled:
            return [], -1
        blocks: list[int] = []
        parent = -1
        for end in range(self.block, len(prompt) + 1, self.block):
            parent = self._id(parent, prompt[end - self.block : end], False)
            blocks.append(parent)
        return blocks, self._id(parent, prompt[len(blocks) * self.block :], True)

    def find(self, blocks: list[int], whole: int, length: int) -> tuple[int | None, int]:
        """Return (slot, tokens) for the longest usable prefix of a prompt.

        The result is the whole prompt, or stops at a chunk boundary with at least
        one token left, so that the last chunk keeps its shape and gives the logits.
        """
        if self.owners.get(whole):
            slot, matched = next(iter(self.owners[whole])), length
        else:
            slot, n = None, 0
            for n, block in enumerate(blocks[: (length - 1) // self.block], 1):
                if not self.owners.get(block):
                    n -= 1
                    break
                slot = next(iter(self.owners[block]))
            matched = n * self.block
        if slot in self.idle:
            self.idle.move_to_end(slot)
        return slot, matched

    def record(self, slot: int, ids: list[int]) -> None:
        for i in ids:
            self.owners.setdefault(i, set()).add(slot)
            self.held.setdefault(slot, set()).add(i)

    def copy(self, src: int, dst: int, start: int, end: int) -> None:
        self.cache.copy_slots(dst, src, start, end)
        self.tokens_reused += end - start
        self.block_hits += (end - start) // self.block

    def take_slot(self) -> int:
        """A free slot, or else the finished slot that was used longest ago."""
        if self.cache.free:
            return self.cache.alloc()
        slot, _ = self.idle.popitem(last=False)
        for i in self.held.pop(slot, ()):
            self.owners[i].discard(slot)
        return slot

    def finish(self, slot: int) -> None:
        if self.held.get(slot):
            self.idle[slot] = None
        else:
            self.cache.release(slot)
