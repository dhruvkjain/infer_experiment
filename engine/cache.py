"""Static-slot KV cache and chained block-hash prefix reuse.

Layout: [layers, 2 (k/v), slots, kv_heads, max_seq, head_dim] FP16, allocated
once per engine. Slots are never compacted. A gathered [B, kv_heads, L, D]
slice has the same strides as a Transformers DynamicCache concatenation.
"""

from __future__ import annotations

from collections import OrderedDict

import torch

from . import config


class StaticKVCache:
    def __init__(self, model, max_slots: int, max_seq: int, device, dtype):
        cfg = model.config
        self.n_layers = int(cfg.num_hidden_layers)
        self.n_kv = int(cfg.num_key_value_heads)
        self.head_dim = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads)
        self.max_seq = max_seq
        self.max_slots = max_slots
        self.pool = torch.empty(
            (self.n_layers, 2, max_slots, self.n_kv, max_seq, self.head_dim),
            dtype=dtype,
            device=device,
        )
        self.free: list[int] = list(range(max_slots))
        self.lengths: list[int] = [0] * max_slots

    def alloc(self) -> int:
        return self.free.pop()

    def release(self, slot: int) -> None:
        self.lengths[slot] = 0
        self.free.append(slot)

    def write(self, layer: int, slot: int, pos: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Write [n_kv, q_len, head_dim] k/v into [slot, pos:pos+q_len]."""
        c = self.pool[layer]
        end = pos + k.shape[1]
        c[0, slot, :, pos:end, :] = k
        c[1, slot, :, pos:end, :] = v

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

    def gather(self, layer: int, slots: torch.Tensor, upto: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return contiguous (K, V) of shape [B, n_kv, upto, head_dim]."""
        kv = self.pool[layer, :, slots, :, :upto, :]
        return kv[0], kv[1]

    def copy_slots(self, dst: int, src: int, length: int) -> None:
        self.pool[:, :, dst, :, :length, :].copy_(self.pool[:, :, src, :, :length, :])
        self.lengths[dst] = length


class PrefixCache:
    """Immutable prefix slots indexed by chained 64-token block hashes.

    A key is (parent_key, tuple(block_token_ids)). KV for a cached block only
    depends on the exact preceding tokens and their absolute positions, so
    copying it into a fresh slot preserves exact causal attention.
    """

    def __init__(self, cache: StaticKVCache, enabled: bool = True):
        self.cache = cache
        self.enabled = enabled
        self.block = config.PREFIX_BLOCK
        self.max_slots = config.PREFIX_SLOTS
        self.entries: dict[tuple, tuple[int, int]] = {}
        self.slots: OrderedDict[int, None] = OrderedDict()
        self.blocks_registered = 0
        self.block_hits = 0
        self.tokens_reused = 0

    def _evict(self, slot: int) -> None:
        self.entries = {k: v for k, v in self.entries.items() if v[0] != slot}
        self.slots.pop(slot, None)

    def evict_lru(self) -> int | None:
        if not self.slots:
            return None
        slot = next(iter(self.slots))
        self._evict(slot)
        return slot

    def match(self, prompt: list[int]) -> tuple[int | None, int]:
        """Return (prefix_slot, matched_tokens) for the longest cached chain."""
        if not self.enabled or len(prompt) < self.block:
            return None, 0
        parent = None
        best_slot = None
        matched = 0
        for start in range(0, len(prompt) - self.block + 1, self.block):
            key = (parent, tuple(prompt[start : start + self.block]))
            ent = self.entries.get(key)
            if ent is None:
                break
            best_slot, matched = ent
            parent = key
        if best_slot is None:
            return None, 0
        # Leave at least one prompt token to forward so the first-token logits
        # come directly from the model.
        return best_slot, min(matched, len(prompt) - 1)

    def copy_prefix(self, src_slot: int, dst_slot: int, length: int) -> None:
        self.cache.copy_slots(dst_slot, src_slot, length)
        self.tokens_reused += length
        self.block_hits += length // self.block

    def register(self, src_slot: int, prompt: list[int]) -> None:
        """Promote prompt KV blocks from a finishing slot into a prefix slot."""
        if not self.enabled:
            return
        n_blocks = min(len(prompt) // self.block, self.cache.max_seq // self.block)
        if n_blocks == 0:
            return
        n_tokens = n_blocks * self.block
        if n_tokens >= len(prompt):
            n_tokens = len(prompt) - 1
            n_blocks = n_tokens // self.block
        if n_blocks == 0:
            return
        dest = None
        if self.max_slots > 0 and len(self.slots) >= self.max_slots and self.slots:
            dest = next(iter(self.slots))
            self._evict(dest)
        elif self.cache.free:
            dest = self.cache.free.pop()
        if dest is None:
            return
        self.cache.copy_slots(dest, src_slot, n_tokens)
        parent = None
        for b in range(n_blocks):
            start = b * self.block
            key = (parent, tuple(prompt[start : start + self.block]))
            if key not in self.entries:
                self.entries[key] = (dest, start + self.block)
                self.blocks_registered += 1
            parent = key
        self.slots[dest] = None
        self.slots.move_to_end(dest)
