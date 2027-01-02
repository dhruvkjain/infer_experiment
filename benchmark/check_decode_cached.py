"""Verify the cached_scaled FP32 decode path and its KV mirror, bit for bit.

CPU (FP16 math SDPA emulates the T4's FP32 math fallback):

    python benchmark/check_decode_cached.py --device cpu

On the T4 (default SDPA dispatch, exactly as Transformers calls it):

    python benchmark/check_decode_cached.py --device cuda --sweep --seeds 5
    python benchmark/check_decode_cached.py --device cuda --sweep --real   # real Qwen2.5-1.5B weights

--sweep checks every KV length 1..MAX_SEQ-1 against F.scaled_dot_product_attention.
--real uses Qwen/Qwen2.5-1.5B instead of a random tiny model with the same head geometry.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import config
from engine.cache import StaticKVCache
from engine.forward import Job, batch_forward, exact_logits


def tiny_model(device, dtype):
    torch.manual_seed(7)
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(
        vocab_size=512, hidden_size=12 * 128, intermediate_size=512,
        num_hidden_layers=3, num_attention_heads=12, num_key_value_heads=2,
        head_dim=128, max_position_embeddings=2048, attn_implementation="sdpa",
    )
    model = Qwen2ForCausalLM(cfg).to(dtype=dtype)
    if device == "cuda":
        model = model.to("cuda")
    return model.eval()


def reference_ctx(device: str):
    # On CPU default SDPA uses the flash-CPU kernel; the T4 runs the math backend.
    return sdpa_kernel(SDPBackend.MATH) if device == "cpu" else nullcontext()


def check_kv32_sync(cache: StaticKVCache, lengths: dict[int, int]) -> None:
    if cache.kv32 is None:
        return  # only allocated for FP16 GQA
    groups = cache.groups
    for layer in range(cache.n_layers):
        for slot, n in lengths.items():
            if n <= 0:
                continue
            k, v = cache.pool[layer, 0, slot, :, :n], cache.pool[layer, 1, slot, :, :n]
            want_k = k.float().repeat_interleave(groups, dim=0) * cache.k_factor
            want_v = v.float().repeat_interleave(groups, dim=0)
            assert torch.equal(cache.kv32[layer, 0, slot, :, :n], want_k), f"K layer={layer} slot={slot} n={n}"
            assert torch.equal(cache.kv32[layer, 1, slot, :, :n], want_v), f"V layer={layer} slot={slot} n={n}"


@torch.inference_mode()
def check_sweep(cache: StaticKVCache, max_len: int, seeds: int) -> None:
    """Every length 1..max_len against default SDPA, reading through kv32 slices."""
    head_dim, n_kv, n_heads = cache.head_dim, cache.n_kv, cache.n_heads
    dev, dt, scale = cache.pool.device, cache.pool.dtype, cache.head_dim**-0.5
    bad = 0
    for seed in range(seeds):
        torch.manual_seed(1000 * seed + 99)
        for length in range(1, max_len + 1):
            q = torch.randn((1, 1, n_heads, head_dim), device=dev).to(dt).transpose(1, 2)
            k = torch.randn((1, n_kv, length, head_dim), device=dev).to(dt)
            v = torch.randn((1, n_kv, length, head_dim), device=dev).to(dt)
            ref = F.scaled_dot_product_attention(q, k, v, scale=scale, enable_gqa=True)
            cache.write(0, 0, 0, k[0], v[0])
            src = cache.kv32
            key = src[0, 0, 0:1, :, :length]
            value = src[0, 1, 0:1, :, :length]
            q32 = q.float() * cache.k_factor
            w = torch.matmul(q32, key.transpose(-2, -1)).softmax(-1)
            got = torch.matmul(w, value).to(dt)
            bad += int(not torch.equal(ref, got))
    total = seeds * max_len
    print(f"cached_scaled sweep: {total - bad} of {total} lengths/seeds bit-identical to SDPA", flush=True)
    assert bad == 0, f"{bad} lengths/seeds differed from SDPA"


@torch.inference_mode()
def run_checks(device: str, args) -> None:
    if args.real:
        from argparse import Namespace
        from benchmark.practice import load_model

        model, _, _, _ = load_model(Namespace(tiny=False, device=device))
        max_seq = config.MAX_SEQ
    else:
        model = tiny_model(device, torch.float16)
        max_seq = 1024
    dtype = next(model.parameters()).dtype
    vocab = model.config.vocab_size
    n_layers = model.config.num_hidden_layers

    torch.manual_seed(11)
    old_exact, old_tails = config.EXACT, config.GRAPH_TAILS
    old_cached = config.DECODE_CACHED_SCALED
    config.EXACT = True
    config.GRAPH_TAILS = False  # also exercise _layer_step -> cache.write / write_all
    try:
        cache = StaticKVCache(model, 16, max_seq, device, dtype)
        if args.sweep:
            with reference_ctx(device):
                check_sweep(cache, min(config.MAX_SEQ - 1, max_seq - 1), args.seeds)

        lengths: dict[int, int] = {}
        jobs = [
            Job(0, 0, torch.randint(1, vocab, (300,)).tolist(), True),
            Job(1, 0, torch.randint(1, vocab, (129,)).tolist(), True),
            Job(2, 0, torch.randint(1, vocab, (5,)).tolist(), True),
            Job(3, 0, [17], True),  # q_len == 1 at pos 0
        ]
        with reference_ctx(device):
            batch_forward(model, cache, jobs)
        for j in jobs:
            lengths[j.slot] = j.pos + len(j.input_ids)
        check_kv32_sync(cache, lengths)

        # need_logits=False (last-layer early return in ExactForward) and prompt tails.
        batch_forward(model, cache, [Job(0, 300, [23], False), Job(4, 0, [31] * 64, False)])
        lengths[0], lengths[4] = 301, 64
        tail = [int(t) for t in torch.randint(1, vocab, (100,)).tolist()]
        for s in range(0, len(tail), 128):
            part = tail[s : s + 128]
            batch_forward(model, cache, [Job(4, 64 + s, part, s + 128 >= len(tail))])
        lengths[4] = 164
        check_kv32_sync(cache, lengths)

        # Prefix copy into a reused slot.
        cache.copy_slots(5, 0, 0, 256)
        lengths[5] = 256
        batch_forward(model, cache, [Job(5, 256, [41] * 44, True)])
        lengths[5] = 300
        check_kv32_sync(cache, lengths)

        # Ragged decode batches (b = 1..8): fast path vs ExactForward's SDPA branch.
        with reference_ctx(device):
            for s, n in ((6, 77), (7, 193)):
                p = torch.randint(1, vocab, (n,)).tolist()
                batch_forward(model, cache, [Job(s, 0, p, True)])
                lengths[s] = n
        check_kv32_sync(cache, lengths)
        cur_lens = dict(lengths)
        for b in (1, 2, 4, 5, 8):
            active_rows = list(range(b))
            toks = torch.randint(1, vocab, (b,)).tolist()
            jobs = [Job(s, cur_lens[s], [t], True) for s, t in zip(active_rows, toks)]
            with reference_ctx(device):
                fast_logits = exact_logits(model, cache, jobs)
                saved_kv32 = cache.kv32
                try:
                    cache.kv32 = None  # force ExactForward's SDPA branch on the same pool
                    ref_logits = exact_logits(model, cache, jobs)
                finally:
                    cache.kv32 = saved_kv32
            for r, (a, b_log) in enumerate(zip(fast_logits, ref_logits)):
                assert torch.equal(a, b_log), f"logits differ from SDPA for batch row {r} (b={b})"
            for s in active_rows:
                cur_lens[s] += 1
                lengths[s] = cur_lens[s]
            check_kv32_sync(cache, lengths)

        # Free the test pool (4.4 GiB of kv32 on Qwen) before HF greedy runs so T4 peak stays low.
        del cache
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

        # End-to-end HF Qwen2 forward (DynamicCache) vs engine tokens, FP16.
        prompts = [
            torch.randint(1, vocab, (37,)).tolist(),
            torch.randint(1, vocab, (128,)).tolist(),
            torch.randint(1, vocab, (205,)).tolist(),
        ]
        for p in prompts:
            with reference_ctx(device):
                hf_out = model(input_ids=torch.tensor([p], device=device), use_cache=True)
                hf_cache = hf_out.past_key_values
                hf_toks = [int(hf_out.logits[0, -1].argmax())]
                for _ in range(15):
                    hf_out = model(
                        input_ids=torch.tensor([[hf_toks[-1]]], device=device),
                        past_key_values=hf_cache, use_cache=True,
                    )
                    hf_toks.append(int(hf_out.logits[0, -1].argmax()))
                del hf_out, hf_cache
            fresh = None
            for flag in (False, True):
                config.DECODE_CACHED_SCALED = flag
                fresh = None  # release previous iteration's pool before allocating the next
                if device == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                fresh = StaticKVCache(model, 16, max_seq, device, dtype)
                slot = 0
                with reference_ctx(device):
                    for s in range(0, len(p), config.FIXED_CHUNK):
                        part = p[s : s + config.FIXED_CHUNK]
                        out = exact_logits(model, fresh, [Job(slot, s, part, s + config.FIXED_CHUNK >= len(p))])
                    our_toks = [int(out[0].argmax())]
                    for t in range(15):
                        out = exact_logits(model, fresh, [Job(slot, len(p) + t, [our_toks[-1]], True)])
                        our_toks.append(int(out[0].argmax()))
                assert our_toks == hf_toks, f"HF {hf_toks} != engine {our_toks} (len {len(p)}, flag={flag})"
        print(f"ALL CHECKS PASSED on {device} ({dtype}, {n_layers} layers)")
    finally:
        config.EXACT, config.GRAPH_TAILS = old_exact, old_tails
        config.DECODE_CACHED_SCALED = old_cached


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--sweep", action="store_true", help="test every KV length 1..MAX_SEQ-1 against SDPA")
    ap.add_argument("--seeds", type=int, default=5, help="random seeds per length for --sweep")
    ap.add_argument("--real", action="store_true", help="load Qwen2.5-1.5B instead of the random tiny model")
    args = ap.parse_args()
    run_checks(args.device, args)


if __name__ == "__main__":
    main()
