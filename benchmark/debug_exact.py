"""Compare our batched forward against HF Qwen2ForCausalLM logits."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.cache import StaticKVCache
from engine.forward import Job, batch_forward


def tiny_model():
    torch.manual_seed(7)
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(
        vocab_size=128, hidden_size=128, intermediate_size=256,
        num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=1024,
    )
    return Qwen2ForCausalLM(cfg).eval()


def test_batched_prefill():
    model = tiny_model()
    cache = StaticKVCache(model, 8, 256, "cpu", torch.float32)
    prompts = [
        [torch.randint(1, 128, (1,)).item() for _ in range(24)],
        [torch.randint(1, 128, (1,)).item() for _ in range(16)],
        [torch.randint(1, 128, (1,)).item() for _ in range(40)],
    ]
    for i, p in enumerate(prompts):
        out = model(input_ids=torch.tensor([p]), use_cache=True)
        hf_tok = int(torch.argmax(out.logits[0, -1]))
        own = batch_forward(model, cache, [Job(i, 0, p, True)])
        print("solo", i, "hf", hf_tok, "ours", own)

    # Batched prefill of different lengths, all from pos 0
    cache2 = StaticKVCache(model, 8, 256, "cpu", torch.float32)
    jobs = [Job(i, 0, p, True) for i, p in enumerate(prompts)]
    res = batch_forward(model, cache2, jobs)
    print("batched prefills:", res)
    for i, p in enumerate(prompts):
        out = model(input_ids=torch.tensor([p]), use_cache=True)
        hf_tok = int(torch.argmax(out.logits[0, -1]))
        assert res[i][1] == hf_tok, (i, res[i], hf_tok)

    # Batched decode of different lengths
    hf_caches = [model(input_ids=torch.tensor([p]), use_cache=True).past_key_values for p in prompts]
    toks = [res[i][1] for i in range(3)]
    dec = batch_forward(model, cache2, [Job(i, len(prompts[i]), [toks[i]], True) for i in range(3)])
    print("batched decodes:", dec)
    for i, tok in enumerate(toks):
        out = model(input_ids=torch.tensor([[tok]]), past_key_values=hf_caches[i], use_cache=True)
        hf_tok = int(torch.argmax(out.logits[0, -1]))
        assert dec[i][1] == hf_tok, (i, dec[i], hf_tok)
    print("BATCHED EXACT OK")


def test_prefix():
    model = tiny_model()
    cache = StaticKVCache(model, 8, 256, "cpu", torch.float32)
    p = [torch.randint(1, 128, (1,)).item() for _ in range(64)]
    q = p + [torch.randint(1, 128, (1,)).item() for _ in range(32)]
    batch_forward(model, cache, [Job(0, 0, p, True)])
    cache.copy_slots(1, 0, 0, 64)
    res = batch_forward(model, cache, [Job(1, 64, q[64:], True)])
    out = model(input_ids=torch.tensor([q]), use_cache=True)
    print("prefix:", res, "hf:", int(torch.argmax(out.logits[0, -1])))
    assert res[0][1] == int(torch.argmax(out.logits[0, -1]))
    print("PREFIX EXACT OK")


if __name__ == "__main__":
    torch.set_num_threads(2)
    test_batched_prefill()
    test_prefix()
