"""Benchmark adapter exporting make_engine(context, variant).

Optimized: static-slot KV cache, batched decode, batched hybrid prefill,
chained block-hash prefix reuse, and jitter-capped adaptive chunking.
Ablation: identical cache, batching and prefix reuse, with the adaptive
chunk scheduler replaced by a single fixed 128-token prefill chunk per step.
"""

from __future__ import annotations

import time
from collections import deque
from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

from engine import config
from engine.cache import PrefixCache, StaticKVCache
from engine.forward import Job, batch_forward, batch_forward_staged
from engine.scheduler import Plan, RequestState, Scheduler

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


class TwoClockEngine:
    def __init__(self, context: Context, variant: Literal["optimized", "ablation"]):
        self.context = context
        self.model = context.target
        self.device = context.device
        self.max_active = int(context.max_active)
        self.variant = variant
        dtype = next(self.model.parameters()).dtype
        self.cache = StaticKVCache(
            self.model,
            self.max_active + config.PREFIX_SLOTS,
            config.MAX_SEQ,
            self.device,
            dtype,
        )
        self.prefix = PrefixCache(self.cache, config.PREFIX_REUSE)
        self.scheduler = Scheduler(variant)
        self.active: dict[str, RequestState] = {}
        self.queue: deque[tuple[int, Request]] = deque()
        self._seq = 0
        self.counters = {
            "forwards": 0,
            "prefix_block_hits": 0,
            "prefix_tokens_reused": 0,
            "prefill_calls": 0,
            "decode_calls": 0,
            "avg_chunk_tokens": 0.0,
            "avg_step_ms": 0.0,
            "jitter_misses": 0,
        }

    def _admit(self) -> None:
        while self.queue and len(self.active) < self.max_active:
            if not self.cache.free:
                evicted = self.prefix.evict_lru()
                if evicted is None:
                    break
                self.cache.release(evicted)
            if config.ADMIT_ORDER == "shortest":
                idx = min(
                    range(len(self.queue)),
                    key=lambda i: (len(self.queue[i][1]["prompt_ids"]), self.queue[i][0]),
                )
                _, req = self.queue[idx]
                del self.queue[idx]
            else:
                _, req = self.queue.popleft()
            slot = self.cache.alloc()
            pref_slot, matched = self.prefix.match(req["prompt_ids"])
            if pref_slot is not None and matched > 0:
                self.prefix.copy_prefix(pref_slot, slot, matched)
            self.active[req["request_id"]] = RequestState(
                request_id=req["request_id"],
                arrival_ms=float(req["arrival_ms"]),
                arrival_seq=self._seq,
                prompt_ids=req["prompt_ids"],
                output_tokens=int(req["output_tokens"]),
                slot=slot,
                kv_len=matched,
            )
            self._seq += 1

    def _apply_result(
        self,
        result: list[tuple[int, int]],
        ids: list[str],
        jobs: list,
        kind: str,
    ) -> list[tuple[str, int]]:
        for job_idx, job in enumerate(jobs):
            rid = ids[job_idx]
            self.active[rid].kv_len += len(job.input_ids)
        commits: list[tuple[str, int]] = []
        for job_idx, tok in result:
            commits.append((ids[job_idx], tok))
        self.counters["forwards"] += 1
        if kind == "decode":
            self.counters["decode_calls"] += 1
        else:
            self.counters["prefill_calls"] += 1
        return commits

    def _emit_commits(self, commits: list[tuple[str, int]], emit: Callable[[str, int], None]) -> None:
        for rid, tok in commits:
            self.active[rid].tokens.append(tok)
            emit(rid, tok)

    def _extra_decode(self, emit: Callable[[str, int], None]) -> float:
        """Advance decoding requests one more token; used between prefill halves."""
        jobs: list[Job] = []
        ids: list[str] = []
        for rid, st in self.active.items():
            if st.phase == "decode" and len(st.tokens) < st.output_tokens:
                jobs.append(Job(st.slot, st.kv_len, [st.tokens[-1]], True))
                ids.append(rid)
        if not jobs:
            return 0.0
        t0 = time.perf_counter()
        result = batch_forward(self.model, self.cache, jobs)
        ms = (time.perf_counter() - t0) * 1000.0
        self._emit_commits(self._apply_result(result, ids, jobs, "decode"), emit)
        return ms

    def _execute(
        self, plan: Plan, emit: Callable[[str, int], None]
    ) -> tuple[list[tuple[str, int]], float, float | None, float | None]:
        if config.HYBRID:
            t0 = time.perf_counter()
            result = batch_forward(self.model, self.cache, plan.decode_jobs + plan.prefill_jobs)
            fwd_ms = (time.perf_counter() - t0) * 1000.0
            ids = plan.decode_ids + plan.prefill_ids
            jobs = plan.decode_jobs + plan.prefill_jobs
            return self._apply_result(result, ids, jobs, "hybrid"), fwd_ms, None, fwd_ms

        commits: list[tuple[str, int]] = []
        decode_ms = None
        prefill_ms = None
        early = config.EARLY_EMIT
        if plan.decode_jobs:
            t0 = time.perf_counter()
            result = batch_forward(self.model, self.cache, plan.decode_jobs)
            decode_ms = (time.perf_counter() - t0) * 1000.0
            dec_commits = self._apply_result(result, plan.decode_ids, plan.decode_jobs, "decode")
            if early:
                self._emit_commits(dec_commits, emit)
            else:
                commits.extend(dec_commits)
        if plan.prefill_jobs:
            if config.YIELD_LAYERS > 0 and decode_ms is not None:
                gen = batch_forward_staged(self.model, self.cache, plan.prefill_jobs, config.YIELD_LAYERS)
                t0 = time.perf_counter()
                next(gen)
                first_ms = (time.perf_counter() - t0) * 1000.0
                extra_ms = self._extra_decode(emit)
                t1 = time.perf_counter()
                try:
                    gen.send(None)
                except StopIteration as stop:
                    result = stop.value
                tail_ms = (time.perf_counter() - t1) * 1000.0
                decode_ms += extra_ms
                prefill_ms = first_ms + tail_ms
                commits.extend(self._apply_result(result, plan.prefill_ids, plan.prefill_jobs, "prefill"))
            else:
                t0 = time.perf_counter()
                result = batch_forward(self.model, self.cache, plan.prefill_jobs)
                prefill_ms = (time.perf_counter() - t0) * 1000.0
                commits.extend(self._apply_result(result, plan.prefill_ids, plan.prefill_jobs, "prefill"))
        return commits, (decode_ms or 0.0) + (prefill_ms or 0.0), decode_ms, prefill_ms

    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None:
        t0 = time.perf_counter()
        for req in arrivals:
            self.queue.append((self._seq, req))
        self._admit()

        active = list(self.active.values())
        plan = self.scheduler.plan(active, len(self.queue))
        commits, forward_ms, decode_ms, prefill_ms = self._execute(plan, emit)

        for rid, tok in commits:
            st = self.active[rid]
            st.tokens.append(tok)
            emit(rid, tok)

        done = [rid for rid, st in self.active.items() if len(st.tokens) >= st.output_tokens]
        for rid in done:
            st = self.active.pop(rid)
            if config.PREFIX_REUSE:
                self.prefix.register(st.slot, st.prompt_ids)
            self.cache.release(st.slot)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.scheduler.observe(
            elapsed_ms,
            forward_ms,
            decode_ms,
            prefill_ms,
            plan.chunk_tokens,
            len(plan.decode_jobs),
            len(plan.prefill_jobs),
        )
        self.counters["prefix_block_hits"] = self.prefix.block_hits
        self.counters["prefix_tokens_reused"] = self.prefix.tokens_reused
        self.counters["avg_chunk_tokens"] = sum(self.scheduler.chunks) / max(1, self.scheduler.steps)
        self.counters["avg_step_ms"] = sum(self.scheduler.step_ms) / max(1, self.scheduler.steps)
        self.counters["jitter_misses"] = self.scheduler.misses


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    """Use context.target, context.device, context.eos_id and context.max_active."""
    return TwoClockEngine(context, variant)
