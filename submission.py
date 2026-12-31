"""Benchmark adapter exporting make_engine(context, variant).

Optimized: static-slot KV cache, batched decode, batched hybrid prefill,
chained block-hash prefix reuse, and jitter-capped adaptive chunking.
Ablation: identical cache, batching and prefix reuse, with the adaptive
chunk scheduler replaced by a single fixed 128-token prefill chunk per step.
"""

from __future__ import annotations

import gc
import time
import weakref
from collections import deque
from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

from engine import config
from engine.cache import PrefixCache, StaticKVCache
from engine.forward import Job, batch_forward, batch_forward_staged
from engine.graphs import build_all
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


_gc_owner: object | None = None


def _freeze_gc(engine: object) -> None:
    """Hide everything loaded so far from the garbage collector until `engine` is gone."""
    global _gc_owner
    gc.unfreeze()  # so that cycles left by an earlier engine are still freed
    gc.collect()
    gc.freeze()
    _gc_owner = token = object()
    weakref.finalize(engine, _unfreeze_gc, token)


def _unfreeze_gc(token: object) -> None:
    if _gc_owner is token:  # a newer engine may have frozen again since
        gc.unfreeze()


class TwoClockEngine:
    def __init__(self, context: Context, variant: Literal["optimized", "ablation"]):
        self.context = context
        self.model = context.target
        self.device = context.device
        self.max_active = int(context.max_active)
        self.variant = variant
        if config.EXACT:
            build_all(self.model, self.max_active)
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
        if config.GC_FREEZE:
            _freeze_gc(self)

    def _admit(self) -> None:
        while self.queue and len(self.active) < self.max_active:
            if config.ADMIT_ORDER == "shortest":
                idx = min(
                    range(len(self.queue)),
                    key=lambda i: (len(self.queue[i][1]["prompt_ids"]), self.queue[i][0]),
                )
                _, req = self.queue[idx]
                del self.queue[idx]
            else:
                _, req = self.queue.popleft()
            blocks, whole = self.prefix.identify(req["prompt_ids"])
            self.prefix.find(blocks, whole, len(req["prompt_ids"]))  # marks the match as recently used
            self.active[req["request_id"]] = RequestState(
                request_id=req["request_id"],
                arrival_ms=float(req["arrival_ms"]),
                arrival_seq=self._seq,
                prompt_ids=req["prompt_ids"],
                output_tokens=int(req["output_tokens"]),
                slot=self.prefix.take_slot(),
                blocks=blocks,
                whole=whole,
            )
            self._seq += 1

    def _reuse_prefixes(self, emit: Callable[[str, int], None]) -> None:
        """Copy prompt KV that another request has computed since the last step."""
        for rid, st in self.active.items():
            if st.tokens or not config.PREFIX_REUSE:
                continue
            slot, matched = self.prefix.find(st.blocks, st.whole, len(st.prompt_ids))
            if matched <= st.kv_len:
                continue
            self.prefix.copy(slot, st.slot, st.kv_len, matched)
            st.kv_len = matched
            self._record_prompt(st)
            if matched == len(st.prompt_ids):  # an exact repeat, so its first token is known
                self._emit_commits([(rid, self.prefix.first_token[st.whole])], emit)

    def _record_prompt(self, st: RequestState) -> None:
        self.prefix.record(st.slot, st.blocks[: st.kv_len // config.PREFIX_BLOCK])

    def _apply_result(
        self,
        result: list[tuple[int, int]],
        ids: list[str],
        jobs: list,
        kind: str,
    ) -> list[tuple[str, int]]:
        for job_idx, job in enumerate(jobs):
            st = self.active[ids[job_idx]]
            st.kv_len += len(job.input_ids)
            if not st.tokens:
                self._record_prompt(st)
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
            st = self.active[rid]
            if not st.tokens and st.whole >= 0:
                self.prefix.first_token[st.whole] = tok
                self.prefix.record(st.slot, [st.whole])
            st.tokens.append(tok)
            emit(rid, tok)

    def _extra_decode(self, emit: Callable[[str, int], None]) -> float:
        """Advance decoding requests one more token; used between prefill halves."""
        jobs: list[Job] = []
        ids: list[str] = []
        for rid, st in self.active.items():
            if st.joined and len(st.tokens) < st.output_tokens:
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
        self._reuse_prefixes(emit)

        active = list(self.active.values())
        plan = self.scheduler.plan(active, len(self.queue))
        commits, forward_ms, decode_ms, prefill_ms = self._execute(plan, emit)

        self._emit_commits(commits, emit)

        done = [rid for rid, st in self.active.items() if len(st.tokens) >= st.output_tokens]
        for rid in done:
            self.prefix.finish(self.active.pop(rid).slot)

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
