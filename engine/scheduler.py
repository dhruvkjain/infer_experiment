"""Two-clock scheduler: jitter-capped adaptive chunking vs fixed chunks.

Optimized variant follows Reservoir's jitter-cap idea: a running stream may
stall at most ~JITTER_MS between commits. Each step first advances all decoding
requests in one batched forward, then spends the remaining jitter budget on a
prefill chunk of the oldest waiting prompt (of several prompts only with
PREFILL_PACK=1, or while nothing decodes). Banked slack keeps long-run
throughput high, and a small quantile reserve absorbs forward-time variance.

Ablation variant keeps the same batched decode and cache machinery but replaces
adaptive chunking with a single fixed 128-token prefill chunk per step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import config
from .forward import Job


@dataclass(slots=True)
class RequestState:
    request_id: str
    arrival_ms: float
    arrival_seq: int
    prompt_ids: list[int]
    output_tokens: int
    slot: int
    kv_len: int = 0
    tokens: list[int] = field(default_factory=list)
    joined: bool = False  # admitted to the decode batch; never revoked
    blocks: list[int] = field(default_factory=list)  # PrefixCache ids of the full prompt blocks
    whole: int = -1  # PrefixCache id of the whole prompt

    @property
    def phase(self) -> str:
        return "decode" if self.tokens else "prefill"


@dataclass(slots=True)
class Plan:
    decode_jobs: list[Job]
    prefill_jobs: list[Job]
    decode_ids: list[str]
    prefill_ids: list[str]
    chunk_tokens: int = 0
    budget_ms: float = 0.0


class Scheduler:
    def __init__(self, variant: str):
        self.variant = variant
        self.base_ms = config.BASE_MS_INIT
        self.per_token_ms = config.PER_TOKEN_MS_INIT
        self.reserve_ms = config.RESERVE_INIT_MS
        self.bank_ms = 0.0
        self.steps = 0
        self.chunks: list[int] = []
        self.step_ms: list[float] = []
        self.misses = 0
        self.forward_calls = 0
        self.decode_batch_sum = 0
        self.prefill_batch_sum = 0

    @staticmethod
    def _build_jobs(requests: list[RequestState], budget_tokens: int) -> tuple[list[Job], list[str]]:
        jobs: list[Job] = []
        ids: list[str] = []
        used = 0
        align = config.CHUNK_ALIGN
        running: set[int] = set()  # blocks computed in this step, reusable in the next one
        for r in requests:
            if used >= budget_tokens:
                break
            start = r.kv_len // config.PREFIX_BLOCK
            if r.whole in running or not running.isdisjoint(r.blocks[start : start + 1]):
                continue
            remaining = len(r.prompt_ids) - r.kv_len
            if remaining <= 0:
                continue
            take = min(remaining, budget_tokens - used)
            end = r.kv_len + take
            if align > 1 and end < len(r.prompt_ids):
                end = min((end // align) * align, len(r.prompt_ids))
                if end <= r.kv_len:
                    break
                take = end - r.kv_len
            jobs.append(
                Job(
                    slot=r.slot,
                    pos=r.kv_len,
                    input_ids=r.prompt_ids[r.kv_len : end],
                    need_logits=(end == len(r.prompt_ids)),
                )
            )
            ids.append(r.request_id)
            used += take
            running.update(r.blocks[start : end // config.PREFIX_BLOCK])
            if r.whole >= 0 and end == len(r.prompt_ids):
                running.add(r.whole)
        return jobs, ids

    def plan(self, active: list[RequestState], queued: int) -> Plan:
        decode_reqs = [r for r in active if r.phase == "decode" and len(r.tokens) < r.output_tokens]
        prefill_reqs = [r for r in active if r.phase == "prefill"]
        capped = config.DECODE_CAP > 0 and self.variant != "ablation" and (prefill_reqs or queued or config.CAP_ALWAYS)
        running = sum(r.joined for r in decode_reqs)
        for r in decode_reqs:  # admission order, so the oldest waiting stream joins first
            if not r.joined and (not capped or running < config.DECODE_CAP):
                r.joined = True
                running += 1
        decode_reqs = [r for r in decode_reqs if r.joined]
        decode_jobs = [Job(r.slot, r.kv_len, [r.tokens[-1]], True) for r in decode_reqs]

        dec_ids = [r.request_id for r in decode_reqs]
        if self.variant == "ablation":
            jobs, pref_ids = self._build_jobs(prefill_reqs[:1], config.FIXED_CHUNK)
            return Plan(decode_jobs, jobs, dec_ids, pref_ids, config.FIXED_CHUNK, 0.0)

        if not prefill_reqs:
            return Plan(decode_jobs, [], dec_ids, [], 0, 0.0)

        if not decode_reqs:
            jobs, pref_ids = self._build_jobs(prefill_reqs, config.MAX_IDLE_CHUNK)
            return Plan([], jobs, [], pref_ids, sum(len(j.input_ids) for j in jobs), 0.0)

        n_forwards = 1 if config.HYBRID else 2
        budget_ms = config.JITTER_MS - self.reserve_ms + self.bank_ms - n_forwards * self.base_ms
        chunk = int(budget_ms / max(0.01, self.per_token_ms))
        # Keep chunking on 128-token boundaries for oracle stability.
        align = config.CHUNK_ALIGN
        if align > 1:
            chunk = max(align, (chunk // align) * align)
        else:
            chunk = max(config.MIN_CHUNK, chunk)
        chunk = min(chunk, config.MAX_IDLE_CHUNK)
        # FCFS tilt: when newcomers are queued behind streams, spend banked
        # slack on prefill without removing the cap.
        if config.WIDE_QUEUE > 0 and queued >= config.WIDE_QUEUE:
            chunk = min(config.MAX_IDLE_CHUNK, chunk + align)
        pool = prefill_reqs if config.PREFILL_PACK else prefill_reqs[:1]
        jobs, pref_ids = self._build_jobs(pool, chunk)
        return Plan(decode_jobs, jobs, dec_ids, pref_ids, sum(len(j.input_ids) for j in jobs), budget_ms)

    def observe(
        self,
        elapsed_ms: float,
        forward_ms: float,
        decode_ms: float | None,
        prefill_ms: float | None,
        prefill_tokens: int,
        n_decode: int,
        n_prefill: int,
    ) -> None:
        self.steps += 1
        self.chunks.append(prefill_tokens)
        self.step_ms.append(elapsed_ms)
        self.forward_calls += 1 if config.HYBRID else int(decode_ms is not None) + int(prefill_ms is not None)
        self.decode_batch_sum += n_decode
        self.prefill_batch_sum += n_prefill
        if decode_ms is not None:
            self.base_ms = 0.9 * self.base_ms + 0.1 * decode_ms
        elif prefill_tokens == 0 and forward_ms > 0:
            self.base_ms = 0.9 * self.base_ms + 0.1 * forward_ms
        if prefill_ms is not None and prefill_tokens > 0:
            inc = max(0.1, prefill_ms - self.base_ms)
            self.per_token_ms = 0.9 * self.per_token_ms + 0.1 * (inc / prefill_tokens)
        elif config.HYBRID and prefill_tokens > 0 and forward_ms > 0:
            inc = max(0.1, forward_ms - self.base_ms)
            self.per_token_ms = 0.9 * self.per_token_ms + 0.1 * (inc / prefill_tokens)
        miss = elapsed_ms > config.JITTER_MS
        self.misses += int(miss)
        self.reserve_ms = min(
            config.RESERVE_MAX_MS,
            max(
                config.RESERVE_INIT_MS,
                self.reserve_ms + config.RESERVE_ETA_MS * (float(miss) - config.RESERVE_EPS),
            ),
        )
        if elapsed_ms < config.JITTER_MS:
            self.bank_ms = min(config.BANK_MAX_MS, self.bank_ms + 0.5 * (config.JITTER_MS - elapsed_ms))
        else:
            self.bank_ms = max(0.0, self.bank_ms - (elapsed_ms - config.JITTER_MS))
