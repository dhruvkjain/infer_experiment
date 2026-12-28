# Optimization roadmap — Drafts on Two Clocks

Status legend: `[ ]` pending · `[~]` in progress · `[x]` done

## 0. Baseline artifacts and deliverables
- [x] Static-slot KV cache, batched exact forward, packed prefill, adaptive chunking, chained block-hash prefix reuse
- [x] `@torch.inference_mode()` fix for T4 OOM (commit `92ca400`)
- [x] T4 practice measurements: exact 1.000, Burst p95 TTFT 4.26×, Pressure p95 worst gap 3.58× (commit `ebf0377`)
- [x] `README.md` reproduction command, `report.pdf`, `results/practice.json`, `results/canary.json`
- [x] Save current `results/practice.json` as fixed reference before tuning

## 1. Benchmarking / profiling harness (current focus)
- [x] `benchmark/profile_shapes.py` — CUDA-event + host timings of `batch_forward` across decode/prefill/ragged shapes; SDPA backend and `GQA_EXPAND` matrix; optional `torch.profiler` kernel breakdown
- [x] `benchmark/step_trace.py` — per-step JSONL for a real replay: ms, batch/chunk sizes, queue depth, commits, counters, and per-request TTFT/gaps
- [x] `benchmark/sweep.py` — `IIPC_*` env-knob grid runner writing `results/sweep.jsonl` without touching `results/practice.json`
- [ ] Run profiling pass on Colab T4 and record where the ~50–65 ms/step goes (CPU dispatch vs GPU kernels vs attention backend)

## 2. Execution / kernel experiments (ranked)
- [ ] SDPA backend matrix: `EFFICIENT_ATTENTION` vs `MATH`, `repeat_kv` vs `enable_gqa=True`
- [ ] Mask-free decode forward (q_len=1): explicit score/bias/softmax/bmm instead of masked SDPA
- [ ] Length bucketing for prefill packing (reduce `q_max` padding waste)
- [ ] CUDA graphs / `torch.compile` with fixed shape buckets pre-captured in warmup (only if profile shows CPU launch overhead dominates)
- [ ] Layer-level yielding: interleave decode streams across prefill layers (targets Pressure worst gap)

## 3. Scheduler / admission sweeps
- [ ] `IIPC_JITTER_MS` 40 / 60 / 80 / 120, `RESERVE_*`, `BANK_MAX_MS`, `MAX_IDLE_CHUNK`, `PREFILL_PACK`
- [ ] Admission order: shortest-prompt / shortest-remaining-prefill vs FIFO (watch Burst p95 TTFT and makespan guard)
- [ ] Keep decode-first scheduling (prefill-first is ruled out: long steady-stream stalls)

## 4. Prefix reuse validation
- [ ] Synthetic ≥128-token shared-prefix trace: verify exactness and measure gain
- [ ] Decide `PREFIX_SLOTS=0` vs `2..4` and `PREFIX_BLOCK=64` vs `128` for hidden traces

## 5. Guardrails for every experiment
- [ ] Canary `[16, 13, 220, 16]` and `exact_fraction == 1.000` on all 3 trials × 2 workloads
- [ ] Burst makespan ≤125% baseline; Pressure makespan and p95 TTFT ≤125% baseline
- [ ] Peak <~10 GiB (14.6 GiB T4), replay <90 s, no hardcoded public-fixture parameters
- [ ] Regenerate `results/practice.json` and `report.pdf` only from the final chosen commit via the documented command

## 6. Explicitly ruled out (with reasons)
- [x] Intake SPSC ring / spin-wait / pinned threads — judge calls `step()` synchronously; no control over driver threading
- [x] Paged KV blocks — static slots cost ~182 MiB and need no compaction
- [x] EDF / least-slack deadline — requires inventing a deadline; lower value than shortest-remaining-prefill
- [x] Radix tree / Bloom filter / B-tree prefix index — ≤8 active requests, chained block hashes suffice
- [x] 0.5B draft / token-lookup speculation — exactness requires target verification; decode is already batched
- [x] Custom CUDA / C++ / Rust — only if profiling proves Python dispatch is still the bottleneck after graph/backend work
